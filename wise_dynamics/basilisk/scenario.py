"""The Basilisk plumbing every scenario runs on: one simulation, run once and recorded."""

import functools
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np
from Basilisk.simulation import spacecraft as spacecraft_module
from Basilisk.simulation import svIntegrators
from Basilisk.utilities import SimulationBaseClass, macros

from wise_dynamics.basilisk._runge_kutta import Tableau
from wise_dynamics.basilisk._runge_kutta import install as install_runge_kutta
from wise_dynamics.basilisk._thread_state import ThreadStateHold
from wise_dynamics.basilisk.fsw_host import FswHost
from wise_dynamics.basilisk.vehicle import Vehicle

__all__ = ["FlightModule", "Scenario"]


class FlightModule(Protocol):
    """A Basilisk module a scenario runs as flight software or as the ground."""

    @property
    def period_s(self) -> float:
        """The module's period, in seconds."""


_PROCESS = "scenario_process"
_GROUND_PROCESS = "ground_process"
_GROUND_TASK = "ground_task"
_PROCESS_PRIORITY = 2
_GROUND_PROCESS_PRIORITY = 1
_HOLD_PROCESS = "thread_state_process"
_HOLD_TASK = "thread_state_task"
_HOLD_PROCESS_PRIORITY = _GROUND_PROCESS_PRIORITY - 1
"""The thread-state hold's priority: below every other process, and not below -1, since Basilisk runs the tasks
due at the stop time only in processes of priority -1 or above."""
_DYNAMICS_TASK = "dynamics_task"
_SENSOR_TASK = "sensor_task"
_FSW_TASK = "fsw_task"
_RECORD_TASK = "record_task"
_DYNAMICS_PRIORITY = 3
_SENSOR_PRIORITY = 2
_FSW_PRIORITY = 1
_RECORD_PRIORITY = 0
_MAX_STEP_NS = 1_000_000_000
_MIN_STEP_NS = 1_000_000


_RALSTON_RK3 = Tableau(
    a=((0.0, 0.0, 0.0), (1 / 2, 0.0, 0.0), (0.0, 3 / 4, 0.0)),
    b=(2 / 9, 1 / 3, 4 / 9),
    c=(0.0, 1 / 2, 3 / 4),
)
"""Ralston's third-order Runge-Kutta, which `lo` integrates with."""

_RK4 = Tableau(
    a=((0.0, 0.0, 0.0, 0.0), (1 / 2, 0.0, 0.0, 0.0), (0.0, 1 / 2, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    b=(1 / 6, 1 / 3, 1 / 3, 1 / 6),
    c=(0.0, 1 / 2, 1 / 2, 1.0),
)
"""The classical fourth-order Runge-Kutta, which `med` integrates with."""


def _rkf78(spacecraft: spacecraft_module.Spacecraft) -> None:
    """Give a spacecraft Basilisk's Runge-Kutta-Fehlberg 7(8), at the tolerances it sets, which it then owns.

    Args:
        spacecraft: The Basilisk dynamic object it integrates.
    """
    integrator = svIntegrators.svIntegratorRKF78(spacecraft)
    integrator.setRelativeTolerance(1e-10)
    integrator.setAbsoluteTolerance(1e-12)
    spacecraft.setIntegrator(integrator)


_FIDELITY: dict[str, Callable[[spacecraft_module.Spacecraft], None]] = {
    "hi": _rkf78,
    "med": functools.partial(install_runge_kutta, tableau=_RK4),
    "lo": functools.partial(install_runge_kutta, tableau=_RALSTON_RK3),
}
"""Fidelity to the function giving a spacecraft its integrator, which the spacecraft then owns."""


def _step_ns(fsw_ns: int) -> int:
    """The largest step of at most 1 s that divides the flight software's period, in nanoseconds.

    Args:
        fsw_ns: The flight software's period, in nanoseconds.

    Returns:
        The step.

    Raises:
        ValueError: No step of at least 1 ms divides the period.
    """
    fewest = -(-fsw_ns // _MAX_STEP_NS)
    counts = (n for n in range(fewest, fsw_ns // _MIN_STEP_NS + 1) if fsw_ns % n == 0)
    count = next(counts, None)
    if count is None:
        raise ValueError(f"no step of 1 ms to 1 s divides the {fsw_ns} ns flight-software period")
    return fsw_ns // count


def _recorders(fields: Mapping[str, tuple[Any, str, str]], step_ns: int) -> dict[str, Any]:
    """One Basilisk recorder per distinct message among `fields`, each field mapped to its message's.

    Args:
        fields: Dataset path to the `(message, field, units)` it records.
        step_ns: The recording period, in nanoseconds.

    Returns:
        Dataset path to its message's recorder, a recorder shared by the paths of one message.
    """
    by_message: dict[int, Any] = {}
    recorders = {}
    for path, (message, _, _) in fields.items():
        # Each attribute access gives a new SWIG proxy, so a message is known by its C++ address.
        address = int(message.this)
        if address not in by_message:
            by_message[address] = message.recorder(step_ns)
        recorders[path] = by_message[address]
    return recorders


class Scenario:
    """Builds a Basilisk simulation from what a subclass sets up, runs it once and records it.

    A scenario flies the vehicle it is given and knows nothing of its class. A subclass's
    constructor calls `super().__init__(vehicle)` and places the vehicle. `run` reads `vehicles`,
    and `fidelity`.

    Attributes:
        fidelity: `"hi"`, `"med"` or `"lo"`, the integrator `run` gives every vehicle's spacecraft,
            as the README's Scenarios section defines them.
        vehicle: The vehicle the scenario flies.
        vehicles: The vehicles `run` adds to the simulation, in order: `[vehicle]`.
        draws: What `disperse_case` drew and applied, name to value; empty until then.
    """

    fidelity: str = "lo"
    vehicle: Vehicle
    vehicles: list[Vehicle]
    draws: dict[str, np.ndarray]

    def __init__(self, vehicle: Vehicle) -> None:
        """Hold the vehicle to fly and create the empty Basilisk simulation `run` builds into.

        Args:
            vehicle: The vehicle the scenario flies, which a subclass places.
        """
        self.vehicle = vehicle
        self.vehicles = [vehicle]
        self.draws = {}
        self._simulation = SimulationBaseClass.SimBaseClass()
        self._executed = False

    def disperse(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw this scenario's initial conditions from `rng` and apply them.

        Args:
            rng: The generator the initial conditions are drawn from.

        Returns:
            What was drawn, name to value.

        Raises:
            NotImplementedError: Always: a subclass provides it.
        """
        raise NotImplementedError

    def disperse_case(self, seed: np.random.SeedSequence) -> None:
        """Disperse this case: the initial conditions, then the vehicle, and record what was drawn.

        The case's seed spawns three children, in order: the generator the initial conditions are
        drawn from, the vehicle's sensor-noise seed, and the generator the vehicle's dispersion is
        drawn from.

        Args:
            seed: The case's seed.
        """
        initial_conditions_seed, noise_seed, vehicle_seed = seed.spawn(3)
        initial_conditions = self.disperse(np.random.default_rng(initial_conditions_seed))
        vehicle_draws = self.vehicle.disperse(
            np.random.default_rng(vehicle_seed), noise_seed=int(noise_seed.generate_state(1)[0])
        )
        self.draws = {**initial_conditions, **vehicle_draws}

    def stop_ground(self) -> None:
        """Stop the ground's task: the ground `run` was given is not called again in this run.

        The ground may call it from its own `UpdateState`; the rest of the run goes on.
        """
        self._simulation.disableTask(_GROUND_TASK)

    def run(
        self,
        fsw_module: FlightModule,
        fsw_fields: Mapping[str, tuple[Any, str, str]],
        *,
        duration_s: float,
        ground: FlightModule | None = None,
    ) -> dict[str, tuple[np.ndarray, str]]:
        """Run the vehicles with one flight-software module and record them all.

        Gives every vehicle's spacecraft the integrator of `fidelity`, then builds the simulation
        with one process holding four tasks, which run in this order at each instant they share. The
        dynamics task holds each vehicle's `models()` and steps at the largest step of at most 1 s
        that divides `fsw_module.period_s`. The sensor task, every `fsw_module.period_s`, holds each
        vehicle's `sensor_models` for that period, which so sample the state of that instant. The
        flight-software task, every `fsw_module.period_s`, holds `fsw_module`, which so reads the
        sensors' output of that instant. The record task, every dynamics step from t = 0, holds the
        recorders, so truth and flight output are recorded from the same instant: one Basilisk
        recorder per distinct message among the entries of each vehicle's `recorded_fields()` and of
        `fsw_fields`, each entry's field read from its message's recorder. Runs from t = 0 for
        `duration_s`. A period that no step of at least 1 ms divides is refused with a
        `ValueError` before anything runs. Once started, `run` releases its simulation when it returns
        or raises.

        The run holds one Python thread state on Basilisk's thread for its Python modules, as the
        basilisk README's section on `run` describes.

        Args:
            fsw_module: Any Basilisk module declaring `period_s`, its period in seconds, for
                example one reading a vehicle's `readers()`.
            fsw_fields: Run-file dataset path to the `(message, field, units)` it records from the
                flight software, each message a Basilisk (SWIG) message, in the shape of a vehicle's
                `recorded_fields()`; may be empty.
            duration_s: Simulated time to run, in seconds.
            ground: Optionally, any Basilisk module declaring `period_s`, its period in seconds,
                run from t = 0 in `ground_process`, after every scenario task at each instant they
                share.

        Returns:
            Dataset path to `(array, units)`: `t_s`, the sample times in seconds as shape `(N,)`,
            one per dynamics step, so a run file holds one row per dynamics step, then one entry
            per vehicle field and per `fsw_fields` entry, each of `N` samples, as each vehicle's
            `finish` leaves them.

        Raises:
            RuntimeError: The scenario has already run.
            fsw_module.failure: Whatever `fsw_module.failure` holds, when `fsw_module` is an
                `FswHost` that kept one, raised whole in place of Basilisk's error.
            BaseException: Whatever the simulation raised otherwise, unchanged.
        """
        if self._executed:
            raise RuntimeError("this scenario has already run; build a new one for another run")
        fsw_ns = macros.sec2nano(fsw_module.period_s)
        step_ns = _step_ns(fsw_ns)
        self._executed = True
        hold = None
        try:
            give_integrator = _FIDELITY[self.fidelity]
            fields = {}
            for vehicle in self.vehicles:
                give_integrator(vehicle.spacecraft)
                fields.update(vehicle.recorded_fields())
            fields.update(fsw_fields)
            recorders = _recorders(fields, step_ns)

            tasks = (
                (_DYNAMICS_TASK, step_ns, _DYNAMICS_PRIORITY),
                (_SENSOR_TASK, fsw_ns, _SENSOR_PRIORITY),
                (_FSW_TASK, fsw_ns, _FSW_PRIORITY),
                (_RECORD_TASK, step_ns, _RECORD_PRIORITY),
            )
            process = self._simulation.CreateNewProcess(_PROCESS, _PROCESS_PRIORITY)
            for name, task_ns, priority in tasks:
                process.addTask(self._simulation.CreateNewTask(name, task_ns), priority)
            for vehicle in self.vehicles:
                for model in vehicle.models():
                    self._simulation.AddModelToTask(_DYNAMICS_TASK, model)
                for sensor in vehicle.sensor_models(fsw_module.period_s):
                    self._simulation.AddModelToTask(_SENSOR_TASK, sensor)
            self._simulation.AddModelToTask(_FSW_TASK, fsw_module)
            if ground is not None:
                ground_process = self._simulation.CreateNewProcess(_GROUND_PROCESS, _GROUND_PROCESS_PRIORITY)
                ground_task = self._simulation.CreateNewTask(_GROUND_TASK, macros.sec2nano(ground.period_s))
                ground_process.addTask(ground_task)
                self._simulation.AddModelToTask(_GROUND_TASK, ground)
            for recorder in dict.fromkeys(recorders.values()):
                self._simulation.AddModelToTask(_RECORD_TASK, recorder)
            stop_ns = macros.sec2nano(duration_s)
            # A task's period cannot be 0.
            if stop_ns > 0:
                hold_process = self._simulation.CreateNewProcess(_HOLD_PROCESS, _HOLD_PROCESS_PRIORITY)
                # A period longer than the run, so the task fires once, at the stop time.
                hold_process.addTask(self._simulation.CreateNewTask(_HOLD_TASK, 2 * stop_ns, FirstStart=stop_ns))
                hold = ThreadStateHold()
                self._simulation.AddModelToTask(_HOLD_TASK, hold)
            try:
                self._simulation.InitializeSimulation()
                self._simulation.ConfigureStopTime(stop_ns)
                self._simulation.ExecuteSimulation()
            except BaseException:
                if isinstance(fsw_module, FswHost) and fsw_module.failure is not None:
                    raise fsw_module.failure from None
                raise

            first = next(iter(recorders.values()))
            datasets = {"t_s": (np.asarray(first.times()) / macros.sec2nano(1.0), "s")}
            for path, (_, field, units) in fields.items():
                datasets[path] = (np.array(getattr(recorders[path], field)), units)
            for vehicle in self.vehicles:
                datasets = vehicle.finish(datasets)
            return datasets
        finally:
            del self._simulation
            if hold is not None:
                hold.abandon()

"""The compiled Runge-Kutta: bit-identical to Basilisk's, allocating nothing per step, refusing what it cannot run."""

import ctypes
import importlib.util
import json
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import Basilisk
import numpy as np
import pytest
from Basilisk.architecture import messaging
from Basilisk.architecture.messaging.SpicePlanetStateMsgPayload import SpicePlanetStateMsgPayload
from Basilisk.simulation import gravityEffector, svIntegrators
from Basilisk.simulation import spacecraft as bsk_spacecraft

from tests.allocations import assert_no_native_allocations_per_tick
from tests.mocks import Guidance
from wise_dynamics.basilisk import FswHost, ImuSpacecraft, Vehicle, scenario
from wise_dynamics.basilisk import _runge_kutta as runge_kutta
from wise_dynamics.basilisk.scenarios import SCENARIOS
from wise_dynamics.basilisk.scenarios.leo500 import Leo500
from wise_dynamics.basilisk.vehicles import VEHICLES

_PARITY = pytest.mark.unmeasured(
    reason="bit-for-bit comparison with Basilisk's integrator, which the instrumented build's arithmetic does not share"
)

# A child imports Basilisk and loads the library, which the sanitized build slows several times over.
_CHILD_TIMEOUT_S = 300.0

_BASILISK_ALLOCATING_IN_A_STEP = ["HubEffector::computeHubOnlyDerivatives", "Spacecraft::equationsOfMotion"]
"""The Basilisk functions an integrator step calls that allocate per step, by Basilisk's own doing.

The equations of motion are named where a vehicle has effectors; with the hub alone, the optimised
build inlines them, and the hub's derivatives are the innermost Basilisk frame."""

_BUILD_FACTS = [
    "build.assertionsDisabled",
    "cxx.layoutCanaries.stdStringSize",
    "cxx.layoutCanaries.stdVectorIntSize",
    "cxx.layoutCanaries.sysModelAlignment",
    "cxx.layoutCanaries.sysModelSize",
    "cxx.standardLibrary.useCxx11Abi",
    "dependencies.eigen.matrix3dSize",
    "dependencies.eigen.maxAlignBytes",
    "dependencies.eigen.maxStaticAlignBytes",
    "dependencies.eigen.vectorXdSize",
    "dependencies.eigen.vectorization",
    "dependencies.eigen.version",
    "target.architecture",
    "target.instructionSet",
]
"""The build facts the library must report, by their keys in `Basilisk.getBuildInfo()["abi"]`."""


def _basilisk_rk3(craft: bsk_spacecraft.Spacecraft) -> None:
    """Give a spacecraft Basilisk's own three-stage Runge-Kutta with Ralston's tableau, written out here.

    The tableau is the literal `lo` integrated with before the compiled integrator, not the one
    `scenario` holds, so a change to that one fails the comparison.

    Args:
        craft: The Basilisk spacecraft.
    """
    integrator = svIntegrators.svIntegratorRungeKutta3(
        craft,
        [[0.0, 0.0, 0.0], [1 / 2, 0.0, 0.0], [0.0, 3 / 4, 0.0]],
        [2 / 9, 1 / 3, 4 / 9],
        [0.0, 1 / 2, 3 / 4],
    )
    craft.setIntegrator(integrator)


def _basilisk_rk4(craft: bsk_spacecraft.Spacecraft) -> None:
    """Give a spacecraft Basilisk's own classical fourth-order Runge-Kutta, whose tableau it holds itself.

    Args:
        craft: The Basilisk spacecraft.
    """
    integrator = svIntegrators.svIntegratorRK4(craft)
    craft.setIntegrator(integrator)


_BASILISK = {"lo": _basilisk_rk3, "med": _basilisk_rk4}


def _assert_bit_identical(compiled: dict, basilisk: dict) -> None:
    """Hold two runs' datasets to the same names, units, dtypes, shapes and bytes.

    Args:
        compiled: The run with the compiled integrator.
        basilisk: The run with Basilisk's.
    """
    assert list(compiled) == list(basilisk), f"the datasets differ: {list(compiled)} and {list(basilisk)}"
    for dataset, (values, units) in compiled.items():
        reference, reference_units = basilisk[dataset]
        assert units == reference_units, f"{dataset} is in {units}, Basilisk's run in {reference_units}"
        assert values.dtype == reference.dtype, f"{dataset} is {values.dtype}, Basilisk's run {reference.dtype}"
        assert values.shape == reference.shape, f"{dataset} is {values.shape}, Basilisk's run {reference.shape}"
        differing = np.argwhere(values.view(np.uint64) != reference.view(np.uint64))
        assert not differing.size, (
            f"{dataset} first differs at {tuple(differing[0])}: {values[tuple(differing[0])]!r},"
            f" Basilisk's run {reference[tuple(differing[0])]!r}"
        )


@_PARITY
@pytest.mark.parametrize("case", [0, 1])
@pytest.mark.parametrize("fidelity", ["lo", "med"])
@pytest.mark.parametrize("vehicle", sorted(VEHICLES))
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_run_is_bit_identical_to_one_with_basilisks_integrator(
    name: str,
    vehicle: str,
    fidelity: str,
    case: int,
    commanding: type,
    torque: Callable[[float], Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every dataset of a dispersed case is bit for bit the same as with Basilisk's own integrator.

    A vehicle with a wheel is commanded a torque every tick.

    Args:
        name: The scenario's name in `SCENARIOS`.
        vehicle: The vehicle's name in `VEHICLES`.
        fidelity: The fidelity, whose compiled integrator is compared.
        case: The dispersed case.
        commanding: The mock build class.
        torque: Builds a wheel torque command.
        monkeypatch: Swaps Basilisk's integrator in for the fidelity's.
    """

    def fly() -> tuple[dict, bool]:
        """Fly the case for 300 s.

        Returns:
            The run's datasets, and whether it ran the compiled integrator.
        """
        flown = SCENARIOS[name](VEHICLES[vehicle]())
        flown.fidelity = fidelity
        flown.disperse_case(np.random.SeedSequence(0, spawn_key=(case,)))
        commands = {"wheel": torque(0.02)} if "wheel" in flown.vehicle.writers() else {}
        datasets = flown.run(FswHost(commanding(commands), flown.vehicle), {}, duration_s=300.0)
        return datasets, runge_kutta.integrates_here(flown.vehicle.spacecraft)

    compiled, ran_compiled = fly()
    with monkeypatch.context() as patch:
        patch.setitem(scenario._FIDELITY, fidelity, _BASILISK[fidelity])
        basilisk, ran_compiled_instead = fly()

    assert ran_compiled, "the fidelity's own flight did not run the compiled integrator"
    assert not ran_compiled_instead, "the flight patched to Basilisk's integrator ran the compiled one"
    _assert_bit_identical(compiled, basilisk)


class _WithMovingMoon(Leo500):
    """Leo500 with a Moon moving at 1 km/s, whose pull on the vehicle so depends on the time.

    The equations of motion of the other scenarios do not read the time, so only here do the stage
    times of a tableau, `c`, reach the data.
    """

    def __init__(self, vehicle: Vehicle) -> None:
        """Place `vehicle` as Leo500 does, then add the Moon.

        Args:
            vehicle: The vehicle to fly.
        """
        super().__init__(vehicle)
        moon = self._gravity.createMoon()
        state = SpicePlanetStateMsgPayload()
        state.PositionVector = [3.84e8, 0.0, 0.0]
        state.VelocityVector = [0.0, 1.0e3, 0.0]
        self._moon_state = messaging.SpicePlanetStateMsg().write(state)
        moon.planetBodyInMsg.subscribeTo(self._moon_state)
        self._gravity.addBodiesTo(vehicle.spacecraft)


@_PARITY
@pytest.mark.parametrize("fidelity", ["lo", "med"])
def test_a_run_whose_dynamics_depend_on_the_time_is_bit_identical_too(
    fidelity: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a moving Moon, every dataset is bit for bit the same as with Basilisk's own integrator.

    Args:
        fidelity: The fidelity, whose compiled integrator is compared.
        monkeypatch: Swaps Basilisk's integrator in for the fidelity's.
    """

    def fly() -> tuple[dict, bool]:
        """Fly 300 s of the IMU spacecraft beside the moving Moon.

        Returns:
            The run's datasets, and whether it ran the compiled integrator.
        """
        flown = _WithMovingMoon(ImuSpacecraft())
        flown.fidelity = fidelity
        datasets = flown.run(Guidance(), {}, duration_s=300.0)
        return datasets, runge_kutta.integrates_here(flown.vehicle.spacecraft)

    compiled, ran_compiled = fly()
    with monkeypatch.context() as patch:
        patch.setitem(scenario._FIDELITY, fidelity, _BASILISK[fidelity])
        basilisk, ran_compiled_instead = fly()

    assert ran_compiled, "the fidelity's own flight did not run the compiled integrator"
    assert not ran_compiled_instead, "the flight patched to Basilisk's integrator ran the compiled one"

    _assert_bit_identical(compiled, basilisk)


@pytest.mark.parametrize("fidelity", ["lo", "med"])
@pytest.mark.parametrize("vehicle", sorted(VEHICLES))
def test_a_step_of_the_compiled_integrator_makes_no_native_allocation(
    vehicle: str, fidelity: str, tmp_path: Path, commanding: type
) -> None:
    """Under the integrator's step, only the Basilisk functions it calls allocate, by their own doing.

    Args:
        vehicle: The vehicle's name in `VEHICLES`.
        fidelity: The fidelity, whose compiled integrator is held.
        tmp_path: The test's own temporary directory.
        commanding: The mock build class.
    """

    def fly(ticks: int) -> int:
        """Fly `ticks` ticks of the vehicle.

        Args:
            ticks: The number of ticks to fly.

        Returns:
            How many times the spacecraft was stepped.
        """
        flown = SCENARIOS["leo500"](VEHICLES[vehicle]())
        flown.fidelity = fidelity
        build = commanding({})
        flown.run(FswHost(build, flown.vehicle), {}, duration_s=ticks * build.period_s)
        return flown.vehicle.spacecraft.CallCounts

    assert_no_native_allocations_per_tick(
        fly,
        within="wise_dynamics::RungeKutta::integrate",
        excluding=_BASILISK_ALLOCATING_IN_A_STEP,
        ticks=100,
        directory=tmp_path,
    )


def test_a_missing_library_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading with no compiled integrator installed raises, saying to reinstall.

    Args:
        monkeypatch: Hides the library from the import system.
    """
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name.endswith("_runge_kutta_native") else find_spec(name, *args),
    )

    with pytest.raises(ImportError, match="_runge_kutta_native is not installed; reinstall wise-dynamics"):
        runge_kutta._load()


def test_a_build_fact_basilisk_does_not_record_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading under a Basilisk that records no instruction set raises, naming the fact.

    Args:
        monkeypatch: Gives Basilisk a record without the fact.
    """
    info: Any = Basilisk.getBuildInfo()
    del info["abi"]["target"]["instructionSet"]
    monkeypatch.setattr(Basilisk, "getBuildInfo", lambda: info)

    with pytest.raises(ImportError, match=r"'target.instructionSet': \('SSE2', None\)"):
        runge_kutta._load()


def test_a_library_built_against_another_basilisk_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading the library under a Basilisk of another source revision raises, naming both.

    Args:
        monkeypatch: Gives Basilisk another source revision.
    """
    monkeypatch.setattr(Basilisk, "getBuildInfo", lambda: {"artifact": {"sourceRevision": "0" * 40}})

    with pytest.raises(ImportError, match="built against Basilisk [0-9a-f]{40}, but Basilisk 0{40} is installed"):
        runge_kutta._load()


def test_the_library_reports_exactly_the_build_facts_held() -> None:
    """The library reports each held build fact, and no fact the refusal test below does not hold."""
    reported = sorted(json.loads(runge_kutta._LIBRARY.wd_abi()))

    assert reported == _BUILD_FACTS, f"the library reports {reported}"


@pytest.mark.parametrize("fact", _BUILD_FACTS)
def test_a_library_built_with_other_build_facts_than_basilisks_is_refused(
    fact: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading the library under a Basilisk recording any build fact other than the library's raises, naming it.

    Args:
        fact: The dotted key, in `Basilisk.getBuildInfo()["abi"]`, of the fact Basilisk records differently.
        monkeypatch: Gives Basilisk the other fact.
    """
    info: Any = Basilisk.getBuildInfo()
    *path, leaf = fact.split(".")
    recorded = info["abi"]
    for key in path:
        recorded = recorded[key]
    recorded[leaf] = f"{recorded[leaf]}-other" if isinstance(recorded[leaf], str) else recorded[leaf] + 1
    monkeypatch.setattr(Basilisk, "getBuildInfo", lambda: info)

    with pytest.raises(ImportError, match=f"'{fact}'"):
        runge_kutta._load()


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [
        (((0.0, 0.0), (0.5,)), (0.5, 0.5), (0.0, 0.5)),
        (((0.0, 0.0),), (0.5, 0.5), (0.0, 0.5)),
        (((0.0, 0.0), (0.5, 0.0)), (0.5, 0.5), (0.0,)),
        (((0.0, 0.5), (0.5, 0.0)), (0.5, 0.5), (0.0, 0.5)),
        (((0.5, 0.0), (0.5, 0.0)), (0.5, 0.5), (0.0, 0.5)),
        ((), (), ()),
    ],
    ids=["short row", "too few rows", "short c", "above the diagonal", "on the diagonal", "no stage"],
)
def test_a_tableau_that_is_not_an_explicit_method_is_refused(a: tuple, b: tuple, c: tuple) -> None:
    """A tableau with a short row or array, a coefficient on or above the diagonal, or no stage raises.

    Args:
        a: The stage coefficients.
        b: The weights.
        c: The nodes.
    """
    with pytest.raises(ValueError, match="tableau|row"):
        runge_kutta.Tableau(a=a, b=b, c=c)


def test_a_spacecraft_that_does_not_take_the_integrator_is_refused() -> None:
    """A spacecraft whose integration is synced to another's keeps its integrator, and installing says so."""
    primary, secondary = bsk_spacecraft.Spacecraft(), bsk_spacecraft.Spacecraft()
    primary.syncDynamicsIntegration(secondary)

    with pytest.raises(RuntimeError, match="did not take the compiled integrator"):
        runge_kutta.install(secondary, scenario._RK4)

    assert not runge_kutta.integrates_here(secondary), "the synced spacecraft integrates with the compiled integrator"


def _in_a_child(case: types.FunctionType, *arguments: object) -> subprocess.CompletedProcess[str]:
    """Run `case(*arguments)` in a fresh interpreter, so a library that crashes on it fails that case alone.

    The child imports the package the environment installs, as this process does: the repository root, which holds
    `tests`, goes after the installed packages, so the source checkout's `wise_dynamics` never shadows a pinned install.

    Args:
        case: A function of this module, whose result is JSON.
        *arguments: Its arguments, each JSON.

    Returns:
        The finished child: its exit code, its stderr, and the JSON of what `case` returned as its stdout's last line.
    """
    root = Path(__file__).resolve().parents[1]
    script = (
        f"import json, sys; sys.path.append({str(root)!r}); from {__name__} import {case.__name__} as case; "
        "print(json.dumps(case(*json.loads(sys.argv[1]))))"
    )
    return subprocess.run(
        [sys.executable, "-P", "-c", script, json.dumps(arguments)],
        capture_output=True,
        text=True,
        check=False,
        cwd=root,
        timeout=_CHILD_TIMEOUT_S,
    )


def _install_refusing(argument: str, value: int | None) -> dict[str, Any]:
    """Install on a fresh spacecraft with `argument` given `value` and every other argument valid.

    Args:
        argument: The argument of the library's install that is refused.
        value: Its refused value.

    Returns:
        What the install returned, as `installed`, and whether the spacecraft then integrates here, as
        `integrates_here`.
    """
    craft = bsk_spacecraft.Spacecraft()
    arguments: dict[str, Any] = {
        "dynamics": runge_kutta._address(craft),
        "stages": 1,
        "a": (ctypes.c_double * 1)(0.0),
        "b": (ctypes.c_double * 1)(1.0),
        "c": (ctypes.c_double * 1)(0.0),
    }
    arguments[argument] = value
    installed = runge_kutta._LIBRARY.wd_install_runge_kutta(*arguments.values())
    return {"installed": installed, "integrates_here": runge_kutta.integrates_here(craft)}


@pytest.mark.parametrize(
    ("argument", "value"),
    [("dynamics", None), ("stages", 0), ("a", None), ("b", None), ("c", None), ("stages", 2**64 - 1)],
    ids=["dynamics", "no stage", "a", "b", "c", "more stages than a vector holds"],
)
def test_the_library_refuses_a_null_argument_and_a_tableau_it_cannot_build(argument: str, value: int | None) -> None:
    """Installing with a null address or array, no stage, or a tableau it cannot build returns null.

    The spacecraft's integrator is left alone.

    Args:
        argument: The argument of the library's install that is refused.
        value: Its refused value.
    """
    child = _in_a_child(_install_refusing, argument, value)

    assert child.returncode == 0, (
        f"install with {argument} refused ended its process with {child.returncode}: {child.stderr}"
    )
    refused = json.loads(child.stdout.splitlines()[-1])
    assert refused["installed"] is None, f"install with {argument} refused did not return null: {refused['installed']}"
    assert not refused["integrates_here"], f"install with {argument} refused still gave the compiled integrator"


def _integrates_here_with_no_integrator() -> bool:
    """Whether a spacecraft whose integrator is null integrates here.

    Returns:
        The library's answer.
    """
    craft = bsk_spacecraft.Spacecraft()
    craft.integrator = None
    return runge_kutta.integrates_here(craft)


def test_a_spacecraft_with_no_integrator_does_not_integrate_here() -> None:
    """A spacecraft whose integrator is null answers no, without the library reading through the null."""
    child = _in_a_child(_integrates_here_with_no_integrator)

    assert child.returncode == 0, f"asking with no integrator ended its process with {child.returncode}: {child.stderr}"
    assert not json.loads(child.stdout.splitlines()[-1]), (
        "a spacecraft with no integrator integrates with the compiled one"
    )


def _a_null_address_integrates_here() -> bool:
    """Whether the library says a null address integrates with the compiled integrator.

    Returns:
        The library's answer.
    """
    return runge_kutta._LIBRARY.wd_integrates_here(None)


def test_the_library_says_a_null_address_integrates_with_nothing() -> None:
    """Asking the library whether a null address integrates with the compiled integrator says no."""
    child = _in_a_child(_a_null_address_integrates_here)

    assert child.returncode == 0, (
        f"asking about a null address ended its process with {child.returncode}: {child.stderr}"
    )
    assert not json.loads(child.stdout.splitlines()[-1]), "a null address integrates with the compiled integrator"


@pytest.mark.parametrize(
    "call",
    [lambda craft: runge_kutta.install(craft, scenario._RK4), runge_kutta.integrates_here],
    ids=["install", "integrates_here"],
)
def test_anything_but_a_spacecraft_is_refused(call: Callable[[Any], Any]) -> None:
    """Installing on, or asking about, a Basilisk object that is not a `Spacecraft` raises, before its address is read.

    Args:
        call: Installs on, or asks about, its argument.
    """
    with pytest.raises(TypeError, match="takes a Basilisk Spacecraft, not GravBodyData"):
        call(gravityEffector.GravBodyData())

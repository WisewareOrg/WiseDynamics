"""Enables pytest's own `pytester` fixture and shares test-only fixtures."""

import functools
import importlib
import sys
import textwrap
import threading
import types
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from Basilisk.architecture import messaging, sysModel

from wise_dynamics.basilisk import FswHost
from wise_dynamics.basilisk._thread_state import ThreadStateHold

pytest_plugins = ["pytester"]


def _traced_on_entry[M: sysModel.SysModel](reset: Callable[[M, int], None]) -> Callable[[M, int], None]:
    """Wrap a module's `Reset` so the thread Basilisk runs it on has the tracer of the run's coverage measurement.

    Basilisk runs a simulation on a thread it starts itself, which coverage.py's tracer is not installed on, so
    the Python a simulation calls back into would count as unreached whatever the tests assert about it.

    Args:
        reset: The module's `Reset`.

    Returns:
        `reset`, called after the thread's trace function is set to `threading`'s, which is `None` when nothing traces.
    """

    @functools.wraps(reset)
    def traced(module: M, CurrentSimNanos: int) -> None:  # noqa: N803 -- the keyword Basilisk's SysModel.Reset names
        """Install the trace function, then reset the module.

        Args:
            module: The module being reset.
            CurrentSimNanos: The reset time, in nanoseconds.
        """
        sys.settrace(threading.gettrace())
        reset(module, CurrentSimNanos)

    return traced


@pytest.fixture(autouse=True)
def _trace_the_simulation_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the coverage measurement see the Python a simulation's own thread calls.

    Args:
        monkeypatch: Wraps the `Reset` of each module Basilisk calls first on that thread.
    """
    for module in (ThreadStateHold, FswHost):
        monkeypatch.setattr(module, "Reset", _traced_on_entry(module.Reset))


@pytest.fixture
def make_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[Callable[[str], types.ModuleType]]:
    """Build a one-module package under `tmp_path`, importable and named uniquely for the test.

    Its `sys.modules` entries are removed at teardown.

    Args:
        tmp_path: The test's temporary directory.
        monkeypatch: Puts `tmp_path` on `sys.path` for the test.
        request: Names the package after the requesting test.

    Yields:
        Callable[[str], types.ModuleType]: Takes the module's source, returns the imported package.
    """
    name = f"pkg_{request.node.name}"
    monkeypatch.syspath_prepend(str(tmp_path))

    def make(source: str) -> types.ModuleType:
        """Write the package with one module, `mod`, holding `source`, and import it.

        Args:
            source: The module's source.

        Returns:
            The imported package.
        """
        package_dir = tmp_path / name
        package_dir.mkdir()
        (package_dir / "__init__.py").write_text("")
        (package_dir / "mod.py").write_text(textwrap.dedent(source))
        return importlib.import_module(name)

    yield make
    for key in [k for k in sys.modules if k == name or k.startswith(f"{name}.")]:
        del sys.modules[key]


class _Commanding:
    """A build returning `commands` at each of its first `ticks` ticks, `{}` after.

    It counts the ticks it has run in `ticked`.

    Attributes:
        period_s: The build's period, in seconds.
    """

    period_s = 0.5

    def __init__(self, commands: Mapping[str, Any], ticks: int | None = None) -> None:
        """Set the commands and for how many ticks they are returned.

        Args:
            commands: What each of the first `ticks` ticks returns.
            ticks: The ticks returning `commands`, every tick when `None`; later ticks return `{}`.
        """
        self.commands = commands
        self.ticks = ticks
        self.ticked = 0

    def boot(self) -> None:
        """Start, with nothing to do."""

    def tick(self, t_ns: int, messages_by_role: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return `commands` for the first `ticks` ticks, `{}` after.

        Args:
            t_ns: The tick's simulation time, in nanoseconds.
            messages_by_role: The vehicle's readings by role.

        Returns:
            The tick's commands.
        """
        self.ticked += 1
        return self.commands if self.ticks is None or self.ticked <= self.ticks else {}


@pytest.fixture
def commanding() -> type[_Commanding]:
    """The mock build that commands what it is given, for a host test or a vehicle's.

    Returns:
        The class: `commanding(commands, ticks=None)` returns `commands` at each of its first
        `ticks` ticks, every tick when `ticks` is `None`, and `{}` after; `ticked` counts its
        ticks.
    """
    return _Commanding


def _torque(value: float) -> messaging.ArrayMotorTorqueMsgPayload:
    """An `ArrayMotorTorqueMsgPayload` whose first torque is `value`.

    Args:
        value: The first wheel's torque, in N*m.

    Returns:
        The payload.
    """
    payload = messaging.ArrayMotorTorqueMsgPayload()
    payload.motorTorque = [value] + [0.0] * (messaging.MAX_EFF_CNT - 1)
    return payload


@pytest.fixture
def torque() -> Callable[[float], Any]:
    """Builds a wheel torque command.

    Returns:
        A function taking the first wheel's torque, in N*m, and giving the
        `ArrayMotorTorqueMsgPayload` that commands it.
    """
    return _torque

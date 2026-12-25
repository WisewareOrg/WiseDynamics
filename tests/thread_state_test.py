"""`ThreadStateHold`: the thread state is taken once, given back once, and given back where it was taken."""

import threading
from typing import NamedTuple
from unittest import mock

import pytest

from wise_dynamics.basilisk import _thread_state
from wise_dynamics.basilisk._thread_state import ThreadStateHold

STATE = 7


class _Interpreter(NamedTuple):
    """The two interpreter calls the hold makes, each a mock noting its calls.

    Attributes:
        ensure: Takes the state, and returns `STATE`.
        release: Gives a state back.
    """

    ensure: mock.Mock
    release: mock.Mock


@pytest.fixture
def interpreter(monkeypatch: pytest.MonkeyPatch) -> _Interpreter:
    """Swap mocks in for the interpreter's calls, which would change the test thread's own state.

    Args:
        monkeypatch: Swaps the calls the hold makes.

    Returns:
        The mocks.
    """
    calls = _Interpreter(ensure=mock.Mock(return_value=STATE), release=mock.Mock())
    monkeypatch.setattr(_thread_state, "_gil_ensure", calls.ensure)
    monkeypatch.setattr(_thread_state, "_gil_release", calls.release)
    return calls


def test_a_second_reset_takes_no_second_thread_state(interpreter: _Interpreter) -> None:
    """A reset after the first leaves the one state taken.

    Args:
        interpreter: The mocks of the interpreter's calls.
    """
    hold = ThreadStateHold()

    hold.Reset(0)
    hold.Reset(1)

    interpreter.ensure.assert_called_once_with()


def test_the_thread_state_taken_is_the_one_given_back_once(interpreter: _Interpreter) -> None:
    """Giving back twice gives back the state taken, the first time only.

    Args:
        interpreter: The mocks of the interpreter's calls.
    """
    hold = ThreadStateHold()
    hold.Reset(0)

    hold.UpdateState(1)
    hold.UpdateState(2)

    interpreter.release.assert_called_once_with(STATE)


def test_giving_back_with_nothing_taken_gives_nothing_back(interpreter: _Interpreter) -> None:
    """A give-back before any reset releases nothing.

    Args:
        interpreter: The mocks of the interpreter's calls.
    """
    hold = ThreadStateHold()

    hold.UpdateState(0)

    interpreter.release.assert_not_called()


def test_the_thread_state_is_given_back_only_on_the_thread_that_took_it() -> None:
    """Giving the held thread state back on another thread than the one that took it raises."""
    hold = ThreadStateHold()
    taken = threading.Thread(target=hold.Reset, args=(0,))
    taken.start()
    taken.join()

    with pytest.raises(RuntimeError, match="another thread"):
        hold.UpdateState(0)

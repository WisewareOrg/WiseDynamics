"""`ThreadStateHold`: the thread state is taken once and given back once, however often it is asked."""

import pytest

from wise_dynamics.basilisk import _thread_state
from wise_dynamics.basilisk._thread_state import ThreadStateHold


def test_the_thread_state_is_taken_once_and_given_back_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reset after the first takes nothing more, and a give-back with nothing taken gives nothing.

    Args:
        monkeypatch: Swaps calls that count themselves in for the interpreter's own.
    """
    taken: list[int] = []
    given: list[int] = []
    monkeypatch.setattr(_thread_state, "_gil_ensure", lambda: taken.append(1) or len(taken))
    monkeypatch.setattr(_thread_state, "_gil_release", given.append)
    hold = ThreadStateHold()

    hold.UpdateState(0)
    assert given == [], "a state was given back before one was taken"

    hold.Reset(0)
    hold.Reset(1)
    assert taken == [1], f"the state was taken {len(taken)} times"

    hold.UpdateState(2)
    hold.UpdateState(3)
    assert given == [1], f"the state was given back as {given}"

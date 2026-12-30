"""`ThreadStateHold`: the thread state is taken once, given back once, and given back where it was taken."""

import threading
from unittest import mock

import pytest

from wise_dynamics.basilisk import _thread_state
from wise_dynamics.basilisk._thread_state import ThreadStateHold

STATE = 7


class TestThreadStateHold:
    """A hold whose two interpreter calls are mocks, since the real ones would change the test thread's own state.

    Attributes:
        ensure: Takes the state, and returns `STATE`.
        release: Gives a state back.
        hold: The hold under test, holding nothing yet.
    """

    ensure: mock.Mock
    release: mock.Mock
    hold: ThreadStateHold

    @pytest.fixture(autouse=True)
    def _set_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Swap the mocks in for the interpreter's calls, and make the hold.

        Args:
            monkeypatch: Swaps the calls the hold makes.
        """
        self.ensure = mock.Mock(return_value=STATE)
        self.release = mock.Mock()
        monkeypatch.setattr(_thread_state, "_gil_ensure", self.ensure)
        monkeypatch.setattr(_thread_state, "_gil_release", self.release)
        self.hold = ThreadStateHold()

    def test_a_second_reset_takes_no_second_thread_state(self) -> None:
        """A reset after the first leaves the one state taken."""
        self.hold.Reset(0)
        self.hold.Reset(1)

        self.ensure.assert_called_once_with()

    def test_the_thread_state_taken_is_the_one_given_back_once(self) -> None:
        """Giving back twice gives back the state taken, the first time only."""
        self.hold.Reset(0)

        self.hold.UpdateState(1)
        self.hold.UpdateState(2)

        self.release.assert_called_once_with(STATE)

    def test_giving_back_with_nothing_taken_gives_nothing_back(self) -> None:
        """A give-back before any reset releases nothing."""
        self.hold.UpdateState(0)

        self.release.assert_not_called()

    def test_the_thread_state_is_given_back_only_on_the_thread_that_took_it(
        self,
    ) -> None:
        """Giving the held thread state back on another thread than the one that took it raises."""
        taken = threading.Thread(target=self.hold.Reset, args=(0,))
        taken.start()
        taken.join()

        with pytest.raises(RuntimeError, match="another thread"):
            self.hold.UpdateState(0)

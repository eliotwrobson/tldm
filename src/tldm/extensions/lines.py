"""
Line-oriented progress for log files and consoles without cursor control.
"""

from collections.abc import Iterable
from typing import Any, TypeVar

from ..std import tldm as std_tldm
from ..utils import get_ema_func

T = TypeVar("T")


class LineTldm(std_tldm[T]):
    """
    Print each progress update on its own line instead of redrawing a bar.

    Accepts the same parameters as `tldm`. Since printed lines cannot be erased:

    - `mininterval` defaults to 10 seconds, and also limits `refresh()` (and so
      `set_postfix()`, `set_description()`, etc.). Call `display()` to always print.
    - `leave=False` skips the final line.
    - `position` has no effect.
    """

    def __init__(
        self,
        iterable: Iterable[T] | None = None,
        *args: Any,
        mininterval: float = 10.0,
        **kwargs: Any,
    ) -> None:
        kwargs["gui"] = True  # don't create the in-place status printer
        self._last_line_t = 0.0
        self._last_state: tuple[Any, ...] | None = None
        super().__init__(iterable, *args, mininterval=mininterval, **kwargs)
        if not self.disable and self.delay <= 0:
            with self.get_lock():
                self.display()

    def _state(self) -> tuple[Any, ...]:
        """Everything displayed other than timing estimates."""
        return (
            self.n,
            self.total,
            self.desc,
            str(self.postfix),
            self.metrics_fmt,
            self.throughput_fmt,
            self.timings_fmt,
        )

    def display(self, msg: str | None = None, pos: int | None = None) -> bool:
        self.fp.write(f"{self if msg is None else msg}\n")
        getattr(self.fp, "flush", lambda: None)()
        self._last_line_t = self._time()
        self._last_state = self._state()
        return True

    def refresh(self, nolock: bool = False, lock_args: tuple | None = None) -> None:
        # `update()` measures `mininterval` from just before the previous line was
        # printed, so allow some tolerance to avoid skipping every other line
        if self._time() - self._last_line_t >= 0.9 * self.mininterval:
            super().refresh(nolock=nolock, lock_args=lock_args)

    def clear(self, nolock: bool = False) -> None:
        """There is no live line to erase."""

    def _display_final_bar(self) -> None:
        with self._lock:
            self._ema_dt = get_ema_func(self.smoothing)  # show the overall rate
            if self._state() != self._last_state:
                self.display()

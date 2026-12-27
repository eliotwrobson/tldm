"""
Animated spinner for tasks whose progress cannot be measured.
"""

from threading import Event, Thread
from typing import Any

from ..std import tldm as std_tldm


class SpinnerTldm(std_tldm):
    """
    Spinner which keeps moving, without needing any calls to `update()`.

    Intended to be used as a context manager around a blocking call. The final
    line shows whether the block succeeded or raised. The animation is skipped
    when the output is not a terminal.
    """

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    ASCII_FRAMES = "|/-\\"
    FRAME_INTERVAL = 0.1

    def __init__(self, desc: str | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("bar_format", "{spinner} {desc}{elapsed}{postfix}")
        self._stop = Event()
        super().__init__(desc=f"{desc}: " if desc else None, **kwargs)
        if not self.disable and getattr(self.fp, "isatty", lambda: False)():
            Thread(target=self._animate, name="tldm_spinner", daemon=True).start()

    def _animate(self) -> None:
        interval = self.delay
        while not self._stop.wait(interval):
            interval = max(self.mininterval, 0.01)
            with self._lock:
                if self._stop.is_set():  # closed while waiting for the lock
                    return
                # let `close()` know that something has been displayed
                self.last_print_t = max(self._time(), self.start_t + self.delay)
                self.display()

    @property
    def format_dict(self) -> dict[str, Any]:
        d = super().format_dict
        if self.disable:  # closed
            marks = "x+" if d["ascii"] else "✗✓"
            d["spinner"] = marks[not self._close_with_exception]
        else:
            frames = self.ASCII_FRAMES if d["ascii"] else self.FRAMES
            d["spinner"] = frames[int(d["elapsed"] / self.FRAME_INTERVAL) % len(frames)]
        return d

    def close(self) -> None:
        # no need to join: `_animate` checks this again after acquiring the lock
        self._stop.set()
        super().close()


def tspinner(desc: str | None = None, **tldm_kwargs: Any) -> SpinnerTldm:
    """
    Show an animated spinner while a block of code runs.

    >>> with tspinner("Building wheel"):
    ...     build()
    """
    return SpinnerTldm(desc, **tldm_kwargs)

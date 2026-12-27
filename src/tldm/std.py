"""
Customisable progressbar decorator for iterators.
Includes a default `range` iterator printing to `stderr`.
"""

import copy
import signal
import sys
from collections import OrderedDict, defaultdict, deque
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, suppress
from datetime import UTC, datetime, timedelta
from functools import total_ordering
from multiprocessing import RLock
from numbers import Number, Real
from operator import length_hint
from threading import RLock as TRLock
from time import process_time, time
from typing import Any, ClassVar, Generic, Literal, Protocol, Self, TextIO, TypeVar, cast
from warnings import warn
from weakref import WeakSet

from tldm.utils import (
    OSC_PROGRESS_CLEAR,
    CallbackIOWrapper,
    DisableOnWriteError,
    TldmWarning,
    _is_ascii,
    _resize_signal_handler,
    _screen_shape_wrapper,
    _supports_unicode,
    format_interval,
    format_meter,
    format_num,
    get_ema_func,
    get_status_printer,
    known_length,
)

from ._monitor import TMonitor


def _default_timing_stats() -> dict[str, float | int | None]:
    return {
        "count": 0,
        "last": 0.0,
        "avg": 0.0,
        "total": 0.0,
        "cpu_last": None,
        "cpu_avg": None,
        "cpu_total": None,
    }


# TODO remove some of these errors and put them in a separate file
class TldmTypeError(TypeError):
    pass


class TldmKeyError(KeyError):
    pass


class TldmMonitorWarning(Warning):
    """tldm monitor errors which do not affect external functionality"""

    pass


# TODO Move lock related stuff to a separate file as well


class _LockType(AbstractContextManager, Protocol):
    def acquire(self, blocking: bool = ..., timeout: float = ..., /) -> bool: ...
    def release(self) -> None: ...


class TldmDefaultWriteLock:
    """
    Provide a default write lock for thread and multiprocessing safety.
    Works only on platforms supporting `fork` (so Windows is excluded).
    You must initialise a `tldm` or `TldmDefaultWriteLock` instance
    before forking in order for the write lock to work.
    On Windows, you need to supply the lock from the parent to the children as
    an argument to joblib or the parallelism lib you use.
    """

    # global thread lock so no setup required for multithreading.
    # NB: Do not create multiprocessing lock as it sets the multiprocessing
    # context, disallowing `spawn()`/`forkserver()`
    th_lock: ClassVar[_LockType] = TRLock()
    mp_lock: ClassVar[_LockType | None]

    def __init__(self) -> None:
        # Create global parallelism locks to avoid racing issues with parallel
        # bars works only if fork available (Linux/MacOSX, but not Windows)
        cls = type(self)
        root_lock = cls.th_lock
        if root_lock is not None:
            root_lock.acquire()
        cls.create_mp_lock()
        self.locks = [lk for lk in [cls.mp_lock, cls.th_lock] if lk is not None]
        if root_lock is not None:
            root_lock.release()

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        """Acquire every lock, or none of them. Returns whether it succeeded."""
        acquired: list[_LockType] = []
        for lock in self.locks:
            if not lock.acquire(*args, **kwargs):
                for held in reversed(acquired):
                    held.release()
                return False
            acquired.append(lock)
        return True

    def release(self) -> None:
        # Release in inverse order of acquisition
        for lock in reversed(self.locks):
            lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *args: Any) -> None:
        self.release()

    @classmethod
    def create_mp_lock(cls) -> None:
        if not hasattr(cls, "mp_lock"):
            try:
                cls.mp_lock = RLock()
            except OSError:  # pragma: no cover
                cls.mp_lock = None


class _InstanceSet(WeakSet):
    """
    `WeakSet` which iterates over a copy, like in Python 3.14+.

    The garbage collector may close an abandoned bar (hence removing it) during any
    iteration. This happens in the same thread, so holding the lock does not help.
    """

    def __iter__(self) -> Iterator[Any]:
        for ref in self.data.copy():  # ty: ignore[missing-attribute]
            if (item := ref()) is not None:
                yield item


# TODO add typevar the way the tldm types are set up
T = TypeVar("T")


@total_ordering
class tldm(Generic[T]):
    """
    Decorate an iterable object, returning an iterator which acts exactly
    like the original iterable, but prints a dynamically updating
    progressbar every time a value is requested.

    Parameters
    ----------
    iterable  : iterable, optional
        Iterable to decorate with a progressbar.
        Leave blank to manually manage the updates.
    desc  : str, optional
        Prefix for the progressbar.
    total  : int or float, optional
        The number of expected iterations. If unspecified,
        len(iterable) is used if possible. If float("inf") or as a last
        resort, only basic progress statistics are displayed
        (no ETA, no progressbar).
        If `gui` is True and this parameter needs subsequent updating,
        specify an initial arbitrary large positive number,
        e.g. 9e9.
    leave  : bool, optional
        If [default: True], keeps all traces of the progressbar
        upon termination of iteration.
        If `None`, will leave only if `position` is `0`.
    file  : `io.TextIOWrapper` or `io.StringIO`, optional
        Specifies where to output the progress messages
        (default: sys.stderr). Uses `file.write(str)` and `file.flush()`
        methods.
    ncols  : int, optional
        The width of the entire output message. If specified,
        dynamically resizes the progressbar to stay within this bound.
        If unspecified, attempts to use environment width. The
        fallback is a meter width of 10 and no limit for the counter and
        statistics. If 0, will not print any meter (only stats).
    mininterval  : float, optional
        Minimum progress display update interval [default: 0.1] seconds.
    maxinterval  : float, optional
        Maximum progress display update interval [default: 10] seconds.
        Automatically adjusts `miniters` to correspond to `mininterval`
        after long display update lag. Only works if `dynamic_miniters`
        or monitor thread is enabled.
    miniters  : int or float, optional
        Minimum progress display update interval, in iterations.
        If 0 and `dynamic_miniters`, will automatically adjust to equal
        `mininterval` (more CPU efficient, good for tight loops).
        If > 0, will skip display of specified number of iterations.
        Tweak this and `mininterval` to get very efficient loops.
        If your progress is erratic with both fast and slow iterations
        (network, skipping items, etc) you should set miniters=1.
    ascii  : bool or str, optional
        If unspecified or False, use unicode (smooth blocks) to fill
        the meter. The fallback is to use ASCII characters " 123456789#".
    disable  : bool, optional
        Whether to disable the entire progressbar wrapper
        [default: False]. If set to None, disable on non-TTY.
    unit  : str, optional
        String that will be used to define the unit of each iteration
        [default: it].
    unit_scale  : bool or int or float, optional
        If 1 or True, the number of iterations will be reduced/scaled
        automatically and a metric prefix following the
        International System of Units standard will be added
        (kilo, mega, etc.) [default: False]. If any other non-zero
        number, will scale `total` and `n`.
    dynamic_ncols  : bool, optional
        If set, constantly alters `ncols` and `nrows` to the
        environment (allowing for window resizes) [default: False].
    smoothing  : float, optional
        Exponential moving average smoothing factor for speed estimates
        (ignored in GUI mode). Ranges from 0 (average speed) to 1
        (current/instantaneous speed) [default: 0.3].
    eta_smoothing  : float, optional
        Exponential moving average smoothing factor for ETA display only.
        Uses the raw ETA estimate as input and smooths the displayed
        remaining time. Ranges from 0 (disabled) to 1 (fully reactive)
        [default: 0].
    bar_format  : str, optional
        Specify a custom bar string formatting. May impact performance.
        [default: '{l_bar}{bar}{r_bar}'], where
        l_bar='{desc}: {percentage:3.0f}%|' and
        r_bar='| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, '
            '{rate_fmt}{postfix}]'
        Possible vars: l_bar, bar, r_bar, n, n_fmt, total, total_fmt,
            percentage, elapsed, elapsed_s, ncols, nrows, desc, unit,
            rate, rate_fmt, rate_noinv, rate_noinv_fmt,
            rate_inv, rate_inv_fmt, postfix, unit_divisor,
            remaining, remaining_s, eta.
        Note that a trailing ": " is automatically removed after {desc}
        if the latter is empty.
    initial  : int or float, optional
        The initial counter value. Useful when restarting a progress
        bar [default: 0]. If using float, consider specifying `{n:.3f}`
        or similar in `bar_format`, or specifying `unit_scale`.
    complete_bar_on_early_finish  : bool, optional
        If True, complete the bar when closing early without errors
        and a total is known. [default: False].
    position  : int, optional
        Specify the line offset to print this bar (starting from 0)
        Automatic if unspecified.
        Useful to manage multiple bars at once (eg, from threads).
    postfix  : dict or *, optional
        Specify additional stats to display at the end of the bar.
        Calls `set_postfix(**postfix)` if possible (dict).
    unit_divisor  : float, optional
        [default: 1000], ignored unless `unit_scale` is True.
    lock_args  : tuple, optional
        Passed to `refresh` for intermediate output
        (initialisation, iterating, and updating).
    nrows  : int, optional
        The screen height. If specified, hides nested bars outside this
        bound. If unspecified, attempts to use environment height.
        The fallback is 20.
    colour  : str, optional
        Bar colour (e.g. 'green', '#00ff00').
    delay  : float, optional
        Don't display until [default: 0] seconds have elapsed.
    cpu_time  : bool, optional
        If True, track process CPU time in addition to wall-clock time
        and expose `cpu_elapsed` and `cpu_elapsed_s` for custom
        `bar_format` strings. Wall-clock timing still drives ETA,
        elapsed, and rate calculations. [default: False].
    title  : bool, optional
        If True, also show progress in the terminal's title or taskbar, if it
        supports the OSC 9;4 escape sequence [default: False].
    metric_window  : int, optional
        If set, display numeric values passed to `set_metrics` and
        `set_throughput` as an average over this many calls.
    summary  : bool, optional
        If True, print a one-line summary of metrics and timings after the bar
        is closed [default: False].
    rate_format  : str, optional
        Format specifier for the displayed rate, e.g. "5.0f" for no decimals.
        Ignored if `unit_scale` is True [default: "5.2f"].
    gui  : bool, optional
        Internal: set by subclasses which draw the bar themselves instead of
        redrawing a terminal line [default: False].

    Returns
    -------
    out  : decorated iterator.
    """

    monitor_interval: ClassVar[float] = 10  # set to 0 to disable the thread
    monitor: ClassVar[TMonitor | None] = None
    _instances: ClassVar[WeakSet["tldm"]] = _InstanceSet()
    _lock: ClassVar[TldmDefaultWriteLock]
    _resize_handler_registered: ClassVar[bool] = False

    registered_classes: ClassVar[set[type["tldm"]]] = set()

    def _register(self, position: int | None) -> None:
        """Start tracking this (enabled) bar, and set its position."""
        cls = type(self)
        tldm.registered_classes.add(cls)
        with cls.get_lock():  # also constructs lock if non-existent
            # mark fixed positions as negative
            self.pos = self._get_free_pos(self) if position is None else -position
            cls._instances.add(self)
            # create monitoring thread
            if cls.monitor_interval and (cls.monitor is None or not cls.monitor.report()):
                try:
                    cls.monitor = TMonitor(cls, cls.monitor_interval)
                except Exception as e:  # pragma: nocover
                    warn(
                        "tldm:disabling monitor support (monitor_interval = 0) due to:\n" + str(e),
                        TldmMonitorWarning,
                        stacklevel=4,
                    )
                    cls.monitor_interval = 0

    @classmethod
    def _get_free_pos(cls, instance: "tldm | None" = None) -> int:
        """Skips specified instance."""
        positions = {
            abs(inst.pos)
            for inst in cls._instances
            if inst is not instance and hasattr(inst, "pos")
        }
        return min(set(range(len(positions) + 1)).difference(positions))

    @classmethod
    def _decr_instances(cls, instance: "tldm") -> None:
        """
        Remove from list and reposition another unfixed bar
        to fill the new gap.

        This means that by default (where all nested bars are unfixed),
        order is not maintained but screen flicker/blank space is minimised.
        """
        with cls._lock:
            with suppress(KeyError):
                # py2: maybe magically removed already
                cls._instances.remove(instance)
            # if not instance.gui:  # pragma: no cover
            #     raise
            # else:

            last = (instance.nrows or 20) - 1
            # find unfixed (`pos >= 0`) overflow (`pos >= nrows - 1`)
            instances = list(filter(lambda i: hasattr(i, "pos") and last <= i.pos, cls._instances))
            # set first found to current `pos`
            if instances:
                inst = min(instances, key=lambda i: i.pos)
                inst.clear(nolock=True)
                inst.pos = abs(instance.pos)
            else:
                # renumber remaining bars with positions below this bar so
                # they maintain their positions
                apos = abs(instance.pos)
                readjust = [
                    (inst.pos, inst)
                    for inst in cls._instances
                    if not inst.disable and abs(getattr(inst, "pos", apos)) > apos
                ]
                for pos, inst in sorted(readjust, key=lambda pi: -abs(pi[0])):
                    newpos = inst.pos + (1 if pos < 0 else -1)
                    if newpos == 0 and inst.leave is None:
                        # any bars now moving to pos=0 should not be left on
                        # screen if `leave` was set to `None`.
                        inst.leave = False
                    if not inst.leave:
                        # Clear the old position before moving the bar so we
                        # don't leave any artefacts on screen.
                        inst.clear(nolock=True)
                    inst.pos = newpos
                    if not inst.gui:
                        inst.display()

    @classmethod
    def write(
        cls,
        s: str,
        file: TextIO | None = None,
        end: str = "\n",
        nolock: bool = False,
        flush: bool = False,
    ) -> None:
        """Print a message via tldm (without overlap with bars)."""
        fp = file if file is not None else sys.stdout
        if fp is None:
            return
        with cls.external_write_mode(file=file, nolock=nolock):
            # Write the message
            fp.write(s)
            fp.write(end)
            if flush:
                fp.flush()

    @classmethod
    def print(
        cls,
        *values: Any,
        file: TextIO | None = None,
        sep: str = " ",
        end: str = "\n",
        nolock: bool = False,
        flush: bool = False,
    ) -> None:
        """Print several heterogeneous values via tldm (without overlap with bars)."""
        cls.write(sep.join(f"{v}" for v in values), file=file, end=end, nolock=nolock, flush=flush)

    @classmethod
    @contextmanager
    def external_write_mode(
        cls, file: TextIO | None = None, nolock: bool = False
    ) -> Generator[None]:
        """
        Disable tldm within context and refresh tldm when exits.
        Useful when writing to standard output stream
        """
        fp = file if file is not None else sys.stdout

        if not nolock:
            cls.get_lock().acquire()
        inst_cleared = []
        try:
            # Clear all bars
            for inst in getattr(cls, "_instances", []):
                # Clear instance if in the target output file
                # or if write output + tldm output are both either
                # sys.stdout or sys.stderr (because both are mixed in terminal)
                if (
                    hasattr(inst, "start_t")
                    and not inst.gui
                    and (
                        inst.fp == fp or all(f in (sys.stdout, sys.stderr) for f in (fp, inst.fp))
                    )
                ):
                    inst.clear(nolock=True)
                    inst_cleared.append(inst)
            yield
        finally:
            try:
                # Force refresh display of bars we cleared
                for inst in inst_cleared:
                    inst.refresh(nolock=True)
            finally:
                if not nolock:
                    cls._lock.release()

    @classmethod
    def set_lock(cls, lock: TldmDefaultWriteLock) -> None:
        """Set the global lock."""
        cls._lock = lock

    @classmethod
    def _register_resize_handler(cls) -> None:
        """Register SIGWINCH handler for dynamic ncols support (called once)."""
        if tldm._resize_handler_registered:
            return
        # Some systems, like Windows, do not have SIGWINCH, and handlers can only be
        # set from the main thread (in which case, a later bar may succeed)
        with suppress(AttributeError, ValueError):
            previous = signal.getsignal(signal.SIGWINCH)

            def handler(signalnum: int, frame: Any) -> None:
                _resize_signal_handler(signalnum, frame)
                if callable(previous):
                    previous(signalnum, frame)

            signal.signal(signal.SIGWINCH, handler)
            tldm._resize_handler_registered = True

    @classmethod
    def get_lock(cls) -> TldmDefaultWriteLock:
        """Get the global lock. Construct it if it does not exist."""
        if not hasattr(cls, "_lock"):
            cls._lock = TldmDefaultWriteLock()
        return cls._lock

    # Type annotations for instance variables
    disable: bool | None
    gui: bool = False

    def __init__(
        self,
        iterable: Iterable[T] | None = None,
        desc: str | None = None,
        total: int | float | None = None,
        leave: bool | None = True,
        file: TextIO | None = None,
        ncols: int | None = None,
        mininterval: float = 0.1,
        maxinterval: float = 10.0,
        miniters: int | float | None = None,
        ascii: bool | str | None = None,
        disable: bool | None = False,
        unit: str = "it",
        unit_scale: bool | int | float = False,
        dynamic_ncols: bool = False,
        smoothing: float = 0.3,
        eta_smoothing: float = 0.0,
        bar_format: str | None = None,
        initial: float | int = 0,
        position: int | None = None,
        postfix: Any = None,
        unit_divisor: int = 1000,
        lock_args: tuple | None = None,
        nrows: int | None = None,
        colour: str | None = None,
        delay: float = 0.0,
        title: bool = False,
        cpu_time: bool = False,
        metric_window: int | None = None,
        summary: bool = False,
        complete_bar_on_early_finish: bool = False,
        rate_format: str = "5.2f",
        gui: bool = False,
    ) -> None:
        """see tldm.tldm for arguments"""

        # NOTE must set this here first to avoid issues with changing sys.stderr
        if file is None:
            file = sys.stderr
            if file is None:  # no console, e.g. `pythonw` or a windowed PyInstaller app
                disable = True

        file = cast(TextIO, DisableOnWriteError(file, tldm_instance=self))

        if disable is None and hasattr(file, "isatty"):
            disable = not file.isatty()

        self.gui = gui
        self.desc = desc or ""
        self._raw_desc = False
        self.postfix = None
        self.metric_window = metric_window
        self._time = time
        self.cpu_time = cpu_time
        self._cpu_time = process_time if cpu_time else None

        if total is None and iterable is not None:
            total = known_length(iterable) or None

        if disable:
            self.iterable = iterable
            self.disable = disable
            # never displayed, so avoid the lock (which other processes may hold)
            self.pos = 0 if position is None else -position
            self.n = initial
            self.total = total
            self.leave = leave
            # metrics and timings are still recorded when nothing is displayed
            self._reset_stats()
            self._reset_timers()
            return

        # Preprocess the arguments
        keep_original_size = ncols is not None, nrows is not None
        force_dynamic_ncols_update = dynamic_ncols
        dynamic_ncols_func = None
        if (
            (ncols is None or nrows is None) and (file in (sys.stderr, sys.stdout))
        ) or force_dynamic_ncols_update:
            dynamic_ncols_func = _screen_shape_wrapper()
            if force_dynamic_ncols_update and dynamic_ncols_func:
                keep_original_size = False, False
                ncols, nrows = dynamic_ncols_func(file)
            else:
                if dynamic_ncols_func:
                    _ncols, _nrows = dynamic_ncols_func(file)
                    if ncols is None:
                        ncols = _ncols
                    if nrows is None:
                        nrows = _nrows

        if miniters is None:
            miniters = 0
            dynamic_miniters = True
        else:
            dynamic_miniters = False

        if ascii is None:
            ascii = not _supports_unicode(file)

        if bar_format and ascii is not True and not _is_ascii(ascii):
            # Convert bar format into unicode since terminal uses unicode
            bar_format = str(bar_format)

        # Store the arguments
        self.iterable = iterable
        self.total = total
        self.leave = leave
        self.fp = file
        self.ncols = ncols
        self.nrows = nrows
        self.keep_original_size = keep_original_size
        self.mininterval = mininterval
        self.maxinterval = maxinterval
        self.miniters = miniters
        self.dynamic_miniters = dynamic_miniters
        self.ascii = ascii
        self.disable = disable
        self.unit = unit
        self.unit_scale = unit_scale
        self.unit_divisor = unit_divisor
        self.initial = initial
        self.lock_args = lock_args
        self.delay = delay
        self.summary = summary
        self.force_dynamic_ncols_update = force_dynamic_ncols_update
        self.dynamic_ncols_func = dynamic_ncols_func
        # Register signal handler for window resize if dynamic ncols is enabled
        if dynamic_ncols_func:
            self._register_resize_handler()
        self.smoothing = smoothing
        self.eta_smoothing = eta_smoothing
        self._ema_dn = get_ema_func(smoothing)
        self._ema_dt = get_ema_func(smoothing)
        self._ema_miniters = get_ema_func(smoothing)
        self._ema_eta = get_ema_func(eta_smoothing)
        self._ema_eta_n: int | float | None = None  # last `n` included in the above
        self.bar_format = bar_format
        self.rate_format = rate_format
        self._reset_stats()
        self.colour = colour
        self.title = title
        self.complete_bar_on_early_finish = complete_bar_on_early_finish
        self._close_with_exception = False
        if postfix:
            if isinstance(postfix, Mapping):
                self.set_postfix(postfix, refresh=False)
            else:
                self.postfix = postfix

        # Init the iterations counters
        self.last_print_n = initial
        self.n = initial

        # if nested, at initial sp() call we replace '\r' by '\n' to
        # not overwrite the outer progressbar
        self._register(position)

        # Initialize the screen printer
        if not gui:
            self.sp = get_status_printer(self.fp)
        # Init the time counter
        self._shown = False
        # NB: Avoid race conditions by setting start_t at the very end of init
        self._reset_timers()
        if not gui and delay <= 0:
            self.refresh(lock_args=self.lock_args)

    def _reset_stats(self) -> None:
        """Clear all recorded metrics, throughput and timings."""
        self.metrics: dict[str, Any] = {}
        self.metrics_raw: dict[str, Any] = {}
        self.metrics_fmt = ""
        self._metric_history: dict[str, deque[float]] = {}
        self._metric_sums: dict[str, float] = {}
        self.throughput: dict[str, float] = {}
        self.throughput_raw: dict[str, float] = {}
        self.throughput_fmt = ""
        self._throughput_history: dict[str, deque[float]] = {}
        self._throughput_sums: dict[str, float] = {}
        self._last_throughput_t: float | None = None
        self.timings: dict[str, dict[str, Any]] = {}
        self.timings_fmt = ""
        self._last_mark_t: float | None = None
        self._last_cpu_mark_t: float | None = None
        self._active_sections: list[str] = []

    def _reset_timers(self) -> None:
        """Restart the wall-clock and CPU timers."""
        self.last_pause_t = 0.0
        self.last_cpu_pause_t = 0.0
        self.cpu_start_t = self._cpu_time() if self._cpu_time is not None else None
        self.last_print_t = self.start_t = self._time()

    def __bool__(self) -> bool:
        if self.total is not None:
            return bool(self.total > 0)
        if self.iterable is None:
            raise TypeError("bool() undefined when iterable == total == None")
        return bool(self.iterable)

    def __len__(self) -> int:
        """Return exact length if available, otherwise raise TypeError.

        Only returns a value when the wrapped iterable has an actual __len__
        or numpy shape. Does NOT fall back to __length_hint__ or total since
        those are estimates and using them for __len__ causes problems with
        downstream consumers that rely on __len__ being accurate.

        See: https://github.com/tqdm/tqdm/issues/1652
        """
        if hasattr(self.iterable, "shape"):
            return int(cast(Any, self.iterable).shape[0])
        elif hasattr(self.iterable, "__len__"):
            return len(cast(Any, self.iterable))
        raise TypeError(
            f"object of type '{type(self).__name__}' has no len() "
            "(wrapped iterable has no __len__; use __length_hint__ for estimates)"
        )

    def __length_hint__(self) -> int:
        """Return estimated length (PEP 424).

        Returns the best available estimate of the length, which may come from:
        1. The wrapped iterable's shape (numpy arrays)
        2. The wrapped iterable's __len__
        3. The wrapped iterable's __length_hint__
        4. The total parameter

        This is appropriate for optimization hints but should not be relied
        upon for correctness. Use __len__ when exact length is required.
        """
        if hasattr(self.iterable, "shape"):
            return int(cast(Any, self.iterable).shape[0])
        elif hasattr(self.iterable, "__len__"):
            return len(cast(Any, self.iterable))
        elif hasattr(self.iterable, "__length_hint__"):
            return int(length_hint(self.iterable))
        elif self.total is not None and self.total != float("inf"):
            return int(self.total)
        return 0

    def __reversed__(self) -> Self:
        if self.iterable is None:
            raise TypeError("tldm instance needs an iterable")

        # Shallow copy the object.
        reversed_obj = copy.copy(self)

        # Replaces the iterable with the reversed iterable.
        reversed_obj.iterable = reversed(cast(Any, self.iterable))

        return reversed_obj

    def __contains__(self, item: Any) -> bool:
        contains = getattr(self.iterable, "__contains__", None)
        return contains(item) if contains is not None else item in self.__iter__()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        # Track if close() was already called
        was_closed = self.disable

        # If there was no real exception (clean break), clear the exception flag
        # that may have been set by GeneratorExit in __iter__
        if exc_type is None:
            self._close_with_exception = False
            # Re-enable temporarily to allow bar completion, but only if not already closed
            if was_closed:
                # Re-evaluate should_complete and update n if needed
                if (completion_total := self._get_completion_total()) is not None:
                    self.n = completion_total
                    # Display the completed bar
                    if self.last_print_t >= self.start_t + self.delay:
                        self._display_final_bar()
                return
        else:
            # There was an exception
            self._close_with_exception = True

        try:
            self.close()
        except AttributeError:
            # maybe eager thread cleanup upon external error
            if (exc_type, exc_value, traceback) == (None, None, None):
                raise
            warn("AttributeError ignored", TldmWarning, stacklevel=2)

    # TODO add the functionality from this code back if necessary
    # def __del__(self) -> None:
    #     self.close()
    #     if len(tldm._instances) == 0:
    #         if hasattr(tldm, "_lock"):
    #             del tldm._lock
    #         if hasattr(tldm, "monitor") and tldm.monitor is not None:
    #             tldm.monitor.exit()

    def __str__(self) -> str:
        return str(format_meter(**self.format_dict))

    @property
    def _comparable(self) -> int:
        return int(abs(getattr(self, "pos", 1 << 31)))

    def __lt__(self, other: Self) -> bool:
        if hasattr(other, "_comparable"):
            return bool(self._comparable < other._comparable)
        if not isinstance(self.iterable, other.__class__):
            raise TypeError(
                "'<' not supported between instances of"
                f" {self.iterable.__class__.__name__!r} and {other.__class__.__name__!r}"
            )
        for i, j in zip(self, other):
            if i != j:
                return bool(i < j)
        return bool(len(self) < len(other))

    def __le__(self, other: Self) -> bool:
        if hasattr(other, "_comparable"):
            return bool(self._comparable <= other._comparable)
        if not isinstance(self.iterable, other.__class__):
            raise TypeError(
                "'<=' not supported between instances of"
                f" {self.iterable.__class__.__name__!r} and {other.__class__.__name__!r}"
            )
        for i, j in zip(self, other):
            if i != j:
                return bool(i <= j)

        return bool(len(self) <= len(other))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, tldm):
            return NotImplemented

        if hasattr(other, "_comparable"):
            return self._comparable == other._comparable
        if not isinstance(self.iterable, other.__class__):
            raise TypeError(
                "'==' not supported between instances of"
                f" {self.iterable.__class__.__name__!r} and {other.__class__.__name__!r}"
            )
        for i, j in zip(self, other):
            if i != j:
                return False
        return len(self) == len(other)

    def __hash__(self) -> int:
        return id(self)

    def __iter__(self) -> Iterator[T]:
        """Backward-compatibility to use: for x in tldm(iterable)"""

        if self.iterable is None:
            raise TldmTypeError("tldm instance needs an iterable")

        # If the bar is disabled, then just walk the iterable
        # (note: keep this check outside the loop for performance)
        if self.disable:
            for obj in self.iterable:
                yield obj
            return

        # NOTE these assignments are actually necessary because instance variables get messed with
        mininterval = self.mininterval
        last_print_t = self.last_print_t
        last_print_n = self.last_print_n
        min_start_t = self.start_t + self.delay
        n = self.n
        time = self._time

        self._close_with_exception = False
        try:
            for obj in self.iterable:
                yield obj
                # Update and possibly print the progressbar.
                # Note: does not call self.update(1) for speed optimisation.
                n += 1

                if n - last_print_n >= self.miniters:
                    cur_t = time()
                    dt = cur_t - last_print_t
                    if dt >= mininterval and cur_t >= min_start_t:
                        self.update(n - last_print_n)
                        last_print_n = self.last_print_n
                        last_print_t = self.last_print_t
        except Exception:
            self._close_with_exception = True
            raise
        finally:
            self.n = n
            # Check if we're closing due to any exception (including GeneratorExit)
            # We set the flag here, but __exit__ may override it if it turns out
            # to be a clean break (no exception in __exit__)
            import sys

            exc_type = sys.exc_info()[0]
            if exc_type is not None:
                self._close_with_exception = True
            self.close()

    def update(self, n: int | float = 1) -> bool | None:
        """
        Manually update the progressbar, useful for streams
        such as reading files.
        E.g.:
        >>> t = tldm(total=filesize) # Initialise
        >>> for current_buffer in stream:
        ...    ...
        ...    t.update(len(current_buffer))
        >>> t.close()
        The last line is highly recommended, but possibly not necessary if
        `t.update()` will be called in such a way that `filesize` will be
        exactly reached and printed.

        Parameters
        ----------
        n  : int or float, optional
            Increment to add to the internal counter of iterations
            [default: 1]. If using float, consider specifying `{n:.3f}`
            or similar in `bar_format`, or specifying `unit_scale`.

        Returns
        -------
        out  : bool or None
            True if a `display()` was triggered.
        """
        if self.disable:
            return None

        if n < 0:
            self.last_print_n += n  # for auto-refresh logic to work
        self.n += n

        # check counter first to reduce calls to time()
        if self.n - self.last_print_n >= self.miniters:
            cur_t = self._time()
            dt = cur_t - self.last_print_t
            if dt >= self.mininterval and cur_t >= self.start_t + self.delay:
                cur_t = self._time()
                dn = self.n - self.last_print_n  # >= n
                if self.smoothing and dt and dn:
                    # EMA (not just overall average)
                    self._ema_dn(dn)
                    self._ema_dt(dt)
                self.refresh(lock_args=self.lock_args)
                if self.dynamic_miniters:
                    # If no `miniters` was specified, adjust automatically to the
                    # maximum iteration rate seen so far between two prints.
                    # e.g.: After running `tldm.update(5)`, subsequent
                    # calls to `tldm.update()` will only cause an update after
                    # at least 5 more iterations.
                    if self.maxinterval and dt >= self.maxinterval:
                        self.miniters = dn * (self.mininterval or self.maxinterval) / dt
                    elif self.smoothing:
                        # EMA miniters update
                        self.miniters = self._ema_miniters(
                            dn * (self.mininterval / dt if self.mininterval and dt else 1)
                        )
                    else:
                        # max iters between two prints
                        self.miniters = max(self.miniters, dn)

                # Store old values for next call
                self.last_print_n = self.n
                self.last_print_t = cur_t
                return True
        return None

    def close(self) -> None:
        """Cleanup and (if leave=False) close the progressbar."""
        if self.disable:
            return

        # Prevent multiple closures
        self.disable = True

        try:
            if (completion_total := self._get_completion_total()) is not None:
                self.n = completion_total
            if self.last_print_t < self.start_t + self.delay and not self._shown:
                # haven't ever displayed; nothing to clear
                return

            # annoyingly, _supports_unicode isn't good enough
            def fp_write(s):
                self.fp.write(str(s))

            try:
                fp_write("")
            except ValueError as e:
                if "closed" in str(e):
                    return
                raise  # pragma: no cover

            pos = abs(self.pos)
            leave = pos == 0 if self.leave is None else self.leave
            summary_msg = self._get_summary_message()

            if leave:
                # stats for overall rate (no weighted average)
                self._display_final_bar()
                if summary_msg:
                    fp_write(summary_msg)
                    fp_write("\n")
            else:
                # clear previous display
                if not self.gui:
                    with self._lock:
                        if self.display(msg="", pos=pos) and not pos:
                            fp_write("\r")
                if summary_msg:
                    fp_write(summary_msg)
                    fp_write("\n")

            if self.title:  # after the last redraw, which sets it
                fp_write(OSC_PROGRESS_CLEAR)
                self.fp.flush()

        finally:
            # decrement instance pos and remove from internal set
            self._decr_instances(self)

    def _get_completion_total(self) -> int | float | None:
        """Get the total value if bar should be completed on close.

        Returns the total if the bar should be completed, None otherwise.
        This provides type safety for the caller.
        """
        if (
            getattr(self, "complete_bar_on_early_finish", False)
            and not self._close_with_exception
            and self.total is not None
            and self.n < self.total < float("inf")
        ):
            return self.total
        return None

    def _display_final_bar(self) -> None:
        """Display the final progressbar with overall rate statistics.

        This is called when closing a completed progressbar. It discards the
        smoothed rate, so that `format_dict` falls back to the overall rate
        (total iterations / total time) instead of a weighted average.
        """
        with self._lock:
            self._ema_dt = get_ema_func(self.smoothing)
            self.display(pos=0)
            if not self.gui:
                self.fp.write("\n")

    def _elapsed(self) -> tuple[float, float | None]:
        """Return the wall-clock and CPU time since starting, excluding pauses."""
        paused = self.last_pause_t != 0.0
        elapsed_s = (self.last_pause_t if paused else self._time()) - self.start_t
        cpu_elapsed_s = None
        if self._cpu_time is not None and self.cpu_start_t is not None:
            cpu_t = self.last_cpu_pause_t if paused else self._cpu_time()
            cpu_elapsed_s = cpu_t - self.cpu_start_t
        return elapsed_s, cpu_elapsed_s

    def summary_dict(self) -> dict[str, Any]:
        """Return the current summary state as plain data."""
        elapsed_s, cpu_elapsed_s = self._elapsed()

        timings: dict[str, dict[str, Any]] = {}
        for name, stats in self.timings.items():
            count = cast(int, stats["count"])
            if not count:
                continue
            timing_entry: dict[str, Any] = {
                "count": count,
                "last_s": cast(float | None, stats["last"]),
                "last": self._format_timing_value(cast(float | None, stats["last"])),
                "avg_s": cast(float | None, stats["avg"]),
                "avg": self._format_timing_value(cast(float | None, stats["avg"])),
                "total_s": cast(float, stats["total"]),
                "total": self._format_timing_value(cast(float, stats["total"])),
            }
            cpu_last_s = cast(float | None, stats["cpu_last"])
            cpu_avg_s = cast(float | None, stats["cpu_avg"])
            cpu_total_s = cast(float | None, stats["cpu_total"])
            if cpu_last_s is not None:
                timing_entry["cpu_last_s"] = cpu_last_s
                timing_entry["cpu_last"] = self._format_timing_value(cpu_last_s)
            if cpu_avg_s is not None:
                timing_entry["cpu_avg_s"] = cpu_avg_s
                timing_entry["cpu_avg"] = self._format_timing_value(cpu_avg_s)
            if cpu_total_s is not None:
                timing_entry["cpu_total_s"] = cpu_total_s
                timing_entry["cpu_total"] = self._format_timing_value(cpu_total_s)
            timings[name] = timing_entry

        summary_prefix = self.desc[:-2] if self.desc.endswith(": ") else self.desc
        return {
            "desc": summary_prefix or None,
            "n": self.n,
            "total": self.total,
            "active_phase": self._active_sections[-1] if self._active_sections else None,
            "elapsed_s": elapsed_s,
            "elapsed": self._format_timing_value(elapsed_s) if elapsed_s is not None else None,
            "cpu_elapsed_s": cpu_elapsed_s,
            "cpu_elapsed": format_interval(cpu_elapsed_s) if cpu_elapsed_s is not None else None,
            "throughput": dict(self.throughput),
            "throughput_raw": dict(self.throughput_raw),
            "throughput_display": {
                key: self._format_throughput_value(value) for key, value in self.throughput.items()
            },
            "throughput_raw_display": {
                key: self._format_throughput_value(value)
                for key, value in self.throughput_raw.items()
            },
            "metrics": dict(self.metrics),
            "metrics_raw": dict(self.metrics_raw),
            "metrics_display": {
                key: self._format_metric_value(value) for key, value in self.metrics.items()
            },
            "metrics_raw_display": {
                key: self._format_metric_value(value) for key, value in self.metrics_raw.items()
            },
            "timings": timings,
        }

    def _get_summary_message(self) -> str | None:
        if not self.summary:
            return None

        summary = self.summary_dict()
        summary_parts: list[str] = []
        elapsed = summary["elapsed"]
        if elapsed is not None:
            summary_parts.append(f"elapsed={elapsed}")

        throughput = cast(dict[str, float], summary["throughput"])
        throughput_display = cast(dict[str, str], summary["throughput_display"])
        throughput_raw = cast(dict[str, float], summary["throughput_raw"])
        throughput_raw_display = cast(dict[str, str], summary["throughput_raw_display"])
        for key, value in throughput.items():
            summary_parts.append(f"{key}/s={throughput_display[key]}")
            raw_value = throughput_raw.get(key)
            if raw_value is not None and raw_value != value:
                summary_parts.append(f"{key}/s_raw={throughput_raw_display[key]}")

        metrics = cast(dict[str, Any], summary["metrics"])
        metrics_display = cast(dict[str, str], summary["metrics_display"])
        metrics_raw = cast(dict[str, Any], summary["metrics_raw"])
        metrics_raw_display = cast(dict[str, str], summary["metrics_raw_display"])
        for key, value in metrics.items():
            summary_parts.append(f"{key}={metrics_display[key]}")
            raw_value = metrics_raw.get(key)
            if raw_value != value:
                summary_parts.append(f"{key}_raw={metrics_raw_display[key]}")

        timings = cast(dict[str, dict[str, Any]], summary["timings"])
        for name, stats in timings.items():
            summary_parts.append(f"{name}_avg={stats['avg']}")
            summary_parts.append(f"{name}_total={stats['total']}")
            summary_parts.append(f"{name}_count={stats['count']}")

        cpu_elapsed = summary["cpu_elapsed"]
        if cpu_elapsed is not None:
            summary_parts.append(f"cpu={cpu_elapsed}")
        if not summary_parts:
            return None

        summary_prefix = cast(str | None, summary["desc"])
        if summary_prefix:
            return f"{summary_prefix} summary: " + ", ".join(summary_parts)
        return "summary: " + ", ".join(summary_parts)

    def clear(self, nolock: bool = False) -> None:
        """Clear current bar display."""
        if self.disable:
            return

        if not nolock:
            self._lock.acquire()
        pos = abs(self.pos)
        try:
            if pos < (self.nrows or 20):
                self._moveto(pos)
                self.sp("")
                self.fp.write("\r")  # place cursor back at the beginning of line
                self._moveto(-pos)
        finally:
            if not nolock:
                self._lock.release()

    def refresh(self, nolock: bool = False, lock_args: tuple | None = None) -> None:
        """
        Force refresh the display of this bar (unless still within `delay`).

        Parameters
        ----------
        nolock  : bool, optional
            If `True`, does not lock.
            If [default: `False`]: calls `acquire()` on internal lock.
        lock_args  : tuple, optional
            Passed to internal lock's `acquire()`.
            If specified, will only `display()` if `acquire()` returns `True`.
        """
        if self.disable:
            return
        if self.delay > 0 and self._time() < self.start_t + self.delay:
            return
        self._shown = True

        if not nolock:
            if lock_args:
                if not self._lock.acquire(*lock_args):
                    return
            else:
                self._lock.acquire()
        try:
            self.display()
        finally:
            if not nolock:
                self._lock.release()

    def pause(self, refresh: bool = True) -> None:
        """Pause the tldm timer.

        Refresh the progress bar by default.
        """
        if self.disable:
            return

        if self.last_pause_t != 0.0:
            warn("The progress bar is already paused", stacklevel=2)
            return

        if refresh:  # By default refresh before doing a pause
            self.refresh()

        self.last_pause_t = self._time()
        if self._cpu_time is not None:
            self.last_cpu_pause_t = self._cpu_time()

    def unpause(self) -> None:
        """Restart tldm timer from last pause."""
        if self.disable:
            return

        if self.last_pause_t == 0.0:
            warn("The progress bar is not paused", stacklevel=2)
            return

        dt = self._time() - self.last_pause_t
        self.last_pause_t = 0.0
        cpu_dt = None
        if self._cpu_time is not None:
            cpu_dt = self._cpu_time() - self.last_cpu_pause_t
            self.last_cpu_pause_t = 0.0

        if dt < 0.0:
            return

        self.start_t += dt
        self.last_print_t += dt
        if self._last_mark_t is not None:
            self._last_mark_t += dt
        if cpu_dt is not None and cpu_dt >= 0.0 and self.cpu_start_t is not None:
            self.cpu_start_t += cpu_dt
            if self._last_cpu_mark_t is not None:
                self._last_cpu_mark_t += cpu_dt

    def reset(self, total: int | float | None = None) -> None:
        """
        Resets to 0 iterations for repeated use.

        Consider combining with `leave=True`.

        Parameters
        ----------
        total  : int or float, optional. Total to use for the new bar.
        """
        self.n = 0
        self.initial = 0
        if total is not None:
            self.total = total
        self._reset_stats()
        self._reset_timers()
        if self.disable:
            return
        self.last_print_n = 0
        self._ema_dn = get_ema_func(self.smoothing)
        self._ema_dt = get_ema_func(self.smoothing)
        self._ema_miniters = get_ema_func(self.smoothing)
        self._ema_eta = get_ema_func(self.eta_smoothing)
        self._ema_eta_n = None
        self.refresh()

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        """
        Set/modify description of the progressbar.

        Parameters
        ----------
        desc  : str, optional
        refresh  : bool, optional
            Forces refresh [default: True].
        """
        self.desc = desc + ": " if desc else ""
        self._raw_desc = False
        if refresh:
            self.refresh()

    def set_description_str(self, desc: str | None = None, refresh: bool = True) -> None:
        """Set/modify description without ': ' appended."""
        self.desc = desc or ""
        self._raw_desc = True
        if refresh:
            self.refresh()

    @staticmethod
    def _format_metric_value(value: Any) -> str:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, int):
            return str(value)
        if isinstance(value, Real):
            value = float(value)
            abs_value = abs(value)
            if abs_value == 0:
                return "0"
            if 1e-4 <= abs_value < 1e4:
                return f"{value:.4f}".rstrip("0").rstrip(".")
            return f"{value:.3e}"
        if not isinstance(value, str):
            return str(value)
        return value.strip()

    @staticmethod
    def _format_timing_value(value: float | None) -> str:
        if value is None:
            return "n/a"
        if value >= 60:
            return format_interval(value)
        if value >= 1:
            return f"{value:.2f}s"
        if value >= 1e-3:
            return f"{value * 1e3:.1f}ms"
        return f"{value * 1e6:.0f}us"

    @staticmethod
    def _format_throughput_value(value: float) -> str:
        return format_num(value)

    def _update_throughput_fmt(self) -> None:
        self.throughput_fmt = ", ".join(
            f"{name}/s={self._format_throughput_value(value)}"
            for name, value in self.throughput.items()
        )

    def _update_timings_fmt(self) -> None:
        self.timings_fmt = ", ".join(
            f"{name}={self._format_timing_value(cast(float, stats['avg']))}"
            for name, stats in self.timings.items()
            if stats["count"]
        )

    def _record_timing(
        self,
        name: str,
        elapsed_s: float,
        cpu_elapsed_s: float | None = None,
        refresh: bool = True,
    ) -> None:
        stats = self.timings.setdefault(name, _default_timing_stats())
        count = cast(int, stats["count"]) + 1
        total = cast(float, stats["total"]) + elapsed_s
        stats["count"] = count
        stats["last"] = elapsed_s
        stats["total"] = total
        stats["avg"] = total / count
        if cpu_elapsed_s is not None:
            cpu_total = cast(float | None, stats["cpu_total"])
            cpu_total = (cpu_total or 0.0) + cpu_elapsed_s
            stats["cpu_last"] = cpu_elapsed_s
            stats["cpu_total"] = cpu_total
            stats["cpu_avg"] = cpu_total / count
        self._update_timings_fmt()
        if refresh:
            self.refresh()

    def mark(self, name: str, refresh: bool = True) -> None:
        """Record elapsed time since the previous mark or bar start."""
        current_t = self._time()
        start_t = self.start_t if self._last_mark_t is None else self._last_mark_t
        elapsed_s = max(current_t - start_t, 0.0)
        self._last_mark_t = current_t

        cpu_elapsed_s = None
        if self._cpu_time is not None:
            current_cpu_t = self._cpu_time()
            cpu_start_t = (
                self.cpu_start_t if self._last_cpu_mark_t is None else self._last_cpu_mark_t
            )
            if cpu_start_t is not None:
                cpu_elapsed_s = max(current_cpu_t - cpu_start_t, 0.0)
            self._last_cpu_mark_t = current_cpu_t

        self._record_timing(name, elapsed_s, cpu_elapsed_s=cpu_elapsed_s, refresh=refresh)

    @contextmanager
    def section(self, name: str, refresh: bool = True) -> Generator[None]:
        """Measure a named code section and record its duration."""
        start_t = self._time()
        start_cpu_t = self._cpu_time() if self._cpu_time is not None else None
        self._active_sections.append(name)
        if refresh:
            self.refresh()
        try:
            yield
        finally:
            if self._active_sections:
                self._active_sections.pop()
            end_t = self._time()
            cpu_elapsed_s = None
            if self._cpu_time is not None and start_cpu_t is not None:
                cpu_elapsed_s = max(self._cpu_time() - start_cpu_t, 0.0)
            self._record_timing(
                name,
                max(end_t - start_t, 0.0),
                cpu_elapsed_s=cpu_elapsed_s,
                refresh=refresh,
            )

    def set_metrics(
        self,
        ordered_dict: dict | None = None,
        refresh: bool = True,
        **kwargs: Any,
    ) -> None:
        """Set or update training/debug metrics displayed with the bar.

        Numeric metrics can optionally be smoothed using a rolling window
        when `metric_window` is set on the progress bar.

        Parameters
        ----------
        ordered_dict  : dict, optional
        refresh  : bool, optional
            Forces refresh [default: True].
        kwargs  : dict, optional
        """
        metrics = {} if ordered_dict is None else dict(ordered_dict)
        for key in sorted(kwargs.keys()):
            metrics[key] = kwargs[key]

        display_metrics: dict[str, Any] = {}
        raw_metrics: dict[str, Any] = {}
        active_keys = set(metrics.keys())

        for stale_key in tuple(self._metric_history.keys()):
            if stale_key not in active_keys:
                self._metric_history.pop(stale_key, None)
                self._metric_sums.pop(stale_key, None)

        for key, raw_value in metrics.items():
            raw_metrics[key] = raw_value
            display_value = raw_value
            if (
                self.metric_window
                and isinstance(raw_value, Real)
                and not isinstance(raw_value, bool)
            ):
                history = self._metric_history.setdefault(key, deque(maxlen=self.metric_window))
                if key not in self._metric_sums:
                    self._metric_sums[key] = float(sum(history))
                if len(history) == history.maxlen:
                    self._metric_sums[key] -= history[0]
                value = float(raw_value)
                history.append(value)
                self._metric_sums[key] += value
                display_value = self._metric_sums[key] / len(history)
            else:
                self._metric_history.pop(key, None)
                self._metric_sums.pop(key, None)
            display_metrics[key] = display_value

        self.metrics = display_metrics
        self.metrics_raw = raw_metrics
        self.metrics_fmt = ", ".join(
            f"{key}={self._format_metric_value(value)}" for key, value in self.metrics.items()
        )
        if refresh:
            self.refresh()

    def set_throughput(
        self,
        ordered_dict: dict | None = None,
        refresh: bool = True,
        elapsed_s: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Set named throughput values measured in units per second."""
        counts = {} if ordered_dict is None else dict(ordered_dict)
        for key in sorted(kwargs.keys()):
            counts[key] = kwargs[key]

        current_t = self._time()
        if elapsed_s is None:
            start_t = self.start_t if self._last_throughput_t is None else self._last_throughput_t
            elapsed_s = current_t - start_t
        elapsed_s = max(elapsed_s, 1e-9)
        self._last_throughput_t = current_t

        throughput: dict[str, float] = {}
        throughput_raw: dict[str, float] = {}
        active_keys = set(counts.keys())

        for stale_key in tuple(self._throughput_history.keys()):
            if stale_key not in active_keys:
                self._throughput_history.pop(stale_key, None)
                self._throughput_sums.pop(stale_key, None)

        for key, amount in counts.items():
            raw_value = float(amount) / elapsed_s
            throughput_raw[key] = raw_value
            display_value = raw_value
            if self.metric_window:
                history = self._throughput_history.setdefault(
                    key, deque(maxlen=self.metric_window)
                )
                if key not in self._throughput_sums:
                    self._throughput_sums[key] = float(sum(history))
                if len(history) == history.maxlen:
                    self._throughput_sums[key] -= history[0]
                history.append(raw_value)
                self._throughput_sums[key] += raw_value
                display_value = self._throughput_sums[key] / len(history)
            else:
                self._throughput_history.pop(key, None)
                self._throughput_sums.pop(key, None)
            throughput[key] = display_value

        self.throughput = throughput
        self.throughput_raw = throughput_raw
        self._update_throughput_fmt()
        if refresh:
            self.refresh()

    def set_postfix(
        self,
        ordered_dict: dict | None = None,
        refresh: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Set/modify postfix (additional stats)
        with automatic formatting based on datatype.

        Parameters
        ----------
        ordered_dict  : dict, optional
        refresh  : bool, optional
            Forces refresh [default: True].
        kwargs  : dict, optional
        """
        # Sort in alphabetical order to be more deterministic
        postfix = OrderedDict([] if ordered_dict is None else ordered_dict)
        for key in sorted(kwargs.keys()):
            postfix[key] = kwargs[key]
        # Preprocess stats according to datatype
        for key in postfix:
            # Number: limit the length of the string
            if isinstance(postfix[key], Number) and not isinstance(postfix[key], bool):
                postfix[key] = format_num(postfix[key])
            # Else for any other type, try to get the string conversion
            elif not isinstance(postfix[key], str):
                postfix[key] = str(postfix[key])
            # Else if it's a string, don't need to preprocess anything
        # Stitch together to get the final postfix
        self.postfix = ", ".join(key + "=" + postfix[key].strip() for key in postfix)
        if refresh:
            self.refresh()

    def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
        """
        Postfix without dictionary expansion, similar to prefix handling.
        """
        self.postfix = str(s)
        if refresh:
            self.refresh()

    def _moveto(self, n: int) -> None:
        # TODO: private method
        _term_move_up_chr = "\x1b[A"
        self.fp.write("\n" * n + _term_move_up_chr * -n)
        getattr(self.fp, "flush", lambda: None)()

    @property
    def format_dict(self) -> dict[str, Any]:
        """Public API for read-only member access."""
        if self.disable and not hasattr(self, "unit"):
            return defaultdict(
                lambda: None,
                {"n": self.n, "total": self.total, "elapsed": 0, "unit": "it"},
            )
        if self.force_dynamic_ncols_update and self.dynamic_ncols_func:
            self.ncols, self.nrows = self.dynamic_ncols_func(self.fp)
        elapsed, cpu_elapsed_s = self._elapsed()
        display_postfix = self.postfix
        active_phase = self._active_sections[-1] if self._active_sections else None
        display_parts: list[Any] = []
        if active_phase:
            display_parts.append(f"phase={active_phase}")
        if self.timings_fmt:
            display_parts.append(self.timings_fmt)
        if self.throughput_fmt:
            display_parts.append(self.throughput_fmt)
        if self.metrics_fmt:
            display_parts.append(self.metrics_fmt)
        if isinstance(display_postfix, str) or display_postfix is not None:
            display_parts.append(display_postfix)
        if display_parts:
            if all(isinstance(part, str) for part in display_parts):
                display_postfix = ", ".join(filter(None, cast(list[str], display_parts)))
            else:
                display_postfix = display_parts[-1]
        throughput = defaultdict(float, self.throughput)
        throughput_raw = defaultdict(float, self.throughput_raw)
        metrics = defaultdict(float, self.metrics)
        metrics_raw = defaultdict(float, self.metrics_raw)
        timings = defaultdict(_default_timing_stats, self.timings)
        ema_dt = self._ema_dt()
        rate = self._ema_dn() / ema_dt if ema_dt else None
        # infinite total behaves like unknown total
        total = None if self.total == float("inf") else self.total
        # without a smoothed rate, estimate from the overall average
        eta_rate = rate or ((self.n - self.initial) / elapsed if elapsed else None)
        remaining_s = max((total - self.n) / eta_rate, 0) if eta_rate and total else 0
        if eta_rate and total is not None and self.eta_smoothing:
            # only include each estimate once, regardless of how often this is read
            is_new = self.n != self._ema_eta_n
            self._ema_eta_n = self.n
            remaining_s = self._ema_eta(remaining_s) if is_new else self._ema_eta()
        if eta_rate and total is not None:
            try:
                eta = datetime.now() + timedelta(seconds=remaining_s)
            except OverflowError:
                eta = datetime.max
        else:
            eta = datetime.fromtimestamp(0, UTC)
        if not rate and total is not None and self.n >= total and hasattr(self, "_last_eta"):
            eta = self._last_eta
        else:
            self._last_eta = eta
        return {
            "n": self.n,
            "total": self.total,
            "elapsed": elapsed,
            "cpu_elapsed": format_interval(cpu_elapsed_s) if cpu_elapsed_s is not None else None,
            "cpu_elapsed_s": cpu_elapsed_s,
            "ncols": self.ncols,
            "nrows": self.nrows,
            "prefix": self.desc,
            "raw_prefix": self._raw_desc,
            "ascii": self.ascii,
            "unit": self.unit,
            "unit_scale": self.unit_scale,
            "rate": rate,
            "rate_format": self.rate_format,
            "bar_format": self.bar_format,
            "postfix": display_postfix,
            "eta_smoothing": self.eta_smoothing,
            "remaining_s": remaining_s,
            "eta": eta,
            "active_phase": active_phase,
            "throughput": throughput,
            "throughput_raw": throughput_raw,
            "throughput_fmt": self.throughput_fmt,
            "metrics": metrics,
            "metrics_raw": metrics_raw,
            "metrics_fmt": self.metrics_fmt,
            "timings": timings,
            "timings_fmt": self.timings_fmt,
            "unit_divisor": self.unit_divisor,
            "initial": self.initial,
            "colour": self.colour,
            "title": self.title,
            "cpu_time": self.cpu_time,
        }

    def display(self, msg: str | None = None, pos: int | None = None) -> bool:
        """
        Use `self.sp` to display `msg` in the specified `pos`.

        Consider overloading this function when inheriting to use e.g.:
        `self.some_frontend(**self.format_dict)` instead of `self.sp`.

        Parameters
        ----------
        msg  : str, optional. What to display (default: `repr(self)`).
        pos  : int, optional. Position to `moveto`
          (default: `abs(self.pos)`).

        Returns
        -------
        bool
            Whether the display was successful.
        """
        if pos is None:
            pos = abs(self.pos)

        nrows = self.nrows or 20
        if pos >= nrows - 1:
            if pos >= nrows:
                return False
            if msg or msg is None:  # override at `nrows - 1`
                msg = " ... (more hidden) ..."

        if pos:
            self._moveto(pos)
        self.sp(self.__str__() if msg is None else msg)
        if pos:
            self._moveto(-pos)
        return True

    @classmethod
    @contextmanager
    def wrapattr(
        cls,
        stream: Any,
        method: Literal["read", "write"],
        total: int | float | None = None,
        bytes: bool = True,
        **tldm_kwargs: Any,
    ) -> Generator[Any]:
        """
        stream  : file-like object.
        method  : str, "read" or "write". The result of `read()` and
            the first argument of `write()` should have a `len()`.
        bytes  : bool, optional
            If True, default to displaying units of (binary multiples of) bytes.

        >>> with tldm.wrapattr(file_obj, "read", total=file_obj.size) as fobj:
        ...     while True:
        ...         chunk = fobj.read(chunk_size)
        ...         if not chunk:
        ...             break
        """
        if bytes:
            tldm_kwargs = {"unit": "B", "unit_scale": True, "unit_divisor": 1024, **tldm_kwargs}
        with cls(total=total, **tldm_kwargs) as t:
            yield CallbackIOWrapper(t.update, stream, method)

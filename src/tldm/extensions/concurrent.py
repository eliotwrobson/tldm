"""
Thin wrappers around `concurrent.futures`.
"""

import sys
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from queue import Empty
from threading import RLock
from time import monotonic
from typing import Any, TypeVar

from ..utils import TldmWarning, known_length

R = TypeVar("R")


@contextmanager
def ensure_lock(tldm_class, lock_name="", lock=None):
    """get (create if necessary) and then restore `tldm_class`'s lock"""
    old_lock = getattr(tldm_class, "_lock", None)  # don't create a new lock
    if lock is None:
        lock = old_lock or tldm_class.get_lock()  # maybe create a new lock
    lock = getattr(lock, lock_name, lock)  # maybe subtype
    tldm_class.set_lock(lock)
    try:
        yield lock
    finally:
        if old_lock is None:
            del tldm_class._lock
        else:
            tldm_class.set_lock(old_lock)


def _min_map_len(iterables) -> int | None:
    """Return the shortest known iterable length, or None if unknown."""
    return min((n for it in iterables if (n := known_length(it)) is not None), default=None)


def _executor_map(PoolExecutor, fn, *iterables, _lock=None, _initializer=None, **tldm_kwargs):
    """
    Implementation of `thread_map` and `process_map`.

    Parameters
    ----------
    tldm_class  : [default: auto_tldm].
    max_workers  : [default: None].
    timeout  : [default: None].
    chunksize  : [default: 1].
    buffersize  : [default: None]. Requires Python>=3.14.
    thread_name_prefix  : str
    max_tasks_per_child  : int
    mp_context  : object
    lock_name  : [default: "":str].
    smoothing  : [default: 0].
    """
    kwargs = tldm_kwargs.copy()
    if "total" not in kwargs:
        min_len = _min_map_len(iterables)
        if min_len is not None:
            kwargs["total"] = min_len
    tldm_class = kwargs.pop("tldm_class", None)
    if tldm_class is None:
        from ..aliases import auto_tldm as tldm_class
    # completions arrive in bursts, so a smoothed rate would be erratic
    kwargs.setdefault("smoothing", 0.0)
    max_workers = kwargs.pop("max_workers", None)
    timeout = kwargs.pop("timeout", None)
    chunksize = kwargs.pop("chunksize", 1)
    lock_name = kwargs.pop("lock_name", "")
    map_kwargs = {}
    if "buffersize" in kwargs:
        map_kwargs["buffersize"] = kwargs.pop("buffersize")
    pool_kwargs = {}
    for key in ("thread_name_prefix", "max_tasks_per_child", "mp_context"):
        if key in kwargs:
            pool_kwargs[key] = kwargs.pop(key)
    with ensure_lock(tldm_class, lock_name=lock_name, lock=_lock) as lk:
        # share lock in case workers are already using `tldm`
        initializer, initargs = _initializer or (tldm_class.set_lock, (lk,))
        with PoolExecutor(
            max_workers=max_workers,
            initializer=initializer,
            initargs=initargs,
            **pool_kwargs,
        ) as ex:
            # only processes use `chunksize`, where each future is a list of results
            is_chunked = chunksize > 1 and hasattr(ex, "_mp_context")
            pbar = tldm_class(**kwargs)
            cm = (
                pbar
                if hasattr(pbar, "__enter__") and hasattr(pbar, "__exit__")
                else nullcontext(pbar)
            )
            with cm as pbar:
                if hasattr(pbar, "update"):
                    orig_submit = ex.submit

                    def on_done(fut):
                        if not is_chunked:
                            pbar.update()
                        elif not fut.cancelled() and fut.exception() is None:
                            pbar.update(len(fut.result()))

                    def patch_submit(*args, **inner_kwargs):
                        fut = orig_submit(*args, **inner_kwargs)
                        fut.add_done_callback(on_done)
                        return fut

                    ex.submit = patch_submit
                    return list(
                        ex.map(
                            fn,
                            *iterables,
                            timeout=timeout,
                            chunksize=chunksize,
                            **map_kwargs,
                        )
                    )

                # Backward-compatible path for lightweight wrappers that only
                # accept/iterate an iterable and do not expose `update`.
                return list(
                    tldm_class(
                        ex.map(
                            fn,
                            *iterables,
                            timeout=timeout,
                            chunksize=chunksize,
                            **map_kwargs,
                        ),
                        **kwargs,
                    )
                )


class _InterpreterLock:
    """Reentrant lock shared between interpreters through a queue holding one token."""

    def __init__(self, queue):
        self._queue = queue
        self._lock = RLock()
        self._depth = 0

    def acquire(self, blocking=True, timeout=-1):
        deadline = monotonic() + timeout
        if not self._lock.acquire(blocking, timeout):
            return False
        if not self._depth:
            try:
                if not blocking:
                    self._queue.get_nowait()
                elif timeout == -1:
                    self._queue.get()
                else:
                    self._queue.get(timeout=max(0, deadline - monotonic()))
            except BaseException as e:
                self._lock.release()
                if isinstance(e, Empty):
                    return False
                raise
        self._depth += 1
        return True

    def release(self):
        self._depth -= 1
        if not self._depth:
            self._queue.put(None)
        self._lock.release()

    def __enter__(self):
        self.acquire()

    def __exit__(self, *_):
        self.release()


def _get_interpreter_initializer(tldm_class, queue_id):
    """Set up the import path and lock of a new interpreter, given only builtins."""
    code = f"""
import sys
sys.path[:] = {sys.path!r}
from concurrent import interpreters
from importlib import import_module
from operator import attrgetter
from tldm.extensions.concurrent import _InterpreterLock
tldm_class = attrgetter({tldm_class.__qualname__!r})(import_module({tldm_class.__module__!r}))
tldm_class.monitor_interval = 0  # daemon threads are not supported
tldm_class.set_lock(_InterpreterLock(interpreters.Queue({queue_id!r})))
"""
    return exec, (code,)


def thread_map(fn: Callable[..., R], *iterables: Iterable[Any], **tldm_kwargs: Any) -> list[R]:
    """
    Equivalent of `list(map(fn, *iterables))`
    driven by `concurrent.futures.ThreadPoolExecutor`.

    Parameters
    ----------
    max_workers  : int, optional
        Maximum number of workers to spawn; passed to
        `concurrent.futures.ThreadPoolExecutor.__init__`.
    thread_name_prefix : str, optional
        Passed to `concurrent.futures.ThreadPoolExecutor.__init__`.
    timeout  : int or float, optional
        The iterator raises a TimeoutError if __next()__ is called and the
        result isn't available within the timeout specified from the
        original call to thread_map. [default: None].
    buffersize  : int, optional
        Maximum number of submitted tasks whose results are not yet yielded.
        Requires Python>=3.14.
    tldm_class  : optional
        `tldm` class to use for bars [default: auto_tldm (automatically detected)].
    smoothing  : float, optional
        Passed to `tldm_class`. Defaults to 0 (overall average) since completions
        arrive in bursts.
    """
    from concurrent.futures import ThreadPoolExecutor

    return _executor_map(ThreadPoolExecutor, fn, *iterables, **tldm_kwargs)


def interpreter_map(
    fn: Callable[..., R], *iterables: Iterable[Any], **tldm_kwargs: Any
) -> list[R]:
    """
    Equivalent of `list(map(fn, *iterables))`
    driven by `concurrent.futures.InterpreterPoolExecutor`. Requires Python>=3.14.

    `fn`, its arguments and its results must be pickleable.

    Parameters
    ----------
    Same as `thread_map`, except for `lock_name`.
    """
    if sys.version_info < (3, 14):
        raise ImportError("interpreter_map requires Python 3.14+")

    from concurrent import interpreters
    from concurrent.futures import InterpreterPoolExecutor

    tldm_class = tldm_kwargs.get("tldm_class")
    if tldm_class is None:
        from ..aliases import auto_tldm as tldm_class
    queue = interpreters.create_queue()
    queue.put(None)
    return _executor_map(
        InterpreterPoolExecutor,
        fn,
        *iterables,
        _lock=_InterpreterLock(queue),
        _initializer=_get_interpreter_initializer(tldm_class, queue.id),
        **tldm_kwargs,
    )


def process_map(fn: Callable[..., R], *iterables: Iterable[Any], **tldm_kwargs: Any) -> list[R]:
    """
    Equivalent of `list(map(fn, *iterables))`
    driven by `concurrent.futures.ProcessPoolExecutor`.

    Parameters
    ----------
    max_workers  : int, optional
        Maximum number of workers to spawn; passed to
        `concurrent.futures.ProcessPoolExecutor.__init__`.
    timeout  : int or float, optional
        The iterator raises a TimeoutError if __next()__ is called and the
        result isn't available within the timeout specified from the
        original call to process_map. [default: None].
    chunksize  : int, optional
        Size of chunks sent to worker processes; passed to
        `concurrent.futures.ProcessPoolExecutor.map`. [default: 1].
    buffersize  : int, optional
        Maximum number of submitted tasks whose results are not yet yielded.
        Requires Python>=3.14.
    max_tasks_per_child  : int, optional
        Maximum number of tasks a worker can process before replacement.
    mp_context  : multiprocessing.BaseContext, optional
        Multiprocessing context used by ProcessPoolExecutor.
    lock_name  : str, optional
        Member of `tldm_class.get_lock()` to use [default: mp_lock].
    tldm_class  : optional
        `tldm` class to use for bars [default: auto_tldm (automatically detected)].
    smoothing  : float, optional
        Passed to `tldm_class`. Defaults to 0 (overall average) since completions
        arrive in bursts.
    """
    from concurrent.futures import ProcessPoolExecutor

    if iterables and "chunksize" not in tldm_kwargs:
        # default `chunksize=1` has poor performance for large iterables
        # (most time spent dispatching items to workers).
        shortest_iterable_len = _min_map_len(iterables)
        if shortest_iterable_len is not None and shortest_iterable_len > 1000:
            from warnings import warn

            warn(
                "Iterable length %d > 1000 but `chunksize` is not set."
                " This may seriously degrade multiprocess performance."
                " Set `chunksize=1` or more." % shortest_iterable_len,
                TldmWarning,
                stacklevel=2,
            )
    if "lock_name" not in tldm_kwargs:
        tldm_kwargs = tldm_kwargs.copy()
        tldm_kwargs["lock_name"] = "mp_lock"
    return _executor_map(ProcessPoolExecutor, fn, *iterables, **tldm_kwargs)

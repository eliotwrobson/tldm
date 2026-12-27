"""Tests for small inconsistencies in display, inputs and frontends."""

import asyncio
import gc
import io
import re
import signal
import sys
import threading
import time
from io import StringIO

import pytest

from tldm import LineTldm, tldm, tproduct, training_tldm, tspinner, tzip
from tldm.extensions.asyncio import tldm_asyncio
from tldm.extensions.concurrent import process_map, thread_map
from tldm.std import TldmDefaultWriteLock
from tldm.utils import (
    CallbackIOWrapper,
    disp_len,
    disp_trim,
    format_interval,
    format_meter,
    format_num,
    format_sizeof,
)


def last(out):
    return re.split(r"[\r\n]", out.getvalue().rstrip())[-1]


def square(x):
    return x * x


# --- display


def test_tzip_uses_shortest_length():
    out = StringIO()
    assert len(list(tzip(range(100), range(3), file=out))) == 3
    assert "3/3" in last(out)
    out = StringIO()
    assert len(list(tzip((i for i in range(9)), range(3), file=out))) == 3
    assert "3/3" in last(out)


def test_tproduct_unknown_length():
    out = StringIO()
    assert len(list(tproduct([1, 2], (i for i in range(2)), file=out))) == 4
    assert last(out).startswith("4it")


def test_reading_does_not_change_eta():
    with tldm(total=100, file=StringIO(), eta_smoothing=0.3, mininterval=0) as bar:
        for i in range(1, 4):
            bar._time = lambda i=i: bar.start_t + i**2
            bar.update(5)
        assert len({str(bar) for _ in range(5)}) == 1


def test_reset_clears_initial():
    with tldm(total=10, initial=5, file=StringIO()) as bar:
        bar.reset()
        assert (bar.n, bar.initial) == (0, 0)


def test_title_is_cleared_and_not_counted():
    out = StringIO()
    with tldm(total=1, file=out, title=True) as bar:
        bar.update()
    assert "\x1b]9;4;1;" in out.getvalue()
    assert out.getvalue().rindex("\x1b]9;4;0\x07") > out.getvalue().rindex("\x1b]9;4;1;")
    assert disp_len("\x1b]9;4;1;50\x07 50%|") == 5


def test_hyperlinks():
    link = "\x1b]8;;http://x\x07{}\x1b]8;;\x07"
    assert disp_len(link.format("ab")) == 2
    assert disp_trim(link.format("abcdef"), 3) == link.format("abc")


def test_newlines_are_replaced():
    out = StringIO()
    with tldm(total=1, desc="a\nb", postfix="c\r\nd", file=out):
        pass
    assert out.getvalue().count("\n") == 1
    assert "a b" in out.getvalue() and "c d" in out.getvalue()


@pytest.mark.parametrize("total", [None, 2])
def test_description_colons(total):
    out = StringIO()
    with tldm(total=total, file=out, bar_format="{desc}: {n}") as bar:
        assert str(bar) == "0"
        bar.set_description("d")
        assert str(bar) == "d: 0"
        bar.set_description_str("raw")
        bar.bar_format = None
        assert str(bar).startswith("raw") and not str(bar).startswith("raw:")
    assert format_meter(1, None, 1, prefix="d: ").startswith("d: 1it")


def test_paused_time_is_excluded():
    with tldm(total=3, file=StringIO()) as bar:
        now = bar.start_t
        bar._time = lambda: now
        bar.pause()
        now += 5
        assert bar.format_dict["elapsed"] == 0
        bar.reset()
        assert bar.last_pause_t == 0


def test_delay_applies_to_every_refresh():
    out = StringIO()
    with tldm(total=3, file=out, delay=60) as bar:
        bar.set_postfix(a=1)
        bar.refresh()
    assert out.getvalue() == ""


def test_formatting():
    assert format_sizeof(0.0005) == "0.00"
    assert format_sizeof(float("inf")) == "inf"
    assert format_interval(float("inf")) == "?"
    assert format_num(True) == "True"
    assert format_num(10**400) == str(10**400)
    rate = format_meter(6, 10, 1, unit_scale=2, initial=5, bar_format="{rate_fmt}")
    assert rate.strip() == "2.00it/s"


def test_update_reports_display():
    with tldm(total=2, file=StringIO(), mininterval=0) as bar:
        assert bar.update() is True
    with tldm(total=2, file=StringIO(), disable=True) as bar:
        assert bar.update() is None


# --- crashes


def test_without_stderr(monkeypatch):
    monkeypatch.setattr(sys, "stderr", None)
    assert list(tldm(range(3))) == [0, 1, 2]


def test_invalid_colour_warns():
    with pytest.warns(Warning, match="Unknown colour"):
        tldm(total=1, file=StringIO(), colour="#gggggg").close()


def test_io_wrapper_counts():
    class Stream:
        def read(self):
            return None

        def write(self, data):
            return 2

    counts = []
    assert CallbackIOWrapper(counts.append, Stream(), "read").read() is None
    CallbackIOWrapper(counts.append, Stream(), "write").write(b"12345678")
    assert counts == [0, 2]


def test_wrapattr_keeps_units():
    with tldm.wrapattr(io.BytesIO(b"12"), "read", file=StringIO(), unit="x") as stream:
        assert stream.read() == b"12"


@pytest.mark.skipif(not hasattr(signal, "SIGWINCH"), reason="requires SIGWINCH")
def test_resize_handler(monkeypatch):
    calls = []
    original = signal.signal(signal.SIGWINCH, lambda *_: calls.append(1))
    try:
        monkeypatch.setattr(tldm, "_resize_handler_registered", False)
        errors = []

        def create():
            try:
                tldm(total=1, file=sys.stderr).close()
            except Exception as e:
                errors.append(e)

        thread = threading.Thread(target=create)
        thread.start()
        thread.join()
        assert not errors and not tldm._resize_handler_registered

        tldm(total=1, file=sys.stderr).close()
        signal.raise_signal(signal.SIGWINCH)
        assert calls == [1]
    finally:
        signal.signal(signal.SIGWINCH, original)


def test_bars_are_restored_after_an_error():
    out = StringIO()
    with tldm(total=3, file=out, leave=False) as bar:
        with pytest.raises(ZeroDivisionError), tldm.external_write_mode(file=out):
            raise ZeroDivisionError
        assert "0/3" in last(out)
        assert bar.get_lock().acquire(False)
        bar.get_lock().release()


# --- helpers


def test_process_map_chunksize():
    out = StringIO()
    assert process_map(square, range(20), chunksize=5, max_workers=2, file=out) == [
        i * i for i in range(20)
    ]
    assert "20/20" in last(out)


def test_process_map_after_another_lock_is_deleted():
    # the multiprocessing lock is shared by every instance
    lock = TldmDefaultWriteLock()
    del lock
    gc.collect()
    assert process_map(square, range(2), max_workers=1, file=StringIO()) == [0, 1]


def test_thread_map_ignores_chunksize():
    out = StringIO()
    thread_map(square, range(20), chunksize=5, max_workers=2, file=out)
    assert "20/20" in last(out)


def test_training_unknown_steps():
    with training_tldm(1, file=StringIO()) as trainer:
        for _ in trainer.epochs():
            for _ in trainer.steps(i for i in range(2)):
                assert trainer.step_bar.total is None


def test_asyncio_gather_cancelled_child():
    async def cancelled():
        raise asyncio.CancelledError

    async def one():
        return 1

    async def main():
        return await tldm_asyncio.gather(
            one(), cancelled(), return_exceptions=True, file=StringIO()
        )

    first, second = asyncio.run(main())
    assert first == 1 and isinstance(second, asyncio.CancelledError)


def test_asyncio_gather_timeout_and_duplicates():
    async def main():
        async def one():
            return 1

        coro = one()
        assert await tldm_asyncio.gather(coro, coro, file=StringIO()) == [1, 1]
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await tldm_asyncio.gather(asyncio.sleep(30), timeout=0.01, file=StringIO())
        assert time.monotonic() - start < 10

    asyncio.run(main())


def test_asyncio_as_completed_unsized():
    async def one():
        return 1

    async def main():
        out = StringIO()
        tasks = tldm_asyncio.as_completed((one() for _ in range(3)), file=out)
        assert [await t for t in tasks] == [1, 1, 1]
        assert "3/3" in last(out)

    asyncio.run(main())


def test_pandas_axis_and_total():
    pd = pytest.importorskip("pandas")
    from tldm.extensions import tldm_pandas

    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    for axis, count in (("rows", 2), ("index", 2), (0, 2), ("columns", 3), (1, 3)):
        out = StringIO()
        tldm_pandas(file=out)
        df.progress_apply(sum, axis=axis)
        assert f"{count}/{count}" in last(out)
    out = StringIO()
    tldm_pandas(file=out, total=7)
    for _ in range(2):
        out.truncate(0)
        df.progress_apply(sum)
        assert "/7" in out.getvalue()


def test_rich_description_and_summary():
    tldm_rich = pytest.importorskip("tldm.extensions.rich").tldm_rich
    out = StringIO()
    with tldm_rich(total=2, file=out, ncols=80, summary=True) as bar:
        bar.set_description("late")
        bar.update(2)
    assert "late: " in out.getvalue() and "late: :" not in out.getvalue()
    assert "summary" in out.getvalue()


# --- tracking of bars


@pytest.mark.parametrize("action", ["create", "write", "monitor"])
def test_abandoned_loop_collected_while_iterating_bars(monkeypatch, action):
    class Cycle:
        pass

    gc.collect()
    gc.disable()
    bars = [tldm(total=1, file=StringIO()) for _ in range(3)]
    try:
        cycle = Cycle()
        cycle.self = cycle
        cycle.loop = iter(tldm(range(3), file=StringIO()))
        next(cycle.loop)
        del cycle
        assert len(tldm._instances) == 4

        # collect garbage in the middle of the first iteration
        original = type(tldm._instances).__iter__

        def collecting_iter(self):
            for i, item in enumerate(original(self)):
                if i == 0:
                    gc.collect()
                yield item

        monkeypatch.setattr(type(tldm._instances), "__iter__", collecting_iter)
        if action == "create":
            tldm(total=1, file=StringIO()).close()
        elif action == "write":
            tldm.write("message", file=StringIO())
        else:
            tldm._instances.copy()
        assert len(tldm._instances) == 3
    finally:
        gc.enable()
        for bar in bars:
            bar.close()


def test_disabled_bars_do_not_use_the_lock():
    class ForbiddenLock:
        def acquire(self, *_, **__):
            raise AssertionError("a disabled bar used the lock")

        release = __enter__ = __exit__ = acquire

    default_lock = tldm.get_lock()
    tldm.set_lock(ForbiddenLock())
    try:
        assert list(tldm(range(3), disable=True)) == [0, 1, 2]
        with tldm(total=3, disable=True, position=1) as bar:
            bar.update()
            bar.set_postfix(a=1)
            with bar.section("phase"):
                bar.refresh()
            bar.reset()
        assert list(LineTldm(range(2), disable=True)) == [0, 1]
        with tspinner("wait", disable=True):
            pass
    finally:
        tldm.set_lock(default_lock)

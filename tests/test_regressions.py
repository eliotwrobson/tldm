"""Regression tests for bugs in the core bar."""

import subprocess
import sys
import threading
from io import StringIO

import pytest

from tldm import tldm
from tldm.std import TldmDefaultWriteLock


class FakeTime:
    def __init__(self, bar):
        self.t = 0.0
        bar._time = lambda: self.t
        bar.start_t = bar.last_print_t = 0.0


def test_final_rate_is_overall_average():
    out = StringIO()
    with tldm(total=20, file=out, mininterval=0.1, miniters=1) as bar:
        clock = FakeTime(bar)
        for _ in range(20):
            clock.t += 0.5
            bar.update()
    assert "20/20 [00:10<00:00,  2.00it/s]" in out.getvalue().rsplit("\r", 1)[-1]


def test_eta_without_smoothing():
    with tldm(total=10, file=StringIO(), smoothing=0, mininterval=0) as bar:
        clock = FakeTime(bar)
        clock.t = 5
        bar.update(5)
        assert bar.format_dict["remaining_s"] == 5
        assert "[00:05<00:05,  1.00it/s]" in str(bar)


def test_eta_of_resumed_bar():
    with tldm(total=100, initial=90, file=StringIO(), mininterval=0) as bar:
        clock = FakeTime(bar)
        clock.t = 1
        bar.update()
        assert bar.format_dict["remaining_s"] == 9


@pytest.mark.parametrize("smoothing", [0, 0.3])
def test_infinite_total(smoothing):
    out = StringIO()
    bar = tldm(iter(range(3)), total=float("inf"), file=out, mininterval=0, smoothing=smoothing)
    assert list(bar) == [0, 1, 2]
    assert "3it [" in out.getvalue()


def test_disable_none_is_silent_unless_tty():
    class TTY(StringIO):
        def isatty(self):
            return True

    out, tty = StringIO(), TTY()
    assert list(tldm(range(3), file=out, disable=None)) == [0, 1, 2]
    assert list(tldm(range(3), file=tty, disable=None)) == [0, 1, 2]
    assert out.getvalue() == ""
    assert "3/3" in tty.getvalue()


def test_disabled_bar_still_records_stats():
    bar = tldm(range(3), desc="job", disable=True, metric_window=2, cpu_time=True)
    with bar.section("load"):
        pass
    bar.mark("step")
    bar.set_metrics(loss=1)
    bar.set_metrics(loss=2)
    bar.set_throughput(tokens=5)
    summary = bar.summary_dict()
    assert summary["desc"] == "job"
    assert summary["metrics"] == {"loss": 1.5}
    assert summary["timings"].keys() == {"load", "step"}
    assert "tokens" in summary["throughput"]
    bar.reset()
    assert bar.summary_dict()["metrics"] == {}


def test_unknown_argument():
    with pytest.raises(TypeError, match="mininterva"):
        tldm(range(3), mininterva=5)


def test_lock_args_nonblocking():
    class Bar(tldm):
        pass

    Bar.set_lock(TldmDefaultWriteLock())
    lock = Bar.get_lock()

    def in_thread(func):
        result = []
        thread = threading.Thread(target=lambda: result.append(func()))
        thread.start()
        thread.join()
        return result[0]

    def try_lock():
        acquired = lock.acquire(False)
        if acquired:
            lock.release()
        return acquired

    out = StringIO()
    with Bar(total=3, file=out, lock_args=(False,), mininterval=0) as bar:
        bar.update()
        assert "1/3" in out.getvalue()
        assert in_thread(try_lock)

        with lock:
            assert not in_thread(try_lock)
            before = out.getvalue()
            in_thread(lambda: bar.refresh(lock_args=(False,)))
            assert out.getvalue() == before
        assert in_thread(try_lock)


def test_partially_acquired_lock_is_released():
    lock = TldmDefaultWriteLock()
    first, second = threading.Lock(), threading.Lock()
    lock.locks = [first, second]
    second.acquire()
    assert not lock.acquire(False)
    assert not first.locked()


def test_rate_format():
    out = StringIO()
    with tldm(total=10, file=out, rate_format=".0f", bar_format="{rate_fmt}") as bar:
        clock = FakeTime(bar)
        clock.t = 4
        bar.update(10)
    assert out.getvalue().rsplit("\r", 1)[-1].strip() == "2it/s"


def test_import_is_lazy():
    code = (
        "import sys, tldm; "
        "assert not {'wcwidth', 'importlib.metadata', 'pandas', 'IPython'} & set(sys.modules); "
        "assert tldm.__version__"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

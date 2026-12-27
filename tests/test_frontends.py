"""Tests for the rich, line-oriented and spinner frontends."""

import time
from io import StringIO

import pytest

from tldm import LineTldm, tldm, tspinner


class TTY(StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def test_rich():
    tldm_rich = pytest.importorskip("tldm.extensions.rich").tldm_rich
    out = StringIO()
    for _ in tldm_rich(range(2), desc="outer", file=out, ncols=80):
        assert list(tldm_rich(range(3), desc="inner", file=out)) == [0, 1, 2]
    assert tldm_rich._progress is None
    assert "outer" in out.getvalue() and "2/2" in out.getvalue()
    assert "3/3" in out.getvalue()


def test_rich_rate_format():
    tldm_rich = pytest.importorskip("tldm.extensions.rich").tldm_rich
    out = StringIO()
    with tldm_rich(total=4, file=out, ncols=80, rate_format=".0f") as bar:
        bar._time = lambda: bar.start_t + 2
        bar.update(4)
    assert "2it/s" in out.getvalue() and "2.00it/s" not in out.getvalue()


def test_lines():
    out = StringIO()
    assert list(LineTldm(range(3), file=out, mininterval=0, bar_format="{n}")) == [0, 1, 2]
    assert out.getvalue() == "0\n1\n2\n3\n"


def test_lines_are_throttled():
    out = StringIO()
    with LineTldm(total=5, file=out, bar_format="{n}{postfix}") as bar:
        for i in range(5):
            bar.set_postfix(i=i)
            bar.update()
    assert out.getvalue() == "0\n5, i=4\n"


def test_lines_interval():
    out = StringIO()
    bar = LineTldm(total=6, file=out, mininterval=1, miniters=1, bar_format="{n}")
    now = bar.start_t
    # each clock read takes a little time
    drift = iter(range(10**6))
    bar._time = lambda: now + next(drift) * 1e-6
    for _ in range(6):
        now += 0.5
        bar.update()
    bar.close()
    assert out.getvalue() == "0\n2\n4\n6\n"


def test_lines_write_and_nesting():
    out = StringIO()
    kwargs = {"file": out, "bar_format": "{desc} {n}"}
    with LineTldm(desc="a", **kwargs) as a:
        with LineTldm(desc="b", leave=False, **kwargs) as b:
            b.update()
            tldm.write("message", file=out)
        a.update()
    assert out.getvalue() == "a 0\nb 0\nmessage\na 1\n"


@pytest.mark.parametrize("kwargs", [{"disable": True}, {"delay": 60}])
def test_lines_silent(kwargs):
    out = StringIO()
    list(LineTldm(range(3), file=out, **kwargs))
    assert out.getvalue() == ""


def wait_for(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_spinner():
    out = TTY()
    with tspinner("Building", file=out, mininterval=0.01) as spinner:
        wait_for(lambda: out.getvalue().count("\r") > 3)
        spinner.set_description("Linking")
    output = out.getvalue()
    assert "⠋ Building: 00:00" in output
    assert output.endswith("✓ Linking: 00:00\n") or "✓ Linking: 00:0" in output
    time.sleep(0.05)
    assert out.getvalue() == output


def test_spinner_error():
    out = TTY()
    with pytest.raises(ZeroDivisionError), tspinner("Bad", file=out, ascii=True):
        1 / 0  # noqa: B018
    assert "x Bad" in out.getvalue()


def test_spinner_without_terminal():
    out = StringIO()
    with tspinner("Building", file=out, mininterval=0.01, ascii=True):
        time.sleep(0.1)
    assert out.getvalue().count("\r") == 2


@pytest.mark.parametrize("kwargs", [{"disable": True}, {"delay": 60}])
def test_spinner_silent(kwargs):
    out = TTY()
    with tspinner("Building", file=out, **kwargs):
        pass
    assert out.getvalue() == ""


def test_spinner_delay():
    out = TTY()
    with tspinner("Building", file=out, delay=0.02, leave=False):
        wait_for(out.getvalue)
    assert out.getvalue().endswith("\r")

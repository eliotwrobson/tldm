import sys

import pytest

from tldm.notebook import tldm as tldm_notebook

pytest.importorskip("ipywidgets")


def widgets(bar):
    """Return the left text, progress and right text widgets."""
    return bar.container.children


def test_notebook_disabled_description():
    """Test that set_description works for disabled tldm_notebook"""
    with tldm_notebook(1, disable=True) as t:
        t.set_description("description")


def test_notebook_disabled_display():
    """Test that display is a no-op for disabled tldm_notebook."""
    with tldm_notebook(1, disable=True) as t:
        assert t.display() is False


@pytest.mark.parametrize(
    "kwargs", [{}, {"ncols": 100}, {"ncols": "50%"}, {"dynamic_ncols": True}, {"delay": 1e-9}]
)
def test_notebook_iteration(kwargs):
    bar = tldm_notebook(range(3), desc="job", **kwargs)
    assert list(bar) == [0, 1, 2]
    left, progress, right = widgets(bar)
    assert "job" in left.value and "100%" in left.value
    assert "3/3" in right.value
    assert (progress.value, progress.max, progress.bar_style) == (3, 3, "success")


def test_notebook_does_not_print_text_bar(capsys):
    list(tldm_notebook(range(3), display=False))
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.parametrize("total", [None, float("inf")])
def test_notebook_unknown_total(total):
    bar = tldm_notebook((i for i in range(3)), total=total)
    list(bar)
    assert "3/?" in widgets(bar)[2].value


def test_notebook_error_style():
    with pytest.raises(ZeroDivisionError), tldm_notebook(total=3) as bar:
        bar.update()
        1 / 0  # noqa: B018
    assert widgets(bar)[1].bar_style == "danger"


def test_notebook_complete_on_early_finish():
    with tldm_notebook(range(5), complete_bar_on_early_finish=True) as bar:
        for _ in bar:
            break
    progress = widgets(bar)[1]
    assert (progress.value, progress.bar_style) == (5, "success")


def test_notebook_reset_and_nested():
    outer = tldm_notebook(range(2), desc="outer")
    for _ in outer:
        list(tldm_notebook(range(2), desc="inner", leave=False))
    assert widgets(outer)[1].bar_style == "success"

    with tldm_notebook(total=2) as bar:
        bar.update(2)
        bar.reset(total=4)
        bar.update(4)
    assert widgets(bar)[1].max == 4


def test_auto_tldm_in_kernel(monkeypatch):
    """`trange` & co. use the notebook class inside a Jupyter kernel."""
    from types import SimpleNamespace

    from tldm.aliases import _get_auto_tldm

    shell = SimpleNamespace(config={"IPKernelApp": {}})
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: shell))
    assert _get_auto_tldm() is tldm_notebook

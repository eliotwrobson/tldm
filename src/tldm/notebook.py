"""
IPython/Jupyter Notebook progressbar decorator for iterators.
Includes a default `range` iterator printing to `stderr`.

"""

# import compatibility functions and utilities
import re
import sys
from collections.abc import Iterable, Iterator
from html import escape
from typing import Any, TextIO, TypeVar, cast
from weakref import proxy

# to inherit from the tldm class
from .std import tldm as std_tldm
from .utils import format_meter

try:
    from IPython.display import clear_output, display
    from ipywidgets import HTML, HBox, VBox
    from ipywidgets import FloatProgress as IProgress

    clear_output(wait=False)  # Necessary when rerunning cells
except ImportError:
    IProgress = None
    HBox = cast(Any, object)
    VBox = cast(Any, object)
    HTML = cast(Any, None)
    display = cast(Any, None)


T = TypeVar("T")

WARN_NOIPYW = (
    "IProgress not found. Please update jupyter and ipywidgets."
    " See https://ipywidgets.readthedocs.io/en/stable"
    "/user_install.html"
)


class TldmHBox(HBox):
    """`ipywidgets.HBox` with a pretty representation"""

    def _json_(self, pretty: bool | None = None) -> dict[str, Any]:
        pbar = getattr(self, "pbar", None)
        if pbar is None:
            return {}
        d: dict[str, Any] = pbar.format_dict
        if pretty is not None:
            d["ascii"] = not pretty
        return d

    def __repr__(self, pretty: bool = False) -> str:
        pbar = getattr(self, "pbar", None)
        if pbar is None:
            return str(super().__repr__())
        return str(format_meter(**self._json_(pretty)))

    def _repr_pretty_(self, pp: Any, *_: Any, **__: Any) -> None:
        pp.text(self.__repr__(True))


class tldm_notebook(std_tldm[T]):
    """
    Experimental IPython/Jupyter Notebook widget using tldm!
    """

    outer_container: Any = None

    @staticmethod
    def status_printer(
        _: TextIO | None,
        total: int | float | None = None,
        desc: str | None = None,
        ncols: int | str | None = None,
    ) -> TldmHBox:
        """
        Manage the printing of an IPython/Jupyter Notebook progress bar widget.
        """
        # Fallback to text bar if there's no total
        # DEPRECATED: replaced with an 'info' style bar
        # if not total:
        #    return super(tldm_notebook, tldm_notebook).status_printer(file)

        # fp = file

        # Prepare IPython progress bar
        if IProgress is None:  # #187 #451 #558 #872
            raise ImportError(WARN_NOIPYW)
        if total:
            pbar = IProgress(min=0, max=total)
        else:  # No total? Show info style bar with no progress tldm status
            pbar = IProgress(min=0, max=1)
            pbar.bar_style = "info"
            if ncols is None:
                pbar.layout.width = "20px"

        ltext = HTML()
        rtext = HTML()
        if desc:
            ltext.value = desc
        container = TldmHBox(children=[ltext, pbar, rtext])
        # Prepare layout
        if ncols is not None:  # use default style of ipywidgets
            # ncols could be 100, "100px", "100%"
            ncols = str(ncols)  # ipywidgets only accepts string
            try:
                if int(ncols) > 0:  # isnumeric and positive
                    ncols += "px"
            except ValueError:
                pass
            pbar.layout.flex = "2"
            container.layout.width = ncols
            container.layout.display = "inline-flex"
            container.layout.flex_flow = "row wrap"

        return container

    def display(
        self,
        msg: str | None = None,
        pos: int | None = None,
        # additional signals
        close: bool = False,
        bar_style: str | None = None,
        check_delay: bool = True,
    ) -> bool:
        # Note: contrary to native tldm, msg='' does NOT clear bar
        # goal is to keep all infos if error happens so user knows
        # at which iteration the loop failed.

        # NB: `disable` is also set once closed, when the style still has to change
        if not hasattr(self, "container"):
            return False

        if not msg and not close:
            d = self.format_dict
            d["ncols"] = None  # the widget's layout controls the width
            # remove {bar}
            d["bar_format"] = (d["bar_format"] or "{l_bar}<bar/>{r_bar}").replace(
                "{bar}", "<bar/>"
            )
            msg = str(format_meter(**d))

        ltext, pbar, rtext = self.container.children
        if self.total and self.total != float("inf"):
            pbar.max = self.total
        pbar.value = self.n

        if msg:
            msg = msg.replace(" ", "\u2007")  # fix html space padding
            # html escape special characters (like '&')
            if "<bar/>" in msg:
                left, right = map(escape, re.split(r"\|?<bar/>\|?", msg, maxsplit=1))
            else:
                left, right = "", escape(msg)

            # Update description
            ltext.value = left
            # never clear the bar (signal: msg='')
            if right:
                rtext.value = right

        # Change bar style
        # Hack-ish way to avoid the danger bar_style being overridden by
        # success because the bar gets closed after the error...
        if bar_style and (pbar.bar_style != "danger" or bar_style != "success"):
            pbar.bar_style = bar_style

        # Special signal to close the bar
        if close and pbar.bar_style != "danger":  # hide only if no error
            # Remove self.container from the list of children of outer_container
            tldm_notebook.outer_container.children = tuple(
                c for c in tldm_notebook.outer_container.children if c is not self.container
            )
            try:
                self.container.close()
                if abs(self.pos) == 0:
                    tldm_notebook.outer_container.close()
            except AttributeError:
                self.container.visible = False
            self.container.layout.visibility = "hidden"  # IPYW>=8

        if check_delay and self.delay > 0 and not self.displayed:
            tldm_notebook.outer_container.children += (self.container,)
            if abs(self.pos) == 0:
                display(tldm_notebook.outer_container)
            self.displayed: bool = True

        return False

    @property
    def colour(self) -> str | None:
        if hasattr(self, "container"):
            result: str | None = self.container.children[-2].style.bar_color
            return result
        return None

    @colour.setter
    def colour(self, bar_color: str | None) -> None:
        if hasattr(self, "container"):
            self.container.children[-2].style.bar_color = bar_color

    def __init__(self, iterable: Iterable[T] | None = None, *args: Any, **kwargs: Any) -> None:
        """
        Supports the usual `tldm.tldm` parameters as well as those listed below.

        Parameters
        ----------
        display  : Whether to call `display(self.container)` immediately
            [default: True].
        """
        kwargs = kwargs.copy()
        # Setup default output
        file_kwarg = kwargs.get("file", sys.stderr)
        if file_kwarg is sys.stderr or file_kwarg is None:
            kwargs["file"] = sys.stdout  # avoid the red block in IPython

        # Initialize parent class + avoid printing by using gui=True
        kwargs["gui"] = True
        kwargs["title"] = False  # not a terminal
        # convert disable = None to False
        kwargs["disable"] = bool(kwargs.get("disable", False))
        colour = kwargs.pop("colour", None)
        display_here = kwargs.pop("display", True)
        # may be a CSS width such as "50%", which only applies to the widget
        ncols = kwargs.get("ncols")
        if not isinstance(ncols, int):
            kwargs["ncols"] = None
        super().__init__(iterable, *args, **kwargs)
        if self.disable or not kwargs["gui"]:
            self.disp = lambda *_, **__: None
            return

        # Get bar width
        # Note: We allow str here for notebook compatibility even though parent expects int | None
        width = "100%" if self.force_dynamic_ncols_update else ncols
        self._auto_width = width is None

        # Replace with IPython progress bar display (with correct total)

        total = None if self.total == float("inf") else self.total

        if abs(self.pos) == 0:
            tldm_notebook.outer_container = VBox()

        self.container = self.status_printer(self.fp, total, self.desc, width)

        self.container.pbar = proxy(self)
        self.displayed = False
        if display_here and self.delay <= 0:
            tldm_notebook.outer_container.children += (self.container,)
            if abs(self.pos) == 0:
                display(tldm_notebook.outer_container)
            self.displayed = True
        self.disp = self.display
        self.colour = colour

        # Print initial bar state
        self.display(check_delay=False)

    def __iter__(self) -> Iterator[T]:
        try:
            it = super().__iter__()
            # return super(tldm...) will not catch exception
            yield from it
        # NB: except ... [ as ...] breaks IPython async KeyboardInterrupt
        except:  # NOQA
            self.disp(bar_style="danger")
            raise
        # NB: don't `finally: close()`
        # since this could be a shared bar which the user will `reset()`

    def update(self, n: int | float = 1) -> bool | None:
        try:
            return super().update(n=n)
        # NB: except ... [ as ...] breaks IPython async KeyboardInterrupt
        except:  # NOQA
            # cannot catch KeyboardInterrupt when using manual tldm
            # as the interrupt will most likely happen on another statement
            self.disp(bar_style="danger")
            raise
        # NB: don't `finally: close()`
        # since this could be a shared bar which the user will `reset()`

    def close(self) -> None:
        if self.disable:
            return
        super().close()
        # Try to detect if there was an error or KeyboardInterrupt
        # in manual mode: if n < total, things probably got wrong
        pos = abs(self.pos)
        leave = pos == 0 if self.leave is None else self.leave
        if self._close_with_exception or (self.total and self.n < self.total):
            self.disp(bar_style="danger", check_delay=False)
        else:
            if leave:
                self.disp(bar_style="success", check_delay=False)
            else:
                self.disp(close=True, check_delay=False)

    def _display_final_bar(self) -> None:
        super()._display_final_bar()
        # undo the "danger" style when `complete_bar_on_early_finish` fills the bar
        if (
            hasattr(self, "container")
            and self.complete_bar_on_early_finish
            and not self._close_with_exception
            and self.n == self.total
        ):
            self.container.children[1].bar_style = "success"

    def clear(self, *_: Any, **__: Any) -> None:
        pass

    def reset(self, total: int | float | None = None) -> None:
        """
        Resets to 0 iterations for repeated use.

        Consider combining with `leave=True`.

        Parameters
        ----------
        total  : int or float, optional. Total to use for the new bar.
        """
        if self.disable:
            return super().reset(total=total)
        _, pbar, _ = self.container.children
        pbar.bar_style = ""
        if total is not None:
            pbar.max = total
            if not self.total and self._auto_width:  # no longer unknown total
                pbar.layout.width = None  # reset width
        return super().reset(total=total)


tldm = tldm_notebook

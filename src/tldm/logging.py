"""
Helper functionality for interoperability with stdlib `logging`.
"""

import logging
import sys
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from .std import tldm as std_tldm


class TldmLoggingHandler(logging.StreamHandler):
    def __init__(
        self,
        tldm_class: "type[std_tldm] | None" = None,
    ) -> None:
        super().__init__()
        if tldm_class is None:
            from .std import tldm

            self.tldm_class: type[std_tldm] = tldm
        else:
            self.tldm_class = tldm_class

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.tldm_class.write(msg, file=self.stream, end=self.terminator)
            self.flush()
        except (KeyboardInterrupt, SystemExit):
            raise
        except:  # noqa: E722  # pylint: disable=bare-except
            self.handleError(record)


def _is_console_logging_handler(
    handler: logging.Handler,
) -> TypeGuard[logging.StreamHandler]:
    return isinstance(handler, logging.StreamHandler) and handler.stream in (
        sys.stdout,
        sys.stderr,
    )


def _redirect_handler(handler: logging.Handler, tldm_class: "type[std_tldm]") -> logging.Handler:
    """Return an equivalent handler using `tldm_class.write()` if it logs to the console."""
    if not _is_console_logging_handler(handler):
        return handler
    tldm_handler = TldmLoggingHandler(tldm_class)
    tldm_handler.setFormatter(handler.formatter)
    tldm_handler.setLevel(handler.level)
    tldm_handler.stream = handler.stream
    tldm_handler.terminator = handler.terminator
    # Copy filters from original handler (issue #1581)
    for f in handler.filters:
        tldm_handler.addFilter(f)
    return tldm_handler


@contextmanager
def logging_redirect_tldm(
    loggers: list[logging.Logger] | None = None,
    tldm_class: "type[std_tldm] | None" = None,
) -> Generator[None]:
    """
    Context manager redirecting console logging to `tldm.write()`, leaving
    other logging handlers (e.g. log files) unaffected.

    Parameters
    ----------
    loggers  : list, optional
      Which handlers to redirect (default: [logging.root]).
    tldm_class  : optional

    Example
    -------
    ```python
    import logging
    from tldm import trange
    from tldm.logging import logging_redirect_tldm

    LOG = logging.getLogger(__name__)

    if __name__ == '__main__':
        logging.basicConfig(level=logging.INFO)
        with logging_redirect_tldm():
            for i in trange(9):
                if i == 4:
                    LOG.info("console logging redirected to `tldm.write()`")
        # logging restored
    ```
    """
    if loggers is None:
        loggers = [logging.root]
    if tldm_class is None:
        from .std import tldm as tldm_class
    original_handlers_list = [logger.handlers for logger in loggers]
    try:
        for logger in loggers:
            logger.handlers = [_redirect_handler(h, tldm_class) for h in logger.handlers]
        yield
    finally:
        for logger, original_handlers in zip(loggers, original_handlers_list):
            logger.handlers = original_handlers


@contextmanager
def tldm_logging_redirect(
    *args: Any,
    **kwargs: Any,
) -> "Generator[std_tldm]":
    """
    Convenience shortcut for:
    ```python
    with tldm_class(*args, **tldm_kwargs) as pbar:
        with logging_redirect_tldm(loggers=loggers, tldm_class=tldm_class):
            yield pbar
    ```

    Parameters
    ----------
    tldm_class  : optional, (default: tldm.std.tldm).
    loggers  : optional, list.
    **tldm_kwargs  : passed to `tldm_class`.
    """
    tldm_kwargs = dict(kwargs)
    loggers = tldm_kwargs.pop("loggers", None)
    tldm_class = tldm_kwargs.pop("tldm_class", None)
    if tldm_class is None:
        from .std import tldm as tldm_class
    with tldm_class(*args, **tldm_kwargs) as pbar:
        with logging_redirect_tldm(loggers=loggers, tldm_class=tldm_class):
            yield pbar

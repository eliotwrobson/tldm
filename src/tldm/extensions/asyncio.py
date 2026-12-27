"""
Asynchronous progressbar decorator for iterators.
"""

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, cast, overload

if TYPE_CHECKING:
    from ..std import tldm as _BaseTldm
else:
    from ..aliases import auto_tldm as _BaseTldm

T = TypeVar("T")
R = TypeVar("R")


class tldm_asyncio(_BaseTldm[T]):
    """
    Asynchronous-friendly version of tldm.

    Like `auto_tldm`, this displays a widget in notebooks.
    """

    def __init__(
        self,
        iterable: Iterable[T] | AsyncIterable[T] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(cast(Any, iterable), *args, **kwargs)
        self.iterable_awaitable = False
        self.iterable_next: Callable[[], Any]
        if iterable is not None:
            if hasattr(iterable, "__anext__"):
                self.iterable_next = cast(Any, iterable).__anext__
                self.iterable_awaitable = True
            elif isinstance(iterable, AsyncIterable):
                self.iterable_iterator = iterable.__aiter__()
                self.iterable_next = self.iterable_iterator.__anext__
                self.iterable_awaitable = True
            elif hasattr(iterable, "__next__"):
                self.iterable_next = cast(Any, iterable).__next__
            else:
                self.iterable_iterator = iter(iterable)
                self.iterable_next = self.iterable_iterator.__next__

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> T:
        try:
            res = self.iterable_next()
            if self.iterable_awaitable:
                res = await res
            self.update()
            return cast(T, res)
        except (StopIteration, StopAsyncIteration):
            self._close_with_exception = False
            self.close()
            raise StopAsyncIteration from None
        except BaseException:
            self._close_with_exception = True
            self.close()
            raise

    def send(self, *args: Any, **kwargs: Any) -> Any:
        return cast(Any, self.iterable).send(*args, **kwargs)

    @classmethod
    def as_completed(
        cls,
        fs: Iterable[Awaitable[R]],
        *,
        loop: Any = None,
        timeout: float | None = None,
        total: int | float | None = None,
        **tldm_kwargs: Any,
    ) -> Iterator[Awaitable[R]]:
        """
        Wrapper for `asyncio.as_completed`. `loop` is ignored.
        """
        fs = set(fs)  # duplicates are only awaited once
        if total is None:
            total = len(fs)
        yield from cast(Any, cls)(
            asyncio.as_completed(fs, timeout=timeout),
            total=total,
            **tldm_kwargs,
        )

    @overload
    @classmethod
    async def gather(
        cls,
        *fs: Awaitable[R],
        loop: Any = ...,
        timeout: float | None = ...,
        total: int | float | None = ...,
        return_exceptions: Literal[False] = ...,
        **tldm_kwargs: Any,
    ) -> list[R]: ...
    @overload
    @classmethod
    async def gather(
        cls,
        *fs: Awaitable[R],
        loop: Any = ...,
        timeout: float | None = ...,
        total: int | float | None = ...,
        return_exceptions: bool,
        **tldm_kwargs: Any,
    ) -> list[R | BaseException]: ...
    @classmethod
    async def gather(
        cls,
        *fs: Awaitable[Any],
        loop: Any = None,
        timeout: float | None = None,
        total: int | float | None = None,
        return_exceptions: bool = False,
        **tldm_kwargs: Any,
    ) -> list[Any]:
        """
        Wrapper for `asyncio.gather`. `loop` is ignored.

        Raises `TimeoutError` and cancels anything unfinished after `timeout` seconds.
        """
        with cls(total=len(fs) if total is None else total, **tldm_kwargs) as bar:
            # the same coroutine may be passed multiple times, but only awaited once
            unique = {f: asyncio.ensure_future(f) for f in dict.fromkeys(fs)}
            futures = [unique[f] for f in fs]
            for future in futures:
                future.add_done_callback(lambda _: bar.update())
            async with asyncio.timeout(timeout):
                return await asyncio.gather(*futures, return_exceptions=return_exceptions)

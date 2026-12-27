from typing import Any

from ._monitor import TMonitor as TMonitor
from .aliases import auto_tldm as auto_tldm
from .aliases import tbatched as tbatched
from .aliases import tchain as tchain
from .aliases import tcombinations as tcombinations
from .aliases import tenumerate as tenumerate
from .aliases import tmap as tmap
from .aliases import tpermutations as tpermutations
from .aliases import tproduct as tproduct
from .aliases import trange as trange
from .aliases import tzip as tzip
from .extensions.lines import LineTldm as LineTldm
from .extensions.spinner import tspinner as tspinner
from .extensions.training import TrainingTldm as TrainingTldm
from .extensions.training import training_tldm as training_tldm
from .std import tldm as tldm


def __getattr__(name: str) -> Any:
    # resolved on first use since `importlib.metadata` is slow to import
    if name == "__version__":
        from importlib.metadata import version

        globals()["__version__"] = value = version("tldm")
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Syntactic sugar for pandas integration
def pandas(**tldm_kwargs) -> None:
    """
    Register tldm with pandas to enable progress_apply, progress_map, etc.

    This is a convenience function that imports and calls tldm_pandas.
    Automatically uses the appropriate progress bar for your environment
    (terminal or Jupyter notebook).

    Parameters
    ----------
    **tldm_kwargs : dict
        Keyword arguments to pass to tldm instances created by pandas operations.
        Common options include: desc, total, leave, ncols, etc.

    Examples
    --------
    Using tldm.pandas():

    >>> import pandas as pd
    >>> import tldm
    >>> tldm.pandas(desc="Processing")  # Register with options
    >>> df.progress_apply(lambda x: x**2)

    Alternative import style:

    >>> from tldm import pandas
    >>> pandas()  # Register with default settings
    >>> df.progress_apply(lambda x: x**2)
    """
    from .extensions.pandas import tldm_pandas

    tldm_pandas(**tldm_kwargs)

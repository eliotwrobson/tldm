from contextlib import closing
from io import StringIO

from pytest import importorskip, mark

from tldm.extensions import tldm_pandas

np = importorskip("numpy")
random = importorskip("numpy.random")
rand = random.rand
randint = random.randint
pd = importorskip("pandas")


def test_pandas_setup():
    """Test tldm_pandas()"""
    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=True, ascii=True, total=123)
        series = pd.Series(randint(0, 50, (100,)))
        series.progress_apply(lambda x: x + 10)
        res = our_file.getvalue()
        assert "100/123" in res


def test_pandas_rolling_expanding():
    """Test pandas.(Series|DataFrame).(rolling|expanding)"""
    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=True, ascii=True)

        series = pd.Series(randint(0, 50, (123,)))
        res1 = series.rolling(10).progress_apply(lambda x: 1, raw=True)
        res2 = series.rolling(10).apply(lambda x: 1, raw=True)
        assert res1.equals(res2)

        res3 = series.expanding(10).progress_apply(lambda x: 2, raw=True)
        res4 = series.expanding(10).apply(lambda x: 2, raw=True)
        assert res3.equals(res4)

        expects = ["114it"]  # 123-10+1
        for exres in expects:
            our_file.seek(0)
            if our_file.getvalue().count(exres) < 2:
                our_file.seek(0)
                raise AssertionError(
                    f"\nExpected:\n{exres} at least twice.\nIn:\n{our_file.read()}\n"
                )


def test_pandas_series():
    """Test pandas.Series.progress_apply and .progress_map"""
    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=True, ascii=True)

        series = pd.Series(randint(0, 50, (123,)))
        res1 = series.progress_apply(lambda x: x + 10)
        res2 = series.apply(lambda x: x + 10)
        assert res1.equals(res2)

        res3 = series.progress_map(lambda x: x + 10)
        res4 = series.map(lambda x: x + 10)
        assert res3.equals(res4)

        expects = ["100%", "123/123"]
        for exres in expects:
            our_file.seek(0)
            if our_file.getvalue().count(exres) < 2:
                our_file.seek(0)
                raise AssertionError(
                    f"\nExpected:\n{exres} at least twice.\nIn:\n{our_file.read()}\n"
                )


@mark.filterwarnings("ignore:DataFrame.applymap has been deprecated:FutureWarning")
def test_pandas_data_frame():
    """Test pandas.DataFrame.progress_apply and .progress_applymap"""
    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=True, ascii=True)
        df = pd.DataFrame(randint(0, 50, (100, 200)))

        def task_func(x):
            return x + 1

        # applymap
        res1 = df.progress_applymap(task_func)
        res2 = df.applymap(task_func) if hasattr(df, "applymap") else df.map(task_func)
        assert res1.equals(res2)

        # map
        if hasattr(df, "map"):  # pandas>=2.1.0
            res1 = df.progress_map(task_func)
            res2 = df.map(task_func)
            assert res1.equals(res2)

        # apply unhashable
        res1 = []
        df.progress_apply(res1.extend)
        assert len(res1) == df.size

        # apply
        for axis in [0, 1, "index", "columns"]:
            res3 = df.progress_apply(task_func, axis=axis)
            res4 = df.apply(task_func, axis=axis)
            assert res3.equals(res4)

        our_file.seek(0)
        if our_file.read().count("100%") < 3:
            our_file.seek(0)
            raise AssertionError(
                f"\nExpected:\n100% at least three times\nIn:\n{our_file.read()}\n"
            )

        # apply_map, apply axis=0, apply axis=1
        expects = ["20000/20000", "200/200", "100/100"]
        for exres in expects:
            our_file.seek(0)
            if our_file.getvalue().count(exres) < 1:
                our_file.seek(0)
                raise AssertionError(
                    f"\nExpected:\n{exres} at least once.\nIn:\n{our_file.read()}\n"
                )


@mark.filterwarnings(
    "ignore:DataFrameGroupBy.apply operated on the grouping columns:FutureWarning"
)
def test_pandas_groupby_apply():
    """Test pandas.DataFrame.groupby(...).progress_apply"""
    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=False, ascii=True)

        df = pd.DataFrame(randint(0, 50, (500, 3)))
        df.groupby(0).progress_apply(lambda x: None)

        dfs = pd.DataFrame(randint(0, 50, (500, 3)), columns=list("abc"))
        dfs.groupby(["a"]).progress_apply(lambda x: None)

        df2 = df = pd.DataFrame({"a": randint(1, 8, 10000), "b": rand(10000)})
        res1 = df2.groupby("a").apply(np.maximum.reduce)
        res2 = df2.groupby("a").progress_apply(np.maximum.reduce)
        assert res1.equals(res2)

        our_file.seek(0)

        # don't expect final output since no `leave` and
        # high dynamic `miniters`
        nexres = "100%|##########|"
        if nexres in our_file.read():
            our_file.seek(0)
            raise AssertionError(f"\nDid not expect:\n{nexres}\nIn:{our_file.read()}\n")

    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=True, ascii=True)

        dfs = pd.DataFrame(randint(0, 50, (500, 3)), columns=list("abc"))
        dfs.loc[0] = [2, 1, 1]
        dfs["d"] = 100

        expects = ["500/500", "1/1", "4/4", "4/4"]
        dfs.groupby(dfs.index).progress_apply(lambda x: None)
        dfs.groupby("d").progress_apply(lambda x: None)
        dfs.T.groupby(dfs.columns).progress_apply(lambda x: None)
        dfs.T.groupby([2, 2, 1, 1]).progress_apply(lambda x: None)

        our_file.seek(0)
        if our_file.read().count("100%") < 4:
            our_file.seek(0)
            raise AssertionError(
                f"\nExpected:\n100% at least four times\nIn:\n{our_file.read()}\n"
            )

        for exres in expects:
            our_file.seek(0)
            if our_file.getvalue().count(exres) < 1:
                our_file.seek(0)
                raise AssertionError(
                    f"\nExpected:\n{exres} at least once.\nIn:\n{our_file.read()}\n"
                )


@mark.filterwarnings(
    "ignore:DataFrameGroupBy.apply operated on the grouping columns:FutureWarning"
)
def test_pandas_leave():
    """Test pandas with `leave=True`"""
    with closing(StringIO()) as our_file:
        df = pd.DataFrame(randint(0, 100, (1000, 6)))
        df[0] = np.tile(np.arange(100), 10)
        tldm_pandas(file=our_file, leave=True, ascii=True)
        df.groupby(0).progress_apply(lambda x: None)

        our_file.seek(0)

        exres = "100%|##########| 100/100"
        if exres not in our_file.read():
            our_file.seek(0)
            raise AssertionError(f"\nExpected:\n{exres}\nIn:{our_file.read()}\n")


def test_pandas_auto_alias():
    """Test that pandas extension uses auto_tldm"""
    from tldm.aliases import auto_tldm
    from tldm.std import tldm as std_tldm

    # Verify auto_tldm is being used in terminal environment
    # In terminal, auto_tldm should resolve to std_tldm
    assert auto_tldm == std_tldm

    with closing(StringIO()) as our_file:
        # Register pandas with auto-detected tldm
        tldm_pandas(file=our_file, leave=True, ascii=True)

        # Test that progress_apply works with auto alias
        series = pd.Series(randint(0, 50, (100,)))
        res1 = series.progress_apply(lambda x: x * 2)
        res2 = series.apply(lambda x: x * 2)
        assert res1.equals(res2)

        # Verify progress was displayed
        our_file.seek(0)
        output = our_file.getvalue()
        assert "100%" in output
        assert "100/100" in output


def test_pandas_syntactic_sugar():
    """Test syntactic sugar import for pandas"""
    import tldm

    with closing(StringIO()) as our_file:
        # Use the syntactic sugar function
        tldm.pandas(file=our_file, leave=True, ascii=True, desc="Sugar Test")

        df = pd.DataFrame(randint(0, 50, (50, 3)))
        res1 = df.progress_apply(lambda x: x + 1)
        res2 = df.apply(lambda x: x + 1)
        assert res1.equals(res2)

        # Verify progress was displayed with custom description
        our_file.seek(0)
        output = our_file.getvalue()
        assert "Sugar Test" in output
        assert "100%" in output
        assert "3/3" in output  # 3 columns


def test_pandas_compatibility_without_is_builtin_func():
    """Test pandas extension works without is_builtin_func (pandas 3.0+)"""
    import sys
    from unittest.mock import patch

    with closing(StringIO()) as our_file:
        # Simulate pandas 3.0 where is_builtin_func doesn't exist
        with patch.dict(sys.modules):
            # Force ImportError when trying to import is_builtin_func
            if "pandas.core.common" in sys.modules:
                # Create a mock that raises ImportError for is_builtin_func
                import importlib

                mock_common = importlib.import_module("pandas.core.common")
                if hasattr(mock_common, "is_builtin_func"):
                    delattr(mock_common, "is_builtin_func")

            # Re-register pandas to use the patched version
            tldm_pandas(file=our_file, leave=True, ascii=True)

            # Test that it still works without is_builtin_func
            series = pd.Series(randint(0, 50, (100,)))
            res1 = series.progress_apply(lambda x: x * 2)
            res2 = series.apply(lambda x: x * 2)
            assert res1.equals(res2)

            # Verify progress was displayed
            our_file.seek(0)
            output = our_file.getvalue()
            assert "100%" in output
            assert "100/100" in output


def test_pandas_elementwise_total():
    """Elementwise methods count every element"""
    with closing(StringIO()) as our_file:
        tldm_pandas(file=our_file, leave=True, ascii=True)
        df = pd.DataFrame(np.zeros((4, 5)))
        for method in (df.progress_applymap, df.progress_map):
            our_file.seek(0)
            our_file.truncate()
            assert (method(lambda x: x + 1) == 1).all().all()
            assert "20/20" in our_file.getvalue()

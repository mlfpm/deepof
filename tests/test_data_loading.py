# @author NoCreativeIdeaForGoodUserName
# encoding: utf-8
# module deepof

"""

Testing module for deepof.data_loading

"""

import os
import numpy as np
import pandas as pd
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis import reproduce_failure
from shutil import rmtree

import pytest

from deepof.data_manager import DataManager

from deepof.data_loading import (
    get_dt, save_dt
)


@settings(max_examples=300, deadline=None)
@given(
    table_type=st.one_of(
        st.just("numpy"),
        st.just("panda"),
        st.just("tuple"),
    ),
    return_path=st.booleans(),
    only_metainfo=st.booleans(),
    load_index=st.booleans(),
    load_range=st.one_of(
        st.just(None),
        st.just([]),
        st.lists(st.integers(min_value=0, max_value=99),min_size=1,max_size=100, unique=True).map(sorted)
    )

)
def test_get_dt_and_subfunctions(table_type, return_path, only_metainfo, load_index, load_range):
    # Create directory for saving stuff
    save_path=os.path.join(".", "tests", "test_examples", "save_folder")

    #Clear out possible remaining folder from last test
    if os.path.exists(save_path):
        rmtree(save_path)
    os.mkdir(save_path)

    # Create objects to save
    save_dict={}
    processed_dict={}
    if table_type=="numpy":
        save_dict['1']=np.random.rand(100, 5)
    elif table_type=="panda":
        save_dict['1']=pd.DataFrame(np.random.rand(100, 5))
    else:
        save_dict['1']=(np.random.rand(100, 5),np.random.rand(100, 5))

    #save data, keep either full dataset or path
    processed_dict['1'] = save_dt(save_dict['1'],os.path.join(save_path,'file1'),return_path)

    #get data again
    path=''
    if return_path:
        data, path=get_dt(processed_dict,'1',return_path,only_metainfo,load_index,load_range)
    else:
        data=get_dt(processed_dict,'1',return_path,only_metainfo,load_index,load_range)

    #remove saving structure
    rmtree(save_path)

    #formatting load range to avoid multiple if-else cases later
    adj_load_range=load_range
    if load_range is not None and len(load_range)==2 and load_range[1]-load_range[0]>1:
        adj_load_range=np.arange(load_range[0],load_range[1]+1)
    elif load_range is None:
        adj_load_range=np.arange(0,100)

    #check functionality
    assert isinstance(path, (str, dict))
    if only_metainfo:
        assert isinstance(data, dict)
        assert 'num_rows' in data
        assert data['num_rows'] == 100
        assert 'num_cols' in data
        assert data['num_cols'] == 5
    # normal case
    if len(adj_load_range)>0:
        if only_metainfo:
            pass
        elif table_type=="numpy":
            assert (save_dict['1'][adj_load_range]==data).all()
        elif table_type=="panda":
            assert (np.array(save_dict['1'].iloc[adj_load_range])==np.array(data)).all()
        else:
            assert (save_dict['1'][0][adj_load_range]==data[0]).all()
            assert (save_dict['1'][1][adj_load_range]==data[1]).all()
    # an empty range was provided resulting in loading an empty object
    else:
        if only_metainfo:
            pass
        elif table_type=="numpy": 
            assert isinstance(data, np.ndarray) and data.shape==(0,0)
        elif table_type=="panda": 
            assert (save_dict['1'].columns.astype(str)==data.columns.astype(str)).all()
        else:   
            assert isinstance(data[0], np.ndarray) and data[0].shape==(0,0)
            assert isinstance(data[1], np.ndarray) and data[1].shape==(0,0)


def test_duckdb_table_handling(tmp_path):
    import pytest
    from deepof.data import _save_replacing_table
    from deepof.data_manager import DataManager

    key = "20191203_Test_5"
    os.makedirs(os.path.join(tmp_path, key))
    # Replacing a window table with the reshaped tuple does not accumulate type suffixes or keep the old table
    entry = save_dt(np.zeros((10, 4, 3)), os.path.join(tmp_path, key, key + "_preprocessed"), True)
    tab, path = get_dt({key: entry}, key, return_path=True)
    entry = _save_replacing_table((tab[:, :2], tab[:, 2:]), path, True)
    assert entry["table"] == f"t_{key}_preprocessed__npz"
    with DataManager(entry["duckdb_file"]) as manager:
        assert [r[0] for r in manager.conn.execute("SHOW TABLES").fetchall()] == [entry["table"]]
    assert [a.shape for a in get_dt({key: entry}, key)] == [(10, 2, 3), (10, 2, 3)]

    # Loading from a missing database raises instead of creating an empty one
    missing = os.path.join(tmp_path, "missing", "database.duckdb")
    with pytest.raises(FileNotFoundError):
        get_dt({key: {"duckdb_file": missing, "table": "x"}}, key)
    assert not os.path.exists(missing)

    # Duplicate columns are renamed in place
    df = pd.DataFrame([[1, 2, 3, 4]], columns=["a", "b", "a", "a"])
    with DataManager(entry["duckdb_file"]) as manager:
        assert list(manager._prepare_dataframe(df).columns) == ["a", "b", "a_duplicate0", "a_duplicate1"]


def test_data_manager_waits_for_lock(tmp_path):
    """A database locked by another process (e.g. a parallel job) is opened once the lock is released."""
    import subprocess, sys, time
    from deepof.data_manager import DataManager

    db_path = str(tmp_path / "database.duckdb")
    holder = subprocess.Popen([sys.executable, "-c",
        f"import duckdb, time; c = duckdb.connect({db_path!r}); print('locked', flush=True); time.sleep(3); c.close()"],
        stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "locked"
    start = time.monotonic()
    with DataManager(db_path) as manager:
        manager.save("x", np.ones((2, 2)))
    holder.wait()
    assert time.monotonic() - start > 1


def test_index_bounds_and_ranges_match_full_index(tmp_path):
    """Start / end time ("bounds") and partial index loads give the same strings as the full index."""
    from deepof.data_manager import DataManager

    n = 1000
    df = pd.DataFrame({"a": np.zeros(n)}, index=pd.timedelta_range(0, periods=n, freq=pd.Timedelta(seconds=1 / 15)))
    db_path = str(tmp_path / "database.duckdb")
    with DataManager(db_path) as manager:
        tab = {"x": {"duckdb_file": db_path, "table": manager.save("t", df)}}

    full = get_dt(tab, "x", only_metainfo=True, load_index=True)
    bounds = get_dt(tab, "x", only_metainfo=True, load_index="bounds")
    assert (bounds["start_time"], bounds["end_time"]) == (full["start_time"], full["end_time"]) == ("00:00:00", full["index_column"][-1])
    pos = np.array([0, 3, 500, n - 1])
    assert list(get_dt(tab, "x", load_index=True, load_range=pos).index) == list(full["index_column"][pos])
    assert list(get_dt(tab, "x", load_index=True, load_range=[0, 9]).index) == list(full["index_column"][:10])


def test_data_manager_round_trips(tmp_path):
    # Small integer / float types are stored as 32 bit, tables without columns can be stored, (body part, axis) columns
    # come back as MultiIndex, the time index is restored (also from a single row), dropping a table removes its time
    # metadata, other data types are refused and unreadable blob metadata is reported instead of raised
    path = os.path.join(tmp_path, "database.duckdb")
    with DataManager(path) as manager:
        df = pd.DataFrame({("B_Nose", "x"): np.arange(5, dtype=np.int8), ("B_Nose", "y"): np.ones(5, np.float16)},
                          index=pd.timedelta_range("00:00:00", periods=5, freq="40ms"))
        name = manager.save("table", df)
        loaded = manager.load("table", load_index=True)
        assert isinstance(loaded.columns, pd.MultiIndex) and loaded.dtypes.tolist() == [np.int32, np.float32]
        assert list(loaded.index) == ["00:00:00", "00:00:00.040000", "00:00:00.080000", "00:00:00.120000",
                                      "00:00:00.160000"]
        assert manager.load("table", only_metainfo=True)["columns"] == [("B_Nose", "x"), ("B_Nose", "y")]
        manager.save("single", pd.DataFrame({"a": [1.0]}, index=pd.to_timedelta(["00:00:01"])))
        assert manager._get_time_meta("single") == {"n_rows": 1, "end_ns": 0}
        manager.save("no_time", pd.DataFrame({"a": [1.0, 2.0]}, index=["first", "second"]))
        assert manager._get_time_meta("no_time") is None
        manager.save("empty_table", pd.DataFrame(index=range(3)))
        assert list(manager.load("empty_table").columns) == ["empty"]
        manager.drop(name)
        assert manager._get_time_meta(name) is None
        assert name not in [r[0] for r in manager.conn.execute("SHOW TABLES").fetchall()]
        with pytest.raises(TypeError):
            manager.save("text", "not a table")
        manager.conn.execute('CREATE TABLE "broken" (data BLOB, metadata TEXT)')
        manager.conn.execute('INSERT INTO "broken" VALUES (NULL, \'not json\')')
        assert "error" in manager.load("broken", only_metainfo=True)


def test_data_manager_save_without_time_meta_primary_key(tmp_path):
    """Saving a table whose _dm_time_meta lacks a PRIMARY KEY replaces its row cleanly without ON CONFLICT errors."""
    import duckdb
    from deepof.data_manager import DataManager

    db_path = os.path.join(tmp_path, "legacy_meta.duckdb")
    con = duckdb.connect(db_path)
    con.execute('CREATE TABLE "_dm_time_meta" (table_name VARCHAR, n_rows BIGINT, end_ns BIGINT)')
    con.execute('INSERT INTO "_dm_time_meta" VALUES (\'tbl\', 1, 999)')
    con.close()

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.timedelta_range("00:00:00", periods=3, freq="40ms"))
    with DataManager(db_path) as manager:
        manager.save("tbl", df)
        rows = manager.conn.execute('SELECT n_rows, end_ns FROM "_dm_time_meta" WHERE table_name = ?', ["tbl"]).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == 3
        loaded = manager.load("tbl", load_index=True)
        assert list(loaded.index) == ["00:00:00", "00:00:00.040000", "00:00:00.080000"]


def test_suppress_warning_respects_contextvar_dynamically():
    """_suppress_warning checks suppress_warnings_context at call time, not import time."""
    import warnings
    from deepof.config import suppress_warnings_context
    from deepof.data_loading import _suppress_warning

    @_suppress_warning(["expected test warning"])
    def emit():
        warnings.warn("expected test warning", UserWarning)

    token = suppress_warnings_context.set(False)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            emit()
        assert any("expected test warning" in str(w.message) for w in caught)

        suppress_warnings_context.set(True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            emit()
        assert not caught
    finally:
        suppress_warnings_context.reset(token)



# @author lucasmiranda42
# encoding: utf-8
# module deepof

"""

Testing module for deepof.preprocess

"""

import os
import pickle
import random
import re
import string
from shutil import rmtree, copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from deepof.data import TableDict
import deepof.data
import deepof.utils
from tests.test_objects.test_objects import (
    create_project, example_path, make_project, remove_test_folders, unique_project_name
)


@settings(max_examples=20, deadline=None)
@given(
    table_type=st.one_of(
        st.just("analysis.h5"),
        st.just("h5"),
        st.just("csv"),
        st.just("npy"),
        st.just("slp"),
        st.just("autodetect"),
    ),
    arena_detection=st.one_of(
        st.just("circular-autodetect"), st.just("polygonal-autodetect")
    ),
    table_bodyparts=st.booleans(),
    bit_precision=st.one_of(
        st.just(64), st.just(32), st.just(None)
    ),
)
def test_project_init(table_type, arena_detection, table_bodyparts, bit_precision):

    if table_bodyparts or table_type == "npy":
        table_bodyparts = ["Nose", "Left_ear", "Right_ear", "Spine_1", "Center", "Spine_2", "Left_fhip", "Right_fhip", "Left_bhip", "Right_bhip", "Tail_base", "Tail_1", "Tail_2", "Tail_tip"]

    # Add path to SLEAP tables if necessary
    tables_path = "Tables"
    if table_type in ["slp", "analysis.h5", "npy"]:
        tables_path = os.path.join(tables_path, "SLEAP")

    prun = make_project(
        table_path=example_path("test_single_topview", tables_path),
        rename_bodyparts=(None if not table_bodyparts else table_bodyparts),
        bodypart_graph=(
            "deepof_14"
            if not table_bodyparts
            else {table_bodyparts[0]: table_bodyparts[1:]}
        ),
        arena=arena_detection,
        table_format=table_type,
        bit_precision=bit_precision,
    )

    assert isinstance(prun, deepof.data.Project)
    assert isinstance(prun.preprocess_tables(), tuple)

    prun = prun.create(test=True, force=True)
    assert isinstance(prun, deepof.data.Coordinates)

    # verify correct bit precision for all created table objects
    stores = ("_tables", "_quality", "_angles", "_areas", "_distances")

    for store_name in stores:
        store = getattr(prun, store_name)
        for key in store:
            tab = deepof.data_loading.get_dt(store, key)
            
            for col_name in tab:
                datatype = tab[col_name].dtype

                if bit_precision==64 or bit_precision is None:
                    assert datatype==np.float64
                # Since duckdb cannot store 16 bit pyarrow tables natively, they get upcasted
                elif bit_precision==32:
                    assert datatype==np.float32


@settings(max_examples=20, deadline=None)
@given(
    table_type=st.one_of(
        st.just("analysis.h5"),
        st.just("h5"),
        st.just("csv"),
        st.just("slp"),
        st.just("autodetect"),
    ),
    rename_len=st.sampled_from([8, 11, 14]),
)
def test_rename_bodyparts(table_type, rename_len):

    # Match existing test structure for table paths
    tables_path = "Tables"
    if table_type in ["slp", "analysis.h5"]:
        tables_path = os.path.join(tables_path, "SLEAP")

    # Fake bodypart names. In normal usage, this has to correspond the the actually correct DeepOF naming schemas
    #(The purpose of rename_bodyparts is to FIX naming errors in the table after all, not cause them)
    rename_bodyparts = [f"custom_bp_{i}" for i in range(rename_len)]

    prun = make_project(
        table_path=example_path("test_single_topview", tables_path),
        animal_ids="",
        table_format=table_type,
        rename_bodyparts=rename_bodyparts,
        bodypart_graph=f"deepof_{rename_len}",
    )

    # Ensure dict was created
    assert isinstance(prun.rename_bodyparts_dict, dict)
    assert set(prun.rename_bodyparts_dict.keys()) == set(rename_bodyparts)
    assert len(prun.rename_bodyparts_dict) == rename_len

    # Ensure mapping order matches connect_mouse(node order) for that preset
    expected_nodes = list(
        deepof.utils.connect_mouse(animal_ids="", graph_preset=f"deepof_{rename_len}").nodes
    )
    for custom_name, deepof_name in zip(rename_bodyparts, expected_nodes):
        assert prun.rename_bodyparts_dict[custom_name] == deepof_name


@settings(deadline=None)
@given(
    partial_save_data=st.booleans(),
    load_also_rois=st.booleans(),
    n_rois_to_load = st.integers(min_value=1,max_value=2),
)
def test_arena_loading(partial_save_data, load_also_rois, n_rois_to_load):

    base_path = example_path("test_single_topview")

    tmp_dir = os.path.join(base_path, "_tmp_load_arena_data")
    arena_file = os.path.join(tmp_dir, "arena_data.pkl")

    project_name = "test_get_arena_loading_branch"
    out_project_dir = os.path.join(base_path, project_name)

    try:
        # 1) Create and save arena data (file has 3 ROIs)
        pr_raw = make_project(arena="polygonal-autodetect", number_of_rois=2)
        
        pr_save=pr_raw.create(force=True, test=True) # Note: test mode will result in 2 rois independent from the number chosen

        keys = list(pr_save._tables.keys())
        if partial_save_data:
            keys = [keys[0]]

        arena_params = pr_save._arena_params
        scales = pr_save._scales
        video_resolution = pr_save._video_resolution
        roi_dicts = {key: pr_save._roi_dicts[key] for key in keys}

        pr_raw.save_arena_data(
            arena_path=arena_file,
            arena_params=arena_params,
            roi_dicts=roi_dicts,
            scales=scales,
            video_resolution=video_resolution,
        )

        # 2) Loader project expects only 1 ROI -> load_arena_data will truncate -> skip_detection=True
        if os.path.exists(out_project_dir):
            rmtree(out_project_dir)

        pr_load = make_project(project_name=project_name, arena="polygonal-autodetect", number_of_rois=n_rois_to_load)
        pr_load.set_up_project_directory(debug=True)  # ensures Arena_detection/Coordinates exist

        got_scales, got_arena, got_rois, got_res = pr_load.get_arena(
            tables={k: None for k in keys},
            arena_path=arena_file,
            test=True,
            load_also_rois=load_also_rois,  # no UI
        )

        # Load only one ROI if either only one was set to be loaded or only one was saved
        if n_rois_to_load == 1:
            rois = [1]
        else:
            rois = [1,2]
        # check that correctly either only one or both rois got loaded    
        assert all(list(got_rois[k].keys())==rois for k in keys)
        assert all((got_rois[k][roi] == roi_dicts[k][roi]).all() for k in keys for roi in rois)
        assert all((got_arena[k] == arena_params[k]).all() for k in keys)
        assert all((got_scales[k] == scales[k]) for k in keys)
        assert all((got_res[k] == video_resolution[k]) for k in keys)

        # get_arena always saves arena_data.pkl into the project
        assert os.path.isfile(os.path.join(out_project_dir, "Coordinates", "arena_data.pkl"))

    finally:
        if os.path.exists(tmp_dir):
            rmtree(tmp_dir)


def _fail(*args, **kwargs):
    raise AssertionError("must not be called without a display")


def test_create_with_saved_arenas_without_display(monkeypatch):
    """Without a display, create(arena_path=...) loads the saved ROIs too: no dialog, no drawing, no segmentation model
    (until 0.9.1 the window for drawing the ROIs aborted the Python process on Linux)."""
    monkeypatch.setattr(deepof.data, "DISPLAY_AVAILABLE", False)
    for name in ("get_arenas", "extract_polygonal_arena_coordinates"):
        monkeypatch.setattr(deepof.arena_utils, name, _fail)
    monkeypatch.setattr(deepof.custom_gui, "confirm_action", _fail)
    monkeypatch.setattr(deepof.utils, "load_precompiled_model", _fail)

    raw = make_project(arena="circular-autodetect", number_of_rois=2)
    keys = list(raw.tables.keys())
    arenas = {k: np.array([(108, 30), (539, 29), (533, 438), (104, 431), (100, 200)]) for k in keys}
    rois = {k: {r: np.array([(110 + r, 40), (200, 40), (200, 100)]) for r in (1, 2)} for k in keys}
    arena_file = os.path.join(raw.project_path, "_tmp_arena_no_display", "arena_data.pkl")
    try:
        raw.save_arena_data(arena_file, arena_params=arenas, roi_dicts=rois, scales={k: [279.5, 213.5, 420.0, 380] for k in keys},
                            video_resolution={k: (480, 640) for k in keys})
        coords = raw.create(force=True, arena_path=arena_file)
        for k in keys:
            assert list(coords._roi_dicts[k]) == [1, 2]
            assert all(np.allclose(coords._roi_dicts[k][r], rois[k][r]) for r in (1, 2))
            assert np.allclose(coords._arena_params[k], arenas[k])
    finally:
        if os.path.exists(os.path.dirname(arena_file)):
            rmtree(os.path.dirname(arena_file))


def test_create_with_saved_arenas_without_rois_and_display(monkeypatch):
    """Without a display and without ROIs, saved arenas are enough for arena types that are drawn by hand."""
    monkeypatch.setattr(deepof.data, "DISPLAY_AVAILABLE", False)
    monkeypatch.setattr(deepof.arena_utils, "get_arenas", _fail)
    raw = make_project(arena="circular-manual", number_of_rois=0)
    keys = list(raw.tables.keys())
    arena_file = os.path.join(raw.project_path, "_tmp_arena_no_rois", "arena_data.pkl")
    try:
        raw.save_arena_data(arena_file, arena_params={k: ((300, 230), (200, 200), 0) for k in keys}, roi_dicts=None,
                            scales={k: [279.5, 213.5, 420.0, 380] for k in keys}, video_resolution={k: (480, 640) for k in keys})
        coords = raw.create(force=True, arena_path=arena_file)
        assert set(coords._arena_params) == set(keys)
    finally:
        if os.path.exists(os.path.dirname(arena_file)):
            rmtree(os.path.dirname(arena_file))


@pytest.mark.parametrize("arena, number_of_rois, needs_display", [
    ("circular-autodetect", 0, False), ("circular-autodetect", 1, True), ("polygonal-autodetect", 0, True),
    ("circular-manual", 0, True), ("polygonal-manual", 2, True),
])
def test_drawing_arenas_without_display(monkeypatch, arena, number_of_rois, needs_display):
    """Arenas / ROIs to draw without a display: a clear error, before an existing project is deleted."""
    monkeypatch.setattr(deepof.data, "DISPLAY_AVAILABLE", False)
    if not needs_display:
        deepof.arena_utils.check_display_for_arenas(arena, number_of_rois)
        return
    raw = make_project(arena=arena, number_of_rois=number_of_rois)
    old_project = os.path.join(raw.project_path, raw.project_name)
    os.makedirs(old_project, exist_ok=True)
    try:
        with pytest.raises(RuntimeError, match="No display available"):
            raw.create(force=True)
        assert os.path.exists(old_project)
        with pytest.raises(RuntimeError, match="No display available"):  # e.g. a loaded arena file without ROIs
            deepof.arena_utils.get_arenas(raw, arena, 380, number_of_rois, None, raw.video_path, raw.videos)
        monkeypatch.setattr(deepof.data, "DISPLAY_AVAILABLE", True)
        deepof.arena_utils.check_display_for_arenas(arena, number_of_rois)
    finally:
        rmtree(old_project)


def test_start_markers():

    keys = ['test2', 'test']

    # 2) Define start markers
    # dict[key] -> DataFrame with one row, columns = marker names, values = time strings
    marker_name = "trial_start"
    start_time_str = "00:00:01.000"  # 1 second
    start_markers = {k: pd.DataFrame({marker_name: [start_time_str]}) for k in keys}

    # 3) Create project WITH start_markers
    coords = create_project(arena="polygonal-autodetect", start_markers=start_markers)

    # 4) Validate start marker frame values
    start_frames = coords.get_start_marker_values(marker_name, return_frames=True)
    expected_start_frame = int(np.round(coords._frame_rate))  # 1 second * fps

    for k in keys:
        assert start_frames[k] == expected_start_frame

    # 5) Validate table lengths are shortened accordingly
    full_lengths = coords.get_table_lengths()
    shortened_lengths = coords.get_table_lengths(start_marker=marker_name)

    for k in keys:
        assert shortened_lengths[k] == full_lengths[k] - expected_start_frame


def test_project_extend():

    # create a new folder with only one video and table
    to_extend_path = example_path("to_extend")
    rmtree(to_extend_path, ignore_errors=True)  # left over from an interrupted run
    tables_path = os.path.join(to_extend_path, 'Tables')
    videos_path = os.path.join(to_extend_path, 'Videos')
    os.makedirs(tables_path)
    os.makedirs(videos_path)

    try:
        copy(example_path("test_single_topview", "Tables", "testDLC_h5_table.h5"), tables_path)
        copy(example_path("test_single_topview", "Videos", "testDLC_video_circular_arena.mp4"), videos_path)

        video_extend = example_path("test_single_topview", "Videos")
        table_extend = example_path("test_single_topview", "Tables")
        prun = make_project("to_extend", video_path=videos_path, table_path=tables_path, project_name="test_extend",
                            table_format="h5")
        ext_prun = make_project("to_extend", video_path=video_extend, table_path=table_extend, project_name="test_extend",
                                table_format="h5")

        prun.create(test=True, force=True)
        ext_prun.extend(os.path.join(to_extend_path, "test_extend"), video_path=video_extend, table_path=table_extend)
    finally:
        rmtree(to_extend_path)

    # ensure that new project has all four datasets from both sources
    assert len(prun.tables) == 1
    assert len(prun.videos) == 1

    assert len(ext_prun.tables) == 2
    assert len(ext_prun.videos) == 2
    assert len(ext_prun.arena_params) == 2




def test_project_properties():

    prun = make_project()

    assert prun.distances == "all"
    prun.distances = "testing"
    assert prun.distances == "testing"

    assert not prun.ego
    prun.ego = "testing"
    assert prun.ego == "testing"

    assert prun.angles
    prun.angles = False
    assert not prun.angles


def test_project_filters():

    prun = create_project()

    # Update experimental conditions with mock values
    prun._exp_conditions = {
        key: pd.DataFrame(
            {"CSDS": np.random.choice(["Case", "Control"], size=1)[0]}, index=[0]
        )
        for key in prun.get_coords().keys()
    }

    coords = prun.get_coords()
    assert isinstance(coords.filter_id("B"), dict)
    assert isinstance(coords.filter_videos(coords.keys()), dict)
    assert isinstance(coords.filter_condition(exp_filters={"CSDS": "Control"}), dict)


@settings(max_examples=5, deadline=None)
@given(
    nodes=st.integers(min_value=0, max_value=1),
    ego=st.integers(min_value=0, max_value=2),
)
def test_get_distances(nodes, ego):

    nodes = ["all", ["Center", "Nose", "Tail_base"]][nodes]
    ego = [False, "Center", "Nose"][ego]

    prun = make_project()
    prun.create(force=True, test=True)

    tables, _ = prun.preprocess_tables()
    prun.scales, prun.arena_params, prun.roi_dicts, prun.video_resolution = prun.get_arena(
        tables=tables, test=True,
    )
    prun.distances = nodes
    prun.ego = ego
    prun = prun.get_distances(prun.preprocess_tables()[0])

    assert isinstance(prun, dict)


@settings(deadline=None)
@given(
    nodes=st.integers(min_value=0, max_value=1),
    ego=st.integers(min_value=0, max_value=2),
)
def test_get_angles(nodes, ego):

    nodes = ["all", ["Center", "Nose", "Tail_base"]][nodes]
    ego = [False, "Center", "Nose"][ego]

    prun = make_project()

    prun.distances = nodes
    prun.ego = ego
    prun = prun.get_angles(prun.preprocess_tables()[0])

    assert isinstance(prun, dict)


@settings(max_examples=5, deadline=None)
@given(
    nodes=st.integers(min_value=0, max_value=1),
    ego=st.integers(min_value=0, max_value=2),
    use_numba=st.booleans(),  # intended to be so low that numba runs (10) or not
)
def test_run(nodes, ego, use_numba):

    nodes = ["all", ["Center", "Nose", "Tail_base"]][nodes]
    ego = [False, "Center", "Nose"][ego]
    fast_implementations_threshold = 100000
    if use_numba:
        fast_implementations_threshold = 10

    prun = make_project(
        table_format=".csv",
        iterative_imputation="full",
        fast_implementations_threshold=fast_implementations_threshold,
    )

    prun.distances = nodes
    prun.ego = ego
    prun = prun.create(force=True, test=True)

    assert isinstance(prun, deepof.data.Coordinates)


@settings(max_examples=8, deadline=None)
@given(
    use_numba=st.booleans(),  # intended to be so low that numba runs (10) or not
    detection_mode=st.one_of(
        st.just("polygonal-autodetect"), st.just("circular-autodetect")
    ),
    bodypart_graph=st.one_of(
        st.just("deepof_14"), st.just("deepof_8")
    ),
)
def test_get_supervised_annotation(use_numba,detection_mode,bodypart_graph):

    if detection_mode=="circular-autodetect":
        arena_type="test_single_topview"
    else:
        arena_type="test_square_arena_topview"

    fast_implementations_threshold = 100000
    if use_numba:
        fast_implementations_threshold = 10

    prun = create_project(
        arena_type,
        arena=detection_mode,
        bodypart_graph=bodypart_graph,
        exclude_bodyparts=["Tail_1", "Tail_2", "Tail_tip"],
        fast_implementations_threshold=fast_implementations_threshold,
    )

    prun = prun.supervised_annotation()

    assert isinstance(prun, deepof.data.TableDict)
    assert prun._type == "supervised"


def test_supervised_parameters():

    prun = create_project(exclude_bodyparts=["Tail_1", "Tail_2", "Tail_tip"])

    #get and update parameters, get supervised with parameters
    params=prun.get_supervised_parameters()
    params['sniff_arena_tol']=50
    params['stationary_threshold']=100
    params['non_existing']=7
    prun.set_supervised_parameters(params)
    supervised_a = prun.supervised_annotation()

    # reset parameters, get second supervised with parameters
    prun.reset_supervised_parameters()
    supervised_b = prun.supervised_annotation()

    #ensure that more behavior was detected with more generous parameters
    assert np.sum(supervised_a['test']['sniff-arena']) > np.sum(supervised_b['test']['sniff-arena'])
    

@settings(deadline=None)
@given(
    nodes=st.integers(min_value=0, max_value=1),
    mode=st.one_of(st.just("single"), st.just("multi"), st.just("madlc")),
    ego=st.integers(min_value=0, max_value=1),
    exclude=st.one_of(st.just(tuple([""])), st.just(["Tail_tip"])),
    sampler=st.data(),
    use_numba=st.booleans(),  # intended to be so low that numba runs (10) or not
    to_video=st.booleans()
)
def test_get_table_dicts(nodes, mode, ego, exclude, sampler, use_numba, to_video):

    nodes = ["all", ["Center", "Nose", "Tail_base"]][nodes]
    ego = [False, "Center", "Nose"][ego]

    fast_implementations_threshold = 100000
    if use_numba:
        fast_implementations_threshold = 10

    if mode == "multi":
        animal_ids = ["B", "W"]
    elif mode == "madlc":
        animal_ids = ["mouse_black_tail", "mouse_white_tail"]
    else:
        animal_ids = [""]

    prun = make_project(
        "test_{}_topview".format(mode),
        project_name=unique_project_name(),  # very large project mode: a new folder per example
        animal_ids=animal_ids,
        exclude_bodyparts=exclude,
        exp_conditions={
            "test": pd.DataFrame({"CSDS": "test_cond"}, index=[0]),
            "test2": pd.DataFrame({"CSDS": "test_cond"}, index=[0]),
        },
        fast_implementations_threshold=fast_implementations_threshold,
        frame_rate=25,
    )

    #also use large table handling 
    if use_numba:
        prun.very_large_project=True

    if mode == "single":
        prun.distances = nodes
        prun.ego = ego

    prun = prun.create(force=True, test=True)

    selected_id = None
    if mode == "multi" and nodes == "all" and not ego:
        selected_id = "B"
    elif mode == "madlc" and nodes == "all" and not ego:
        selected_id = "mouse_black_tail"

    center = sampler.draw(st.one_of(st.just("arena"), st.just("Center")))
    algn = sampler.draw(st.one_of(st.just(False), st.just("Spine_1")))
    polar = sampler.draw(st.booleans())
    speed = sampler.draw(st.integers(min_value=1, max_value=3))
    rois = sampler.draw(st.one_of(st.just(None),st.integers(min_value=1, max_value=2)))
    animals_in_roi = sampler.draw(st.one_of(st.just(None),st.just(selected_id)))

    #get table info
    start_times_dict=prun.get_start_times()
    end_times_dict=prun.get_end_times()
    table_lengths_dict=prun.get_table_lengths()

    coords = prun.get_coords(
        center=center,
        polar=polar,
        align=(algn if center == "Center" and not polar else False),
        selected_id=selected_id,
        to_video = to_video,
        roi_number = rois,
        animals_in_roi = animals_in_roi,
    )
    speeds = prun.get_coords(
        speed=(speed if not ego and nodes == "all" else 0),
        selected_id=selected_id,
        roi_number = rois,
        animals_in_roi = animals_in_roi,
    )
    distances = prun.get_distances(
        speed=sampler.draw(st.integers(min_value=0, max_value=2)),
        selected_id=selected_id,
        roi_number = rois,
        animals_in_roi = animals_in_roi,
    )
    angles = prun.get_angles(
        degrees=sampler.draw(st.booleans()),
        speed=sampler.draw(st.integers(min_value=0, max_value=2)),
        selected_id=selected_id, 
        roi_number = rois,
        animals_in_roi = animals_in_roi,
    )
    areas = prun.get_areas(
        roi_number = rois,
        animals_in_roi = animals_in_roi,
    )
    merged = coords.merge(speeds, distances, angles, areas)


    # deepof.table testing
    samples_max=sampler.draw(st.integers(min_value=10, max_value=500000))
    # Same frames as preprocess uses (videos cut at samples_max, not downsampled)
    bin_info_time=deepof.visuals_utils._preprocess_time_bins(coordinates=prun, bin_size=None, bin_index=None, samples_max=samples_max, down_sample=False)

    # at least two entries per column need to be not nan to make sure that not the entire entire table is filtered out due to low variance
    if (np.sum(speeds['test'].iloc[bin_info_time['test'],:].notnull())>1).all() and (np.sum(speeds['test2'].iloc[bin_info_time['test2'],:].notnull())>1).all() :
        prep = coords.preprocess(
            prun,
            window_size=11,
            window_step=1,
            scale=sampler.draw(
                st.one_of(st.just("standard"), st.just("minmax"), st.just("robust"))
            ),
            test_videos=1,
            filter_low_variance=1e-3,
            interpolate_normalized=5,
            shuffle=sampler.draw(st.booleans()),
            samples_max=samples_max,
        )
        first_key=list(prep[0][0].keys())[0]
        prep_data=deepof.data_loading.get_dt(prep[0][0],first_key)

        assert isinstance(prep[0][0], dict)
        assert isinstance(prep_data, np.ndarray)

        # deepof dimensionality reduction testing

        assert isinstance(coords.random_projection(n_components=2), tuple)
        assert isinstance(coords.pca(n_components=2), tuple)

    remove_test_folders()  # the project of this example

    #table info
    assert all(
        [int(
            ''.join(re.findall(r'\d+', start_times_dict[key])))
            <int(''.join(re.findall(r'\d+', end_times_dict[key]))) 
            for key 
            in start_times_dict.keys()
            ])
    assert all(
        table_lengths_dict[key] > 0
        for key 
        in table_lengths_dict.keys() 
        )

    # deepof.coordinates testing
    assert isinstance(coords, deepof.data.TableDict)
    assert isinstance(speeds, deepof.data.TableDict)
    assert isinstance(distances, deepof.data.TableDict)
    assert isinstance(angles, deepof.data.TableDict)
    assert isinstance(areas, deepof.data.TableDict)
    assert isinstance(merged, deepof.data.TableDict)
    assert isinstance(prun.get_videos(), dict)
    assert prun.get_exp_conditions is not None
    assert prun.get_condition_values("CSDS") is not None
    assert isinstance(prun.get_quality(), deepof.data.TableDict)
    assert isinstance(prun.get_arenas, tuple)


@settings(deadline=None)
@given(
    mode=st.one_of(st.just("single"), st.just("multi"), st.just("madlc")),
    sampler=st.data(),
    test_videos=st.one_of(st.just(1),st.just(["test"])),
    full_nan_table=st.booleans(),
    dist_standardize_groups=st.booleans(),
    speed_standardize_groups=st.booleans(),
    bit_precision=st.one_of(
        st.just(64), st.just(32), st.just(None)
    ),
)
def test_get_graph_dataset(mode, sampler, test_videos, full_nan_table, dist_standardize_groups,speed_standardize_groups, bit_precision):

    if mode == "multi":
        animal_ids = ["B", "W"]
    elif mode == "madlc":
        animal_ids = ["mouse_black_tail", "mouse_white_tail"]
    else:
        animal_ids = [""]
    dist_standardize="per_column"
    if dist_standardize_groups:
        dist_standardize="groupwise"
    speed_standardize="per_column"
    if speed_standardize_groups:
        speed_standardize="groupwise"

    prun = create_project("test_{}_topview".format(mode), animal_ids=animal_ids, bit_precision=bit_precision)
    prun._frame_rate=25

    if full_nan_table:
       #simulate missing data
       key_with_nans=list(prun._tables.keys())[0]
       prun._tables[key_with_nans].iloc[::]=np.nan 
       prun._distances[key_with_nans].iloc[::]=np.nan 
       prun._angles[key_with_nans].iloc[::]=np.nan
    if bit_precision==32:
        pass

    graph_dset, meta_info, adj_matrix, to_preprocess, global_scaler = prun.get_graph_dataset(
        animal_id=sampler.draw(st.one_of(st.just(None), st.just(animal_ids[0]))),
        scale=sampler.draw(
            st.one_of(
                st.just("standard"),
                st.just("minmax"),
                st.just("robust"),
                st.just(False),
            )
        ),
        test_videos=test_videos,
        dist_standardize=dist_standardize,
        speed_standardize=speed_standardize,
    )

    assert isinstance(graph_dset, tuple)
    assert isinstance(adj_matrix, np.ndarray)
    if meta_info.get("per_animal"):
        assert isinstance(to_preprocess, dict)
        to_preprocess_dicts = list(to_preprocess.values())
    else:
        assert isinstance(to_preprocess, deepof.data.TableDict)
        to_preprocess_dicts = [to_preprocess]

    # verify correct bit precision for all created table objects
    tab_dicts = (graph_dset[0], graph_dset[1], *to_preprocess_dicts)

    for tab_dict in tab_dicts:
        for key in tab_dict:
            tabs = deepof.data_loading.get_dt(tab_dict, key)
            
            for tab in tabs:
                if isinstance(tabs, pd.DataFrame):
                    datatypes = tabs.dtypes
                else:
                    datatypes = [tab.dtype]

                if bit_precision==64 or bit_precision is None:
                    assert all([datatype==np.float64 for datatype in datatypes])
                # Since duckdb cannot store 16 bit pyarrow tables natively, they get upcasted
                elif bit_precision==32:
                    assert all([datatype==np.float32 for datatype in datatypes])
    
    # data from nan table was removed
    if full_nan_table:
        if meta_info.get("per_animal"):
            assert not any(k.startswith(f"{key_with_nans}::") for k in graph_dset[0])
        else:
            assert len(graph_dset[0])==0
        assert isinstance(meta_info, dict) and len(meta_info['shape_train'])==3


def test_get_graph_dataset_angles_and_mask():
    # Angles only add a third array, the imputation mask a fourth node channel; nodes and edges stay unchanged
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    kwargs = dict(center="Center", align="Spine_1", window_size=10, window_step=5, test_videos=0,
                  per_animal=False, align_per_window=False)
    plain = prun.get_graph_dataset(include_angles=False, include_kinematics=False, **kwargs)[0][0]
    with_angles, meta_info = prun.get_graph_dataset(include_angles=True, include_kinematics=False, **kwargs)[:2]
    # Kinematics: after the angles in the third array, from the positions before alignment
    with_kin, kin_info = prun.get_graph_dataset(include_angles=True, include_kinematics=True, **kwargs)[:2]
    single, kin_single = prun.get_graph_dataset(include_angles=False, include_kinematics=True, animal_id="W", **kwargs)[:2]
    single_plain, single_info = prun.get_graph_dataset(include_angles=False, include_kinematics=False, animal_id="W", **kwargs)[:2]
    first = sorted(prun._tables.keys())[0]
    kinematics = deepof.data_loading.get_dt(prun.get_kinematics(), first)
    pos = deepof.data_loading.get_dt(prun.get_coords(center="arena"), first)
    parts = sorted({c[0] for c in pos.columns if c[0].startswith("W_")})
    xy = np.stack([pos[[(p, "x") for p in parts]].to_numpy(), pos[[(p, "y") for p in parts]].to_numpy()], -1)
    xy = pd.DataFrame(xy.reshape(len(xy), -1)).interpolate(limit_direction="both").to_numpy().reshape(xy.shape)
    speed_w = np.linalg.norm(deepof.utils._savgol_derivative(xy, deepof.utils.KINEMATICS_SMOOTHING_S,
                                                             prun._frame_rate, 1), axis=-1)
    with pytest.raises(ValueError, match="precomputed_tab_dict"):
        prun.get_graph_dataset(include_kinematics=True, precomputed_tab_dict=prun.get_coords(), **kwargs)
    # Imputation mask: a fourth node channel (binary), nodes and edges stay unchanged
    with_mask, mask_info = prun.get_graph_dataset(include_angles=False, include_kinematics=False,
                                                  include_imputation_mask=True, **kwargs)[:2]
    bodyparts = [c[0] for c in mask_info["node_columns"] if isinstance(c, tuple) and c[1] == "x"]
    key = list(plain.keys())[0]
    lik = deepof.data_loading.get_dt(prun.get_quality(), key)[bodyparts].to_numpy()
    mask = deepof.data_loading.get_dt(prun.get_imputation_mask(bodyparts), key).to_numpy()
    prun._animal_presence_threshold = 1.0  # every animal counts as missing: everything imputed
    all_missing = deepof.data_loading.get_dt(prun.get_imputation_mask(bodyparts), key).to_numpy()
    get_dt = deepof.data_loading.get_dt
    for key in plain.keys():
        nodes, edges, angles = get_dt(with_angles[0], key)
        assert np.array_equal(nodes, get_dt(plain, key)[0]) and np.array_equal(edges, get_dt(plain, key)[1])
        assert get_dt(plain, key)[2].size == 0
        assert angles.shape[2] == len(meta_info["angle_columns"]) > 0 and 0 <= angles.min() and angles.max() <= np.pi
        nodes_kin, edges_kin, aux = get_dt(with_kin[0], key)
        assert np.array_equal(nodes_kin, nodes) and np.array_equal(edges_kin, edges)
        n_kin = len(kin_info["kinematics_columns"])
        assert np.array_equal(aux[:, :, :angles.shape[2]], angles) and aux.shape[2] == angles.shape[2] + n_kin
        unsigned = [i for i, c in enumerate(kin_info["kinematics_columns"]) if not c[1].startswith("dist_rate")]
        assert aux[:, :, angles.shape[2]:][:, :, unsigned].min() >= 0
        nodes_mask, edges_mask = get_dt(with_mask[0], key)[:2]
        n3 = get_dt(plain, key)[0].shape[2]
        # Adding (bp, "mask") excludes imputed frames in table_body_lengths, slightly shifting normalized speeds/edges (~1e-3)
        assert np.allclose(nodes_mask[:, :, :n3], get_dt(plain, key)[0], rtol=5e-3, atol=5e-3)
        assert np.allclose(edges_mask, get_dt(plain, key)[1], rtol=5e-3, atol=5e-3)
        assert nodes_mask.shape[2] == n3 * 4 // 3 and set(np.unique(nodes_mask[:, :, n3:])) <= {0, 1}
    assert mask_info["node_channels"] == 4 and meta_info["node_channels"] == 3
    # Per animal speed / acceleration / wavelet bands, then the distances between the two animals
    kin_columns = list(kin_info["kinematics_columns"])
    assert kin_columns[:4] == [("B_kinematics", f"{q}_{s}") for q in ("speed", "acc") for s in ("median", "second")]
    assert {c[0] for c in kin_columns} == {"B_kinematics", "W_kinematics", "B_W_kinematics"}
    assert ("B_W_kinematics", "dist_rate_Center-Center") in kin_columns
    # A single-animal dataset keeps only the kinematics of that animal (no other animal, no pair); its nodes and edges
    # are the same as without kinematics
    assert {c[0] for c in kin_single["kinematics_columns"]} == {"W_kinematics"}
    assert list(kin_single["edge_columns"]) == list(single_info["edge_columns"])
    assert all(isinstance(e, tuple) and all(n.startswith("W_") for n in e) for e in single_info["edge_columns"])
    single_key = sorted(single[0].keys())[0]
    for with_k, without_k in zip(get_dt(single[0], single_key)[:2], get_dt(single_plain[0], single_key)[:2]):
        assert np.array_equal(with_k, without_k)
    assert len(meta_info["kinematics_columns"]) == 0 and kin_info["frame_rate"] == prun._frame_rate
    assert np.allclose(kinematics[("W_kinematics", "speed_median")].to_numpy(), np.median(speed_w, axis=1), rtol=1e-3,
                       atol=1e-3)
    assert lik.min() < prun._likelihood_tolerance and np.array_equal(mask, (lik < prun._likelihood_tolerance) * 1.0)
    assert all_missing.all()


def test_get_graph_dataset_center_and_speeds():
    # A body part as center: all animals shifted and rotated together (no position in the arena, distances within and
    # between the animals unchanged); speeds from the unrotated positions, independent of position and direction
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    get_dt = deepof.data_loading.get_dt
    kwargs = dict(align="Spine_1", window_size=10, window_step=5, test_videos=0,
                  per_animal=False, align_per_window=False)
    key = sorted(prun._tables.keys())[0]
    tab = get_dt(prun.get_graph_dataset(center="Center", **kwargs)[3], key)
    raw, speeds = get_dt(prun.get_coords(), key), get_dt(prun.get_coords(speed=1), key)
    with pytest.raises(ValueError, match="Polar"):
        prun.get_graph_dataset(center="Center", polar=True, **kwargs)
    assert np.nanmax(np.abs(tab[[("B_Center", "x"), ("B_Center", "y"), ("B_Spine_1", "x")]].to_numpy())) == 0
    parts = sorted({c[0] for c in raw.columns if c[1] == "x"})

    def distances(t):
        xy = np.stack([t[[(p, "x") for p in parts]].to_numpy(float), t[[(p, "y") for p in parts]].to_numpy(float)], -1)
        return np.linalg.norm(xy[:, :, None] - xy[:, None], axis=-1)

    centred, original = distances(tab), distances(raw)
    valid = np.isfinite(centred)
    assert valid.mean() > 0.5 and np.allclose(centred[valid], original[valid])
    assert np.allclose(tab[parts].to_numpy(float), speeds[parts].to_numpy(float), equal_nan=True)


def test_get_graph_dataset_window_downsampling():
    # samples_max does not cut the videos: if the longest video has more windows, the window step of all videos is
    # raised (every k-th of the same windows, whole videos), and meta_info["window_step"] gives the step used, also per
    # animal; every video keeps its own length (align_video_lengths=False by default)
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    get_dt = deepof.data_loading.get_dt
    kwargs = dict(center="Center", align="Spine_1", window_size=10, window_step=2, test_videos=0, per_animal=False)
    full, full_info = prun.get_graph_dataset(samples_max=None, **kwargs)[:2]
    n = {key: len(get_dt(full[0], key)[0]) for key in full[0].keys()}
    cap = max(n.values()) // 3
    factor = int(np.ceil(max(n.values()) / cap))
    thin, thin_info = prun.get_graph_dataset(samples_max=cap, **kwargs)[:2]
    assert factor > 1 and full_info["window_step"] == 2 and thin_info["window_step"] == 2 * factor
    for key in full[0].keys():
        for a, b in zip(get_dt(full[0], key)[:2], get_dt(thin[0], key)[:2]):
            assert np.array_equal(b, a[::factor])
    lengths = prun.get_table_lengths()
    assert all(n[key] == (lengths[key] - 10) // 2 + 1 for key in n)
    per_animal_info = prun.get_graph_dataset(samples_max=cap, **{**kwargs, "per_animal": True})[1]
    assert per_animal_info["window_step"] == 2 * factor


def test_get_graph_dataset_window_alignment_and_frame_mask():
    # align_per_window: every window shifted and rotated as a whole onto its centre frame (B_Center at 0, B_Spine_1 on
    # the y-axis there): distances within a frame and the movement between frames are those of the scaled positions;
    # one global standardization (no per-video one); body lengths only from the frames of frame_mask
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    get_dt = deepof.data_loading.get_dt
    lengths = prun.get_table_lengths()
    mask = {k: np.arange(n) < n // 2 for k, n in lengths.items()}
    kwargs = dict(center="Center", align="Spine_1", window_size=10, window_step=5, test_videos=0, frame_mask=mask,
                  per_animal=False, dist_standardize="groupwise", speed_standardize="groupwise",
                  coord_standardize="groupwise")
    windows, meta, _, tabs, scaler = prun.get_graph_dataset(align_per_window=True, **kwargs)
    with pytest.raises(ValueError, match="frame_mask"):
        prun.get_graph_dataset(**{**kwargs, "frame_mask": {}})
    with pytest.raises(ValueError, match="align_per_window"):
        prun.get_graph_dataset(**{**kwargs, "coord_standardize": "per_column"}, align_per_window=True)
    key = sorted(windows[0].keys())[0]
    tab = get_dt(tabs, key)
    assert scaler["body_length"][key] == deepof.utils.table_body_lengths(tab, ["B", "W"], rows=mask[key])
    nodes = get_dt(windows[0], key)[0]
    names = [c[0] for c in meta["node_columns"] if isinstance(c, tuple) and c[1] == "x"]
    n, T = len(names), nodes.shape[1]
    x, y = nodes[..., :n], nodes[..., n:2 * n]
    centre, spine = names.index("B_Center"), names.index("B_Spine_1")
    assert np.abs(x[:, T // 2, centre]).max() < 1e-5 and np.abs(y[:, T // 2, centre]).max() < 1e-5
    assert np.abs(x[:, T // 2, spine]).max() < 1e-4 and (y[:, T // 2, spine] > 0).all()
    # The same windows of the scaled positions (window k: frames 5k ... 5k + 9), before the alignment
    s = np.mean(list(scaler["body_length"][key].values()))  # one shared length for the coordinates of both animals
    pos = [(tab[[(p, a) for p in names]].to_numpy(float) / s - scaler["coord"].mean_[0]) / scaler["coord"].scale_[0]
           for a in ("x", "y")]
    rows = 5 * np.arange(len(nodes))[:, None] + np.arange(T)
    px, py = pos[0][rows], pos[1][rows]
    pairwise = lambda a, b: np.hypot(a[..., :, None] - a[..., None, :], b[..., :, None] - b[..., None, :])
    assert np.isclose(pairwise(x, y), pairwise(px, py), atol=1e-3).mean() > 0.99  # rigid (except clipped values)
    moved = lambda a, b: np.hypot(a[:, :, centre] - a[:, T // 2:T // 2 + 1, centre],
                                  b[:, :, centre] - b[:, T // 2:T // 2 + 1, centre])
    assert np.isclose(moved(x, y), moved(px, py), atol=1e-3).mean() > 0.99 and moved(x, y).max() > 0.1  # movement kept
    # Global standardization: speeds = (raw / body length - mean) / std of all videos (no per-video standardization)
    raw = tab[names[centre]].to_numpy(float)[:T] / scaler["body_length"][key]["B"]
    expected = (raw - scaler["speed"].mean_[0]) / scaler["speed"].scale_[0]
    known = np.isfinite(expected)  # the first frames have no speed (filled in)
    assert known.sum() > 3 and np.allclose(nodes[0, known, 2 * n + centre], expected[known], atol=1e-4)


@pytest.mark.parametrize("align_group", [True, False])
def test_align_trajectories_group(align_group):
    # Group alignment rotates all animals by the same angle per frame, so all distances are preserved; without it, every
    # animal is aligned to its own reference body part
    rng = np.random.default_rng(0)
    columns = pd.MultiIndex.from_tuples(
        [(f"{aid}_{bp}", ax) for aid in ("B", "W") for bp in ("Nose", "Spine_1", "Tail_base") for ax in ("x", "y")]
    )
    tab = pd.DataFrame(rng.normal(0, 50, (100, len(columns))), columns=columns)
    coords = SimpleNamespace(_run_numba=False, _bit_precision=deepof.data.BitPrecision.parse(64))
    aligned = deepof.data.Coordinates._align_trajectories(coords, tab, "Spine_1", align_group, True, False, ["B", "W"])

    def dist(t, bp1, bp2):
        return np.hypot(t[(bp1, "x")] - t[(bp2, "x")], t[(bp1, "y")] - t[(bp2, "y")])

    assert np.allclose(aligned[("B_Spine_1", "x")], 0)
    assert np.allclose(aligned[("W_Spine_1", "x")], 0) != align_group
    assert np.allclose(dist(aligned, "B_Nose", "B_Tail_base"), dist(tab, "B_Nose", "B_Tail_base"))
    assert np.allclose(dist(aligned, "B_Nose", "W_Nose"), dist(tab, "B_Nose", "W_Nose")) == align_group


@settings(deadline=None)
@given(
    use_bin_info=st.booleans(),
    N_windows_tab=st.integers(min_value=10, max_value=100),
    return_edges=st.booleans(),
    no_nans=st.booleans(),
    dtype=st.one_of(st.just("numpy"), st.just("pandas")),
    is_tab_tuple=st.booleans(),
)
def test_sample_windows_from_data(use_bin_info, N_windows_tab, return_edges, no_nans, dtype, is_tab_tuple):

    #create bin_info object
    time_bin_info={}
    if use_bin_info:
        time_bin_info={i: np.arange(4,N_windows_tab-4) for i in range(10)}

    my_dict = {i: np.random.normal(size=[100, 10]) for i in range(10)}
    #add nans
    num_nans=50
    for key in my_dict:
        indices = np.random.choice(my_dict[key].shape[0], num_nans, replace=False)
        my_dict[key][indices,0] = np.nan 

    #create different types of Table dicts
    if is_tab_tuple:
        if dtype == "numpy":
            tab_dict= TableDict({i: (my_dict[i],my_dict[i]) for i in range(10)}, typ='test')
        else:
            tab_dict= TableDict({i: (pd.DataFrame(my_dict[i]),pd.DataFrame(my_dict[i])) for i in range(10)}, typ='test')
    else:
        if dtype == "numpy":
            tab_dict= TableDict({i: my_dict[i] for i in range(10)}, typ='test')
        else:
            tab_dict= TableDict({i: pd.DataFrame(my_dict[i]) for i in range(10)}, typ='test')
    

    a_data=None
    if return_edges:
        X_data, a_data, bin_info_out = tab_dict.sample_windows_from_data(time_bin_info, N_windows_tab, return_edges, no_nans)
    else:
        X_data, bin_info_out = tab_dict.sample_windows_from_data(time_bin_info, N_windows_tab, return_edges, no_nans)


    if use_bin_info:
        assert X_data.shape[0]==np.sum([len(time_bin_info[i]) for i in time_bin_info.keys()])
    else:
        assert X_data.shape[0]<=10*N_windows_tab 

    if a_data is not None:
        if use_bin_info:
            assert a_data.shape[0]==np.sum([len(time_bin_info[i]) for i in time_bin_info.keys()])
        else:
            assert a_data.shape[0]<=10*N_windows_tab


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    table_type=st.just("h5"),
)
def test_deep_unsupervised_embedding(table_type):

    prun = create_project("test_multi_topview", animal_ids=["B", "W"], bodypart_graph="deepof_11", table_format=table_type)

    (
    graph_preprocessed_coords, meta_info, adj_matrix, to_preprocess, global_scaler
    ) = prun.get_graph_dataset(
        animal_id="B",  # Comment out for multi-animal embeddings
        center="Center",
        align="Spine_1",
        window_size=25,
        window_step=1,
        test_videos=1,
        preprocess=True,
        scale="standard",
    )

    model_val, model_score, model_part, log_summary = prun.deep_unsupervised_embedding(
        preprocessed_object=graph_preprocessed_coords,  # Use graph-preprocessed embeddings
        adjacency_matrix=adj_matrix,
        meta_info=meta_info,
        embedding_model="VaDE", # Can also be set to 'VQVAE' and 'Contrastive'
        epochs=10,
        encoder_type="recurrent", # Can also be set to 'TCN' and 'transformer'
        n_clusters=10,
        latent_dim=8,
        batch_size=16,
        interaction_regularization=0.0,
        pretrained=False, # Set to False to train a new model!
        use_turtle_teacher = False,
    )

    embeddings, soft_counts = deepof.clustering.model_utils_new.embedding_per_video(
        coordinates=prun,
        meta_info=meta_info,
        to_preprocess=to_preprocess,
        model=model_val,
        animal_id="B",
        global_scaler=global_scaler,
    )

    assert embeddings['test'].shape==(76,8)
    assert embeddings['test2'].shape==(76,8)


def test_get_graph_dataset_per_animal():
    # Every animal on its own (body parts without id prefix, own body length) under one shared scaler, pooled as
    # "<video>::<animal>": identical to the single-animal dataset of that animal with the same scaler
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    kwargs = dict(center="Center", align="Spine_1", window_size=10, window_step=5, test_videos=1, include_angles=True,
                  include_kinematics=True, align_per_window=True, coord_standardize="groupwise")
    (train, test), meta_info, adj, tabs, scaler = prun.get_graph_dataset(per_animal=True, social_context=False, **kwargs)
    get_dt = deepof.data_loading.get_dt
    assert meta_info["per_animal"] and meta_info["animal_ids"] == ["B", "W"] and set(tabs) == {"B", "W"}
    assert list(train.keys()) == ["test::B", "test::W"] and list(test.keys()) == ["test2::B", "test2::W"]
    assert ("Center", "x") in list(meta_info["node_columns"]) and adj.shape == (14, 14)
    assert {c[0] for c in meta_info["kinematics_columns"]} == {"kinematics"}
    assert meta_info["shape_train"][0][0] == sum(len(get_dt(train, k)[0]) for k in train.keys())
    for animal in ("B", "W"):
        lengths = {video: {animal: length[""]} for video, length in scaler["body_length"][animal].items()}
        (single, single_test), _, single_adj, _, _ = prun.get_graph_dataset(
            animal_id=animal, pretrained_scaler=dict(scaler, body_length=lengths), **kwargs)
        assert np.array_equal(adj, single_adj)
        for pooled, own in ((train, single), (test, single_test)):
            for key in own.keys():
                for a, b in zip(get_dt(pooled, f"{key}::{animal}"), get_dt(own, key)):
                    assert np.array_equal(a, b)
    # From the returned tables and scaler (as embedding_per_video does): the same windows
    again = prun.get_graph_dataset(per_animal=True, precomputed_tab_dict=tabs, pretrained_scaler=scaler,
                                   social_context=False, **dict(kwargs, include_kinematics=False))[0][0]
    assert all(np.array_equal(a, b) for k in train.keys() for a, b in zip(get_dt(train, k), get_dt(again, k)))
    with pytest.raises(ValueError, match="per_animal"):
        prun.get_graph_dataset(per_animal=True, center="arena", window_size=10)  # arena-centred
    # Social context (default): additional nodes after the unchanged body parts, bounded, per partner
    social, social_info = prun.get_graph_dataset(per_animal=True, **kwargs)[:2]
    n_social = social_info["social_nodes"]
    assert n_social == len(social_info["social_columns"]) == 6 and social_info["social_partners"] == 1
    nodes = deepof.clustering.dataset.reorder_and_reshape(get_dt(social[0], "test::W")[0], 3)
    plain_nodes = deepof.clustering.dataset.reorder_and_reshape(get_dt(train, "test::W")[0], 3)
    assert np.array_equal(nodes[:, :, :-n_social], plain_nodes)
    assert np.abs(nodes[:, :, -n_social:]).max() <= 1 and nodes[:, :, -n_social:-3, 2].min() >= 0
    # The features themselves: a partner in front that walks towards the focal animal; nothing from far away; the
    # roles (who approaches whom) swap with the point of view
    parts = ["Center", "Nose", "Spine_1", "Tail_base"]
    focal = np.tile(np.array([[0, 0], [0, 50], [0, 20], [0, -50]], float), (50, 1, 1))
    def partner(distance):
        centre = np.stack([np.zeros(50), distance - np.arange(50.0)], -1)
        return centre[:, None] + np.array([[0, 0], [0, -50], [0, -20], [0, 50]], float)[None]
    features = lambda a, b: deepof.utils.social_context_features(a, b, parts, parts, "Center", "Spine_1", 100.0, 25.0)
    near, names = features(focal, partner(150.0))
    assert names == ["Nose", "Center", "Tail_base", "heading", "motion", "contact"]
    assert abs(near[25, 1, 0]) < 1e-6 and near[25, 1, 1] > 0 and near[25, 0, 2] > near[25, 2, 2] > 0  # in front, nose first
    assert near[25, 3, 2] > 0.01 and abs(near[25, 4, 2]) < 1e-6  # the partner approaches, the focal animal stands
    swapped = features(partner(150.0), focal)[0]
    assert abs(swapped[25, 3, 2]) < 1e-6 and swapped[25, 4, 2] > 0.01
    assert np.abs(features(focal, partner(3000.0))[0]).max() < 1e-6
    # Single-animal projects: per_animal changes nothing
    single_project = create_project("test_single_topview")
    kwargs["test_videos"] = 0
    plain = single_project.get_graph_dataset(**kwargs)[0][0]
    flagged = single_project.get_graph_dataset(per_animal=True, **kwargs)[0][0]
    assert all(np.array_equal(a, b) for k in plain.keys() for a, b in zip(get_dt(plain, k), get_dt(flagged, k)))


def test_get_graph_dataset_per_animal_very_large_project(tmp_path):
    # Disk-backed (return_as_paths=True / very_large_project=True) per-animal datasets must:
    # - default to per_animal=True on multi-animal projects
    # - store separate DuckDB tables per animal without overwriting or using "::" in file paths
    # - match the in-memory per-animal dataset (nodes, edges, angles, kinematics, social context)
    # - produce valid Windows-safe DuckDB paths for per-animal soft-count writers
    get_dt = deepof.data_loading.get_dt
    kwargs = dict(center="Center", align="Spine_1", window_size=10, window_step=5, test_videos=1,
                  include_angles=True, include_kinematics=True, align_per_window=True, coord_standardize="groupwise")
    mem_proj = create_project("test_multi_topview", animal_ids=["B", "W"])
    (mem_tr, mem_te), mem_meta, mem_adj, _, _ = mem_proj.get_graph_dataset(**kwargs)

    vlp_builder = deepof.data.Project(
        project_path=str(tmp_path),
        video_path=os.path.join(".", "tests", "test_examples", "test_multi_topview", "Videos"),
        table_path=os.path.join(".", "tests", "test_examples", "test_multi_topview", "Tables"),
        project_name="test_vlp_per_animal",
        arena="circular-autodetect",
        animal_ids=["B", "W"],
        video_format=".mp4",
        table_format=".h5",
        video_scale="380 mm",
    )
    vlp_builder.very_large_project = True
    vlp_proj = vlp_builder.create(force=True, test=True)
    (vlp_tr, vlp_te), vlp_meta, vlp_adj, vlp_tabs, vlp_scaler = vlp_proj.get_graph_dataset(**kwargs)

    assert vlp_meta["per_animal"] is True and vlp_meta["animal_ids"] == ["B", "W"]
    assert np.array_equal(mem_adj, vlp_adj)
    assert list(vlp_tr.keys()) == list(mem_tr.keys()) and list(vlp_te.keys()) == list(mem_te.keys())
    assert vlp_meta["social_nodes"] == mem_meta["social_nodes"] == 6
    assert list(vlp_meta["angle_columns"]) == list(mem_meta["angle_columns"])
    assert list(vlp_meta["kinematics_columns"]) == list(mem_meta["kinematics_columns"])

    # Disk entries must be distinct DuckDB pointers per animal (no overwrite, no "::" in path)
    tr_entries = {k: dict.__getitem__(vlp_tr, k) for k in vlp_tr.keys()}
    assert all(isinstance(e, dict) and "duckdb_file" in e for e in tr_entries.values())
    assert len({(e["duckdb_file"], e["table"]) for e in tr_entries.values()}) == len(tr_entries)
    assert all("::" not in e["duckdb_file"] and "::" not in e["table"] for e in tr_entries.values())

    tab_entries = [(dict.__getitem__(vlp_tabs[a], k)["duckdb_file"], dict.__getitem__(vlp_tabs[a], k)["table"])
                   for a in ("B", "W") for k in vlp_tabs[a].keys()]
    assert len(set(tab_entries)) == len(tab_entries)

    # Numerical match vs in-memory dataset (DuckDB stores float32)
    for (vlp_split, mem_split) in ((vlp_tr, mem_tr), (vlp_te, mem_te)):
        for k in mem_split.keys():
            for arr_v, arr_m in zip(get_dt(vlp_split, k), get_dt(mem_split, k)):
                assert arr_v.shape == arr_m.shape
                assert np.allclose(arr_v, arr_m, atol=1e-4, rtol=1e-4, equal_nan=True)

    # Per-animal soft-count DuckDB path helper avoids "::" and separates animals cleanly
    from deepof.post_hoc import _per_animal_table_path
    tables_root = os.path.join(str(tmp_path), "test_vlp_per_animal", "Tables")
    p_b = _per_animal_table_path(tables_root, "test::B", "soft_counts_msmpcca_all", ensure_dir=True)
    p_w = _per_animal_table_path(tables_root, "test::W", "soft_counts_msmpcca_all", ensure_dir=True)
    assert p_b != p_w and "::" not in p_b and "::" not in p_w
    e_b = deepof.data_loading.save_dt(np.ones((5, 3), dtype=np.float32), p_b, True)
    e_w = deepof.data_loading.save_dt(np.full((5, 3), 2.0, dtype=np.float32), p_w, True)
    assert e_b["table"] != e_w["table"]
    assert np.allclose(get_dt({"k": e_b}, "k"), 1.0)
    assert np.allclose(get_dt({"k": e_w}, "k"), 2.0)


def test_rebase_duckdb_paths():
    # project created on Windows from its parent folder, then loaded elsewhere (e.g. on a Linux cluster)
    tables = {"A1": {"duckdb_file": ".\proj\Tables\A1\database.duckdb", "table": "A1"},
              "B": [{"duckdb_file": "D:/other/database.duckdb", "table": "B"}]}
    rebased, unmatched = deepof.data._rebase_duckdb_paths(tables, ".\proj", "proj", "/ptmp/u/proj")
    assert (rebased, unmatched) == (1, 1)
    assert tables["A1"]["duckdb_file"] == os.path.join("/ptmp/u/proj", "Tables", "A1", "database.duckdb")
    assert tables["B"][0]["duckdb_file"] == "D:/other/database.duckdb"


def test_subset_experiments():
    # Keeps exactly the selected experiments in every per-experiment table, in the original order; conditions match
    # ANY constraint (or ALL with match_all_conditions), at the video level or at the level of the animals of a video;
    # unknown keys / condition names are ignored with a warning; the original project is unchanged
    coords = create_project(exp_conditions={"test": pd.DataFrame({"CSDS": ["A"], "sex": ["F"]}),
                                            "test2": pd.DataFrame({"CSDS": ["B"], "sex": ["F"]})})
    keys = lambda c: list(c._tables.keys())
    every = keys(coords)
    assert keys(coords.subset_experiments()) == every

    sub = coords.subset_experiments(keys=["test2"])
    assert keys(sub) == ["test2"] and keys(coords) == every
    for attr in ("_quality", "_scales", "_arena_params", "_distances", "_angles", "_areas", "_videos", "_exp_conditions"):
        assert list(getattr(sub, attr).keys()) == ["test2"]
    assert list(sub.get_coords().keys()) == ["test2"]
    assert np.array_equal(sub.get_coords()["test2"].to_numpy(), coords.get_coords()["test2"].to_numpy(), equal_nan=True)

    with pytest.warns(UserWarning, match="do not exist"):
        assert keys(coords.subset_experiments(keys=["test", "missing"])) == ["test"]
    assert keys(coords.subset_experiments(conditions={"CSDS": "B"})) == ["test2"]
    assert keys(coords.subset_experiments(conditions={"CSDS": ["A"], "sex": ["F"]})) == every  # any constraint
    assert keys(coords.subset_experiments(conditions={"CSDS": ["A"], "sex": ["F"]}, match_all_conditions=True)) == ["test"]
    assert keys(coords.subset_experiments(keys=["test2"], conditions={"CSDS": "A"})) == every  # union with the keys
    with pytest.warns(UserWarning, match="condition names do not exist"):
        assert keys(coords.subset_experiments(keys=["test"], conditions={"strain": "C57"})) == ["test"]
    with pytest.raises(ValueError, match="0 experiments"):
        coords.subset_experiments(conditions={"CSDS": "C"})

    # Animal level: a video is kept if any of its animals has an allowed value (video values are compositions)
    coords._exp_conditions = {"test": pd.DataFrame({"CSDS": ["A+B"]}), "test2": pd.DataFrame({"CSDS": ["B"]})}
    coords._animal_conditions = {"test": pd.DataFrame({"CSDS": ["A", "B"]}, index=["M1", "M2"]),
                                 "test2": pd.DataFrame({"CSDS": ["B", "B"]}, index=["M1", "M2"])}
    assert keys(coords.subset_experiments(conditions={"CSDS": "A"}, level="animal")) == ["test"]
    assert keys(coords.subset_experiments(conditions={"CSDS": "B"}, level="animal")) == every
    with pytest.raises(ValueError, match="0 experiments"):
        coords.subset_experiments(conditions={"CSDS": "A"})  # video level: "A+B" is not "A"

    # Without conditions only the keys count; missing condition tables are reported
    coords._exp_conditions = {"test": pd.DataFrame({"CSDS": ["A"]})}
    with pytest.warns(UserWarning, match="no condition table"):
        assert keys(coords.subset_experiments(conditions={"CSDS": "A"})) == ["test"]
    coords._exp_conditions = None
    with pytest.warns(UserWarning, match="No experiment conditions"):
        assert keys(coords.subset_experiments(keys=["test2"], conditions={"CSDS": "A"})) == ["test2"]


def test_load_arena_data_formats_and_rescaling(tmp_path):
    # Arena files as (rois, arenas, scales, resolutions) tuple or dictionary; surplus ROIs are cut to number_of_rois;
    # files covering only some videos load those (warning), files without any video of the project are refused;
    # new arena dimensions rescale the arenas and ROIs (in mm) so that they stay in place in pixels
    prun = make_project(number_of_rois=1)
    keys = list(prun.tables.keys())
    arenas = {k: np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]]) for k in keys}
    scales = {k: [0, 0, 400.0, 380.0] for k in keys}
    rois = {k: {1: np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0]]), 2: np.array([[5.0, 5.0], [9.0, 5.0], [9.0, 9.0]])}
            for k in keys}
    resolutions = {k: (640, 480) for k in keys}
    path = tmp_path / "arena.pkl"
    with open(path, "wb") as f:
        pickle.dump((rois, arenas, scales, resolutions), f)
    with pytest.warns(UserWarning, match="ROI count mismatch"):
        loaded_rois, loaded_arenas, loaded_scales, loaded_res = prun.load_arena_data(str(path), load_also_rois=True)
    assert all(list(loaded_rois[k]) == [1] for k in keys) and loaded_res == resolutions
    assert prun.load_arena_data(str(path))[0] is None  # arenas only

    one = keys[0]
    with open(path, "wb") as f:
        pickle.dump({"roi_dicts": {one: rois[one]}, "arena_params": {one: arenas[one], "other": arenas[one]},
                     "scales": {one: scales[one], "other": scales[one]},
                     "video_resolution": {one: (640, 480), "other": (640, 480)}}, f)
    with pytest.warns(UserWarning, match="do not fully match"):
        part_rois, part_arenas, part_scales, part_res = prun.load_arena_data(str(path), load_also_rois=True)
    assert set(part_arenas) == set(keys) and len(part_arenas[keys[1]]) == 0 and part_scales[keys[1]] is None
    assert part_rois[keys[1]] == {1: []} and part_res[keys[1]] is None
    with open(path, "wb") as f:
        pickle.dump({"roi_dicts": {}, "arena_params": {"other": arenas[one]}, "scales": {"other": scales[one]},
                     "video_resolution": {}}, f)
    with pytest.raises(KeyError):
        prun.load_arena_data(str(path))

    same = prun.adjust_scale(arenas, scales, 380.0, rois)
    assert same[1] is arenas and same[2] is rois
    new_scales, new_arenas, new_rois = prun.adjust_scale(arenas, {k: list(v) for k, v in scales.items()}, 760.0, rois)
    assert all(s[-1] == 760.0 for s in new_scales.values())
    for k in keys:  # twice the arena size in mm, the same pixels (up to rounding to whole pixels)
        assert np.allclose(new_arenas[k], 2 * arenas[k], atol=2) and np.allclose(new_rois[k][1], 2 * rois[k][1], atol=2)


def test_resolve_preprocessing_choices():
    """Choices as given, else as stored with the training scaler; a scaler of data prepared before they existed keeps
    the earlier behaviour, new data get the current defaults."""
    resolve = deepof.data.resolve_preprocessing_choices
    assert resolve({}, None) == {"social_absent_partner": "zero", "centered_speed": False}
    assert resolve({}, {"body_length": {}}) == {"social_absent_partner": "interpolate", "centered_speed": False}
    assert resolve({}, {"social_absent_partner": "zero", "centered_speed": True}) == {
        "social_absent_partner": "zero", "centered_speed": True}
    assert resolve({"centered_speed": True}, {"body_length": {}})["centered_speed"] is True
    with pytest.raises(ValueError):
        resolve({"social_absent_partner": "other"}, None)


def test_edit_arenas_rescales_tables_and_saves():
    """edit_arenas rescales project-internal coords, distances (linearly) and areas (quadratically) when scales
    change, leaves angles invariant, saves on overwrite (not on cancel), and never touches source files."""
    from tests.test_objects.test_objects import patched
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    key = next(iter(prun._tables.keys()))
    orig_tab = deepof.data_loading.get_dt(prun._tables, key).copy()
    orig_dist = deepof.data_loading.get_dt(prun._distances, key).copy()
    orig_area = deepof.data_loading.get_dt(prun._areas, key).copy()
    orig_ang = deepof.data_loading.get_dt(prun._angles, key).copy()
    old_scale = list(prun._scales[key])
    # Halving the pixel diameter doubles mm/px -> coords and distances x2, areas x4
    new_scale = [old_scale[0], old_scale[1], old_scale[2] / 2.0, old_scale[3]]

    saved_calls = []

    def fake_get_arenas(**kw):
        return (
            {key: list(new_scale)},
            {key: prun._arena_params[key]},
            {key: prun._roi_dicts[key]},
            {key: prun._video_resolution[key]},
        )

    def fake_save(*args, **kwargs):
        saved_calls.append((args, kwargs))

    # Cancelled overwrite: nothing rescaled, save() NOT called
    with patched(
        (deepof.data, "DISPLAY_AVAILABLE", True),
        (deepof.arena_utils, "get_arenas", fake_get_arenas),
        (deepof.custom_gui, "confirm_action", lambda *a, **kw: False),
        (prun, "save", fake_save),
    ):
        prun.edit_arenas(video_keys=[key], verbose=False)
    assert len(saved_calls) == 0
    assert np.allclose(deepof.data_loading.get_dt(prun._tables, key).to_numpy(), orig_tab.to_numpy(), equal_nan=True)

    # Confirmed overwrite: tables/distances x2, areas x4, angles unchanged, save() called once
    with patched(
        (deepof.data, "DISPLAY_AVAILABLE", True),
        (deepof.arena_utils, "get_arenas", fake_get_arenas),
        (deepof.custom_gui, "confirm_action", lambda *a, **kw: True),
        (prun, "save", fake_save),
    ):
        prun.edit_arenas(video_keys=[key], verbose=False)
    assert len(saved_calls) == 1
    assert prun._scales[key] == new_scale
    assert np.allclose(deepof.data_loading.get_dt(prun._tables, key).to_numpy(), orig_tab.to_numpy() * 2.0, equal_nan=True)
    assert np.allclose(deepof.data_loading.get_dt(prun._distances, key).to_numpy(), orig_dist.to_numpy() * 2.0, equal_nan=True)
    assert np.allclose(deepof.data_loading.get_dt(prun._areas, key).to_numpy(), orig_area.to_numpy() * 4.0, equal_nan=True)
    assert np.allclose(deepof.data_loading.get_dt(prun._angles, key).to_numpy(), orig_ang.to_numpy(), equal_nan=True)


def test_get_graph_dataset_contrastive_defaults():
    """Default get_graph_dataset aligns with the finalized contrastive recipe (per-animal, egocentric window alignment,
    angles, kinematics, proximity-faded social context, ~1.47 s stored window)."""
    prun = create_project("test_multi_topview", animal_ids=["B", "W"])
    prun._frame_rate = 25
    (train, _), meta_info, _, tabs, _ = prun.get_graph_dataset(test_videos=0)
    assert meta_info["per_animal"] is True
    assert meta_info["center"] == "Center" and meta_info["align"] == "Spine_1"
    assert meta_info["align_per_window"] is True
    assert meta_info["social_nodes"] == 6 and meta_info["social_partners"] == 1
    assert len(meta_info.get("angle_columns", [])) > 0
    assert len(meta_info.get("kinematics_columns", [])) > 0
    assert meta_info["shape_train"][0][1] == 37  # 25 fps -> 37-frame stored window around 25-frame (1 s) model window
    assert isinstance(tabs, dict) and set(tabs.keys()) == {"B", "W"}

    # Explicit overrides disable alignment / per-animal cleanly
    (_, _), legacy_meta, _, legacy_tabs, _ = prun.get_graph_dataset(
        center="arena", align=False, per_animal=False, include_angles=False, include_kinematics=False,
        window_size=12, test_videos=0,
    )
    assert not legacy_meta.get("per_animal") and legacy_meta["center"] == "arena" and legacy_meta["align"] is None
    assert legacy_meta["align_per_window"] is False
    assert isinstance(legacy_tabs, deepof.data.TableDict)


def test_coordinates_save_arena_data(tmp_path):
    """Coordinates.save_arena_data and _scale_and_save_arena_data work on Coordinates objects during edit_arenas."""
    prun = create_project("test_multi_topview", animal_ids=["B", "W"], project_path=str(tmp_path))
    key = list(prun._tables.keys())[0]
    deepof.arena_utils._scale_and_save_arena_data(
        prun,
        {key: prun._arena_params[key]},
        {key: prun._roi_dicts[key]},
        {key: prun._scales[key]},
        {key: prun._video_resolution[key]},
    )
    part_path = os.path.join(prun._project_path, prun._project_name, "Coordinates", "arena_data_part.pkl")
    assert os.path.isfile(part_path)
    out_path = tmp_path / "arena_out.pkl"
    prun.save_arena_data(
        str(out_path),
        arena_params=prun._arena_params,
        roi_dicts=prun._roi_dicts,
        scales=prun._scales,
        video_resolution=prun._video_resolution,
    )
    assert out_path.is_file()


def test_deep_unsupervised_embedding_forwards_save_weights(tmp_path, monkeypatch):
    """save_weights is forwarded directly unless legacy save_checkpoints overrides it."""
    prun = create_project("test_single_topview", project_path=str(tmp_path))
    recorded = []

    def fake_train(**kwargs):
        recorded.append(kwargs["save_weights"])
        return None, None, None, None

    monkeypatch.setattr(deepof.clustering.training, "train_deepof_model", fake_train)
    prun.deep_unsupervised_embedding(({}, {}), np.eye(2), save_weights=False)
    prun.deep_unsupervised_embedding(({}, {}), np.eye(2), save_weights=True, save_checkpoints=False)
    prun.deep_unsupervised_embedding(({}, {}), np.eye(2))
    assert recorded == [False, False, True]


def test_center_coordinates_per_animal():
    """Every animal on its own body part: missing reference -> NaN (not the uncentred positions), all body parts (also
    those sorting after "x") and only the animal's own ("M1" does not shift "M10_..."); get_coords(align=...,
    speed=1) labels every speed with its own body part."""
    prun = create_project("test_single_topview")
    cols = pd.MultiIndex.from_product([["M10_Center", "M10_Nose", "M1_Center", "M1_Nose"], ["x", "y"]])
    tab = pd.DataFrame([[10, 10, 12, 13, 1, 1, 3, 4], [10, 10, 12, 13, np.nan, np.nan, 3, 4]], columns=cols, dtype=float)
    out = prun._center_coordinates(tab.copy(), "Center", None, ("x", "y"), ["M10", "M1"])
    assert out.loc[0, "M10_Nose"].tolist() == [2, 3] and out.loc[0, "M1_Nose"].tolist() == [2, 3]
    assert out.loc[1, "M10_Nose"].tolist() == [2, 3] and out.loc[1, ["M1_Center", "M1_Nose"]].isna().all()
    single = pd.DataFrame([[1.0, 1.0, 3.0, 4.0]], columns=pd.MultiIndex.from_product([["Center", "zeta"], ["x", "y"]]))
    assert prun._center_coordinates(single, "Center", None, ("x", "y"), [""]).loc[0, "zeta"].tolist() == [2, 3]

    get_dt = deepof.data_loading.get_dt
    key = sorted(prun._tables.keys())[0]
    pos = get_dt(prun.get_coords(center="Center", align="Spine_1"), key)
    speed = get_dt(prun.get_coords(center="Center", align="Spine_1", speed=1), key)
    assert pos.columns[0][0] == "Spine_1" and list(speed.columns) == list(dict.fromkeys(c[0] for c in pos.columns))
    for part in ("Spine_1", "Center", "Nose", "Tail_base"):
        xy = pos[part][["x", "y"]].to_numpy()
        step = np.linalg.norm(xy - np.vstack([np.full((2, 2), np.nan), xy[:-2]]), axis=1) / 2
        expected = pd.Series(step).rolling(3).mean().round(3).to_numpy() * prun._frame_rate
        assert np.allclose(speed[part].to_numpy(), expected, equal_nan=True, atol=1e-2), part


def test_filter_irrelevant_bodyparts_keeps_labels():
    """Dropping body parts outside the graph keeps every label with its data, also for names whose lexicographic and
    natural order differ ("Tail_2" / "Tail_10", mixed case, ids "mouse2" / "mouse10"; until 0.9.1 the labels were
    rebuilt in natural order over the lexicographically sorted data)."""
    import networkx as nx
    from types import SimpleNamespace

    for parts, ids in ((["Tail_1", "Tail_2", "Tail_10"], [""]), (["nose", "Tail_base", "center"], [""]),
                       ([f"mouse{i}_{p}" for i in (1, 2, 10) for p in ("Nose", "Tail")], [""])):
        names = parts + ["dropped_part"]
        columns = pd.MultiIndex.from_product([names, ["x", "y"]], names=["bodyparts", "coords"])
        table = pd.DataFrame([[100.0 * i + j for i in range(len(names)) for j in range(2)]], columns=columns)
        stub = SimpleNamespace(animal_ids=ids, exclude_bodyparts=[],
                               connectivity={a: nx.Graph(list(zip(parts, parts[1:]))) for a in ids})
        out = deepof.data.Project._filter_irrelevant_bodyparts(stub, table)
        assert sorted({c[0] for c in out.columns}) == sorted(parts)
        assert all(out[c].iloc[0] == 100 * names.index(c[0]) + (c[1] == "y") for c in out.columns), parts
        assert set(out.columns.levels[0]) == set(parts)  # no unused levels of the dropped body part


def test_data_manager_single_row_and_polar(tmp_path):
    """DataManager.load: a single-row range [a, a] with the time index, and polar columns ("rho", "phi") come back as a
    MultiIndex like Cartesian ones (until 0.9.1: assertion error, flat index of tuples)."""
    from deepof.data_manager import DataManager

    dm = DataManager(str(tmp_path / "db.duckdb"))
    cart = pd.DataFrame(np.arange(10.0).reshape(5, 2), columns=pd.MultiIndex.from_tuples([("B_Nose", "x"), ("B_Nose", "y")]),
                        index=[f"00:00:00.{i * 4:02d}0000000" for i in range(5)])
    polar = cart.copy()
    polar.columns = pd.MultiIndex.from_tuples([("B_Nose", "rho"), ("B_Nose", "phi")])
    dm.save("cart", cart)
    dm.save("polar", polar)
    row = dm.load("cart", load_index=True, load_range=[2, 2])
    assert row.shape == (1, 2) and row.iloc[0].tolist() == [4.0, 5.0]
    assert row.index[0] == dm.load("cart", load_index=True).index[2]
    loaded = dm.load("polar")
    assert isinstance(loaded.columns, pd.MultiIndex) and list(loaded.columns) == list(polar.columns)


def test_arena_data_without_rois_and_missing_scales(tmp_path):
    """Arena files without ROIs can be saved and loaded (also with load_also_rois=True), adjust_scale skips videos
    without a scale, and the ROI count is checked on the ROIs of the file, not on the empty ROIs of videos missing
    in it (all failed or looked at the wrong ROIs until 0.9.1)."""
    prun = make_project(number_of_rois=1)
    keys = sorted(prun.tables.keys())
    arenas = {k: np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]]) for k in keys}
    scales = {k: [0, 0, 400.0, 380.0] for k in keys}
    path = tmp_path / "arena.pkl"
    deepof.data._save_arena_data(str(path), arenas, None, scales, {k: (640, 480) for k in keys})
    assert prun.load_arena_data(str(path))[0] is None
    with pytest.warns(UserWarning, match="contains no ROIs"):
        rois, loaded_arenas, loaded_scales, _ = prun.load_arena_data(str(path), load_also_rois=True)
    assert rois is None and set(loaded_arenas) == set(keys)
    with pytest.raises(ValueError, match="arena_params and scales"):
        deepof.data._save_arena_data(str(path), None, None, scales)

    # Only the second video in the file, with 2 ROIs: the count warning comes from the file's ROIs, both cut to 1
    two_rois = {1: np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0]]), 2: np.array([[5.0, 5.0], [9.0, 5.0], [9.0, 9.0]])}
    with open(path, "wb") as f:
        pickle.dump({"roi_dicts": {keys[1]: two_rois}, "arena_params": {keys[1]: arenas[keys[1]]},
                     "scales": {keys[1]: list(scales[keys[1]])}, "video_resolution": {keys[1]: (640, 480)}}, f)
    with pytest.warns(UserWarning) as record:
        rois, part_arenas, part_scales, _ = prun.load_arena_data(str(path), load_also_rois=True)
    assert any("File contains 2 ROI(s)" in str(w.message) for w in record)
    assert list(rois[keys[1]]) == [1] and rois[keys[0]] == {1: []} and part_scales[keys[0]] is None
    new_scales, new_arenas, _ = prun.adjust_scale(part_arenas, part_scales, 760.0, rois)
    assert new_scales[keys[0]] is None and new_scales[keys[1]][-1] == 760.0 and len(new_arenas[keys[0]]) == 0


def test_get_graph_dataset_without_preprocessing():
    """get_graph_dataset(preprocess=False): node features per body part and the distances as weighted adjacency
    (IndexError until 0.9.1: the edge positions of the whole table were used on the edge columns only)."""
    prun = create_project(animal_ids=[""])
    out, meta, adj, tab_dict, _ = prun.get_graph_dataset(preprocess=False, include_angles=False, include_kinematics=False)
    key = sorted(out.keys())[0]
    nodes, weighted = deepof.utils.get_dt(out, key)
    n_nodes = adj.shape[0]
    assert nodes.shape == (100, n_nodes, 3) and weighted.shape == (100, n_nodes, n_nodes)
    names = sorted(prun._connectivity[""].nodes())  # node order of the adjacency matrix
    table = deepof.utils.get_dt(prun.get_distances(), key)
    for edge in meta["edge_columns"]:
        i, j = names.index(edge[0]), names.index(edge[1])
        assert np.allclose(weighted[:, i, j], table[edge].to_numpy(), equal_nan=True)
        assert np.allclose(weighted[:, j, i], table[edge].to_numpy(), equal_nan=True)


def test_subset_does_not_overwrite_the_project(tmp_path):
    """Everything that would save a subset in the folder of the full project raises an error, before anything changes."""
    project = create_project("test_multi_topview", animal_ids=["B", "W"])
    subset = project.subset_experiments(keys=["test2"])
    full = project._project_path, project._project_name
    saved = os.path.join(*full, "Coordinates", "deepof_coordinates.pkl")
    before = os.path.getmtime(saved) if os.path.exists(saved) else None
    conditions = tmp_path / "conditions.csv"
    conditions.write_text("experiment_id,CSDS\ntest2,A\n")
    old_conditions = subset._exp_conditions
    for action in (lambda: subset.save(), lambda: subset.save(timestamp=False), lambda: subset.load_exp_conditions(str(conditions)),
                   lambda: subset.load_start_markers(str(conditions)), lambda: subset.edit_arenas(),
                   lambda: subset.set_supervised_parameters({"climb_tol": 0.2}),
                   lambda: subset.subset_experiments().save()):
        with pytest.raises(RuntimeError, match="subset"):
            action()
    assert subset._exp_conditions is old_conditions
    assert set(subset.supervised_annotation().keys()) == {"test2"}  # works, but is only returned
    assert subset.get_supervised_parameters()
    assert (os.path.getmtime(saved) if os.path.exists(saved) else None) == before

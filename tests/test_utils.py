# @author lucasmiranda42
# encoding: utf-8
# module deepof

"""

Testing module for deepof.utils

"""

import math
import os
from itertools import combinations

import pytest

import networkx as nx
import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from hypothesis.extra.pandas import columns, data_frames, range_indexes
from scipy.spatial import distance
from shapely.geometry import Point, Polygon
from typing import Any, List, NewType, Tuple, Union



import deepof.data
import deepof.utils
import deepof.arena_utils
import deepof.conditions
from tests.test_objects.test_objects import (
    TEST_CONDITIONS, create_project, get_soft_counts, get_supervised_tables, make_project
)

# AUXILIARY FUNCTIONS #


def autocorr(x, t=1):
    """Computes autocorrelation of the given array with a lag of t"""
    return np.round(np.corrcoef(np.array([x[:-t], x[t:]]))[0, 1], 5)


# QUALITY CONTROL AND PREPROCESSING #


@settings(deadline=None)
@given(
    v=st.one_of(
        st.just("yes"),
        st.just("true"),
        st.just("t"),
        st.just("y"),
        st.just("1"),
        st.just("no"),
        st.just("false"),
        st.just("f"),
        st.just("n"),
        st.just("0"),
    )
)
def test_str2bool(v):
    assert isinstance(deepof.utils.str2bool(v), bool)


@settings(deadline=None)
@given(
    tab=data_frames(
        index=range_indexes(min_size=1),
        columns=columns(["X", "y"], dtype=float),
        rows=st.tuples(
            st.floats(
                min_value=0, max_value=1000, allow_nan=False, allow_infinity=False
            ),
            st.floats(
                min_value=0, max_value=1000, allow_nan=False, allow_infinity=False
            ),
        ),
    )
)
def test_bp2polar(tab):
    polar = deepof.utils.bp2polar(tab)
    assert np.allclose(polar["rho"], np.sqrt(tab["X"] ** 2 + tab["y"] ** 2))
    assert np.allclose(polar["phi"], np.arctan2(tab["y"], tab["X"]))


@settings(deadline=None)
@given(
    mult=st.integers(min_value=1, max_value=10),
    cartdf=data_frames(
        index=range_indexes(min_size=1),
        columns=columns(["X", "y"], dtype=float),
        rows=st.tuples(
            st.floats(
                min_value=0, max_value=1000, allow_nan=False, allow_infinity=False
            ),
            st.floats(
                min_value=0, max_value=1000, allow_nan=False, allow_infinity=False
            ),
        ),
    ),
)
def test_tab2polar(mult, cartdf):
    cart_df = pd.concat([cartdf] * mult, axis=0)
    idx = pd.MultiIndex.from_product(
        [list(cart_df.columns[: len(cart_df.columns) // 2]), ["X", "y"]],
        names=["bodyparts", "coords"],
    )
    cart_df.columns = idx

    assert cart_df.shape == deepof.utils.tab2polar(cart_df).shape


@settings(deadline=None)
@given(
    pair_array=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=1, max_value=1000),
            st.integers(min_value=4, max_value=4),
        ),
        elements=st.floats(min_value=-1000, max_value=1000, allow_nan=False),
    ),
)
def test_compute_dist(pair_array):
    assert np.allclose(
        deepof.utils.compute_dist(pair_array),
        pd.DataFrame(distance.cdist(pair_array[:, :2], pair_array[:, 2:]).diagonal())
    )


@settings(deadline=None)
@given(
    cordarray=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=1, max_value=100),
            st.integers(min_value=2, max_value=5).map(lambda x: 4 * x),
        ),
        elements=st.floats(
            min_value=-1000, max_value=1000, allow_nan=False, allow_infinity=False
        ),
    )
)
def test_bpart_distance(cordarray):
    cord_df = pd.DataFrame(cordarray)
    idx = pd.MultiIndex.from_product(
        [list(cord_df.columns[: len(cord_df.columns) // 2]), ["X", "y"]],
        names=["bodyparts", "coords"],
    )
    cord_df.columns = idx

    bpart = deepof.utils.bpart_distance(cord_df)

    assert bpart.shape[0] == cord_df.shape[0]
    assert bpart.shape[1] == len(list(combinations(range(cord_df.shape[1] // 2), 2)))


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    abc=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=3, max_value=3),
            st.integers(min_value=5, max_value=100),
            st.integers(min_value=2, max_value=2),
        ),
        elements=st.floats(
            min_value=1, max_value=10, allow_nan=False, allow_infinity=False
        ).map(lambda x: x + np.random.uniform(0, 10)),
    )
)
def test_angles(abc):
    a, b, c = abc

    angles = []
    for i, j, k in zip(a, b, c):
        cosv = np.dot(i - j, k - j) / (np.linalg.norm(i - j) * np.linalg.norm(k - j))
        angles.append(np.arccos(np.clip(cosv, -1.0, 1.0)))
    angles = np.array(angles)

    ang = deepof.utils.angle([a, b, c])
    s_ang = deepof.utils.signed_angle([a, b, c])
    ang_from_signed = np.arccos(np.clip(s_ang[:, 1], -1.0, 1.0))  # cos(theta) -> [0, pi]

    assert np.allclose(ang, angles)
    assert np.allclose(ang_from_signed, angles)


@settings(max_examples=10, deadline=None)
@given(
    p=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=2, max_value=5), st.integers(min_value=2, max_value=2)
        ),
        elements=st.floats(
            min_value=1, max_value=10, allow_nan=False, allow_infinity=False
        ),
    )
)
def test_rotate(p):
    assert np.allclose(deepof.utils.rotate_numba(p, 2 * np.pi), p)
    assert np.allclose(deepof.utils.rotate_numba(p, np.pi), -p)
    assert np.allclose(deepof.utils.rotate_numba(p, 0), p)
    assert np.allclose(deepof.utils.rotate(p, 2 * np.pi), p)
    assert np.allclose(deepof.utils.rotate(p, np.pi), -p)
    assert np.allclose(deepof.utils.rotate(p, 0), p)


@pytest.mark.parametrize("mouse_size_normalization", [False, True])
def test_scale_table_mouse_size_normalization(mouse_size_normalization):
    # Two mice of body length 1 and 2: without per-mouse size normalization, all coordinates share one scale (the
    # mean body length, 1.5), so distances between the mice are preserved up to that factor; speeds stay per mouse
    rng = np.random.default_rng(0)
    tab = {}
    for aid, size in (("B", 1.0), ("W", 2.0)):
        nose = rng.normal(0, 5, (50, 2))
        for bp, pos in (("Nose", nose), ("Tail_base", nose + [0, size])):
            tab[(f"{aid}_{bp}", "x")], tab[(f"{aid}_{bp}", "y")] = pos[:, 0], pos[:, 1]
            tab[f"{aid}_{bp}"] = np.abs(pos[:, 0])  # speed
    tab = pd.DataFrame(np.column_stack(list(tab.values())), columns=pd.Index(list(tab), tupleize_cols=False))
    out = deepof.utils.scale_table(tab, animal_ids=["B", "W"], standardize=False,
                                   mouse_size_normalization=mouse_size_normalization)
    for aid, size in (("B", 1.0), ("W", 2.0)):
        coords = [c for c in tab.columns if isinstance(c, tuple) and c[0].startswith(aid)]
        speeds = [c for c in tab.columns if isinstance(c, str) and c.startswith(aid)]
        assert np.allclose(out[coords], tab[coords] / (size if mouse_size_normalization else 1.5))
        assert np.allclose(out[speeds], tab[speeds] / size)


def test_scale_table_single_animal_body_length():
    # Single animal without id, body part names with "_": body length = Nose - Tail_base while moving (80 mm), not
    # the curled resting posture (40 mm) that dominates the frames; a frame's value does not depend on how much the
    # rest of the video rests; all distances are within the animal
    rows = []
    for n, length, speed in ((200, 80.0, 100.0), (400, 40.0, 0.0)):
        for _ in range(n):
            rows.append({("Nose", "x"): length, ("Nose", "y"): 0.0, ("Spine_1", "x"): 20.0, ("Spine_1", "y"): 0.0,
                         ("Center", "x"): 10.0, ("Center", "y"): 0.0, ("Tail_base", "x"): 0.0, ("Tail_base", "y"): 0.0,
                         "Nose": speed, "Spine_1": speed, "Center": speed, "Tail_base": speed,
                         ("Center", "Spine_1"): 10.0, ("Center", "Tail_base"): 10.0})
    tab = pd.DataFrame(rows)
    tab.columns = pd.Index(list(rows[0]), tupleize_cols=False)
    assert deepof.utils.table_body_lengths(tab, [""]) == {"": 80.0}
    # rows: only 50 moving frames left (< BODY_LENGTH_MIN_FRAMES), so all frames of rows count
    assert deepof.utils.table_body_lengths(tab, [""], rows=np.arange(len(tab)) >= 150) == {"": 40.0}
    out = deepof.utils.scale_table(tab, animal_ids=[""], standardize=False)
    assert np.allclose(out[("Nose", "x")].iloc[0], 1.0) and np.allclose(out["Center"].iloc[0], 100.0 / 80)
    assert np.allclose(out[("Center", "Spine_1")].iloc[0], np.log1p(10.0 / 80))
    longer = pd.concat([tab, tab.iloc[200:]], ignore_index=True)  # more rest
    assert np.allclose(deepof.utils.scale_table(longer, animal_ids=[""], standardize=False).iloc[:len(tab)], out)
    types = deepof.utils.infer_column_types(tab, [""])
    assert len(types["inner_dists"]) == 2 and not types["intra_dists"]
    # Body part names in another case (CalMS21: "nose", "tail_base", derived "Center"): the same length
    lower = tab.copy()
    lower.columns = pd.Index([(c[0].lower(), c[1]) if isinstance(c, tuple) and c[1] in ("x", "y") and c[0] != "Center"
                              else c for c in tab.columns], tupleize_cols=False)
    assert deepof.utils.table_body_lengths(lower, [""]) == {"": 80.0}


def test_body_length_backbone_visibility_and_cohort_fallback():
    """Body length requires full visible moving backbone, uses full video across time bins, and falls back to cohort median."""
    def _make_video(segments, with_mask=False):
        rows = []
        for n, length, speed, spine_nan, spine_masked in segments:
            for _ in range(n):
                r = {
                    ("Nose", "x"): length, ("Nose", "y"): 0.0,
                    ("Spine_1", "x"): np.nan if spine_nan else 20.0, ("Spine_1", "y"): 0.0,
                    ("Center", "x"): 10.0, ("Center", "y"): 0.0,
                    ("Tail_base", "x"): 0.0, ("Tail_base", "y"): 0.0,
                    "Nose": speed, "Spine_1": speed, "Center": speed, "Tail_base": speed,
                    ("Center", "Spine_1"): 10.0, ("Center", "Tail_base"): 10.0,
                }
                if with_mask:
                    for bp in ("Nose", "Spine_1", "Center", "Tail_base"):
                        r[(bp, "mask")] = 1.0 if (bp == "Spine_1" and spine_masked) else 0.0
                rows.append(r)
        df = pd.DataFrame(rows)
        df.columns = pd.Index(list(rows[0]), tupleize_cols=False)
        return df

    # 1. Occluded/NaN spine frames (even when moving with distorted Nose-Tail_base=140) are excluded
    tab_occ = _make_video([
        (150, 140.0, 100.0, True, False),   # Spine_1 NaN -> excluded
        (150, 80.0, 100.0, False, False),   # full backbone visible & moving -> kept
        (200, 45.0, 0.0, False, False),     # resting -> excluded
    ])
    bl, rel = deepof.utils.table_body_lengths(tab_occ, [""], return_reliable=True)
    assert bl == {"": 80.0} and rel == {"": True}

    # 2. Imputation-masked backbone frames (mask==1) are also excluded
    tab_masked = _make_video([
        (150, 140.0, 100.0, False, True),   # Spine_1 imputed -> excluded
        (150, 82.0, 100.0, False, False),   # visible & moving -> kept
    ], with_mask=True)
    bl, rel = deepof.utils.table_body_lengths(tab_masked, [""], return_reliable=True)
    assert bl == {"": 82.0} and rel == {"": True}

    # 3. Short time bin (only resting frames in bin) still uses full video for body length;
    #    entirely sleeping video falls back to the cohort median of reliable videos
    vid_active = _make_video([(200, 80.0, 100.0, False, False), (200, 45.0, 0.0, False, False)])
    vid_active2 = _make_video([(200, 84.0, 100.0, False, False), (200, 50.0, 0.0, False, False)])
    vid_sleeping = _make_video([(400, 45.0, 0.0, False, False)])  # 0 moving frames in entire video
    td = {"v1": vid_active, "v2": vid_active2, "v_sleep": vid_sleeping}
    # Bin covers ONLY the resting tail [200..399] of v1/v2 (like big_data's 1-minute bin)
    bin_info = {k: np.arange(200, 400) for k in td}
    _, _, _, body_lengths = deepof.utils._pp_pass1_collect_samples(
        td,
        keys_list=["v1", "v2", "v_sleep"],
        animal_ids=[""],
        bin_info=bin_info,
        samples_max=100,
        scale="standard",
        pretrained_scaler=None,
        filter_low_variance=False,
        dist_standardize="groupwise",
        speed_standardize="groupwise",
        coord_standardize="groupwise",
        log_distances=True,
    )
    assert body_lengths["v1"][""] == 80.0
    assert body_lengths["v2"][""] == 84.0
    assert body_lengths["v_sleep"][""] == 82.0  # cohort median of [80.0, 84.0], NOT curled 45.0!
    assert deepof.utils._stored_cohort_body_length(body_lengths, "") == 82.0


@settings(deadline=None)
@given(
    data=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=1, max_value=100),
            st.integers(min_value=3, max_value=100),
            st.integers(min_value=1, max_value=10).map(lambda x: 2 * x),
        ),
        elements=st.floats(
            min_value=1, max_value=10, allow_nan=False, allow_infinity=False
        ),
    ),
    mode_idx=st.integers(min_value=0, max_value=2),
)
def test_align_trajectories(data, mode_idx):
    mode = ["center", "all", "none"][mode_idx]
    aligned = deepof.utils.align_trajectories(data, mode)
    assert aligned.shape == data.shape
    if mode == "center":
        assert np.allclose(aligned[:, (data.shape[1] - 1) // 2, 0], 0)
    elif mode == "all":
        assert np.allclose(aligned[:, :, 0], 0)
    elif mode == "none":
        assert np.allclose(aligned, data)


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    a=arrays(dtype=bool, shape=st.tuples(st.integers(min_value=3, max_value=100))),
    lag=st.integers(min_value=1, max_value=10),
)
def test_smooth_boolean_array_and_binary_moving_median(a, lag):
    a[0] = True  # make sure we have at least one True
    smooth = deepof.utils.smooth_boolean_array(a)
    filtered = deepof.utils.binary_moving_median_numba(a, lag)

    def trans(x):
        """In situ function for computing boolean transitions"""
        return sum([i + 1 != i for i in range(x.shape[0] - 1)])

    # Binary median filtered arrays have always less or equal the number of 0-1 and 0-1 transitions
    assert trans(a) >= trans(smooth)
    assert trans(a) >= trans(filtered)


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    tab_numpy=arrays(dtype=bool, shape=st.tuples(st.integers(min_value=3, max_value=100))),
)
def test_count_events(tab_numpy):

    num_events=deepof.utils.count_events(tab_numpy)

    # Number of 1s in the table is always larger than or equal to the number of counted events
    assert(np.sum(tab_numpy) >= num_events)
    # Number of changes from 0 to 1 and 1 to 0 is always smaller or equal to the numebr of events
    assert len(np.where(np.diff(tab_numpy.astype(int))==1)[0]) <= num_events
    assert len(np.where(np.diff(tab_numpy.astype(int))==-1)[0]) <= num_events
    

@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    tab_numpy=arrays(dtype=bool, shape=st.tuples(st.integers(min_value=3, max_value=30),st.integers(min_value=3, max_value=100))),
    frame_rate=st.floats(min_value=1, max_value=100),
    delta_T=st.floats(min_value=0.0, max_value=100),
)
def test_extend_behaviors_numba(tab_numpy,frame_rate,delta_T):

    def _has_no_short_ones(matrix, N):
        """Counts consecutive ones and checks if the at least as long as N except for edge case (Borderline too complicated function for a test case)"""
        for row in range(0,matrix.shape[0]):
            # Count number of consecutive Ones
            c_row=matrix[row,:]
            c_row=np.concatenate(( [0], c_row, [0] ))
            idx = np.flatnonzero(c_row[1:] != c_row[:-1])
            len_ones=np.abs(idx[::2] - idx[1::2])
            #remove last segment, if it ended at 1 (nd hence was correctly cut off)
            if c_row[-2]==1:
                len_ones=len_ones[:-1]
            # Notify, if any segment was too short
            if (len_ones<N).any():
                return False
            
        return True

    tab_extended=deepof.utils.extend_behaviors_numba(tab_numpy,delta_T,frame_rate)
    extension=int(frame_rate*delta_T)

    # An extended table always has equal or more ones than their unextended equivalent
    assert(np.sum(tab_numpy)<=np.sum(tab_extended))
    # All original 1s still exist
    assert np.sum(tab_extended[tab_numpy])==np.sum(tab_numpy)
    # An extended table cannot have more ones than all ones in the original table including extension length
    assert(np.sum(tab_numpy)+np.sum(tab_numpy)*extension)>=np.sum(tab_extended)
    # Make sure that no section of 1s remain that are shorter than extension +1 except the end segemnts
    assert _has_no_short_ones(tab_extended, extension+1)


@settings(deadline=None)
@given(
    num_features=st.integers(min_value=1, max_value=10),
    exp_conditions=st.one_of(st.just({0:'Stressed'}),st.just({0:'Stressed',1:'VeryStressed'})),
    bins = st.lists(
        st.integers(min_value=0, max_value=99),
        min_size=10,
        max_size=100,
        unique=True
    ),
    animals_in_roi = st.one_of(st.just(["A"]),st.just(["A","B"])),
    delta_T=st.floats(min_value=0.0, max_value=100),
    frame_rate=st.floats(min_value=1, max_value=100),
    silence_diagonal=st.booleans(),
    aggregate=st.booleans(),
    normalize=st.booleans(),
    supervised=st.booleans(),
    diagonal_behavior_counting=st.one_of(st.just("Frames"),st.just("Time"),st.just("Events"),st.just("Transitions"))
)
def test_count_transitions(num_features, exp_conditions,bins,animals_in_roi,delta_T,frame_rate,silence_diagonal,aggregate,normalize,diagonal_behavior_counting, supervised):

    # Define a test embedding dictionary
    tab_dict = {i: np.random.choice(a=[False, True], size=(100, num_features), p=[0.5,0.5]) for i in range(len(exp_conditions))}

    # Transform to dataFrame
    if supervised:
        tab_dict = {key: pd.DataFrame(val, columns=[str(c) for c in range(0,tab_dict[key].shape[1])]) for key, val in tab_dict.items()} 

    # Create local_bin_info
    bin_info = {i: {} for i in range(len(exp_conditions))}
    for key in bin_info:
        local_bin_info = {"time": np.array(bins)}
        for k, animal_id in enumerate(animals_in_roi):
            local_bin_info[animal_id] = np.ones(len(bins)).astype(bool)
            if key==0:
                local_bin_info[animal_id] = np.zeros(len(bins)).astype(bool)
        bin_info[key]=local_bin_info

    transitions_dict, columns, combined_columns = deepof.utils.count_transitions(
        tab_dict=tab_dict,
        exp_conditions=exp_conditions,
        bin_info=bin_info,
        animals_in_roi=animals_in_roi,
        delta_T=delta_T,
        frame_rate=frame_rate,
        silence_diagonal=silence_diagonal,
        aggregate=aggregate,
        normalize=normalize,
        diagonal_behavior_counting=diagonal_behavior_counting
    )

    # Paired column combinations are the square of single columns
    assert len(columns)**2 == len(combined_columns)
    # Values are always larger than 0
    assert (transitions_dict[list(transitions_dict.keys())[0]]>=0).all()

    # Silencing the diagonal means all values on the diagonal are 0
    if silence_diagonal:
        assert (transitions_dict[list(transitions_dict.keys())[0]].diagonal()==0).all()
    # In aggregation mode, there is exactly one table for each experiment condition
    if aggregate:
        assert len(transitions_dict)==len(exp_conditions)
    # Normalization implies no values greater 1
    if normalize and not supervised:
        assert (transitions_dict[list(transitions_dict.keys())[0]]<=1).all()
    # In the supervised case we normalize based on the number of paired events,
    # respectively the upper bound becomes the column wise number of "Trues" -1
    # (there cannot be more transitions than events) excluding aggregate, as then 
    # keys no longer match (new group bound keys that summarize multiple tables into one)
    elif normalize and supervised and not aggregate:
        assert all([(transitions_dict[key].sum(axis=0)<=tab_dict[key].sum(axis=0)-1).all() for key in transitions_dict])


    # Diagonal behavior counting
    if diagonal_behavior_counting == "Frames":

        transitions_dict_transitions, columns, combined_columns = deepof.utils.count_transitions(
        tab_dict=tab_dict,
        exp_conditions=exp_conditions,
        bin_info=bin_info,
        animals_in_roi=animals_in_roi,
        delta_T=delta_T,
        frame_rate=frame_rate,
        silence_diagonal=silence_diagonal,
        aggregate=aggregate,
        normalize=normalize,
        diagonal_behavior_counting="Transitions"
        )

        transitions_dict_time, columns, combined_columns = deepof.utils.count_transitions(
        tab_dict=tab_dict,
        exp_conditions=exp_conditions,
        bin_info=bin_info,
        animals_in_roi=animals_in_roi,
        delta_T=delta_T,
        frame_rate=frame_rate,
        silence_diagonal=silence_diagonal,
        aggregate=aggregate,
        normalize=normalize,
        diagonal_behavior_counting="Time"
        )

        transitions_dict_events, columns, combined_columns = deepof.utils.count_transitions(
        tab_dict=tab_dict,
        exp_conditions=exp_conditions,
        bin_info=bin_info,
        animals_in_roi=animals_in_roi,
        delta_T=delta_T,
        frame_rate=frame_rate,
        silence_diagonal=silence_diagonal,
        aggregate=aggregate,
        normalize=normalize,
        diagonal_behavior_counting="Events"
        )

        # The number of Frames will be always greater or equal than any other of the diagonal counting options
        assert (transitions_dict[list(transitions_dict.keys())[0]].diagonal()>=transitions_dict_transitions[list(transitions_dict_transitions.keys())[0]].diagonal()).all()
        assert (transitions_dict[list(transitions_dict.keys())[0]].diagonal()>=transitions_dict_time[list(transitions_dict_time.keys())[0]].diagonal()).all()
        assert (transitions_dict[list(transitions_dict.keys())[0]].diagonal()>=transitions_dict_events[list(transitions_dict_events.keys())[0]].diagonal()).all()



@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    pos_in=st.lists(elements=st.integers(min_value=1, max_value=4), min_size=3, max_size=100),
    min_length=st.integers(min_value=3,max_value=100),
    get_both=st.booleans(),
)
def test_multi_step_paired_smoothing(pos_in,min_length,get_both):
    pos_in[0] = 1  # make sure we have at least one True

    if min_length > len(pos_in):
        min_length = len(pos_in)

    #construct non-overlapping oolean arrays from input integers
    a=np.zeros(len(pos_in)).astype(bool)
    b=np.zeros(len(pos_in)).astype(bool)
    c=np.zeros(len(pos_in)).astype(bool)
    f=np.array(pos_in)
    a[f==1]=True
    b[f==2]=True
    c[f==3]=True
    if not b.any()==True:
        b=None
    if not c.any()==True:
        c=None

    non_behavior=None
    if get_both:
        behavior, non_behavior = deepof.utils.multi_step_paired_smoothing(behavior_in=a, not_behavior=b, exclude=c, min_length=min_length, get_both=get_both)
    else:
        behavior = deepof.utils.multi_step_paired_smoothing(behavior_in=a, not_behavior=b, exclude=c, min_length=min_length, get_both=get_both)

    def trans(x):
        """In situ function for computing boolean transitions"""
        return sum([i + 1 != i for i in range(x.shape[0] - 1)])

    # make sure all arrays are smoothed
    assert trans(a) >= trans(behavior)
    if b is not None:
        assert trans(b) >= trans(behavior)
    if c is not None:
        assert trans(c) >= trans(behavior)

    # make sure behaviors and non_behaviors do not overlap
    if get_both:
        assert np.sum(non_behavior) + np.sum(behavior) <= len(pos_in)


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    array=arrays(dtype=bool, shape=st.tuples(st.integers(min_value=3, max_value=100))),
    min_length=st.integers(min_value=1, max_value=10),
    )
def test_filter_short_true_segments(array, min_length):
    
    filtered_a = deepof.utils.filter_short_true_segments(array, min_length)
    filtered_b = deepof.utils.filter_short_true_segments_numba(array, min_length)

    # Numba and non-numba version return identical results
    assert (filtered_a==filtered_b).all()
    # Arrays with removed short segments always have less or equal the number of "True" entries
    assert np.sum(filtered_a) <= np.sum(array)


@settings(deadline=None)
@given(
    window=st.data(),
)
def test_rolling_window(window):
    window_step = window.draw(st.integers(min_value=1, max_value=5))
    window_size = 5 * window_step

    a = np.random.uniform(-10, 10, size=(100, 4))

    rolled_a = deepof.utils.rolling_window(
        a, window_size, window_step
    )


    assert len(rolled_a.shape) == len(a.shape) + 1
    assert rolled_a.shape[1] == window_size


@settings(deadline=None)
@given(
    to_window=get_soft_counts(n_min=50,n_max=100),
    window=st.data(),
    shuffle=st.booleans(),
    aggregate=st.one_of(st.just(None),st.just('mean'),st.just('mid'),st.just('wta'),st.just('lta'))
)
def test_extract_windows(to_window,window,shuffle,aggregate):
    
    
    window_step = window.draw(st.integers(min_value=1, max_value=5))
    window_size = 5 * window_step
    to_window_dict={'key1':to_window,'key2':to_window}


    windowed, output_shape = deepof.utils.extract_windows(
        to_window_dict,
        window_size,
        window_step,
        save_as_paths=False,
        shuffle=shuffle,
        aggregate=aggregate  
    )
    
    # Check if aggregation correctly reduces dimensionality
    if aggregate is not None:
        assert windowed['key1'].shape[1]==1 and windowed['key2'].shape[1]==1 and output_shape[1]==1
    else:
        assert windowed['key1'].shape[1]==window_size and windowed['key2'].shape[1]==window_size and output_shape[1]==window_size
    # Check if dimensionality was increased by window dimension
    assert len(windowed['key1'].shape) == len(to_window.shape) + 1
    # Check if first dimensions has shrunk to correct size as derived from window and step sizes
    assert windowed['key1'].shape[0] == int((to_window.shape[0]-window_size)/window_step+1)


@settings(deadline=None)
@given(
    alpha=st.data(),
    series=arrays(
        dtype=float,
        shape=st.tuples(st.integers(min_value=300, max_value=1000)),
        elements=st.floats(
            min_value=1.0, max_value=1.0, allow_nan=False, allow_infinity=False
        ),
    ),
)
def test_smooth_mult_trajectory(alpha, series):
    alpha1 = alpha.draw(st.integers(min_value=3, max_value=6))
    alpha2 = alpha.draw(st.integers(min_value=alpha1 + 2, max_value=10))

    series *= +np.random.normal(0, 1, len(series))

    smoothed1 = deepof.utils.smooth_mult_trajectory(series, alpha1)
    smoothed2 = deepof.utils.smooth_mult_trajectory(series, alpha2)

    assert autocorr(smoothed1) >= autocorr(series)
    assert autocorr(smoothed2) >= autocorr(series)
    assert autocorr(smoothed2) >= autocorr(smoothed1)


@settings(deadline=None)
@given(mode=st.one_of(st.just("or")))
def test_remove_outliers(mode):

    prun = create_project(table_format=".csv", exp_conditions=TEST_CONDITIONS, iterative_imputation="full")

    coords = prun.get_coords()
    lkhood = prun.get_quality()
    coords_name = list(coords.keys())[0]

    high_std_sum=deepof.utils.full_outlier_mask(
                    coords[coords_name],
                    lkhood[coords_name],
                    likelihood_tolerance=0.9,
                    exclude="Center",
                    lag=5,
                    n_std=3,
                    mode=mode,
                    ).sum().sum()
    
    low_std_sum=deepof.utils.full_outlier_mask(
                    coords[coords_name],
                    lkhood[coords_name],
                    likelihood_tolerance=0.9,
                    exclude="Center",
                    lag=5,
                    n_std=1,
                    mode=mode,
                    ).sum().sum()

    assert (high_std_sum < low_std_sum)


def test_exp_cond_and_start_marker_loading(tmp_path):
    tmp_dir = str(tmp_path)

    # Create a project
    pr = make_project(arena="polygonal-autodetect")
    keys = list(pr.tables.keys())
    assert len(keys) > 0

    # Build minimal CSVs in a format that is robust to read_csv(index_col=0) or not
    exp_path = os.path.join(tmp_dir, "exp_conditions.csv")
    mk_path = os.path.join(tmp_dir, "start_markers.csv")

    exp_df = pd.DataFrame({"experiment_id": keys, "group": ["A"] * len(keys)})
    exp_df.to_csv(exp_path)

    start_time_1s = deepof.utils.seconds_to_time(1.0, cut_milliseconds=False)
    mk_df = pd.DataFrame({"experiment_id": keys, "start": [start_time_1s] * len(keys)}, index=keys)
    mk_df.to_csv(mk_path)

    # Explicitly call Project loaders (covers Project.load_exp_conditions/load_start_markers)
    pr.load_exp_conditions(exp_path)
    pr.load_start_markers(mk_path)

    # Create in test mode
    coords = pr.create(force=True, test=True)

    # Check exp_conditions loaded and keys match
    assert set(coords.get_table_keys()) == set(coords.get_exp_conditions.keys())
    assert coords.get_condition_values("group") == ["A"]

    # Check start markers loaded and converted to frames correctly
    fps = coords._frame_rate
    expected_frame = int(np.round(1.0 * fps))
    starts = coords.get_start_marker_values("start", return_frames=True)
    for k in keys:
        assert starts[k] == expected_frame

    # Cover Coordinates.load_exp_conditions/load_start_markers too (reload with new values)
    exp_path2 = os.path.join(tmp_dir, "exp_conditions_2.csv")
    mk_path2 = os.path.join(tmp_dir, "start_markers_2.csv")

    exp_df2 = pd.DataFrame({"experiment_id": keys, "group": ["B"] * len(keys)})
    exp_df2.to_csv(exp_path2)

    start_time_2s = deepof.utils.seconds_to_time(2.0, cut_milliseconds=False)
    mk_df2 = pd.DataFrame({"experiment_id": keys, "start": [start_time_2s] * len(keys)}, index=keys)
    mk_df2.to_csv(mk_path2)

    coords.load_exp_conditions(exp_path2)
    coords.load_start_markers(mk_path2)

    assert coords.get_condition_values("group") == ["B"]
    expected_frame2 = int(np.round(2.0 * fps))
    starts2 = coords.get_start_marker_values("start", return_frames=True)
    for k in keys:
        assert starts2[k] == expected_frame2

    start_times=coords.get_start_times(start_marker="start")
    for k in keys:
        assert int(np.round(deepof.utils.time_to_seconds(start_times[k])*fps)) == expected_frame2



def test_animal_level_exp_conditions(tmp_path):
    path = os.path.join(tmp_path, "animal_conditions.csv")
    pd.DataFrame({
        "experiment_id": ["vid1", "vid1", "vid2", "vid2"],
        "animal_id": ["B", "W", "B", "W"],
        "treatment": ["stressed", "control", "control", "control"],
        "genotype": ["WT", "WT", "KO", "KO"],
    }).to_csv(path)

    exp_conditions, animal_conditions = deepof.utils.load_exp_conditions(
        path, animal_ids=["B", "W"], return_animal_conditions=True
    )
    assert animal_conditions["vid1"].loc["B", "treatment"] == "stressed"
    # Video-level conditions: shared value, or the sorted composition for mixed videos
    assert exp_conditions["vid1"]["treatment"].iloc[0] == "control+stressed"
    assert exp_conditions["vid2"]["treatment"].iloc[0] == "control"
    assert exp_conditions["vid1"]["genotype"].iloc[0] == "WT"
    # Default return stays video-level only
    assert deepof.utils.load_exp_conditions(path).keys() == exp_conditions.keys()

    # Missing animals and the reserved separator are rejected
    with pytest.raises(ValueError, match="do not match the project animals"):
        deepof.utils.load_exp_conditions(path, animal_ids=["B", "W", "R"])
    pd.DataFrame({"experiment_id": ["vid1"], "animal_id": ["B"], "treatment": ["a+b"]}).to_csv(path)
    with pytest.raises(ValueError, match="cannot contain"):
        deepof.utils.load_exp_conditions(path)

    # Video-level files have no animal-level conditions
    pd.DataFrame({"experiment_id": ["vid1"], "treatment": ["control"]}).to_csv(path)
    _, animal_conditions = deepof.utils.load_exp_conditions(path, return_animal_conditions=True)
    assert animal_conditions is None


def test_animal_level_condition_resolution():
    import deepof.conditions
    import deepof.visuals_utils

    # Two videos, the stressed mouse is B in vid1 and W in vid2
    animal_conditions = {
        "vid1": pd.DataFrame({"treatment": ["stressed", "control"]}, index=["B", "W"]),
        "vid2": pd.DataFrame({"treatment": ["control", "stressed"]}, index=["B", "W"]),
    }
    columns = ["B_climb", "W_climb", "B_W_following", "W_B_following", "B_W_nose2nose"]
    values = {"vid1": [1.0, 2.0, 3.0, 4.0, 5.0], "vid2": [6.0, 7.0, 8.0, 9.0, 10.0]}
    long_df = pd.DataFrame(
        [(k, c, v) for k in values for c, v in zip(columns, values[k])],
        columns=["exp_id", "cluster", "time on cluster"],
    )

    def resolve(policy):
        out = deepof.conditions.attach_animal_conditions(long_df, animal_conditions, "treatment", ["B", "W"], policy)
        return {(r.exp_id, r.cluster, r._3): r._4 for r in out.itertuples()}

    res = resolve("composition")
    # Individual behaviors: the animal's own condition, pooled across identities
    assert res[("vid1", "climb", "stressed")] == 1.0 and res[("vid2", "climb", "stressed")] == 7.0
    # Directed behaviors: the actor's condition
    assert res[("vid1", "following", "stressed")] == 3.0 and res[("vid1", "following", "control")] == 4.0
    # Undirected behaviors: the pair's composition by default
    assert res[("vid1", "nose2nose", "control+stressed")] == 5.0
    both = resolve("both")
    assert both[("vid1", "nose2nose", "stressed")] == both[("vid1", "nose2nose", "control")] == 5.0
    assert not any(k[1] == "nose2nose" for k in resolve("exclude_mixed"))
    assert deepof.conditions.split_behavior_column("B_W_nose2nose", ["B", "W"]) == (("B", "W"), "nose2nose")
    # Pooled behavior names select the matching columns of all animals
    assert deepof.conditions.expand_behaviors(["climb", "B_W_following"], columns, ["B", "W"]) == ["B_climb", "W_climb", "B_W_following"]
    assert deepof.conditions.animals_with_condition(animal_conditions, "treatment", "stressed") == {"vid1": ["B"], "vid2": ["W"]}
    # Pooled columns stack the selected animals' data, prefixed ones keep only their own animal's rows
    table = pd.DataFrame({"B_Center": [1.0, 2.0], "W_Center": [3.0, 4.0]})
    stacked = deepof.conditions.select_animal_rows(table, ["Center", "B_Center"], ["B", "W"], ["B", "W"])
    assert stacked["Center"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert stacked["B_Center"].tolist()[:2] == [1.0, 2.0] and stacked["B_Center"].isna().tolist()[2:] == [True, True]

    # Both conditions come from the same videos -> paired design, tested with Wilcoxon
    enrichment = deepof.conditions.attach_animal_conditions(long_df, animal_conditions, "treatment", ["B", "W"])
    assert deepof.conditions.comparison_design(enrichment[enrichment.cluster == "climb"], "stressed", "control") == "paired"
    pairs, pvalues = deepof.visuals_utils._animal_level_condition_tests(enrichment, "Mann-Whitney", ["climb", "nose2nose"])
    assert pairs == [(("climb", "control"), ("climb", "stressed"))] and len(pvalues) == 1

    # Groups sharing only some videos fit neither test and are skipped with a warning
    mixed = pd.DataFrame({
        "exp_id": ["v1", "v1", "v2", "v3"], "cluster": ["climb"] * 4,
        "exp condition": ["a", "b", "a", "b"], "time on cluster": [1.0, 2.0, 3.0, 4.0],
    })
    with pytest.warns(UserWarning, match="No statistics"):
        pairs, _ = deepof.visuals_utils._animal_level_condition_tests(mixed, "Mann-Whitney", ["climb"])
    assert pairs == []


def test_video_conditions_from_animal_conditions():
    import deepof.conditions

    animal_conditions = {
        "vid1": pd.DataFrame({"treatment": ["stressed", "control"]}, index=["B", "W"]),
        "vid2": pd.DataFrame({"treatment": ["control", "control"]}, index=["B", "W"]),
    }
    exp_conditions = deepof.conditions.derive_video_conditions(animal_conditions)

    def resolve(source, animal_level=True):
        return deepof.conditions.video_conditions(
            exp_conditions, "treatment", animal_conditions if animal_level else None, source
        )

    assert resolve("composition") == {"vid1": "control+stressed", "vid2": "control"}
    assert resolve("exclude_mixed") == {"vid2": "control"}
    assert resolve("B") == {"vid1": "stressed", "vid2": "control"}
    # Without animal-level conditions, "exclude_mixed" changes nothing and animal ids are an error
    assert resolve("exclude_mixed", animal_level=False) == resolve("composition")
    with pytest.raises(ValueError, match="needs animal-level conditions"):
        resolve("B", animal_level=False)
    with pytest.raises(ValueError, match="is not an animal"):
        resolve("R")
    with pytest.raises(ValueError, match="leaves no videos"):
        deepof.conditions.video_conditions(exp_conditions, "treatment", animal_conditions, "exclude_mixed", keys=["vid1"])


def test_animal_level_kovarova_rows_and_stats():
    import deepof.conditions
    import deepof.visuals_utils

    # Summary with one row per video: animals B and W, one individual, one directed and one undirected behavior
    summary = pd.DataFrame({
        "bin_number": [0, 0], "experiment_id": ["vid1", "vid2"], "treatment": ["control+stressed"] * 2,
        "B_W_nose2nose": [0.1, 0.2], "B_W_following": [0.3, 0.4], "W_B_following": [0.5, 0.6],
        "B_climb": [0.7, 0.8], "W_climb": [0.9, 1.0],
    })
    animal_conditions = {
        "vid1": pd.DataFrame({"treatment": ["stressed", "control"]}, index=["B", "W"]),
        "vid2": pd.DataFrame({"treatment": ["control", "stressed"]}, index=["B", "W"]),
    }
    rows = deepof.conditions.summary_to_animal_rows(summary, animal_conditions, "treatment", ["B", "W"]).set_index("experiment_id")
    assert list(rows.index) == ["vid1_B", "vid2_B", "vid1_W", "vid2_W"]
    assert rows.loc["vid1_W", "treatment"] == "control" and rows.loc["vid1_W", "video_id"] == "vid1"
    # own individual behavior, directed behavior as actor, undirected behavior shared
    assert rows.loc["vid1_W", "climb"] == 0.9 and rows.loc["vid1_W", "following"] == 0.5 and rows.loc["vid1_W", "nose2nose"] == 0.1

    # Cluster assignments per animal row: stressed animals mostly in cluster 0
    def rows_for(design_conditions):
        records = []
        for v, conds in enumerate(design_conditions):
            for a, cond in enumerate(conds):
                clusters = [0, 0, 0, 1] if cond == "stressed" else [1, 1, 1, 0]
                records += [{"experiment_id": f"v{v}_{a}", "video_id": f"v{v}", "treatment": cond, "Cluster": c} for c in clusters]
        return pd.DataFrame(records)

    paired = rows_for([["stressed", "control"]] * 6)
    p_paired = deepof.visuals_utils.cluster_enrichment_stats_animal_level(paired, "treatment")
    assert set(p_paired) == {0, 1} and all(0 < p <= 1 for p in p_paired.values())
    three = rows_for([["stressed", "control", "sham"]] * 6)  # paired, three conditions -> Friedman
    assert set(deepof.visuals_utils.cluster_enrichment_stats_animal_level(three, "treatment")) == {0, 1}
    independent = rows_for([["stressed", "stressed"]] * 3 + [["control", "control"]] * 3)  # Kruskal-Wallis
    assert set(deepof.visuals_utils.cluster_enrichment_stats_animal_level(independent, "treatment")) == {0, 1}
    mixed = rows_for([["stressed", "control"], ["stressed", "stressed"], ["control", "control"]])
    with pytest.warns(UserWarning, match="No cluster statistics"):
        assert deepof.visuals_utils.cluster_enrichment_stats_animal_level(mixed, "treatment") == {}


@settings(deadline=None, max_examples=10)
@given(
    detection_mode=st.one_of(
        st.just("polygonal-autodetect"), st.just("circular-autodetect")
    ),
    video_key=st.one_of(
        st.just("test"), st.just("test2")
    ),
)
def test_recognize_arena_and_subfunctions(detection_mode,video_key):

    if detection_mode=="circular-autodetect":
        arena_type="test_single_topview"
    else:
        arena_type="test_square_arena_topview"

    path = os.path.join(".", "tests", "test_examples", arena_type, "Videos")

    prun = make_project(arena_type, arena=detection_mode, exp_conditions=TEST_CONDITIONS, iterative_imputation="partial")
    #get pre-defined arenas with test-setting
    coords = prun.create(force=True, test=True)

    #actually detect arenas 
    arena_parameters, h, w = deepof.arena_utils.automatically_recognize_arena(
        videos=coords.get_videos(),
        vid_key=video_key,
        path=path,
        segmentation_model=deepof.utils.load_precompiled_model(
            None,
            download_path="https://datashare.mpcdf.mpg.de/s/GccLGXXZmw34f8o/download",
            model_path=os.path.join("trained_models", "arena_segmentation","sam_vit_h_4b8939.pth"),
            model_name="Arena segmentation model"
            ),
        arena_type=detection_mode,
    )
    #adjust scaling
    scaling_ratio = coords._scales[video_key][3]/coords._scales[video_key][2]
    if "circular" in detection_mode:
        arena_parameters=deepof.arena_utils.extract_corners_from_arena(arena_parameters)
    arena_parameters=np.array(arena_parameters)*scaling_ratio
    
    #check if height and width of detected arenas are identical to expected arenas within 10% tolarance
    tolerance=0.1
    assert prun.video_resolution[video_key][0]<(h*(1+tolerance))
    assert prun.video_resolution[video_key][0]>(h*(1-tolerance))
    assert prun.video_resolution[video_key][1]<(w*(1+tolerance))
    assert prun.video_resolution[video_key][1]>(w*(1-tolerance))


    if detection_mode=="circular-autodetect":

        # Legacy compatibility
        if isinstance(coords._arena_params[video_key], Tuple):
            expected_arena_parameters=deepof.arena_utils.extract_corners_from_arena(coords._arena_params[video_key])
        else:
            expected_arena_parameters=coords._arena_params[video_key]
        #check if the detected circular areas are sufficiently similar
        for i in range(expected_arena_parameters.shape[0]):
            assert np.linalg.norm(
                np.array(expected_arena_parameters[i]) - np.array(arena_parameters[i])
                ) < 2

        pass
    else:
        #roughly checks if the ideal corner points are somewhat close to the detected edges
        dist_min=np.inf
        predefined_arena=coords._arena_params[video_key]
        detected_arena =np.array(arena_parameters)
        for point in predefined_arena:
            for k in range(len(detected_arena)):
                dist=np.linalg.norm(point-detected_arena[k,:])
                if dist<dist_min:
                    dist_min=dist
            assert dist_min<25

@settings(deadline=None, max_examples=30)
@given(
    center=st.tuples(st.floats(0, 1000), st.floats(0, 1000)),
    radii=st.tuples(st.floats(20, 300), st.floats(20, 300)),
    angle=st.floats(0, 180),
    ratio=st.floats(0.1, 0.9),
)
def test_arena_corners_and_inner_polygon(center, radii, angle, ratio):
    # An ellipse becomes points on the ellipse, polygons pass through; the inner polygon lies inside the outer one
    # with the requested share of its area, the ring variant is the outer boundary followed by the inner one
    arena_utils = deepof.arena_utils
    corners = arena_utils.extract_corners_from_arena((center, radii, angle), num_points=50)
    a = np.deg2rad(angle)
    rel = corners - np.array(center)
    x, y = rel[:, 0] * np.cos(a) + rel[:, 1] * np.sin(a), -rel[:, 0] * np.sin(a) + rel[:, 1] * np.cos(a)
    assert corners.shape == (50, 2) and np.allclose((x / radii[0]) ** 2 + (y / radii[1]) ** 2, 1)
    assert arena_utils.extract_corners_from_arena(corners) is corners
    assert np.array_equal(arena_utils.extract_corners_from_arena(corners.tolist()), corners)
    for wrong in (np.zeros((3, 3)), ((1, 2), 3, 0), "arena"):
        with pytest.raises(TypeError):
            arena_utils.extract_corners_from_arena(wrong)
    assert np.isclose(arena_utils.get_first_length(corners, 2, 2), 2 * math.dist(corners[0], corners[1]))

    outer = Polygon(corners)
    inner = arena_utils.create_inner_polygon(corners, ratio)
    assert outer.buffer(1e-6).contains(Polygon(inner)) and abs(Polygon(inner).area / outer.area - ratio) < 0.02
    ring = arena_utils.create_inner_polygon(corners, ratio, return_inner=False)
    boundary = np.array(outer.exterior.coords[:-1])
    assert np.array_equal(ring[:len(boundary)], boundary) and len(ring) == len(boundary) + len(inner) + 2
    assert arena_utils.create_inner_polygon(corners, 0.0).size == 0
    assert arena_utils.create_inner_polygon(corners, 0.0, return_inner=False) is corners


@given(
    points=arrays(np.int64, st.tuples(st.integers(3, 20), st.just(2)), elements=st.integers(0, 2000)),
    pixel_len=st.integers(100, 2000),
    mm_len=st.floats(100, 1000),
)
def test_arena_scale_conversions(points, pixel_len, mm_len):
    # pixel -> mm -> pixel gives the original pixels; ellipses come back as polygons, empty arenas / ROIs stay empty
    arena_utils = deepof.arena_utils
    scales = {key: (0, 0, pixel_len, mm_len) for key in ("a", "b", "c")}
    arenas = {"a": points, "b": ((100.0, 120.0), (50.0, 40.0), 30.0), "c": []}
    in_mm = arena_utils._scale_arenas_to_mm(arenas, scales)
    assert np.allclose(in_mm["a"], points * mm_len / pixel_len) and in_mm["c"] == []
    back = arena_utils._scale_arenas_to_pixel(in_mm, scales)
    assert np.array_equal(back["a"], points) and back["b"].shape == (100, 2) and back["c"] == []
    rois = {"a": {1: points, 2: points[:3]}, "b": {1: []}}
    rois_back = arena_utils._scale_rois_to_pixel(arena_utils._scale_rois_to_mm(rois, scales), scales)
    assert np.array_equal(rois_back["a"][1], points) and np.array_equal(rois_back["a"][2], points[:3])
    assert rois_back["b"] == {1: []}
    with pytest.raises(ValueError):
        arena_utils._scale_arenas_to_mm({"a": "polygon"}, scales)
    with pytest.raises(ValueError):
        arena_utils._scale_arenas_to_pixel({"a": [1, 2]}, scales)

@settings(deadline=None, max_examples=3)
@given(
    detection_mode=st.one_of(
        st.just("polygonal-autodetect"), st.just("circular-autodetect")
    ),
)
def test_detection_modes(detection_mode):

    if detection_mode=="circular-autodetect":
        arena_type="test_single_topview"
    else:
        arena_type="test_square_arena_topview"

    path = os.path.join(".", "tests", "test_examples", arena_type, "Videos")

    prun = make_project(arena_type, arena=detection_mode, exp_conditions=TEST_CONDITIONS, iterative_imputation="partial")
    #get arenas with actual detection
    coords = prun.create(force=True, test="detect_arena")

    #check if height and width of detected arenas are identical to expected arenas within 10% tolarance
    assert len(coords._arena_params)==2
    assert isinstance(coords._arena_params['test'], np.ndarray)
    assert isinstance(coords._arena_params['test2'], np.ndarray)
    assert (coords._video_resolution['test'][0]<coords._video_resolution['test'][1])
    assert (coords._video_resolution['test2'][0]<coords._video_resolution['test2'][1])
    assert (len(coords._scales['test'])==4)
    assert (len(coords._scales['test2'])==4)


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    dframe=data_frames(
        index=range_indexes(min_size=50),
        columns=columns(["X1", "y1", "X2", "y2"], dtype=float),
        rows=st.tuples(
            st.floats(min_value=1, max_value=10),
            st.floats(min_value=1, max_value=10),
            st.floats(min_value=1, max_value=10),
            st.floats(min_value=1, max_value=10),
        ),
    ),
    sampler=st.data(),
)
def test_rolling_speed(dframe, sampler):

    dframe *= np.random.uniform(0, 1, dframe.shape)

    order1 = sampler.draw(st.integers(min_value=1, max_value=3))
    order2 = sampler.draw(st.integers(min_value=order1, max_value=3))

    idx = pd.MultiIndex.from_product(
        [["bpart1", "bpart2"], ["X", "y"]], names=["bodyparts", "coords"]
    )
    dframe.columns = idx

    speeds1 = deepof.utils.rolling_speed(dframe, 10, 5, 10, order1)
    speeds2 = deepof.utils.rolling_speed(dframe, 10, 5, 10, order2)

    assert speeds1.shape[0] == dframe.shape[0]
    assert speeds1.shape[1] == dframe.shape[1] // 2
    assert np.all(np.std(speeds1) >= np.std(speeds2))


@given(
        soft_counts=get_soft_counts(),
        supervised_tables=get_supervised_tables(),
        n_behaviors=st.integers(min_value=1, max_value=10),
        supervised_export=st.booleans(),
        )
def test_get_behavior_mask_and_confidence(soft_counts, supervised_tables, n_behaviors, supervised_export):

    if supervised_export:
        behaviors=supervised_tables.columns[0:np.min([len(supervised_tables.columns),n_behaviors])]
        input_tab=supervised_tables
        mask, confidence = deepof.utils.get_behavior_mask_and_confidence(input_tab, behaviors, supervised_export)
    else:
        behaviors=['col_'+str(k) for k in range(0,np.min([soft_counts.shape[1],n_behaviors]))]  
        cols = [f"col_{i}" for i in range(soft_counts.shape[1])]  # unique column names
        input_tab=pd.DataFrame(soft_counts,columns=cols)

        mask, confidence = deepof.utils.get_behavior_mask_and_confidence(input_tab, behaviors, supervised_export)

    # Check that elements from the first column are included in the mask, if they happen to be true maximums of their rows
    if input_tab.shape[1]>1:
        first_col_is_max=input_tab.iloc[:,0]>input_tab.iloc[:,1:].max(axis=1)
        assert all(mask['col_0'][first_col_is_max]==True)

    # Check basic properties like matching shapes and such
    assert mask.shape[1]==len(behaviors) and confidence.shape[1]==len(behaviors)
    assert mask.shape == confidence.shape
    assert np.all(np.isin(mask, [0, 1]))


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    x=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=10, max_value=1000),
            st.integers(min_value=10, max_value=1000),
        ),
        elements=st.floats(min_value=1.0, max_value=1.0),
    ).map(lambda x: x * np.random.uniform(0, 2, x.shape)),
    n_components=st.integers(min_value=1, max_value=10),
    cv_type=st.integers(min_value=0, max_value=3),
)
def test_gmm_compute(x, n_components, cv_type):
    cv_type = ["spherical", "tied", "diag", "full"][cv_type]
    assert len(deepof.utils.gmm_compute(x, n_components, cv_type)) == 2


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    x=arrays(
        dtype=float,
        shape=st.tuples(
            st.integers(min_value=10, max_value=100),
            st.integers(min_value=10, max_value=100),
        ),
        elements=st.floats(min_value=1.0, max_value=1.0),
    ).map(lambda x: x * np.random.uniform(0, 2, x.shape)),
    sampler=st.data(),
)
def test_gmm_model_selection(x, sampler):
    n_component_range = range(1, sampler.draw(st.integers(min_value=2, max_value=5)))
    part_size = sampler.draw(
        st.integers(min_value=x.shape[0] // 2, max_value=x.shape[0] * 2)
    )
    assert (
        len(
            deepof.utils.gmm_model_selection(
                pd.DataFrame(x), n_component_range, part_size, n_runs=1
            )
        )
        == 3
    )


@settings(deadline=None)
@given(sampler=st.data(), autocorrelation=st.booleans(), return_graph=st.booleans())
def test_cluster_transition_matrix(sampler, autocorrelation, return_graph):

    nclusts = sampler.draw(st.integers(min_value=1, max_value=10))
    cluster_sequence = sampler.draw(
        arrays(
            dtype=int,
            shape=st.tuples(st.integers(min_value=10, max_value=1000)),
            elements=st.integers(min_value=1, max_value=nclusts),
        ).filter(lambda x: len(set(x)) != 1)
    )

    trans = deepof.utils.cluster_transition_matrix(
        cluster_sequence, nclusts, autocorrelation, return_graph
    )

    if autocorrelation:
        assert len(trans) == 2

        if return_graph:
            assert isinstance(trans[0], nx.Graph)
        else:
            assert isinstance(trans[0], np.ndarray)

        assert isinstance(trans[1], np.ndarray)

    else:
        if return_graph:
            assert isinstance(trans, nx.Graph)
        else:
            assert isinstance(trans, np.ndarray)

# list of valid polygons as ill-defined polygons (e.g. lines) can lead to deviations
polygons = [
    [[0, 0], [1, 0], [1, 1], [0, 1]],  # Square
    [[0, 0], [2, 0], [1, 2], [0, 0]],  # Triangle
    [[-4, 0], [2, 0], [2, 2], [-4, 2], [-4, 0]],  # Rectangle
    [[1, 1], [3, 1], [4, 3], [2, 4], [1, 3], [1, 1]],  # Complex polygon
    [[0, 0], [6, 0], [6, 4], [4, 4], [4, 2], [2, 2], [2, 4], [0, 4], [0, 0]],  # U-shape
    [
        [0, 0],
        [6, 0],
        [6, 6],
        [0, 6],
        [0, 3],
        [2, 3],
        [2, 4],
        [4, 4],
        [4, 2],
        [2, 2],
        [2, 3],
        [0, 3],
        [0, 0],
    ],  # ring polygon
]


@settings(max_examples=100, deadline=None)
@given(
    points=st.lists(
        st.lists(
            st.floats(min_value=-100, max_value=100, width=32), min_size=2, max_size=2
        ),
        min_size=1,
        max_size=100,
    ),
    polygons=st.sampled_from(polygons),
)
def test_point_in_polygon(points, polygons):

    # Points on the boundary are excluded: shapely counts them as outside, the ray casting decides arbitrarily
    boundary = Polygon(polygons).boundary
    points = np.array([p for p in points if boundary.distance(Point(p)) > 1e-9]).reshape(-1, 2)
    polygons = np.array(polygons)
    assert all(
        deepof.utils.point_in_polygon_numba(points, polygons)
        == deepof.utils.point_in_polygon(points, Polygon(polygons))
    )


@settings(deadline=None, max_examples=25)
@given(
    poly_idx=st.integers(0, 2),
    rand_pts=st.lists(
        st.tuples(
            st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
            st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
        ),
        min_size=1,
        max_size=50,
    ),
    x0=st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
    y0=st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
    w=st.floats(0.0010000000474974513, 20, allow_nan=False, allow_infinity=False, width=32),
    h=st.floats(0.0010000000474974513, 20, allow_nan=False, allow_infinity=False, width=32),
)
def test_get_point_polygon_distance(poly_idx, rand_pts, x0, y0, w, h):
    # --- 3 fixed polygons + fixed points with known distances to verify ---
    cases = [
        # unit square
        (
            np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            np.array([[0.5, 0.5], [2.0, 0.5], [0.0, 0.0], [0.2, 1.0]]),
            np.array([0.5, 1.0, 0.0, 0.0]),
        ),
        # right triangle
        (
            np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]),
            np.array([[0.5, 0.5], [1.0, 1.0], [3.0, 0.0]]),
            np.array([0.5, 0.0, 1.0]),
        ),
        # diamond (rotated square)
        (
            np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]]),
            np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.5, 0.5]]),
            np.array([1.0 / np.sqrt(2.0), 1.0, 0.0, 0.0]),
        ),
    ]

    for poly_xy, pts, expected in cases:
        d_shapely = deepof.utils.get_point_polygon_distance(pts, poly_xy)
        d_numba = deepof.utils.get_point_polygon_distance_numba(pts, poly_xy)

        # Make sure that distances are as expected for specific point/polygon combinations
        assert np.allclose(d_numba, d_shapely, rtol=1e-9, atol=1e-9)
        assert np.allclose(d_shapely, expected, rtol=0.0, atol=1e-9)

    pts = np.asarray(rand_pts, dtype=np.float64)  # (N,2)
    poly_rand = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], dtype=np.float64)

    d_shapely = deepof.utils.get_point_polygon_distance(pts, poly_rand)
    d_numba = deepof.utils.get_point_polygon_distance_numba(pts, poly_rand)
    
    # Make sure that both versions of the point polygon distance functions return similar results
    assert np.allclose(d_numba, d_shapely, rtol=1e-9, atol=1e-9)


@settings(deadline=None, max_examples=25)
@given(
    mouse_pts=st.lists(
        st.lists(
            st.tuples(
                st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
                st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
            ),
            min_size=3,
            max_size=3,
        ),
        min_size=1,
        max_size=50,
    ),
    fov_angle_deg=st.floats(0.0010000000474974513, 179.99899291992188, allow_nan=False, allow_infinity=False, width=32),
    x0=st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
    y0=st.floats(-50, 50, allow_nan=False, allow_infinity=False, width=32),
    w=st.floats(0.0010000000474974513, 20, allow_nan=False, allow_infinity=False, width=32),
    h=st.floats(0.0010000000474974513, 20, allow_nan=False, allow_infinity=False, width=32),
    bit_precision=st.one_of(st.just(np.float32),st.just(np.float64))
)
def test_in_field_of_view(mouse_pts, fov_angle_deg, x0, y0, w, h, bit_precision):
    
    # Fixed ROIs
    roi_front = np.array([[-1.0, 4.0], [1.0, 4.0], [1.0, 6.0], [-1.0, 6.0]], dtype=float)
    roi_back = np.array([[-1.0, -6.0], [1.0, -6.0], [1.0, -4.0], [-1.0, -4.0]], dtype=float)
    roi_diag = np.array([[9.9, 9.9], [10.1, 9.9], [10.1, 10.1], [9.9, 10.1]], dtype=float)  # ~45deg from +y
    roi_far = np.array([[9.9, 9809.9], [10.1, 9809.9], [10.1, 10010.1], [9.9, 10010.1]], dtype=float)

    # Fixed mouse head position examples
    mouse_up = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=float)    # faces +y
    mouse_dn = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]], dtype=float)   # faces -y
    mouse_bad = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=float)     # degenerate ears

    # Test special cases
    small = deepof.utils.in_field_of_view(mouse_up, 60.0, roi_diag, plot=False)[0]
    large = deepof.utils.in_field_of_view(mouse_up, 120.0, roi_diag, plot=False)[0]
    far = deepof.utils.in_field_of_view(mouse_up, 60.0, roi_far, plot=False)[0]
    updown = deepof.utils.in_field_of_view(mouse_up, 60.0, roi_back, plot=False)[0]
    downdown = deepof.utils.in_field_of_view(mouse_dn, 60.0, roi_back, plot=False)[0]
    
    # Mouse sees diagonal ROI up close only with wide angle, far away also with small angle
    assert small == 0.0 and large == 1.0 and far == 1.0 and updown == 0.0 and downdown == 1.0

    
    bad_py = deepof.utils.in_field_of_view(mouse_bad, 60.0, roi_front, plot=False)[0]
    bad_nb = deepof.utils.in_field_of_view_numba(mouse_bad[None, ...].astype(np.float64), 60.0, roi_front.astype(np.float64), data_type=bit_precision)[0]
    
    # degenerate geometry -> nan
    assert np.isnan(bad_py) and np.isnan(bad_nb)

    mouse = np.asarray(mouse_pts, dtype=np.float64)  # (N,3,2)
    roi = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], dtype=np.float64)

    # add small value to mouse to avoid numerical edge cases 
    out_py = deepof.utils.in_field_of_view(mouse+0.000001, float(fov_angle_deg), roi, plot=False)
    out_nb = deepof.utils.in_field_of_view_numba(mouse+0.000001, float(fov_angle_deg), roi, data_type=bit_precision)

    # Both versions are the same for random head / angle / ROI combinations / bit precisions (because views are binary and hence way above precision level))
    assert np.allclose(out_nb, out_py, rtol=0.0, atol=0.0, equal_nan=True)



def test_kinematics_features():
    # Animal A moves at 100 mm/s along x (one part also oscillates at 4 Hz), B stands still: speeds, accelerations,
    # the dominant wavelet band and the rate of change of the distance between the centres are recovered
    fps, T = 30.0, 300
    t = np.arange(T) / fps
    parts = ["Center", "Nose", "Tail_base"]
    a = np.stack([np.c_[100 * t, np.zeros(T)], np.c_[100 * t + 30, np.zeros(T)],
                  np.c_[100 * t - 30, 5 * np.sin(2 * np.pi * 4 * t)]], axis=1)
    a[100, 0] = np.nan  # interpolated
    b = np.tile(np.array([[-1000.0, 0], [-970, 0], [-1030, 0]]), (T, 1, 1))
    values, columns = deepof.utils.kinematics_features({"A": a, "B": b}, {"A": parts, "B": parts}, fps)
    tab = pd.DataFrame(values, columns=pd.MultiIndex.from_tuples(columns)).iloc[30:-30]
    bands = [f"wave{f:g}hz" for f in deepof.utils.KINEMATICS_WAVELET_HZ]
    assert [c for c in columns if c[0] == "A_kinematics"] == [
        ("A_kinematics", f"{q}_{s}") for q in ["speed", "acc"] + bands for s in ("median", "second")]
    assert len([c for c in columns if c[0] == "A_B_kinematics"]) == 2 * len(deepof.utils.KINEMATICS_RELATIONAL_PAIRS)
    assert np.allclose(tab[("A_kinematics", "speed_median")], 100, atol=1e-3)
    assert np.allclose(tab[("A_kinematics", "acc_median")], 0, atol=1e-3)
    assert np.allclose(tab[("B_kinematics", "speed_second")], 0, atol=1e-6)
    assert tab["A_kinematics"][[f"{band}_second" for band in bands]].mean().idxmax() == "wave4hz_second"
    assert np.allclose(tab[("A_B_kinematics", "dist_rate_Center-Center")], 100, atol=1e-3)
    assert np.allclose(tab[("A_B_kinematics", "dist_acc_Center-Center")], 0, atol=1e-3)
    # Body part names in another case (CalMS21: "nose", "tail_base"): the same pairs and values, the columns keep
    # the names of KINEMATICS_RELATIONAL_PAIRS
    lower = [p if p == "Center" else p.lower() for p in parts]
    values_lower, columns_lower = deepof.utils.kinematics_features({"A": a, "B": b}, {"A": lower, "B": lower}, fps)
    assert columns_lower == columns and np.allclose(values_lower, values, equal_nan=True)
    # Bands at or above 0.45 x the frame rate are left out
    columns = deepof.utils.kinematics_features({"A": a}, {"A": parts}, 20.0)[1]
    assert not any(c[1].startswith("wave11hz") for c in columns) and not any("dist" in c[1] for c in columns)
    # Independent of the direction in the image: the same animal rotated by 45 degrees has the same kinematics
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    turned = deepof.utils.kinematics_features({"A": a @ np.array([[c, s], [-s, c]])}, {"A": parts}, fps)[0]
    assert np.allclose(turned, deepof.utils.kinematics_features({"A": a}, {"A": parts}, fps)[0], atol=1e-6)


def test_scale_table_standardize_and_inter_scale():
    # Distances between two mice are divided by the mean, geometric mean or overall body length (inter_scale); on its
    # own (standardize=True) a table is standardized per column or per group (one scaler for all columns of the group)
    rng = np.random.default_rng(0)
    tab = {}
    for aid, size in (("B", 1.0), ("W", 4.0)):
        nose = rng.normal(0, 5, (60, 2))
        for bp, pos in (("Nose", nose), ("Tail_base", nose + [0, size])):
            tab[(f"{aid}_{bp}", "x")], tab[(f"{aid}_{bp}", "y")] = pos[:, 0], pos[:, 1]
            tab[f"{aid}_{bp}"] = np.abs(rng.normal(0, 3 if aid == "B" else 30, 60))  # speed
    tab[("B_Nose", "B_Tail_base")] = np.full(60, 1.0)
    tab[("B_Nose", "W_Nose")] = rng.uniform(5, 50, 60)
    tab = pd.DataFrame(np.column_stack(list(tab.values())), columns=pd.Index(list(tab), tupleize_cols=False))
    scale = lambda **kw: deepof.utils.scale_table(tab, animal_ids=["B", "W"], log_distances=False, **kw)
    between = tab[("B_Nose", "W_Nose")]
    for inter_scale, length in (("mean", 2.5), ("geom", 2.0), ("global", 2.5)):
        assert np.allclose(scale(standardize=False, inter_scale=inter_scale)[("B_Nose", "W_Nose")], between / length)

    speeds = [c for c in tab.columns if isinstance(c, str)]
    out = scale(standardize=True)
    assert np.allclose(out[speeds].mean(), 0) and np.allclose(out[speeds].std(ddof=0), 1)
    group = scale(standardize=True, speed_standardize="groupwise")[speeds].to_numpy()
    assert np.isclose(group.mean(), 0) and np.isclose(group.std(), 1) and not np.allclose(group.std(axis=0), 1)
    minmax = scale(scale="minmax", standardize=True, dist_standardize="groupwise", coord_standardize=None)
    assert np.allclose(minmax[speeds].min(), 0) and np.allclose(minmax[speeds].max(), 1)
    assert np.allclose(minmax[("B_Nose", "x")], scale(standardize=False)[("B_Nose", "x")])  # coordinates untouched

    assert scale(scale=False).equals(tab)
    for wrong in ({"scale": "zscore"}, {"dist_standardize": "all"}, {"speed_standardize": "all"},
                  {"coord_standardize": "all"}, {"inter_scale": "max"}):
        with pytest.raises(ValueError):
            scale(**wrong)


def test_animal_condition_checks_and_labels():
    # Malformed condition tables are refused with all problems listed; a directed pair column takes the actor's
    # condition, an undirected one the composition; condition labels over all videos; pooled behavior names; the
    # comparison design of two groups
    cond = deepof.conditions
    table = pd.DataFrame({"experiment_id": ["v1", "v1", "v2", "v2"], "Animal_ID": ["B", "W", "B", "W"],
                          "genotype": ["wt", "ko", "wt", "wt"]})
    animal_conditions = cond.animal_conditions_from_table(table, ["B", "W"])
    assert list(animal_conditions["v1"]["genotype"]) == ["wt", "ko"]
    with pytest.raises(ValueError, match="animal_id"):
        cond.animal_conditions_from_table(table.drop(columns="Animal_ID"))
    with pytest.raises(ValueError, match="No condition columns"):
        cond.animal_conditions_from_table(table[["experiment_id", "Animal_ID"]])
    bad = table.copy()
    bad.loc[1, "Animal_ID"] = "B"
    bad.loc[2, "genotype"] = " "
    with pytest.raises(ValueError) as error:
        cond.animal_conditions_from_table(bad)
    assert "more than once" in str(error.value) and "non-empty strings" in str(error.value)

    columns = ["B_W_nose2nose", "B_W_nose2body", "W_B_nose2body", "B_climb-arena", "W_climb-arena", "huddle"]
    labels = lambda cols: cond.condition_labels_of_columns(cols, columns, animal_conditions, "genotype", ["B", "W"])
    assert labels(["B_W_nose2body"]) == ["wt"] and labels(["W_B_nose2body"]) == ["ko", "wt"]
    assert labels(["B_W_nose2nose"]) == ["ko+wt", "wt"] and labels(["huddle"]) == ["ko+wt", "wt"]
    with pytest.raises(ValueError, match="pair_policy"):
        cond.column_condition_labels("B_W_nose2nose", columns, animal_conditions["v1"]["genotype"], ["B", "W"],
                                     pair_policy="any")
    assert cond.pooled_behavior_names(columns, ["B", "W"]) == ["nose2nose", "nose2body", "climb-arena", "huddle"]

    video = {k: pd.DataFrame({"genotype": [cond.compose_condition(df["genotype"])]}) for k, df in animal_conditions.items()}
    assert cond.video_conditions(video) == {"v1": "ko+wt", "v2": "wt"}
    assert cond.video_conditions(video, animal_conditions=animal_conditions, condition_source="W") == {"v1": "ko", "v2": "wt"}
    groups = pd.DataFrame({"exp_id": ["v1", "v2", "v1", "v3"], "exp condition": ["a", "a", "b", "b"]})
    assert cond.comparison_design(groups, "a", "b") == "mixed"
    assert cond.comparison_design(groups[groups["exp_id"] != "v1"], "a", "b") == "independent"


def test_imputer_linear_limit_and_no_default_smoothing():
    # The linear gap filling fills lin_interp_limit frames from each end of a gap (the project's interpolation_limit,
    # passed through by iterative_imputation); smooth_alpha=0 (default) leaves the tables untouched, while the filter
    # of smooth_alpha=1 hardly changes the data and filters every tracked stretch on its own
    from deepof.config import BitPrecision

    data = pd.DataFrame({("A_Nose", "x"): np.arange(40, dtype=float), ("A_Nose", "y"): np.arange(40, dtype=float)})
    data.iloc[10:20] = np.nan  # a gap of 10 frames
    for limit, still_missing in ((3, 4), (5, 0)):
        imputer = deepof.utils.MouseTrackingImputer(bit_precision=BitPrecision.parse(64), lin_interp_limit=limit)
        filled = pd.DataFrame(np.asarray(imputer.fit_transform(data.copy())), columns=data.columns)
        assert filled.iloc[:, 0].isna().sum() == still_missing
    assert "lin_interp_limit=getattr(self, \"interpolation_limit\", 3)" in open(deepof.data.__file__).read()
    import inspect
    assert inspect.signature(deepof.data.Project.__init__).parameters["smooth_alpha"].default == 0
    series = np.cumsum(np.random.default_rng(0).normal(size=(60, 2)), axis=0)
    assert np.allclose(deepof.utils.smooth_mult_trajectory(series, alpha=1, w_length=15), series, atol=1e-3)
    # Missing values stay where they are (one stretch per side of the gap is filtered on its own); stretches shorter
    # than the window are kept; a low polynomial degree removes noise
    series = np.stack([np.sin(np.arange(60) / 6), np.cos(np.arange(60) / 9)], axis=1)  # smooth movement
    noisy = series + np.random.default_rng(1).normal(scale=0.1, size=series.shape)
    noisy[30, 0] = np.nan
    smoothed = deepof.utils.smooth_mult_trajectory(noisy, alpha=12, w_length=15)
    assert np.flatnonzero(np.isnan(smoothed[:, 0])).tolist() == [30] and np.isfinite(smoothed[:, 1]).all()
    assert np.abs(smoothed[:, 1] - series[:, 1]).mean() < 0.8 * np.abs(noisy[:, 1] - series[:, 1]).mean()
    short = noisy.copy()
    short[10, 1] = np.nan
    kept = deepof.utils.smooth_mult_trajectory(short, alpha=12, w_length=15)
    assert np.array_equal(kept[:10, 1], short[:10, 1]) and not np.array_equal(kept[:30, 0], noisy[:30, 0])


def test_spike_mask():
    """The spike test flags positions that jump away and come back within two frames, not fast smooth movement."""
    rng = np.random.default_rng(0)
    t = np.arange(400, dtype=float)
    traj = np.c_[20 * t, 300 * np.sin(t / 60.0)] + rng.normal(0, 0.5, (400, 2))  # fast, smooth (20 units / frame)
    assert not deepof.utils.spike_mask(traj).any()
    spiked = traj.copy()
    spiked[100] += 60
    spiked[250:252] += [0, 80]
    assert list(np.flatnonzero(deepof.utils.spike_mask(spiked))) == [100, 250, 251]
    still = np.full((300, 2), 50.0) + rng.normal(0, 0.5, (300, 2))
    still[150] += 30
    assert 150 in np.flatnonzero(deepof.utils.spike_mask(still))
    assert not deepof.utils.spike_mask(still)[[0, -1]].any()


def test_mask_outliers_edges():
    """The moving-average test does not flag the first and last frames of a still trajectory (zero padding did)."""
    rng = np.random.default_rng(1)
    track = pd.DataFrame({"x": 100 + rng.normal(0, 0.5, 300), "y": 50 + rng.normal(0, 0.5, 300)})
    mask = deepof.utils.mask_outliers(track, pd.Series(np.ones(300)), 0.75, 5, 3, "or")
    assert not mask.iloc[[0, 1, -2, -1]].any()
    spike = deepof.utils.mask_outliers(track, pd.Series(np.ones(300)), 0.75, 5, 3, "or", test="spike")
    assert spike.dtype == bool and len(spike) == 300


def test_rolling_speed_centered():
    """Centred speeds peak at a jump, the default (lagging) ones about two frames later."""
    x = np.zeros(20)
    x[10:] = 10.0  # one jump between frames 9 and 10
    table = pd.DataFrame(np.c_[x, np.zeros(20)], columns=pd.MultiIndex.from_tuples([("Nose", "x"), ("Nose", "y")]))
    centre = {}
    for centered in (False, True):
        speed = deepof.utils.rolling_speed(table, frame_rate=1, centered=centered)["Nose"].fillna(0).to_numpy()
        centre[centered] = np.average(np.arange(20), weights=speed)
    assert centre[True] == pytest.approx(9.5) and centre[False] == pytest.approx(11.5)


def test_social_context_absent_partner():
    """Frames without any tracked part of the partner give zeros (no invented partner), or the interpolation of the
    behaviour up to 0.9.0 with absent_partner="interpolate"."""
    names = ["Nose", "Center", "Tail_base"]
    focal = np.zeros((300, 3, 2))
    focal[:, 0, 1], focal[:, 2, 1] = 1.0, -1.0
    partner = np.zeros((300, 3, 2))
    partner[:, :, 0] = 1.0
    partner[:, 0, 1], partner[:, 2, 1] = 0.5, -0.5
    partner[100:200] = np.nan
    values = {mode: deepof.utils.social_context_features(focal, partner, names, names, "Center", "Nose", 2.0, 30.0,
                                                         absent_partner=mode)[0] for mode in ("zero", "interpolate")}
    assert np.all(values["zero"][100:200] == 0) and np.any(values["zero"][50] != 0)
    assert np.allclose(values["interpolate"][150], values["interpolate"][50])
    assert np.allclose(values["zero"][:100], values["interpolate"][:100])
    with pytest.raises(ValueError):
        deepof.utils.social_context_features(focal, partner, names, names, "Center", "Nose", 2.0, 30.0,
                                             absent_partner="other")


def test_filter_columns_animal_prefix():
    """An animal's columns are those named "<id>_...": "mouse1" does not take the columns of "mouse10"."""
    columns = [("mouse1_Nose", "x"), ("mouse10_Nose", "x"), "mouse1_Nose", "mouse10_Nose",
               ("mouse1_Nose", "mouse1_Tail_base"), ("mouse1_Nose", "mouse10_Tail_base")]
    assert deepof.utils.filter_columns(columns, "mouse1") == [("mouse1_Nose", "x"), "mouse1_Nose",
                                                              ("mouse1_Nose", "mouse1_Tail_base")]
    # single animal without id (""): every name belongs to it
    assert deepof.utils.filter_columns([("Nose", "x"), "Nose"], "") == [("Nose", "x"), "Nose"]


def test_frame_aligned():
    """Rows of windows go to the centre frame of their window; frames without a window centred on them are NaN."""
    table = np.arange(12, dtype=float).reshape(6, 2)  # 6 windows of 5 frames = a video of 10 frames
    out = deepof.utils.frame_aligned(table, 10, 5)
    assert out.shape == (10, 2)
    assert np.isnan(out[:2]).all() and np.isnan(out[8:]).all()
    assert np.array_equal(out[2:8], table)  # window i (frames i .. i + 4) at frame i + 2
    frame = pd.DataFrame(table, columns=["a", "b"])
    cut = deepof.utils.frame_aligned(frame, 12, 5)  # a table that ends before the video: NaN after it
    assert list(cut.columns) == ["a", "b"] and len(cut) == 12 and cut.iloc[8:].isna().all().all()
    assert np.array_equal(cut.iloc[2:8].to_numpy(), table)
    assert deepof.utils.frame_aligned(frame, 6, 1) is frame  # one row per frame: unchanged
    with pytest.raises(ValueError):
        deepof.utils.frame_aligned(table, 7, 5)  # more windows than the video holds


def test_filter_short_bouts():
    """For boolean masks with min_bout_duration=None, average over True bouts only so long False gaps do not
    inflate the threshold and wipe out normal cluster bouts; integer cluster IDs still average over all runs."""
    # Two short True bouts (2 frames) and two longer True bouts (10 frames) separated by a 500-frame False gap:
    # mean True bout = 6.0 (if False runs were included, mean would be >100 and wipe out all True bouts!)
    mask = np.zeros(540, dtype=bool)
    mask[5:7] = True       # length 2 (dropped)
    mask[10:20] = True     # length 10 (kept)
    mask[520:522] = True   # length 2 (dropped)
    mask[525:535] = True   # length 10 (kept)
    conf = np.ones(len(mask), dtype=float)
    kept = deepof.utils.filter_short_bouts(mask, conf, np.ones(len(mask), dtype=bool), min_confidence=0.5, min_bout_duration=None)
    assert kept[10:20].all() and kept[525:535].all()
    assert not kept[5:7].any() and not kept[520:522].any()

    # All-False boolean mask and empty array should not warn or crash
    all_false = np.zeros(20, dtype=bool)
    out_false = deepof.utils.filter_short_bouts(all_false, np.ones(20), np.ones(20, dtype=bool), min_bout_duration=None)
    assert out_false.shape == (20,)
    out_empty = deepof.utils.filter_short_bouts(np.array([], dtype=bool), np.array([]), np.array([], dtype=bool), min_bout_duration=None)
    assert out_empty.size == 0

    # Integer cluster assignments: average across all cluster runs (0 is a valid cluster ID)
    labels = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])  # runs: 2, 4, 6 -> mean = 4.0
    kept_int = deepof.utils.filter_short_bouts(labels, np.ones(len(labels)), np.ones(len(labels), dtype=bool), min_bout_duration=None)
    assert not kept_int[:2].any() and kept_int[2:].all()


def test_rolling_speed_column_order():
    """Speeds are labelled in the column order of the table, not alphabetically (get_coords(align=...) puts the align
    body part first; up to 0.9.0 every speed up to it carried the name of the next body part)."""
    order = ["Spine_1", "Center", "Nose"]
    table = pd.DataFrame(0.0, index=range(20), columns=pd.MultiIndex.from_product([order, ["x", "y"]]))
    table[("Spine_1", "x")] = np.arange(20.0)  # only Spine_1 moves
    speed = deepof.utils.rolling_speed(table, frame_rate=1)
    assert list(speed.columns) == order
    assert speed["Spine_1"].iloc[5:].gt(0).all() and speed[["Center", "Nose"]].fillna(0).eq(0).all().all()


@pytest.mark.parametrize("tables, videos, expected", [
    # sorting by name puts these videos in another order than their tables
    (["vid1DLC_x.csv", "vid1_bDLC_x.csv"], ["vid1_b.mp4", "vid1.mp4"], {"vid1": "vid1.mp4", "vid1_b": "vid1_b.mp4"}),
    (["m_2DLC_x.h5", "m_10DLC_x.h5"], ["m_10DLC_x_labeled.mp4", "m_2DLC_x_labeled.mp4"],
     {"m_2": "m_2DLC_x_labeled.mp4", "m_10": "m_10DLC_x_labeled.mp4"}),
    # different names with a common part
    (["a.csv", "a_b.csv"], ["a_b_labeled.mp4", "a_labeled.mp4"], {"a": "a_labeled.mp4", "a_b": "a_b_labeled.mp4"}),
])
def test_pair_tables_and_videos(tables, videos, expected):
    paired_tables, paired_videos = deepof.utils.pair_tables_and_videos(tables, videos)
    assert paired_videos == expected and list(paired_tables.values()) == tables
    assert list(paired_videos) == list(paired_tables)


@pytest.mark.parametrize("tables, videos, message", [
    (["mouse1.csv", "mouse10.csv"], ["mouse1.mp4", "mouse11.mp4"], "mouse10.csv"),  # no video
    (["a.csv", "b.csv"], ["a.mp4", "x.mp4"], "b.csv"),
    (["mouse.1.csv", "mouse.2.csv"], ["mouse.1.mp4", "mouse.2.mp4"], "same name"),  # one table was dropped silently
    (["a_1.csv", "a_2.csv"], ["a.mp4", "b.mp4"], "a_[12].csv"),  # two tables for one video
])
def test_pair_tables_and_videos_errors(tables, videos, message):
    with pytest.raises(ValueError, match=message):
        deepof.utils.pair_tables_and_videos(tables, videos)


@pytest.mark.parametrize("window", [4, 5])
def test_align_embeddings_at_key_marks_the_right_windows(window):
    """A behavior in frame 10: "any" marks all windows that contain the frame, "center" the one centred on it."""
    labels = pd.DataFrame({"sniff": np.zeros(30)})
    labels.iloc[10] = 1
    embeddings = {"v": np.zeros((30 - window + 1, 2))}
    marked = {}
    for mode in ("any", "center"):
        _, aligned = deepof.utils.align_embeddings_at_key(embeddings, {"v": labels}, "v", alignment_mode=mode)
        assert not aligned["sniff"].isna().any()
        marked[mode] = np.flatnonzero(aligned["sniff"]).tolist()
    assert marked == {"any": list(range(10 - window + 1, 11)), "center": [10 - window // 2]}

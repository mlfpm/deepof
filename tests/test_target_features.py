# @author NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

"""

Testing module for deepof.clustering.target_features (clustering without a neural network)

"""

import numpy as np
import pytest

import deepof.clustering.dataset
import deepof.clustering.model_utils_new
import deepof.clustering.target_features as target_features
import deepof.clustering.teacher_model
import deepof.data
from deepof.data_loading import get_dt
from tests.test_objects.test_objects import create_project

CLUSTERING = dict(states_per_gate=3, n_micro=9, lagtime=1)


@pytest.fixture(scope="module")
def two_mice():
    project = create_project("test_multi_topview", animal_ids=["B", "W"])
    project._frame_rate = 10
    return project, project.get_graph_dataset(test_videos=0)


def _targets(two_mice, **kwargs):
    project, (windows, meta_info, _, tables, scaler) = two_mice
    return target_features.targets_per_video(project, windows, tables, meta_info, scaler, **kwargs)


def test_targets_equal_regression_teacher(two_mice, tmp_path):
    """The features of the training windows are the targets the contrastive model is trained on, and the features of a
    video (computed again from its table) are those of its training windows."""
    _, (windows, meta_info, _, _, _) = two_mice
    dataset = deepof.clustering.dataset.BatchDictDataset(
        preprocessed_dict=windows[0], dataset_folder=str(tmp_path), dataset_name="train_", force_rebuild=True,
        h5_chunk_len=16, supervised_dict=None)
    cfg = target_features.default_target_config(meta_info)
    window = 10
    expected, layout = deepof.clustering.teacher_model.build_regression_targets(cfg, dataset, window, meta_info)
    features = target_features.TargetFeatures(
        cfg, target_features.WindowDataset(target_features._fit_windows(windows[0], window, 10 ** 9)), window, meta_info)
    assert features.layout == list(layout) and [name for name, _ in layout] == ["edges", "angles", "kinematics", "social"]
    assert features.dim == expected.shape[1]
    got = features.transform({k: get_dt(windows[0], k)[:3] for k in windows[0].keys()})
    assert np.allclose(np.concatenate(list(got.values())), expected.numpy(), atol=2e-3)

    targets, soft_counts = _targets(two_mice, softcounts_extraction_method=None)
    assert soft_counts is None and set(targets) == {"B", "W"}
    offset = (get_dt(windows[0], next(iter(windows[0].keys())))[0].shape[1] - window) // 2
    for animal, table in targets.items():
        assert table._view_space and table._window_size == window and table._view_layout == features.layout
        for key in table.keys():
            stored = got[f"{key}{deepof.data.PER_ANIMAL_SEP}{animal}"]
            assert np.allclose(table[key][offset:offset + len(stored)], stored, atol=2e-3)


def test_target_clustering_and_view_weights(two_mice):
    """Clusters for both animals in the format of embedding_per_video; the weights scale the squared distances of a view."""
    project = two_mice[0]
    targets, soft_counts = _targets(two_mice, **CLUSTERING)
    for animal in ("B", "W"):
        assert set(targets[animal].keys()) == set(soft_counts[animal].keys()) == set(project._tables.keys())
        for key in soft_counts[animal].keys():
            counts = get_dt(soft_counts[animal], key)
            assert len(counts) == len(targets[animal][key]) and np.allclose(counts.sum(axis=1), 1, atol=1e-3)

    weights = {"social": 0, "kinematics": 2}
    weighted = target_features.weight_target_views(targets, weights)
    direct, _ = _targets(two_mice, view_weights=weights, softcounts_extraction_method=None)
    key, start = next(iter(targets["B"].keys())), 0
    for name, size in targets["B"]._view_layout:
        view = slice(start, start + size)
        factor = {"social": 0, "kinematics": 2}.get(name, 1)  # the weights 1, 1, 2, 0 have the mean 1
        assert np.allclose(weighted["B"][key][:, view] ** 2, targets["B"][key][:, view] ** 2 * factor, rtol=1e-4)
        start += size
    assert np.allclose(weighted["B"][key], direct["B"][key], atol=1e-5)
    same = target_features.weight_target_views(targets["B"], {name: 3 for name, _ in targets["B"]._view_layout})
    assert np.allclose(same[key], targets["B"][key])  # only the ratios matter
    reclustered = deepof.clustering.model_utils_new.soft_counts_from_embeddings(project, weighted, 10, **CLUSTERING)
    assert set(reclustered) == {"B", "W"}

    with pytest.raises(ValueError, match="weighted already"):
        target_features.weight_target_views(weighted, {"edges": 2})
    with pytest.raises(ValueError, match="targets_per_video"):
        target_features.weight_target_views(project.get_coords(), {"edges": 2})


@pytest.mark.parametrize("arguments, error", [
    (dict(view_weights={"speed": 2}), ValueError), (dict(view_weights={"edges": -1}), ValueError),
    (dict(view_weights={n: 0 for n in ("edges", "angles", "kinematics", "social")}), ValueError),
    (dict(window_size=1000), ValueError), (dict(softcounts_extraction_method="gmm"), ValueError),
    (dict(states=3), TypeError),
])
def test_target_input_checks(two_mice, monkeypatch, arguments, error):
    """Wrong arguments are reported before the features are computed."""
    monkeypatch.setattr(target_features, "TargetFeatures", None)
    with pytest.raises(error):
        _targets(two_mice, **arguments)


def test_targets_cut_videos_and_scaler(two_mice):
    """samples_max cuts the videos (it does not thin them), and the scaler is required."""
    project, (windows, meta_info, _, tables, _) = two_mice
    whole, _ = _targets(two_mice, softcounts_extraction_method=None)
    cut, _ = _targets(two_mice, softcounts_extraction_method=None, samples_max=20)
    for key in whole["B"].keys():
        assert len(whole["B"][key]) > 20 and np.allclose(cut["B"][key], whole["B"][key][:20], atol=1e-5)
    with pytest.raises(ValueError, match="global_scaler"):
        target_features.targets_per_video(project, windows, tables, meta_info, None)


def test_targets_one_of_several_animals(two_mice):
    project = two_mice[0]
    windows, meta_info, _, tables, scaler = project.get_graph_dataset(animal_id="B", test_videos=0)
    targets, _ = target_features.targets_per_video(project, windows, tables, meta_info, scaler, animal_id="B",
                                                   softcounts_extraction_method=None)
    assert set(targets.keys()) == set(project._tables.keys())
    assert [name for name, _ in targets._view_layout] == ["edges", "angles", "kinematics"]


def test_targets_single_animal():
    project = create_project("test_single_topview")
    project._frame_rate = 10
    windows, meta_info, _, tables, scaler = project.get_graph_dataset(test_videos=0)
    targets, soft_counts = target_features.targets_per_video(project, windows, tables, meta_info, scaler,
                                                             max_fit_windows=80, **CLUSTERING)
    with pytest.raises(ValueError, match="at least 32 windows"):
        target_features.targets_per_video(project, windows, tables, meta_info, scaler, max_fit_windows=20)
    assert isinstance(targets, deepof.data.TableDict) and set(targets.keys()) == set(project._tables.keys())
    assert [name for name, _ in targets._view_layout] == ["edges", "angles", "kinematics"]
    assert set(soft_counts.keys()) == set(targets.keys())

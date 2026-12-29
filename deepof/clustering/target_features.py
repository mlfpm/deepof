# @author NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

"""Clustering without a neural network: interpretable target features of every window are clustered directly.

The features are the targets the regression teacher gives the contrastive model (edges, angles, kinematics and, with
several animals, social context). They need no training and no GPU. Every view has the same weight by default; view
weights put more or less emphasis on single views, without computing the features again."""

import copy
import inspect
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from IPython.display import clear_output
from tqdm import tqdm

import deepof.data
import deepof.utils
from deepof.clustering import model_utils_new, teacher_model
from deepof.clustering.dataset import node_channels, reorder_and_reshape
from deepof.config import PROGRESS_BAR_FIXED_WIDTH
from deepof.data_loading import get_dt, save_dt


class WindowDataset:
    """In-memory stand-in for BatchDictDataset as the view extractors of teacher_model use it:
    windows {key: (X (n, T, channels * N), a (n, T, E), ang (n, T, C))} in key order, held like the HDF5 datasets
    (nodes (T, N, channels), edges and the third array with a trailing axis of 1), read in order by make_loader."""

    def __init__(self, windows: Dict, node_channels: int = 3):
        self.keys = list(windows)
        if not self.keys:
            raise ValueError("WindowDataset: no windows")
        self.X = np.concatenate([reorder_and_reshape(np.asarray(windows[k][0], dtype=np.float32), int(node_channels))
                                 for k in self.keys])
        self.a = np.concatenate([np.asarray(windows[k][1], dtype=np.float32)[..., None] for k in self.keys])
        third = [np.asarray(windows[k][2], dtype=np.float32) if len(windows[k]) > 2 else np.empty((0,))
                 for k in self.keys]
        self.has_angles = all(t.size > 0 for t in third)
        self.ang = np.concatenate([t[..., None] for t in third]) if self.has_angles else None
        self.lengths = [len(np.asarray(windows[k][0])) for k in self.keys]
        self.return_angles = False

    def __len__(self):
        return int(sum(self.lengths))

    def make_loader(self, batch_size: int, **_):
        """Batches (x, a, [ang], sample index, key index) in key order (the extractors read them in order)."""
        video = np.repeat(np.arange(len(self.keys)), self.lengths)

        def batches():
            for s in range(0, len(self), int(batch_size)):
                e = min(s + int(batch_size), len(self))
                batch = [torch.from_numpy(self.X[s:e]), torch.from_numpy(self.a[s:e])]
                if self.return_angles:
                    if self.ang is None:
                        raise ValueError("The angle / kinematics views need the third array of get_graph_dataset "
                                         "(include_angles / include_kinematics)")
                    batch.append(torch.from_numpy(self.ang[s:e]))
                batch += [torch.arange(s, e), torch.from_numpy(video[s:e].astype(np.int32))]
                yield tuple(batch)

        return batches()

    def split(self, rows: np.ndarray) -> Dict:
        """Rows in the order of the windows -> {key: its rows}."""
        ends = np.cumsum(self.lengths)
        return {k: rows[e - n:e] for k, n, e in zip(self.keys, self.lengths, ends)}


class TargetFeatures:
    """Target features (the targets of teacher_model.build_regression_targets), fitted once, for any windows.

    Fitted on the given windows: the PCA of the edges (and nodes, if included), the scales of the kinematics and the
    scaling of every view to a mean squared norm of 1, so that all views weigh the same in a clustering.

    Args:
        teacher_cfg (TurtleTeacherCfg): Views and their settings (see default_target_config).
        train_dataset (WindowDataset or BatchDictDataset): Windows the statistics are fitted on.
        window_len (int): Frames the targets describe (the centre frames of the windows).
        meta_info (dict): meta_info of get_graph_dataset.
    """

    def __init__(self, teacher_cfg, train_dataset, window_len: int, meta_info: Optional[dict] = None):
        cfg = teacher_cfg
        if getattr(cfg, "include_occlusion_view", False):
            raise NotImplementedError("The occlusion view is not available as a target feature")
        if int(getattr(cfg, "social_target_shift", 0) or 0) or tuple(getattr(cfg, "regression_future_shifts", ()) or ()):
            raise NotImplementedError("Target features of later windows (social_target_shift, regression_future_shifts) "
                                      "need the window frames of a stored dataset")
        self.cfg, self.meta_info = cfg, meta_info or {}
        self.n_angles = (len(self.meta_info["angle_columns"]) if meta_info is not None
                         and len(self.meta_info.get("kinematics_columns", [])) else None)
        self.pca_frames = (int(cfg.regression_target_frames) if cfg.regression_target_frames is not None
                           else int(window_len))
        self.window_len = self.pca_frames
        self.clean = teacher_model.target_cleaner(int(getattr(cfg, "regression_clean_median", 0) or 0),
                                       int(getattr(cfg, "regression_clean_smooth", 0) or 0))
        self.n_social = int(self.meta_info.get("social_nodes", 0))
        self.segments = None
        if cfg.include_kinematics_view or (self.n_social and cfg.include_social_view):
            if "frame_rate" not in self.meta_info:
                raise ValueError("The kinematics / social views need meta_info with the frame rate")
            self.segments = teacher_model.kinematics_segments(self.window_len, self.meta_info["frame_rate"],
                                                   cfg.kinematics_segments_per_second)
        centre = str(self.meta_info.get("center", "")).lower()
        self.fade_nodes = [j for j, name in enumerate(self.meta_info.get("social_columns", []))
                           if str(name).split("_", 1)[-1].lower() == centre]
        # Fits of the PCA views and the kinematics scales on the training windows, then the training views themselves
        self.ipca_nodes, self.ipca_edges, self.kin_scale = None, None, None
        if cfg.include_nodes_view:
            ipca_pos, _, ipca_spd, _ = teacher_model.fit_nodes_pca(
                train_dataset, n_components_pos=cfg.pca_nodes_dim, n_components_spd=cfg.pca_nodes_dim,
                batch_size=cfg.batch_size_nodes, num_workers=0, window_len=self.pca_frames, clean=self.clean,
                n_social=self.n_social)
            self.ipca_nodes = (ipca_pos, ipca_spd)
        if cfg.include_edges_view:
            _, self.ipca_edges = teacher_model.extract_pca_edges_view(
                train_dataset, n_components=cfg.pca_edges_dim, batch_size=cfg.batch_size_edges, num_workers=0,
                window_len=self.pca_frames, return_pca=True, clean=self.clean)
        if cfg.include_kinematics_view:
            if self.n_angles is None:
                raise ValueError("The kinematics view needs kinematics in the preprocessed data and its meta_info")
            _, self.kin_scale = teacher_model.extract_kinematics_segments_view(
                train_dataset, self.window_len, self.n_angles, n_segments=self.segments,
                batch_size=cfg.batch_size_angles, columns=self._kinematics_columns(), return_scale=True,
                clean=self.clean)
        train_views = self._views(train_dataset)
        if not train_views:
            raise ValueError("The regression teacher has no view (nodes, edges, angles, kinematics or social)")
        # Scaling as build_regression_targets: PCA views centred and divided by their overall RMS; the other views
        # standardized per column and divided by the square root of their number of columns (mean squared norm 1)
        self.layout: List[Tuple[str, int]] = []
        self.scaling = []
        for name, view in train_views:
            mean = view.mean(dim=0)
            if name == "edges" or name.startswith("nodes_"):
                rms = (view - mean).pow(2).sum(dim=1).mean().sqrt().clamp_min(1e-8)
                self.scaling.append((mean, rms, None))
            else:
                self.scaling.append((mean, view.std(dim=0).clamp_min(1e-8), view.shape[1] ** 0.5))
            self.layout.append((name, int(view.shape[1])))
        self.clip = None
        q = float(getattr(cfg, "regression_clean_clip", 0.0) or 0.0)
        if q > 0:  # the quantiles of the scaled training views, sampled as build_regression_targets samples them
            rng = np.random.default_rng(0)
            self.clip = []
            for (_, view), scale in zip(train_views, self.scaling):
                sample = self._scale(view, scale).numpy()
                if len(sample) > 500_000:
                    sample = sample[np.sort(rng.choice(len(sample), 500_000, replace=False))]
                self.clip.append((torch.as_tensor(np.nanquantile(sample, q, axis=0), dtype=view.dtype),
                                  torch.as_tensor(np.nanquantile(sample, 1 - q, axis=0), dtype=view.dtype)))

    def _kinematics_columns(self):
        return [c[1] for c in self.meta_info["kinematics_columns"]]

    def _views(self, dataset) -> List[Tuple[str, torch.Tensor]]:
        """The unscaled views of a dataset (in the order of build_regression_targets), with the training fits."""
        cfg, views = self.cfg, []
        if cfg.include_nodes_view:
            pos, spd = teacher_model._transform_nodes(*self.ipca_nodes, dataset, cfg.batch_size_nodes, self.pca_frames, self.clean,
                                           n_social=self.n_social)
            views += [(f"nodes_{part}", v) for v, part in ((pos, "positions"), (spd, "speeds"))
                      if part in cfg.nodes_view_parts]
        if cfg.include_edges_view:
            views.append(("edges", teacher_model._transform_edges(self.ipca_edges, dataset, cfg.batch_size_edges,
                                                       self.pca_frames, self.clean)))
        if cfg.include_angles_view:
            if self.n_angles == 0:
                raise ValueError("The angle view needs angles in the preprocessed data")
            views.append(("angles", teacher_model.extract_angle_segments_view(
                dataset, self.window_len, n_segments=cfg.angle_segments, batch_size=cfg.batch_size_angles,
                n_angles=self.n_angles, clean=self.clean)))
        if cfg.include_kinematics_view:
            views.append(("kinematics", teacher_model.extract_kinematics_segments_view(
                dataset, self.window_len, self.n_angles, n_segments=self.segments, batch_size=cfg.batch_size_angles,
                columns=self._kinematics_columns(), scale=self.kin_scale, clean=self.clean)))
        if self.n_social and cfg.include_social_view:
            social = teacher_model.extract_social_segments_view(
                dataset, self.window_len, self.n_social, n_segments=self.segments, batch_size=cfg.batch_size_angles,
                fade_nodes=self.fade_nodes or None, clean=self.clean, sort_partners=cfg.sort_social_partners)
            views.append(("social", social[0] if self.fade_nodes else social))
        return views

    @staticmethod
    def _scale(view, scaling):
        mean, spread, root = scaling
        return (view - mean) / spread if root is None else (view - mean) / spread / root

    def dataset_targets(self, dataset) -> np.ndarray:
        """Targets (windows, D) float32 of a dataset (BatchDictDataset or WindowDataset), in its sample order."""
        parts = []
        for i, ((name, view), scaling) in enumerate(zip(self._views(dataset), self.scaling)):
            scaled = self._scale(view.float(), scaling)
            if self.clip is not None:
                lo, hi = self.clip[i]
                scaled = torch.where(torch.isnan(scaled), scaled, torch.minimum(torch.maximum(scaled, lo), hi))
            parts.append(scaled)
        return torch.cat(parts, dim=1).numpy().astype(np.float32)

    def transform(self, windows: Dict, node_channels: int = 3) -> Dict:
        """{key: targets (windows, D) float32} of windows {key: (X, a, ang)} preprocessed like the training data."""
        if not windows:
            return {}
        dataset = WindowDataset(windows, node_channels)
        return dataset.split(self.dataset_targets(dataset))

    @property
    def dim(self) -> int:
        return int(sum(d for _, d in self.layout))


def default_target_config(meta_info: dict) -> "model_utils_new.TurtleTeacherCfg":
    """Settings of the target features: the defaults of the contrastive model's regression teacher (edges, plus angles,
    kinematics and social context if the data contains them)."""
    cfg = model_utils_new.TurtleTeacherCfg(use_turtle_teacher=True, teacher_mode="regression")
    model_utils_new.resolve_model_configs(None, cfg, None, meta_info=meta_info, model_name="contrastive")
    return cfg


def _check_view_weights(view_weights: Dict[str, float], views: List[str]) -> np.ndarray:
    """Weight of every view, scaled to a mean of 1 (missing views weigh 1 before the scaling)."""
    unknown = sorted(set(view_weights) - set(views))
    weights = np.array([float(view_weights.get(name, 1.0)) for name in views])
    if unknown or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() == 0:
        raise ValueError(f"view_weights need weights >= 0 (at least one > 0) for the views {views}, got {view_weights}.")
    return weights * len(weights) / weights.sum()


def weight_target_views(targets, view_weights: Dict[str, float]):
    """Target features with other weights of the views, to be clustered with model_utils_new.soft_counts_from_embeddings.

    Args:
        targets: Output of targets_per_video without view_weights (a table dict or {animal: table_dict}).
        view_weights (dict): {view: weight} on the squared distances of single views, e.g. {"social": 0.25} or
            {"kinematics": 2.0}. Missing views weigh 1, 0 leaves a view out. Only the ratios matter: the weights are scaled
            to a mean of 1, which keeps the overall scale the decoding of the clusters depends on.

    Returns:
        The weighted target features, in the format of the input (the input is not changed).
    """
    if not isinstance(targets, deepof.data.TableDict):
        return {animal: weight_target_views(table, view_weights) for animal, table in targets.items()}
    layout = getattr(targets, "_view_layout", None)
    if not layout:
        raise ValueError("view weights need the target features returned by targets_per_video.")
    if getattr(targets, "_view_weights", None):
        raise ValueError(f"These target features are weighted already ({targets._view_weights}): use the unweighted ones.")
    names, sizes = [name for name, _ in layout], [size for _, size in layout]
    factors = np.repeat(np.sqrt(_check_view_weights(view_weights, names)), sizes).astype(np.float32)
    weighted = targets.new_dict_same_header({key: np.asarray(get_dt(targets, key)) * factors for key in targets.keys()})
    weighted._view_space, weighted._window_size = True, targets._window_size
    weighted._view_layout, weighted._view_weights = list(layout), dict(view_weights)
    return weighted


def _fit_windows(train, window_len: int, max_windows: int) -> Dict[str, tuple]:
    """The centre window_len frames of the training windows; every n-th window if there are more than max_windows."""
    lengths = {}
    for key in train.keys():
        lengths[key] = len(get_dt(train, key)[0])
    step = max(1, int(np.ceil(sum(lengths.values()) / max_windows)))
    windows = {}
    for key, n in lengths.items():
        if n == 0:
            continue
        arrays = get_dt(train, key)[:3]
        start = (arrays[0].shape[1] - window_len) // 2
        # a copy, so that the complete windows of the video are not kept in memory
        windows[key] = tuple(np.array(a[::step, start:start + window_len], dtype=np.float32) for a in arrays)
    if not windows:
        raise ValueError("The training split of preprocessed_object contains no windows.")
    return windows


def targets_per_video(
    coordinates,
    preprocessed_object: tuple,
    to_preprocess,
    meta_info: dict,
    global_scaler: dict,
    view_weights: Optional[Dict[str, float]] = None,
    window_size: Optional[int] = None,
    softcounts_extraction_method: Optional[str] = "modularity",
    teacher_cfg: Optional["model_utils_new.TurtleTeacherCfg"] = None,
    max_fit_windows: int = 200_000,
    samples_max: Optional[int] = None,
    animal_id: Optional[str] = None,
    table_suffix: str = "",
    **clustering,
) -> Tuple[Union[dict, Any], Union[dict, Any, None]]:
    """Target features and clusters of every video, without a neural network (counterpart of embedding_per_video).

    Takes the outputs of Coordinates.get_graph_dataset. The results have the format of embedding_per_video and work in the
    same functions (plots, statistics, video export).

    Args:
        coordinates (coordinates): deepof.Coordinates object of the project.
        preprocessed_object (tuple): First output of get_graph_dataset. The statistics of the features are fitted on its
            training split.
        to_preprocess (table_dict): Fourth output of get_graph_dataset.
        meta_info (dict): Second output of get_graph_dataset.
        global_scaler (dict): Fifth output of get_graph_dataset (the videos have to be scaled as the training windows).
        view_weights (dict): {view: weight} on the squared distances of single views ("edges", "angles", "kinematics",
            "social"), see weight_target_views. None (default): all views weigh the same.
        window_size (int): Frames the features of one row describe. None (default): one second, as the contrastive model.
        softcounts_extraction_method (str): Clustering method, see embedding_per_video ("modularity", "consensus", ...).
            None returns only the target features.
        teacher_cfg (TurtleTeacherCfg): Other settings of the views. None (default): default_target_config.
        max_fit_windows (int): Number of windows the statistics are fitted on at most (evenly thinned above it).
        samples_max (int): Maximum number of windows per video, longer videos are cut there. None (default): all windows.
        animal_id (str): Only needed for a dataset of one animal out of several (get_graph_dataset(animal_id=...)): the same
            animal_id.
        table_suffix (str): Appended to the names of the tables saved in the project (very large projects).
        **clustering: Further arguments of soft_counts_from_embeddings, e.g. states_per_gate or consensus_animals.

    Returns:
        targets (table_dict): Target features per video, for per-animal datasets {animal: table_dict}. They contain the
            view weights, if given.
        soft_counts (table_dict): Soft counts in the same format, None without softcounts_extraction_method.
    """
    # Check the inputs before the features are computed
    allowed = set(inspect.signature(model_utils_new.soft_counts_from_embeddings).parameters) - {
        "coordinates", "embeddings", "window_size", "standardize", "social_share", "social_dim"}
    if set(clustering) - allowed:
        raise TypeError(f"Unknown arguments {sorted(set(clustering) - allowed)}, possible: {sorted(allowed)}.")
    methods = {None, "bace", "msm", "kmeans", "combined", "modularity", "pcca_counts", "consensus"}
    if softcounts_extraction_method not in methods:
        raise ValueError(f"softcounts_extraction_method needs to be one of {sorted(methods, key=str)}, "
                         f"got {softcounts_extraction_method!r}.")
    if "frame_rate" not in meta_info or len(meta_info.get("edge_columns", ())) == 0:
        raise ValueError("The target features need the meta_info of get_graph_dataset(preprocess=True).")
    if not isinstance(global_scaler, dict) or not global_scaler.get("kind"):
        raise ValueError("The target features need the global_scaler of get_graph_dataset (its fifth output), and a dataset "
                         "that was scaled (scale=\"standard\"): otherwise every video would be scaled differently.")
    per_animal = bool(meta_info.get("per_animal"))
    if per_animal and animal_id is not None:
        raise ValueError("animal_id can not be combined with a per-animal dataset (all animals are included).")
    train = preprocessed_object[0]
    if len(train) == 0:
        raise ValueError("The training split of preprocessed_object contains no videos.")
    stored = int(get_dt(train, next(iter(train.keys())))[0].shape[1])
    if window_size is None:
        window_size = min(stored, max(1, int(round(float(meta_info["frame_rate"])))))
    if not 1 <= int(window_size) <= stored:
        raise ValueError(f"window_size needs to be between 1 and the {stored} frames of the preprocessed windows.")
    window_size = int(window_size)
    cfg = default_target_config(meta_info) if teacher_cfg is None else copy.copy(teacher_cfg)
    if teacher_cfg is not None:
        cfg.teacher_mode = "regression"
        model_utils_new.resolve_model_configs(None, cfg, None, meta_info=meta_info, model_name="contrastive")
    if view_weights:
        planned = [name for name, used in (
            ("nodes_positions", cfg.include_nodes_view and "positions" in cfg.nodes_view_parts),
            ("nodes_speeds", cfg.include_nodes_view and "speeds" in cfg.nodes_view_parts),
            ("edges", cfg.include_edges_view), ("angles", cfg.include_angles_view),
            ("kinematics", cfg.include_kinematics_view),
            ("social", cfg.include_social_view and meta_info.get("social_nodes", 0))) if used]
        _check_view_weights(view_weights, planned)

    channels = node_channels(meta_info)
    fit_windows = _fit_windows(train, window_size, int(max_fit_windows))
    n_fit = sum(len(arrays[0]) for arrays in fit_windows.values())
    n_needed = max(cfg.pca_edges_dim if cfg.include_edges_view else 2, cfg.pca_nodes_dim if cfg.include_nodes_view else 2)
    if n_fit < n_needed:
        raise ValueError(f"The target features need at least {n_needed} windows for their statistics, got {n_fit}: raise "
                         f"max_fit_windows ({max_fit_windows}) or use more data (or a smaller window_step) in "
                         f"get_graph_dataset.")
    features = TargetFeatures(cfg, WindowDataset(fit_windows, channels), window_size, meta_info)
    del fit_windows

    project_tables = os.path.join(coordinates._project_path, coordinates._project_name, "Tables")
    sources = {a: to_preprocess[a] for a in meta_info["animal_ids"]} if per_animal else {None: to_preprocess}
    pairs = [(animal, key) for animal, source in sources.items() for key in source.keys()]
    targets, dropped = {}, []
    for animal, key in tqdm(pairs, desc=f"{'Computing targets':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table"):
        out_key = f"{key}{deepof.data.PER_ANIMAL_SEP}{animal}" if per_animal else key
        table = sources[animal].filter_videos([key])
        table[key] = get_dt(table, key)
        positions = [c for c in table[key].columns if isinstance(c, tuple) and len(c) == 2 and c[1] in ("x", "y")]
        if len(table[key]) < window_size or table[key][positions].isna().all().all():
            dropped.append(out_key)
            continue
        windows = coordinates.get_graph_dataset(
            animal_id=animal if per_animal else animal_id, _focal=per_animal, per_animal=False, precomputed_tab_dict=table, preprocess=True,
            window_size=window_size, window_step=1, samples_max=None, test_videos=0, scale=global_scaler["kind"],
            pretrained_scaler=deepof.data.animal_scaler(global_scaler, animal) if per_animal else global_scaler,
            dist_standardize=meta_info["dist_standardize"], speed_standardize=meta_info["speed_standardize"],
            coord_standardize=meta_info["coord_standardize"],
            mouse_size_normalization=meta_info.get("mouse_size_normalization", False),
            center=meta_info.get("center", False), align=meta_info.get("align") or False,
            align_per_window=meta_info.get("align_per_window", False),
            include_angles=False, include_kinematics=False,  # they are columns of the given tables
            return_as_paths=False,
        )[0][0]
        arrays = tuple(a[:samples_max] for a in get_dt(windows, key)[:3])  # cut, so that row i stays window i
        values = features.transform({key: arrays}, channels)[key]
        tag = f"_{animal}" if per_animal else ""
        if coordinates._very_large_project:
            os.makedirs(os.path.join(project_tables, key), exist_ok=True)
        path = os.path.join(project_tables, key, f"{key}{tag}_targets_embed{table_suffix}")
        targets[out_key] = save_dt(values, path, coordinates._very_large_project)
        clear_output()  # the progress bars of every single video
    if dropped:
        print(f"\033[33mInfo! Removed keys {dropped} as their tables contained only NaNs or were shorter than one window "
              f"({window_size} frames)!\033[0m")
    if not targets:
        raise ValueError("No video is long enough for the target features.")

    conditions = coordinates.get_exp_conditions
    if conditions is not None:
        video = lambda k: k.rsplit(deepof.data.PER_ANIMAL_SEP, 1)[0] if per_animal else k
        conditions = {k: conditions[video(k)] for k in targets if video(k) in conditions}
    targets = deepof.data.TableDict(targets, typ="unsupervised_embedding", table_path=project_tables,
                                    exp_conditions=conditions)
    targets._view_space = True  # the clustering keeps the scale of the columns
    targets._window_size, targets._view_layout = window_size, list(features.layout)
    if per_animal:
        targets = model_utils_new.split_per_animal(coordinates, targets)
    if view_weights:
        targets = weight_target_views(targets, view_weights)
    if softcounts_extraction_method is None:
        return targets, None
    soft_counts = model_utils_new.soft_counts_from_embeddings(
        coordinates=coordinates, embeddings=targets, window_size=window_size,
        softcounts_extraction_method=softcounts_extraction_method, table_suffix=table_suffix, **clustering)
    return targets, soft_counts

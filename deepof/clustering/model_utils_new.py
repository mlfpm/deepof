# @author lucasmiranda42 (of original Tensorflow implementations) and NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof.clustering
# encoding: utf-8
# module deepof

"""Utility functions for training autoencoder models for functionality within deepof.clustering."""

import os
import re
import time
from typing import Any, NewType, Tuple, Dict, Optional, Mapping, Union
import copy
from dataclasses import dataclass, asdict
import tqdm
import warnings
from contextlib import contextmanager, nullcontext

from IPython.display import clear_output
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from deepof.config import DEEPOF_VERSION

from deepof.config import PROGRESS_BAR_FIXED_WIDTH
from deepof.data_loading import get_dt
import deepof.utils
from deepof.clustering.dataset import reorder_and_reshape, node_channels

# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)

###########################
### CONFIGS
###########################

@dataclass
class CommonFitCfg:

    learning_rate: float = 1e-3
    # Core identity
    model_name: str = "Contrastive"
    encoder_type: str = "TCN"

    # Training loop
    batch_size: int = 256
    latent_dim: int = 16
    epochs: int = 40
    n_components: int = 10

    # Learning rate adjustments:
    lr_warmup_start_factor: float = 0.5
    lr_warmup_end_factor : float = 1.0
    lr_warmup_epochs: int = 2

    # IO / logging
    output_path: str = "."
    data_path: str = "."
    log_history: bool = True
    pretrained: Optional[str] = None
    save_weights: bool = True
    run: int = 0

    # System
    num_workers: int = 0
    prefetch_factor: int = 0
    use_amp: bool = False

    # Shared regularization knobs
    interaction_regularization: float = 3e-4
    kmeans_loss: float = 0.0

    # VQVAE: commitment loss weight; epochs of autoencoder warm-up before the k-means initialisation of the codebook;
    # codebook as running centroids (EMA decay per batch, 0: trained by gradient) with restarts of codes whose usage
    # share falls below vq_restart_below (first half of the training, 0: off)
    vq_beta: float = 0.25
    vq_warmup_epochs: int = 2
    vq_ema_decay: float = 0.99
    vq_restart_below: float = 0.01

    # Diagnostics
    diag_max_batches: int = 4
    seed: Optional[int] = 0

    # Tuning
    limit_train_batches: Optional[int] = 1000
    limit_val_batches: Optional[int] = 1000

    #TCN encoder
    tcn_conv_filters: Optional[int] = 32
    tcn_kernel_size: Optional[int] = 4
    tcn_conv_stacks: Optional[int] = 2
    tcn_conv_dilations: Optional[tuple] = (1, 2, 4, 8)

    # Training windows in memory with a new random batch composition every epoch (True), or read from the HDF5 file in
    # blocks of consecutive windows (False: the same windows meet in every batch, epoch and seed). None (default): in
    # memory when they take at most training.IN_MEMORY_MAX_GB and at most half of the available memory.
    in_memory: Optional[bool] = None

    # Input layout of the graph encoders' per-node / per-edge streams (models_new.INPUT_LAYOUTS): "nodes" (since 0.9.1)
    # or "legacy" (the layout of the models up to 0.9.0; for comparisons only). Stored with the model.
    input_layout: str = "nodes"


@dataclass
class TurtleTeacherCfg:
    # Teacher on/off + core (None: resolved per model by resolve_model_configs — True for Contrastive, False for VaDE/VQVAE)
    use_turtle_teacher: Optional[bool] = None
    teacher_gamma: float = 8.0
    teacher_outer_steps: int = 500
    teacher_inner_steps: int = 100
    teacher_normalize_feats: bool = True

    teacher_head_temp: float = 0.5
    teacher_task_temp: float = 0.5
    teacher_alpha_sample_entropy: float = 2.0

    # Distillation (VaDE)
    lambda_distill: float = 4.0
    lambda_decay_start: int = 10
    lambda_end_weight: float = 0.2
    lambda_cooldown: int = 10
    distill_sharpen_T: float = 0.5
    distill_conf_weight: bool = False
    distill_conf_thresh: float = 0.3

    # Distillation (generic head for VQVAE/Contrastive)
    generic_lambda_distill: float = 2.0
    generic_distill_sharpen_T: float = 0.5
    generic_distill_conf_weight: bool = True
    generic_distill_conf_thresh: float = 0.6
    generic_distill_warmup_epochs: int = 1

    distill_class_reweight_beta: float = 1.0
    distill_class_reweight_cap: float = 3.0

    # Teacher type: "turtle" (TURTLE cluster assignments of the views, distilled with cross-entropy) or "regression"
    # (contrastive model only: the views themselves are targets of a linear head on the backbone output, i.e. the
    # embedding used for clustering, weighted with the constant lambda_regression). None: "regression" for the
    # contrastive model, "turtle" otherwise
    teacher_mode: Optional[str] = None
    lambda_regression: float = 1.0
    angle_segments: int = 1  # regression angle view: mean angle per segment of the centre window (1: whole window)
    # Frames the regression targets are computed from. None: every view uses the contrastive view (contrastive_window
    # centre frames; before 2026-12-04 the PCA views took the whole stored window). n: every view from the n centre
    # frames (smaller than contrastive_window: targets about the centre, the rest of the view is context)
    regression_target_frames: Optional[int] = None
    # Regression kinematics view (get_graph_dataset(..., include_kinematics=True)): speed and acceleration per animal,
    # mean of log1p(x / median) per segment of the centre window, segments_per_second segments per second of the window.
    # None: enabled automatically for regression teacher when kinematics are present in meta_info, False for TURTLE.
    include_kinematics_view: Optional[bool] = None
    kinematics_segments_per_second: float = 3.0
    # Regression social view (only for per-animal datasets with social context, get_graph_dataset(per_animal=True)):
    # the social context nodes of the centre window, mean per segment (segments as for the kinematics view). Without
    # it nothing asks the embedding to keep what the other animals do
    include_social_view: bool = True
    # Social view: frames by which its target lies ahead of the window (0: the window itself). The social context of
    # the window is an input of the model, so its own summary is an easy target; the one ahead asks where the
    # interaction is going. Taken from the window social_target_shift frames later in the same video (the last
    # windows of a video keep their own).
    social_target_shift: int = 0
    # Social view: weight of the windows with a partner near (see teacher_model.SOCIAL_NEAR_FADE) against the others
    # in its loss (mean weight 1). Above 1, the view is not dominated by the many windows with the partner far away.
    social_near_weight: float = 1.0
    # With several partners (>= 3 animals): the social view's partners ordered per window by proximity (mean distance
    # fade of their centre over the target frames, nearest first) instead of by animal id. The encoder sums over the
    # partners, so it can not tell their ids apart: id-ordered targets (the only order before 0.9.1) are partly
    # unpredictable. No effect with one partner.
    sort_social_partners: bool = True
    # Width of a bottleneck between the backbone and the predicted views (0 or False disables the bottleneck so views
    # are a linear map of the backbone). Default 48 (finalized Nature Methods recipe): views are predicted through
    # Linear -> GELU -> Linear(48) -> Linear(views); embedding_per_video(embedding_space="bottleneck") clusters that code.
    regression_bottleneck_dim: Optional[int] = 48
    # Future targets: for every shift s (frames) all views of the window s frames later in the same video as extra
    # targets, named "<view>+<s>" (the last windows of a video keep their own). Asks the embedding for where the
    # behaviour is going, which its present targets do not contain.
    regression_future_shifts: Tuple[int, ...] = ()
    # Shifted targets (social_target_shift, regression_future_shifts) of windows without a window that many frames later
    # in the same video (its end; windows removed from the data, which BatchDictDataset finds with window frames):
    # "own" uses the window's own view (as before), "skip" leaves them out of the loss.
    shifted_target_missing: str = "own"
    # Cleaner regression targets (the model input stays as it is; the model learns to describe a noisy window by its
    # cleaned version): every view is computed from the stored windows filtered along the frames, per column (node
    # positions and speeds, edges, angles, kinematics, social context): a running median over regression_clean_median
    # frames (odd, >= 3: removes spikes of up to (n - 1) / 2 frames), then a Savitzky-Golay filter of degree 2 over
    # regression_clean_smooth frames (odd, >= 5: frame-wise jitter); 0: off. regression_clean_clip q > 0 clips every
    # target column to its q / 1 - q quantiles of the training samples (glitches left after the filters).
    regression_clean_median: int = 0
    regression_clean_smooth: int = 0
    regression_clean_clip: float = 0.0
    # Parts of the regression nodes view, one view each: PCA of the positions and / or of the speeds of the window
    nodes_view_parts: Tuple[str, ...] = ("positions", "speeds")
    # Relative weights of the regression views in the loss, {view: weight} with the views "nodes_positions",
    # "nodes_speeds", "edges", "angles" and "kinematics"; missing views weigh 1. The weighted mean keeps the total scale
    # of lambda_regression, so only the ratios matter. None: all views weigh the same
    regression_view_weights: Optional[Dict[str, float]] = None

    # Views (None: resolved by resolve_model_configs — for regression teacher: edges=True, angles/kinematics when
    # present in meta_info, nodes=False unless no other view is active; for TURTLE: nodes=True, others=False)
    include_latent_view: bool = True
    include_edges_view: Optional[bool] = None
    include_nodes_view: Optional[bool] = None
    include_angles_view: Optional[bool] = None
    include_occlusion_view: bool = False  # per-body-part missingness fraction in window (needs include_imputation_mask=True)
    pca_nodes_dim: int = 32
    pca_edges_dim: int = 32
    pca_angles_dim: int = 32
    batch_size_nodes: int = 4096
    batch_size_edges: int = 8192
    batch_size_angles: int = 8192

    # Refresh
    teacher_refresh_every: Optional[int] = None
    teacher_freeze_at: Optional[int] = 10
    reinit_gmm_on_refresh: bool = False
    teacher_batch_size: int = 2048


@dataclass
class VaDECfg:

    learning_rate_pretrain: float = 1e-3
    gmm_learning_rate: float = 2e-4
    pretrain_epochs: int = 10

    reg_cat_clusters: float = 0.0
    recluster: bool = False
    freeze_gmm_epochs: int = 0
    freeze_decoder_epochs: int = 0
    prior_loss_weight: float = 0.0

    reg_scatter_weight: float = 0.0
    temporal_cohesion_weight: float = 0.0
    reg_scatter_beta: float = 1.0
    repel_weight: float = 0.0
    repel_length_scale: float = 1.0

    tf_cluster_weight: float = 0.0
    nonempty_weight: float = 2e-2
    nonempty_p: float = 2.0
    nonempty_floor_percent: float = 0.05

    kmeans_loss_pretrain: float = 1.0
    repel_weight_pretrain: float = 0.5
    repel_length_scale_pretrain: float = 0.5
    nonempty_weight_pretrain: float = 2e-2
    nonempty_p_pretrain: float = 2.0
    nonempty_floor_percent_pretrain: float = 0.05

    kl_annealing_mode: str = "tf_sigmoid"
    kl_max_weight: float = 1.0
    kl_warmup: int = 5
    kl_end_weight: float = 0.2
    kl_cooldown: int = 5

    kl_annealing_mode_pretrain: str = "tf_sigmoid"
    kl_max_weight_pretrain: float = 0.2
    kl_warmup_pretrain: int = 15
    kl_end_weight_pretrain: float = 0.2
    kl_cooldown_pretrain: int = 10


@dataclass
class ContrastiveCfg:
    temperature: float = 0.2
    # Temperature schedule (nce loss): None keeps the temperature constant; otherwise it moves from temperature to
    # temperature_end: "ramp" (cosine, in sync with the decay of the time-shifted hard negatives: 5% to 45% of
    # training, then held), "linear" (over the whole training) or "cycle" (cosine oscillation between both values,
    # starting at temperature, period temperature_cycle_epochs). The validation loss always uses temperature_end, so
    # it stays comparable across epochs (best-model selection)
    temperature_end: Optional[float] = None
    temperature_schedule: str = "ramp"
    temperature_cycle_epochs: int = 10
    contrastive_similarity_function: str = "cosine"
    contrastive_loss_function: str = "softclt"
    beta: float = 0.1
    tau: float = 0.1        
    # Frames per contrastive view, cut from the preprocessed window (None: resolved to round(1.0 * fps) from
    # meta_info["frame_rate"], capped to the stored window length, fallback 12 when frame_rate is unavailable).
    contrastive_window: Optional[int] = None
    aug_min_shift: int = 1
    aug_max_shift: int = 3
    aug_p_shift: float = 0.4
    aug_neg_min_shift: Optional[int] = None  # hard-negative shift; None -> contrastive_window // 3
    aug_neg_max_shift: Optional[int] = None  # None -> contrastive_window
    # Role of the time-shifted third view (nce loss only), its shift range is aug_neg_min_shift..aug_neg_max_shift:
    # "schedule" (hard negative, then off, then similarity-gated positive over the course of training), "off" (no
    # shifted view), or "soft_positive" (positive weighted 2 * sigmoid(-soft_temporal_tau * |dt|) throughout, with dt
    # the frame distance to the anchor view, as the temporal soft assignments of SoftCLT, Lee et al. 2024), or
    # "neg_aug" (mixed hard negatives: per sample, with probability neg_aug_shift_fraction the time-shifted window,
    # whose weight decays from 1.0 to neg_aug_shift_floor over the first 45% of training (as the first phase of
    # "schedule"), otherwise a negative augmentation of the same, unshifted window with the constant weight
    # neg_aug_weight; a weight of 1.0 weighs the third view like all batch negatives together)
    shift_view_mode: str = "schedule"
    soft_temporal_tau: float = 0.1
    # Negative augmentations ("neg_aug"), one type drawn per sample: "offset" (one animal shifted in time against the
    # others by neg_aug_offset frames), "rotation" (the animal that is not the coordinate reference rotated about its
    # centre by neg_aug_rotation degrees, either direction), "shuffle" (blocks of neg_aug_block_len frames in random
    # order). They keep the poses and animals but break the dynamics or the interaction, so the static pose alone
    # cannot tell them from the positive; offset and rotation need two or more animals
    neg_aug_weight: float = 1.0
    neg_aug_shift_fraction: float = 0.5  # 0: negative augmentations only
    neg_aug_shift_floor: float = 0.0  # 0: the time-shifted negatives are off after 45% of training
    # Weight of the time-shifted negatives before the decay (1.0 weighs them like all batch negatives together) and the
    # decay window as fractions of training: constant neg_aug_shift_start until neg_aug_decay[0], log-cosine decay to
    # neg_aug_shift_floor until neg_aug_decay[1], then the floor (floor = start: constant weight)
    neg_aug_shift_start: float = 1.0
    neg_aug_decay: Tuple[float, float] = (0.05, 0.45)
    neg_aug_types: Tuple[str, ...] = ("offset", "rotation", "shuffle")
    neg_aug_offset: Tuple[int, int] = (5, 15)
    neg_aug_rotation: Tuple[float, float] = (90.0, 180.0)
    neg_aug_block_len: Tuple[int, int] = (3, 8)
    # Prototype loss (ProtoNCE of PCL, Li et al. 2021), added to the contrastive loss with weight proto_weight (0: off).
    # From epoch proto_warmup_epochs on, the unaugmented training windows are clustered with spherical k-means at the
    # start of every epoch, once per entry of proto_clusters; both augmented views are pulled towards the prototype of
    # their window, with a temperature per prototype that grows with the spread of its cluster. proto_space: "backbone"
    # (the embedding used for clustering, cluster_mode=True) or "projection" (output of the projection head, as in PCL)
    proto_weight: float = 0.0
    # Predictive loss (as CPC, van den Oord et al. 2018), added with weight predictive_weight (0: off; nce loss with a
    # time-shifted view only): a small MLP predicts the projection of the time-shifted third view from the backbone
    # output of the anchor view (the embedding used for clustering) and the signed frame offset between the two, scored
    # with InfoNCE against the third views of the other windows and both views of the same window, so the prediction
    # has to carry what changes, not what stays constant within a video. Contrastive temperature, whole training
    predictive_weight: float = 0.0
    # Per-animal datasets with social context: size of the social part of the backbone output (the embedding used for
    # clustering is [own behavior | social context], see ContrastivePT)
    social_dim: int = 32
    # Slow whole-body pathway (0: off, as before): slow_dim values from all body parts of the animal together, averaged
    # in bins of slow_stride frames (see ContrastivePT.slow_features), placed between the own and the social part of
    # the backbone output
    slow_dim: int = 0
    slow_stride: int = 8
    # Weight of the contrastive loss itself (0: off, e.g. to train with the predictive loss and / or the regression
    # teacher only; the time-shifted view is still computed unless shift_view_mode="off"). Default 2.0 (SoftCLT recipe).
    contrastive_weight: float = 2.0
    proto_space: str = "backbone"
    proto_clusters: Tuple[int, ...] = (25, 50, 100)
    proto_warmup_epochs: int = 5
    aug_max_rot: int = 30
    aug_n_rot: int = 3
    aug_p_rot: float = 0.0  # 0.8 until 0.9.0 (silently off for per-animal data, whose within-animal edges were empty)
    aug_max_interp: int = 8
    aug_min_interp: int = 3        
    aug_p_interp: float = 0.4
    aug_noise_sigma: float = 0.03
    aug_p_noise: float = 0.4
    aug_node_drop_min: int = 1
    aug_node_drop_max: int = 2
    aug_p_node_drop: float = 0.4
    # Pose-tracking errors (training._augment_tracking_noise; body parts only, sizes in body lengths, each per window
    # with its probability): a body part filled with a straight line over aug_gap_min-aug_gap_max frames (what the
    # imputation makes of an untracked stretch), frame-wise jitter (sd aug_jitter_sigma), and 1-3 spikes (a body part
    # jumps by aug_spike_size body lengths for 1-2 frames and comes back). The speed channel follows the positions.
    aug_p_gap: float = 0.0
    aug_gap_min: int = 3
    aug_gap_max: int = 15
    aug_p_jitter: float = 0.0
    aug_jitter_sigma: float = 0.03
    aug_p_spike: float = 0.0
    aug_spike_size: Tuple[float, float] = (0.25, 1.5)
    # Probability per view to zero the imputation mask (fourth node channel, get_graph_dataset(include_imputation_mask=
    # True)), so that the embedding cannot rely on the mask alone; no effect without a mask
    aug_p_mask_drop: float = 0.3
    # Imputation-mask input handling (on datasets built with include_imputation_mask=True, 4th node channel):
    # use_imputation_mask_input=False strips channel 3 before the encoder (keeps standard 3-channel encoder input while
    # still allowing include_occlusion_view=True on the teacher). zero_mask_imputed=True zeroes (x, y, speed) of imputed
    # body parts and any incident edge where either endpoint is imputed (turning (0, 0, 0, 1) into a clean [MASK] token).
    use_imputation_mask_input: bool = True
    zero_mask_imputed: bool = False

    # fc loss
    elimination_topk: float = 0.1

    #info nce
    sim_threshold: float = 0.95

    # vicereg
    vicreg_lambda_inv: float = 25.0
    vicreg_lambda_var: float = 25.0
    vicreg_lambda_cov: float = 0.5
    vicreg_gamma: float = 1.0
    vicreg_eps: float = 1e-4

    # Shared bottleneck / lagged-window SSL options (2026-12-04: vamp2, softclt, lejepa)
    # loss_space: "bottleneck" (the code of BottleneckRegressionHead, requiring regression_bottleneck_dim > 0 so the
    # SSL loss and regression teacher shape the exact same embedding space) or "projection" (ContrastivePT projection
    # head). None (default): resolved by resolve_model_configs to "bottleneck" when regression_bottleneck_dim > 0 with
    # the regression teacher, else "projection".
    loss_space: Optional[str] = None
    # Lag in frames for the time-shifted third view fetched via BatchDictDataset.later_sample (0: in-window shift as
    # before; > 0: window temporal_lag_frames later in the same video). None (default): resolved by resolve_model_configs
    # to round(0.5 * fps) for softclt when meta_info["frame_rate"] is available, else 0.
    temporal_lag_frames: Optional[int] = None
    vamp2_eps: float = 1e-2
    softclt_topk: int = 5
    softclt_inst_alpha: float = 0.5
    softclt_temp_weight: float = 0.5
    lejepa_lambda: float = 0.05
    lejepa_slices: int = 256
    lejepa_knots: int = 17
    lejepa_t_max: float = 3.0


def _stored_window_len(meta_info: Optional[dict], preprocessed_object: Optional[tuple] = None) -> Optional[int]:
    """Infer the stored window length in frames from meta_info or preprocessed_object, if available."""
    if meta_info:
        shape_train = meta_info.get("shape_train")
        if isinstance(shape_train, (tuple, list)) and shape_train:
            first_shape = shape_train[0]
            if isinstance(first_shape, (tuple, list)) and len(first_shape) >= 2 and int(first_shape[1]) > 0:
                return int(first_shape[1])
    if isinstance(preprocessed_object, (tuple, list)) and preprocessed_object and isinstance(preprocessed_object[0], Mapping):
        train = preprocessed_object[0]
        if len(train) > 0:
            try:
                first = get_dt(train, next(iter(train.keys())))
                if isinstance(first, (tuple, list)) and len(first) > 0 and getattr(first[0], "ndim", 0) >= 2:
                    return int(first[0].shape[1])
            except Exception:
                pass
    return None


def resolve_model_configs(
    common_cfg: Optional[CommonFitCfg],
    teacher_cfg: Optional[TurtleTeacherCfg],
    contrastive_cfg: Optional[ContrastiveCfg],
    meta_info: Optional[dict] = None,
    preprocessed_object: Optional[tuple] = None,
    continue_training: Union[bool, str] = False,
    model_name: Optional[str] = None,
    stored_window: Optional[int] = None,
) -> None:
    """Resolve model- and data-dependent None sentinels on the config dataclasses in place.

    This is the single place where model defaults that depend on model_name or meta_info (frame rate, available
    views, stored window length) are finalized, so train_deepof_model, train_deepof_model_base, fit_* and
    Coordinates.deep_unsupervised_embedding stay consistent without duplicating defaults.
    """
    resolved_model = (
        str(model_name).lower()
        if model_name is not None
        else (str(common_cfg.model_name).lower() if common_cfg is not None else None)
    )
    loading_pretrained = (
        not continue_training
        and common_cfg is not None
        and isinstance(common_cfg.pretrained, str)
        and bool(common_cfg.pretrained)
        and os.path.exists(common_cfg.pretrained)
    )

    if teacher_cfg is not None:
        if teacher_cfg.use_turtle_teacher is None:
            teacher_cfg.use_turtle_teacher = (resolved_model == "contrastive") and (not loading_pretrained)
        if teacher_cfg.teacher_mode is None:
            teacher_cfg.teacher_mode = "regression" if resolved_model == "contrastive" else "turtle"
        if teacher_cfg.regression_bottleneck_dim is False or teacher_cfg.regression_bottleneck_dim == 0:
            teacher_cfg.regression_bottleneck_dim = None
        if str(teacher_cfg.teacher_mode).lower() == "regression":
            if teacher_cfg.include_edges_view is None:
                teacher_cfg.include_edges_view = True
            if teacher_cfg.include_angles_view is None:
                teacher_cfg.include_angles_view = bool(meta_info and meta_info.get("angle_columns"))
            if teacher_cfg.include_kinematics_view is None:
                teacher_cfg.include_kinematics_view = bool(meta_info and meta_info.get("kinematics_columns"))
            if teacher_cfg.include_nodes_view is None:
                teacher_cfg.include_nodes_view = not (
                    teacher_cfg.include_edges_view
                    or teacher_cfg.include_angles_view
                    or teacher_cfg.include_kinematics_view
                )
        else:
            if teacher_cfg.include_edges_view is None:
                teacher_cfg.include_edges_view = False
            if teacher_cfg.include_angles_view is None:
                teacher_cfg.include_angles_view = False
            if teacher_cfg.include_kinematics_view is None:
                teacher_cfg.include_kinematics_view = False
            if teacher_cfg.include_nodes_view is None:
                teacher_cfg.include_nodes_view = True

    if contrastive_cfg is not None and resolved_model == "contrastive":
        has_bn = bool(
            teacher_cfg is not None
            and teacher_cfg.use_turtle_teacher
            and str(teacher_cfg.teacher_mode).lower() == "regression"
            and teacher_cfg.regression_bottleneck_dim is not None
            and not isinstance(teacher_cfg.regression_bottleneck_dim, bool)
            and teacher_cfg.regression_bottleneck_dim > 0
        )
        if contrastive_cfg.loss_space is None:
            contrastive_cfg.loss_space = "bottleneck" if has_bn else "projection"
        if contrastive_cfg.contrastive_window is None:
            stored_win = stored_window if stored_window is not None else _stored_window_len(meta_info, preprocessed_object)
            if meta_info and meta_info.get("frame_rate"):
                win = max(1, int(round(float(meta_info["frame_rate"]))))
                contrastive_cfg.contrastive_window = min(win, int(stored_win)) if stored_win else win
            else:
                contrastive_cfg.contrastive_window = min(12, int(stored_win)) if stored_win else 12
        if contrastive_cfg.temporal_lag_frames is None:
            if (
                str(contrastive_cfg.contrastive_loss_function).lower() == "softclt"
                and meta_info
                and meta_info.get("frame_rate")
            ):
                contrastive_cfg.temporal_lag_frames = max(1, int(round(0.5 * float(meta_info["frame_rate"]))))
            else:
                contrastive_cfg.temporal_lag_frames = 0



#################
# MULTIPROCESSING
#################

def ddp_init_if_needed(use_ddp: bool = True, backend: str = "nccl"):  # pragma: no cover (DDP, not run in CI)
    import os
    import torch
    import torch.distributed as dist

    # If launched with srun (multiple tasks), map Slurm vars -> torchrun vars
    if "RANK" not in os.environ and "SLURM_PROCID" in os.environ:
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
        os.environ["LOCAL_RANK"] = os.environ.get("SLURM_LOCALID", "0")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")

    if not use_ddp or "RANK" not in os.environ or "WORLD_SIZE" not in os.environ or not torch.cuda.is_available():
        return False, 0, 1, 0

    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        return True, rank, world_size, local_rank

    dist.init_process_group(backend=backend, init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    return True, rank, world_size, local_rank


#################
# MISCELLANEOUS
#################

def _append_cfg(lines, title: str, cfg) -> None:
    if cfg is None:
        return

    lines.append(f"[{title}]")
    d = asdict(cfg)  # flat dict
    for k in d.keys(): 
        lines.append(f"{k}: {d[k]}")
    lines.append("")  # spacer


def unwrap_dp(model: torch.nn.Module) -> torch.nn.Module:
    # Works for nn.DataParallel and nn.parallel.DistributedDataParallel
    return model.module if hasattr(model, "module") else model

def move_to(x, device):
    if isinstance(x, (list, tuple)):
        return type(x)(move_to(xx, device) for xx in x)
    if isinstance(x, Mapping):
        return {k: move_to(v, device) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    return x







def save_model_info(
    ckpt_path: str,
    *,
    stage: str,
    epoch: Optional[int] = None,
    train_steps: Optional[int] = None,
    val_total: Optional[float] = None,
    score_value: Optional[float] = None,
    extra: Optional[dict] = None,
    common_cfg=None,
    teacher_cfg=None,
    vade_cfg=None,
    contrastive_cfg=None,
    model: Optional[nn.Module] = None,
    log_summary: Optional[Dict[str, Any]] = None,
    rebuild_spec: Optional[Dict[str, Any]] = None,
    save_weights: bool = True,
    resume_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Saves all config and training information for a freshly trained model (+ optionally the model weights).
    resume_state (training state to resume from, see training._training_state) is stored in the bundle as "resume".
    The bundle is written to a temporary file first, so an interruption while saving keeps the previous file intact."""
    info_path = os.path.splitext(ckpt_path)[0] + "_info.txt"
    lines = []
    lines.append(f"stage: {stage}")
    if epoch is not None:
        lines.append(f"epoch: {int(epoch)}")
    if train_steps is not None:
        lines.append(f"train_steps: {int(train_steps)}")
    if val_total is not None:
        lines.append(f"val_total: {float(val_total)}")
    if score_value is not None:
        lines.append(f"score_value: {float(score_value)}")
    lines.append("")

    if save_weights and (model is not None):
        lines.append("[checkpoint_format]")
        lines.append("ckpt_contains: bundle")
        keys = ["state_dict"]
        if rebuild_spec is not None: keys.append("rebuild_spec")
        if log_summary is not None: keys.append("log_summary")
        if resume_state is not None: keys.append("resume")
        lines.append("bundle_keys: " + ", ".join(keys))
        lines.append("")

    # Dump configs (unchanged)
    _append_cfg(lines, "common_cfg", common_cfg)
    _append_cfg(lines, "teacher_cfg", teacher_cfg)
    _append_cfg(lines, "vade_cfg", vade_cfg)
    _append_cfg(lines, "contrastive_cfg", contrastive_cfg)

    if extra:
        lines.append("[extra]")
        for k in sorted(extra.keys()):
            lines.append(f"{k}: {extra[k]}")
        lines.append("")

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    if save_weights and (model is not None):
        m = unwrap_dp(model)
        payload = {"state_dict": m.state_dict()}
        if rebuild_spec is not None:
            # A spec without them would load as a model of <= 0.9.0 (legacy encoder input layout): take them from the
            # model that is saved
            rebuild_spec = dict(rebuild_spec)
            if getattr(m, "input_layout", None) is not None:
                rebuild_spec.setdefault("input_layout", m.input_layout)
            rebuild_spec.setdefault("deepof_version", DEEPOF_VERSION)
            payload["rebuild_spec"] = rebuild_spec
        if log_summary is not None:
            payload["log_summary"] = log_summary
        if resume_state is not None:
            payload["resume"] = resume_state
        torch.save(payload, ckpt_path + ".tmp")
        _replace_file(ckpt_path + ".tmp", ckpt_path)

    with open(info_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _replace_file(src: str, dst: str, attempts: int = 10) -> None:
    """os.replace, retried for a while: on Windows a file that was just written can be locked for a moment (e.g. by a
    virus scanner)."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def recompute_edges(
    x: torch.Tensor,           # (B, T, N, 3) with [x,y,speed] per node
    edge_index: torch.Tensor,  # indices pairs of nodes to connect
) -> torch.Tensor:
    """
    Recompute edge distances from node coordinates.

    Returns:
        a: (B, T, E, 1) where a[..., e, 0] is the Euclidean distance between the
           two nodes specified by edge_index[e].
    """
    # vvvvv NEW block vvvvv
    if x.ndim != 4 or x.size(-1) < 2: # pragma: no cover
        raise ValueError(f"x must have shape (B,T,N,>=2). Got {tuple(x.shape)}")
    if edge_index.ndim != 2 or edge_index.size(-1) != 2: # pragma: no cover
        raise ValueError(f"edge_index must have shape (E,2). Got {tuple(edge_index.shape)}")

    coords = x[..., 0:2]  # (B,T,N,2)

    # Ensure edge_index on same device
    if edge_index.device != x.device:
        edge_index = edge_index.to(x.device)

    i = edge_index[:, 0].long()  # (E,)
    j = edge_index[:, 1].long()  # (E,)

    pi = coords.index_select(dim=2, index=i)  # (B,T,E,2)
    pj = coords.index_select(dim=2, index=j)  # (B,T,E,2)

    d2 = (pi - pj).pow(2).sum(dim=-1)         # (B,T,E)
    d = torch.sqrt(torch.clamp(d2, min=1e-12))  # (B,T,E)

    return d.unsqueeze(-1)  # (B,T,E,1)


# Unified checkpoint paths per model/run
def ckpt_paths(model_name: str, common_cfg : CommonFitCfg):
    ckpt_dir = os.path.join(common_cfg.output_path, "models", model_name.lower(), f"run_{common_cfg.run}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_val_path = os.path.join(ckpt_dir, "best_model_val")
    best_score_path = os.path.join(ckpt_dir, "best_model_score.pth")
    teacher_init_path = os.path.join(ckpt_dir, "model_teacher_init.pth")
    return ckpt_dir, best_val_path, best_score_path, teacher_init_path


def last_ckpt_path(model_name: str, common_cfg: CommonFitCfg) -> str:
    """Checkpoint of the most recent epoch (overwritten every epoch), the one to resume an interrupted training from."""
    return os.path.join(ckpt_paths(model_name, common_cfg)[0], "last_model.pth")


def check_model_inputs(
    preprocessed_object: Optional[tuple] = None,
    adjacency_matrix: Optional[np.ndarray] = None,
    meta_info: Optional[dict] = None,
    common_cfg: Optional[CommonFitCfg] = None,
    teacher_cfg: Optional[TurtleTeacherCfg] = None,
    vade_cfg: Optional[VaDECfg] = None,
    contrastive_cfg: Optional[ContrastiveCfg] = None,
    required_inputs: Optional[Dict[str, Any]] = None,
    continue_training: Union[bool, str] = False,
):
    """
    Checks and validates the main inputs and the resolved configs for model training.

    All problems are collected and raised together as a single ValueError.

    Args:
        preprocessed_object (tuple): (train, validation) data from the preprocessing.
        adjacency_matrix (np.ndarray): Square adjacency matrix of the body part graph.
        meta_info (dict): Meta info from the preprocessing.
        common_cfg (CommonFitCfg): Settings shared by all models.
        teacher_cfg (TurtleTeacherCfg): TURTLE teacher settings.
        vade_cfg (VaDECfg): VaDE settings.
        contrastive_cfg (ContrastiveCfg): Contrastive model settings.
        required_inputs (dict): Inputs without a default (name -> value); None counts as missing.
        continue_training (bool or str): False, "distill" or "resume" (see train_deepof_model).
    """
    # Loading a pretrained model (without further training) ignores all other inputs
    if (not continue_training and common_cfg is not None and common_cfg.pretrained is not None
            and os.path.exists(common_cfg.pretrained)):
        return

    # Validate against resolved copies so direct callers passing raw config dataclasses (with None sentinels) work
    # identically to train_deepof_model without mutating caller objects.
    teacher_cfg = copy.copy(teacher_cfg) if teacher_cfg is not None else None
    contrastive_cfg = copy.copy(contrastive_cfg) if contrastive_cfg is not None else None
    resolve_model_configs(
        common_cfg=common_cfg,
        teacher_cfg=teacher_cfg,
        contrastive_cfg=contrastive_cfg,
        meta_info=meta_info,
        preprocessed_object=preprocessed_object,
        continue_training=continue_training,
    )

    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    def is_int(v, minimum):
        return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= minimum

    def is_number(v, minimum=None, maximum=None, strict_min=False):
        if not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, bool):
            return False
        if minimum is not None and (v <= minimum if strict_min else v < minimum):
            return False
        return maximum is None or v <= maximum

    def one_of(name, value, options):
        check(value in options, f"\"{name}\" needs to be one of {options}, got {value!r}")

    # --- Required inputs and data
    for name, value in (required_inputs or {}).items():
        check(value is not None, f"\"{name}\" is required")
    check(
        isinstance(preprocessed_object, (tuple, list)) and len(preprocessed_object) == 2,
        "\"preprocessed_object\" needs to be the (train, validation) pair returned by the preprocessing",
    )
    adj = np.asarray(adjacency_matrix) if adjacency_matrix is not None else None
    check(
        adj is not None and adj.ndim == 2 and adj.shape[0] == adj.shape[1],
        "\"adjacency_matrix\" needs to be a square 2D array",
    )
    check(meta_info is not None, "\"meta_info\" is required")

    # --- Shared settings
    if common_cfg is not None:
        model_name = str(common_cfg.model_name).lower()
        encoder_type = str(common_cfg.encoder_type).lower()
        one_of("model_name", model_name, ["vade", "vqvae", "contrastive"])
        one_of("encoder_type", encoder_type, ["recurrent", "tcn", "transformer"])
        from deepof.clustering.models_new import INPUT_LAYOUTS
        one_of("input_layout", common_cfg.input_layout, list(INPUT_LAYOUTS))
        check(is_int(common_cfg.batch_size, 2), "\"batch_size\" needs to be an integer greater than 1")
        check(is_int(common_cfg.latent_dim, 1), "\"latent_dim\" needs to be an integer greater than 0")
        check(is_int(common_cfg.epochs, 1), "\"epochs\" needs to be an integer greater than 0")
        check(is_number(common_cfg.learning_rate, 0, strict_min=True), "\"learning_rate\" needs to be greater than 0")
        check(is_int(common_cfg.lr_warmup_epochs, 0), "\"lr_warmup_epochs\" needs to be an integer >= 0")
        if model_name in ("vade", "vqvae"):
            check(is_int(common_cfg.n_components, 1), "\"n_clusters\" needs to be an integer greater than 0")
            check(
                meta_info is None or node_channels(meta_info) == 3,
                "The imputation mask (get_graph_dataset(include_imputation_mask=True)) is only supported by the "
                "contrastive model so far; preprocess the data without it",
            )
            check(
                meta_info is None or not meta_info.get("social_nodes"),
                "The social context of per-animal datasets is only supported by the contrastive model so far; use "
                "get_graph_dataset(per_animal=True, social_context=False)",
            )
        if model_name == "vqvae":
            check(is_number(common_cfg.vq_beta, 0), "\"vq_beta\" needs to be >= 0")
            check(is_int(common_cfg.vq_warmup_epochs, 0), "\"vq_warmup_epochs\" needs to be an integer >= 0")
            check(is_number(common_cfg.vq_ema_decay, 0) and common_cfg.vq_ema_decay < 1,
                  "\"vq_ema_decay\" needs to be in [0, 1)")
            check(is_number(common_cfg.vq_restart_below, 0) and (not is_int(common_cfg.n_components, 1)
                  or common_cfg.vq_restart_below < 1 / common_cfg.n_components),
                  "\"vq_restart_below\" needs to be >= 0 and below the uniform usage share 1 / n_clusters")
            if (is_int(common_cfg.vq_warmup_epochs, 0) and is_int(common_cfg.epochs, 1)
                    and common_cfg.vq_warmup_epochs >= common_cfg.epochs):
                warnings.warn(f"vq_warmup_epochs={common_cfg.vq_warmup_epochs} >= epochs={common_cfg.epochs}: the "
                              f"warm-up is shortened to {common_cfg.epochs - 1} epoch(s).")
        if encoder_type == "tcn":
            check(is_int(common_cfg.tcn_conv_filters, 1), "\"tcn_conv_filters\" needs to be an integer greater than 0")
            check(is_int(common_cfg.tcn_kernel_size, 1), "\"tcn_kernel_size\" needs to be an integer greater than 0")
            check(is_int(common_cfg.tcn_conv_stacks, 1), "\"tcn_conv_stacks\" needs to be an integer greater than 0")
            dil = common_cfg.tcn_conv_dilations
            check(
                isinstance(dil, (tuple, list)) and len(dil) > 0 and all(is_int(d, 1) for d in dil),
                "\"tcn_conv_dilations\" needs to be a non-empty tuple of positive integers",
            )
    else:
        model_name = None

    # --- VaDE
    if vade_cfg is not None and model_name == "vade":
        kl_modes = ["linear", "sigmoid", "tf_sigmoid"]
        one_of("kl_annealing_mode", str(vade_cfg.kl_annealing_mode).lower(), kl_modes)
        one_of("kl_annealing_mode_pretrain", str(vade_cfg.kl_annealing_mode_pretrain).lower(), kl_modes)
        check(not vade_cfg.temporal_cohesion_weight, "\"temporal_cohesion_weight\" compares neighbouring windows of a "
              "batch, but VaDE batches are shuffled across videos; leave it at 0")

    # --- Contrastive
    if contrastive_cfg is not None and model_name == "contrastive":
        c = contrastive_cfg
        one_of("contrastive_similarity_function", str(c.contrastive_similarity_function).lower(),
               ["cosine", "dot", "euclidean", "edit"])
        one_of("contrastive_loss_function", str(c.contrastive_loss_function).lower(),
               ["nce", "fc", "dcl", "hard_dcl", "vicreg", "vamp2", "softclt", "lejepa"])
        one_of("loss_space", str(getattr(c, "loss_space", "projection")).lower(), ["projection", "bottleneck"])
        check(is_int(getattr(c, "temporal_lag_frames", 0), 0), "\"temporal_lag_frames\" needs to be an integer >= 0")
        if str(getattr(c, "loss_space", "projection")).lower() == "bottleneck":
            has_bn = (teacher_cfg is not None and teacher_cfg.use_turtle_teacher
                      and teacher_cfg.teacher_mode == "regression"
                      and is_int(teacher_cfg.regression_bottleneck_dim, 1))
            check(has_bn, "\"loss_space\"=\"bottleneck\" needs the regression teacher with regression_bottleneck_dim > 0")
        check(is_number(c.temperature, 0, strict_min=True), "\"temperature\" needs to be greater than 0")
        check(c.temperature_end is None or is_number(c.temperature_end, 0, strict_min=True),
              "\"temperature_end\" needs to be None or greater than 0")
        one_of("temperature_schedule", str(c.temperature_schedule).lower(), ["ramp", "linear", "cycle"])
        check(is_int(c.temperature_cycle_epochs, 2), "\"temperature_cycle_epochs\" needs to be an integer >= 2")
        one_of("shift_view_mode", str(c.shift_view_mode).lower(), ["schedule", "off", "soft_positive", "neg_aug"])
        check(is_number(c.neg_aug_weight, 0, strict_min=True), "\"neg_aug_weight\" needs to be greater than 0")
        check(is_number(c.neg_aug_shift_fraction, 0, 1), "\"neg_aug_shift_fraction\" needs to be between 0 and 1")
        check(is_number(c.neg_aug_shift_start, 0, strict_min=True), "\"neg_aug_shift_start\" needs to be greater than 0")
        check(is_number(c.neg_aug_shift_floor, 0) and (not is_number(c.neg_aug_shift_start, 0)
                                                      or c.neg_aug_shift_floor <= c.neg_aug_shift_start),
              "\"neg_aug_shift_floor\" needs to be between 0 and \"neg_aug_shift_start\"")
        d = c.neg_aug_decay
        check(isinstance(d, (tuple, list)) and len(d) == 2 and all(is_number(v, 0, 1) for v in d) and d[0] <= d[1],
              "\"neg_aug_decay\" needs to be a (start, end) pair of training fractions with 0 <= start <= end <= 1")
        check(
            isinstance(c.neg_aug_types, (tuple, list)) and len(c.neg_aug_types) > 0
            and all(t in ("offset", "rotation", "shuffle") for t in c.neg_aug_types),
            "\"neg_aug_types\" needs to be a non-empty tuple of \"offset\", \"rotation\" and \"shuffle\"",
        )
        for name, minimum, maximum, integer in (
            ("neg_aug_offset", 1, None, True),
            ("neg_aug_rotation", 0, 180, False),
            ("neg_aug_block_len", 1, None, True),
        ):
            r = getattr(c, name)
            check(
                isinstance(r, (tuple, list)) and len(r) == 2
                and all((is_int(v, minimum) if integer else is_number(v, minimum, maximum, strict_min=True)) for v in r)
                and r[0] <= r[1],
                f"\"{name}\" needs to be a (min, max) pair with {minimum} {'<=' if integer else '<'} min <= max"
                + (f" <= {maximum}" if maximum is not None else ""),
            )
        check(is_number(c.soft_temporal_tau, 0), "\"soft_temporal_tau\" needs to be >= 0")
        check(is_number(c.proto_weight, 0), "\"proto_weight\" needs to be >= 0")
        check(is_number(c.predictive_weight, 0), "\"predictive_weight\" needs to be >= 0")
        check(is_number(c.contrastive_weight, 0), "\"contrastive_weight\" needs to be >= 0")
        if c.contrastive_weight == 0:
            regression = (teacher_cfg is not None and teacher_cfg.use_turtle_teacher
                          and teacher_cfg.teacher_mode == "regression"
                          and is_number(teacher_cfg.lambda_regression, 0, strict_min=True))
            check(is_number(c.predictive_weight, 0, strict_min=True) or regression,
                  "\"contrastive_weight\"=0 needs another loss: the predictive loss (\"predictive_weight\" > 0) or the "
                  "regression teacher (teacher_mode=\"regression\" with lambda_regression > 0)")
        if is_number(c.predictive_weight, 0, strict_min=True):
            check(str(c.contrastive_loss_function).lower() == "nce" and str(c.shift_view_mode).lower() != "off",
                  "\"predictive_weight\" > 0 needs the time-shifted view: contrastive_loss_function=\"nce\" and "
                  "shift_view_mode other than \"off\"")
        one_of("proto_space", str(c.proto_space).lower(), ["backbone", "projection"])
        check(
            isinstance(c.proto_clusters, (tuple, list)) and len(c.proto_clusters) > 0
            and all(is_int(k, 2) for k in c.proto_clusters),
            "\"proto_clusters\" needs to be a non-empty tuple of integers >= 2",
        )
        check(is_int(c.proto_warmup_epochs, 0), "\"proto_warmup_epochs\" needs to be an integer >= 0")
        if is_number(c.proto_weight, 0, strict_min=True) and is_int(c.proto_warmup_epochs, 0) and c.proto_warmup_epochs >= common_cfg.epochs:
            warnings.warn(
                f"proto_warmup_epochs={c.proto_warmup_epochs} >= epochs={common_cfg.epochs}: the prototype loss is never used."
            )
        check(is_number(c.elimination_topk, 0, 1), "\"elimination_topk\" needs to be between 0 and 1")
        check(is_int(c.contrastive_window, 1), "\"contrastive_window\" needs to be an integer greater than 0")
        for name in ("aug_p_shift", "aug_p_rot", "aug_p_interp", "aug_p_noise", "aug_p_node_drop", "aug_p_mask_drop",
                     "aug_p_gap", "aug_p_jitter", "aug_p_spike"):
            check(is_number(getattr(c, name), 0, 1), f"\"{name}\" is a probability and needs to be between 0 and 1")
        check(is_number(c.aug_noise_sigma, 0), "\"aug_noise_sigma\" needs to be >= 0")
        check(is_number(c.aug_jitter_sigma, 0), "\"aug_jitter_sigma\" needs to be >= 0")
        size = c.aug_spike_size
        check(isinstance(size, (tuple, list)) and len(size) == 2 and all(is_number(v, 0, strict_min=True) for v in size)
              and size[0] <= size[1], "\"aug_spike_size\" needs to be a (min, max) pair with 0 < min <= max (body lengths)")
        for lo, hi, minimum in (
            ("aug_min_shift", "aug_max_shift", 0),
            ("aug_min_interp", "aug_max_interp", 0),
            ("aug_node_drop_min", "aug_node_drop_max", 0),
            ("aug_gap_min", "aug_gap_max", 1),
        ):
            vlo, vhi = getattr(c, lo), getattr(c, hi)
            check(is_int(vlo, minimum) and is_int(vhi, minimum) and vlo <= vhi,
                  f"\"{lo}\" and \"{hi}\" need to be integers >= {minimum} with {lo} <= {hi}")
        neg_lo, neg_hi = c.aug_neg_min_shift, c.aug_neg_max_shift
        for name, v in (("aug_neg_min_shift", neg_lo), ("aug_neg_max_shift", neg_hi)):
            check(v is None or is_int(v, 1), f"\"{name}\" needs to be None or an integer greater than 0")
        if is_int(neg_lo, 1) and is_int(neg_hi, 1):
            check(neg_lo <= neg_hi, "\"aug_neg_min_shift\" needs to be <= \"aug_neg_max_shift\"")

    # --- Teacher
    if teacher_cfg is not None and teacher_cfg.use_turtle_teacher:
        views = [teacher_cfg.include_nodes_view, teacher_cfg.include_edges_view, teacher_cfg.include_angles_view,
                 teacher_cfg.include_kinematics_view]
        if model_name != "contrastive":  # the contrastive model has no latent view
            views.append(teacher_cfg.include_latent_view)
        check(any(bool(v) for v in views), "The TURTLE teacher needs at least one included view")
        check(is_int(teacher_cfg.teacher_batch_size, 1), "\"teacher_batch_size\" needs to be an integer greater than 0")
        one_of("teacher_mode", teacher_cfg.teacher_mode, ["turtle", "regression"])
        has_kinematics = meta_info is not None and len(meta_info.get("kinematics_columns", [])) > 0
        if teacher_cfg.include_kinematics_view:
            check(teacher_cfg.teacher_mode == "regression",
                  "\"include_kinematics_view\" is only available with teacher_mode=\"regression\"")
            check(has_kinematics and "frame_rate" in meta_info, "\"include_kinematics_view\" needs kinematics in the "
                  "preprocessed data: get_graph_dataset(..., include_kinematics=True)")
            check(is_number(teacher_cfg.kinematics_segments_per_second, 0, strict_min=True),
                  "\"kinematics_segments_per_second\" needs to be > 0")
        if has_kinematics and teacher_cfg.teacher_mode == "turtle" and teacher_cfg.include_angles_view:
            check(False, "The TURTLE angle view does not separate the angles from the kinematics: preprocess without "
                  "include_kinematics, or use teacher_mode=\"regression\"")
        parts = tuple(teacher_cfg.nodes_view_parts) if isinstance(teacher_cfg.nodes_view_parts, (tuple, list)) else ()
        check(len(parts) > 0 and set(parts) <= {"positions", "speeds"},
              f"\"nodes_view_parts\" needs to be a non-empty subset of (\"positions\", \"speeds\"), "
              f"got {teacher_cfg.nodes_view_parts!r}")
        if teacher_cfg.teacher_mode == "turtle" and teacher_cfg.include_nodes_view:
            check(set(parts) == {"positions", "speeds"},
                  "\"nodes_view_parts\" is only available with teacher_mode=\"regression\"")
        if teacher_cfg.include_angles_view and isinstance(preprocessed_object, (tuple, list)) and preprocessed_object:
            train = preprocessed_object[0]
            first = get_dt(train, list(train.keys())[0])
            check(len(first) > 2 and np.size(first[2]) > 0,
                  "\"include_angles_view\" needs angles in the preprocessed data: get_graph_dataset(..., include_angles=True)")
        if teacher_cfg.teacher_mode == "regression":
            check(model_name == "contrastive", "teacher_mode=\"regression\" is only available for the contrastive model")
            check(is_number(teacher_cfg.lambda_regression, 0), "\"lambda_regression\" needs to be >= 0")
            check(is_int(teacher_cfg.angle_segments, 1), "\"angle_segments\" needs to be an integer greater than 0")
            frames = teacher_cfg.regression_target_frames
            check(frames is None or is_int(frames, 1),
                  "\"regression_target_frames\" needs to be None or an integer greater than 0")
            if frames is not None and is_int(frames, 1) and is_int(teacher_cfg.angle_segments, 1):
                check(teacher_cfg.angle_segments <= frames,
                      "\"angle_segments\" can not exceed \"regression_target_frames\"")
            bottleneck = teacher_cfg.regression_bottleneck_dim
            check(bottleneck is None or is_int(bottleneck, 1),
                  "\"regression_bottleneck_dim\" needs to be None or an integer greater than 0")
            shifts = teacher_cfg.regression_future_shifts
            check(isinstance(shifts, (tuple, list)) and all(is_int(s, 1) for s in shifts) and len(set(shifts)) == len(shifts),
                  f"\"regression_future_shifts\" needs to be a tuple of different integers > 0 (frames), got {shifts!r}")
            one_of("shifted_target_missing", str(teacher_cfg.shifted_target_missing).lower(), ["own", "skip"])
            median, smooth = teacher_cfg.regression_clean_median, teacher_cfg.regression_clean_smooth
            check(is_int(median, 0) and (median == 0 or (median >= 3 and median % 2 == 1)),
                  f"\"regression_clean_median\" needs to be 0 (off) or an odd integer >= 3 (frames), got {median!r}")
            check(is_int(smooth, 0) and (smooth == 0 or (smooth >= 5 and smooth % 2 == 1)),
                  f"\"regression_clean_smooth\" needs to be 0 (off) or an odd integer >= 5 (frames), got {smooth!r}")
            check(is_number(teacher_cfg.regression_clean_clip, 0) and teacher_cfg.regression_clean_clip < 0.5,
                  "\"regression_clean_clip\" needs to be a quantile between 0 (off) and 0.5")
            check(isinstance(teacher_cfg.include_occlusion_view, bool), "\"include_occlusion_view\" needs to be a bool")
            if teacher_cfg.include_occlusion_view:
                check(meta_info is not None and int(meta_info.get("node_channels", 3)) >= 4,
                      "\"include_occlusion_view\" needs the imputation mask in the preprocessed data: "
                      "get_graph_dataset(..., include_imputation_mask=True)")
            weights = teacher_cfg.regression_view_weights
            if weights is not None:
                included = [f"nodes_{p}" for p in parts if teacher_cfg.include_nodes_view] + [
                    v for v in ("edges", "angles", "kinematics", "occlusion") if getattr(teacher_cfg, f"include_{v}_view")]
                if teacher_cfg.include_social_view and (meta_info or {}).get("social_nodes"):
                    included.append("social")
                if isinstance(shifts, (tuple, list)):
                    included += [f"{v}+{s}" for s in shifts for v in list(included)]
                check(isinstance(weights, Mapping) and set(weights) <= set(included),
                      f"\"regression_view_weights\" needs to be a dict with keys of the included views {included}, "
                      f"got {weights!r}")
                if isinstance(weights, Mapping):
                    numeric = all(is_number(w, 0) for w in weights.values())
                    check(numeric, "\"regression_view_weights\" need to be numbers >= 0")
                    if numeric:
                        check(any(weights.get(v, 1.0) > 0 for v in included),
                              "\"regression_view_weights\" need at least one included view with a weight > 0")
            if contrastive_cfg is not None and is_int(teacher_cfg.angle_segments, 1):
                check(teacher_cfg.angle_segments <= contrastive_cfg.contrastive_window,
                      "\"angle_segments\" can not exceed \"contrastive_window\"")

    if contrastive_cfg is not None and model_name == "contrastive":
        check(isinstance(contrastive_cfg.use_imputation_mask_input, bool),
              "\"use_imputation_mask_input\" needs to be a bool")
        check(isinstance(contrastive_cfg.zero_mask_imputed, bool),
              "\"zero_mask_imputed\" needs to be a bool")
        if contrastive_cfg.zero_mask_imputed:
            check(meta_info is not None and int(meta_info.get("node_channels", 3)) >= 4,
                  "\"zero_mask_imputed\" needs the imputation mask in the preprocessed data: "
                  "get_graph_dataset(..., include_imputation_mask=True)")

    if errors:
        raise ValueError("Invalid model inputs:\n  - " + "\n  - ".join(errors))


@contextmanager
def _inference_state(model: nn.Module, device: torch.device, cluster_mode: Optional[bool] = None):
    """Temporarily put a model on `device` in eval mode (and cluster mode, if given); restore its state afterwards."""
    was_training = model.training
    try:
        original_device = next(model.parameters()).device
    except StopIteration:  # pragma: no cover
        original_device = None
    has_cluster_mode = cluster_mode is not None and hasattr(model, "cluster_mode")
    original_cluster_mode = model.cluster_mode if has_cluster_mode else None

    model.to(device).eval()
    if has_cluster_mode:
        model.cluster_mode = cluster_mode
    try:
        yield model
    finally:
        model.train(was_training)
        if original_device is not None:
            model.to(original_device)
        if has_cluster_mode:
            model.cluster_mode = original_cluster_mode


def _extract_pair_to_gate_key(
    coordinates,
    extract_pair: Optional[list],
) -> Any:
    """
    Convert extract_pair list to the gate key used in soft_counts_dict.
    """
    animal_ids = coordinates._animal_ids
    if extract_pair is None:
        if len(animal_ids) == 1:
            return ""
        elif len(animal_ids) >= 2:
            return (animal_ids[0], animal_ids[1])
        else: # pragma: no cover
            raise AssertionError("No animal IDs found in coordinates._animal_ids.")

    if extract_pair == [""]:
        return ""

    if not isinstance(extract_pair, list) or len(extract_pair) != 2: # pragma: no cover
        raise AssertionError(
            "extract_pair must be a list with two animal ids or [\"\"] in case of a single mouse!"
        )

    id1, id2 = extract_pair
    if id1 not in animal_ids or id2 not in animal_ids: # pragma: no cover
        raise AssertionError(
            f"Animal IDs {id1}, {id2} not found in coordinates._animal_ids: {animal_ids}"
        )

    return (id1, id2)


def embedding_per_video(
    coordinates: coordinates,
    to_preprocess: table_dict,
    model: nn.Module,
    meta_info: dict,
    supervised_annotations: table_dict = None,
    scale: str = "standard",
    animal_id: str = None,
    extract_pair: list = None,
    global_scaler: Any = None,
    softcounts_extraction_method = None,
    embedding_gates: str = "Center",
    states_per_gate: Union[int, list] = 30,
    quality_threshold: float = 0.75,
    frac_bps_below: float = 0.5,
    samples_max: Optional[int] = None,
    M_gates: int = 1,
    n_micro: int = 200,
    lagtime: int = 3,
    temporal_smooth_win: int = 5,
    decode_method: str = "viterbi_macro",
    decode_sticky: float = 0.15,
    decode_emit_tau: float = 0.25,
    cluster_mode: bool = False,
    split_factor: float = 3.0,
    embedding_path: Optional[str] = None,
    table_suffix: str = "",
    social_share: Optional[float] = None,
    embedding_space: Optional[str] = None,
    view_weights: Optional[Dict[str, float]] = None,
    n_consensus_seeds: int = 10,
    consensus_min_support: float = 0.5,
    consensus_max_atoms: int = 8000,
    consensus_animals: Optional[Union[str, Tuple[str, ...], list]] = None,
):  # pragma: no cover
    """Use a previously trained model to produce embeddings and soft_counts per experiment in table_dict format.

    Args:
        coordinates (coordinates): deepof.Coordinates object for the project at hand.
        to_preprocess (table_dict): dictionary with (merged) features to process.
        model (nn.Module): trained deepof unsupervised model (VaDE, VQVAE or contrastive) to run inference with.
        meta_info (dict): meta_info dictionary containing information regarding dataset preprocessing.
        supervised_annotations (table_dict): table dict with supervised annotations per experiment.
        pretrained (bool): whether to use the specified pretrained model to recluster the data.
        scale (str): The type of scaler to use within animals. Defaults to 'standard', but can be changed to 'minmax', 'robust', or False. Use the same that was used when training the original model.
        animal_id (str): if more than one animal is present, provide the ID(s) of the animal(s) to include.
        global_scaler (Any): trained global scaler produced when processing the original dataset.
        softcounts_extraction_method (str): Method used for softcounts extraction for contrastive models: None (uses
            model decoder for VaDE/VQVAE, or "modularity" for contrastive models), "modularity" (default: microstates
            merged greedily by observed transition modularity + Viterbi decoding, M_gates=1, states_per_gate=30),
            "consensus" (optional multi-seed consensus modularity via deepof.post_hoc.get_contrastive_soft_counts_consensus:
            runs n_consensus_seeds modularity fits, eliminates unsupported orphan states, applies post-consensus Viterbi,
            and supports automatic K* = median(max_q) when states_per_gate is None or "auto"), "bace", "kmeans",
            "msm" (MSM-PCCA), "combined" (PCCA with oversized state split), "pcca_counts", "gmm", or "msm_chaos" (deprecated).
        states_per_gate (int, list, or "auto"/None): Number of clusters per gate (default 30 with M_gates=1). With
            softcounts_extraction_method="consensus", pass None or "auto" to select K* = median(max_q) automatically.
        split_factor (float): Only for "combined": states holding more than split_factor / states_per_gate of the samples are split into round(share * states_per_gate) sub-states, so the number of clusters can grow. Defaults to 3.
        embedding_gates (str): Body part used for distance binning when M_gates > 1 (default M_gates=1 uses no gates).
        samples_max (int): Maximum number of frames embedded per video; longer videos are cut at this number of frames. None (default) embeds all frames.
        embedding_path (str): Very large projects: folder for the embedding tables of the model (one DuckDB file per video, <embedding_path>/<video>/database.duckdb), e.g. in the model's folder, so that the embeddings of several models can coexist and deleting the folder frees the space. None (default): the project's Tables folder.
        table_suffix (str): Appended to the names of the soft count tables saved in the project (see soft_counts_from_embeddings), so that readouts of several models can run in parallel.
        embedding_space (str): Contrastive models trained with the regression teacher: "bottleneck" (default whenever the
            checkpoint has a regression bottleneck, unnormalized), "views" (predicted regression views, columns not
            standardized), or "backbone" (backbone output, columns standardized). None (default) selects "bottleneck"
            when available, else "views" for per-animal social models, else "backbone".
        view_weights (dict): Only for embedding_space="views": {view: weight} on the squared distances of single views (e.g. {"social": 2.0}), missing views weigh 1; the views of a model are in model.view_projection["layout"].
        social_share (float): Only for embedding_space="backbone" and per-animal models with social context: share (between 0 and 1) of the social part of the embedding in the distances used for clustering.
        n_consensus_seeds (int): Only for softcounts_extraction_method="consensus": number of readout seeds to combine (default 10).
        consensus_min_support (float): Only for softcounts_extraction_method="consensus": minimum fraction of seeds supporting each consensus state (default 0.5).
        consensus_max_atoms (int): Only for softcounts_extraction_method="consensus": max label-tuple atoms for exact UPGMA linkage (default 8000).
        consensus_animals (str or sequence of str): Only for per-animal datasets with softcounts_extraction_method="consensus":
            optional focal animal ID(s) to cluster (e.g. "B"), while returning embeddings for all animals.

    Returns:
        embeddings (table_dict): embeddings per experiment.
        soft_counts (table_dict): soft_counts per experiment.

    """

    extract_pair = _extract_pair_to_gate_key(coordinates, extract_pair)
    methods = {"gmm", "bace", "msm", "kmeans", "combined", "msm_chaos", "modularity", "pcca_counts", "consensus"}
    if softcounts_extraction_method is not None and softcounts_extraction_method not in methods: # pragma: no cover
        raise ValueError(f"\"softcounts_extraction_method\" needs to be None or one of {sorted(methods)}!")
    if softcounts_extraction_method == "msm_chaos":
        warnings.warn("softcounts_extraction_method=\"msm_chaos\" (the former \"combined\") is deprecated and will be "
                      "removed; \"combined\" now splits oversized MSM-PCCA states instead.", DeprecationWarning)

    # at some point _check_enum_inputs will get moved somewhere else and be reworked to function as a general guard function 
    deepof.visuals_utils._check_enum_inputs(
        coordinates,
        animal_id=animal_id,
    )

    embeddings = {}
    soft_counts = {}
    #interim
    file_name='unsup'


    graph = False
    # The contrastive model only consists out of an encoder and hence needs additional soft_counts extraction
    contrastive = isinstance(model, deepof.clustering.models_new.ContrastivePT)
    if contrastive and softcounts_extraction_method is None:
        softcounts_extraction_method = "modularity"
    if embedding_space is None:
        _proj = getattr(model, "view_projection", None) if contrastive else None
        if contrastive and (_proj or {}).get("bottleneck"):
            embedding_space = "bottleneck"
        elif contrastive and getattr(model, "social_nodes", 0):
            embedding_space = "views"
        else:
            embedding_space = "backbone"
    if embedding_space not in ("views", "backbone", "bottleneck"):
        raise ValueError(f"\"embedding_space\" needs to be \"views\", \"backbone\" or \"bottleneck\", got "
                         f"{embedding_space!r}.")
    projection = (getattr(model, "view_projection", None) if contrastive and embedding_space != "backbone" else None)
    if embedding_space == "bottleneck" and not (projection or {}).get("bottleneck"):
        raise ValueError("embedding_space=\"bottleneck\" needs a model trained with regression_bottleneck_dim.")
    if view_weights and embedding_space == "bottleneck":
        raise ValueError("view_weights are weights of the views: use embedding_space=\"views\".")
    if embedding_space == "views" and projection is None:
        print("\033[33mInfo! No regression head is stored with this model: the embedding stays in the backbone space "
              "(embedding_space=\"backbone\").\033[0m")
    if view_weights and projection is None:
        raise ValueError("view_weights need embedding_space=\"views\" and a model with a stored regression head.")
    if social_share is not None and projection is not None:
        raise ValueError("social_share rescales backbone columns: use view_weights={\"social\": ...} in the view space "
                         "or embedding_space=\"backbone\".")
    if projection is not None:
        project_to_views(np.zeros((1, projection_input_dim(projection)), dtype=np.float32), projection, view_weights)  # input check
        # The view space and the bottleneck are computed from the backbone output (with cluster_mode=False the model
        # returns the projection-head output, which the regression head can not take)
        cluster_mode = True
    social_dim = int(getattr(model, "social_dim", 0)) if getattr(model, "social_nodes", 0) else 0
    _social_column_weights(social_share, social_dim, social_dim + 1, softcounts_extraction_method)  # input check
    if str(model.encoder.spatial_gnn_block) == "CensNetConvPT()":
        graph = True 
    
    keys_to_drop=[]
    model_tables = embedding_path or os.path.join(coordinates._project_path, coordinates._project_name, 'Tables')
    window_size = model.window_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The caller's model keeps its device, train/eval mode and cluster_mode
    with _inference_state(model, device, cluster_mode=cluster_mode if contrastive else None):
        # Per-animal datasets (get_graph_dataset(per_animal=True)): to_preprocess is {animal: table_dict}; every animal
        # of a video is embedded on its own and stored under "<video>::<animal>" until the soft counts are extracted
        # (one clustering for all animals)
        per_animal = bool(meta_info.get("per_animal")) and graph
        if per_animal and animal_id is not None:
            raise ValueError("animal_id can not be combined with a per-animal dataset (all animals are embedded).")
        sources = ({a: to_preprocess[a] for a in meta_info["animal_ids"]} if per_animal else {None: to_preprocess})
        pairs = [(animal, key) for animal, source in sources.items() for key in source.keys()]
        for animal, key in tqdm.tqdm(pairs, desc=f"{'Computing embeddings':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table"):
            out_key = f"{key}{deepof.data.PER_ANIMAL_SEP}{animal}" if per_animal else key

            dict_to_preprocess = sources[animal].filter_videos([key])
            #preload datatable in case it is not already, as this will only contain a single table and hence avoid double loading in get_graph_dataset
            dict_to_preprocess[key]=get_dt(dict_to_preprocess,key)
            _coord_cols = [
                c for c in dict_to_preprocess[key].columns
                if isinstance(c, tuple) and len(c) == 2 and c[1] in ("x", "y")
            ]
            if dict_to_preprocess[key].isna().all().all() or (
                _coord_cols and dict_to_preprocess[key][_coord_cols].isna().all().all()
            ):
                keys_to_drop.append(out_key)
                continue

            #creates a new line to ensure that the outer loading bar does not get overwritten by the inner ones
            print("")

            n_channels = 3
            if graph:
                processed_exp, processed_meta, _, _, _ = coordinates.get_graph_dataset(
                    animal_id=animal if per_animal else animal_id,
                    _focal=per_animal,
                    precomputed_tab_dict=dict_to_preprocess,
                    preprocess=True,
                    scale=scale,
                    window_size=window_size,
                    window_step=1,
                    pretrained_scaler=deepof.data.animal_scaler(global_scaler, animal) if per_animal else global_scaler,
                    samples_max=samples_max,
                    dist_standardize=meta_info['dist_standardize'],
                    speed_standardize=meta_info['speed_standardize'] ,
                    coord_standardize=meta_info['coord_standardize'],
                    # coordinates divided by each animal's own body length as in training (False if not stored)
                    mouse_size_normalization=meta_info.get('mouse_size_normalization', False),
                    # centering and window alignment as in training (meta_info of older versions: neither)
                    center=meta_info.get('center', False),
                    align=meta_info.get('align') or False,
                    align_per_window=meta_info.get('align_per_window', False),
                    include_angles=False,
                    include_kinematics=False,
                    per_animal=False,
                    # windows of this single video are loaded completely below anyway; saving them (very large
                    # projects) would only write them to disk and replace the training windows (table "preprocessed")
                    return_as_paths=False,
                )
                n_channels = node_channels(processed_meta)
                model_channels = getattr(model, "input_shape", (None,) * 3)[-1]
                if model_channels is not None and model_channels != n_channels:
                    raise ValueError(
                        f"The model was trained on {model_channels} node features per body part, the data has {n_channels}: "
                        "use the to_preprocess of a get_graph_dataset call with the same include_imputation_mask setting as in "
                        "training."
                    )

            else:

                processed_exp, _, _ = dict_to_preprocess.preprocess(
                    coordinates=coordinates,
                    scale=scale,
                    window_size=window_size,
                    window_step=1,
                    shuffle=False,
                    pretrained_scaler=global_scaler,
                    dist_standardize=meta_info['dist_standardize'],
                    speed_standardize=meta_info['speed_standardize'] ,
                    coord_standardize=meta_info['coord_standardize'],
                    mouse_size_normalization=meta_info.get('mouse_size_normalization', False),
                    save_as_paths=False,
                )

            tab_tuple=deepof.utils.get_dt(processed_exp[0],key)
            tab_tuple = (reorder_and_reshape(tab_tuple[0], n_channels),np.expand_dims(tab_tuple[1],-1))
        
            x_all = torch.as_tensor(tab_tuple[0], dtype=torch.float32, device=device)
            a_all = torch.as_tensor(tab_tuple[1], dtype=torch.float32, device=device)
            if contrastive:  # trained on edges recomputed from the (augmented) nodes, see contrastive_edges
                a_all = contrastive_edges(x_all, meta_info)

            # Use the training batch size, which is known to fit into memory
            batch_size = getattr(model, "train_batch_size", None) or 256
            emb_list, sc_list = [], []
            amp_ctx = nullcontext()

            with torch.inference_mode(), amp_ctx:
                for s in range(0, x_all.size(0), batch_size):
                    xb = x_all[s:s + batch_size].to(device, non_blocking=True)
                    ab = a_all[s:s + batch_size].to(device, non_blocking=True)

                    # Disable attention collection if supported
                    if isinstance(model, deepof.clustering.models_new.VaDEPT):
                        _, emb_out, sc_out, _ = model(xb, ab, return_gmm_params=False)
                        sc_list.append(sc_out.detach().cpu())
                    elif isinstance(model, deepof.clustering.models_new.VQVAEPT):  # encoder and codebook only
                        emb_out = model.encoder(xb, ab)
                        _, sc_out = model.vq_layer(emb_out, return_losses=False)
                        sc_list.append(sc_out.detach().cpu())
                    elif isinstance(model, deepof.clustering.models_new.ContrastivePT):
                        emb_out = model(xb, ab)
                    else: # pragma: no cover
                        raise RuntimeError(f"Unexpected model type {type(model).__name__}; expected VaDE, VQVAE or contrastive.")

                    emb_list.append(emb_out.detach().cpu())

            # Stitch full outputs
            emb_raw = torch.cat(emb_list, dim=0) if emb_list else None
            print('completed')
            emb = emb_raw.cpu().numpy()
            if projection is not None:
                emb = (project_to_bottleneck(emb, projection) if embedding_space == "bottleneck"
                       else project_to_views(emb, projection, view_weights))
            if coordinates._very_large_project:
                os.makedirs(os.path.join(model_tables, key), exist_ok=True)

            if not contrastive:
                sc_raw = torch.cat(sc_list, dim=0) if sc_list else None
                sc = sc_raw.cpu().numpy()
                # save paths for modified tables
                table_path = os.path.join(model_tables, key, key + '_' + file_name + '_softc')
                soft_counts[out_key] = deepof.utils.save_dt(sc,table_path,coordinates._very_large_project)

            # save paths for modified tables
            table_path = os.path.join(model_tables, key, key + '_' + file_name + '_embed')
            embeddings[out_key] = deepof.utils.save_dt(emb,table_path,coordinates._very_large_project)

            #to not flood the output with loading bars
            clear_output()

    # Notify user about key removal, if applicable
    exp_conds=copy.copy(coordinates.get_exp_conditions)
    if per_animal and exp_conds is not None:  # conditions of the video for each of its animals
        exp_conds = {f"{key}{deepof.data.PER_ANIMAL_SEP}{animal}": exp_conds[key] for animal, key in pairs
                     if key in exp_conds}
    if len(keys_to_drop) > 0:
        for key in keys_to_drop:
            if exp_conds is not None:
                del exp_conds[key]
        print(
            f'\033[33mInfo! Removed keys {str(keys_to_drop)} As table segments contained only NaNs!\033[0m'
        )

    
    table_path=os.path.join(coordinates._project_path, coordinates._project_name, "Tables")
    if isinstance(soft_counts, tuple):
        soft_counts = soft_counts[0]
    embeddings= deepof.data.TableDict(
        embeddings,
        typ="unsupervised_embedding",
        table_path=table_path, 
        exp_conditions=exp_conds,
    )
    embeddings._view_space = projection is not None  # soft_counts_from_embeddings: columns are not standardized
    embeddings._window_size = int(window_size)  # row i = window of frames i .. i + window_size - 1 (video export)

    if softcounts_extraction_method in methods:
        soft_counts = soft_counts_from_embeddings(
            coordinates=coordinates,
            embeddings=embeddings,
            window_size=window_size,
            softcounts_extraction_method=softcounts_extraction_method,
            supervised_annotations=supervised_annotations,
            animal_id=animal_id,
            extract_pair=extract_pair,
            embedding_gates=embedding_gates,
            states_per_gate=states_per_gate,
            quality_threshold=quality_threshold,
            frac_bps_below=frac_bps_below,
            M_gates=M_gates,
            n_micro=n_micro,
            lagtime=lagtime,
            temporal_smooth_win=temporal_smooth_win,
            decode_method=decode_method,
            decode_sticky=decode_sticky,
            decode_emit_tau=decode_emit_tau,
            split_factor=split_factor,
            table_suffix=table_suffix,
            social_share=social_share,
            social_dim=social_dim,
            standardize=projection is None,
            n_consensus_seeds=n_consensus_seeds,
            consensus_min_support=consensus_min_support,
            consensus_max_atoms=consensus_max_atoms,
            consensus_animals=consensus_animals,
        )
    else:
        soft_counts=deepof.data.TableDict(
            soft_counts,
            typ="unsupervised_counts",
            table_path=table_path,
            exp_conditions=exp_conds,
        )
        soft_counts._window_size = int(window_size)

    if per_animal:  # {animal: table_dict with the videos as keys}; the clusters are the same for all animals
        embeddings, soft_counts = split_per_animal(coordinates, embeddings), split_per_animal(coordinates, soft_counts)

    return (
        embeddings,
        soft_counts,
    )


def split_per_animal(coordinates: coordinates, tables: table_dict) -> Dict[str, table_dict]:
    """Table dict with the keys "<video>::<animal>" (embeddings or soft counts of a per-animal dataset) as one table
    dict per animal with the videos as keys, so that every function working on a table dict can be used per animal."""
    sep = deepof.data.PER_ANIMAL_SEP
    conditions = coordinates.get_exp_conditions
    out = {}
    for pooled_key in tables.keys():
        key, animal = pooled_key.rsplit(sep, 1)
        out.setdefault(animal, {})[key] = dict.__getitem__(tables, pooled_key)
    split = {
        animal: deepof.data.TableDict(
            entries, typ=tables._type, table_path=tables._table_path,
            exp_conditions=None if conditions is None else {k: conditions[k] for k in entries if k in conditions},
        )
        for animal, entries in out.items()
    }
    votes_all = getattr(tables, "_consensus_votes", None)
    consensus_info = getattr(tables, "_consensus_info", None)
    for animal, table_dict in split.items():
        table_dict._view_space = getattr(tables, "_view_space", False)
        table_dict._window_size = getattr(tables, "_window_size", None)
        if votes_all is not None:
            table_dict._consensus_votes = {
                k: votes_all[f"{k}{sep}{animal}"] for k in table_dict.keys() if f"{k}{sep}{animal}" in votes_all
            }
        if consensus_info is not None:
            table_dict._consensus_info = dict(consensus_info)
    return split


def pool_per_animal(tables: Dict[str, table_dict]) -> table_dict:
    """Inverse of split_per_animal: {animal: table_dict} as one table dict with the keys "<video>::<animal>"
    (animal by animal, the order used by embedding_per_video, so that reclustering reproduces its result)."""
    sep = deepof.data.PER_ANIMAL_SEP
    first = next(iter(tables.values()))
    entries, conditions = {}, {}
    for animal, tab in tables.items():
        for key in tab.keys():
            entries[f"{key}{sep}{animal}"] = dict.__getitem__(tab, key)
            if tab._exp_conditions is not None and key in tab._exp_conditions:
                conditions[f"{key}{sep}{animal}"] = tab._exp_conditions[key]
    pooled = deepof.data.TableDict(
        entries, typ=first._type, table_path=first._table_path,
        exp_conditions=None if first._exp_conditions is None else conditions,
    )
    pooled._view_space = getattr(first, "_view_space", False)
    pooled._window_size = getattr(first, "_window_size", None)
    return pooled


def _social_column_weights(social_share, social_dim: int, n_columns: int, method: str = "bace"):
    """Column weights (after standardization) that give the last social_dim embedding columns the share social_share
    of the squared distances; None without social_share."""
    if social_share is None:
        return None
    if not social_dim:
        raise ValueError("social_share needs a per-animal model with social context (and its social_dim).")
    if not 0.0 < social_share < 1.0:
        raise ValueError("social_share needs to be between 0 and 1 (both excluded).")
    if method in ("gmm", "msm_chaos"):
        raise ValueError(f"social_share is not supported for softcounts_extraction_method=\"{method}\".")
    n_own = n_columns - social_dim
    weights = np.ones(n_columns)
    weights[n_own:] = np.sqrt(social_share * n_own / ((1.0 - social_share) * social_dim))
    return weights


def soft_counts_from_embeddings(
    coordinates: coordinates,
    embeddings: table_dict,
    window_size: int,
    softcounts_extraction_method: str = "modularity",
    supervised_annotations: table_dict = None,
    animal_id: str = None,
    extract_pair: Any = None,
    embedding_gates: str = "Center",
    states_per_gate: Optional[Union[int, str, list]] = 30,
    quality_threshold: float = 0.75,
    frac_bps_below: float = 0.5,
    M_gates: int = 1,
    n_micro: int = 200,
    lagtime: int = 3,
    temporal_smooth_win: int = 5,
    decode_method: str = "viterbi_macro",
    decode_sticky: float = 0.15,
    decode_emit_tau: float = 0.25,
    split_factor: float = 3.0,
    table_suffix: str = "",
    social_share: Optional[float] = None,
    social_dim: int = 0,
    standardize: Optional[bool] = None,
    n_consensus_seeds: int = 10,
    consensus_min_support: float = 0.5,
    consensus_max_atoms: int = 8000,
    consensus_animals: Optional[Union[str, Tuple[str, ...], list]] = None,
):  # pragma: no cover
    """Soft counts of existing embeddings (the clustering part of embedding_per_video, see there for the arguments), e.g.
    to recluster without embedding again. window_size is the model's window size; extract_pair as in
    embedding_per_video (list of two animal ids, [""] or None) or an already converted gate key. table_suffix is
    appended to the names of the soft count tables saved in the project (very large projects), so that parallel runs
    on the same project do not overwrite each other's tables.

    Defaults use modularity clustering without distance gates (M_gates=1, states_per_gate=30, decode_method="viterbi_macro",
    decode_sticky=0.15, decode_emit_tau=0.25, temporal_smooth_win=5). Set softcounts_extraction_method="consensus" for
    multi-seed consensus modularity (with states_per_gate=None/"auto" for automatic K* = median(max_q), and optional
    consensus_animals=["B"] to cluster only focal animals in per-animal datasets).

    Per-animal models: embeddings can be the {animal: table_dict} returned by embedding_per_video (clustered together,
    returned as {animal: table_dict} again). social_share (with social_dim=model.social_dim) sets the share of the
    social part of the embedding (its last social_dim columns) in the clustering distances, see embedding_per_video."""
    by_animal = not isinstance(embeddings, deepof.data.TableDict)
    if by_animal:
        if consensus_animals is not None and softcounts_extraction_method == "consensus":
            keep = [consensus_animals] if isinstance(consensus_animals, str) else list(consensus_animals)
            missing = [a for a in keep if a not in embeddings]
            if missing:
                raise ValueError(f"consensus_animals {missing} not found in embeddings keys {list(embeddings.keys())}")
            embeddings = {a: embeddings[a] for a in keep}
        embeddings = pool_per_animal(embeddings)
    elif consensus_animals is not None and softcounts_extraction_method == "consensus":
        keep = {consensus_animals} if isinstance(consensus_animals, str) else set(consensus_animals)
        sep = deepof.data.PER_ANIMAL_SEP
        filtered = {
            k: dict.__getitem__(embeddings, k)
            for k in embeddings.keys()
            if sep in k and k.rsplit(sep, 1)[1] in keep
        }
        if not filtered:
            raise ValueError(f"No keys matching consensus_animals={sorted(keep)!r} found in embeddings.")
        conds = getattr(embeddings, "_exp_conditions", None)
        new_emb = deepof.data.TableDict(
            filtered,
            typ=embeddings._type,
            table_path=embeddings._table_path,
            exp_conditions=None if conds is None else {k: conds[k] for k in filtered if k in conds},
        )
        new_emb._view_space = getattr(embeddings, "_view_space", False)
        new_emb._window_size = getattr(embeddings, "_window_size", None)
        embeddings = new_emb
    # Embeddings in the view space (embedding_per_video, embedding_space="views") keep the scale of their columns;
    # standardize=None follows the embeddings, True / False sets it
    if standardize is None:
        standardize = not getattr(embeddings, "_view_space", False)
    if not standardize and softcounts_extraction_method in ("gmm", "msm_chaos"):
        raise ValueError(f"softcounts_extraction_method=\"{softcounts_extraction_method}\" is not available for "
                         "embeddings in the view space: use embedding_space=\"backbone\".")
    column_weights = None
    if social_share is not None:
        n_columns = np.asarray(get_dt(embeddings, next(iter(embeddings.keys())))).shape[1]
        column_weights = _social_column_weights(social_share, int(social_dim), n_columns, softcounts_extraction_method)
    if extract_pair is None or isinstance(extract_pair, list):
        extract_pair = _extract_pair_to_gate_key(coordinates, extract_pair)
    if isinstance(animal_id,str):
        animal_id=[animal_id]
    gate_edges = deepof.post_hoc.compute_gate_edges(
        coordinates=coordinates,
        animal_ids=animal_id,
        keys=list(embeddings.keys()),
        window_size=window_size,
        supervised_annotations=supervised_annotations,
        M_gates=M_gates,
        embedding_gates=embedding_gates,
    )

    if softcounts_extraction_method == "gmm":

        soft_counts_dict = deepof.post_hoc.get_contrastive_soft_counts_gmm(
            coordinates=coordinates,
            embeddings=embeddings,
            window_size=window_size,
            animal_ids=animal_id,
            supervised_annotations=supervised_annotations,
            embedding_gates=embedding_gates,
            temporal_smooth_win=temporal_smooth_win,
            N_clusters_per_gate=states_per_gate,
            M_gates=M_gates,
            gate_edges=gate_edges,
            table_suffix=table_suffix,
        )
    elif softcounts_extraction_method in {"bace", "msm", "kmeans", "combined", "msm_chaos", "modularity", "pcca_counts"}:

        soft_counts_dict = deepof.post_hoc.get_contrastive_soft_counts_msm_pcca(
            coordinates=coordinates,
            embeddings=embeddings,
            window_size=window_size,
            animal_ids=animal_id,
            supervised_annotations=supervised_annotations,
            embedding_gates=embedding_gates,
            N_clusters_per_gate=states_per_gate,
            M_gates=M_gates,
            n_micro=n_micro,
            lagtime=lagtime,
            decode_method=decode_method,
            decode_sticky=decode_sticky,
            decode_emit_tau=decode_emit_tau,
            temporal_smooth_win=temporal_smooth_win,
            gate_edges=gate_edges,
            macro_method=(softcounts_extraction_method
                          if softcounts_extraction_method in ("bace", "kmeans", "modularity", "pcca_counts") else "pcca"),
            split_factor=split_factor if softcounts_extraction_method == "combined" else None,
            table_suffix=table_suffix,
            column_weights=column_weights,
            standardize=standardize,
        )
        if softcounts_extraction_method == "msm_chaos":

            supervised_chaos = deepof.post_hoc.get_supervised_chaos(coordinates, quality_threshold, frac_bps_below)

            soft_counts_chaos_dict = deepof.post_hoc.get_contrastive_soft_counts_gmm(
                coordinates=coordinates,
                embeddings=embeddings,
                window_size=window_size,
                animal_ids=animal_id,
                supervised_annotations=supervised_chaos,
                temporal_smooth_win=1,
                N_clusters_per_gate=states_per_gate,
                embedding_gates=['anychaos'],
                M_gates=M_gates,
                gate_edges=None,
            )
            soft_counts_dict = deepof.post_hoc.add_chaos_gates(
                coordinates=coordinates, 
                soft_counts_dict=soft_counts_dict, 
                soft_counts_chaos_dict=soft_counts_chaos_dict,
                supervised_chaos=supervised_chaos,
                window_size=window_size)
    elif softcounts_extraction_method == "consensus":

        soft_counts_dict = deepof.post_hoc.get_contrastive_soft_counts_consensus(
            coordinates=coordinates,
            embeddings=embeddings,
            window_size=window_size,
            animal_ids=animal_id,
            supervised_annotations=supervised_annotations,
            embedding_gates=embedding_gates,
            N_clusters_per_gate=states_per_gate,
            n_consensus_seeds=n_consensus_seeds,
            n_micro=n_micro,
            lagtime=lagtime,
            decode_method=decode_method,
            decode_sticky=decode_sticky,
            decode_emit_tau=decode_emit_tau,
            temporal_smooth_win=temporal_smooth_win,
            max_atoms=consensus_max_atoms,
            min_support=consensus_min_support,
            consensus_decode_sticky=decode_sticky,
            table_suffix=table_suffix,
            column_weights=column_weights,
            standardize=standardize,
        )
    else: # pragma: no cover
        raise ValueError(f"Unknown softcounts_extraction_method {softcounts_extraction_method!r}.")

    # Gates by supervised behaviors give a single entry for all animals, distance gates one entry per animal pair
    if set(soft_counts_dict) == {"behavior_combinations"}:
        soft_counts = soft_counts_dict["behavior_combinations"]
    else:
        soft_counts = deepof.post_hoc.get_gate_entry(soft_counts_dict, extract_pair)
    try:  # row i = window of frames i .. i + window_size - 1 (video export: deepof.utils.frame_aligned)
        soft_counts._window_size = int(window_size)
    except AttributeError:  # pragma: no cover  (not a table dict: the export derives it from the lengths)
        pass
    return split_per_animal(coordinates, soft_counts) if by_animal else soft_counts


def contrastive_edges(x: torch.Tensor, meta_info: dict) -> torch.Tensor:
    """
    Edge input of the contrastive model: distances recomputed from the node coordinates, as in training (augmentations
    move the nodes, so training always recomputes the edges instead of using the preprocessed edge table).

    Args:
        x (torch.Tensor): Node features of shape (B, T, N, 3).
        meta_info (dict): Meta info from the preprocessing (node and edge columns).

    Returns:
        torch.Tensor: Edge features of shape (B, T, E, 1).
    """
    from deepof.clustering.training import _build_edge_from_metainfo  # training imports this module

    n_nodes = x.shape[2] - int(meta_info.get("social_nodes", 0))  # edges only between the body parts
    edge_index, _, _ = _build_edge_from_metainfo(meta_info, device=x.device, n_nodes=n_nodes, return_local=False)
    return recompute_edges(x, edge_index)


def slice_time_per_sample(
    x: torch.Tensor,          # (B,T,...)
    start: torch.Tensor,      # (B,)
    length: int,
) -> torch.Tensor:
    """
    Slice a per-sample contiguous window along time dim=1.
    Returns shape (B, length, ...)
    """
    B, T = x.shape[0], x.shape[1]
    t_idx = start[:, None] + torch.arange(length, device=x.device)[None, :]  # (B,L)
    b_idx = torch.arange(B, device=x.device)[:, None]                       # (B,1)
    return x[b_idx, t_idx]  # advanced indexing -> (B,L,...)


@torch.no_grad()
def _materialize_encoder(model, x_shape, a_shape, device):
    """
    Run a tiny encoder forward pass to force lazy modules (CensNetConvPT) to build
    their Parameters so load_state_dict can actually load them.
    """

    T, N, F = x_shape
    T2, E, EF = a_shape
    assert T == T2
    T = int(getattr(model, "window_size", T))  # the contrastive model encodes views shorter than the stored window

    x = torch.zeros((1, T, N, F), device=device, dtype=torch.float32)
    a = torch.zeros((1, T, E, EF), device=device, dtype=torch.float32)

    # Make sure there's at least one non-zero timestep (guards any masking logic)
    x[:, 0, 0, 0] = 1.0
    a[:, 0, 0, 0] = 1.0

    if hasattr(model, "_apply_imputation_mask"):
        x, a = model._apply_imputation_mask(x, a)
    # sufficient to build encoder.spatial_gnn_block params (the encoder does not see social context nodes)
    _ = model.encoder(x[:, :, :N - int(getattr(model, "social_nodes", 0))], a)


def print_model_info(ckpt_path: str) -> None:
    """
    If present, print the contents of a sibling info file:
      [same_name_as_model_file]_info.txt

    Example:
      /path/to/model.pt  ->  /path/to/model_info.txt
    """
    from pathlib import Path

    p = Path(ckpt_path)
    info_path = p.with_name(f"{p.stem}_info.txt")

    if not info_path.exists():
        warning_message = (
            "\033[38;5;208m\n"
            "Warning! No info file has been found to denote model specifications!."
            "\033[0m"
        )
        warnings.warn(warning_message)
        return

    text = info_path.read_text(encoding="utf-8")
    text = text.strip()
    if not text:
        return

    rule = "=" * 88
    print("\n" + rule)
    print(f"Model info: {info_path}")
    print("-" * 88)
    print(text)
    print(rule + "\n")


def load_model_from_ckpt(path: str, device=None, strict: bool = False, print_info: bool = True):
    """
    Load a single model checkpoint saved via save_model_info(..., save_bundle=True)
    using only the checkpoint path. print_info: print the sibling info file.
    Returns: model, log_summary, rebuild_spec, load_report
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Print info file (if available)
    if print_info:
        print_model_info(path)

    ckpt = torch.load(path, map_location=device, weights_only=False)  # weights_only=True is NOT compatible with arbitrary dict payloads
    if "state_dict" not in ckpt: # pragma: no cover
        raise RuntimeError(f"Checkpoint at {path} is not a bundle (missing 'state_dict').")
    if "rebuild_spec" not in ckpt: # pragma: no cover
        raise RuntimeError(f"Checkpoint at {path} is missing 'rebuild_spec' (cannot rebuild model from path only).")

    spec = ckpt["rebuild_spec"]
    state = ckpt["state_dict"]
    log_summary = ckpt.get("log_summary", {})

    model_name = spec["model_name"].lower()
    log_summary['model_type']=model_name
    legacy_tcn = not 'tcn_conv_filters' in spec.keys()
    # Encoder input layout: as stored (deepof >= 0.9.1), else from the stored version; checkpoints without either
    # (deepof <= 0.9.0) keep the legacy layout they were trained with (models_new.INPUT_LAYOUTS)
    from deepof.clustering.models_new import input_layout_for_version
    input_layout = spec.get("input_layout") or input_layout_for_version(spec.get("deepof_version"))

    # --- rebuild ---
    if model_name == "vqvae":
        from deepof.clustering.models_new import VQVAEPT
        model = VQVAEPT(
            input_shape=tuple(spec["x_shape"]),
            edge_feature_shape=tuple(spec["a_shape"]),
            adjacency_matrix=np.asarray(spec["adjacency_matrix"]),
            latent_dim=int(spec["latent_dim"]),
            n_components=int(spec["n_components"]),
            encoder_type=str(spec["encoder_type"]),
            use_gnn=bool(spec.get("use_gnn", True)),
            interaction_regularization=float(spec.get("interaction_regularization", 0.0)),
            kmeans_loss=float(spec.get("kmeans_loss", 0.0)),
            tcn_conv_filters=int(spec.get("tcn_conv_filters", 32)),
            tcn_kernel_size=int(spec.get("tcn_kernel_size", 4)),
            tcn_conv_stacks=int(spec.get("tcn_conv_stacks", 2)),
            tcn_conv_dilations=tuple(spec.get("tcn_conv_dilations", (1, 2, 4, 8))),
            legacy_tcn=legacy_tcn,
            input_layout=input_layout,
        )

    elif model_name == "contrastive":
        import deepof.clustering.models_new as models_new
        model = models_new.ContrastivePT(
            input_shape=tuple(spec["x_shape"]),
            edge_feature_shape=tuple(spec["a_shape"]),
            adjacency_matrix=np.asarray(spec["adjacency_matrix"]),
            window_len=int(spec.get("window_len", 12)), 
            latent_dim=int(spec["latent_dim"]),
            encoder_type=str(spec["encoder_type"]),
            use_gnn=bool(spec.get("use_gnn", True)),
            temperature=float(spec.get("temperature", 0.1)),
            similarity_function=str(spec.get("similarity_function", "cosine")),
            loss_function=str(spec.get("loss_function", "nce")),
            beta=float(spec.get("beta", 0.1)),
            tau=float(spec.get("tau", 0.1)),
            interaction_regularization=float(spec.get("interaction_regularization", 0.0)),
            tcn_conv_filters=int(spec.get("tcn_conv_filters", 32)),
            tcn_kernel_size=int(spec.get("tcn_kernel_size", 4)),
            tcn_conv_stacks=int(spec.get("tcn_conv_stacks", 2)),
            tcn_conv_dilations=tuple(spec.get("tcn_conv_dilations", (1, 2, 4, 8))),
            legacy_tcn=legacy_tcn,
            input_layout=input_layout,
            social_nodes=int(spec.get("social_nodes", 0)),
            social_partners=int(spec.get("social_partners", 1)),
            social_dim=int(spec.get("social_dim", 32)),
            slow_dim=int(spec.get("slow_dim", 0)),  # checkpoints before the slow pathway: none
            slow_stride=int(spec.get("slow_stride", 8)),
            use_imputation_mask_input=bool(spec.get("use_imputation_mask_input", True)),
            zero_mask_imputed=bool(spec.get("zero_mask_imputed", False)),
            mask_edge_index=spec.get("mask_edge_index"),
        )

    elif model_name == "vade":
        from deepof.clustering.models_new import VaDEPT
        model = VaDEPT(
            input_shape=tuple(spec["x_shape"]),
            edge_feature_shape=tuple(spec["a_shape"]),
            adjacency_matrix=np.asarray(spec["adjacency_matrix"]),
            latent_dim=int(spec["latent_dim"]),
            n_components=int(spec["n_components"]),
            encoder_type=str(spec["encoder_type"]),
            use_gnn=bool(spec.get("use_gnn", True)),
            kmeans_loss=float(spec.get("kmeans_loss", 1.0)),
            interaction_regularization=float(spec.get("interaction_regularization", 0.0)),
            lens_enabled=bool(spec.get("lens_enabled", False)),
            tcn_conv_filters=int(spec.get("tcn_conv_filters", 32)),
            tcn_kernel_size=int(spec.get("tcn_kernel_size", 4)),
            tcn_conv_stacks=int(spec.get("tcn_conv_stacks", 2)),
            tcn_conv_dilations=tuple(spec.get("tcn_conv_dilations", (1, 2, 4, 8))),
            legacy_tcn=legacy_tcn,
            input_layout=input_layout,
        )

    else: # pragma: no cover
        raise ValueError(f"Unknown model_name in rebuild_spec: {model_name}")

    model.to(device)
    model.eval()
    _materialize_encoder(model, tuple(spec["x_shape"]), tuple(spec["a_shape"]), device)
    rep = model.load_state_dict(state, strict=strict)
    model.eval()
    model.train_batch_size = spec.get("batch_size")  # None for checkpoints saved before this was stored
    model.view_projection = _stored_view_projection(ckpt, path)

    load_report = {"missing": rep.missing_keys, "unexpected": rep.unexpected_keys}
    if not strict and (rep.missing_keys or rep.unexpected_keys):  # strict=False would load such a model silently
        warnings.warn(f"{path}: the checkpoint does not match the rebuilt model: {len(rep.missing_keys)} missing keys "
                      f"(e.g. {list(rep.missing_keys)[:3]}), {len(rep.unexpected_keys)} unexpected keys "
                      f"(e.g. {list(rep.unexpected_keys)[:3]}); these weights are NOT loaded.")
    return model, log_summary, spec, load_report


class BottleneckRegressionHead(nn.Module):
    """Regression head through a bottleneck: backbone -> Linear -> GELU -> Linear(bottleneck_dim) = code -> Linear =
    predicted views. The last layer is linear, so distances in the code stay tied to the views; it starts at zero
    (the loss starts at about lambda_regression, as with the linear head)."""

    def __init__(self, in_dim: int, bottleneck_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = int(hidden_dim or max(128, 2 * bottleneck_dim))
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, bottleneck_dim))
        self.out = nn.Linear(bottleneck_dim, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.encoder(x))


def view_projection_of(regression_head: nn.Module, regression_views) -> dict:
    """The regression head of the regression teacher as stored with a model: weight, bias of the (last) linear layer,
    the layout of the views [(name, first column, end column), ...] (regression_views of the training) and, for a
    bottleneck head, the state of the layers before (backbone -> code)."""
    head = getattr(regression_head, "module", regression_head)
    last = head.out if isinstance(head, BottleneckRegressionHead) else head
    projection = {"weight": last.weight.detach().float().cpu().clone(), "bias": last.bias.detach().float().cpu().clone(),
                  "layout": [(str(v[0]), int(v[1]), int(v[2])) for v in (regression_views or [])] or None}
    if isinstance(head, BottleneckRegressionHead):
        projection["bottleneck"] = {k: v.detach().float().cpu().clone() for k, v in head.encoder.state_dict().items()}
    return projection


def _projection_on_cpu(projection: Optional[dict]) -> Optional[dict]:
    """View projection with all tensors on the CPU as float32 (load_model_from_ckpt maps the whole checkpoint, and with
    it the stored projection, to the device of the model)."""
    if projection is None:
        return None
    cpu = lambda t: torch.as_tensor(t).detach().float().cpu()
    out = {**projection, "weight": cpu(projection["weight"]), "bias": cpu(projection["bias"])}
    if projection.get("bottleneck"):
        out["bottleneck"] = {k: cpu(v) for k, v in projection["bottleneck"].items()}
    return out


def projection_input_dim(projection: dict) -> int:
    """Embedding (backbone) columns the view projection expects."""
    bottleneck = projection.get("bottleneck")
    return int((bottleneck["0.weight"] if bottleneck else projection["weight"]).shape[1])


def project_to_bottleneck(embedding: np.ndarray, projection: dict) -> np.ndarray:
    """Embedding (backbone output) -> code of the regression bottleneck (models trained with
    regression_bottleneck_dim); without a bottleneck the embedding itself."""
    bottleneck = (_projection_on_cpu(projection) or {}).get("bottleneck")
    if not bottleneck:
        return np.asarray(embedding, dtype=np.float32)
    x = torch.as_tensor(np.asarray(embedding, dtype=np.float32))
    h = torch.nn.functional.gelu(x @ bottleneck["0.weight"].T + bottleneck["0.bias"])
    return (h @ bottleneck["2.weight"].T + bottleneck["2.bias"]).numpy()


def _stored_view_projection(ckpt: dict, path: str) -> Optional[dict]:
    """View projection of a checkpoint (see project_to_views): stored with it (rebuild_spec, checkpoints from
    2026-11-14 on), else the regression head of the training state in last_model.pth of the same folder if that is
    the state of the same epoch (older checkpoints; the layout of the views is then unknown), else None."""
    stored = ckpt.get("rebuild_spec", {}).get("view_projection")
    if stored is not None:
        return _projection_on_cpu(stored)
    last = path if os.path.basename(path) == "last_model.pth" else os.path.join(os.path.dirname(path), "last_model.pth")
    if not os.path.exists(last):
        return None
    resume = (ckpt if last == path else torch.load(last, map_location="cpu", weights_only=False)).get("resume") or {}
    head = (resume.get("heads") or {}).get("regression_head")
    epoch = re.search(r"_(\d+)\.pth$", os.path.basename(path))
    if head is None or (last != path and (epoch is None or int(epoch.group(1)) != resume.get("epoch"))):
        return None
    return {"weight": head["weight"].detach().float().cpu(), "bias": head["bias"].detach().float().cpu(), "layout": None}


def project_to_views(embedding: np.ndarray, projection: dict, view_weights: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Embedding (backbone output) in the view space: the predictions of the regression head, i.e. what the model
    reads from a window about each regression view (e.g. edges, angles, kinematics, social context). Every view has
    about the same overall size there (the targets are scaled that way), so the views weigh about the same in a
    clustering, whereas the standardized backbone columns are dominated by the pose. Information of the backbone
    that no view asks for is dropped.

    view_weights: {view: weight} multiplies the squared distances of single views (missing views weigh 1), e.g.
    {"social": 2.0, "kinematics": 0.5}; needs the layout of the views stored with the model."""
    projection = _projection_on_cpu(projection)  # also for projections set by hand on a model on the GPU
    weight = np.asarray(projection["weight"], dtype=np.float32)
    code = project_to_bottleneck(embedding, projection)  # the embedding itself without a bottleneck
    views = code @ weight.T + np.asarray(projection["bias"], dtype=np.float32)
    if view_weights:
        layout = projection.get("layout")
        if not layout:
            raise ValueError("view_weights need the layout of the views, which is stored with models trained from "
                             "2026-11-14 on.")
        unknown = sorted(set(view_weights) - {name for name, _, _ in layout})
        if unknown or any(not np.isfinite(w) or w < 0 for w in view_weights.values()):
            raise ValueError(f"view_weights need weights >= 0 for views of the model {[n for n, _, _ in layout]}, "
                             f"got {view_weights}.")
        for name, start, end in layout:
            views[:, start:end] *= np.sqrt(float(view_weights.get(name, 1.0)))
    return views


def load_best_checkpoints(
    model: nn.Module,
    best_path_val: str,
    best_path_score: str,
    device: torch.device,
    save_weights: bool,
) -> Tuple[nn.Module, nn.Module]:
    """
    Loads the best-val and best-score checkpoints into two separate model copies.

    Returns the best-val model and best-score model, both unwrapped from DataParallel.
    If a checkpoint does not exist, the corresponding model retains its current weights.

    Args:
        model (nn.Module): Current model (possibly DataParallel-wrapped).
        best_path_val (str): Path to the best-validation checkpoint.
        best_path_score (str): Path to the best-score checkpoint.
        device (torch.device): Device for loading weights.
        save_weights (bool): Whether weight saving was enabled during training.

    Returns:
    Tuple[nn.Module, nn.Module]: (best_val_model, best_score_model), both unwrapped.
    """
    model_score = copy.deepcopy(model)

    if save_weights and os.path.exists(best_path_val):
        ckpt = torch.load(best_path_val, map_location=device, weights_only=False)
        unwrap_dp(model).load_state_dict(ckpt["state_dict"], strict=False)

    if save_weights and os.path.exists(best_path_score):
        ckpt = torch.load(best_path_score, map_location=device, weights_only=False)
        unwrap_dp(model_score).load_state_dict(ckpt["state_dict"], strict=False)

    return unwrap_dp(model), unwrap_dp(model_score)

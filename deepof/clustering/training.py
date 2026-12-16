"""
Training functionality for all models
"""
# @author NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

from contextlib import contextmanager
from typing import Any, NewType, Tuple, Dict, Optional, List, Callable, Union
from types import SimpleNamespace
from dataclasses import dataclass, asdict, fields
from functools import partial

import os
import random
import warnings
import numpy as np
import math


import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna


import deepof.clustering.dataset
from deepof.config import DEEPOF_VERSION
import deepof.clustering.model_utils_new
from copy import deepcopy
from torch.utils.data import DataLoader
from torch.amp import autocast
from torch.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from deepof.clustering.models_new import VaDEPT, VQVAEPT, ContrastivePT 
from deepof.clustering.model_utils_new import (
    CommonFitCfg,
    TurtleTeacherCfg,
    VaDECfg, 
    ContrastiveCfg,
    move_to,
    unwrap_dp,
    recompute_edges,
    ckpt_paths,
    last_ckpt_path,
    save_model_info,
    load_best_checkpoints,
    slice_time_per_sample,
    ddp_init_if_needed,
)
from deepof.clustering.logging import (
    init_log_summary, 
    average_logs, 
    print_losses, 
    log_epoch_to_tensorboard, 
    compute_vade_specific_diagnostics, 
    get_q_vade,
    get_q_vqvae,
    get_q_contrastive,
    compute_diagnostics
)
from deepof.clustering.losses import Dynamic_weight_manager, build_optimizer_generic, build_optimizer_vade, VadeLoss, select_contrastive_loss_pt
from deepof.clustering.teacher_model import DiscriminativeHead, extract_latents, initialize_gmm_from_teacher, run_turtle_teacher_on_views
import deepof.clustering.teacher_model

# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)


@dataclass
class StepResult:
    loss: torch.Tensor
    logs: Dict[str, float]


def _progress_wrap(dataloader, show: bool, desc: str, leave=False):
    return tqdm(dataloader, desc=desc, mininterval=0.5, leave=leave) if show else dataloader

def _format_postfix(logs: Dict[str, float], max_items: int = 4) -> Dict[str, str]:
    priority = [
        "total_loss",
        "reconstruct_loss", "enc_rec_loss",
        "kl_div",
        "vq_loss", "kmeans_loss",
        "repel_loss", "nonempty_loss", 
        "pos_similarity", "neg_similarity",
    ]
    out: Dict[str, str] = {}
    for k in priority:
        if k in logs and logs[k] is not None:
            out[k] = f"{logs[k]:.4f}"
            if len(out) >= max_items:
                return out
    for k, v in logs.items():
        if k not in out and v is not None:
            out[k] = f"{v:.4f}"
            if len(out) >= max_items:
                break
    return out


def train_one_epoch_indexed(
    model: nn.Module,
    model_name: str,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    step_fn: Callable[[nn.Module, Any, SimpleNamespace], StepResult],
    device: torch.device,
    epoch: int,
    num_epochs: int,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = True,
    grad_clip_value: Optional[float] = 0.75,
    ctx: Optional[SimpleNamespace] = None,
    show_progress: bool = True,
    leave: bool=False,
) -> Dict[str, float]:
    model.train()
    if ctx and getattr(ctx, "criterion", None) is not None:
        ctx.criterion.train()

    logs_accum = []
    iterator = _progress_wrap(dataloader, show_progress, desc=f"Train {epoch+1}/{num_epochs}", leave=leave)

    seen = 0
    mean_kl_weight = 0.0
    mean_lambda_weight = 0.0
    for step, batch in enumerate(iterator):
        batch = move_to(batch, device) 
        x, a = batch[0], batch[1]              # <----
        idx = batch[-2]   # assume dataset returns (x, a)
        labels=None
        if len(batch)==5:
            labels = batch[2]
        B = x.size(0)
        #idx = torch.arange(seen, seen + B, device=x.device, dtype=torch.long)
        seen += B

        batch_idx = (x, a, idx)

        if scaler is not None and use_amp and device.type == "cuda":  # pragma: no cover (CUDA only)
            with autocast(device_type=device.type, dtype=torch.float16):
                res = step_fn(model, batch_idx, SimpleNamespace(
                    train=True, epoch=epoch, num_epochs=num_epochs, **(ctx.__dict__ if ctx else {})
                ))
            scaler.scale(res.loss).backward()
            
            if grad_clip_value is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip_value)
            scaler.step(optimizer)
            #if torch.isnan(model.encoder.node_recurrent_block.conv1d.weight).any():
            #    print("z issues!")
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        else:
            res = step_fn(model, batch_idx, SimpleNamespace(
                train=True, epoch=epoch, labels=labels, num_epochs=num_epochs, **(ctx.__dict__ if ctx else {})
            ))
            optimizer.zero_grad(set_to_none=True)
            res.loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip_value)
            optimizer.step()

        if ctx is not None and model_name.lower()=="vade":
            if hasattr(ctx.criterion, "kl_scheduler") and ctx.criterion.kl_scheduler is not None:
                ctx.criterion.kl_scheduler.step()
                if(step==int(len(iterator)/2)):
                    mean_kl_weight=ctx.criterion.kl_scheduler.get_weight()
            if hasattr(ctx.criterion, "lambda_scheduler") and ctx.criterion.lambda_scheduler is not None:
                ctx.criterion.lambda_scheduler.step()
                if(step==int(len(iterator)/2)):
                    mean_lambda_weight=ctx.criterion.lambda_scheduler.get_weight()
        elif ctx is not None:
            if hasattr(ctx, "lambda_scheduler") and ctx.lambda_scheduler is not None:
                ctx.lambda_scheduler.step()
                if(step==int(len(iterator)/2)):
                    mean_lambda_weight=ctx.lambda_scheduler.get_weight()
            if hasattr(ctx, "lr_scheduler") and ctx.lr_scheduler is not None:
                ctx.lr_scheduler.step()


        logs_accum.append(res.logs)
        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(_format_postfix(res.logs), refresh=False)        

    return average_logs(logs_accum), mean_kl_weight, mean_lambda_weight


@torch.no_grad()
def validate_one_epoch_indexed(
    model: nn.Module,
    dataloader: DataLoader,
    step_fn: Callable[[nn.Module, Any, SimpleNamespace], StepResult],
    device: torch.device,
    epoch: int,
    num_epochs: int,
    ctx: Optional[SimpleNamespace] = None,
    show_progress: bool = True,
    leave: bool=False,
) -> Dict[str, float]:
    model.eval()
    if ctx and getattr(ctx, "criterion", None) is not None:
        ctx.criterion.eval()

    logs_accum = []
    iterator = _progress_wrap(dataloader, show_progress, desc=f"Val {epoch+1}/{num_epochs}", leave=leave)

    seen = 0
    for batch in iterator:
        batch = move_to(batch, device)
        x, a = batch[0], batch[1]
        idx = batch[-2]
        B = x.size(0)
        labels=None
        if len(batch)==5:
            labels = batch[2]
        #idx = torch.arange(seen, seen + B, device=x.device, dtype=torch.long)
        seen += B

        res = step_fn(model, (x, a, idx), SimpleNamespace(
            train=False, epoch=epoch, labels=labels, num_epochs=num_epochs, **(ctx.__dict__ if ctx else {})
        ))
        logs_accum.append(res.logs)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(_format_postfix(res.logs), refresh=False)

    return average_logs(logs_accum)

def step_vade(
    model: nn.Module,
    batch: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],  # (x, a, idx or None)
    ctx: SimpleNamespace,
) -> StepResult:
    x, a, idx = batch
    outputs = model(x, a, return_gmm_params=True)

    if hasattr(ctx, "criterion") and ctx.criterion is not None:
        apply_distill = getattr(ctx, "apply_distill", True)
        batch_indices = idx if apply_distill else None

        if hasattr(ctx.criterion, "kl_scheduler") and ctx.criterion.kl_scheduler is not None:
            ctx.criterion.kl_weight = float(ctx.criterion.kl_scheduler.get_weight())
        elif hasattr(ctx.criterion, "kl_weight"):
            ctx.criterion.kl_weight = float(ctx.criterion.kl_weight)
        if hasattr(ctx, "lambda_scheduler") and ctx.criterion.lambda_scheduler is not None:
            ctx.criterion.lambda_distill = float(ctx.criterion.lambda_scheduler.get_weight())

        loss_dict = ctx.criterion(outputs, x, batch_indices=batch_indices)
        total = loss_dict["total_loss"]
        
        logs = {
            "total_loss": float(total.detach().item()),
            "reconstruct_loss": float(loss_dict["reconstruct_loss"].detach().item()),
            "kl_div": float(loss_dict["kl_div"].detach().item()),
            "cat_clust_loss": float(loss_dict["cat_clust_loss"].detach().item()),
            "kmeans_loss": float(loss_dict["kmeans_loss"].detach().item()) if torch.is_tensor(loss_dict["kmeans_loss"]) else float(loss_dict["kmeans_loss"]),
            "activity_l1": float(loss_dict["activity_l1"].detach().item()),
            "prior_loss": float(loss_dict["prior_loss"].detach().item()),
            "distill_loss": float(loss_dict["distill_loss"].detach().item()),
            "tf_clust_loss" : float(loss_dict["tf_clust_loss"].detach().item()),
            "nonempty_loss": float(loss_dict["nonempty_loss"].detach().item()),
            "temporal_loss": float(loss_dict["temporal_loss"].detach().item()),
            "scatter_loss": float(loss_dict["scatter_loss"].detach().item()),
            "repel_loss": float(loss_dict["repel_loss"].detach().item()),
        }
        return StepResult(loss=total, logs=logs)
    else: # pragma: no cover
        raise RuntimeError("VaDE step requires ctx.criterion (VaDELoss) to be provided.")


def step_vqvae_distill(
    model: nn.Module,  # VQVAEPT or DataParallel(VQVAEPT)
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # (x, a, idx)
    ctx: SimpleNamespace,
) -> StepResult:
    x, a, idx = batch
    device = x.device
    apply_distill = getattr(ctx, "apply_distill", True)

    # Forward (ask for all to get z_e)
    encoding_recon, recon, quant, soft_counts, encoder_output, vq_losses = model(
        x, a, return_losses=True, return_all_outputs=True
    )

    # Flatten targets to match decoder distribution event shape
    B, T, N, F = x.shape
    x_flat = x.view(B, T, N * F)

    # enc_rec_loss: reconstruction from the codes; rec_loss: from the unquantised encoder output (bypass path that
    # trains the encoder, alone during the autoencoder warm-up)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        enc_rec_loss = -(encoding_recon.log_prob(x_flat.float())).mean()
        rec_loss = -(recon.log_prob(x_flat.float())).mean()

    zero = torch.zeros((), device=device, dtype=rec_loss.dtype)
    vq_loss = vq_losses.get("vq_loss", zero).to(rec_loss.dtype)  # tensors: commitment and codebook losses train
    kmeans_loss = vq_losses.get("kmeans_loss", zero).to(rec_loss.dtype)

    vq_terms = enc_rec_loss + vq_loss + kmeans_loss
    # Warm-up: the codebook stays in the graph with zero gradient (DDP needs every parameter to take part)
    base_total = rec_loss + (0.0 if getattr(ctx, "vq_warmup", False) else 1.0) * vq_terms
    distill_loss = torch.tensor(0.0, device=device, dtype=enc_rec_loss.dtype)

    # Distillation on z_e
    lambda_distill = 0.0
    if hasattr(ctx, "lambda_scheduler") and ctx.lambda_scheduler is not None:
        lambda_distill = float(ctx.lambda_scheduler.get_weight())

    if apply_distill and hasattr(ctx, "distill_head") and lambda_distill > 0.0:
        z_e = encoder_output
        logits = ctx.distill_head(z_e)

        idx = idx.to(device).long()
        tau_b = ctx.tau_star[idx]

        eps = 1e-8
        T = float(getattr(ctx, "distill_sharpen_T", 0.5))
        if T > 0.0:
            logits_t = (tau_b.clamp_min(eps)).log() / T
            tau_b = torch.softmax(logits_t, dim=-1)

        if getattr(ctx, "distill_conf_weight", False):
            conf = tau_b.max(dim=1).values
            thr = float(getattr(ctx, "distill_conf_thresh", 0.6))
            w = ((conf - thr) / max(1e-6, (1.0 - thr))).clamp(0.0, 1.0).detach()
            per_sample = _soft_ce_logits(logits, tau_b, reduction="none")
            distill_loss = (w * per_sample).mean()
        else:
            distill_loss = _soft_ce_logits(logits, tau_b, reduction="mean")

        distill_loss = lambda_distill * distill_loss
        total = base_total + distill_loss
    else:
        total = base_total

    # Populated clusters (codes used)
    try:
        populated = soft_counts.argmax(dim=-1).unique().numel()
        populated_f = float(populated)
    except Exception:
        populated_f = float("nan")

    logs = {
        "total_loss": float(total.detach().item()),
        "enc_rec_loss": float(enc_rec_loss.detach().item()),
        "reconstruct_loss": float(rec_loss.detach().item()),
        "vq_loss": float(vq_loss.detach().item()),
        "kmeans_loss": float(kmeans_loss.detach().item()),
        "number_of_populated_clusters": populated_f,
        "distill_loss": float(distill_loss.detach().item()) if torch.is_tensor(distill_loss) else float(distill_loss),
    }
    return StepResult(loss=total, logs=logs)


def _soft_ce_logits(logits: torch.Tensor, soft_targets: torch.Tensor, eps: float = 1e-8, reduction: str = "mean"):
    log_probs = F.log_softmax(logits, dim=-1)
    soft_targets = torch.clamp(soft_targets, min=eps, max=1.0)
    per_sample = -(soft_targets * log_probs).sum(dim=-1)
    if reduction == "mean":
        return per_sample.mean()
    elif reduction == "sum":
        return per_sample.sum()
    return per_sample


def label_separation_score(
    embeddings: torch.Tensor,  # [B, H]
    labels: torch.Tensor,      # [B, 1, L] or [B, L] in {0,1} or [0,1]
    pos_thr: float = 0.5,
    neg_thr: float = 0.5,
    min_pos: int = 2,
    min_neg: int = 2,
    normalize_embeddings: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor: # pragma: no cover
    """
    Returns ONE scalar score per batch (higher = better separation). [currently unused]

    For each behavior/label l:
      positives: y[:,l] >= pos_thr
      negatives: y[:,l] <= neg_thr
      ignore ambiguous values in between

    Score_l = ||mu_pos - mu_neg||^2 / (within_dispersion + eps)
    Final score = weighted average over valid labels (weighted by used sample count).

    If no label has enough pos & neg samples, returns 0.0.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be [B,H], got {tuple(embeddings.shape)}")

    # labels -> [B, L]
    if labels.ndim == 3 and labels.shape[1] == 1:
        Y = labels.squeeze(1)
    elif labels.ndim == 2:
        Y = labels
    else:
        raise ValueError(f"labels must be [B,1,L] or [B,L], got {tuple(labels.shape)}")

    B, H = embeddings.shape
    if Y.shape[0] != B:
        raise ValueError("embeddings and labels must have the same batch size")

    X = embeddings
    if normalize_embeddings:
        X = torch.nn.functional.normalize(X, p=2, dim=-1)

    Y = Y.to(dtype=X.dtype)

    pos = (Y >= pos_thr).to(X.dtype)  # [B,L]
    neg = (Y <= neg_thr).to(X.dtype)  # [B,L]

    n_pos = pos.sum(dim=0)  # [L]
    n_neg = neg.sum(dim=0)  # [L]
    valid = (n_pos >= min_pos) & (n_neg >= min_neg)

    if not torch.any(valid):
        return X.new_tensor(0.0)

    # Centroids: [L,H]
    sum_pos = pos.T @ X
    sum_neg = neg.T @ X
    mu_pos = sum_pos / (n_pos.unsqueeze(1) + eps)
    mu_neg = sum_neg / (n_neg.unsqueeze(1) + eps)

    between = ((mu_pos - mu_neg) ** 2).sum(dim=1)  # [L], >= 0

    # Within dispersion using: sum||x-mu||^2 = sum||x||^2 - n||mu||^2
    x2 = (X ** 2).sum(dim=1)          # [B]
    sum_x2_pos = pos.T @ x2           # [L]
    sum_x2_neg = neg.T @ x2           # [L]
    mu_pos2 = (mu_pos ** 2).sum(dim=1)
    mu_neg2 = (mu_neg ** 2).sum(dim=1)

    within_sum = (sum_x2_pos - n_pos * mu_pos2).clamp_min(0) + (sum_x2_neg - n_neg * mu_neg2).clamp_min(0)
    within_mean = within_sum / (n_pos + n_neg + eps)  # [L], >= 0

    per_label = between / (within_mean + eps)  # [L]

    weights = (n_pos + n_neg)                  # [L]
    score = (per_label[valid] * weights[valid]).sum() / (weights[valid].sum() + eps)
    return score


class PredictiveHead(nn.Module):
    """Predictive loss: predicts the projection of the time-shifted view from the backbone output of the anchor view
    and the signed offset between them (in windows); one hidden layer."""

    def __init__(self, backbone_dim: int, out_dim: int):
        super().__init__()
        hidden = max(64, 2 * backbone_dim)
        self.net = nn.Sequential(nn.Linear(backbone_dim + 1, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Linear(hidden, out_dim))

    def forward(self, backbone: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([backbone, offset[:, None].to(backbone.dtype)], dim=1))


def predictive_nce(pred: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor, z3: torch.Tensor, valid: torch.Tensor,
                   temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    InfoNCE of the predicted third views: per window, the candidates are the third views of all windows (its own is
    the target) and its own two views (z1, z2: same video, other time), so what stays constant within the video does
    not identify the target. Only windows with valid (a time-shifted third view) are scored. z1-z3 are normalized.

    Returns:
        (loss, top-1 accuracy), both 0 without valid windows.
    """
    p = F.normalize(pred.float(), dim=1)
    logits = torch.cat([p @ z3.float().T, (p * z1.float()).sum(1, keepdim=True), (p * z2.float()).sum(1, keepdim=True)],
                       dim=1) / temperature
    target = torch.arange(len(p), device=p.device)
    if not valid.any():
        return logits.sum() * 0.0, logits.new_zeros(())
    loss = F.cross_entropy(logits[valid], target[valid])
    acc = (logits[valid].argmax(dim=1) == target[valid]).float().mean()
    return loss, acc


def _fetch_later_windows(
    idx: torch.Tensor,
    later_map: np.ndarray,
    memory_X: Optional[np.ndarray],
    x_path: Optional[str],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fetches windows temporal_lag_frames later in the same video for a batch of sample indices.
    Returns (x_later on device, valid bool mask on device, safe_later_idx long on device)."""
    idx_np = idx.detach().cpu().numpy().astype(np.int64, copy=False)
    later_np = later_map[idx_np]
    valid_np = later_np >= 0
    safe_np = np.where(valid_np, later_np, idx_np)
    if memory_X is not None:
        x_np = memory_X[safe_np]
    else:
        import h5py
        uniq, inv = np.unique(safe_np, return_inverse=True)
        with h5py.File(x_path, "r") as f:
            x_np = f["X"][uniq][inv]
    x_later = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(device, non_blocking=True)
    return x_later, torch.from_numpy(valid_np).to(device), torch.from_numpy(safe_np).to(device)


def step_contrastive_distill(
    model: nn.Module,  # ContrastivePT or DataParallel(ContrastivePT)
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # (x, a, idx)
    ctx: SimpleNamespace,
) -> StepResult:
    x_full, a_full, idx = batch
    base = unwrap_dp(model)
    device = x_full.device
    apply_distill = getattr(ctx, "apply_distill", True)
    edge_index = getattr(ctx, "edge_index", None)  
    if edge_index is None: # pragma: no cover
        raise RuntimeError("ctx.edge_index is required for contrastive augmentation!")
    
    contrastive_cfg=getattr(ctx, "contrastive_cfg", None)
    window_len = getattr(ctx, "window_len", None) or contrastive_cfg.contrastive_window
    neg_min_shift, neg_max_shift = _hard_negative_shift_range(contrastive_cfg, window_len)
    
    a_full = recompute_edges(x_full, edge_index)
    rot_precomp = getattr(ctx, "rot_precomp", None)
    if rot_precomp is None: # pragma: no cover
        raise RuntimeError("ctx.rot_precomp is required (build it once in fit_contrastive).")

    # Run Augmentation on duplicated batches to create two different augmented views efficiently
    x_full_twice = torch.cat((x_full, x_full), dim=0)
    a_full_twice = torch.cat((a_full, a_full), dim=0)

    x_aug_twice, a_aug_twice, shift_twice = _make_augmented_view(
        x_full_twice, a_full_twice, edge_index, window_len, rot_precomp, return_shift=True,
        min_shift = contrastive_cfg.aug_min_shift,
        max_shift = contrastive_cfg.aug_max_shift,
        p_shift = contrastive_cfg.aug_p_shift,
        noise_sigma = contrastive_cfg.aug_noise_sigma,  
        p_noise = contrastive_cfg.aug_p_noise,           
        max_interp = contrastive_cfg.aug_max_interp,
        min_interp = contrastive_cfg.aug_min_interp,         
        p_interp = contrastive_cfg.aug_p_interp, 
        max_rot = contrastive_cfg.aug_max_rot, 
        n_rot = contrastive_cfg.aug_n_rot,
        p_rot = contrastive_cfg.aug_p_rot, 
        node_drop_min = contrastive_cfg.aug_node_drop_min,
        node_drop_max = contrastive_cfg.aug_node_drop_max,
        p_node_drop = contrastive_cfg.aug_p_node_drop,
        p_mask_drop = contrastive_cfg.aug_p_mask_drop,
        n_social = int(getattr(base, "social_nodes", 0)),
        **_tracking_noise_kwargs(contrastive_cfg),
    )

    # Time-shifted third view: used by nce, vamp2, softclt, lejepa (either in-window shift or later_sample lag)
    loss_fn = base.loss_function
    shift_view_mode = getattr(contrastive_cfg, "shift_view_mode", "schedule")
    later_map = getattr(ctx, "later_map", None)
    use_later_view = later_map is not None
    use_shift_view = (loss_fn in ("nce", "vamp2", "softclt", "lejepa")) and (shift_view_mode != "off" or use_later_view)
    x_aug_shift, a_aug_shift, shift_third = None, None, None
    valid_shift, later_idx_t = None, None
    neg_aug = (loss_fn == "nce") and (shift_view_mode == "neg_aug") and (not use_later_view)
    is_shift = None  # "neg_aug": per sample, True = time-shifted window, False = negative augmentation
    if use_shift_view:
        if use_later_view:
            x_third, valid_shift, later_idx_t = _fetch_later_windows(
                idx, later_map, getattr(ctx, "memory_X", None), getattr(ctx, "x_path", None), device
            )
            a_third = a_full
            s_min, s_max, s_p = contrastive_cfg.aug_min_shift, contrastive_cfg.aug_max_shift, contrastive_cfg.aug_p_shift
        else:
            # "neg_aug": part of the samples get a negative augmentation of the same (unshifted) window instead of a
            # time-shifted one; it gets the same regular augmentations as the positives, so their artefacts cannot tell it
            # apart
            x_third = x_full
            a_third = a_full
            if neg_aug:
                is_shift = torch.rand(x_full.shape[0], device=device) < float(contrastive_cfg.neg_aug_shift_fraction)
                if not is_shift.all():
                    x_third = x_full.clone()
                    x_third[~is_shift] = _negative_augmentation(
                        x_full[~is_shift], window_len, ctx.animal_nodes,
                        types=tuple(contrastive_cfg.neg_aug_types),
                        offset=tuple(contrastive_cfg.neg_aug_offset),
                        rotation=tuple(contrastive_cfg.neg_aug_rotation),
                        block_len=tuple(contrastive_cfg.neg_aug_block_len),
                        edge_index=edge_index,
                        plot=False,
                    )
            s_min, s_max, s_p = neg_min_shift, neg_max_shift, (is_shift.float() if neg_aug else 1.0)
        x_aug_shift, a_aug_shift, shift_third = _make_augmented_view(
            x_third, a_third, edge_index, window_len, rot_precomp, return_shift=True,
            min_shift = s_min,
            max_shift = s_max,
            p_shift = s_p,  # per sample: shifted or not
            noise_sigma = contrastive_cfg.aug_noise_sigma,  
            p_noise = contrastive_cfg.aug_p_noise,           
            max_interp = contrastive_cfg.aug_max_interp,
            min_interp = contrastive_cfg.aug_min_interp,         
            p_interp = contrastive_cfg.aug_p_interp, 
            max_rot = contrastive_cfg.aug_max_rot, 
            n_rot = contrastive_cfg.aug_n_rot,
            p_rot = contrastive_cfg.aug_p_rot, 
            node_drop_min = contrastive_cfg.aug_node_drop_min,
            node_drop_max = contrastive_cfg.aug_node_drop_max,
            p_node_drop = contrastive_cfg.aug_p_node_drop,
            p_mask_drop = contrastive_cfg.aug_p_mask_drop,
            n_social = int(getattr(base, "social_nodes", 0)),
            **_tracking_noise_kwargs(contrastive_cfg),
        )

    # Split back into two views
    x_aug1, x_aug2 = torch.chunk(x_aug_twice, chunks=2, dim=0)  
    a_aug1, a_aug2 = torch.chunk(a_aug_twice, chunks=2, dim=0)  

    # The regression teacher, prototype loss in backbone space, and loss_space="bottleneck" need the backbone output
    regression_targets = getattr(ctx, "regression_targets", None)
    prototypes = getattr(ctx, "prototypes", None)
    proto_backbone = prototypes is not None and contrastive_cfg.proto_space == "backbone"
    predictive_head = getattr(ctx, "predictive_head", None) if (use_shift_view and loss_fn == "nce") else None
    loss_space = str(getattr(contrastive_cfg, "loss_space", "projection")).lower()
    reg_head_mod = unwrap_dp(ctx.regression_head) if getattr(ctx, "regression_head", None) is not None else None
    use_bottleneck_loss = (
        loss_space == "bottleneck"
        and reg_head_mod is not None
        and hasattr(reg_head_mod, "encode")
    )
    need_view2 = (loss_fn != "vamp2") or (not use_shift_view) or proto_backbone
    backbone1, backbone2, backbone3 = None, None, None
    if regression_targets is not None or proto_backbone or predictive_head is not None or use_bottleneck_loss:
        z_view1, backbone1 = model(x_aug1, a_aug1, return_backbone=True)
    else:
        z_view1 = model(x_aug1, a_aug1)
    if need_view2:
        if proto_backbone or use_bottleneck_loss:
            z_view2, backbone2 = model(x_aug2, a_aug2, return_backbone=True)
        else:
            z_view2 = model(x_aug2, a_aug2)
    else:
        z_view2 = z_view1
    if use_shift_view and neg_aug and not bool(is_shift.all()):
        # A batch of only unrealistic windows: with its own batch statistics, the batch as a whole could be told apart
        # from the positives without looking at single windows (and it would shift the running statistics used at
        # inference), so it is normalized with the running statistics of the real windows instead. Only real
        # time-shifted windows (neg_aug_shift_fraction=1.0): batch statistics as in "schedule"
        with _batchnorm_eval(model):
            if use_bottleneck_loss:
                z_view3, backbone3 = model(x_aug_shift, a_aug_shift, return_backbone=True)
            else:
                z_view3 = model(x_aug_shift, a_aug_shift)
    elif use_shift_view:
        if use_bottleneck_loss:
            z_view3, backbone3 = model(x_aug_shift, a_aug_shift, return_backbone=True)
        else:
            z_view3 = model(x_aug_shift, a_aug_shift)
    else:
        z_view3 = None

    labels = getattr(ctx, "labels", None) 
    seperability=torch.tensor(0)
    if labels is not None:
        seperability=label_separation_score(z_view1,labels)

    # Optional shared bottleneck code: both the regression head and the SSL loss operate directly on z_bn
    z1_bn = reg_head_mod.encode(backbone1.float()) if use_bottleneck_loss else None
    if use_bottleneck_loss:
        z2_bn = reg_head_mod.encode(backbone2.float()) if backbone2 is not None else z1_bn
        z3_bn = reg_head_mod.encode(backbone3.float()) if backbone3 is not None else None
        loss_z1, loss_z2, loss_z3 = z1_bn, z2_bn, z3_bn
    else:
        loss_z1, loss_z2, loss_z3 = z_view1, z_view2, z_view3

    # Normalize row-wise for cosine/spherical losses (keep unnormalized Euclidean space for vicreg / vamp2 / lejepa)
    unnormalized_loss = loss_fn in ("vicreg", "vamp2", "lejepa")
    if not unnormalized_loss:
        z_view1 = torch.nn.functional.normalize(z_view1, dim=1)
        z_view2 = torch.nn.functional.normalize(z_view2, dim=1)
        if z_view3 is not None:
            z_view3 = torch.nn.functional.normalize(z_view3, dim=1)
        if use_bottleneck_loss:
            loss_z1 = torch.nn.functional.normalize(loss_z1, dim=1)
            loss_z2 = torch.nn.functional.normalize(loss_z2, dim=1)
            if loss_z3 is not None:
                loss_z3 = torch.nn.functional.normalize(loss_z3, dim=1)
        else:
            loss_z1, loss_z2, loss_z3 = z_view1, z_view2, z_view3

    # Diagnostics of the third view (cosine): to its anchor, and between the third views of different windows. The
    # latter clearly above neg_similarity = the third views are collected in one region (e.g. "looks artificial")
    v3_sim, v3v3_sim = None, None
    if z_view3 is not None and not unnormalized_loss:
        with torch.no_grad():
            z3 = z_view3.float()
            v3_sim = (z_view1.float() * z3).sum(dim=1).mean()
            n3 = z3.shape[0]
            v3v3_sim = ((z3 @ z3.T).sum() - n3) / max(n3 * (n3 - 1), 1)


    n_pos_samples=int(np.max([0,(int((ctx.epoch-5)/90))]))
    weighting_step=np.max([0,ctx.epoch-60])
    #weighting_level=-ctx.epoch*1.5/ctx.num_epochs+0.75 #weighting_step/ctx.num_epochs


    shift1 = torch.chunk(shift_twice, chunks=2, dim=0)[0]
    shift_weights = None
    if neg_aug and z_view3 is not None:
        # Mixed hard negatives: time-shifted windows with a decaying weight, negative augmentations with a constant one
        shift_w = _shift_negative_weight(ctx.epoch, ctx.num_epochs, float(contrastive_cfg.neg_aug_shift_floor),
                                         float(contrastive_cfg.neg_aug_shift_start),
                                         tuple(contrastive_cfg.neg_aug_decay))
        weighting_level = 1.0  # > 0: hard negative, weighted per sample with shift_weights
        shift_weights = torch.where(is_shift, shift_w, float(contrastive_cfg.neg_aug_weight)).to(z_view3.dtype)
    elif shift_view_mode == "off" or shift_third is None:
        weighting_level = 0.0
    elif shift_view_mode == "soft_positive":
        # Soft positive, weight decays with the frame distance between the anchor (view 1) and the shifted view
        weighting_level = -1.0
        dt = (shift_third - shift1).abs().float()
        shift_weights = 2.0 * torch.sigmoid(-float(contrastive_cfg.soft_temporal_tau) * dt)
    else:
        weighting_level = _shift_schedule_weight(ctx.epoch, ctx.num_epochs)

    # Extra inputs for SoftCLT (target similarity) and LeJEPA (temporal prediction in z space)
    softclt_targets, softclt_shift_targets, softclt_shift_dt = None, None, None
    if loss_fn == "softclt":
        if regression_targets is not None:
            softclt_targets = regression_targets[idx.to(device).long()]
            if use_shift_view:
                softclt_shift_targets = (
                    regression_targets[later_idx_t] if (use_later_view and later_idx_t is not None) else softclt_targets
                )
        if use_shift_view and not use_later_view and shift_third is not None:
            softclt_shift_dt = (shift_third - shift1).abs().float()

    lejepa_pred, eff_valid_shift = None, valid_shift
    if loss_fn == "lejepa" and use_shift_view and getattr(ctx, "lejepa_predictor", None) is not None:
        lag_f = float(getattr(contrastive_cfg, "temporal_lag_frames", 0))
        offset_f = (lag_f + (shift_third - shift1).float()) if use_later_view else (shift_third - shift1).float()
        eff_valid_shift = valid_shift if valid_shift is not None else (offset_f != 0)
        lejepa_pred = ctx.lejepa_predictor(loss_z1.float(), offset_f / float(window_len))

    # Base contrastive / SSL loss
    temperature = _temperature_at(contrastive_cfg, base.temperature, ctx.epoch, ctx.num_epochs,
                                  train=getattr(ctx, "train", True))
    loss, l_term1, l_term2, l_term3 = select_contrastive_loss_pt(
        loss_z1, loss_z2, loss_z3,
        similarity=base.similarity_function,
        loss_fn=loss_fn,
        temperature=temperature,
        tau=base.tau,
        beta=base.beta,
        elimination_topk=contrastive_cfg.elimination_topk,
        vicreg_lambda_inv = ctx.contrastive_cfg.vicreg_lambda_inv, #25.0,
        vicreg_lambda_var = ctx.contrastive_cfg.vicreg_lambda_var, #25.0,
        vicreg_lambda_cov = ctx.contrastive_cfg.vicreg_lambda_cov, #0.5,
        vicreg_gamma = ctx.contrastive_cfg.vicreg_gamma, #1.0,
        vicreg_eps = ctx.contrastive_cfg.vicreg_eps, #1e-4,
        top_m_pos=n_pos_samples,#,int(ctx.epoch/35)
        sim_threshold=ctx.contrastive_cfg.sim_threshold, #0.95,
        weighting_level=weighting_level,
        shift_weights=shift_weights,
        valid_shift=eff_valid_shift,
        vamp2_eps=float(getattr(contrastive_cfg, "vamp2_eps", 1e-2)),
        softclt_targets=softclt_targets,
        softclt_shift_targets=softclt_shift_targets,
        softclt_topk=int(getattr(contrastive_cfg, "softclt_topk", 5)),
        softclt_inst_alpha=float(getattr(contrastive_cfg, "softclt_inst_alpha", 0.5)),
        softclt_temp_weight=float(getattr(contrastive_cfg, "softclt_temp_weight", 0.5)),
        softclt_shift_dt=softclt_shift_dt,
        soft_temporal_tau=float(getattr(contrastive_cfg, "soft_temporal_tau", 0.1)),
        lejepa_pred=lejepa_pred,
        lejepa_lambda=float(getattr(contrastive_cfg, "lejepa_lambda", 0.05)),
        lejepa_slices=int(getattr(contrastive_cfg, "lejepa_slices", 256)),
        lejepa_knots=int(getattr(contrastive_cfg, "lejepa_knots", 17)),
        lejepa_t_max=float(getattr(contrastive_cfg, "lejepa_t_max", 3.0)),
    )
    loss = float(getattr(contrastive_cfg, "contrastive_weight", 1.0)) * loss

    pos_mean, neg_mean, inv_loss, var_loss, cov_loss = None, None, None, None, None
    if base.loss_function != "vicreg":
        pos_mean=l_term1
        neg_mean=l_term2
    else:
        inv_loss=l_term1
        var_loss=l_term2
        cov_loss=l_term3

    distill_loss = torch.tensor(0.0, device=device, dtype=loss.dtype)

    # Distillation on the main window embedding
    lambda_distill = 0.0
    if hasattr(ctx, "lambda_scheduler") and ctx.lambda_scheduler is not None:
        lambda_distill = float(ctx.lambda_scheduler.get_weight())

    if apply_distill and hasattr(ctx, "distill_head") and lambda_distill > 0.0:
        z_main = z_view1
        logits = ctx.distill_head(z_main)

        idx = idx.to(device).long()
        tau_b = ctx.tau_star[idx]

        eps = 1e-8
        T = float(getattr(ctx, "distill_sharpen_T", 0.5))
        if T > 0.0:
            logits_t = (tau_b.clamp_min(eps)).log() / T
            tau_b = torch.softmax(logits_t, dim=-1)

        if getattr(ctx, "distill_conf_weight", False):
            conf = tau_b.max(dim=1).values
            thr = float(getattr(ctx, "distill_conf_thresh", 0.6))
            w = ((conf - thr) / max(1e-6, (1.0 - thr))).clamp(0.0, 1.0).detach()
            per_sample = _soft_ce_logits(logits, tau_b, reduction="none")
            distill_loss = (w * per_sample).mean()
        else:
            distill_loss = _soft_ce_logits(logits, tau_b, reduction="mean")

        distill_loss = lambda_distill * distill_loss
        total = loss + distill_loss
    else:
        total = loss

    # Regression teacher: predict the views of the unaugmented window from the backbone output of the augmented view.
    # Every view has a mean squared norm of 1, so predicting zeros gives a loss of about lambda_regression; the views
    # are combined with their weighted mean. Logged as distill_loss, each view's unweighted error (about the fraction
    # of its variance not explained) as view_<name>.
    view_losses = {}
    if regression_targets is not None:
        target = regression_targets[idx.to(device).long()]
        valid = None
        if getattr(ctx, "regression_missing", False):  # NaN targets: shifted views without a later window, left out
            valid = ~torch.isnan(target)
            target = torch.nan_to_num(target)  # (NaN in the difference would give NaN gradients despite the mask)
        pred_views = reg_head_mod.out(z1_bn) if (use_bottleneck_loss and z1_bn is not None) else ctx.regression_head(backbone1.float())
        err = (pred_views - target).pow(2)
        if valid is not None:
            err = torch.where(valid, err, torch.zeros_like(err))
        weighted, weight_sum = 0.0, 0.0
        for name, start, end, weight in ctx.regression_views:
            view_err = err[:, start:end].sum(dim=1)
            has = None if valid is None else valid[:, start]  # a view is missing as a whole
            view_loss = view_err.mean() if has is None else view_err.sum() / has.sum().clamp_min(1)
            view_losses[f"view_{name}"] = float(view_loss.detach().item())  # unweighted
            if name == "social" and getattr(ctx, "social_weights", None) is not None:
                w = ctx.social_weights[idx.to(device).long()]  # social_near_weight
                view_loss = (view_err * w).mean() if has is None else (view_err * w).sum() / (w * has).sum().clamp_min(1e-12)
            if name == "social" and getattr(ctx, "social_split", None) is not None:
                # partner near / far: error relative to the variance of the targets within the group (None: no such
                # sample in the batch, skipped in the epoch mean)
                near_all, var_near, var_far = ctx.social_split
                near = near_all[idx.to(device).long()]
                for tag, group, var in (("near", near, var_near), ("far", ~near, var_far)):
                    group = group if has is None else group & has
                    view_losses[f"view_social_{tag}"] = (
                        float(view_err[group].mean().detach().item()) / var if bool(group.any()) else None)
            weighted, weight_sum = weighted + weight * view_loss, weight_sum + weight
        distill_loss = ctx.lambda_regression * weighted / weight_sum
        total = total + distill_loss

    # Prototype loss (ProtoNCE, training only): both views are pulled towards the prototype of their window and pushed
    # away from the other prototypes, each prototype with its own temperature (concentration), averaged over clusterings
    # Predictive loss: the third view from the anchor's backbone output and the signed offset between the two views
    pred_loss, pred_acc = None, None
    if predictive_head is not None:
        offset = (shift_third - torch.chunk(shift_twice, chunks=2, dim=0)[0]).float()
        valid = offset != 0  # clipped at the window edges, or "neg_aug" samples without a shift
        if is_shift is not None:
            valid = valid & is_shift
        pred = predictive_head(backbone1.float(), offset / window_len)
        pred_loss, pred_acc = predictive_nce(pred, z_view1, z_view2, z_view3, valid, temperature)
        pred_loss = ctx.predictive_weight * pred_loss
        total = total + pred_loss

    proto_loss = None
    if prototypes is not None:
        idx_long = idx.to(device).long()
        proto_loss = 0.0
        for z in ((backbone1, backbone2) if proto_backbone else (z_view1, z_view2)):
            z = F.normalize(z.float(), dim=1)
            for centroids, assignments, concentration in prototypes:
                proto_loss = proto_loss + F.cross_entropy(z @ centroids.T / concentration, assignments[idx_long])
        proto_loss = ctx.proto_weight * proto_loss / (2 * len(prototypes))
        total = total + proto_loss

    logs = {
        "total_loss": float(total.detach().item()),
        "pos_similarity": float(pos_mean.detach().item()) if pos_mean is not None else None,
        "neg_similarity": float(neg_mean.detach().item()) if neg_mean is not None else None,
        "v3_similarity": float(v3_sim.item()) if v3_sim is not None else None,
        "v3v3_similarity": float(v3v3_sim.item()) if v3v3_sim is not None else None,
        "invariance_loss" : float(inv_loss.detach().item()) if inv_loss is not None else None,
        "variance_loss" : float(var_loss.detach().item()) if var_loss is not None else None,
        "covariance_loss" : float(cov_loss.detach().item()) if cov_loss is not None else None,
        "distill_loss": float(distill_loss.detach().item()) if torch.is_tensor(distill_loss) else float(distill_loss),
        "proto_loss": float(proto_loss.detach().item()) if proto_loss is not None else None,
        "pred_loss": float(pred_loss.detach().item()) if pred_loss is not None else None,
        "pred_acc": float(pred_acc.item()) if pred_acc is not None else None,
        "seperability": float(seperability.detach().item()),
        **view_losses,
    }
    return StepResult(loss=total, logs=logs)


IN_MEMORY_MAX_GB = 24.0  # training windows up to this size go into memory by default (CommonFitCfg.in_memory)


def _training_in_memory(setting: Optional[bool], dataset, num_workers: int = 0) -> bool:
    """Whether the training windows are held in memory (random batches every epoch): as set, else when they take at
    most IN_MEMORY_MAX_GB and at most half of the available memory (one copy per loader worker). One info line."""
    size = dataset.memory_bytes()
    if setting is None:
        need, limit = size * max(1, num_workers), IN_MEMORY_MAX_GB * 1e9
        try:
            import psutil
            limit = min(limit, 0.5 * psutil.virtual_memory().available)
        except ImportError:  # pragma: no cover
            pass
        setting = need <= limit
    print(f"Training windows ({size / 1e9:.2f} GB): " + ("in memory, a new random batch composition every epoch" if setting
          else "read from the HDF5 file in blocks of consecutive windows (the same windows meet in every epoch)"))
    return bool(setting)


def _make_cfg(cfg_cls, **kwargs):
    """Build a config dataclass; arguments passed as None fall back to the dataclass defaults."""
    return cfg_cls(**{k: v for k, v in kwargs.items() if v is not None})


def _continue_mode(continue_training) -> Union[bool, str]:
    """Normalizes continue_training to False, "distill" or "resume"."""
    if continue_training is None or continue_training is False:
        return False
    if isinstance(continue_training, str) and continue_training.lower() in ("distill", "resume"):
        return continue_training.lower()
    raise ValueError(f"\"continue_training\" needs to be False, \"distill\" or \"resume\", got {continue_training!r}")


def _cfg_from_dict(cfg_cls, values: Optional[dict]):
    """Config dataclass from a stored dict; fields added since keep their defaults, removed ones are dropped."""
    names = {f.name for f in fields(cfg_cls)}
    return cfg_cls(**{k: v for k, v in (values or {}).items() if k in names})


def _load_continue_checkpoint(
    mode: str,
    common_cfg: CommonFitCfg,
    teacher_cfg: TurtleTeacherCfg,
    vade_cfg: VaDECfg,
    contrastive_cfg: ContrastiveCfg,
    device: torch.device,
):
    """
    Loads the checkpoint common_cfg.pretrained to continue training from and prints one line about it.

    "resume": the configs are the stored ones (except num_workers and prefetch_factor), the training continues after the
    stored epoch until the original number of epochs. "distill": a new training with the given configs on top of the
    checkpoint weights; the architecture (and the contrastive window) is taken from the checkpoint.

    Returns:
        (common_cfg, teacher_cfg, vade_cfg, contrastive_cfg, model, rebuild_spec, resume_state), resume_state is None
        for "distill".
    """
    path = common_cfg.pretrained
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    spec = ckpt.get("rebuild_spec")
    if spec is None:
        raise ValueError(f"{path} has no rebuild_spec and can not be trained further.")
    model_name = str(spec["model_name"]).lower()
    if model_name == "vade":
        raise NotImplementedError("continue_training is not available for VaDE yet.")

    resume_state = None
    if mode == "resume":
        resume_state = ckpt.get("resume")
        if resume_state is None:
            raise ValueError(f"{path} can not be resumed: \"resume\" needs the last_model.pth of an interrupted training.")
        cfgs = resume_state["configs"]
        num_workers, prefetch_factor = common_cfg.num_workers, common_cfg.prefetch_factor
        common_cfg = _cfg_from_dict(CommonFitCfg, cfgs["common_cfg"])
        common_cfg.num_workers, common_cfg.prefetch_factor, common_cfg.pretrained = num_workers, prefetch_factor, path
        teacher_cfg = _cfg_from_dict(TurtleTeacherCfg, cfgs["teacher_cfg"])
        vade_cfg = _cfg_from_dict(VaDECfg, cfgs["vade_cfg"])
        contrastive_cfg = _cfg_from_dict(ContrastiveCfg, cfgs["contrastive_cfg"])
        done = int(resume_state["epoch"]) + 1
        if done >= common_cfg.epochs:
            raise ValueError(f"{path} has already finished all {common_cfg.epochs} epochs, there is nothing to resume.")
        resume_state = dict(resume_state, log_summary=ckpt.get("log_summary"))
        print(f"Resuming the training of {path} at epoch {done + 1}/{common_cfg.epochs} with its original settings; "
              f"current inputs except the data, device and system settings (num_workers, prefetch_factor) are ignored.")
    else:
        arch = [("model_name", common_cfg, spec["model_name"]), ("encoder_type", common_cfg, spec["encoder_type"]),
                ("latent_dim", common_cfg, int(spec["latent_dim"]))]
        arch += [(name, common_cfg, spec[name]) for name in ("tcn_conv_filters", "tcn_kernel_size", "tcn_conv_stacks")
                 if spec.get(name) is not None]
        if spec.get("tcn_conv_dilations") is not None:
            arch.append(("tcn_conv_dilations", common_cfg, tuple(spec["tcn_conv_dilations"])))
        if model_name == "vqvae":
            arch.append(("n_components", common_cfg, int(spec["n_components"])))
        if model_name == "contrastive":
            arch.append(("contrastive_window", contrastive_cfg, int(spec.get("window_len", 12))))
        changed = []
        for name, cfg, value in arch:
            current = getattr(cfg, name)
            if (str(current).lower() != str(value).lower()) if isinstance(value, str) else (current != value):
                changed.append(f"{name}={value}")
            setattr(cfg, name, value)
        print(f"Continuing the training of {path} with the given settings (new schedule from epoch 1), architecture "
              f"from the checkpoint" + (f" ({', '.join(changed)})." if changed else "."))

    model, _, _, _ = deepof.clustering.model_utils_new.load_model_from_ckpt(path, device=device, print_info=False)
    return common_cfg, teacher_cfg, vade_cfg, contrastive_cfg, model, spec, resume_state


def _build_lazy_parameters(model: nn.Module, x_shape: tuple, a_shape: tuple, device: torch.device) -> None:
    """Builds the parameters created on the first forward pass (CensNet) before the optimizer is set up, so they are
    trained. Runs in eval mode (no dropout, no BatchNorm statistics); a no-op if they exist already."""
    m = unwrap_dp(model)
    was_training = m.training
    m.eval()
    deepof.clustering.model_utils_new._materialize_encoder(m, tuple(x_shape), tuple(a_shape), device)
    m.train(was_training)


def _training_state(
    epoch: int,
    configs: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    scaler: GradScaler,
    heads: Dict[str, Optional[nn.Module]],
    lambda_scheduler: Optional[Dynamic_weight_manager],
    best: Dict[str, float],
    tau_star: Optional[torch.Tensor],
) -> Dict[str, Any]:
    """State to resume a training after this epoch (stored in last_model.pth): configs, optimizer, schedulers, heads,
    best-model tracking, teacher targets and random states."""
    return {
        "epoch": int(epoch),
        "configs": {name: (asdict(cfg) if cfg is not None else None) for name, cfg in configs.items()},
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "scaler": scaler.state_dict(),
        "heads": {name: unwrap_dp(head).state_dict() for name, head in heads.items() if head is not None},
        "lambda_iteration": lambda_scheduler.current_iteration if lambda_scheduler is not None else None,
        "best": dict(best),
        "tau_star": tau_star.detach().cpu() if tau_star is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def _restore_training_state(
    state: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    scaler: GradScaler,
    heads: Dict[str, Optional[nn.Module]],
    lambda_scheduler: Optional[Dynamic_weight_manager],
    train_loader: DataLoader,
) -> Tuple[int, Dict[str, float]]:
    """Restores a _training_state, right before the epoch loop. Returns (first epoch to train, best-model tracking)."""
    optimizer.load_state_dict(state["optimizer"])
    if lr_scheduler is not None and state["lr_scheduler"] is not None:
        lr_scheduler.load_state_dict(state["lr_scheduler"])
    if state["scaler"]:  # empty if saved from a disabled scaler
        scaler.load_state_dict(state["scaler"])
    for name, head in heads.items():
        if head is not None and name in state["heads"]:
            unwrap_dp(head).load_state_dict(state["heads"][name])
    if lambda_scheduler is not None and state["lambda_iteration"] is not None:
        lambda_scheduler.current_iteration = int(state["lambda_iteration"])
    start_epoch = int(state["epoch"]) + 1
    # The training loader shuffles with a counter of its iterations; worker copies take it over when they start, so it
    # is set before the first iteration
    train_loader.dataset._epoch = start_epoch
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return start_epoch, dict(state["best"])


def train_deepof_model(
    preprocessed_object: Tuple[dict, dict] = None,
    adjacency_matrix: np.ndarray = None,
    meta_info: dict = None,
    encoder_type: str = None,
    batch_size: int = None,
    latent_dim: int = None,
    epochs: int = None,
    output_path: str = None,
    # Logging/IO
    n_clusters: Optional[int] = None,
    learning_rate: Optional[float] = None,
    log_history: Optional[bool] = None,
    data_path: Optional[str] = None,
    pretrained: Optional[str] = None,
    # With a pretrained checkpoint: False (only load it), "distill" (train it further with the given settings, new
    # schedule) or "resume" (continue an interrupted training from its last_model.pth with the original settings)
    continue_training: Union[bool, str] = False,
    save_weights: Optional[bool] = None,
    run: Optional[int] = None,
    # Encoder specific options
    tcn_conv_filters: Optional[int] = None,
    tcn_kernel_size: Optional[int] = None,
    tcn_conv_stacks: Optional[int] = None,
    tcn_conv_dilations: Optional[tuple] = None,
    input_layout: Optional[str] = None,  # graph encoders' input: "nodes" (default) or "legacy" (<= 0.9.0)
    in_memory: Optional[bool] = None,  # training windows in memory, random batches every epoch (None: by size)
    # LEarning rate adjust5ments:
    lr_warmup_start_factor: Optional[float] = None,
    lr_warmup_end_factor: Optional[float] = None,
    lr_warmup_epochs: Optional[int] = None,
    # VaDE-specific
    reg_cat_clusters: Optional[float] = None,
    recluster: Optional[bool] = None,
    freeze_gmm_epochs: Optional[int] = None,
    freeze_decoder_epochs: Optional[int] = None,
    prior_loss_weight: Optional[float] = None,
    gmm_learning_rate: Optional[float] = None,
    learning_rate_pretrain: Optional[float] = None,
    # Regularization knobs
    interaction_regularization: Optional[float] = None,
    kmeans_loss: Optional[float] = None,
    # VQVAE: weight of the commitment loss, and epochs of autoencoder warm-up (bypass decoder only) before the codebook is
    # set to k-means centroids of the encoder outputs
    vq_beta: Optional[float] = None,
    vq_warmup_epochs: Optional[int] = None,
    # VQVAE codebook: EMA decay of the codes as running centroids (0: trained by gradient) and the usage share below
    # which a code is moved to an encoder output (first half of the training)
    vq_ema_decay: Optional[float] = None,
    vq_restart_below: Optional[float] = None,
    # System
    num_workers: Optional[int] = None,
    prefetch_factor: Optional[int] = None,
    use_amp: Optional[bool] = None,
    # TURTLE teacher + distillation (VaDE)
    use_turtle_teacher: Optional[bool] = None,
    teacher_gamma: Optional[float] = None,
    teacher_outer_steps: Optional[int] = None,
    teacher_inner_steps: Optional[int] = None,
    teacher_normalize_feats: Optional[bool] = None,
    lambda_distill: Optional[float] = None,
    lambda_decay_start: Optional[int] = None,
    lambda_end_weight: Optional[float] = None,
    lambda_cooldown: Optional[int] = None,
    teacher_refresh_every: Optional[int] = None,
    teacher_freeze_at: Optional[int] = None,
    teacher_head_temp: Optional[float] = None,
    teacher_task_temp: Optional[float] = None,
    teacher_alpha_sample_entropy: Optional[float] = None,
    teacher_batch_size: Optional[int] = None,
    # Vade pretrain
    pretrain_epochs: Optional[int] = None,
    kmeans_loss_pretrain: Optional[float] = None,
    repel_weight_pretrain: Optional[float] = None,
    repel_length_scale_pretrain: Optional[float] = None,
    nonempty_weight_pretrain: Optional[float] = None,
    nonempty_p_pretrain: Optional[float] = None,
    nonempty_floor_percent_pretrain: Optional[float] = None,
    # KL cap
    kl_annealing_mode: Optional[str] = None,
    kl_max_weight: Optional[float] = None,
    kl_warmup: Optional[int] = None,
    kl_end_weight: Optional[float] = None,
    kl_cooldown: Optional[int] = None,
    kl_annealing_mode_pretrain: Optional[str] = None,
    kl_max_weight_pretrain: Optional[float] = None,
    kl_warmup_pretrain: Optional[int] = None,
    kl_end_weight_pretrain: Optional[float] = None,
    kl_cooldown_pretrain: Optional[int] = None,
    reg_scatter_weight: Optional[float] = None,
    temporal_cohesion_weight: Optional[float] = None,
    reg_scatter_beta: Optional[float] = None,
    repel_weight: Optional[float] = None,
    repel_length_scale: Optional[float] = None,
    # TF-style cluster term
    main_clustering_loss: Optional[float] = None,
    nonempty_weight: Optional[float] = None,
    nonempty_floor_percent: Optional[float] = None,
    nonempty_p: Optional[float] = None,
    # Distillation weighting (VaDE)
    distill_conf_weight: Optional[bool] = None,
    distill_conf_thresh: Optional[float] = None,
    distill_sharpen_T: Optional[float] = None,
    # Views for teacher
    include_edges_view: Optional[bool] = None,
    include_nodes_view: Optional[bool] = None,
    pca_nodes_dim: Optional[int] = None,
    pca_edges_dim: Optional[int] = None,
    include_angles_view: Optional[bool] = None,
    pca_angles_dim: Optional[int] = None,
    reinit_gmm_on_refresh: Optional[bool] = None,
    # Teacher type ("turtle" or "regression", None: "regression" for the contrastive model) and regression settings
    teacher_mode: Optional[str] = None,
    lambda_regression: Optional[float] = None,
    angle_segments: Optional[int] = None,
    regression_target_frames: Optional[int] = None,  # centre frames of the regression targets (None: see TurtleTeacherCfg)
    include_kinematics_view: Optional[bool] = None,  # needs get_graph_dataset(..., include_kinematics=True)
    include_occlusion_view: Optional[bool] = None,  # per-part missingness fraction (needs include_imputation_mask=True)
    kinematics_segments_per_second: Optional[float] = None,
    include_social_view: Optional[bool] = None,  # regression target from the social context nodes (per-animal data)
    social_target_shift: Optional[int] = None,  # frames the social target lies ahead of the window, see TurtleTeacherCfg
    social_near_weight: Optional[float] = None,  # weight of windows with a partner near in the social view
    sort_social_partners: Optional[bool] = None,  # social view: partners by proximity (default), False: by animal id
    regression_bottleneck_dim: Optional[int] = None,  # views predicted through a code of this width, see TurtleTeacherCfg
    regression_future_shifts: Optional[Tuple[int, ...]] = None,  # views of later windows as extra targets (frames)
    shifted_target_missing: Optional[str] = None,  # "own" / "skip": shifted targets without a later window, see TurtleTeacherCfg
    regression_clean_median: Optional[int] = None,  # cleaner targets: running median (frames), see TurtleTeacherCfg
    regression_clean_smooth: Optional[int] = None,  # cleaner targets: Savitzky-Golay (frames), see TurtleTeacherCfg
    regression_clean_clip: Optional[float] = None,  # cleaner targets: quantile clipping, see TurtleTeacherCfg
    social_dim: Optional[int] = None,  # size of the social part of the embedding (per-animal data), see ContrastiveCfg
    slow_dim: Optional[int] = None,  # slow whole-body pathway (0: off), see ContrastiveCfg / ContrastivePT
    slow_stride: Optional[int] = None,  # frames per bin of the slow pathway, see ContrastiveCfg
    nodes_view_parts: Optional[Tuple[str, ...]] = None,  # regression nodes view: ("positions", "speeds") or a subset
    regression_view_weights: Optional[Dict[str, float]] = None,  # e.g. {"kinematics": 0.5}, missing views weigh 1
    # Diagnostics
    diag_max_batches: Optional[int] = None,
    # Model type
    model_name: Optional[str] = None,  # "VaDE" (default), "VQVAE", "Contrastive"
    # Distill head (for VQVAE/Contrastive)
    generic_lambda_distill: Optional[float] = None,
    generic_distill_sharpen_T: Optional[float] = None,
    generic_distill_conf_weight: Optional[bool] = None,
    generic_distill_conf_thresh: Optional[float] = None,
    generic_distill_warmup_epochs: Optional[int] = None,
    distill_class_reweight_beta: Optional[float] = None,
    distill_class_reweight_cap: Optional[float] = None,
    # Contrastive opts
    elimination_topk: Optional[float] = None,
    temperature: Optional[float] = None,
    temperature_end: Optional[float] = None,
    temperature_schedule: Optional[str] = None,
    temperature_cycle_epochs: Optional[int] = None,
    contrastive_similarity_function: Optional[str] = None,
    contrastive_loss_function: Optional[str] = None,
    beta: Optional[float] = None,
    tau: Optional[float] = None,
    # info nce
    sim_threshold: Optional[float] = None,
    # vicereg
    vicreg_lambda_inv: Optional[float] = None,
    vicreg_lambda_var: Optional[float] = None,
    vicreg_lambda_cov: Optional[float] = None,
    vicreg_gamma: Optional[float] = None,
    vicreg_eps: Optional[float] = None,
    # Shared bottleneck / lagged-window SSL (vamp2 / softclt / lejepa), see ContrastiveCfg
    loss_space: Optional[str] = None,
    temporal_lag_frames: Optional[int] = None,
    vamp2_eps: Optional[float] = None,
    softclt_topk: Optional[int] = None,
    softclt_inst_alpha: Optional[float] = None,
    softclt_temp_weight: Optional[float] = None,
    lejepa_lambda: Optional[float] = None,
    lejepa_slices: Optional[int] = None,
    lejepa_knots: Optional[int] = None,
    lejepa_t_max: Optional[float] = None,
    # Contrastive augmentations
    contrastive_window: Optional[int] = None,
    aug_min_shift: Optional[int] = None,
    aug_max_shift: Optional[int] = None,
    aug_p_shift: Optional[float] = None,
    aug_neg_min_shift: Optional[int] = None,
    aug_neg_max_shift: Optional[int] = None,
    shift_view_mode: Optional[str] = None,
    soft_temporal_tau: Optional[float] = None,
    # Negative augmentations (shift_view_mode="neg_aug"), see ContrastiveCfg
    neg_aug_weight: Optional[float] = None,
    neg_aug_shift_fraction: Optional[float] = None,
    neg_aug_shift_floor: Optional[float] = None,
    neg_aug_shift_start: Optional[float] = None,
    neg_aug_decay: Optional[Tuple[float, float]] = None,
    neg_aug_types: Optional[Tuple[str, ...]] = None,
    neg_aug_offset: Optional[Tuple[int, int]] = None,
    neg_aug_rotation: Optional[Tuple[float, float]] = None,
    neg_aug_block_len: Optional[Tuple[int, int]] = None,
    # Prototype loss (PCL), see ContrastiveCfg
    proto_weight: Optional[float] = None,
    proto_space: Optional[str] = None,
    predictive_weight: Optional[float] = None,  # predictive loss (CPC-style), see ContrastiveCfg
    contrastive_weight: Optional[float] = None,  # weight of the contrastive loss itself (0: predictive loss only)
    proto_clusters: Optional[Tuple[int, ...]] = None,
    proto_warmup_epochs: Optional[int] = None,
    aug_max_rot: Optional[int] = None,
    aug_n_rot: Optional[int] = None,
    aug_p_rot: Optional[float] = None,
    aug_max_interp: Optional[int] = None,
    aug_min_interp: Optional[int] = None,
    aug_p_interp: Optional[float] = None,
    aug_noise_sigma: Optional[float] = None,
    aug_p_noise: Optional[float] = None,
    aug_node_drop_min: Optional[int] = None,
    aug_node_drop_max: Optional[int] = None,
    aug_p_node_drop: Optional[float] = None,
    aug_p_mask_drop: Optional[float] = None,
    use_imputation_mask_input: Optional[bool] = None,
    zero_mask_imputed: Optional[bool] = None,
    # Pose-tracking errors as augmentations (gaps, jitter, spikes), see ContrastiveCfg
    aug_p_gap: Optional[float] = None,
    aug_gap_min: Optional[int] = None,
    aug_gap_max: Optional[int] = None,
    aug_p_jitter: Optional[float] = None,
    aug_jitter_sigma: Optional[float] = None,
    aug_p_spike: Optional[float] = None,
    aug_spike_size: Optional[Tuple[float, float]] = None,
    # Dataset management
    device: str = None,
    h5_dataset_folder: Optional[str] = None,
    bootstrap_training: Optional[bool]=False,
    bootstrap_block_len: int = 250,
    use_ddp: bool = False,
    # Random seed
    random_seed: Optional[int] = None,

) -> Tuple[nn.Module, nn.Module, Optional[nn.Module]]:
    
    # Arguments left as None take the defaults of the config dataclasses (CommonFitCfg, TurtleTeacherCfg,
    # VaDECfg, ContrastiveCfg), so defaults are defined in one place only.
    def _lower(v):
        return None if v is None else str(v).lower()

    model_name = _lower(model_name)
    encoder_type = _lower(encoder_type)
    kl_annealing_mode = _lower(kl_annealing_mode)
    kl_annealing_mode_pretrain = _lower(kl_annealing_mode_pretrain)
    contrastive_similarity_function = _lower(contrastive_similarity_function)
    contrastive_loss_function = _lower(contrastive_loss_function)

    # Create configs for different models to avoid gigantic function signaturs
    common_cfg = _make_cfg(
        CommonFitCfg,
        model_name=model_name,
        encoder_type=encoder_type,
        batch_size=batch_size,
        latent_dim=latent_dim,
        epochs=epochs,
        n_components=n_clusters,
        learning_rate=learning_rate,
        lr_warmup_start_factor=lr_warmup_start_factor,
        lr_warmup_end_factor=lr_warmup_end_factor,
        lr_warmup_epochs = lr_warmup_epochs,
        output_path=output_path,
        data_path=data_path,
        log_history=log_history,
        pretrained=pretrained,
        save_weights=save_weights,
        run=run,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        use_amp=use_amp,
        interaction_regularization=interaction_regularization,
        kmeans_loss=kmeans_loss,
        vq_beta=vq_beta,
        vq_warmup_epochs=vq_warmup_epochs,
        vq_ema_decay=vq_ema_decay,
        vq_restart_below=vq_restart_below,
        diag_max_batches=diag_max_batches,
        seed=random_seed,
        tcn_conv_filters = tcn_conv_filters,
        tcn_kernel_size = tcn_kernel_size,
        tcn_conv_stacks = tcn_conv_stacks,
        tcn_conv_dilations = tcn_conv_dilations, 
        input_layout=input_layout,
        in_memory=in_memory,
    )

    teacher_cfg = _make_cfg(
        TurtleTeacherCfg,
        use_turtle_teacher=use_turtle_teacher,
        teacher_gamma=teacher_gamma,
        teacher_outer_steps=teacher_outer_steps,
        teacher_inner_steps=teacher_inner_steps,
        teacher_normalize_feats=teacher_normalize_feats,
        teacher_head_temp=teacher_head_temp,
        teacher_task_temp=teacher_task_temp,
        teacher_alpha_sample_entropy=teacher_alpha_sample_entropy,

        lambda_distill=lambda_distill,
        lambda_decay_start=lambda_decay_start,
        lambda_end_weight=lambda_end_weight,
        lambda_cooldown=lambda_cooldown,
        distill_sharpen_T=distill_sharpen_T,
        distill_conf_weight=distill_conf_weight,
        distill_conf_thresh=distill_conf_thresh,

        generic_lambda_distill=generic_lambda_distill,
        generic_distill_sharpen_T=generic_distill_sharpen_T,
        generic_distill_conf_weight=generic_distill_conf_weight,
        generic_distill_conf_thresh=generic_distill_conf_thresh,
        generic_distill_warmup_epochs=generic_distill_warmup_epochs,
        distill_class_reweight_beta=distill_class_reweight_beta,
        distill_class_reweight_cap=distill_class_reweight_cap,

        include_edges_view=include_edges_view,
        include_nodes_view=include_nodes_view,
        include_angles_view=include_angles_view,
        pca_nodes_dim=pca_nodes_dim,
        pca_edges_dim=pca_edges_dim,
        pca_angles_dim=pca_angles_dim,

        # False -> never refresh (same as the config default None)
        teacher_refresh_every=(None if teacher_refresh_every is False else teacher_refresh_every),
        teacher_freeze_at=teacher_freeze_at,
        reinit_gmm_on_refresh=reinit_gmm_on_refresh,
        teacher_batch_size=teacher_batch_size,
        teacher_mode=_lower(teacher_mode),
        lambda_regression=lambda_regression,
        angle_segments=angle_segments,
        regression_target_frames=regression_target_frames,
        include_kinematics_view=include_kinematics_view,
        include_occlusion_view=include_occlusion_view,
        include_social_view=include_social_view,
        social_target_shift=social_target_shift,
        social_near_weight=social_near_weight,
        sort_social_partners=sort_social_partners,
        regression_bottleneck_dim=regression_bottleneck_dim,
        regression_future_shifts=None if regression_future_shifts is None else tuple(int(s) for s in regression_future_shifts),
        shifted_target_missing=_lower(shifted_target_missing),
        regression_clean_median=regression_clean_median,
        regression_clean_smooth=regression_clean_smooth,
        regression_clean_clip=regression_clean_clip,
        kinematics_segments_per_second=kinematics_segments_per_second,
        nodes_view_parts=None if nodes_view_parts is None else tuple(nodes_view_parts),
        regression_view_weights=regression_view_weights,
    )
    if teacher_freeze_at is False:  # None means "use the default", so False disables freezing
        teacher_cfg.teacher_freeze_at = None
    if common_cfg.model_name == "contrastive" and use_turtle_teacher is None and not (
        not continue_training and common_cfg.pretrained and os.path.exists(common_cfg.pretrained)
    ):
        # Default contrastive recipe (bn48_softclt_w2 + equal 1:1:1:1 regression views):
        # multi-view regression teacher in a 48-D shared bottleneck with Target-Guided SoftCLT.
        teacher_cfg.use_turtle_teacher = True
    if teacher_cfg.teacher_mode is None:  # cluster assignments (TURTLE) conflict with the contrastive loss
        teacher_cfg.teacher_mode = "regression" if common_cfg.model_name == "contrastive" else "turtle"

    vade_cfg = _make_cfg(
        VaDECfg,
        reg_cat_clusters=reg_cat_clusters,
        recluster=recluster,
        freeze_gmm_epochs=freeze_gmm_epochs,
        freeze_decoder_epochs=freeze_decoder_epochs,
        gmm_learning_rate=gmm_learning_rate,
        learning_rate_pretrain=learning_rate_pretrain,
        prior_loss_weight=prior_loss_weight,
        pretrain_epochs=pretrain_epochs,

        reg_scatter_weight=reg_scatter_weight,
        temporal_cohesion_weight=temporal_cohesion_weight,
        reg_scatter_beta=reg_scatter_beta,
        repel_weight=repel_weight,
        repel_length_scale=repel_length_scale,

        tf_cluster_weight=main_clustering_loss,
        nonempty_weight=nonempty_weight,
        nonempty_floor_percent=nonempty_floor_percent,
        nonempty_p=nonempty_p,

        kmeans_loss_pretrain = kmeans_loss_pretrain,
        repel_weight_pretrain = repel_weight_pretrain,
        repel_length_scale_pretrain = repel_length_scale_pretrain,
        nonempty_weight_pretrain = nonempty_weight_pretrain,
        nonempty_p_pretrain = nonempty_p_pretrain,
        nonempty_floor_percent_pretrain = nonempty_floor_percent_pretrain,

        kl_annealing_mode=kl_annealing_mode,
        kl_max_weight=kl_max_weight,
        kl_warmup=kl_warmup,
        kl_end_weight=kl_end_weight,
        kl_cooldown=kl_cooldown,

        kl_annealing_mode_pretrain=kl_annealing_mode_pretrain,
        kl_max_weight_pretrain=kl_max_weight_pretrain,
        kl_warmup_pretrain=kl_warmup_pretrain,
        kl_end_weight_pretrain=kl_end_weight_pretrain,
        kl_cooldown_pretrain=kl_cooldown_pretrain,
    )

    contrastive_cfg = _make_cfg(
        ContrastiveCfg,
        temperature=temperature,
        temperature_end=temperature_end,
        temperature_schedule=_lower(temperature_schedule),
        temperature_cycle_epochs=temperature_cycle_epochs,
        contrastive_similarity_function=contrastive_similarity_function,
        contrastive_loss_function=contrastive_loss_function,
        beta=beta,
        tau=tau,
        elimination_topk=elimination_topk,
        contrastive_window=contrastive_window,
        aug_min_shift=aug_min_shift,
        aug_max_shift=aug_max_shift,
        aug_p_shift=aug_p_shift,
        aug_neg_min_shift=aug_neg_min_shift,
        aug_neg_max_shift=aug_neg_max_shift,
        shift_view_mode=_lower(shift_view_mode),
        soft_temporal_tau=soft_temporal_tau,
        neg_aug_weight=neg_aug_weight,
        neg_aug_shift_fraction=neg_aug_shift_fraction,
        neg_aug_shift_floor=neg_aug_shift_floor,
        neg_aug_shift_start=neg_aug_shift_start,
        neg_aug_decay=None if neg_aug_decay is None else tuple(neg_aug_decay),
        neg_aug_types=(None if neg_aug_types is None else tuple(
            str(t).lower() for t in ([neg_aug_types] if isinstance(neg_aug_types, str) else neg_aug_types))),
        neg_aug_offset=neg_aug_offset,
        neg_aug_rotation=neg_aug_rotation,
        neg_aug_block_len=neg_aug_block_len,
        proto_weight=proto_weight,
        proto_space=_lower(proto_space),
        predictive_weight=predictive_weight,
        social_dim=social_dim,
        slow_dim=slow_dim,
        slow_stride=slow_stride,
        contrastive_weight=contrastive_weight,
        proto_clusters=proto_clusters,
        proto_warmup_epochs=proto_warmup_epochs,
        aug_noise_sigma=aug_noise_sigma,
        aug_p_noise=aug_p_noise,
        aug_min_interp=aug_min_interp,
        aug_max_interp=aug_max_interp,
        aug_p_interp=aug_p_interp,
        aug_max_rot=aug_max_rot,
        aug_n_rot=aug_n_rot,
        aug_p_rot=aug_p_rot,
        aug_node_drop_min = aug_node_drop_min,
        aug_node_drop_max = aug_node_drop_max,
        aug_p_node_drop = aug_p_node_drop,
        aug_p_mask_drop = aug_p_mask_drop,
        use_imputation_mask_input=use_imputation_mask_input,
        zero_mask_imputed=zero_mask_imputed,
        aug_p_gap=aug_p_gap,
        aug_gap_min=aug_gap_min,
        aug_gap_max=aug_gap_max,
        aug_p_jitter=aug_p_jitter,
        aug_jitter_sigma=aug_jitter_sigma,
        aug_p_spike=aug_p_spike,
        aug_spike_size=None if aug_spike_size is None else tuple(float(v) for v in aug_spike_size),
        # info nce
        sim_threshold = sim_threshold,
        # vicereg
        vicreg_lambda_inv = vicreg_lambda_inv,
        vicreg_lambda_var = vicreg_lambda_var,
        vicreg_lambda_cov = vicreg_lambda_cov,
        vicreg_gamma = vicreg_gamma,
        vicreg_eps = vicreg_eps,
        # Shared bottleneck / lagged-window SSL
        loss_space = _lower(loss_space),
        temporal_lag_frames = temporal_lag_frames,
        vamp2_eps = vamp2_eps,
        softclt_topk = softclt_topk,
        softclt_inst_alpha = softclt_inst_alpha,
        softclt_temp_weight = softclt_temp_weight,
        lejepa_lambda = lejepa_lambda,
        lejepa_slices = lejepa_slices,
        lejepa_knots = lejepa_knots,
        lejepa_t_max = lejepa_t_max,
    )

    # Finalized contrastive defaults when the caller leaves them unspecified (None):
    # edges + angles + kinematics (when present in meta_info) + social at equal 1:1:1:1 weights
    # (regression_view_weights=None), 48-D shared bottleneck, Target-Guided SoftCLT (w=2.0, tau=0.2, 0.5 s lag).
    # Explicit caller arguments (e.g. contrastive_loss_function="nce" or use_turtle_teacher=False) are untouched.
    if common_cfg.model_name == "contrastive" and teacher_cfg.use_turtle_teacher and teacher_cfg.teacher_mode == "regression":
        if include_edges_view is None:
            teacher_cfg.include_edges_view = True
        if include_angles_view is None:
            teacher_cfg.include_angles_view = bool(meta_info and meta_info.get("angle_columns"))
        if include_kinematics_view is None:
            teacher_cfg.include_kinematics_view = bool(meta_info and meta_info.get("kinematics_columns"))
        if include_nodes_view is None:
            teacher_cfg.include_nodes_view = not (
                teacher_cfg.include_edges_view or teacher_cfg.include_angles_view or teacher_cfg.include_kinematics_view
            )
        if contrastive_loss_function is None:
            contrastive_cfg.contrastive_loss_function = "softclt"
        if str(contrastive_cfg.contrastive_loss_function).lower() == "softclt":
            if regression_bottleneck_dim is None and loss_space is None:
                teacher_cfg.regression_bottleneck_dim = 48
                contrastive_cfg.loss_space = "bottleneck"
            if contrastive_weight is None:
                contrastive_cfg.contrastive_weight = 2.0
            if temperature is None:
                contrastive_cfg.temperature = 0.2
            if temporal_lag_frames is None and meta_info and meta_info.get("frame_rate"):
                contrastive_cfg.temporal_lag_frames = max(1, int(round(0.5 * float(meta_info["frame_rate"]))))

    # Verify inputs on the resolved configs
    continue_training = _continue_mode(continue_training)
    if continue_training and (pretrained is None or not os.path.exists(pretrained)):
        raise ValueError(f"continue_training=\"{continue_training}\" needs an existing checkpoint as \"pretrained\", "
                         f"got {pretrained!r}.")
    if continue_training == "resume":  # the configs come from the checkpoint, only the data is checked
        deepof.clustering.model_utils_new.check_model_inputs(
            preprocessed_object=preprocessed_object, adjacency_matrix=adjacency_matrix, meta_info=meta_info,
        )
    else:
        required_inputs = {
            "encoder_type": encoder_type,
            "batch_size": batch_size,
            "latent_dim": latent_dim,
            "epochs": epochs,
            "output_path": output_path,
        }
        if continue_training == "distill":  # the architecture comes from the checkpoint
            del required_inputs["encoder_type"], required_inputs["latent_dim"]
        deepof.clustering.model_utils_new.check_model_inputs(
            preprocessed_object=preprocessed_object,
            adjacency_matrix=adjacency_matrix,
            meta_info=meta_info,
            common_cfg=common_cfg,
            teacher_cfg=teacher_cfg,
            vade_cfg=vade_cfg,
            contrastive_cfg=contrastive_cfg,
            required_inputs=required_inputs,
            continue_training=continue_training,
        )

    return train_deepof_model_base(
        preprocessed_object, 
        adjacency_matrix,
        meta_info,
        common_cfg=common_cfg,
        teacher_cfg=teacher_cfg, 
        vade_cfg=vade_cfg,
        contrastive_cfg=contrastive_cfg,
        h5_dataset_folder=h5_dataset_folder,
        device=device,
        bootstrap_training=bootstrap_training,
        bootstrap_block_len=bootstrap_block_len,
        continue_training=continue_training,
        use_ddp=use_ddp,
    )



def train_deepof_model_base(
    preprocessed_object: Tuple[dict, dict],
    adjacency_matrix: np.ndarray,
    meta_info: dict,
    common_cfg : CommonFitCfg,
    teacher_cfg: TurtleTeacherCfg,
    vade_cfg: VaDECfg,
    contrastive_cfg: ContrastiveCfg,
    h5_dataset_folder: str = None,
    shuffle: bool = True,
    device: str = None,
    bootstrap_training: bool = False,
    bootstrap_block_len: int = 250,
    continue_training: Union[bool, str] = False,
    use_ddp: bool = False,
) -> Tuple[nn.Module, nn.Module, Optional[nn.Module]]:
    """continue_training: False, "distill" or "resume", see train_deepof_model (with "resume", the given configs are
    replaced by the ones stored in the checkpoint)."""

    # Load pretrained model if available + early return
    continue_training = _continue_mode(continue_training)
    model, spec, resume_state = None, None, None
    if common_cfg.pretrained and not continue_training:
        print(f"Loading pretrained weights from {common_cfg.pretrained}")
        model, log_summary, spec, load_report = deepof.clustering.model_utils_new.load_model_from_ckpt(common_cfg.pretrained, device=device)
        return unwrap_dp(model), None, None, log_summary

    # ----------------------------------------------------
    # Check for possible multiprocessing
    # ----------------------------------------------------
    is_ddp, rank, world_size, local_rank = ddp_init_if_needed(use_ddp)
    #print("Is DDP even active?")
    #print(is_ddp)
    #print(rank)
    #print(world_size)
    #print(local_rank)

    # is main process
    is_main = (not is_ddp) or (rank == 0)

    # ----------------------------------------------------
    # Prepare device and data
    # ----------------------------------------------------
    model_name = common_cfg.model_name.lower() # Name defaults to "vade"
    if device is None:
        if torch.cuda.is_available(): # pragma: no cover
            if is_ddp:
                device = torch.device(f"cuda:{local_rank}")
            else:
                device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif isinstance(device, str) and (device == "cpu" or device == "gpu"):
        device = torch.device("cpu" if device == "cpu" else ("cuda" if not is_ddp else f"cuda:{local_rank}"))
    else: # pragma: no cover
        raise ValueError("If a device is given, it needs to be either cpu or gpu!")
    print(f"Using device: {device}")
    if is_ddp: # pragma: no cover
        print(f"DDP enabled: rank={rank}/{world_size}, local_rank={local_rank}")

    # Continue training from a checkpoint ("resume" also replaces the configs by the stored ones)
    if continue_training:
        common_cfg, teacher_cfg, vade_cfg, contrastive_cfg, model, spec, resume_state = _load_continue_checkpoint(
            continue_training, common_cfg, teacher_cfg, vade_cfg, contrastive_cfg, device
        )
        model_name = common_cfg.model_name.lower()

    if "cuda" in device.type: # pragma: no cover
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    torch.manual_seed(common_cfg.seed)
    np.random.seed(common_cfg.seed)

    if h5_dataset_folder is None:
        data_path = os.path.join(common_cfg.output_path, "Datasets")
    else:
        data_path = h5_dataset_folder
    preprocessed_train, preprocessed_val = preprocessed_object
    train_dataset = deepof.clustering.dataset.BatchDictDataset(
        preprocessed_train, data_path, "train_", force_rebuild=False,
        h5_chunk_len=common_cfg.batch_size, supervised_dict=None,
        node_channels=deepof.clustering.dataset.node_channels(meta_info),
        global_shuffle=True,  # batches mix windows of all videos (batch-level losses, BatchNorm statistics)
    )
    val_dataset = deepof.clustering.dataset.BatchDictDataset(
        preprocessed_val, data_path, "val_", force_rebuild=False,
        h5_chunk_len=common_cfg.batch_size, supervised_dict=None,
        node_channels=deepof.clustering.dataset.node_channels(meta_info),
        global_shuffle=True,  # batches mix windows of all videos (batch-level losses, BatchNorm statistics)
    )

    in_memory = _training_in_memory(common_cfg.in_memory, train_dataset, common_cfg.num_workers)
    train_loader = train_dataset.make_loader(
        batch_size=common_cfg.batch_size, shuffle=shuffle, num_workers=common_cfg.num_workers, drop_last=False,
        iterable_for_h5=True, pin_memory=(device.type == 'cuda'), prefetch_factor=common_cfg.prefetch_factor,
        persistent_workers=(common_cfg.num_workers > 0), block_shuffle=shuffle, permute_within_block=False, seed=common_cfg.seed,  
        ddp_shard=True, bootstrap_training=bootstrap_training, bootstrap_block_len=bootstrap_block_len,
        in_memory=in_memory,
    )
    val_loader = val_dataset.make_loader(
        batch_size=common_cfg.batch_size, shuffle=False, num_workers=common_cfg.num_workers, drop_last=False,
        iterable_for_h5=True, pin_memory=(device.type == 'cuda'), prefetch_factor=common_cfg.prefetch_factor,
        persistent_workers=(common_cfg.num_workers > 0), block_shuffle=False, permute_within_block=False, ddp_shard=False,
        bootstrap_training=False,
    )
    if spec is not None and (
        tuple(spec["x_shape"]) != tuple(train_dataset.x_shape) or tuple(spec["a_shape"]) != tuple(train_dataset.a_shape)
        or not np.array_equal(np.asarray(spec["adjacency_matrix"]), np.asarray(adjacency_matrix, dtype="float32"))
    ):
        raise ValueError(
            f"The given data does not fit the checkpoint {common_cfg.pretrained}: windows {tuple(train_dataset.x_shape)} / "
            f"{tuple(train_dataset.a_shape)} vs. {tuple(spec['x_shape'])} / {tuple(spec['a_shape'])} (nodes / edges), "
            f"or a different adjacency matrix."
        )

    writer = None
    if common_cfg.log_history and is_main:
        log_dir = os.path.join(common_cfg.output_path, "logs", f"{model_name}_run_{common_cfg.run}")
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logs -> {log_dir}")


    # ----------------------------------------------------
    # Branch 1: VQVAE
    # ----------------------------------------------------
    if model_name == "vqvae":
        return fit_VQVAE(
            train_loader,
            val_loader,
            preprocessed_train,
            adjacency_matrix,
            common_cfg,
            teacher_cfg,
            writer,
            device,
            model=model,
            resume_state=resume_state,
        )

    # ----------------------------------------------------
    # Branch 2: Contrastive
    # ----------------------------------------------------
    elif model_name == "contrastive":
        return fit_contrastive(
            train_loader,
            val_loader,
            preprocessed_train,
            adjacency_matrix,
            meta_info,
            common_cfg,
            teacher_cfg,
            contrastive_cfg,
            writer,
            device,
            model=model,
            resume_state=resume_state,
        )

    # ----------------------------------------------------
    # Branch 3: VaDE
    # ----------------------------------------------------
    elif model_name == "vade":
        return fit_VADE(
            train_loader,
            val_loader,
            preprocessed_train,
            adjacency_matrix,
            common_cfg,
            teacher_cfg,
            vade_cfg,
            writer,
            device,
        )
    else: # pragma: no cover
        raise ValueError(f"Unsupported model: {model_name}")


@torch.no_grad()
def _init_codebook_kmeans(
    model: nn.Module, dataset, device: torch.device, seed: int = 0, n_samples: int = 100000, batch_size: int = 4096,
) -> None:
    """Sets the VQ codebook to k-means++ centroids of the encoder outputs of the first n_samples training windows (a
    random sample across videos in the globally shuffled data) and the soft-count variance to their mean squared
    distance per dimension. All DDP ranks take the result of rank 0."""
    base = unwrap_dp(model)
    vq = base.vq_layer
    if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
        dataset = getattr(dataset, "base_dataset", dataset)  # a loader's dataset is the iterable wrapper
        loader = dataset.make_loader(  # under DDP the shard of rank 0, also a random sample
            batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0, iterable_for_h5=True,
            pin_memory=False, block_shuffle=False, permute_within_block=False, prefetch_factor=0,
        )
        was_training = base.training
        base.eval()
        zs, n = [], 0
        for batch in loader:
            zs.append(base.encoder(batch[0].to(device), batch[1].to(device)).float())
            n += zs[-1].shape[0]
            if n >= n_samples:
                break
        base.train(was_training)
        z = torch.cat(zs)[:n_samples]
        centroids, assignments = _kmeans(z, vq.n_components, generator=torch.Generator().manual_seed(int(seed)),
                                         spherical=False)
        usage = torch.bincount(assignments, minlength=vq.n_components).float() / len(assignments)
        vq.init_from_centroids(centroids, float((z - centroids[assignments]).pow(2).sum(dim=1).mean()) / z.shape[1],
                               usage=usage)
        print(f"Codebook set to k-means centroids of {len(z)} encoder outputs (smallest code: {usage.min():.1%}, "
              f"largest: {usage.max():.1%} of the windows)")
    if dist.is_available() and dist.is_initialized():  # pragma: no cover (DDP, not run in CI)
        for t in (vq.codebook.data, vq.code_variance, vq.ema_count, vq.ema_sum):
            dist.broadcast(t, src=0)


def fit_VQVAE(
    train_loader: DataLoader,
    val_loader: DataLoader,
    preprocessed_train: dict,
    adjacency_matrix: np.ndarray,
    common_cfg : CommonFitCfg,
    teacher_cfg: TurtleTeacherCfg,
    writer: SummaryWriter,
    device: torch.device = torch.device("cpu"),
    trial: optuna.Trial = None,
    model: VQVAEPT = None,
    resume_state: Optional[dict] = None,
):

    tuning_mode=False
    if trial is not None:  # pragma: no cover (optuna tuning, no caller passes trial)
        tuning_mode=True

    # Some setup
    data_path = os.path.join(common_cfg.output_path, "Datasets")
    n_batches_per_epoch = len(train_loader)

    model_name = "vqvae"
    rebuild_spec={
        "deepof_version": DEEPOF_VERSION,
        "model_name": model_name,
        "batch_size": common_cfg.batch_size,  # reused as inference batch size
        "x_shape": train_loader.dataset.x_shape,
        "a_shape": train_loader.dataset.a_shape,
        "adjacency_matrix": adjacency_matrix.astype("float32"),
        "latent_dim": common_cfg.latent_dim,
        "n_components": common_cfg.n_components,
        "encoder_type": common_cfg.encoder_type,
        "use_gnn": True,
        "interaction_regularization": common_cfg.interaction_regularization,
        "tcn_conv_filters": common_cfg.tcn_conv_filters,
        "tcn_kernel_size": common_cfg.tcn_kernel_size,
        "tcn_conv_stacks": common_cfg.tcn_conv_stacks,
        "tcn_conv_dilations": common_cfg.tcn_conv_dilations, 
    }
    
    # Create model (a new model gets the autoencoder warm-up and the k-means codebook)
    new_model = model is None
    if new_model:
        model = VQVAEPT(
            input_shape=train_loader.dataset.x_shape,
            edge_feature_shape=train_loader.dataset.a_shape,
            adjacency_matrix=adjacency_matrix,
            latent_dim=common_cfg.latent_dim,
            n_components=common_cfg.n_components,
            encoder_type=common_cfg.encoder_type,
            use_gnn=True,
            interaction_regularization=common_cfg.interaction_regularization,
            kmeans_loss=common_cfg.kmeans_loss,
            beta=common_cfg.vq_beta,
            ema_decay=common_cfg.vq_ema_decay,
            tcn_conv_filters=common_cfg.tcn_conv_filters,
            tcn_kernel_size=common_cfg.tcn_kernel_size,
            tcn_conv_stacks=common_cfg.tcn_conv_stacks,
            tcn_conv_dilations=common_cfg.tcn_conv_dilations,
            input_layout=common_cfg.input_layout,
        ).to(device, non_blocking=True)
    else:  # continue_training: the loaded model takes the loss weights of the current config
        model.to(device)
        model.vq_layer.kmeans = common_cfg.kmeans_loss
        model.vq_layer.beta = common_cfg.vq_beta
        model.vq_layer.ema_decay = common_cfg.vq_ema_decay
        model.vq_layer.sync_ema()  # EMA sums of the loaded codebook (checkpoints without them load the defaults)
    _build_lazy_parameters(model, train_loader.dataset.x_shape, train_loader.dataset.a_shape, device)  # before DDP
    rebuild_spec["input_layout"] = unwrap_dp(model).input_layout  # a continued model keeps its own
    # DDP wrap (preferred)
    is_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (not is_ddp) or (rank == 0)

    if is_ddp:  # pragma: no cover (DDP, not run in CI)
        if rank == 0:
            print(f"Using DDP: world_size={dist.get_world_size()}, local_rank={local_rank}")
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            # find_unused_parameters=True,  # only enable if you get “unused parameter” errors
        )

    # Create teacher (resume: the targets of the interrupted training)
    teacher_cfg.include_latent_view=False
    if resume_state is not None:
        tau_star = resume_state["tau_star"]
    else:
        teacher, tau_star, teacher_views = deepof.clustering.teacher_model.maybe_build_turtle_teacher(
            teacher_cfg=teacher_cfg,
            common_cfg=common_cfg,
            train_dataset=train_loader.dataset,
            preprocessed_train=preprocessed_train,
            data_path=data_path,
            device=device,
            latent_view=None,
        )
    if tau_star is not None:
        tau_star = tau_star.to(device)

    # Set distillation weights
    apply_distill = (tau_star is not None)
    lambda_scheduler = None
    if apply_distill:
        lambda_scheduler = Dynamic_weight_manager(
            n_batches_per_epoch,
            mode="tf_sigmoid",
            warmup_epochs=0,
            at_max_epochs=teacher_cfg.lambda_decay_start,
            max_weight=teacher_cfg.generic_lambda_distill,
            cooldown_epochs=teacher_cfg.lambda_cooldown,
            end_weight=teacher_cfg.lambda_end_weight,
        )


    distill_head = DiscriminativeHead(common_cfg.latent_dim, common_cfg.n_components).to(device)
    if is_ddp:  # pragma: no cover (DDP, not run in CI)
        distill_head = DDP(distill_head, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
    optimizer = build_optimizer_generic(model, distill_head, base_lr=common_cfg.learning_rate, weight_decay=1e-4)
    scaler = GradScaler(enabled=(device.type == "cuda" and common_cfg.use_amp))

    # Set up best-val and best-score saving
    _, best_path_val, best_path_score, _ = ckpt_paths("vqvae", common_cfg=common_cfg)
    best_path_val += ".pth"  # the prefix of the contrastive best_model_val_<epoch>.pth
    best_val = float("inf")
    best_score = -float("inf")
    best_score_val = float("inf")
    score_value = float("nan")
    score_start_epoch = max(3, math.ceil(0.1 * common_cfg.epochs))
    score_tol = 0.01
    log_summary=init_log_summary(model_name)

    # Resume an interrupted training (continue_training="resume")
    last_path = last_ckpt_path(model_name, common_cfg)
    heads = {"distill_head": distill_head}
    start_epoch = 0
    if resume_state is not None:
        log_summary = resume_state.get("log_summary") or log_summary
        start_epoch, best = _restore_training_state(
            resume_state, optimizer, None, scaler, heads, lambda_scheduler, train_loader
        )
        best_val, best_score, best_score_val = best["best_val"], best["best_score"], best["best_score_val"]

    # Autoencoder warm-up (bypass decoder only), then the codebook is set to k-means centroids of the encoder outputs;
    # checkpoints are only taken after the warm-up. A resumed training repeats the initialisation only if it stopped
    # during the warm-up
    warmup_epochs = (min(common_cfg.vq_warmup_epochs, common_cfg.epochs - 1)
                     if (new_model or resume_state is not None) else 0)
    init_codebook = new_model or (resume_state is not None and start_epoch <= warmup_epochs)

    print(f"\n--- Training VQVAE for {common_cfg.epochs} epochs ---")
    for epoch in range(start_epoch, common_cfg.epochs):
        if init_codebook and epoch == warmup_epochs:
            _init_codebook_kmeans(model, train_loader.dataset, device, seed=common_cfg.seed or 0)
        # Dead-code restarts (EMA codebook) after the warm-up, during the first half of the training, so that the codes
        # settle before the end
        vq_layer = unwrap_dp(model).vq_layer
        vq_layer.restart_below = (common_cfg.vq_restart_below if vq_layer.ema_decay > 0
                                  and warmup_epochs <= epoch < common_cfg.epochs // 2 else 0.0)

        # Summarize some variables into namespace
        ctx = SimpleNamespace(
            tau_star=tau_star,
            distill_head=distill_head,
            lambda_scheduler=lambda_scheduler,
            distill_sharpen_T=teacher_cfg.generic_distill_sharpen_T,
            distill_conf_weight=teacher_cfg.generic_distill_conf_weight,
            distill_conf_thresh=teacher_cfg.generic_distill_conf_thresh,
            apply_distill=apply_distill,
            vq_warmup=epoch < warmup_epochs,
        )

        # Train and validate
        train_logs, _, lam = train_one_epoch_indexed(
            model=model, model_name=model_name, dataloader=train_loader, optimizer=optimizer, step_fn=step_vqvae_distill,
            device=device, epoch=epoch, num_epochs=common_cfg.epochs, scaler=scaler, use_amp=common_cfg.use_amp,
            grad_clip_value=0.75, ctx=ctx, show_progress=True, leave=False,
        )
        val_logs = validate_one_epoch_indexed(
            model=model, dataloader=val_loader, step_fn=step_vqvae_distill,
            device=device, epoch=epoch, num_epochs=common_cfg.epochs,
            ctx=SimpleNamespace(apply_distill=False), show_progress=True,
        )
        v_total = float(val_logs.get("total_loss", float("inf")))
        if vq_layer.n_restarts and is_main:
            print(f"  {vq_layer.n_restarts} code(s) restarted (usage share below {vq_layer.restart_below})")
        vq_layer.n_restarts = 0

        # Confidence and balance of the codebook assignments (the readout), balance relative to the teacher if any
        diag = compute_diagnostics(
            model=model,
            dataloader=val_loader,
            q_fn=get_q_vqvae,
            device=device,
            n_components=common_cfg.n_components,
            tau_star=tau_star,
            distill_sharpen_T=teacher_cfg.generic_distill_sharpen_T,
            distill_conf_weight=teacher_cfg.generic_distill_conf_weight,
            distill_conf_thresh=teacher_cfg.generic_distill_conf_thresh,
            max_batches=common_cfg.diag_max_batches,
        )
        val_logs.update(diag)
        score_value = float(val_logs["alignment_score"])

        # Print training progress            
        log_summary = print_losses(model_name="vqvae", log_summary=log_summary, epoch=epoch, n_epochs=common_cfg.epochs, lambda_d=lam, train_logs=train_logs, val_logs=val_logs, is_main=is_main)
        log_epoch_to_tensorboard(writer, train_logs, val_logs, epoch, score_value, lam)

        # Save best model based on total validation loss
        if epoch >= warmup_epochs and v_total < best_val:
            best_val = v_total
            if common_cfg.save_weights and is_main:
                save_model_info(
                    best_path_val,
                    stage="best_val",
                    epoch=epoch,
                    train_steps=(epoch + 1) * len(train_loader),
                    val_total=v_total,
                    score_value=None,
                    common_cfg=common_cfg,
                    teacher_cfg=teacher_cfg,
                    model=unwrap_dp(model),
                    log_summary=log_summary,
                    rebuild_spec=rebuild_spec,
                    save_weights=common_cfg.save_weights,
                )
                print(f"  Saved best VAL model -> {best_path_val} (val: {best_val:.4f})")

        # Save best model based on model balance and certainty score
        improved_score = (
            epoch >= warmup_epochs and math.isfinite(score_value) and
            (
                (score_value > best_score) or
                (abs(score_value - best_score) <= score_tol and v_total < best_score_val)
            )
        )
        # for tuning
        if tuning_mode:  # pragma: no cover (optuna tuning, no caller passes trial)
            max_score = score_value #if score_value>max_score else max_score
            trial.report(max_score, step=epoch)  # or trial.report(score_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at epoch={epoch}, best_score={max_score:.4f}")

        if improved_score and epoch > score_start_epoch: # pragma: no cover
            best_score = score_value
            best_score_val = v_total
            if common_cfg.save_weights and is_main:
                save_model_info(
                    best_path_score,
                    stage="best_score",
                    epoch=epoch,
                    train_steps=(epoch + 1) * len(train_loader),
                    val_total=v_total,
                    score_value=score_value,
                    common_cfg=common_cfg,
                    teacher_cfg=teacher_cfg,
                    model=unwrap_dp(model),
                    log_summary=log_summary,
                    rebuild_spec=rebuild_spec,
                    save_weights=common_cfg.save_weights,
                )
                print(f"  Saved best SCORE model -> {best_path_score} (score: {best_score:.6f})")

        # Most recent state, overwritten every epoch (continue_training="resume" continues from here)
        if common_cfg.save_weights and is_main:
            save_model_info(
                last_path,
                stage="last",
                epoch=epoch,
                train_steps=(epoch + 1) * len(train_loader),
                val_total=v_total,
                common_cfg=common_cfg,
                teacher_cfg=teacher_cfg,
                model=unwrap_dp(model),
                log_summary=log_summary,
                rebuild_spec=rebuild_spec,
                resume_state=_training_state(
                    epoch, {"common_cfg": common_cfg, "teacher_cfg": teacher_cfg, "vade_cfg": None,
                            "contrastive_cfg": None},
                    optimizer, None, scaler, heads, lambda_scheduler,
                    {"best_val": best_val, "best_score": best_score, "best_score_val": best_score_val}, tau_star,
                ),
            )

    # Load states of best val and score models
    unwrap_dp(model).train_batch_size = common_cfg.batch_size  # used as inference batch size
    model_val, model_score = load_best_checkpoints(
        model, best_path_val, best_path_score, device, common_cfg.save_weights
    )

    if writer:
        writer.flush()
        writer.close()

    if tuning_mode:  # pragma: no cover (optuna tuning, no caller passes trial)
        return unwrap_dp(model_val), unwrap_dp(model_score), log_summary, max_score

    return unwrap_dp(model_val), unwrap_dp(model_score), None, log_summary


@torch.no_grad()
def _embed_centre_windows(
    model: nn.Module,
    dataset,
    edge_index: torch.Tensor,
    window_len: int,
    device: torch.device,
    batch_size: int = 4096,
    use_amp: bool = True,
    space: str = "projection",
) -> torch.Tensor:
    """Normalized embeddings (space "projection" or "backbone") of the centre windows (the unaugmented contrastive
    views) of all samples, in dataset order."""
    dataset = getattr(dataset, "base_dataset", dataset)  # a loader's dataset is the iterable wrapper
    loader = dataset.make_loader(
        batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0, iterable_for_h5=True,
        pin_memory=False, block_shuffle=False, permute_within_block=False, prefetch_factor=0, ddp_shard=False,
    )
    base = unwrap_dp(model)
    was_training = base.training
    base.eval()
    z_all = None
    for batch in loader:
        x_full = batch[0].to(device)
        idx = batch[-2].to(device).long()
        a_full = recompute_edges(x_full, edge_index)  # as in training
        starts = torch.full((x_full.shape[0],), (x_full.shape[1] - window_len) // 2, device=device, dtype=torch.long)
        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            z = base(slice_time_per_sample(x_full, starts, window_len), slice_time_per_sample(a_full, starts, window_len),
                     return_backbone=True)[0 if space == "projection" else 1]
        z = F.normalize(z.float(), dim=1)
        if z_all is None:
            z_all = torch.empty((len(dataset), z.shape[1]), device=device)
        z_all[idx] = z
    base.train(was_training)
    return z_all


def _kmeans(
    z: torch.Tensor, k: int, n_iter: int = 20, generator: Optional[torch.Generator] = None, chunk: int = 65536,
    spherical: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """k-means++ with cosine similarity on unit-norm rows (spherical) or with Euclidean distances; empty clusters are
    re-seeded with random samples.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Centroids [k, D] (unit-norm if spherical) and the cluster of every row [N].
    """
    n = z.shape[0]
    if k > n:
        raise ValueError(f"Cannot build {k} clusters from {n} training samples, reduce proto_clusters / n_clusters.")
    # k-means++ seeding: each new centroid is drawn with probability proportional to the squared distance to the closest one
    centroids = z[torch.randint(n, (1,), generator=generator).to(z.device)]
    d2 = (z - centroids[0]).pow(2).sum(dim=1)
    for _ in range(1, k):
        new = z[torch.multinomial(d2.cpu().double().clamp_min(0) + 1e-12, 1, generator=generator).to(z.device)]
        centroids = torch.cat([centroids, new])
        d2 = torch.minimum(d2, (z - new[0]).pow(2).sum(dim=1))
    for it in range(n_iter + 1):
        # Euclidean: argmin |z - c|^2 = argmax 2 z.c - |c|^2
        offset = 0.0 if spherical else centroids.pow(2).sum(dim=1)
        assignments = torch.cat([((1.0 if spherical else 2.0) * z[i:i + chunk] @ centroids.T - offset).argmax(dim=1)
                                 for i in range(0, n, chunk)])
        if it == n_iter:
            break
        sums = torch.zeros_like(centroids).index_add_(0, assignments, z)
        counts = torch.bincount(assignments, minlength=k).to(z.dtype)
        empty = counts == 0
        if empty.any():
            sums[empty] = z[torch.randint(n, (int(empty.sum()),), generator=generator).to(z.device)]
            counts[empty] = 1.0
        centroids = F.normalize(sums, dim=1) if spherical else sums / counts[:, None]
    return centroids, assignments


def _prototype_concentration(
    z: torch.Tensor, centroids: torch.Tensor, assignments: torch.Tensor, temperature: float,
) -> torch.Tensor:
    """Temperature per prototype as in PCL: mean distance of the members / log(members + 10), clipped to the 10th-90th
    percentile and scaled to a mean of temperature. Loose clusters get a higher temperature (weaker pull)."""
    k = centroids.shape[0]
    counts = torch.bincount(assignments, minlength=k).float()
    dist = (z - centroids[assignments]).norm(dim=1)
    phi = torch.zeros(k, device=z.device).index_add_(0, assignments, dist) / counts.clamp_min(1) / torch.log(counts + 10)
    if (counts > 1).any():
        phi[counts <= 1] = phi[counts > 1].max()  # no spread estimate for single-member clusters
    phi = phi.clamp(torch.quantile(phi, 0.1), torch.quantile(phi, 0.9))
    return temperature * phi / phi.mean().clamp_min(1e-8)


def build_prototypes(
    model: nn.Module,
    dataset,
    edge_index: torch.Tensor,
    window_len: int,
    contrastive_cfg: ContrastiveCfg,
    device: torch.device,
    seed: int = 0,
    use_amp: bool = True,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    E-step of PCL: clusters the unaugmented training windows (in contrastive_cfg.proto_space) once per entry of
    contrastive_cfg.proto_clusters.

    Returns:
        List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]: Per clustering the centroids [k, D], the cluster of every
        training sample [N] (dataset order) and the temperature per prototype [k].
    """
    z = _embed_centre_windows(model, dataset, edge_index, window_len, device, use_amp=use_amp,
                              space=contrastive_cfg.proto_space)
    generator = torch.Generator().manual_seed(int(seed))
    prototypes = []
    for k in contrastive_cfg.proto_clusters:
        centroids, assignments = _kmeans(z, int(k), generator=generator)
        concentration = _prototype_concentration(z, centroids, assignments, contrastive_cfg.temperature)
        prototypes.append((centroids, assignments, concentration))
    if dist.is_available() and dist.is_initialized():  # pragma: no cover (DDP, not run in CI)  all ranks use the clustering of rank 0
        for tensors in prototypes:
            for t in tensors:
                dist.broadcast(t, src=0)
    return prototypes


def fit_contrastive(
    train_loader: DataLoader,
    val_loader: DataLoader,
    preprocessed_train: dict,
    adjacency_matrix: np.ndarray,
    meta_info: dict,
    common_cfg : CommonFitCfg,
    teacher_cfg: TurtleTeacherCfg,
    contrastive_cfg: ContrastiveCfg,
    writer: SummaryWriter,
    device: torch.device = torch.device("cpu"),
    trial: optuna.Trial = None,
    model: ContrastivePT = None,
    resume_state: Optional[dict] = None,
):
    
    tuning_mode=False
    if trial is not None:  # pragma: no cover (optuna tuning, no caller passes trial)
        tuning_mode=True

    # Some setup
    data_path = os.path.join(common_cfg.output_path, "Datasets")
    n_batches_per_epoch = len(train_loader)

    model_name = "contrastive"
    window_len = int(contrastive_cfg.contrastive_window)
    full_window = int(train_loader.dataset.x_shape[0])
    if not 1 <= window_len <= full_window:
        raise ValueError(
            f"contrastive_window={window_len} must be between 1 and the preprocessed window size ({full_window})."
        )
    max_room = (full_window - window_len) // 2
    neg_min_shift, neg_max_shift = _hard_negative_shift_range(contrastive_cfg, window_len)
    if contrastive_cfg.aug_max_shift > max_room:
        warnings.warn(
            f"aug_max_shift={contrastive_cfg.aug_max_shift} exceeds the room left by the preprocessed window "
            f"(({full_window} - {window_len}) // 2 = {max_room}); positive shifts will be clipped at the window edges."
        )
    neg_aug = contrastive_cfg.shift_view_mode == "neg_aug"
    no_shift_neg =neg_aug and contrastive_cfg.neg_aug_shift_fraction == 0  # no time-shifted hard negative
    if not no_shift_neg and neg_max_shift > max_room:
        warnings.warn(
            f"Hard-negative shift up to {neg_max_shift} exceeds the room left by the preprocessed window ({max_room}); "
            f"larger shifts are clipped to {max_room}. Set aug_neg_max_shift <= {max_room} or increase window_size."
        )
    if not no_shift_neg and min(neg_min_shift, max_room) <= contrastive_cfg.aug_max_shift:
        warnings.warn(
            f"Hard-negative shifts start at {min(neg_min_shift, max_room)}, within the positive shift range "
            f"(up to aug_max_shift={contrastive_cfg.aug_max_shift}); the same offset can then be a positive and a negative."
        )
    n_nodes = train_loader.dataset.x_shape[1] - int(meta_info.get("social_nodes", 0))  # body parts
    edge_index_global, edge_index_local, _ = _build_edge_from_metainfo(
        meta_info=meta_info,
        device=device,
        n_nodes=n_nodes,
        return_local=True,
    )
    mask_edge_index = edge_index_global.detach().cpu().tolist() if contrastive_cfg.zero_mask_imputed else None

    rebuild_spec={
        "deepof_version": DEEPOF_VERSION,
        "model_name": model_name,
        "batch_size": common_cfg.batch_size,  # reused as inference batch size
        "window_len": window_len,
        "x_shape": train_loader.dataset.x_shape,
        "a_shape": train_loader.dataset.a_shape,
        "adjacency_matrix": adjacency_matrix.astype("float32"),
        "latent_dim": common_cfg.latent_dim,
        "n_components": common_cfg.n_components,
        "encoder_type": common_cfg.encoder_type,
        "use_gnn": True,
        "interaction_regularization": common_cfg.interaction_regularization,
        "tcn_conv_filters": common_cfg.tcn_conv_filters,
        "tcn_kernel_size": common_cfg.tcn_kernel_size,
        "tcn_conv_stacks": common_cfg.tcn_conv_stacks,
        "tcn_conv_dilations": common_cfg.tcn_conv_dilations,        
        "social_nodes": int(meta_info.get("social_nodes", 0)),
        "social_partners": int(meta_info.get("social_partners", 1)),
        "social_dim": int(contrastive_cfg.social_dim),
        "slow_dim": int(contrastive_cfg.slow_dim),
        "slow_stride": int(contrastive_cfg.slow_stride),
        "use_imputation_mask_input": bool(contrastive_cfg.use_imputation_mask_input),
        "zero_mask_imputed": bool(contrastive_cfg.zero_mask_imputed),
        "mask_edge_index": mask_edge_index,
    }

    # Create model
    if model is None:
        model = ContrastivePT(
            social_nodes=rebuild_spec["social_nodes"],
            social_partners=rebuild_spec["social_partners"],
            social_dim=rebuild_spec["social_dim"],
            slow_dim=rebuild_spec["slow_dim"],
            slow_stride=rebuild_spec["slow_stride"],
            use_imputation_mask_input=rebuild_spec["use_imputation_mask_input"],
            zero_mask_imputed=rebuild_spec["zero_mask_imputed"],
            mask_edge_index=rebuild_spec["mask_edge_index"],
            input_shape=train_loader.dataset.x_shape,
            edge_feature_shape=train_loader.dataset.a_shape,
            adjacency_matrix=adjacency_matrix,
            window_len=window_len,
            latent_dim=common_cfg.latent_dim,
            encoder_type=common_cfg.encoder_type,
            use_gnn=True,
            similarity_function=contrastive_cfg.contrastive_similarity_function,
            loss_function=contrastive_cfg.contrastive_loss_function,
            temperature=contrastive_cfg.temperature,
            beta=contrastive_cfg.beta,
            tau=contrastive_cfg.tau,
            tcn_conv_filters=common_cfg.tcn_conv_filters,
            tcn_kernel_size=common_cfg.tcn_kernel_size,
            tcn_conv_stacks=common_cfg.tcn_conv_stacks,
            tcn_conv_dilations=common_cfg.tcn_conv_dilations,
            input_layout=common_cfg.input_layout,
        ).to(device)
    else:  # continue_training: the loaded model takes the loss settings of the current config
        model.to(device)
        if model.window_size != window_len:
            raise ValueError(f"The model works on windows of {model.window_size} frames, not contrastive_window={window_len}.")
        model.similarity_function = contrastive_cfg.contrastive_similarity_function
        model.loss_function = contrastive_cfg.contrastive_loss_function
        model.temperature = contrastive_cfg.temperature
        model.beta = contrastive_cfg.beta
        model.tau = contrastive_cfg.tau
    # DDP wrap (preferred)
    is_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (not is_ddp) or (rank == 0)

    if is_ddp:  # pragma: no cover (DDP, not run in CI)
        if rank == 0:
            print(f"Using DDP: world_size={dist.get_world_size()}, local_rank={local_rank}")
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            # find_unused_parameters=True,  # only enable if you get “unused parameter” errors
        )


    rot_precomp = build_rotation_precomp(edge_index=edge_index_local, n_nodes=n_nodes, device=device)

    # Nodes per animal (_node_animals), for the negative augmentations
    _, _, node_names = _build_edge_from_metainfo(
        meta_info=meta_info, device=device, n_nodes=n_nodes, return_local=False, return_node_names=True,
    )
    prefixes = _node_animals(node_names, meta_info)
    animal_nodes = [torch.tensor([i for i, p in enumerate(prefixes) if p == key], device=device)
                    for key in dict.fromkeys(prefixes)]
    if neg_aug:
        types = tuple(contrastive_cfg.neg_aug_types)
        if len(animal_nodes) < 2 and set(types) & {"offset", "rotation"}:
            if "shuffle" not in types:
                raise ValueError("Negative augmentations \"offset\" and \"rotation\" need two or more animals; "
                                 "add \"shuffle\" to neg_aug_types.")
            warnings.warn("Single animal: the negative augmentations \"offset\" and \"rotation\" are skipped.")
        if "shuffle" in types and contrastive_cfg.neg_aug_block_len[0] >= window_len:
            raise ValueError(f"neg_aug_block_len={tuple(contrastive_cfg.neg_aug_block_len)} needs blocks shorter than "
                             f"contrastive_window={window_len} to shuffle.")
        if "offset" in types and contrastive_cfg.neg_aug_offset[1] > max_room:
            warnings.warn(f"neg_aug_offset up to {contrastive_cfg.neg_aug_offset[1]} exceeds the room left by the "
                          f"preprocessed window ({max_room}); larger offsets are clipped to {max(max_room, 1)}.")

    # Create teacher
    teacher_cfg.include_latent_view=False
    tau_star, regression_targets, regression_head, regression_views = None, None, None, None
    regression_extras, regression_missing = {}, False
    if teacher_cfg.use_turtle_teacher and teacher_cfg.teacher_mode == "regression":
        # Views as continuous targets of a linear head on the backbone output (the embedding used for clustering)
        regression_targets, views = deepof.clustering.teacher_model.build_regression_targets(
            teacher_cfg, train_loader.dataset, window_len, meta_info=meta_info, extras=regression_extras,
            val_dataset=val_loader.dataset if val_loader is not None else None,
        )
        regression_targets = regression_targets.to(device)
        # targets left out (NaN, shifted_target_missing="skip") are masked in the loss
        regression_missing = bool(torch.isnan(regression_targets).any())
        if "val_targets" in regression_extras:  # the validation loss is the regression loss on the validation windows
            regression_extras["val_targets"] = regression_extras["val_targets"].to(device)
            regression_extras["val_missing"] = bool(torch.isnan(regression_extras["val_targets"]).any())
        if "social_split" in regression_extras:
            near, var_near, var_far = regression_extras["social_split"]
            regression_extras["social_split"] = (near.to(device), var_near, var_far)
        if "social_weights" in regression_extras:
            regression_extras["social_weights"] = regression_extras["social_weights"].to(device)
        regression_views = _regression_view_layout(views, teacher_cfg.regression_view_weights)
        with torch.no_grad():
            x0 = torch.zeros((2, window_len, *train_loader.dataset.x_shape[1:]), device=device)
            a0 = torch.zeros((2, window_len, *train_loader.dataset.a_shape[1:]), device=device)
            backbone_dim = unwrap_dp(model)(x0, a0, return_backbone=True)[1].shape[1]
        if teacher_cfg.regression_bottleneck_dim:  # views through a common code (see TurtleTeacherCfg)
            regression_head = deepof.clustering.model_utils_new.BottleneckRegressionHead(
                backbone_dim, int(teacher_cfg.regression_bottleneck_dim), regression_targets.shape[1]).to(device)
        else:
            regression_head = nn.Linear(backbone_dim, regression_targets.shape[1]).to(device)
            nn.init.zeros_(regression_head.weight)  # starts predicting zeros, so the loss starts at about lambda_regression
            nn.init.zeros_(regression_head.bias)
    elif resume_state is not None:
        tau_star = resume_state["tau_star"]  # the TURTLE targets of the interrupted training
    else:
        teacher, tau_star, teacher_views = deepof.clustering.teacher_model.maybe_build_turtle_teacher(
            teacher_cfg=teacher_cfg,
            common_cfg=common_cfg,
            train_dataset=train_loader.dataset,
            preprocessed_train=preprocessed_train,
            data_path=data_path,
            device=device,
            latent_view=None,
        )
    if tau_star is not None:
        tau_star = tau_star.to(device)

    # Set distillation weights
    apply_distill = (tau_star is not None)
    lambda_scheduler = None
    if apply_distill:
        lambda_scheduler = Dynamic_weight_manager(
            n_batches_per_epoch,
            mode="tf_sigmoid",
            warmup_epochs=0,
            at_max_epochs=teacher_cfg.lambda_decay_start,
            max_weight=teacher_cfg.lambda_distill,
            cooldown_epochs=teacher_cfg.lambda_cooldown,
            end_weight=teacher_cfg.lambda_end_weight,
        )

    distill_head = DiscriminativeHead(common_cfg.latent_dim, common_cfg.n_components).to(device)
    if is_ddp:  # pragma: no cover (DDP, not run in CI)
        distill_head = DDP(distill_head, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
        if regression_head is not None:
            regression_head = DDP(regression_head, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
    _build_lazy_parameters(model, (window_len, *train_loader.dataset.x_shape[1:]),
                           (window_len, *train_loader.dataset.a_shape[1:]), device)
    rebuild_spec["input_layout"] = unwrap_dp(model).input_layout  # a continued model keeps its own
    predictive_head = None
    if contrastive_cfg.predictive_weight > 0:
        with torch.no_grad():
            x0 = torch.zeros((2, window_len, *train_loader.dataset.x_shape[1:]), device=device)
            a0 = torch.zeros((2, window_len, *train_loader.dataset.a_shape[1:]), device=device)
            z0, backbone0 = unwrap_dp(model)(x0, a0, return_backbone=True)
        predictive_head = PredictiveHead(backbone0.shape[1], z0.shape[1]).to(device)
        if is_ddp:  # pragma: no cover (DDP, not run in CI)
            predictive_head = DDP(predictive_head, device_ids=[local_rank], output_device=local_rank,
                                  broadcast_buffers=False)
    lejepa_predictor = None
    if (contrastive_cfg.contrastive_loss_function == "lejepa"
            and contrastive_cfg.contrastive_weight > 0
            and (contrastive_cfg.shift_view_mode != "off" or contrastive_cfg.temporal_lag_frames > 0)):
        if contrastive_cfg.loss_space == "bottleneck" and teacher_cfg.regression_bottleneck_dim:
            z_dim = int(teacher_cfg.regression_bottleneck_dim)
        else:
            z_dim = int(common_cfg.latent_dim)
        lejepa_predictor = PredictiveHead(z_dim, z_dim).to(device)
        if is_ddp:  # pragma: no cover (DDP, not run in CI)
            lejepa_predictor = DDP(lejepa_predictor, device_ids=[local_rank], output_device=local_rank,
                                   broadcast_buffers=False)

    # Lagged-window lookup tables (temporal_lag_frames > 0: fetch window lag frames later via later_sample).
    # When adjacent stored windows are > 2x the requested lag apart (e.g. London step ~120 frames vs 8-frame lag),
    # fall back to the within-window shifted view instead of jumping seconds away.
    def _later_lookup(loader):
        if loader is None or int(getattr(contrastive_cfg, "temporal_lag_frames", 0) or 0) <= 0:
            return None, None, None
        ds_wrap = loader.dataset
        ds_base = getattr(ds_wrap, "base_dataset", ds_wrap)
        step = int((meta_info or {}).get("window_step", 1) or 1)
        lag = int(contrastive_cfg.temporal_lag_frames)
        if step > 2 * lag:
            return None, None, None
        offset = max(1, round(lag / step))
        later_map = ds_base.later_sample(offset, step)
        mem = getattr(ds_wrap, "memory", None)
        mem_X = mem["X"] if isinstance(mem, dict) and "X" in mem else None
        return later_map, mem_X, getattr(ds_base, "X_path", None)

    train_later_map, train_mem_X, train_x_path = _later_lookup(train_loader)
    val_later_map, val_mem_X, val_x_path = _later_lookup(val_loader)
    if train_later_map is not None:
        valid_frac = 100.0 * float(np.mean(train_later_map >= 0))
        print(f"Lagged view ({contrastive_cfg.temporal_lag_frames} frames ahead): {valid_frac:.1f}% of training windows have a pair")
    elif int(getattr(contrastive_cfg, "temporal_lag_frames", 0) or 0) > 0:
        _step = int((meta_info or {}).get("window_step", 1) or 1)
        print(f"Lagged view ({contrastive_cfg.temporal_lag_frames} frames ahead): window_step={_step} > 2*lag, using within-window shift instead")

    optimizer = build_optimizer_generic(
        model, nn.ModuleList([h for h in (regression_head if regression_head is not None else distill_head,
                                          predictive_head, lejepa_predictor) if h is not None]),
        base_lr=common_cfg.learning_rate, weight_decay=1e-4,
    )
    scaler = GradScaler(enabled=(device.type == "cuda" and common_cfg.use_amp))


    lr_scheduler = None
    warmup_epochs = np.min([common_cfg.lr_warmup_epochs,common_cfg.epochs-1])
    total_epochs = common_cfg.epochs
    warmup_steps = warmup_epochs * len(train_loader)
    total_steps = total_epochs * len(train_loader)

    warmup = LinearLR(optimizer, start_factor=common_cfg.lr_warmup_start_factor, end_factor=common_cfg.lr_warmup_end_factor, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5)
    lr_scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    # Set up best-val and best-score saving
    _, best_path_val, best_path_score, _ = ckpt_paths("contrastive", common_cfg=common_cfg)
    best_val = float("inf")
    best_score = -float("inf")
    best_score_val = float("inf")
    score_value = float("nan")
    score_start_epoch = max(3, math.ceil(0.1 * common_cfg.epochs))
    score_tol = 0.01
    log_summary=init_log_summary(model_name)
    max_score=-np.inf

    # Resume an interrupted training (continue_training="resume")
    last_path = last_ckpt_path(model_name, common_cfg)
    heads = {"distill_head": distill_head, "regression_head": regression_head, "predictive_head": predictive_head,
             "lejepa_predictor": lejepa_predictor}
    start_epoch = 0
    if resume_state is not None:
        log_summary = resume_state.get("log_summary") or log_summary
        start_epoch, best = _restore_training_state(
            resume_state, optimizer, lr_scheduler, scaler, heads, lambda_scheduler, train_loader
        )
        best_val, best_score, best_score_val = best["best_val"], best["best_score"], best["best_score_val"]

    print(f"\n--- Training Contrastive for {common_cfg.epochs} epochs ---")
    for epoch in range(start_epoch, common_cfg.epochs):

        # Prototype loss: recluster the training windows with the current model at the start of every epoch
        prototypes = None
        if contrastive_cfg.proto_weight > 0 and epoch >= contrastive_cfg.proto_warmup_epochs:
            prototypes = build_prototypes(
                model, train_loader.dataset, edge_index_global, window_len, contrastive_cfg, device,
                seed=(common_cfg.seed or 0) + epoch, use_amp=common_cfg.use_amp,
            )

        # Summarize some variables into namespace
        ctx = SimpleNamespace(
            prototypes=prototypes,
            proto_weight=contrastive_cfg.proto_weight,
            tau_star=tau_star,
            distill_head=distill_head,
            lambda_scheduler=lambda_scheduler,
            lr_scheduler=lr_scheduler,
            distill_sharpen_T=teacher_cfg.generic_distill_sharpen_T,
            distill_conf_weight=teacher_cfg.generic_distill_conf_weight,
            distill_conf_thresh=teacher_cfg.generic_distill_conf_thresh,
            apply_distill=apply_distill,
            regression_targets=regression_targets,
            regression_missing=regression_missing,
            regression_head=regression_head,
            regression_views=regression_views,
            social_split=regression_extras.get("social_split"),
            social_weights=regression_extras.get("social_weights"),
            predictive_head=predictive_head,
            predictive_weight=contrastive_cfg.predictive_weight,
            lejepa_predictor=lejepa_predictor,
            later_map=train_later_map,
            memory_X=train_mem_X,
            x_path=train_x_path,
            lambda_regression=teacher_cfg.lambda_regression,
            edge_index=edge_index_global,
            edge_index_local=edge_index_local,
            contrastive_cfg=contrastive_cfg,
            rot_precomp=rot_precomp,
            window_len=window_len,
            animal_nodes=animal_nodes,
        )

        # Train and validate
        train_logs, _, lam = train_one_epoch_indexed(
            model=model, model_name=model_name, dataloader=train_loader, optimizer=optimizer, step_fn=step_contrastive_distill,
            device=device, epoch=epoch, num_epochs=common_cfg.epochs, scaler=scaler, use_amp=common_cfg.use_amp,
            grad_clip_value=0.75, ctx=ctx, show_progress=True, leave=False,
        )
        if regression_targets is not None:
            lam = teacher_cfg.lambda_regression  # shown as λ_distill
        val_logs = validate_one_epoch_indexed(
            model=model, dataloader=val_loader, step_fn=step_contrastive_distill,
            device=device, epoch=epoch, num_epochs=common_cfg.epochs,
            ctx=SimpleNamespace(apply_distill=False,edge_index=edge_index_global,edge_index_local=edge_index_local,contrastive_cfg=contrastive_cfg, rot_precomp=rot_precomp, window_len=window_len, animal_nodes=animal_nodes,
                                lejepa_predictor=lejepa_predictor, later_map=val_later_map, memory_X=val_mem_X, x_path=val_x_path,
                                # regression teacher on the validation windows (targets with the training fits)
                                regression_targets=regression_extras.get("val_targets"),
                                regression_missing=regression_extras.get("val_missing", False),
                                regression_head=regression_head, regression_views=regression_views,
                                lambda_regression=teacher_cfg.lambda_regression,), show_progress=True,
        )
        v_total = float(val_logs.get("total_loss", float("inf")))
        score_value = float("nan")

        # for tuning
        if tuning_mode:  # pragma: no cover (optuna tuning, no caller passes trial)
            max_score = score_value if score_value>max_score else max_score
            trial.report(max_score, step=epoch)  # or trial.report(score_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at epoch={epoch}, best_score={max_score:.4f}")

        if apply_distill:
            diag = compute_diagnostics(
                model=model,
                dataloader=val_loader,
                q_fn=partial(
                    get_q_contrastive,
                    distill_head=distill_head,
                    edge_index=edge_index_global,
                ),
                device=device,
                n_components=common_cfg.n_components,
                tau_star=tau_star,
                distill_sharpen_T=teacher_cfg.generic_distill_sharpen_T,
                distill_conf_weight=teacher_cfg.generic_distill_conf_weight,
                distill_conf_thresh=teacher_cfg.generic_distill_conf_thresh,
                max_batches=common_cfg.diag_max_batches,
            )
            val_logs.update(diag)
            #score_value = float(val_logs["alignment_score"])
        else:
            val_logs["alignment_score"] = score_value #float("nan")
            val_logs["conf_norm"] = float("nan")
            val_logs["bal_norm"] = float("nan")

        # Print training progress
        log_summary = print_losses(model_name="Contrastive", log_summary=log_summary, epoch=epoch, n_epochs=common_cfg.epochs, lambda_d=lam, train_logs=train_logs, val_logs=val_logs, is_main=is_main)
        log_epoch_to_tensorboard(writer, train_logs, val_logs, epoch, score_value, lam)

   
        # The regression head of this epoch goes into every checkpoint (rebuild_spec): readout in the view space
        if regression_head is not None:
            rebuild_spec["view_projection"] = deepof.clustering.model_utils_new.view_projection_of(
                regression_head, regression_views)

        # Save best model based on total validation loss
        if v_total < best_val or (np.mod(epoch+1, 10)==0 and epoch>0):
            if v_total < best_val:
                best_val = v_total
            if common_cfg.save_weights and is_main:
                save_model_info(
                    best_path_val+"_"+str(epoch)+".pth",
                    stage="best_val",
                    epoch=epoch,
                    train_steps=(epoch + 1) * len(train_loader),
                    val_total=v_total,
                    score_value=None,
                    common_cfg=common_cfg,
                    teacher_cfg=teacher_cfg,
                    contrastive_cfg=contrastive_cfg,
                    model=unwrap_dp(model),
                    log_summary=log_summary,
                    rebuild_spec=rebuild_spec,
                    save_weights=common_cfg.save_weights,
                )
                print(f"  Saved best VAL model -> {best_path_val} (val: {best_val:.4f})")

        # Save best model based on model balance and certainty score
        improved_score = (
            apply_distill and math.isfinite(score_value) and
            (
                (score_value > best_score) or
                (abs(score_value - best_score) <= score_tol and v_total < best_score_val)
            )
        )

        if improved_score and epoch > score_start_epoch: # pragma: no cover
            best_score = score_value
            best_score_val = v_total
            if common_cfg.save_weights and is_main:
                save_model_info(
                    best_path_score,
                    stage="best_score",
                    epoch=epoch,
                    train_steps=(epoch + 1) * len(train_loader),
                    val_total=v_total,
                    score_value=score_value,
                    common_cfg=common_cfg,
                    teacher_cfg=teacher_cfg,
                    contrastive_cfg=contrastive_cfg,
                    model=unwrap_dp(model),
                    log_summary=log_summary,
                    rebuild_spec=rebuild_spec,
                    save_weights=common_cfg.save_weights,
                )
                print(f"  Saved best SCORE model -> {best_path_score} (score: {best_score:.6f})")

        # Most recent state, overwritten every epoch (continue_training="resume" continues from here)
        if common_cfg.save_weights and is_main:
            save_model_info(
                last_path,
                stage="last",
                epoch=epoch,
                train_steps=(epoch + 1) * len(train_loader),
                val_total=v_total,
                common_cfg=common_cfg,
                teacher_cfg=teacher_cfg,
                contrastive_cfg=contrastive_cfg,
                model=unwrap_dp(model),
                log_summary=log_summary,
                rebuild_spec=rebuild_spec,
                resume_state=_training_state(
                    epoch, {"common_cfg": common_cfg, "teacher_cfg": teacher_cfg, "vade_cfg": None,
                            "contrastive_cfg": contrastive_cfg},
                    optimizer, lr_scheduler, scaler, heads, lambda_scheduler,
                    {"best_val": best_val, "best_score": best_score, "best_score_val": best_score_val}, tau_star,
                ),
            )


    # Load states of best val and score models
    unwrap_dp(model).train_batch_size = common_cfg.batch_size  # used as inference batch size
    model_val, model_score = load_best_checkpoints(
        model, best_path_val, best_path_score, device, common_cfg.save_weights
    )
    for trained in (model, model_val, model_score):  # contrastive models: all three hold the weights of the last epoch
        unwrap_dp(trained).view_projection = rebuild_spec.get("view_projection")

    if writer:
        writer.flush()
        writer.close()

    if tuning_mode:  # pragma: no cover (optuna tuning, no caller passes trial)
        return unwrap_dp(model_val), unwrap_dp(model_score), log_summary, max_score

    return unwrap_dp(model_val), unwrap_dp(model_score), None, log_summary


def fit_VADE(
    train_loader: DataLoader,
    val_loader: DataLoader,
    preprocessed_train: dict,
    adjacency_matrix: np.ndarray,
    common_cfg : CommonFitCfg,
    teacher_cfg: TurtleTeacherCfg,
    vade_cfg: VaDECfg,
    writer: SummaryWriter,    
    device: torch.device = torch.device("cpu"),
    trial: optuna.Trial = None,

):
    
    tuning_mode=False
    if trial is not None:  # pragma: no cover (optuna tuning, no caller passes trial)
        tuning_mode=True

    ###############
    # Set up
    ###############

    data_path = os.path.join(common_cfg.output_path, "Datasets")
    n_batches_per_epoch = len(train_loader)

    # Create model and step function
    model = VaDEPT(
        input_shape=train_loader.dataset.x_shape,
        edge_feature_shape=train_loader.dataset.a_shape,
        adjacency_matrix=adjacency_matrix,
        latent_dim=common_cfg.latent_dim,
        n_components=common_cfg.n_components,
        encoder_type=common_cfg.encoder_type,
        use_gnn=True,
        kmeans_loss=vade_cfg.kmeans_loss_pretrain,
        interaction_regularization=common_cfg.interaction_regularization,
        tcn_conv_filters=common_cfg.tcn_conv_filters,
        tcn_kernel_size=common_cfg.tcn_kernel_size,
        tcn_conv_stacks=common_cfg.tcn_conv_stacks,
        tcn_conv_dilations=common_cfg.tcn_conv_dilations,
        input_layout=common_cfg.input_layout,
    ).to(device, non_blocking=True)
    step_fn = step_vade
    # Parameters created on the first forward (CensNet) have to exist before DDP and the pretraining optimizer
    _build_lazy_parameters(model, train_loader.dataset.x_shape, train_loader.dataset.a_shape, device)

    # DDP wrap (preferred)
    is_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (not is_ddp) or (rank == 0)

    if is_ddp:  # pragma: no cover (DDP, not run in CI)
        if rank == 0:
            print(f"Using DDP: world_size={dist.get_world_size()}, local_rank={local_rank}")
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            # find_unused_parameters=True,  # only enable if you get “unused parameter” errors
        )

    # More setup
    optimizer = build_optimizer_vade(model=model, base_lr=vade_cfg.learning_rate_pretrain, gmm_lr=0.0) #gmm learnign rate is not used in pretraining
    scaler = GradScaler(enabled=(device.type == "cuda" and common_cfg.use_amp))
    n_batches_per_epoch = len(train_loader)

    model_name = "vade"
    rebuild_spec={
        "deepof_version": DEEPOF_VERSION,
        "input_layout": unwrap_dp(model).input_layout,
        "model_name": model_name,
        "batch_size": common_cfg.batch_size,  # reused as inference batch size
        "x_shape": train_loader.dataset.x_shape,
        "a_shape": train_loader.dataset.a_shape,
        "adjacency_matrix": adjacency_matrix.astype("float32"),
        "latent_dim": common_cfg.latent_dim,
        "n_components": common_cfg.n_components,
        "encoder_type": common_cfg.encoder_type,
        "use_gnn": True,
        "kmeans_loss": common_cfg.kmeans_loss,
        "interaction_regularization": common_cfg.interaction_regularization,
        "lens_enabled": False,
        "tcn_conv_filters": common_cfg.tcn_conv_filters,
        "tcn_kernel_size": common_cfg.tcn_kernel_size,
        "tcn_conv_stacks": common_cfg.tcn_conv_stacks,
        "tcn_conv_dilations": common_cfg.tcn_conv_dilations, 
    }


    ###############
    # Define function, will start in pretrain mode
    ###############

    criterion = VadeLoss(
        common_cfg=common_cfg,
        vade_cfg=vade_cfg,
        teacher_cfg=teacher_cfg,
    ).to(device)


    ###############
    # Pretraining
    ###############

    print("\n--- Pretraining (reconstruction and setting up the latent space) ---")
    unwrap_dp(model).set_pretrain_mode(True)
    pre_epochs = vade_cfg.pretrain_epochs
    ctx = SimpleNamespace(criterion=criterion, scheduler=None, scheduler_per_batch=True)
    kl_scheduler = Dynamic_weight_manager(
        n_batches_per_epoch, mode=vade_cfg.kl_annealing_mode_pretrain,
        warmup_epochs=vade_cfg.kl_warmup_pretrain, max_weight=vade_cfg.kl_max_weight_pretrain, cooldown_epochs=vade_cfg.kl_cooldown_pretrain, end_weight=vade_cfg.kl_end_weight_pretrain
    )
    criterion.set_kl_scheduler(kl_scheduler)

    leave = False 
    for ep in range(pre_epochs):
        
        # Leave loading bar in last step (for optics)
        if ep == len(range(pre_epochs))-1:
            leave=True
        pre_logs, _, _ = train_one_epoch_indexed(
            model=model, model_name=model_name, dataloader=train_loader, optimizer=optimizer, step_fn=step_fn,
            device=device, epoch=ep, num_epochs=pre_epochs, scaler=scaler, use_amp=common_cfg.use_amp,
            grad_clip_value=0.75, ctx=ctx, show_progress=True, leave=leave
        )
        if writer:
            writer.add_scalar("Pretrain/total_loss", pre_logs["total_loss"], ep)

    ###############
    # Main training
    ###############

    # Finish pretraining, reset KL schedule
    unwrap_dp(model).set_pretrain_mode(False)
    criterion.set_mode("main")
    # New KL schedule
    kl_scheduler = Dynamic_weight_manager(
        n_batches_per_epoch, mode=vade_cfg.kl_annealing_mode,
        warmup_epochs=vade_cfg.kl_warmup, max_weight=vade_cfg.kl_max_weight,
        cooldown_epochs=vade_cfg.kl_cooldown, end_weight=vade_cfg.kl_end_weight
    )
    criterion.set_kl_scheduler(kl_scheduler)
    
    optimizer = build_optimizer_vade(model=model, base_lr=common_cfg.learning_rate, gmm_lr=vade_cfg.gmm_learning_rate)

    # VaDE unified checkpoint paths
    _, best_path_val, best_path_score, teacher_init_path = ckpt_paths("vade", common_cfg=common_cfg)
    best_path_val += ".pth"  # the prefix of the contrastive best_model_val_<epoch>.pth

    tau_star = None
    teacher_init_model = None  # returned as 3rd output
    # cached views for refresh
    pca_pos = pca_spd = pca_edges = pca_angles_train = None

    log_summary=init_log_summary(model_name)
    if teacher_cfg.use_turtle_teacher:
        print("\n--- Extracting latents for teacher ---")
        z_all, posterior_var = extract_latents(
            unwrap_dp(model), train_loader.dataset, device=device,
            batch_size=2048, num_workers=common_cfg.num_workers, return_posterior_var=True,
        )
        z_all = z_all.cpu()

        # Set up lambda schedule (distillation weight)
        lambda_scheduler = Dynamic_weight_manager(
            n_batches_per_epoch, mode=vade_cfg.kl_annealing_mode,
            warmup_epochs=0, at_max_epochs=teacher_cfg.lambda_decay_start, max_weight=teacher_cfg.lambda_distill,
            cooldown_epochs=teacher_cfg.lambda_cooldown, end_weight=teacher_cfg.lambda_end_weight
        )

        # Build teacher for VADE
        teacher_cfg.include_latent_view=True # Vade has a free and useful latent view due to pretraining
        teacher, tau_star, teacher_views = deepof.clustering.teacher_model.maybe_build_turtle_teacher(
            teacher_cfg=teacher_cfg,    
            common_cfg=common_cfg,        
            train_dataset=train_loader.dataset,
            preprocessed_train=preprocessed_train,
            data_path=data_path,
            device=device,
            latent_view=z_all.to(device),
        )

        # Get views for teacher
        pca_pos = teacher_views.get("pca_pos", None)
        pca_spd = teacher_views.get("pca_spd", None)
        pca_edges = teacher_views.get("pca_edges", None)
        pca_angles_train = teacher_views.get("pca_angles", None)

        print("\n--- Initializing GMM from teacher τ* ---")
        initialize_gmm_from_teacher(model, z_all, tau_star, min_var=0.01, posterior_var=posterior_var)
        criterion.set_teacher(tau_star=tau_star.to(device), lambda_distill=teacher_cfg.lambda_distill, lambda_scheduler=lambda_scheduler)

        # Save teacher-init checkpoint + info (VaDE only)
        teacher_init_model = deepcopy(unwrap_dp(model))
        if common_cfg.save_weights:
            save_model_info(
                teacher_init_path,
                stage="teacher_init",
                epoch=pre_epochs - 1,
                train_steps=pre_epochs * len(train_loader),
                extra={"note": "after pretrain + teacher + GMM init, before main training"},
                common_cfg=common_cfg,
                teacher_cfg=teacher_cfg,
                vade_cfg=vade_cfg,
                model=unwrap_dp(model),
                log_summary=log_summary,
                rebuild_spec=rebuild_spec,
                save_weights=common_cfg.save_weights,
            )
            print(f"  Saved teacher-init model -> {teacher_init_path}")

    else:
        # If there is no teacher, init GMM directly with train_loader
        print("\n--- Initializing GMM from embeddings (sklearn) ---")
        unwrap_dp(model).initialize_gmm_from_data(train_loader)

    # Inits for training
    best_val = float("inf")
    best_score = -float("inf")
    max_score = -float("inf")
    best_score_val = float("inf")
    score_value = float("nan")
    val_total = float("nan")
    score_tol = 0.01
    score_start_epoch = max(3, math.ceil(0.1 * common_cfg.epochs))
    # The val loss contains the KL with its scheduled weight: losses are comparable only once the weight is constant
    val_start_epoch = min(common_cfg.epochs - 1, vade_cfg.kl_warmup + (
        vade_cfg.kl_cooldown if vade_cfg.kl_end_weight != vade_cfg.kl_max_weight else 0))

    # Epoch dependent weights
    lambda_d = 0.0
    klw = 0.0

    print(f"\n--- Training for {common_cfg.epochs} epochs ---")
    print("NOTE: some losses are intentionally defined negative and function as rewards.")
    for epoch in range(common_cfg.epochs):
               
        base = unwrap_dp(model)

        # Freezing/unfreezing of model parts based on user inputs
        if epoch == 0 and vade_cfg.freeze_gmm_epochs > 0:
            print(f"Freezing GMM for {vade_cfg.freeze_gmm_epochs} epoch(s)")
            base.latent_space.gmm_means.requires_grad = False
            base.latent_space.gmm_log_vars.requires_grad = False
        if vade_cfg.freeze_gmm_epochs > 0 and epoch == vade_cfg.freeze_gmm_epochs:
            print("Unfreezing GMM")
            base.latent_space.gmm_means.requires_grad = True
            base.latent_space.gmm_log_vars.requires_grad = True
            #base.latent_space.freeze_lens(False)
        if epoch == 0 and vade_cfg.freeze_decoder_epochs > 0:
            print(f"Freezing decoder for {vade_cfg.freeze_decoder_epochs} epoch(s)")
            for p in base.decoder.parameters():
                p.requires_grad = False
        if vade_cfg.freeze_decoder_epochs > 0 and epoch == vade_cfg.freeze_decoder_epochs:
            print("Unfreezing decoder")
            for p in base.decoder.parameters():
                p.requires_grad = True

        # Refresh Turtle teacher (i.e. retrain on current model and potentially also reinit GMM)
        if (
            epoch > 0 and teacher_cfg.use_turtle_teacher and (teacher_cfg.teacher_refresh_every is not None) and (teacher_cfg.teacher_refresh_every > 0)
            and (epoch) % teacher_cfg.teacher_refresh_every == 0 and (teacher_cfg.teacher_freeze_at is None or (epoch) <= teacher_cfg.teacher_freeze_at)
        ):
            print(f"\n--- Refresh TURTLE teacher at epoch {epoch+1} ---")
            z_curr = extract_latents(base, train_loader.dataset, device=device, batch_size=2048, num_workers=common_cfg.num_workers).cpu()

            # Get current views
            views_dict = {"z": z_curr.to(device)}
            if teacher_cfg.include_nodes_view and (pca_pos is not None) and (pca_spd is not None):
                views_dict["pca_pos"] = pca_pos.to(device)
                views_dict["pca_spd"] = pca_spd.to(device)
            if teacher_cfg.include_edges_view and (pca_edges is not None):
                views_dict["pca_edges"] = pca_edges.to(device)
            if teacher_cfg.include_angles_view and (pca_angles_train is not None):
                views_dict["pca_angles"] = pca_angles_train.to(device)

            # Rerun teacher
            teacher, tau_star = run_turtle_teacher_on_views(
                views_dict=views_dict, n_components=common_cfg.n_components, gamma=teacher_cfg.teacher_gamma,
                alpha_sample_entropy=teacher_cfg.teacher_alpha_sample_entropy,
                outer_steps=max(200, teacher_cfg.teacher_outer_steps), inner_steps=teacher_cfg.teacher_inner_steps,
                normalize_feats=teacher_cfg.teacher_normalize_feats, verbose=True, device=device,
                head_temp=teacher_cfg.teacher_head_temp, task_temp=teacher_cfg.teacher_task_temp,
                batch_size = teacher_cfg.teacher_batch_size,
            )
            tau_star = tau_star.detach()
            criterion.set_teacher(tau_star=tau_star.to(device), lambda_distill=teacher_cfg.lambda_distill, lambda_scheduler=lambda_scheduler)

            # Optionally reinit GMM
            if teacher_cfg.reinit_gmm_on_refresh:
                initialize_gmm_from_teacher(model, z_curr, tau_star, min_var=1e-4)
                print("  Reinitialized GMM from refreshed τ*.")

        # Actual training of the main model
        ctx = SimpleNamespace(criterion=criterion, scheduler_per_batch=True)
        # klw is updated in every training step, getting the weight for printing at the middle of the epochs
        train_logs, klw, lambda_d = train_one_epoch_indexed(
            model=model, model_name=model_name, dataloader=train_loader, optimizer=optimizer, step_fn=step_fn,
            device=device, epoch=epoch, num_epochs=common_cfg.epochs, scaler=scaler, use_amp=common_cfg.use_amp,
            grad_clip_value=0.75, ctx=ctx, show_progress=True,
        )
        val_logs = validate_one_epoch_indexed(
            model=model, dataloader=val_loader, step_fn=step_fn, device=device,
            epoch=epoch, num_epochs=common_cfg.epochs, ctx=SimpleNamespace(criterion=criterion, apply_distill=False),
            show_progress=True,
        )

        # A ton of diagnostics for printing training progress
        diag = compute_diagnostics(
            model=model,
            dataloader=val_loader,
            q_fn=get_q_vade,
            device=device,
            n_components=common_cfg.n_components,
            tau_star=getattr(criterion, "tau_star", None),
            distill_sharpen_T=float(getattr(criterion, "distill_sharpen_T", 0.5)),
            distill_conf_weight=bool(getattr(criterion, "distill_conf_weight", False)),
            distill_conf_thresh=float(getattr(criterion, "distill_conf_thresh", 0.55)),
            max_batches=common_cfg.diag_max_batches,
            extra_stats_fn=compute_vade_specific_diagnostics,
        )
        
        val_logs.update(diag)
        val_total = float(val_logs.get("total_loss", float("inf")))
        score_value = float(val_logs["alignment_score"])

        log_summary = print_losses(model_name="vade", log_summary=log_summary, epoch=epoch, n_epochs=common_cfg.epochs, klw=klw, lambda_d=lambda_d, train_logs=train_logs, val_logs=val_logs, is_main=is_main)
        log_epoch_to_tensorboard(writer, train_logs, val_logs, epoch, score_value)

        # Determine if validation loss and / or balance + certainty score has improved
        improved_val = epoch >= val_start_epoch and val_total < best_val

        improved_score = (
            math.isfinite(score_value) and (
                (score_value > best_score) or
                (abs(score_value - best_score) <= score_tol and val_total < best_score_val)
            )
        )
        # for tuning
        if tuning_mode:  # pragma: no cover (optuna tuning, no caller passes trial)
            max_score = score_value #if score_value>max_score else max_score
            trial.report(max_score, step=epoch)  # or trial.report(score_value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at epoch={epoch}, best_score={max_score:.4f}")

        # Save best model based on total validation loss
        if improved_val:
            best_val = val_total
            if common_cfg.save_weights and is_main:
                save_model_info(
                    best_path_val,
                    stage="best_val",
                    epoch=epoch,
                    train_steps=(epoch + 1) * len(train_loader),
                    val_total=val_total,
                    common_cfg=common_cfg,
                    teacher_cfg=teacher_cfg,
                    vade_cfg=vade_cfg,
                    model=unwrap_dp(model),
                    log_summary=log_summary,
                    rebuild_spec=rebuild_spec,
                    save_weights=common_cfg.save_weights,
                )
                print(f"Saved best VAL model -> {best_path_val} (val={best_val:.4f})")


        # Save best model based on model balance and certainty score
        if improved_score and epoch > score_start_epoch: # pragma: no cover
            best_score = score_value
            best_score_val = val_total
            if common_cfg.save_weights and is_main:
                save_model_info(
                    best_path_score,
                    stage="best_score",
                    epoch=epoch,
                    train_steps=(epoch + 1) * len(train_loader),
                    val_total=val_total,
                    score_value=score_value,
                    common_cfg=common_cfg,
                    teacher_cfg=teacher_cfg,
                    vade_cfg=vade_cfg,
                    model=unwrap_dp(model),
                    log_summary=log_summary,
                    rebuild_spec=rebuild_spec,
                    save_weights=common_cfg.save_weights,
                )
                print(f"Saved best SCORE model -> {best_path_score} (score={best_score:.4f})")

    # Neither checkpoint saved (no finite score, no comparable val loss): keep the final model as best_model_val.pth
    if (common_cfg.save_weights and is_main and not os.path.exists(best_path_val)
            and not os.path.exists(best_path_score)):
        save_model_info(
            best_path_val,
            stage="final",
            epoch=common_cfg.epochs - 1,
            train_steps=common_cfg.epochs * len(train_loader),
            val_total=val_total,
            common_cfg=common_cfg,
            teacher_cfg=teacher_cfg,
            vade_cfg=vade_cfg,
            model=unwrap_dp(model),
            log_summary=log_summary,
            rebuild_spec=rebuild_spec,
            save_weights=common_cfg.save_weights,
        )
        print(f"No best checkpoint was saved; final model -> {best_path_val}")

    # Load states of best val and score models
    unwrap_dp(model).train_batch_size = common_cfg.batch_size  # used as inference batch size
    model_val, model_score = load_best_checkpoints(
        model, best_path_val, best_path_score, device, common_cfg.save_weights
    )

    if writer:
        writer.flush()
        writer.close()

    if tuning_mode:  # pragma: no cover (optuna tuning, no caller passes trial)
        return unwrap_dp(model_val), unwrap_dp(model_score), teacher_init_model, log_summary, max_score 


    return unwrap_dp(model_val), unwrap_dp(model_score), teacher_init_model, log_summary    


#
####
#
############
#
################################
#CONTRASTIVE MODEL AUGMENTATIONS
################################
#
############
#
####
#


def _node_animals(node_names: List[str], meta_info: dict) -> List[str]:
    """Animal of every node (body part): one animal for per-animal datasets (body parts without id prefix) and
    single-animal data; otherwise the id of meta_info["animal_ids"] whose "<id>_" starts the name. Data prepared before
    the ids were stored (deepof <= 0.9.0) keep the earlier rule, the name up to the first "_" (which split the body parts
    of one animal into "Left", "Right", "Tail", ... and left per-animal models without within-animal edges)."""
    if meta_info.get("per_animal"):
        return [""] * len(node_names)
    if "animal_ids" not in meta_info:
        return [name.split("_", 1)[0] if "_" in name else "" for name in node_names]
    ids = sorted((str(a) for a in meta_info["animal_ids"] if a), key=len, reverse=True)
    return [next((a for a in ids if name.startswith(a + "_")), "") for name in node_names]


def _build_edge_from_metainfo(
    meta_info: dict,
    device: torch.device,
    n_nodes: int,
    return_local: bool = True,
    return_node_names: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[str]]]:
    """
    Builds:
      - edge_index_global: (E,2) long on device, includes cross-mouse edges (e.g. B_Nose--W_Nose)
      - edge_index_local:  (E_local,2) long on device, excludes cross-mouse edges (within-mouse only)
      - node_names: list[str] length n_nodes in node-axis order (optional)

    Assumes node names are like 'B_Nose', 'W_Tail_base', etc.
    """
    if "node_columns" not in meta_info or "edge_columns" not in meta_info: # pragma: no cover
        raise RuntimeError("meta_info must contain 'node_columns' and 'edge_columns'.")

    node_cols = list(meta_info["node_columns"])
    edge_cols = list(meta_info["edge_columns"])

    # 1) Infer node order from the first n_nodes entries of form (bp, 'x')
    node_names: List[str] = []
    for c in node_cols:
        if isinstance(c, tuple) and len(c) == 2 and c[1] == "x":
            node_names.append(c[0])
            if len(node_names) == n_nodes:
                break

    if len(node_names) != n_nodes: # pragma: no cover
        raise RuntimeError(
            f"Failed to infer {n_nodes} node names from meta_info['node_columns']. Got {len(node_names)}."
        )

    node_to_idx = {name: i for i, name in enumerate(node_names)}

    # 2) Build global edge index 
    pairs = []
    for (u_name, v_name) in edge_cols:
        if u_name not in node_to_idx or v_name not in node_to_idx: # pragma: no cover
            raise RuntimeError(
                f"Edge ({u_name},{v_name}) contains node(s) not found in inferred node list."
            )
        pairs.append((node_to_idx[u_name], node_to_idx[v_name]))

    edge_index_global = torch.tensor(pairs, dtype=torch.long, device=device)

    if not return_local:
        return edge_index_global, None, (node_names if return_node_names else None)

    # 3) Build local/within-mouse edge index from the animal of every node
    keys = _node_animals(node_names, meta_info)  # len N
    # map each node index -> animal id (e.g., B->0, W->1)
    uniq = {k: i for i, k in enumerate(sorted(set(keys)))}
    animal_id = torch.tensor([uniq[k] for k in keys], dtype=torch.long, device=device)  # (N,)

    u = edge_index_global[:, 0]
    v = edge_index_global[:, 1]
    same_animal = (animal_id[u] == animal_id[v])
    edge_index_local = edge_index_global[same_animal]

    return edge_index_global, edge_index_local, (node_names if return_node_names else None)


def _plot_augmentation(x_in: torch.Tensor, x_aug: torch.Tensor): # pragma: no cover
    """
    Plots one random batch element as a row of skeletons over time (top: original, bottom: augmented).
    Uses _plot_augmentation._edge_index if available (set by augmentation functions).
    """
    import matplotlib.pyplot as plt

    edge_index = getattr(_plot_augmentation, "_edge_index", None)

    b = int(torch.randint(0, x_in.size(0), (1,)).item())
    xin = x_in[b, ::4, :, 0:2].detach().cpu()   # (T,N,2)
    xau = x_aug[b, ::4, :, 0:2].detach().cpu()  # (T,N,2)
    T = xin.size(0)

    dx = 2.5  # horizontal offset per frame
    fig, ax = plt.subplots(2, 1, figsize=(min(28, 2.4 * T), 12), sharey=True)

    def draw_row(ax_, X, title):
        for t in range(T):
            off = t * dx
            pts = X[t]  # (N,2)
            xs = pts[:, 0].numpy() + off
            ys = pts[:, 1].numpy()
            ax_.plot(xs, ys, "kx", ms=3)

            if edge_index is not None:
                ei = edge_index.detach().cpu().numpy()
                for (i, j) in ei:
                    ax_.plot([xs[i], xs[j]], [ys[i], ys[j]], "k-", lw=0.8, alpha=0.7)

        ax_.set_title(title)
        ax_.axis("off")

    draw_row(ax[0], xin, "original")
    draw_row(ax[1], xau, "augmented")
    range_min=np.min([plt.xlim(),plt.ylim()])
    range_max=np.max([plt.xlim(),plt.ylim()])
    plt.xlim([range_min,range_max])
    plt.ylim([range_min,range_max])
    plt.tight_layout()
    plt.show()


@dataclass
class RotationPrecomp:
    # Triplets (a,b,c) in a tensor for cheap access
    triplets: torch.Tensor            # (M,3) long, on device
    centers: torch.Tensor             # (M,) long, on device

    # Variable-length node lists, stored as list-of-tensors (each on device)
    branches_a: List[torch.Tensor]    # len M, each (Ka,) long
    branches_c: List[torch.Tensor]    # len M, each (Kc,) long

    # 0 => prefer a-branch, 1 => prefer c-branch, 2 => tie (random at runtime)
    prefer_side: torch.Tensor         # (M,) uint8 on device


def build_rotation_precomp(edge_index: torch.Tensor, n_nodes: int, device: torch.device) -> RotationPrecomp:
    """
    Build triplets and per-triplet branch node sets ONCE.

    This runs Python/CPU graph logic once, but stores results as CUDA tensors (if device is CUDA)
    so the augmentation step doesn't do BFS anymore.
    """
    ei_cpu = edge_index.detach().cpu().tolist()

    # adjacency list on CPU
    adj = [[] for _ in range(n_nodes)]
    for u, v in ei_cpu:
        adj[u].append(v)
        adj[v].append(u)

    # triplets (a,b,c): for each center b, all unordered neighbor pairs (a,c)
    triplets_py: List[Tuple[int,int,int]] = []
    for b in range(n_nodes):
        nb = adj[b]
        if len(nb) < 2:
            continue
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                triplets_py.append((nb[i], b, nb[j]))

    # branch BFS (still CPU, but one-time)
    def branch_nodes(center: int, side: int) -> List[int]:
        seen = {side}
        stack = [side]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v == center or v in seen:
                    continue
                seen.add(v)
                stack.append(v)
        return list(seen)  # excludes center by construction

    branches_a: List[torch.Tensor] = []
    branches_c: List[torch.Tensor] = []
    prefer: List[int] = []

    for (a, b, c) in triplets_py:
        ba = branch_nodes(b, a)
        bc = branch_nodes(b, c)

        branches_a.append(torch.tensor(ba, dtype=torch.long, device=device))
        branches_c.append(torch.tensor(bc, dtype=torch.long, device=device))

        prefer.append(2)

    triplets = torch.tensor(triplets_py, dtype=torch.long, device=device)
    centers = triplets[:, 1].contiguous() if triplets.numel() else torch.empty((0,), dtype=torch.long, device=device)
    prefer_side = torch.tensor(prefer, dtype=torch.uint8, device=device)

    return RotationPrecomp(
        triplets=triplets,
        centers=centers,
        branches_a=branches_a,
        branches_c=branches_c,
        prefer_side=prefer_side,
    )


def _cosine01(u: float) -> float:
    """Cosine ramp from 0 (u <= 0) to 1 (u >= 1)."""
    u = 0.0 if u < 0.0 else 1.0 if u > 1.0 else u
    return 0.5 * (1.0 - math.cos(math.pi * u))


def _shift_negative_weight(epoch: int, num_epochs: int, floor: float = 0.0, start: float = 1.0,
                           decay: Tuple[float, float] = (0.05, 0.45)) -> float:
    """
    Weight of the time-shifted hard negative (first phase of the "schedule", decaying part of "neg_aug"), as fraction
    t = epoch / num_epochs: start for t < decay[0], then log-cosine decay to floor (at least 1e-3) until t = decay[1],
    then floor.
    """
    t = epoch / max(float(num_epochs), 1.0)
    t_a, t_b = decay
    if t < t_a:
        return float(start)
    if t < t_b:
        log_start = math.log(start)
        return math.exp(log_start + _cosine01((t - t_a) / (t_b - t_a)) * (math.log(max(floor, 1e-3)) - log_start))
    return float(floor)


def _temperature_at(contrastive_cfg, temperature: float, epoch: int, num_epochs: int, train: bool = True) -> float:
    """Temperature of the contrastive loss in this epoch (see ContrastiveCfg.temperature_end); validation always uses
    temperature_end, so its loss stays comparable across epochs."""
    end = getattr(contrastive_cfg, "temperature_end", None) if contrastive_cfg is not None else None
    if end is None:
        return float(temperature)
    if not train:
        return float(end)
    schedule = str(contrastive_cfg.temperature_schedule).lower()
    if schedule == "linear":
        u = epoch / max(num_epochs - 1, 1)
    elif schedule == "cycle":
        u = 0.5 * (1.0 - math.cos(2.0 * math.pi * epoch / contrastive_cfg.temperature_cycle_epochs))
    else:  # "ramp": in sync with the decay of the time-shifted hard negatives
        u = _cosine01((epoch / max(float(num_epochs), 1.0) - 0.05) / 0.4)
    return float(temperature * (1.0 - u) + end * u)  # exact at both ends


def _shift_schedule_weight(epoch: int, num_epochs: int) -> float:
    """
    weighting_level of the time-shifted view for shift_view_mode="schedule", as fraction t = epoch / num_epochs (40
    epochs in parentheses):
      [0.00, 0.45)  hard negative, 1.0 decaying to ~0 (see _shift_negative_weight)   (0-17)
      [0.45, 0.55)  off                                                            (18-21)
      [0.55, 0.95)  cosine 0 -> -1, similarity-gated soft positive                 (22-37)
      [0.95, 1.00]  hold -1                                                        (38-39)
    """
    t = epoch / max(float(num_epochs), 1.0)
    t_off, t_c = 0.55, 0.95
    if t < 0.45:
        return _shift_negative_weight(epoch, num_epochs)
    if t < t_off:
        return 0.0
    return -_cosine01((t - t_off) / (t_c - t_off))


def _regression_view_layout(views: List[Tuple[str, int]], weights: Optional[Dict[str, float]]
                            ) -> List[Tuple[str, int, int, float]]:
    """(name, first column, end column, weight) per regression view; views missing in weights weigh 1."""
    layout, start = [], 0
    for name, dim in views:
        layout.append((name, start, start + dim, float((weights or {}).get(name, 1.0))))
        start += dim
    return layout


def _hard_negative_shift_range(contrastive_cfg, window_len: int) -> Tuple[int, int]:
    """Shift range (in frames) of the hard-negative view. Defaults scale with the view: 4-12 for 12 frames."""
    neg_min = contrastive_cfg.aug_neg_min_shift
    neg_max = contrastive_cfg.aug_neg_max_shift
    neg_min = max(1, window_len // 3) if neg_min is None else int(neg_min)
    neg_max = window_len if neg_max is None else int(neg_max)
    if not 1 <= neg_min <= neg_max:
        raise ValueError(f"Need 1 <= aug_neg_min_shift <= aug_neg_max_shift, got {neg_min} and {neg_max}.")
    return neg_min, neg_max


def _augment_time_shift(
    x: torch.Tensor,             # (B,T_full,N,3)
    edge_index: torch.Tensor,    # (E,2) (not used here, kept for signature consistency / plotting)
    window_len: Optional[int] = None,
    min_shift: int = 1,
    max_shift: int = 3,
    p: Union[float, torch.Tensor] = 0.8,  # or (B,) per sample
    plot: bool = False,
    return_shift: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns a window slice of length `window_len` (default T_full//2) from the middle of the full window.
    If triggered (probability p, per sample if p is a tensor), shifts the slice start by +/- U[min_shift, max_shift] (per sample).
    Shift is consistent across the whole window (no frame-to-frame jitter).
    With return_shift, also returns the applied shift per sample (after clipping at the window edges).
    """
    B, T = x.shape[0], x.shape[1]
    if window_len is None:
        window_len = T // 2
    window_len = min(max(window_len, 1), T)
    base = (T - window_len) // 2

    # vvvvv sample shifts per sample vvvvv
    apply = (torch.rand(B, device=x.device) < p)

    mag = torch.randint(min_shift, max_shift + 1, (B,), device=x.device)     # (B,)
    sgn = (torch.randint(0, 2, (B,), device=x.device) * 2 - 1)               # (B,) in {-1,+1}
    shift = mag * sgn
    shift = shift * apply.long()  # (B,) zero if not applied

    start = base + shift
    start = start.clamp(0, T - window_len)  # keep valid
    # <^^^^ sample shifts <^^^^

    x_cut = slice_time_per_sample(x, start, window_len)

    if plot: # pragma: no cover
        # show what changed (note: this plots only the cut windows)
        _plot_augmentation._edge_index = edge_index
        _plot_augmentation(slice_time_per_sample(x, (torch.ones([B],device=x.device)*(T - window_len) // 2).int(), window_len), x_cut)

    if return_shift:
        return x_cut, start - base
    return x_cut


def _augment_angle_rotations(
    x: torch.Tensor,             # (B,T,N,3)
    edge_index: torch.Tensor,    # (E,2)
    rot_precomp: RotationPrecomp,
    n_rot: int = 3,
    max_rot: float = 30.0,
    p: float = 0.5,
    plot: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly apply up to n_rot joint-like rotations (consistent across time per sample).
    Branch selection is done by a graph-cut rule:
      - For a center b and neighbor side s, rotate the connected component reachable from s
        when traversal through b is forbidden.
    This yields more realistic articulated rotations (e.g., center rotating head/tail as a unit).

    Notes on speed:
      - n_rot is small (<=3), so small Python loops are fine.
      - Rotations are vectorized across (B,T,...) with Torch ops.
    """
    B, T, N, _ = x.shape
    M = int(rot_precomp.triplets.shape[0])
    if n_rot <= 0 or max_rot <= 0.0 or p <= 0.0 or M == 0:
        return x

    x_aug = x.clone()
    coords = x_aug[..., 0:2]  # (B,T,N,2)

    apply = (torch.rand(B, device=x.device) < p).to(x.dtype)  # (B,)
    max_rad = float(max_rot) * math.pi / 180.0

    # choose up to n_rot triplets with unique centers (still a tiny Python loop)
    perm = torch.randperm(M, device=x.device)
    chosen_idx = []
    center_count = torch.zeros(N, dtype=torch.int, device=x.device)
    
    # NOTE: this .tolist() is small (M is small for N=11), but you could avoid it later if needed
    for k in perm.tolist():
        b0 = int(rot_precomp.centers[k].item())
        if center_count[b0] >= 2:
            continue
        center_count[b0] += 1
        chosen_idx.append(k)
        if len(chosen_idx) >= n_rot:
            break

    for k in chosen_idx:
        a0, b0, c0 = rot_precomp.triplets[k].tolist()

        pref = int(rot_precomp.prefer_side[k].item())
        if pref == 0:
            rot_nodes = rot_precomp.branches_a[k]
        elif pref == 1:
            rot_nodes = rot_precomp.branches_c[k]
        else:
            # tie
            rot_nodes = rot_precomp.branches_a[k] if torch.rand((), device=x.device) < 0.5 else rot_precomp.branches_c[k]

        if rot_nodes.numel() == 0:
            continue

        theta = (torch.rand(B, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * max_rad
        theta = theta * apply  # (B,)

        cos_t = torch.cos(theta).view(B, 1, 1)
        sin_t = torch.sin(theta).view(B, 1, 1)

        pivot = coords[:, :, b0, :].unsqueeze(2)                  # (B,T,1,2)
        pts = coords.index_select(dim=2, index=rot_nodes)         # (B,T,K,2)
        rel = pts - pivot                                         # (B,T,K,2)

        rx = rel[..., 0] * cos_t - rel[..., 1] * sin_t
        ry = rel[..., 0] * sin_t + rel[..., 1] * cos_t
        new_pts = torch.stack([rx, ry], dim=-1) + pivot           # (B,T,K,2)

        coords[:, :, rot_nodes, :] = new_pts

    x_aug[..., 0:2] = coords

    if plot: # pragma: no cover
        _plot_augmentation._edge_index = edge_index
        _plot_augmentation(x, x_aug)

    return x_aug


def _augment_noise_xys(
    x: torch.Tensor,             # (B,T,N,3)
    edge_index: torch.Tensor,    # (E,2)
    sigma: float = 0.03,
    p: float = 0.5,
    plot: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Add Gaussian noise per bodypart (per sample), consistent across the window:
      - For each (sample, node), choose axis in {x,y} and add a random offset to that axis.
      - Also add random offset to speed channel.
    Recomputes a from x after augmentation.
    """
    if sigma <= 0.0 or p <= 0.0:
        return x

    B, T, N, F = x.shape
    x_aug = x.clone()

    # vvvvv VECTORIZED per-node offsets (no python loop) vvvvv
    apply = (torch.rand(B, device=x.device) < p).to(x.dtype)          # (B,)
    apply_bn = apply.view(B, 1).expand(B, N)                           # (B,N)

    # For each (B,N) choose whether to perturb x or y
    axis = torch.randint(0, 2, (B, N), device=x.device)                # (B,N), 0=x 1=y

    # One offset per (B,N), constant over time
    offset_xy = sigma * torch.randn((B, N), device=x.device, dtype=x.dtype) * apply_bn  # (B,N)
    dx = offset_xy * (axis == 0).to(x.dtype)                            # (B,N)
    dy = offset_xy * (axis == 1).to(x.dtype)                            # (B,N)

    # Speed offsets per (B,N)
    ds = sigma * torch.randn((B, N), device=x.device, dtype=x.dtype) * apply_bn         # (B,N)

    # Broadcast across time
    x_aug[:, :, :, 0] = x_aug[:, :, :, 0] + dx.view(B, 1, N)            # <----
    x_aug[:, :, :, 1] = x_aug[:, :, :, 1] + dy.view(B, 1, N)            # <----
    x_aug[:, :, :, 2] = x_aug[:, :, :, 2] + ds.view(B, 1, N)            # <----

    if plot: # pragma: no cover
        _plot_augmentation._edge_index = edge_index  # <----
        _plot_augmentation(x, x_aug)                 # <----

    return x_aug


def _augment_linear_interpolate_segments(
    x: torch.Tensor,             # (B,T,N,3)
    edge_index: torch.Tensor,    # (E,2)
    min_len: int = 5,
    max_len: int = 15,
    p: float = 0.3,
    plot: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Replace one random contiguous segment (length <= max_len) with linear interpolation, per sample with prob p.
    Applies to x, y and speed; an imputation mask (fourth channel) keeps its original values, so the interpolated
    segment is not marked as imputed. Recomputes a from x after augmentation.
    """
    if max_len <= 0 or p <= 0.0:
        return x

    B, T = x.size(0), x.size(1)
    if T < 3:
        return x

    x_aug = x.clone()

    device = x.device
    dtype = x_aug.dtype

    apply = (torch.rand(B, device=device) < p)  # (B,)

    # Sample L per sample (even for non-applied; we mask later)
    L = torch.randint(min_len, max_len + 1, (B,), device=device)  # (B,)

    # Need endpoints at (t0-1) and (t0+L) within [0, T-1]
    # -> t0 in [1, T-L-1]  (inclusive) => randint(1, T-L) (exclusive high)
    t0_max = (T - L).clamp_min(2)  # ensure high>=2 so randint(1, high) is valid
    # torch.randint doesn't support per-element highs directly; sample uniform and mod safely:
    # We'll sample from a generous range then clamp.
    t0 = torch.randint(1, T - 1, (B,), device=device)  # provisional
    t0 = torch.minimum(t0, (T - L - 1).clamp_min(1))   # enforce t0 <= T-L-1

    t_start = t0 - 1                 # (B,)
    t_end = t0 + L                   # (B,)

    # Gather endpoints: (B,N,3)
    b_idx = torch.arange(B, device=device)
    start = x_aug[b_idx, t_start]    # (B,N,3)
    end = x_aug[b_idx, t_end]      # (B,N,3)

    # Build mask over time: frames to replace are t0..t0+L-1
    tt = torch.arange(T, device=device).view(1, T)                    # (1,T)
    t0v = t0.view(B, 1)                                                # (B,1)
    Lv = L.view(B, 1)                                                 # (B,1)
    mask = (tt >= t0v) & (tt < (t0v + Lv)) & apply.view(B, 1)          # (B,T)

    # Alpha for each t in the segment: alpha = (t - (t0-1)) / (L+1)
    denom = (Lv + 1).to(dtype)                                         # (B,1)
    alpha = ((tt.to(dtype) - (t0v.to(dtype) - 1.0)) / denom)           # (B,T)
    alpha = alpha.clamp(0.0, 1.0)

    # Interpolated frames: (B,T,N,3)
    start_e = start.unsqueeze(1)                                       # (B,1,N,3)
    end_e = end.unsqueeze(1)                                         # (B,1,N,3)
    alpha_e = alpha.unsqueeze(-1).unsqueeze(-1)                        # (B,T,1,1)
    interp = (1.0 - alpha_e) * start_e + alpha_e * end_e              # (B,T,N,3)

    # Apply only on masked frames, not to the imputation mask
    interp[..., 3:] = x_aug[..., 3:]
    x_aug = torch.where(mask.unsqueeze(-1).unsqueeze(-1), interp, x_aug)
    # <^^^^ VECTORIZED interpolation <^^^^

    if plot: # pragma: no cover
        _plot_augmentation._edge_index = edge_index  # <----
        _plot_augmentation(x, x_aug)                 # <----

    return x_aug


def _augment_node_drop(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    min_drop: int = 1,
    max_drop: int = 2,
    p: float = 0.3,
    plot: bool = False,
) -> torch.Tensor:
    if max_drop <= 0 or p <= 0.0:
        return x

    B, T, N = x.shape[:3]
    if N <= 1:
        return x

    max_drop = min(max_drop, N - 1)
    min_drop = min(min_drop, max_drop)

    # Displaces x, y and speed; an imputation mask (fourth channel) keeps its values, as the moved body parts simulate
    # confident wrong detections
    x_aug = x.clone()
    x = x[..., :3]
    F = 3  # (x, y, speed) are displaced as one 3D point
    device, dtype = x.device, x.dtype
    eps = 1e-8
    jitter_scale = 0.1

    apply = torch.rand(B, device=device) < p
    num_drop = torch.randint(min_drop, max_drop + 1, (B,), device=device)
    num_drop = torch.clamp(num_drop * apply.long(), max=N - 1)

    rand_order = torch.argsort(torch.rand(B, N, device=device), dim=1)
    K = max_drop
    drop_nodes = rand_order[:, :K]                                      # (B, K)
    valid = torch.arange(K, device=device).unsqueeze(0) < num_drop.unsqueeze(1)  # (B, K)

    centers = x.mean(dim=2)                                             # (B, T, 3)
    r_max = (x - centers.unsqueeze(2)).norm(dim=-1).amax(dim=2)         # (B, T)
    max_rad = 2.0 * r_max                                               # (B, T)

    base_dir = torch.randn(B, K, 3, device=device, dtype=dtype)
    base_dir = base_dir / (base_dir.norm(dim=-1, keepdim=True) + eps)
    base_frac = (torch.rand(B, K, 1, device=device, dtype=dtype) ** (1.0 / 3.0)) * 2.0

    anchor = centers.unsqueeze(2) + base_dir.unsqueeze(1) * (
        base_frac.unsqueeze(1) * r_max[:, :, None, None]
    )                                                                   # (B, T, K, 3)

    j_dir = torch.randn(B, T, K, 3, device=device, dtype=dtype)
    j_dir = j_dir / (j_dir.norm(dim=-1, keepdim=True) + eps)
    j_rad = (torch.rand(B, T, K, 1, device=device, dtype=dtype) ** (1.0 / 3.0)) * (
        jitter_scale * r_max[:, :, None, None]
    )
    new_pos = anchor + j_dir * j_rad

    rel = new_pos - centers.unsqueeze(2)
    rel_norm = rel.norm(dim=-1, keepdim=True)
    scale = torch.minimum(torch.ones_like(rel_norm), max_rad[:, :, None, None] / (rel_norm + eps))
    new_pos = centers.unsqueeze(2) + rel * scale

    index = drop_nodes[:, None, :, None].expand(B, T, K, F)
    orig_at = x_aug[..., :3].gather(2, index)
    src = torch.where(valid[:, None, :, None], new_pos, orig_at)
    x_aug[..., :3] = x_aug[..., :3].scatter(2, index, src)

    if plot:  # pragma: no cover
        _plot_augmentation._edge_index = edge_index
        _plot_augmentation(x, x_aug)

    return x_aug


def _augment_tracking_noise(
    x: torch.Tensor,
    p_gap: float = 0.0,
    gap_min: int = 3,
    gap_max: int = 15,
    p_jitter: float = 0.0,
    jitter_sigma: float = 0.03,
    p_spike: float = 0.0,
    spike_size: Tuple[float, float] = (0.25, 1.5),
) -> torch.Tensor:
    """Pose-tracking errors on body parts (B, T, N, F >= 3: x, y, speed, (imputation mask)), each per window with its
    probability; sizes in body lengths (twice the mean largest distance of a body part from the window's centroid):
      - gaps (p_gap): one body part follows a straight line over gap_min-gap_max frames (what the imputation makes of an
        untracked stretch; marked in the imputation mask if there is one)
      - jitter (p_jitter): independent Gaussian noise per frame and body part, sd jitter_sigma
      - spikes (p_spike): 1-3 body parts jump by spike_size (min, max) for 1-2 frames and come back
    The speed channel follows the moved positions: it changes by c * (new - old frame-to-frame distance), c the slope
    of the speed channel on the frame-to-frame distance in the batch (both are scaled versions of the same movement)."""
    B, T, N = x.shape[:3]
    if T < 3 or N < 1 or not (p_gap > 0 or p_jitter > 0 or p_spike > 0):
        return x
    device, dtype = x.device, x.dtype
    out = x.clone()
    pos = out[..., :2]  # view: changed in place
    old = x[..., :2]
    centroid = old.mean(dim=2, keepdim=True)
    body = (2 * (old - centroid).norm(dim=-1).amax(dim=2).mean(dim=1)).clamp_min(1e-6)  # (B,) body length
    b_idx, tt = torch.arange(B, device=device), torch.arange(T, device=device)

    def move(part, frames, values):  # set pos[b, t, part[b]] = values (B, T, 2) where frames (B, T)
        rows, cols, parts = b_idx[:, None].expand(B, T), tt[None, :].expand(B, T), part[:, None].expand(B, T)
        current = pos[rows, cols, parts]
        pos[rows, cols, parts] = torch.where(frames[..., None], values, current)

    if p_gap > 0 and gap_max >= 1:
        apply = torch.rand(B, device=device) < p_gap
        length = torch.randint(int(gap_min), int(gap_max) + 1, (B,), device=device).clamp(1, T - 2)
        start = 1 + (torch.rand(B, device=device) * (T - length - 1).to(dtype)).long()  # frames start..start+length-1
        part = torch.randint(0, N, (B,), device=device)
        before, after = pos[b_idx, start - 1, part], pos[b_idx, start + length, part]  # (B, 2)
        alpha = ((tt[None, :] - (start[:, None] - 1)).to(dtype) / (length[:, None] + 1).to(dtype)).clamp(0, 1)
        line = before[:, None, :] + alpha[..., None] * (after - before)[:, None, :]
        frames = apply[:, None] & (tt[None, :] >= start[:, None]) & (tt[None, :] < (start + length)[:, None])
        move(part, frames, line)
        if out.shape[-1] > 3:  # imputation mask: these frames count as imputed
            mask = out[..., 3]
            rows, cols, parts = b_idx[:, None].expand(B, T), tt[None, :].expand(B, T), part[:, None].expand(B, T)
            mask[rows, cols, parts] = torch.where(frames, torch.ones_like(mask[rows, cols, parts]), mask[rows, cols, parts])
    if p_jitter > 0 and jitter_sigma > 0:
        apply = (torch.rand(B, device=device) < p_jitter).to(dtype)
        pos += torch.randn_like(pos) * (jitter_sigma * body * apply)[:, None, None, None]
    if p_spike > 0:
        apply = torch.rand(B, device=device) < p_spike
        for k in range(3):  # one spike per chosen window, a second and a third with probability 0.5 each
            use = apply & ((k == 0) | (torch.rand(B, device=device) < 0.5))
            part = torch.randint(0, N, (B,), device=device)
            first = torch.randint(0, T, (B,), device=device)
            length = torch.randint(1, 3, (B,), device=device)
            size = (spike_size[0] + (spike_size[1] - spike_size[0]) * torch.rand(B, device=device, dtype=dtype)) * body
            angle = 2 * math.pi * torch.rand(B, device=device, dtype=dtype)
            jump = torch.stack([size * torch.cos(angle), size * torch.sin(angle)], dim=1)  # (B, 2)
            frames = use[:, None] & (tt[None, :] >= first[:, None]) & (tt[None, :] < (first + length)[:, None])
            current = pos[b_idx[:, None].expand(B, T), tt[None, :].expand(B, T), part[:, None].expand(B, T)]
            move(part, frames, current + jump[:, None, :])
    # speed channel: slope of the stored speed on the frame-to-frame distance, applied to the changed distances
    d_old = (old[:, 1:] - old[:, :-1]).norm(dim=-1)  # (B, T-1, N)
    d_new = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1)
    speed = x[:, 1:, :, 2]
    dc, sc = d_old - d_old.mean(), speed - speed.mean()
    slope = ((dc * sc).sum() / dc.pow(2).sum().clamp_min(1e-12)).clamp_min(0)
    out[:, 1:, :, 2] = speed + slope * (d_new - d_old)
    return out


def _tracking_noise_kwargs(contrastive_cfg) -> dict:
    """The pose-tracking error settings of a ContrastiveCfg for _make_augmented_view (off for configs without them)."""
    return dict(
        p_gap=float(getattr(contrastive_cfg, "aug_p_gap", 0.0) or 0.0),
        gap_min=int(getattr(contrastive_cfg, "aug_gap_min", 3)),
        gap_max=int(getattr(contrastive_cfg, "aug_gap_max", 15)),
        p_jitter=float(getattr(contrastive_cfg, "aug_p_jitter", 0.0) or 0.0),
        jitter_sigma=float(getattr(contrastive_cfg, "aug_jitter_sigma", 0.03)),
        p_spike=float(getattr(contrastive_cfg, "aug_p_spike", 0.0) or 0.0),
        spike_size=tuple(getattr(contrastive_cfg, "aug_spike_size", (0.25, 1.5))),
    )


def _augment_mask_drop(x: torch.Tensor, p: float = 0.0) -> torch.Tensor:
    """Zero the imputation mask (fourth node channel) of whole windows with probability p per sample, i.e. "all
    positions tracked", so that the embedding cannot rely on the mask alone. No-op without a mask."""
    if p <= 0.0 or x.shape[-1] < 4:
        return x
    x_aug = x.clone()
    x_aug[torch.rand(x.shape[0], device=x.device) < p, :, :, 3] = 0.0
    return x_aug


def _augment_full_rotation(  # pragma: no cover (suspected unused, 2026-11)
    x: torch.Tensor,             # (B,T,N,3)
    edge_index: torch.Tensor,    # only used for plotting
    max_rot: float = 30.0,
    p: float = 0.5,
    plot: bool = False,
) -> torch.Tensor:
    """
    Rotate the entire graph (all nodes) by a single angle per sample (constant over time).
    Rotation is applied around the per-frame centroid (keeps the skeleton "in place").
    """
    if max_rot <= 0.0 or p <= 0.0:
        return x
    B = x.size(0)
    x_aug = x.clone()
    apply = (torch.rand(B, device=x.device) < p).to(x.dtype)  # (B,)
    theta = (torch.rand(B, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * (max_rot * math.pi / 180.0)
    theta = theta * apply
    cos_t = torch.cos(theta).view(B, 1, 1, 1)  # (B,1,1,1)
    sin_t = torch.sin(theta).view(B, 1, 1, 1)
    coords = x_aug[..., 0:2]                    # (B,T,N,2)
    pivot = coords.mean(dim=2, keepdim=True)    # (B,T,1,2)
    rel = coords - pivot                        # (B,T,N,2)
    rx = rel[..., 0:1] * cos_t - rel[..., 1:2] * sin_t
    ry = rel[..., 0:1] * sin_t + rel[..., 1:2] * cos_t
    coords = torch.cat([rx, ry], dim=-1) + pivot
    x_aug[..., 0:2] = coords
    if plot:
        _plot_augmentation._edge_index = edge_index
        _plot_augmentation(x, x_aug)
    return x_aug


@contextmanager
def _batchnorm_eval(model: nn.Module):
    """Within the context, BatchNorm layers normalize with their running statistics (as at inference) and do not update
    them; all other layers keep their mode. Gradients still flow."""
    layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    modes = [m.training for m in layers]
    for m in layers:
        m.eval()
    try:
        yield
    finally:
        for m, mode in zip(layers, modes):
            m.train(mode)


def _negative_augmentation(
    x: torch.Tensor,                 # (B,T_full,N,3)
    window_len: int,
    animal_nodes: List[torch.Tensor],
    types: Tuple[str, ...] = ("offset", "rotation", "shuffle"),
    offset: Tuple[int, int] = (5, 15),
    rotation: Tuple[float, float] = (90.0, 180.0),
    block_len: Tuple[int, int] = (3, 8),
    edge_index: Optional[torch.Tensor] = None,  # only used for plotting
    plot: bool = False,
) -> torch.Tensor:
    """
    Negative view of the same windows: per sample one of the types, applied to the full window (its centre crop is the
    negative). plot=True shows the centre crop of one random window before and after. The poses and animals stay, the dynamics or the interaction break, so the static pose alone cannot tell
    the negative from the positive.
      "offset":   one random animal shifted in time against the others by +/- U[offset] frames (clipped to the room
                  around the centre crop)
      "rotation": the animal that is not the coordinate reference (largest variance of its mean position) rotated about
                  its per-frame centre by +/- U[rotation] degrees
      "shuffle":  the centre crop cut into blocks of U[block_len] frames, put together in random order
    Offset and rotation are skipped with a single animal. Speeds stay with their frames and nodes.
    """
    B, T, N, _ = x.shape
    device = x.device
    base = (T - window_len) // 2
    types = [t for t in types if t == "shuffle" or len(animal_nodes) > 1]
    if not types:
        raise ValueError("Negative augmentations \"offset\" and \"rotation\" need two or more animals; add \"shuffle\".")
    out = x.clone()
    choice = torch.randint(len(types), (B,), device=device)
    rows = torch.arange(B, device=device)

    for k, kind in enumerate(types):
        sel = rows[choice == k]
        n = sel.numel()
        if n == 0:
            continue
        xs = x[sel]
        sign = torch.randint(0, 2, (n,), device=device) * 2 - 1

        if kind == "offset":
            lo, hi = min(offset[0], max(base, 1)), min(offset[1], max(base, 1))
            shift = torch.randint(lo, hi + 1, (n,), device=device) * sign
            frames = (torch.arange(T, device=device)[None, :] + shift[:, None]).clamp(0, T - 1)  # (n,T)
            shifted = xs[torch.arange(n, device=device)[:, None], frames]                         # (n,T,N,3)
            animal = torch.randint(len(animal_nodes), (n,), device=device)
            node_mask = torch.zeros(n, N, dtype=torch.bool, device=device)
            for a_i, nodes in enumerate(animal_nodes):
                node_mask[animal == a_i] |= torch.isin(torch.arange(N, device=device), nodes)
            out[sel] = torch.where(node_mask[:, None, :, None], shifted, xs)

        elif kind == "rotation":
            spread = torch.stack([x[..., nodes, :2].mean(dim=2).var(dim=(0, 1)).sum() for nodes in animal_nodes])
            nodes = animal_nodes[int(spread.argmax())]
            angle = torch.empty(n, device=device).uniform_(*rotation) * sign * (math.pi / 180.0)
            cos, sin = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
            pts = xs[:, :, nodes, :2]
            centre = pts.mean(dim=2, keepdim=True)
            rel = pts - centre
            rotated = torch.stack([cos * rel[..., 0] - sin * rel[..., 1], sin * rel[..., 0] + cos * rel[..., 1]], dim=-1)
            xs = xs.clone()
            xs[:, :, nodes, :2] = rotated + centre
            out[sel] = xs

        else:  # shuffle: blocks of the centre crop in random order (never the original order)
            W = window_len
            lengths = torch.randint(block_len[0], block_len[1] + 1, (n, W), device=device)
            ends = lengths.cumsum(dim=1)                                                        # (n,K) sorted
            t = torch.arange(W, device=device).expand(n, W).contiguous()
            block = torch.searchsorted(ends, t, right=True)                                     # (n,W) block of frame
            rank = torch.rand(n, W, device=device).argsort(dim=1).argsort(dim=1)                # random block order
            order = (rank.gather(1, block) * W + t).argsort(dim=1)
            same = (order == t).all(dim=1)
            if same.any():  # random order happened to be the original one: reverse the blocks instead
                order[same] = ((W - rank[same].gather(1, block[same])) * W + t[same]).argsort(dim=1)
            crop = xs[:, base:base + W]
            xs = xs.clone()
            xs[:, base:base + W] = crop[torch.arange(n, device=device)[:, None], order]
            out[sel] = xs

    if plot: # pragma: no cover
        # show what changed (note: this plots only the centre crops, i.e. the negative before further augmentations)
        _plot_augmentation._edge_index = edge_index
        _plot_augmentation(x[:, base:base + window_len], out[:, base:base + window_len])
    return out


def _make_augmented_view(
    x: torch.Tensor,   # (B,T,N,3)
    a: torch.Tensor,   # (B,T,E,1)
    edge_index: torch.Tensor,
    window_len: int,
    rot_precomp: RotationPrecomp,
    min_shift: int = 1,
    max_shift: int = 6,
    p_shift: Union[float, torch.Tensor] = 0.8,  # or (B,) per sample
    n_rot: int =3,
    max_rot: int = 30, 
    p_rot: float = 0.7,
    max_interp: int = 6,
    min_interp: int = 5,
    p_interp: float = 0.6,
    noise_sigma: float = 0.02,
    p_noise: float = 1.0,
    node_drop_min: float = 1,
    node_drop_max: float = 2,
    p_node_drop: float = 0.4,
    p_mask_drop: float = 0.0,
    return_shift: bool = False,
    n_social: int = 0,
    p_gap: float = 0.0,
    gap_min: int = 3,
    gap_max: int = 15,
    p_jitter: float = 0.0,
    jitter_sigma: float = 0.03,
    p_spike: float = 0.0,
    spike_size: Tuple[float, float] = (0.25, 1.5),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Produce augmented (x_aug, a_aug). a_aug is recomputed from x_aug, then affine-matched to a.
    With return_shift, also returns the time shift per sample (frames, relative to the window center).
    n_social: the last n_social nodes are social context nodes (per-animal datasets); they are shifted in time and
    interpolated with the body parts, but not rotated, jittered or displaced (they are no positions).
    p_gap ... spike_size: pose-tracking errors on the body parts (_augment_tracking_noise), off by default.
    """
    x_aug_raw = x

    x_aug, shift = _augment_time_shift(
        x_aug_raw, edge_index, window_len, min_shift=min_shift, max_shift=max_shift, p=p_shift, plot=False, return_shift=True
    )
    #x_aug = _augment_full_rotation(x_aug, edge_index, max_rot=180, p=0.5, plot=False)
    n_body = x_aug.shape[2] - n_social
    x_body, x_social = x_aug[:, :, :n_body], x_aug[:, :, n_body:]
    x_body = _augment_angle_rotations(x_body, edge_index, rot_precomp, n_rot=n_rot, max_rot=max_rot, p=p_rot, plot=False)
    x_aug = torch.cat([x_body, x_social], dim=2) if n_social else x_body
    x_aug = _augment_linear_interpolate_segments(x_aug, edge_index, min_len=min_interp, max_len=max_interp, p=p_interp, plot=False)
    x_body, x_social = x_aug[:, :, :n_body], x_aug[:, :, n_body:]
    x_body = _augment_noise_xys(x_body, edge_index, sigma=noise_sigma, p=p_noise, plot=False)
    x_body = _augment_tracking_noise(x_body, p_gap=p_gap, gap_min=gap_min, gap_max=gap_max, p_jitter=p_jitter,
                                     jitter_sigma=jitter_sigma, p_spike=p_spike, spike_size=spike_size)
    x_body = _augment_node_drop(x_body, edge_index, min_drop=node_drop_min, max_drop=node_drop_max, p=p_node_drop, plot=False)
    x_aug = torch.cat([x_body, x_social], dim=2) if n_social else x_body
    x_aug = _augment_mask_drop(x_aug, p=p_mask_drop)

    a_aug = recompute_edges(x_aug, edge_index) 

    if return_shift:
        return x_aug, a_aug, shift
    return x_aug, a_aug


import matplotlib.pyplot as plt

def plot_mined_pairs(  # pragma: no cover (suspected unused, 2026-11, debug plot)
    x1: torch.Tensor,                  # (B,T,N,3) view1 windows (e.g., center or aug view A)
    x2: torch.Tensor,                  # (B,T,N,3) view2 windows (e.g., aug view B)
    z1: torch.Tensor,                  # (B,D) embeddings for x1 (the same ones used in loss)
    z2: torch.Tensor,                  # (B,D) embeddings for x2 (the same ones used in loss)
    edge_index: Optional[torch.Tensor] = None,
    anchor_idx: Optional[int] = None,  # if None, random anchor
    top_m_pos: int = 1,
    mutual: bool = True,
    sim_threshold: Optional[float] = 0.9,  # raw cosine threshold (NOT /T)
    show_top_neg: int = 3,             # show K most similar negatives
    frame_stride: int = 4,
    dx: float = 2.5,
    title_prefix: str = "",
):
    """
    Visualize, for one anchor i:
      - anchor sample from view1
      - its paired positive (i in view2)
      - extra positives mined by top-m (optionally mutual + threshold)
      - top negatives (hardest negatives)
    and annotate each with cosine similarity z1[i]·z2[j].

    Assumes cosine similarity with L2-normalized embeddings as in your NCE setup.
    """

    assert x1.ndim == 4 and x2.ndim == 4, "x1/x2 must be (B,T,N,3)"
    B = x1.size(0)
    device = z1.device

    # choose anchor
    if anchor_idx is None:
        anchor_idx = int(torch.randint(0, B, (1,), device=device).item())
    i = anchor_idx

    # ensure normalized for cosine
    z1n = F.normalize(z1, dim=1)
    z2n = F.normalize(z2, dim=1)

    # cosine sim matrix (B,B)
    sim = z1n @ z2n.t()

    # build mined mask (same idea as your nce_loss_pt)
    m = max(0, min(int(top_m_pos), B - 1))
    diag_mask = torch.eye(B, dtype=torch.bool, device=device)

    mined_mask = torch.zeros((B, B), dtype=torch.bool, device=device)
    if m > 0:
        cand = sim.clone()
        cand.fill_diagonal_(-1e9)
        topk_idx = torch.topk(cand, k=m, dim=1, largest=True).indices  # (B,m)
        mined_mask.scatter_(1, topk_idx, True)

        if mutual:
            mined_mask = mined_mask & mined_mask.t()

        if sim_threshold is not None:
            mined_mask = mined_mask & (sim >= float(sim_threshold))

    pos_mask = diag_mask | mined_mask
    neg_mask = ~pos_mask

    # indices for this anchor row
    paired_j = i
    extra_pos_js = torch.where(mined_mask[i])[0]
    neg_js = torch.where(neg_mask[i])[0]

    # pick hardest negatives (highest similarity among negatives)
    if neg_js.numel() > 0 and show_top_neg > 0:
        neg_sims = sim[i, neg_js]
        k = min(show_top_neg, neg_js.numel())
        topneg_rel = torch.topk(neg_sims, k=k, largest=True).indices
        top_neg_js = neg_js[topneg_rel]
    else:
        top_neg_js = torch.empty((0,), dtype=torch.long, device=device)

    # helper to draw one sequence as a row of skeletons over time
    def draw_seq(ax, X, row_title: str):
        # X: (T,N,2) on CPU
        T = X.size(0)
        for t in range(T):
            off = t * dx
            pts = X[t]  # (N,2)
            xs = pts[:, 0].numpy() + off
            ys = pts[:, 1].numpy()
            ax.plot(xs, ys, "kx", ms=3)

            if edge_index is not None:
                ei = edge_index.detach().cpu().numpy()
                for (u, v) in ei:
                    ax.plot([xs[u], xs[v]], [ys[u], ys[v]], "k-", lw=0.8, alpha=0.7)

        ax.set_title(row_title)
        ax.axis("off")

    # build list of rows to plot
    rows = []

    # anchor view1
    rows.append(("anchor view1", x1[i]))

    # paired positive view2
    s_pair = float(sim[i, paired_j].item())
    rows.append((f"paired pos view2 (j={paired_j}, cos={s_pair:.3f})", x2[paired_j]))

    # extra positives
    for j in extra_pos_js.tolist():
        s = float(sim[i, j].item())
        rows.append((f"extra POS view2 (j={j}, cos={s:.3f})", x2[j]))

    # hard negatives
    for j in top_neg_js.tolist():
        s = float(sim[i, j].item())
        rows.append((f"hard NEG view2 (j={j}, cos={s:.3f})", x2[j]))

    # plot
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, 1, figsize=(min(28, 2.4 * (x1.size(1)//frame_stride + 1)), 4.8 * nrows), sharey=True)
    if nrows == 1:
        axes = [axes]

    for ax, (rt, xbt) in zip(axes, rows):
        Xin = xbt[::frame_stride, :, 0:2].detach().cpu()  # (T',N,2)
        draw_seq(ax, Xin, rt)

    fig.suptitle(
        f"{title_prefix} anchor i={i} | m={m} | mutual={mutual} | thr={sim_threshold} | extra_pos={len(extra_pos_js)}",
        y=0.995
    )
    plt.tight_layout()
    plt.show()
    return fig

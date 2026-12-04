"""
Model losses
"""
# @author NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

from typing import Any, NewType, Tuple, Dict, Optional, Callable

import math


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


import deepof.clustering.model_utils_new
from deepof.clustering.model_utils_new import CommonFitCfg, TurtleTeacherCfg, VaDECfg, ContrastiveCfg 



# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)


#########################
### CONTRASTIVE LOSSES
#########################


def select_contrastive_loss_pt(
    history: torch.Tensor,
    future: torch.Tensor,
    shift: Optional[torch.Tensor],  # time-shifted view, used by nce / vamp2 / softclt / lejepa
    similarity: str,
    loss_fn: str = "nce",
    temperature: float = 0.1,
    tau: float = 0.1,
    beta: float = 0.1,
    elimination_topk: float = 0.1,
    vicreg_lambda_inv: float = 25.0,
    vicreg_lambda_var: float = 25.0,
    vicreg_lambda_cov: float = 0.5,
    vicreg_gamma: float = 1.0,
    vicreg_eps: float = 1e-4,
    top_m_pos: int = 0,
    sim_threshold: float = 0.9,
    weighting_level: float = 0.0,
    shift_weights: Optional[torch.Tensor] = None,
    valid_shift: Optional[torch.Tensor] = None,
    vamp2_eps: float = 1e-2,
    softclt_targets: Optional[torch.Tensor] = None,
    softclt_shift_targets: Optional[torch.Tensor] = None,
    softclt_topk: int = 5,
    softclt_inst_alpha: float = 0.5,
    softclt_temp_weight: float = 0.5,
    softclt_shift_dt: Optional[torch.Tensor] = None,
    soft_temporal_tau: float = 0.1,
    lejepa_pred: Optional[torch.Tensor] = None,
    lejepa_lambda: float = 0.05,
    lejepa_slices: int = 256,
    lejepa_knots: int = 17,
    lejepa_t_max: float = 3.0,
) -> Tuple[torch.Tensor, Any, Any, Any]:
    """Returns (loss, term1, term2, term3); vicreg: (invariance, variance, covariance), others: (pos, neg, debug or None)."""
    sim_fn = _SIMILARITIES[similarity]

    if loss_fn == "nce":
        return nce_loss_pt(history, future, shift, sim_fn, temperature, weighting_level=weighting_level,
                           shift_weights=shift_weights)
        #return nce_loss_pt_old(history, future, sim_fn, temperature)
    elif loss_fn == "dcl":
        return dcl_loss_pt(history, future, sim_fn, temperature, debiased=True, tau_plus=tau)
    elif loss_fn == "fc":
        return fc_loss_pt(history, future, sim_fn, temperature, elimination_topk=elimination_topk)
    elif loss_fn == "hard_dcl":
        return hard_loss_pt(history, future, sim_fn, temperature, beta=beta, debiased=True, tau_plus=tau)
    elif loss_fn == "vicreg":
        # VICReg does not use similarity/temperature
        return vicreg_loss_pt(
            history, future,
            lambda_inv=vicreg_lambda_inv,
            lambda_var=vicreg_lambda_var,
            lambda_cov=vicreg_lambda_cov,
            gamma=vicreg_gamma,
            eps=vicreg_eps,
        )
    elif loss_fn == "vamp2":
        return vamp2_loss_pt(history, shift if shift is not None else future, valid=valid_shift, eps=vamp2_eps)
    elif loss_fn == "softclt":
        return softclt_loss_pt(
            history, future, shift,
            targets=softclt_targets,
            shift_targets=softclt_shift_targets,
            valid_shift=valid_shift,
            temperature=temperature,
            topk=softclt_topk,
            inst_alpha=softclt_inst_alpha,
            temp_weight=softclt_temp_weight,
            shift_dt=softclt_shift_dt,
            temporal_tau=soft_temporal_tau,
        )
    elif loss_fn == "lejepa":
        return lejepa_loss_pt(
            history, future, shift,
            pred_shift=lejepa_pred,
            valid_shift=valid_shift,
            lambd=lejepa_lambda,
            num_slices=lejepa_slices,
            num_knots=lejepa_knots,
            t_max=lejepa_t_max,
        )
    else: # pragma: no cover
        raise ValueError(
            f"Unknown loss_fn: {loss_fn}, try \"vicreg\", \"nce\", \"dcl\", \"fc\", \"hard_dcl\", "
            f"\"vamp2\", \"softclt\" or \"lejepa\""
        )
    

def _cosine_similarity_pt(x: torch.Tensor, y: torch.Tensor, create_matrix: bool = True) -> torch.Tensor:
    # x: (N, D), y: (N, D) -> (N, N)
    if create_matrix:
        x1 = x.unsqueeze(1)  # (N, 1, D)
        y1 = y.unsqueeze(0)  # (1, N, D)
        similarity = F.cosine_similarity(x1, y1, dim=2)
    else:
        similarity = F.cosine_similarity(x, y, dim=-1)
    return similarity


def _dot_similarity_pt(x: torch.Tensor, y: torch.Tensor, create_matrix: bool = True) -> torch.Tensor:
    # x: (N, D), y: (N, D) -> (N, N) or row-wise (N,)
    if create_matrix:
        return x @ y.t()
    else:
        return (x * y).sum(dim=-1)


def _euclidean_similarity_pt(x: torch.Tensor, y: torch.Tensor, create_matrix: bool = True) -> torch.Tensor:
    # x: (N, D), y: (N, D) -> (N, N) or row-wise (N,)
    if create_matrix:
        x = x.unsqueeze(1)  # (N, 1, D)
        y = y.unsqueeze(0)  # (1, N, D)
    d = torch.sqrt(torch.clamp(((x - y) ** 2).sum(dim=-1), min=0.0))
    s = 1.0 / (1.0 + d)
    return s



def _edit_similarity_pt(x: torch.Tensor, y: torch.Tensor, create_matrix: bool = True) -> torch.Tensor:
    # Matches provided TF code (same as euclidean similarity transform)
    return _euclidean_similarity_pt(x, y, create_matrix=create_matrix)


_SIMILARITIES: Dict[str, Callable[..., torch.Tensor]] = {
    "cosine": _cosine_similarity_pt,
    "dot": _dot_similarity_pt,
    "euclidean": _euclidean_similarity_pt,
    "edit": _edit_similarity_pt,
}


def _off_diagonal_rows(sim: torch.Tensor) -> torch.Tensor:
    """
    Extract off-diagonal elements row-wise and reshape to (N, N-1),
    mirroring TF's boolean_mask+reshape.
    """
    N = sim.shape[0]
    mask = torch.ones((N, N), dtype=torch.bool, device=sim.device)
    mask.fill_diagonal_(False)
    flat = sim.reshape(-1)
    masked = flat[mask.reshape(-1)]
    return masked.reshape(N, N - 1)


def vicreg_loss_pt(
    z: torch.Tensor,
    z_aug: torch.Tensor,
    lambda_inv: float = 25.0,
    lambda_var: float = 25.0,
    lambda_cov: float = 0.1,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VICReg loss: invariance, variance, covariance between two views.
    Returns (total_loss, invariance_loss, variance_loss, covariance_loss).
    """
    B, D = z.shape

    # Invariance
    inv_loss = F.mse_loss(z, z_aug)

    # Variance
    def variance_loss(x):
        std = torch.sqrt(x.var(dim=0) + eps)
        return F.relu(gamma - std).mean()

    var_loss = variance_loss(z) + variance_loss(z_aug)

    # Covariance
    def covariance_loss(x):
        x_centered = x - x.mean(dim=0, keepdim=True)   # (B, D)
        cov = (x_centered.T @ x_centered) / (B - 1)    # (D, D)
        off_diag = cov - torch.diag(torch.diag(cov))   # zero diagonal
        return off_diag.pow(2).sum() / D

    cov_loss = covariance_loss(z) + covariance_loss(z_aug)

    total = lambda_inv * inv_loss + lambda_var * var_loss + lambda_cov * cov_loss
    return total, inv_loss, var_loss, cov_loss


def vamp2_loss_pt(
    z0: torch.Tensor,
    z_tau: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    eps: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    VAMP-2 kinetic slow-mode loss (VAMPNet / DeepTICA): maximizes the squared Frobenius norm of the whitened
    time-lagged cross-covariance matrix K = C_00^{-1/2} C_01 C_11^{-1/2}, normalized by embedding dimension D so the
    loss 1 - ||K||_F^2 / D lies in [0, 1] regardless of D (matching lambda_regression's [0, 1] scale).
    Always computed in float32 for numerical stability of eigh.
    """
    with torch.amp.autocast(device_type=z0.device.type, enabled=False):
        x, y = z0.float(), z_tau.float()
        if valid is not None:
            mask = valid.bool()
            if int(mask.sum().item()) < 4:
                zero = (x.sum() + y.sum()) * 0.0
                return zero, zero.detach(), zero.detach(), {"vamp2_norm": 0.0, "n_valid": int(mask.sum().item())}
            x, y = x[mask], y[mask]
        n, d = x.shape
        if n < 4:
            zero = (x.sum() + y.sum()) * 0.0
            return zero, zero.detach(), zero.detach(), {"vamp2_norm": 0.0, "n_valid": int(n)}
        x = x - x.mean(dim=0, keepdim=True)
        y = y - y.mean(dim=0, keepdim=True)
        eye = torch.eye(d, device=x.device, dtype=torch.float32) * float(eps)
        c00 = (x.T @ x) / float(n) + eye
        c11 = (y.T @ y) / float(n) + eye
        c01 = (x.T @ y) / float(n)
        c00 = 0.5 * (c00 + c00.T)
        c11 = 0.5 * (c11 + c11.T)
        # Cholesky whitening: ||L0^{-1} C01 L1^{-T}||_F^2 == ||C00^{-1/2} C01 C11^{-1/2}||_F^2,
        # exact and immune to NaN gradients from degenerate eigenvalues in eigh backward.
        l0 = torch.linalg.cholesky(c00)
        l1 = torch.linalg.cholesky(c11)
        left = torch.linalg.solve_triangular(l0, c01, upper=False)
        koopman = torch.linalg.solve_triangular(l1, left.T, upper=False).T
        vamp2_norm = (koopman * koopman).sum() / float(d)
        loss = (1.0 - vamp2_norm).clamp_min(0.0)
        diag_corr = (F.normalize(x, dim=1) * F.normalize(y, dim=1)).sum(dim=1).mean().detach()
        debug = {
            "vamp2_norm": float(vamp2_norm.detach().item()),
            "min_diag_l": float(min(l0.diagonal().min().item(), l1.diagonal().min().item())),
            "n_valid": int(n),
        }
        return loss, vamp2_norm.detach(), diag_corr, debug


def softclt_loss_pt(
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: Optional[torch.Tensor] = None,
    targets: Optional[torch.Tensor] = None,
    shift_targets: Optional[torch.Tensor] = None,
    valid_shift: Optional[torch.Tensor] = None,
    temperature: float = 0.2,
    topk: int = 5,
    inst_alpha: float = 0.5,
    temp_weight: float = 0.5,
    shift_dt: Optional[torch.Tensor] = None,
    temporal_tau: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Target-guided Soft Contrastive Learning (SoftCLT, Lee et al. ICLR 2024):
      - Instance-wise: uses sparse top-k target-space neighbors in the batch as soft positives (weighted by a local
        self-tuning RBF kernel, scaled by inst_alpha), turning cross-video behavioral twins into soft positives without
        blurring distant behaviors. Falls back to diagonal-only InfoNCE when targets are None.
      - Temporal: when z3 is provided, adds a soft positive between z1 and z3 gated by target similarity (so behavior
        boundaries across the lag do not blur clusters) and time proximity.
    Normalized by log(B) so the loss starts near ~1.0, matching lambda_regression and VAMP-2.
    """
    with torch.amp.autocast(device_type=z1.device.type, enabled=False):
        u1 = F.normalize(z1.float(), dim=1)
        u2 = F.normalize(z2.float(), dim=1)
        n = u1.shape[0]
        device = u1.device
        temp = float(temperature)
        scale = math.log(max(n, 2))

        weights = torch.eye(n, device=device, dtype=torch.float32)
        mean_neighbor_w = 0.0
        if targets is not None and inst_alpha > 0.0 and n > 2:
            t = torch.nan_to_num(targets.float(), nan=0.0)
            d2 = torch.cdist(t, t, p=2.0).pow(2)
            d2.fill_diagonal_(float("inf"))
            k = max(1, min(int(topk), n - 1))
            top_d2, top_idx = torch.topk(d2, k=k, dim=1, largest=False)
            sigma2 = top_d2[:, -1:].clamp_min(1e-6)  # local self-tuning bandwidth = k-th neighbor squared distance
            w_k = float(inst_alpha) * torch.exp(-0.5 * top_d2 / sigma2)
            weights.scatter_(1, top_idx, w_k)
            mean_neighbor_w = float(w_k.mean().item())
        q = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)

        sim12 = u1 @ u2.T
        loss_12 = -(q * F.log_softmax(sim12 / temp, dim=1)).sum(dim=1).mean()
        loss_21 = -(q * F.log_softmax(sim12.T / temp, dim=1)).sum(dim=1).mean()
        inst_loss = 0.5 * (loss_12 + loss_21) / scale

        temp_loss = torch.zeros((), device=device, dtype=torch.float32)
        mean_temp_gate = 0.0
        if z3 is not None and temp_weight > 0.0:
            u3 = F.normalize(z3.float(), dim=1)
            mask = torch.ones(n, dtype=torch.bool, device=device) if valid_shift is None else valid_shift.bool()
            if mask.any():
                gate = torch.ones(n, device=device, dtype=torch.float32)
                if shift_dt is not None:
                    gate = gate * (2.0 * torch.sigmoid(-float(temporal_tau) * shift_dt.float().abs()))
                if targets is not None and shift_targets is not None:
                    t0 = torch.nan_to_num(targets.float(), nan=0.0)
                    t1 = torch.nan_to_num(shift_targets.float(), nan=0.0)
                    # Local scale: median distance to random batch neighbors
                    d_shift2 = (t0 - t1).pow(2).sum(dim=1)
                    ref2 = (t0 - t0.roll(1, dims=0)).pow(2).sum(dim=1).median().clamp_min(1e-6)
                    gate = gate * torch.exp(-d_shift2 / (0.5 * ref2))
                sim13 = (u1 @ u3.T) / temp
                log_p13 = F.log_softmax(sim13, dim=1).diag()
                g = gate[mask]
                mean_temp_gate = float(g.mean().item())
                temp_loss = -(g * log_p13[mask]).sum() / g.sum().clamp_min(1e-6) / scale

        total = inst_loss + float(temp_weight) * temp_loss
        diag_mask = torch.eye(n, dtype=torch.bool, device=device)
        mean_pos = sim12[diag_mask].mean().detach()
        mean_neg = sim12[~diag_mask].mean().detach() if n > 1 else torch.zeros((), device=device)
        debug = {
            "softclt_inst_loss": float(inst_loss.detach().item()),
            "softclt_temp_loss": float(temp_loss.detach().item()),
            "softclt_neighbor_w": mean_neighbor_w,
            "softclt_temp_gate": mean_temp_gate,
        }
        return total, mean_pos, mean_neg, debug


def sigreg_loss_pt(
    z: torch.Tensor,
    num_slices: int = 256,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """
    Sketched Isotropic Gaussian Regularization (SIGReg, LeJEPA / Balestriero & LeCun): projects batch embeddings
    (N, D) onto num_slices random unit vectors and evaluates the Epps-Pulley characteristic-function distance to
    N(0, I_D), multiplied by N so the null value is O(1) independent of batch size and collapse is strongly penalized.
    """
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        zf = z.float()
        n, d = zf.shape
        device = zf.device
        t = torch.linspace(0.0, float(t_max), int(num_knots), device=device, dtype=torch.float32)
        dt = float(t_max) / max(int(num_knots) - 1, 1)
        phi = torch.exp(-0.5 * t.pow(2))
        weights = torch.full((int(num_knots),), 2.0 * dt, device=device, dtype=torch.float32) * phi
        weights[0] = dt * phi[0]
        weights[-1] = dt * phi[-1]

        v = torch.randn(int(num_slices), d, device=device, dtype=torch.float32)
        v = F.normalize(v, dim=1)
        proj = zf @ v.T  # (N, M)
        angles = proj.unsqueeze(-1) * t  # (N, M, K)
        re_f = torch.cos(angles).mean(dim=0)
        im_f = torch.sin(angles).mean(dim=0)
        diff = (re_f - phi.unsqueeze(0)).pow(2) + im_f.pow(2)
        return float(n) * (diff * weights).sum(dim=-1).mean()


def lejepa_loss_pt(
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: Optional[torch.Tensor] = None,
    pred_shift: Optional[torch.Tensor] = None,
    valid_shift: Optional[torch.Tensor] = None,
    lambd: float = 0.05,
    num_slices: int = 256,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    LeJEPA temporal loss: combines augmentation-invariance MSE (z1 <-> z2) and optional latent-space temporal
    prediction MSE (pred(z1, offset) -> z3, with NO hard-negative repulsion against z1/z2) with SIGReg isotropic
    Gaussian regularization on the embeddings.
    """
    with torch.amp.autocast(device_type=z1.device.type, enabled=False):
        u1, u2 = z1.float(), z2.float()
        inv_loss = F.mse_loss(u1, u2)
        pred_loss = torch.zeros((), device=u1.device, dtype=torch.float32)
        has_pred = z3 is not None and pred_shift is not None
        if has_pred:
            u3, p3 = z3.float(), pred_shift.float()
            mask = torch.ones(len(u1), dtype=torch.bool, device=u1.device) if valid_shift is None else valid_shift.bool()
            if mask.any():
                pred_loss = (p3[mask] - u3[mask]).pow(2).mean()
            else:
                has_pred = False
        sim_loss = 0.5 * (inv_loss + pred_loss) if has_pred else inv_loss
        sig1 = sigreg_loss_pt(u1, num_slices=num_slices, num_knots=num_knots, t_max=t_max)
        sig2 = sigreg_loss_pt(u2, num_slices=num_slices, num_knots=num_knots, t_max=t_max)
        if z3 is not None and (valid_shift is None or int(valid_shift.bool().sum().item()) >= 4):
            u3_valid = z3.float() if valid_shift is None else z3.float()[valid_shift.bool()]
            sigreg = (sig1 + sig2 + sigreg_loss_pt(u3_valid, num_slices=num_slices, num_knots=num_knots, t_max=t_max)) / 3.0
        else:
            sigreg = 0.5 * (sig1 + sig2)
        lam = float(lambd)
        total = (1.0 - lam) * sim_loss + lam * sigreg
        debug = {
            "lejepa_inv": float(inv_loss.detach().item()),
            "lejepa_pred": float(pred_loss.detach().item()),
            "lejepa_sigreg": float(sigreg.detach().item()),
        }
        return total, sim_loss.detach(), sigreg.detach(), debug


def nce_loss_pt_old2(
    history: torch.Tensor,
    future: torch.Tensor,
    similarity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    temperature: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: #pragma no cover
    """
    Compute the NCE loss function, as described in the paper "A Simple Framework for Contrastive Learning of Visual Representations" (https://arxiv.org/abs/2002.05709).
    """
    N = history.shape[0]
    sim = similarity(history, future)  # (N, N)
    pos_sim = torch.exp(torch.diag(sim) / temperature)  # (N,)

    neg = _off_diagonal_rows(sim)  # (N, N-1)
    all_sim = torch.exp(sim / temperature)  # (N, N)

    logits = pos_sim.sum() / all_sim.sum(dim=1)  # (N,)
    labels = torch.ones_like(logits)

    bce = torch.nn.BCEWithLogitsLoss(reduction="mean")
    loss = bce(logits, labels)

    mean_sim = torch.diag(sim).mean()
    mean_neg = neg.mean()
    return loss, mean_sim, mean_neg, None

def nce_loss_pt_old(history, future, similarity, temperature=0.1):  # pragma: no cover (suspected unused, 2026-11)
    """
    Standard NCE loss 
    """
    sim = similarity(history, future) / temperature        # (N,N)
    labels = torch.arange(sim.size(0), device=sim.device)
    loss = torch.nn.functional.cross_entropy(sim, labels)  # row-wise softmax

    mean_pos = torch.diag(sim).mean() * temperature
    off = _off_diagonal_rows(sim * temperature)  
    mean_neg = off.mean() if off.numel() else torch.tensor(0., device=sim.device)
    return loss, mean_pos, mean_neg, None


def nce_loss_pt_alt(  # pragma: no cover (suspected unused, 2026-11)
    history: torch.Tensor,
    future: torch.Tensor,
    similarity: callable,
    temperature: float = 0.1,
    top_m_pos: int = 0,
    mutual: bool = False,
    sim_threshold: float = 0.9,  # threshold on logits (after /T) or on raw sim? see note below
):
    """
    Multi-positive InfoNCE:
      - Always uses diagonal (i,i) as positive.
      - Optionally adds top_m_pos mined positives per row.
      - If mutual=True: only keep mined pairs (i,j) where i is in topm(j) AND j in topm(i).
      - If sim_threshold is not None: only keep mined positives with logits[i,j] >= sim_threshold.

    Returns: loss, mean_pos, mean_neg, debug
    """
    logits = similarity(history, future) / float(temperature)  # (N,N)
    N = logits.size(0)
    device = logits.device
    finfo = torch.finfo(logits.dtype)

    m = int(top_m_pos)
    m = max(0, min(m, N - 1))

    diag_mask = torch.eye(N, dtype=torch.bool, device=device)
    pos_mask = diag_mask.clone()

    mined_mask = torch.zeros((N, N), dtype=torch.bool, device=device)

    if m > 0:
        cand = logits.clone()
        cand.fill_diagonal_(-finfo.max)

        topk_idx = torch.topk(cand, k=m, dim=1, largest=True).indices  # (N,m)
        mined_mask.scatter_(dim=1, index=topk_idx, value=True)

        if mutual:
            mined_mask = mined_mask & mined_mask.t()

        if sim_threshold is not None:
            mined_mask = mined_mask & (logits >= float(sim_threshold) / temperature)

        pos_mask = pos_mask | mined_mask

    # Numerator / denominator
    pos_logits = logits.masked_fill(~diag_mask, -finfo.max)
    log_num = torch.logsumexp(pos_logits, dim=1)

    # Denominator: all except mined false negatives (and keep diagonal)
    den_logits = logits.masked_fill(mined_mask, -finfo.max)
    log_den = torch.logsumexp(den_logits, dim=1)

    loss = (log_den - log_num).mean()

    neg_mask = ~pos_mask

    # Debug + better logging diagnostics
    diag_pos_mean = (logits[diag_mask].mean() * temperature) if diag_mask.any() else torch.tensor(0.0, device=device)
    extra_pos_mean = (logits[mined_mask].mean() * temperature) if mined_mask.any() else torch.tensor(float("nan"), device=device)
    mean_pos = (logits[pos_mask].mean() * temperature) if pos_mask.any() else torch.tensor(0.0, device=device)
    mean_neg = (logits[neg_mask].mean() * temperature) if neg_mask.any() else torch.tensor(0.0, device=device)

    # avg #extra positives per row
    extra_per_row = mined_mask.sum(dim=1).float().mean()

    debug = {
        "top_m_pos": m,
        "mutual": bool(mutual),
        "extra_pos_per_row": float(extra_per_row.item()),
        "diag_pos_mean": float(diag_pos_mean.item()),
        "extra_pos_mean": float(extra_pos_mean.item()) if torch.isfinite(extra_pos_mean).item() else float("nan"),
    }

    return loss, mean_pos, mean_neg, debug


def nce_loss_pt(
    history: torch.Tensor,
    future: torch.Tensor,
    shift: torch.Tensor,
    similarity: callable,
    temperature: float = 0.1,
    weighting_level: float = 1.0,   # +neg / -pos on shift only; 1.0 = old recipe
    sigmoid_start: float = 0.90, #0.6
    sigmoid_end: float = 1.0, #0.9
    shift_weights: Optional[torch.Tensor] = None,  # (N,) fixed per-sample weights for the shift (see below)
):
    """
    InfoNCE (history vs. future). Diagonal = sole in-batch positive.

    `weighting_level` controls only the temporal shift term:
      > 0  hard negative in the denominator.
           softmax weight = weighting_level * (N-1)  →  1.0 matches the old boost
      < 0  extra positive (numerator and denominator).
           base weight = |weighting_level|, then *sigmoid(similarity)
           so dissimilar shifts are downweighted (high sim → ~1, low sim → ~0)
      = 0  drop the shift term

    sigmoid_start / sigmoid_end only apply when weighting_level < 0 and no shift_weights are given.
    shift_weights (N,) replace the similarity gate by fixed per-sample weights (e.g. from the time distance); with
    weighting_level > 0 they scale the negative weight per sample.
    """
    if shift is None:  # no shifted view: plain InfoNCE
        weighting_level = 0.0
    sim = similarity(history, future)                            # (N, N)
    sim2 = similarity(history, shift, create_matrix=False) if shift is not None else sim.diag()  # (N,)
    logits = sim / float(temperature)
    logits2 = sim2 / float(temperature)
    N = logits.size(0)
    device = logits.device

    log_num = logits.diag()                                      # (N,)
    mean_shift_w = torch.tensor(1.0, device=device)

    if weighting_level > 0.0:
        w = float(weighting_level) * max(N - 1, 1)
        if shift_weights is not None:  # per-sample negative weights, 0 drops the shift of that sample
            mean_shift_w = shift_weights.mean()
            shift_logit = logits2 + torch.log((w * shift_weights.to(logits2.dtype)).clamp(min=1e-12))
        else:
            shift_logit = logits2 + math.log(w)
        full = torch.cat([logits, shift_logit.unsqueeze(1)], dim=1)
        log_den = torch.logsumexp(full, dim=1)
    elif weighting_level < 0.0:
        low = min(float(sigmoid_start), float(sigmoid_end))
        high = max(float(sigmoid_start), float(sigmoid_end))
        rng = high - low
        if shift_weights is not None:
            sig_w = shift_weights.to(sim2.dtype)
        elif rng > 1e-8:
            frac = (sim2 - low) / rng                            # 0 at low, 1 at high
            x = 10.0 * frac - 5.0                                # ~[-5, +5]
            sig_w = torch.sigmoid(x)                             # dissimilar → ~0
        else:
            sig_w = torch.ones_like(sim2)
        w = abs(float(weighting_level)) * sig_w                  # (N,)
        mean_shift_w = w.mean()
        shift_logit = logits2 + torch.log(w.clamp(min=1e-12))
        full = torch.cat([logits, shift_logit.unsqueeze(1)], dim=1)
        log_den = torch.logsumexp(full, dim=1)
        log_num = torch.logaddexp(log_num, shift_logit)
    else:
        log_den = torch.logsumexp(logits, dim=1)

    loss = (log_den - log_num).mean()

    diag_mask = torch.eye(N, dtype=torch.bool, device=device)
    mean_pos = sim[diag_mask].mean() if N > 0 else torch.tensor(0.0, device=device)
    mean_neg = sim[~diag_mask].mean() if N > 1 else torch.tensor(0.0, device=device)
    mean_shift = sim2.mean() if N > 0 and shift is not None else torch.tensor(float("nan"), device=device)

    debug = {
        "weighting_level": float(weighting_level),
        "diag_pos_mean": float(mean_pos.item()),
        "offdiag_sim_mean": float(mean_neg.item()),
        "shift_sim_mean": float(mean_shift.item()),
        "shift_pos_gate_mean": float(mean_shift_w.item()),
        "shift_role": ("neg" if weighting_level > 0 else "pos" if weighting_level < 0 else "off"),
    }
    return loss, mean_pos, mean_neg, debug


def nce_loss_pt_alt2(  # pragma: no cover (suspected unused, 2026-11)
    history: torch.Tensor,
    future: torch.Tensor,
    shift: torch.Tensor,
    similarity: callable,
    temperature: float = 0.1,
    weighting_level: float = 0.0,
    sigmoid_start: float = 0.90,
    sigmoid_end: float = 1.0,
):
    """
    InfoNCE (history vs. future views).

    - Diagonal entries are the sole positives.
    - If apply_weighting=True, off-diagonal (negative) terms whose cosine
      similarity lies in [min(start,end), max(start,end)] receive a logistic
      weight that decays from ~1 to ~0.  Terms outside that interval saturate
      at ~1 or ~0 respectively.  A cosine of 1.0 therefore contributes
      (almost) nothing to the denominator.

    Returns
    -------
    loss, mean_pos_sim, mean_neg_sim, debug_dict
    """
    sim = similarity(history, future)          # (N, N), cosine in [-1, 1]
    sim2 = similarity(history, shift, create_matrix=False) # pure hard negative mined negative similarity
    logits = sim / float(temperature)
    logits2 = sim2 / float(temperature)
    N = logits.size(0)
    device = logits.device

    low = min(float(sigmoid_start), float(sigmoid_end))
    high = max(float(sigmoid_start), float(sigmoid_end))
    rng = high - low

    if weighting_level > 0.0 and rng > 1e-8:
        frac = (sim - low) / rng                 # 0 at low, 1 at high
        x = 10.0 * frac - 5.0                    # maps interval onto ~[-5, +5]
        w = (1-weighting_level)*torch.ones(x.shape).to(x.device)+weighting_level*torch.sigmoid(-x)                    # ~0.993 ... ~0.007
    else:
        w = torch.ones_like(sim)

    w = w.clone()
    w.fill_diagonal_(1.0)                        # never down-weight true positives

    # weighted log-sum-exp denominator
    log_w = torch.log(w.clamp(min=1e-12))
    shift_logit = logits2 + math.log(max(N - 1, 1))         # (N,)
    full    = torch.cat([logits + log_w, shift_logit.unsqueeze(1)], dim=1)  # (N, N+1)
    log_den = torch.logsumexp(full, dim=1)                  # (N,)
    #log_den = torch.logsumexp(logits + log_w, dim=1)
    log_num = logits.diag()
    loss = (log_den - log_num).mean()

    # diagnostics on the raw cosine scale
    diag_mask = torch.eye(N, dtype=torch.bool, device=device)
    mean_pos = sim[diag_mask].mean() if N > 0 else torch.tensor(0.0, device=device)
    mean_neg = sim[~diag_mask].mean() if N > 1 else torch.tensor(0.0, device=device)
    mean_neg_w = w[~diag_mask].mean() if N > 1 else torch.tensor(1.0, device=device)

    debug = {
        "weighting_level": float(weighting_level),
        "sigmoid_low": low,
        "sigmoid_high": high,
        "mean_neg_weight": float(mean_neg_w.item()),
        "diag_pos_mean": float(mean_pos.item()),
        "offdiag_sim_mean": float(mean_neg.item()),
    }
    return loss, mean_pos, mean_neg, debug


def dcl_loss_pt(
    history: torch.Tensor,
    future: torch.Tensor,
    similarity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    temperature: float = 0.1,
    debiased: bool = True,
    tau_plus: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    """Compute the DCL loss function, as described in the paper "Debiased Contrastive Learning" (https://github.com/chingyaoc/DCL/)."""
    N = history.shape[0]
    sim = similarity(history, future)  # (N, N)
    pos_sim = torch.exp(torch.diag(sim) / temperature)  # (N,)

    neg = _off_diagonal_rows(sim)  # (N, N-1)
    neg_sim = torch.exp(neg / temperature)  # (N, N-1)

    if debiased:
        N_eff = N - 1
        Ng = (-tau_plus * N_eff * pos_sim + neg_sim.sum(dim=-1)) / (1.0 - tau_plus)
        min_clip = N_eff * math.e ** (-1.0 / temperature)
        Ng = torch.clamp(Ng, min=min_clip, max=torch.finfo(history.dtype).max)
    else:
        Ng = neg_sim.sum(dim=-1)

    loss = (-torch.log(pos_sim / (pos_sim + Ng))).mean()

    mean_sim = torch.diag(sim).mean()
    mean_neg = neg.mean()
    return loss, mean_sim, mean_neg, None


def fc_loss_pt(
    history: torch.Tensor,
    future: torch.Tensor,
    similarity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    temperature: float = 0.1,
    elimination_topk: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    """Compute the FC loss function, as described in the paper "Fully-Contrastive Learning of Visual Representations" (https://arxiv.org/abs/2004.11362)."""
    N = history.shape[0]
    elim = min(elimination_topk, 0.5)
    k = int(math.ceil(elim * N))

    sim = similarity(history, future) / temperature  # (N, N)
    pos_sim = torch.exp(torch.diag(sim))  # (N,)

    neg_sim_raw = _off_diagonal_rows(sim)  # (N, N-1)
    sorted_sim, _ = torch.sort(neg_sim_raw, dim=1)  # ascending

    if k == 0:
        k = 1
    keep = (N - 1) - k
    trimmed = sorted_sim[:, : max(keep, 0)]  # may be empty

    neg_sim = torch.exp(trimmed).sum(dim=1) if trimmed.numel() > 0 else torch.zeros(
        N, device=sim.device, dtype=sim.dtype
    )

    loss = (-torch.log(pos_sim / (pos_sim + neg_sim))).mean()

    mean_sim = torch.diag(sim).mean() * temperature
    mean_neg = trimmed.mean() * temperature if trimmed.numel() > 0 else torch.tensor(
        0.0, device=sim.device, dtype=sim.dtype
    )
    return loss, mean_sim, mean_neg, None


def hard_loss_pt(
    history: torch.Tensor,
    future: torch.Tensor,
    similarity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    temperature: float,
    beta: float = 0.0,
    debiased: bool = True,
    tau_plus: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    """Compute the Hard loss function, as described in the paper "Contrastive Learning with Hard Negative Samples" (https://arxiv.org/abs/2011.03343)."""
    N = history.shape[0]
    sim = similarity(history, future)  # (N, N)

    pos_sim = torch.exp(torch.diag(sim) / temperature)  # (N,)
    neg = _off_diagonal_rows(sim)  # (N, N-1)
    neg_sim = torch.exp(neg / temperature)  # (N, N-1)

    if beta == 0.0:
        reweight = torch.ones_like(neg_sim)
    else:
        denom = neg_sim.mean(dim=1, keepdim=True)
        reweight = (beta * neg_sim) / denom

    if debiased:
        N_eff = N - 1
        Ng = (-tau_plus * N_eff * pos_sim + (reweight * neg_sim).sum(dim=-1)) / (
            1.0 - tau_plus
        )
        min_clip = math.e ** (-1.0 / temperature)
        Ng = torch.clamp(Ng, min=min_clip, max=torch.finfo(history.dtype).max)
    else:
        Ng = neg_sim.sum(dim=-1)

    loss = (-torch.log(pos_sim / (pos_sim + Ng))).mean()

    mean_sim = torch.diag(sim).mean()
    mean_neg = neg.mean()
    return loss, mean_sim, mean_neg, None


#########################
### VADE LOSSES
#########################


def compute_kmeans_loss_pt(latent_means: torch.Tensor, weight: float) -> torch.Tensor:
    """
    Computes a loss based on the singular values of the Gram matrix of the
    latent vectors, encouraging orthogonality.     
    Based on https://arxiv.org/pdf/1610.04794.pdf, and https://www.biorxiv.org/content/10.1101/2020.05.14.095430v3.

    Args:
        latent_means: The latent vectors from the model (batch_size, latent_dim).
        weight: The weight to apply to this loss component.

    Returns:
        The calculated scalar loss tensor.
    """
    #Guard for bad inputs
    #z = torch.nan_to_num(latent_means, nan=0.0, posinf=1e4, neginf=-1e4)
    #zc = z - z.mean(dim=0, keepdim=True)
    #std = zc.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    #z_norm = zc / std
    batch_size = float(latent_means.shape[0])
    gram_matrix = (latent_means.T @ latent_means) / batch_size
    
    # Compute singular values, which are the square roots of the eigenvalues for a symmetric matrix
    singular_values = torch.linalg.svdvals(gram_matrix.to(float))
    
    # Clamp to avoid NaN gradients from sqrt(0)
    penalization = torch.sqrt(torch.clamp(singular_values, min=1e-9))

    kmeans_loss = weight * torch.nanmean(penalization[~torch.isinf(penalization)])
    if torch.isnan(kmeans_loss):  # pragma: no cover
        return torch.zeros((), device=latent_means.device, dtype=latent_means.dtype)
    return kmeans_loss.to(latent_means.dtype)


class Dynamic_weight_manager:
    """handles KL and lambda weights over epochs"""
    def __init__(
        self,
        n_batches_per_epoch: int,
        mode: str = "sigmoid",
        warmup_epochs: int = 15,
        max_weight: float = 1.0,
        at_max_epochs: int = 0,
        cooldown_epochs: int = 15,
        end_weight: float = 1.0,
    ):
        self.mode = mode
        self.warmup_iters = max(1, warmup_epochs * n_batches_per_epoch)
        self.at_max_iters = max(0, at_max_epochs * n_batches_per_epoch)
        self.cooldown_iters = max(0, cooldown_epochs * n_batches_per_epoch)
        self.total_iters = self.warmup_iters + self.at_max_iters + self.cooldown_iters
        self.current_iteration = 0
        self.max_weight = float(max_weight)
        self.end_weight = float(end_weight)

    def _shape(self, p: float) -> float:
        p = float(max(0.0, min(1.0, p)))
        if self.mode == "linear":
            return p
        elif self.mode == "sigmoid":
            return 1.0 / (1.0 + math.exp(-12.0 * (p - 0.5)))
        elif self.mode == "tf_sigmoid":
            eps = 1e-2
            denom = max(eps, p - p * p)
            arg = (2.0 * p - 1.0) / denom
            return 1.0 / (1.0 + math.exp(-arg))
        else:
            return p

    def get_weight(self) -> float:
        t = self.current_iteration

        # If at or beyond max schedule, return end weight directly
        if t >= self.total_iters:
            return self.end_weight
        
        # If at max schedule, return max
        if self.at_max_iters > 0 and t >= self.warmup_iters and t < self.warmup_iters + self.at_max_iters:
            return self.max_weight

        # Warmup: 0 -> max_weight
        if t <= self.warmup_iters:
            p = t / self.warmup_iters  # [0,1]
            return self.max_weight * self._shape(p)

        # Cooldown: max_weight -> end_weight
        if self.cooldown_iters <= 0:
            return self.max_weight

        tc = t - (self.warmup_iters + self.at_max_iters)
        pc = tc / self.cooldown_iters  # [0,1]
        # Linear blend 
        return (1.0 - pc) * self.max_weight + pc * self.end_weight

    def step(self):
        self.current_iteration += 1


def cluster_frequencies_regularizer(soft_counts: torch.Tensor) -> torch.Tensor:
    mean_freq = torch.mean(soft_counts, dim=0)
    n_components = soft_counts.shape[1]
    uniform_target = torch.ones(n_components, device=soft_counts.device) / n_components
    kld_loss = nn.KLDivLoss(reduction="batchmean")
    return kld_loss(torch.log(mean_freq + 1e-9), uniform_target)


class VadeLoss(nn.Module):
    """
    VaDE loss function combining reconstruction, KL divergence, clustering, and optional teacher distillation terms.

    Supports two training phases (pretrain and main) with separate parameter sets for phase-dependent
    regularization terms. Call set_pretrain_mode() to switch between them.

    Phase-dependent parameters (stored separately for pretrain and main):
    - repel_weight, repel_length_scale
    - nonempty_weight, nonempty_floor, nonempty_p

    Phase-independent parameters are set once at construction and do not change between phases.

    Args:
        common_cfg (CommonFitCfg): Common training configuration providing n_components, latent_dim, and kmeans_loss.
        vade_cfg (VaDECfg): VaDE-specific configuration including both pretrain and main parameter values.
        teacher_cfg (TurtleTeacherCfg): Teacher distillation configuration.
        kl_scheduler (Optional[Dynamic_weight_manager]): KL weight scheduler. Can be replaced later via set_kl_scheduler().
        l1_activity_weight (float): L1 regularization weight on z_log_var (pulls the posterior variance to 1).
            Defaults to 0.0 (off).
        gmm_logvar_clamp (Tuple[float, float]): Min and max clamp values for GMM log-variances. Defaults to (-8.0, 8.0).
    """
    def __init__(
            self,
            common_cfg: "CommonFitCfg",
            vade_cfg: "VaDECfg",
            teacher_cfg: "TurtleTeacherCfg",
            kl_scheduler: Optional["Dynamic_weight_manager"] = None,
            l1_activity_weight: float = 0.0,
            gmm_logvar_clamp: Tuple[float, float] = (-8.0, 8.0),
        ):
        super().__init__()
        # Core dimensions
        self.n_components = common_cfg.n_components
        self.latent_dim = common_cfg.latent_dim

        # Phase-independent loss parameters
        self.l1_activity_weight = float(l1_activity_weight)
        self.tf_cluster_weight = float(vade_cfg.tf_cluster_weight)
        self.reg_cat_clusters_weight = float(vade_cfg.reg_cat_clusters)
        self.temporal_cohesion_weight = float(vade_cfg.temporal_cohesion_weight)
        self.reg_scatter_weight = float(vade_cfg.reg_scatter_weight)
        self.reg_scatter_beta = float(vade_cfg.reg_scatter_beta)
        self.gmm_logvar_clamp = gmm_logvar_clamp

        # Distillation parameters (teacher and lambda set later via set_teacher())
        self.lambda_distill = 0.0
        self.lambda_scheduler = None
        self.tau_star = None
        self.teacher_marginal = None
        self.class_weight = None
        self.distill_sharpen_T = float(teacher_cfg.distill_sharpen_T)
        self.distill_conf_weight = bool(teacher_cfg.distill_conf_weight)
        self.distill_conf_thresh = float(teacher_cfg.distill_conf_thresh)
        self.distill_use_class_reweight = True
        self.distill_class_reweight_beta = float(teacher_cfg.distill_class_reweight_beta)
        self.distill_class_reweight_cap = (
            None if teacher_cfg.distill_class_reweight_cap is None
            else float(teacher_cfg.distill_class_reweight_cap)
        )

        # KL scheduling
        self.kl_scheduler = kl_scheduler

        # Mode-dependent parameters: two complete sets, applied via set_pretrain_mode()
        self.mode_params = {
            "pretrain": {
                "kmeans_loss" : float(vade_cfg.kmeans_loss_pretrain),
                "repel_weight": float(vade_cfg.repel_weight_pretrain),
                "repel_length_scale": float(vade_cfg.repel_length_scale_pretrain),
                "nonempty_weight": float(vade_cfg.nonempty_weight_pretrain),
                "nonempty_floor": max(1e-4, vade_cfg.nonempty_floor_percent_pretrain / common_cfg.n_components),
                "nonempty_p": int(vade_cfg.nonempty_p_pretrain),
            },
            "main": {
                "kmeans_loss" : float(common_cfg.kmeans_loss),
                "repel_weight": float(vade_cfg.repel_weight),
                "repel_length_scale": float(vade_cfg.repel_length_scale),
                "nonempty_weight": float(vade_cfg.nonempty_weight),
                "nonempty_floor": max(1e-4, vade_cfg.nonempty_floor_percent / common_cfg.n_components),
                "nonempty_p": int(vade_cfg.nonempty_p),
            },
        }

        # Start in pretrain mode
        self.set_mode("pretrain")

    def set_mode(self, mode: str):
        """Copies the parameter set for the given phase into the active attributes."""
        self.pretrain_mode = (mode == "pretrain")
        params = self.mode_params[mode]
        self.kmeans_loss_weight = params["kmeans_loss"]
        self.repel_weight = params["repel_weight"]
        self.repel_length_scale = params["repel_length_scale"]
        self.nonempty_weight = params["nonempty_weight"]
        self.nonempty_floor = params["nonempty_floor"]
        self.nonempty_p = params["nonempty_p"]


    def set_teacher(self, tau_star: torch.Tensor, lambda_distill: float = 1.0, lambda_scheduler: Optional["Dynamic_weight_manager"] = None,):
        """
        Sets teacher assignments and distillation parameters.

        Computes inverse-marginal class reweighting from the teacher distribution
        if distill_use_class_reweight is enabled.

        Args:
            tau_star (torch.Tensor): Teacher soft assignments of shape [N, K].
            lambda_distill (float): Distillation loss weight. Defaults to 1.0.
            lambda_scheduler (Optional[Dynamic_weight_manager]): Optional scheduler for lambda_distill.
        """
        self.tau_star = tau_star
        self.lambda_distill = float(lambda_distill)
        self.lambda_scheduler = lambda_scheduler

        #Compute inverse-marginal class weights from teacher τ*
        self.class_weight = None
        if self.distill_use_class_reweight and (tau_star is not None):
            with torch.no_grad():
                eps = 1e-8
                pi = tau_star.mean(dim=0).clamp_min(eps)             # (C,)
                w = pi.pow(-self.distill_class_reweight_beta)        # inverse-marginal
                w = w / w.mean()                                     # normalize to mean 1
                if self.distill_class_reweight_cap is not None:
                    w = w.clamp_max(self.distill_class_reweight_cap) # cap to avoid extreme weights
            self.class_weight = w  # move to device at use-time

        if tau_star is not None:
            with torch.no_grad():
                eps = 1e-8
                self.teacher_marginal = tau_star.mean(dim=0).clamp_min(eps)  # (C,)

    def set_kl_scheduler(self, kl_scheduler: Optional["Dynamic_weight_manager"] = None):
        """Replaces the KL weight scheduler and resets its iteration counter."""
        self.kl_scheduler = kl_scheduler 
        self.kl_scheduler.current_iteration = 0

    @staticmethod
    def _log_normal_diag(x, mean, log_var):
        """Log-probability under a diagonal Gaussian."""
        LOG_2PI = math.log(2.0 * math.pi)
        return -0.5 * torch.sum(
            LOG_2PI + log_var + (x - mean) ** 2 * torch.exp(-log_var), dim=-1
        )

    def _log_mog(self, z, gmm_means, gmm_log_vars, prior, eps=1e-8):
        """Log-probability under a mixture of diagonal Gaussians."""
        S, B, D = z.shape
        C = gmm_means.shape[0]
        gmm_log_vars = torch.clamp(
            gmm_log_vars,
            min=self.gmm_logvar_clamp[0],
            max=self.gmm_logvar_clamp[1],
        )
        log_prior = torch.log(torch.clamp(prior, min=eps))

        z_exp = z.unsqueeze(2)                          # (S, B, 1, D)
        means = gmm_means.view(1, 1, C, D)
        log_vars = gmm_log_vars.view(1, 1, C, D)

        log_p_z_given_c = self._log_normal_diag(z_exp, means, log_vars)  # (S, B, C)
        log_mix = log_prior.view(1, 1, C)
        return torch.logsumexp(log_mix + log_p_z_given_c, dim=-1)        # (S, B)

    def _monte_carlo_kl(self, z_mean, z_log_var, gmm_means, gmm_log_vars, prior,
                        n_samples: int = 32):
        """
        Monte Carlo estimate of KL(q(z|x) || p(z)) where p(z) is the GMM prior.

        This is the key loss term that pulls latent representations toward cluster centers.
        """
        B, D = z_mean.shape
        scale_q = torch.exp(0.5 * z_log_var)

        eps = torch.randn(n_samples, B, D, device=z_mean.device, dtype=z_mean.dtype)
        z_samples = z_mean.unsqueeze(0) + eps * scale_q.unsqueeze(0)  # (S, B, D)

        log_q = self._log_normal_diag(
            z_samples, z_mean.unsqueeze(0), z_log_var.unsqueeze(0)
        )
        log_p = self._log_mog(z_samples, gmm_means, gmm_log_vars, prior)

        kl = (log_q - log_p).mean()
        return torch.clamp(kl, min=0.0)
    
    def _log_p_z_given_c(self, z: torch.Tensor, gmm_means: torch.Tensor, gmm_log_vars: torch.Tensor) -> torch.Tensor:
        """
        Computes log p(z|c) for each component c using diagonal Gaussians.

        Args:
            z (torch.Tensor): Latent samples of shape [B, D].
            gmm_means (torch.Tensor): Component means of shape [C, D].
            gmm_log_vars (torch.Tensor): Component log-variances of shape [C, D].

        Returns:
            torch.Tensor: Log-likelihoods of shape [B, C].
        """
        # clamp for stability
        gmm_log_vars = torch.clamp(gmm_log_vars, min=self.gmm_logvar_clamp[0], max=self.gmm_logvar_clamp[1])
        scale = torch.exp(0.5 * gmm_log_vars).clamp(min=1e-3)
        dist = Normal(gmm_means.unsqueeze(0), scale.unsqueeze(0))  # (1,C,D)
        logp = dist.log_prob(z.unsqueeze(1)).sum(dim=-1)           # (B,C)
        return logp
    

    def forward(self, model_outputs, x_original, batch_indices: Optional[torch.Tensor] = None):
        """
        Computes the full VaDE loss from model outputs and original inputs.

        Args:
            model_outputs: Tuple of (recon_dist, latent_z, q, kmeans_loss, z_mean, z_log_var, gmm_params).
            x_original (torch.Tensor): Original input tensor of shape [B, T, N, F].
            batch_indices (Optional[torch.Tensor]): Sample indices into tau_star for distillation.

        Returns:
            Dict[str, torch.Tensor]: Dictionary of all individual loss terms and the total loss.
        """
        (recon_dist, latent_z, q, kmeans_loss, z_mean, z_log_var, gmm_params) = model_outputs
        device = z_mean.device
        B, T, N, F = x_original.shape
        x_flat = x_original.view(B, T, N * F)

        # Reconstruction loss
        with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
            reconstruction_loss = -(recon_dist.log_prob(x_flat.float())).mean()

        # Ensure q is normalized
        if q is not None:
            eps = 1e-8
            q = q.clamp_min(eps)
            q = q / q.sum(dim=-1, keepdim=True)

        # Activity regularizer: average over batch (matches TF effective scaling)
        activity_l1 = self.l1_activity_weight * torch.sum(torch.abs(z_log_var), dim=-1).mean() 

        # KL weight from scheduler
        klw = 0.0
        if self.kl_scheduler is not None:
            klw = float(self.kl_scheduler.get_weight())

        # KL terms
        z_mean32 = z_mean.float()
        z_log_var32 = z_log_var.float()  # bounded to (-8, 8) by the model

        if self.pretrain_mode:
            # Pretrain: weak standard-VAE KL against N(0, I).
            # This keeps the latent space compact and well-behaved
            # without imposing mixture structure too early.
            kl_vec = 0.5 * (
                z_mean32.pow(2) + z_log_var32.exp() - 1.0 - z_log_var32
            ).sum(dim=-1) / z_log_var32.shape[-1]
            kl_batch = klw * kl_vec.mean()
        else:
            # Main training: proper MC-KL against the GMM prior.
            with torch.amp.autocast(device_type=device.type, enabled=False):
                kl_vec = self._monte_carlo_kl(
                    z_mean32,
                    z_log_var32,
                    gmm_params["means"].float(),
                    gmm_params["log_vars"].float(),
                    gmm_params["prior"].float(),
                )
                kl_batch = klw * kl_vec

        # Init Losses
        tf_cluster = torch.tensor(0.0, device=device, dtype=reconstruction_loss.dtype)
        prior_loss = torch.tensor(0.0, device=device, dtype=reconstruction_loss.dtype)
        cat_cluster_loss = torch.tensor(0.0, device=device, dtype=reconstruction_loss.dtype)
        scatter_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)
        repel_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)
        distill_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)
        temporal_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)
        nonempty_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)


        # ----------------------------------------------------------------
        # Losses used in all modes

        if not torch.is_tensor(kmeans_loss):
            kmeans_loss = torch.as_tensor(kmeans_loss, device=device, dtype=reconstruction_loss.dtype)
        if q is not None:
            kmeans_loss = (self.kmeans_loss_weight * kmeans_loss).to(reconstruction_loss.dtype)

        repel_weight = self.repel_weight
        repel_length_scale = self.repel_length_scale          
        if repel_weight > 0.0:
            with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
                # Use data-derived centroids instead of (possibly frozen) GMM means
                if q is not None and latent_z is not None:
                    qf = q.float().detach()  # (B, C)
                    zf = latent_z.float()    # (B, D)
                    pi_b = qf.sum(dim=0).clamp_min(1e-8)  # (C,)
                    means = (qf.t() @ zf) / pi_b.unsqueeze(1)  # (C, D) — soft centroids
                else:
                    means = gmm_params["means"].float()
                
                C = means.size(0)
                diffs = means.unsqueeze(1) - means.unsqueeze(0)
                D2 = (diffs * diffs).sum(dim=-1)
                Kmat = torch.exp(-D2 / max(1e-9, 2.0 * (repel_length_scale ** 2)))
                Kmat = Kmat - torch.diag(torch.diag(Kmat))
                denom = float(max(1, C * C - C))
                repel_loss = (repel_weight * (Kmat.sum() / denom)).to(reconstruction_loss.dtype)


        # Non-empty floor on batch marginal q̄(c)
        nonempty_w = self.nonempty_weight
        if (nonempty_w > 0.0) and (q is not None):
            p = self.nonempty_p
            q_marg = q.mean(dim=0)  # (C,)

            base_floor = float(self.nonempty_floor)
            if self.teacher_marginal is not None:
                pi_t = self.teacher_marginal.to(q_marg.device)  # (C,)
                alpha = 0.9
                floor_c = torch.max(base_floor * torch.ones_like(pi_t),
                                    alpha * pi_t)
            else:
                floor_c = base_floor * torch.ones_like(q_marg)

            underuse = (floor_c - q_marg).clamp_min(0.0)
            pen = underuse.pow(p).sum()
            nonempty_loss = (nonempty_w * pen).to(reconstruction_loss.dtype)

        # ----------------------------------------------------------------
        # Losses only used in main training

        if not self.pretrain_mode and q is not None:
            z_for = latent_z
            logp = self._log_p_z_given_c(
                z_for.float(),
                gmm_params["means"].float(),
                gmm_params["log_vars"].float(),
            )
            post_like = torch.softmax(logp, dim=-1)
            tf_cluster = -(q * post_like).sum(dim=-1).mean() * self.tf_cluster_weight

            # Cat balance (optional)
            if self.reg_cat_clusters_weight > 0 and q is not None:
                cat_cluster_loss = self.reg_cat_clusters_weight * cluster_frequencies_regularizer(q)

            # Temporal cohesion on q(c|z)
            rho = self.temporal_cohesion_weight
            if (rho > 0.0) and (q is not None) and (q.size(0) > 1):
                diffs = (q[1:] - q[:-1]).abs().sum(dim=-1).mean()
                temporal_loss = (rho * diffs).to(reconstruction_loss.dtype)

            eta = self.reg_scatter_weight
            beta = self.reg_scatter_beta
            if eta > 0.0 and (q is not None):
                qf = q.float()                        # (B,C)
                z = z_mean.float()                    # (B,D)
                pi_b = qf.sum(dim=0).clamp_min(1e-8)  # (C,)
                mu = (qf.t() @ z) / pi_b.unsqueeze(1) # (C,D)
                diff = z.unsqueeze(1) - mu.unsqueeze(0)              # (B,C,D)
                scat_c = (qf.unsqueeze(-1) * diff.pow(2)).sum(dim=0) / pi_b.unsqueeze(1)  # (C,D)
                w = ((pi_b / pi_b.mean()).pow(-beta)).unsqueeze(1)   # (C,1)
                scatter_loss = eta * (w * scat_c).mean()
            else:
                scatter_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)

        # ----------------------------------------------------------------
        # Distillation
        if (self.lambda_distill > 0.0) and (self.tau_star is not None) and (batch_indices is not None):
            eps = 1e-8
            tau_batch = self.tau_star[batch_indices]  # (B,C)

            if self.distill_sharpen_T is not None and self.distill_sharpen_T > 0.0:
                logits_t = (tau_batch.clamp_min(eps)).log() / float(self.distill_sharpen_T)
                tau_batch = torch.softmax(logits_t, dim=-1)

            per_sample_ce = -(tau_batch * (q.clamp_min(eps).log())).sum(dim=-1)  # (B,)

            if self.distill_conf_weight:
                conf = tau_batch.max(dim=1).values
                thr = float(self.distill_conf_thresh)
                w_conf = ((conf - thr) / max(1e-6, (1.0 - thr))).clamp(min=0.0, max=1.0).detach()
            else:
                w_conf = None

            w_total = None
            if self.distill_use_class_reweight and (self.class_weight is not None):
                w_class = torch.matmul(tau_batch, self.class_weight.to(tau_batch.device))  # (B,)
                w_class = (w_class / w_class.mean().clamp_min(1e-8)).detach()
                w_total = w_class if w_conf is None else (w_class * w_conf)
            else:
                w_total = w_conf

            if w_total is not None:
                distill_loss = (w_total * per_sample_ce).mean()
            else:
                distill_loss = per_sample_ce.mean()

            distill_loss = (self.lambda_distill * distill_loss).to(reconstruction_loss.dtype)
        else:
            distill_loss = torch.tensor(0.0, device=x_original.device, dtype=reconstruction_loss.dtype)


        # Total loss
        total = (
            reconstruction_loss
            + kl_batch
            + cat_cluster_loss
            + temporal_loss
            + nonempty_loss
            + tf_cluster
            + kmeans_loss
            + activity_l1
            + scatter_loss
            + repel_loss
            + distill_loss
        )

        return {
            "total_loss": total,
            "reconstruct_loss": reconstruction_loss,
            "kl_surrogate": kl_batch,                               
            "kl_div": kl_batch,                        
            "kl_weight": torch.tensor(klw, device=device, dtype=reconstruction_loss.dtype),
            "tf_clust_loss": tf_cluster,
            "prior_loss": prior_loss,
            "kmeans_loss": kmeans_loss,
            "activity_l1": activity_l1,
            "cat_clust_loss": cat_cluster_loss,
            "distill_loss": distill_loss,
            "nonempty_loss": nonempty_loss,
            "temporal_loss": temporal_loss,
            "scatter_loss": scatter_loss,
            "repel_loss": repel_loss,
        }
    

##############
# Optimization
##############


def build_optimizer_generic(
    model: nn.Module,
    distill_head: Optional[nn.Module] = None,
    base_lr: float = 3e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Adam with weight decay on all parameters except a VQ codebook (decay would pull unused codes to the origin)."""
    named = list(deepof.clustering.model_utils_new.unwrap_dp(model).named_parameters())
    if distill_head is not None:
        named += list(distill_head.named_parameters())
    decay = [p for n, p in named if not n.endswith("codebook")]
    no_decay = [p for n, p in named if n.endswith("codebook")]
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.Adam(groups, lr=base_lr)


def build_optimizer_vade(
    model: nn.Module,
    base_lr: float = 3e-4,
    gmm_lr: float = 1e-4,    #3e-4 * 0.33       
) -> torch.optim.Optimizer:
    m = deepof.clustering.model_utils_new.unwrap_dp(model)
    gmm_params = [m.latent_space.gmm_means, m.latent_space.gmm_log_vars]
    if hasattr(m.latent_space, "prior") and isinstance(m.latent_space.prior, torch.nn.Parameter):
        gmm_params.append(m.latent_space.prior)
    gmm_ids = {id(p) for p in gmm_params}
    base_params = [p for p in m.parameters() if id(p) not in gmm_ids]
    return torch.optim.Adam(
        [
            {"params": base_params, "lr": base_lr},
            {"params": gmm_params, "lr": gmm_lr},
        ]
    )


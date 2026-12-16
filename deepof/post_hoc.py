# @author lucasmiranda42 and NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

"""Data structures and functions for analyzing supervised and unsupervised model results."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import pickle
import warnings
from collections import Counter, defaultdict
from itertools import product, combinations
from multiprocessing import cpu_count
from typing import Optional, Any, Dict, NewType, Union, Tuple, List, Sequence
from sklearn.cluster import MiniBatchKMeans
from scipy.special import logsumexp
from scipy.linalg import fractional_matrix_power
from scipy.ndimage import uniform_filter1d
from deeptime.markov import TransitionCountEstimator
from deeptime.markov.msm import MaximumLikelihoodMSM
import types

import numpy as np
import ot
import pandas as pd
import shap
import tqdm
import umap
from catboost import CatBoostClassifier


from joblib import Parallel, delayed
from pomegranate.distributions import Normal
from pomegranate._utils import _update_parameter
from pomegranate.hmm import DenseHMM
from scipy import stats
from seglearn import feature_functions
from seglearn.transform import FeatureRep
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
import torch

from deepof.legacy_smote_handling import SimpleSMOTE, ResampledClassifier

from deepof.config import PROGRESS_BAR_FIXED_WIDTH, CONTINUOUS_BEHAVIORS
import deepof.conditions
import deepof.data
import deepof.utils
from deepof.data_loading import get_dt, save_dt


# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)


def _fit_hmm_range(embeddings, states, min_states, max_states, covariance_type="diag"):
    """Auxiliary function for fitting a range of HMMs with different number of states.

    Deprecated: use cluster_number_selection (with plot_cluster_number_selection) to choose the number of clusters.

    Args:
        concat_embeddings (np.ndarray): Concatenated embeddings across all animal experiments.
        states (str): Whether to use AIC or BIC to select the number of states.
        min_states (int): Minimum number of states to use for the HMM.
        max_states (int): Maximum number of states to use for the HMM.
        covariance_type: Type of covariance matrix to use for the HMM. Can be either "full", "diag", or "sphere".

    """

    # Collect sequences, validate dims, crop to common length
    seq_list = [np.asarray(v) for v in embeddings.values()]
    if not seq_list:  # pragma: no cover
        raise ValueError("No sequences provided.")  
    d = seq_list[0].shape[1]
    for s in seq_list:
        if s.ndim != 2 or s.shape[1] != d:  # pragma: no cover
            raise ValueError(f"All sequences must be (T, {d}). Got {s.shape}.")
    min_T = min(s.shape[0] for s in seq_list)
    X = np.stack([s[:min_T].astype(np.float32, copy=False) for s in seq_list], axis=0)  # (N, T, D)
    n_obs = X.shape[0] * X.shape[1]

    def n_params(n_states, n_features, cov):
        cov = (cov or "diag").lower()
        if cov == "full":
            cov_params = n_features * (n_features + 1) // 2
        elif cov == "sphere":
            cov_params = 1
        else:  # diag
            cov_params = n_features
        per_state = n_features + cov_params
        return n_states * per_state + n_states * (n_states - 1)  # transitions only

    model_selection = []
    best_model, best_score = None, np.inf

    for i in tqdm.tqdm(range(min_states, max_states + 1)):
        try:
            used_cov = covariance_type
            try:
                m = DenseHMM([Normal(covariance_type=used_cov) for _ in range(i)]).fit(X)
            except Exception: # pragma: no cover
                if covariance_type != "diag":
                    used_cov = "diag"
                    m = DenseHMM([Normal(covariance_type="diag") for _ in range(i)]).fit(X)
                else: # pragma: no cover
                    raise

            ll = m.log_probability(X).numpy()
            total_ll = float(np.sum(ll)) if hasattr(ll, "__len__") else float(ll)

            k = n_params(i, d, used_cov)
            if states == "aic":
                score = 2.0 * k - 2.0 * total_ll
            elif states == "bic":
                score = k * np.log(max(1, n_obs)) - 2.0 * total_ll
            else:
                score = np.nan

            model_selection.append(float(score))

            if states in ("aic", "bic"):
                if score < best_score:
                    best_model, best_score = m, score
                else:
                    del m  # free non-best fit
            else:
                if best_model is None:
                    best_model = m

        except Exception: # pragma: no cover
            model_selection.append(np.inf)
            continue

    if best_model is None: # pragma: no cover
        raise RuntimeError("All HMM fits failed across the requested range.")
    return best_model, model_selection
    

def get_contrastive_soft_counts(
    coordinates,
    embeddings: Dict[str, np.ndarray],
    states: Union[str, int] = "bic",
    min_states: int = 2,
    max_states: int = 25,
    # Emissions
    reg_covar: float = 1e-5,
    sample_size: int = 500000,
    random_state: int = 0,
    # Sticky HMM
    p_stay: float = 0.95,
    # Optional priors (if soft_counts are given)
    soft_counts: Optional[Dict[str, np.ndarray]] = None,
    min_confidence: Optional[float] = 0.75,
    prior_weight: float = 1.0,
): # pragma: no cover  #legacy code
    """Extract soft counts for contrastive model.

    If `soft_counts` is provided, it is used as a per-frame prior over states (clusters),
    biasing the forward–backward posteriors (HMM smoothing) without running EM training.

    Notes:
      - If `soft_counts` is provided, K is taken from its second dimension (and AIC/BIC search is skipped).
      - Priors are applied as: log_emiss += prior_weight * log(soft_counts).
      - If min_confidence is not None, frames with max prior <= min_confidence are replaced by uniform priors.
    """
    eps = 1e-12

    # ---- helpers ----
    def _fit_diag_gmm(emb_dict, C, reg, max_n, covariance_type="diag", seed=0,):
        """Fit a diagonal GaussianMixture (sklearn) on a subset of embeddings."""
        Z = emb_dict.sample_windows_from_data(N_windows_tab=int(max_n / len(emb_dict)))[0]
        gm = GaussianMixture(
            n_components=C,
            covariance_type=covariance_type,
            reg_covar=reg,
            max_iter=200,
            tol=1e-3,
            random_state=seed,
            init_params="kmeans",
        )
        gm.fit(Z)
        return gm.means_.astype(np.float32), gm.covariances_.astype(np.float32), gm.weights_.astype(np.float32)

    def _log_emissions_diag(Z: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
        """Compute log p(Z_t | c) under diagonal Gaussians; returns [T, C]."""
        var = np.maximum(var, 1e-10)
        diff = Z[:, None, :] - mu[None, :, :]         # [T, C, D]
        quad = (diff * diff) / var[None, :, :]        # [T, C, D]
        quad = quad.sum(axis=2)                       # [T, C]
        logdet = np.log(var).sum(axis=1)              # [C]
        const = Z.shape[1] * np.log(2.0 * np.pi)
        return -0.5 * (const + logdet[None, :] + quad)

    def _make_sticky_A(pi: np.ndarray, p_stay: float) -> np.ndarray:
        """Construct sticky transition A = p_stay*I + (1-p_stay)*(1*π^T); row-stochastic and positive."""
        C = pi.shape[0]
        A = p_stay * np.eye(C, dtype=np.float64) + (1.0 - p_stay) * (np.ones((C, 1)) @ pi[None, :])
        A = np.maximum(A, 1e-12)
        return A / A.sum(axis=1, keepdims=True)

    def _logsumexp(x: np.ndarray, axis=-1, keepdims=True):
        """Stable log-sum-exp along an axis."""
        m = np.max(x, axis=axis, keepdims=True)
        return np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m

    def _forward_loglik(log_emiss: np.ndarray, log_A: np.ndarray, log_pi0: np.ndarray) -> float:
        """Run forward pass only and return the sequence log-likelihood (sum of per-step normalizers)."""
        T, C = log_emiss.shape
        alpha = log_pi0 + log_emiss[0]
        ll = _logsumexp(alpha, axis=-1, keepdims=True).squeeze(0).item()
        alpha -= _logsumexp(alpha, axis=-1, keepdims=True)
        for t in range(1, T):
            trans = alpha[:, None] + log_A
            alpha = log_emiss[t] + _logsumexp(trans, axis=0, keepdims=True).squeeze(0)
            ct = _logsumexp(alpha, axis=-1, keepdims=True).squeeze(0).item()
            ll += ct
            alpha -= ct
        return float(ll)

    def _forward_backward(log_emiss: np.ndarray, log_A: np.ndarray, log_pi0: np.ndarray) -> np.ndarray:
        """Compute posterior p(c_t | z_1:T) via forward–backward; returns [T, C] (rows sum to 1)."""
        T, C = log_emiss.shape
        alpha = np.empty((T, C), dtype=np.float64)
        beta = np.empty((T, C), dtype=np.float64)

        alpha[0] = log_pi0 + log_emiss[0]
        alpha[0] -= _logsumexp(alpha[0]).squeeze(0)
        for t in range(1, T):
            trans = alpha[t - 1][:, None] + log_A
            alpha[t] = log_emiss[t] + _logsumexp(trans, axis=0).squeeze(0)
            alpha[t] -= _logsumexp(alpha[t]).squeeze(0)

        beta[-1] = 0.0
        for t in range(T - 2, -1, -1):
            trans = log_A + (log_emiss[t + 1] + beta[t + 1])[None, :]
            beta[t] = _logsumexp(trans, axis=1).squeeze(1)
            beta[t] -= _logsumexp(beta[t]).squeeze(0)

        log_gamma = alpha + beta
        log_gamma -= _logsumexp(log_gamma, axis=1)
        return np.exp(log_gamma).astype(np.float32, copy=False)

    def _get_prior(key: str, T: int, K: int) -> Optional[np.ndarray]:
        """Fetch/align/normalize priors for a given key. Returns (T,K) or None."""
        if soft_counts is None or key not in soft_counts:
            return None

        P = get_dt(soft_counts, key).astype(np.float32, copy=False)  # supports TableDict-like too
        if P.ndim != 2:
            raise ValueError(f"soft_counts[{key}] must be (T,K). Got {P.shape}.")  # pragma: no cover
        if P.shape[1] != K:
            raise ValueError(f"K mismatch for {key}: soft_counts has {P.shape[1]}, expected {K}.")  # pragma: no cover

        # align length to embeddings
        if P.shape[0] < T:
            pad = np.full((T - P.shape[0], K), 1.0 / K, dtype=np.float32)
            P = np.vstack([P, pad])
        elif P.shape[0] > T:
            P = P[:T]

        # normalize + optional confidence gating
        P = np.maximum(P, eps)
        P /= P.sum(axis=1, keepdims=True)

        if min_confidence is not None:
            low = (np.max(P, axis=1) <= float(min_confidence))
            if np.any(low):
                P[low] = 1.0 / K

        return P

    # ---- select K ----
    def _fit_params_for_K(K: int, covariance_type: str = "diag") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _fit_diag_gmm(embeddings, K, reg_covar, sample_size, covariance_type, random_state)

    def _score_K(K: int, criterion: str) -> Tuple[float, float]:
        """caclulates the score for the given number of clusters (K)"""
        mu, var, pi = _fit_params_for_K(K)
        A = _make_sticky_A(pi.astype(np.float64), p_stay=float(p_stay))
        log_A = np.log(np.maximum(A, 1e-12))
        log_pi = np.log(np.maximum(pi.astype(np.float64), 1e-12))

        logL = 0.0
        T_total = 0
        for k in keys:
            cur_embedding = get_dt(embeddings, k)
            Z = cur_embedding.astype(np.float32, copy=False)
            log_emiss = _log_emissions_diag(Z, mu, var).astype(np.float64, copy=False)
            logL += _forward_loglik(log_emiss, log_A, log_pi)
            T_total += Z.shape[0]

        p = 2 * K * D + (K - 1)  # (means+vars) + mixture weights
        if criterion == "aic":
            score = 2 * p - 2 * logL
        elif criterion == "bic":
            score = p * np.log(max(T_total, 1)) - 2 * logL
        else:
            NotImplementedError("invalid states type, try \"aic\", \"bic\" or give a number of states / clusters directly") 
        return float(score), float(logL)

    # ---- prepare ----
    keys = list(embeddings.keys())
    if not keys:
        raise ValueError("Embeddings are empty.")  # pragma: no cover
    D = get_dt(embeddings, keys[0], only_metainfo=True)["shape"][1]

    # ---- determine K (skip selection if priors provided) ----
    model_selection: List[Tuple[int, float, float]] = []

    if soft_counts is not None:
        # infer K from priors (first overlapping key)
        k0 = next((k for k in keys if k in soft_counts), None)
        if k0 is None:
            raise ValueError("soft_counts provided but no keys overlap with embeddings.")  # pragma: no cover
        K_prior = int(get_dt(soft_counts, k0, only_metainfo=True)["shape"][1])

        if isinstance(states, int) and int(states) != K_prior:
            raise ValueError(f"states={states} but soft_counts implies K={K_prior}. They must match.")  # pragma: no cover
        K_best = K_prior

    else:
        # existing behavior
        if isinstance(states, int):
            K_best = int(states)
        else:
            crit = str(states).lower()
            Ks = list(range(max(2, min_states), max(min_states, max_states) + 1))
            best_score, K_best = None, None
            for K in tqdm.tqdm(Ks, desc=f"{'Optimizing number of clusters':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="step"):
                score, logL = _score_K(K, criterion=crit)
                model_selection.append((K, score, logL))
                if (best_score is None) or (score < best_score):
                    best_score, K_best = score, K

    # ---- final decode with best K and full covariance----
    mu, var, pi = _fit_params_for_K(K_best, covariance_type="diag")
    A = _make_sticky_A(pi.astype(np.float64), p_stay=float(p_stay))
    log_A = np.log(np.maximum(A, 1e-12))
    log_pi = np.log(np.maximum(pi.astype(np.float64), 1e-12))

    # ---- generate softcounts ----
    soft_counts_out = {}
    table_path = os.path.join(coordinates._project_path, coordinates._project_name, "Tables")

    for key in tqdm.tqdm(keys, desc=f"{'Extracting soft counts':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table"):
        Z = get_dt(embeddings, key).astype(np.float32, copy=False)
        log_emiss = _log_emissions_diag(Z, mu, var).astype(np.float64, copy=False)

        P = _get_prior(key, T=Z.shape[0], K=K_best)
        if P is not None:
            log_emiss = log_emiss + float(prior_weight) * np.log(np.maximum(P.astype(np.float64), eps))

        cur_soft_counts = _forward_backward(log_emiss, log_A, log_pi)
        table_path_key = os.path.join(table_path, str(key), f"{str(key)}_soft_counts")
        soft_counts_out[str(key)] = deepof.utils.save_dt(cur_soft_counts, table_path_key, coordinates._very_large_project)

    soft_counts_out = deepof.data.TableDict(
        soft_counts_out,
        typ="unsupervised_counts",
        table_path=table_path,
        exp_conditions=coordinates.get_exp_conditions,
    )

    return soft_counts_out



def get_supervised_chaos(
    coordinates,
    quality_threshold: float = 0.75,
    frac_bps_below: float = 0.5,
    chaos_suffix: str = "chaos",
):  
    """Create a supervised-annotations-like table dict containing only quality-based chaos labels.

    Deprecated: only used by softcounts_extraction_method="msm_chaos" (formerly "combined"), will be removed.

    Args:
        coordinates (coordinates): deepof.Coordinates object for the project at hand.
        quality_threshold (float): Per-bodypart quality threshold below which a bodypart is counted as low quality.
        frac_bps_below (float): Fraction of bodyparts that need to fall below ``quality_threshold`` for a frame
            to be flagged as chaotic for a given animal.
        chaos_suffix (str): Suffix used for per-animal chaos columns. Resulting columns are of the form
            ``"{animal_id}_{chaos_suffix}"``.

    Returns:
        supervised_chaos (table_dict): table dict with one table per experiment containing
            per-animal chaos columns and one additional ``"any_chaos"`` column.
    """
    quality = coordinates.get_quality()
    if quality is None: 
        raise ValueError("Could not obtain quality tables from coordinates.get_quality().")  # pragma: no cover

    animal_ids = coordinates._animal_ids
    if animal_ids is None or animal_ids == "":
        animal_ids = [""]
    elif len(animal_ids)>1:
        animal_ids = [aid + "_" for aid in animal_ids]
    keys = list(coordinates._tables.keys())
    table_path = os.path.join(coordinates._project_path, coordinates._project_name, "Tables")

    out = {}

    for key in keys:
        q_df = get_dt(quality, key).copy()
        pose = get_dt(coordinates._tables, key)
        chaos_df = pd.DataFrame(index=q_df.index.copy())

        per_animal_chaos = []
        for mid in animal_ids:
            cols = [c for c in q_df.columns if str(c).startswith(f"{mid}")]

            if len(cols) == 0: # pragma: no cover
                raise ValueError("Provided animal_id is not in quality table!")
            else:
                arr = q_df.loc[:, cols].to_numpy(dtype=np.float32, copy=True)
                bad = (~np.isfinite(arr)) | (arr < float(quality_threshold))
                frac_bad = bad.mean(axis=1)
                chaos = (frac_bad >= float(frac_bps_below)).astype(np.float32)

            chaos_df[f"{mid}{chaos_suffix}"] = chaos
            per_animal_chaos.append(chaos.astype(bool))

        chaos_df["anychaos"] = np.logical_or.reduce(per_animal_chaos).astype(np.float32)

        table_path_key = os.path.join(table_path, key, f"{key}_supervised_chaos")
        out[key] = deepof.utils.save_dt(
            chaos_df,
            table_path_key,
            coordinates._very_large_project,
        )

    return deepof.data.TableDict(
        out,
        typ="supervised_annotation",
        table_path=table_path,
        exp_conditions=coordinates.get_exp_conditions,
    )


def add_chaos_gates(
    coordinates,
    soft_counts_dict,
    soft_counts_chaos_dict,
    supervised_chaos,
    window_size: int,
):  
    """Combine regular and chaos-specific soft counts gate-wise.

    Deprecated: only used by softcounts_extraction_method="msm_chaos" (formerly "combined"), will be removed.

    Args:
        soft_counts_dict (dict): Dictionary mapping gate -> TableDict with regular soft counts.
        soft_counts_chaos_dict (dict): Dictionary mapping gate -> TableDict with chaos soft counts.
            Typically this contains a single gate generated from ``embedding_gates="any_chaos"``.
        supervised_annotations (table_dict): Table dict with frame-wise chaos annotations. Expected columns are
            ``"{animal_id}_chaos"`` and ``"any_chaos"``.
        extract_pair (list): Tuple of animal ids to extract.
        window_len (int): Window size used to produce the soft counts from frame-wise annotations.

    Returns:
        soft_counts_out (dict): Dictionary mapping gate -> TableDict with regular and chaos-specific
            soft counts concatenated along the feature axis.
    """

    out = {}
    chaos_cols = ["anychaos"]
    table_path = os.path.join(
        coordinates._project_path, coordinates._project_name, "Tables"
    ) 

    for gate, soft_counts_gate in soft_counts_dict.items():

        # get parallel soft_counts for chaos gmm detections
        soft_counts_chaos_gate = soft_counts_chaos_dict['behavior_combinations']

        result_gate = {}

        # add new chaos clusters for each soft_counts table
        for key in soft_counts_gate.keys():
            # Extract info
            ann = get_dt(supervised_chaos, key)
            sc1 = get_dt(soft_counts_gate, key).copy()
            sc2 = get_dt(soft_counts_chaos_gate, key).copy()  
            n_windows = sc1.shape[0]    
            needed_len = n_windows + window_size - 1
            ann_used = ann.iloc[:needed_len]


            # Check shapes
            n_windows = sc1.shape[0]
            if sc2.shape[0] != n_windows or not(ann_used.shape[0] >= n_windows): # pragma: no cover
                raise ValueError(
                    f"Soft_counts and soft_counts_chaos must have same length, annotations must have same lenght or longer (Error at key{key!r}): "
                    f"{sc1.shape[0]} vs {sc2.shape[0]} vs {ann.shape[0]}"
                )            

            per_signal = []
            for col in chaos_cols:
                raw = ann_used[col].to_numpy(dtype=np.float32, copy=False)
                win = np.convolve(
                    raw,
                    np.ones(window_size, dtype=np.float32),
                    mode="valid",
                ) > 0
                if win.shape[0] != n_windows: # pragma: no cover
                    raise ValueError(
                        f"Convolved length mismatch for key {key!r}, column {col!r}: "
                        f"{win.shape[0]} vs expected {n_windows}"
                    )
                per_signal.append(win)

            chaos_mask = np.logical_or.reduce(per_signal)

            # regular states only on non-chaotic windows
            sc1[chaos_mask, :] = 0

            # chaos states only on chaotic windows
            sc2[~chaos_mask, :] = 0

            # keep only the chaotic half from the chaos extractor
            n_cols_chaos = sc2.shape[1]
            if n_cols_chaos % 2 != 0: # pragma: no cover
                raise ValueError(
                    f"Chaos soft counts for key {key!r} have an odd number of columns "
                    f"({n_cols_chaos}); expected two equally sized chaos/non-chaos blocks."
                )

            combined = np.concatenate([sc1, sc2[:, n_cols_chaos // 2 :]], axis=1)

            gate_tag = _gate_to_tag(gate)
            table_path_key = os.path.join(
                table_path, key, f"{key}_soft_counts_combined_{gate_tag}"
            )
            result_gate[key] = deepof.utils.save_dt(
                combined,
                table_path_key,
                coordinates._very_large_project,
            )

        out[gate] = deepof.data.TableDict(
            result_gate,
            typ="unsupervised_counts",
            table_path=table_path,
            exp_conditions=coordinates.get_exp_conditions,
        )

    return out


def _cache_embeddings(
    coordinates,
    embeddings,
    keys: list,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:  
    """Cache embeddings in memory (unless very large project) and return lengths."""
    Z_by_key = (
        {k: np.asarray(get_dt(embeddings, k), dtype=np.float32) for k in keys}
        if not coordinates._very_large_project else {}
    )
    emb_len = {
        k: (
            Z_by_key[k].shape[0]
            if k in Z_by_key
            else get_dt(embeddings, k, only_metainfo=True)["shape"][0]
        )
        for k in keys
    }
    return Z_by_key, emb_len

def _get_Z(Z_by_key: dict, embeddings: dict, key: str) -> np.ndarray: 
    """Retrieve embedding array for a key, loading from disk if not cached."""
    Z = Z_by_key.get(key)
    if Z is None:
        Z = np.asarray(get_dt(embeddings, key), dtype=np.float32)
    return Z


def _mask_to_runs(mask: np.ndarray, min_len: int = 2) -> List[Tuple[int, int]]: 
    mask = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(mask)
    if idx.size == 0: # pragma: no cover
        return []
    cut = np.where(np.diff(idx) > 1)[0]
    runs = []
    s = idx[0]
    for c in cut:
        e = idx[c] + 1
        if (e - s) >= min_len:
            runs.append((int(s), int(e)))
        s = idx[c + 1]
    e = idx[-1] + 1
    if (e - s) >= min_len:
        runs.append((int(s), int(e)))
    return runs


def _pcca_memberships(msm_model, n_macrostates: int) -> np.ndarray: 
    """Extract PCCA soft memberships (n_active, n_macrostates) from a deeptime MSM."""
    pcca = msm_model.pcca(int(n_macrostates))
    for attr in ("memberships", "chi"):
        if hasattr(pcca, attr):
            return np.asarray(getattr(pcca, attr), dtype=np.float32)
    raise RuntimeError("Could not obtain PCCA memberships. Check deeptime version.") # pragma: no cover


def _temporal_smooth(P: np.ndarray, win: int) -> np.ndarray: 
    """Apply a uniform moving-average along axis 0 (frames) of a 2-D softcount matrix."""
    if win is None or win <= 1 or P.shape[0] < win:
        return P
    out = uniform_filter1d(P.astype(np.float32), size=win, axis=0, mode="nearest")
    # re-normalise rows
    rs = out.sum(axis=1, keepdims=True)
    rs = np.maximum(rs, 1e-12)
    return out / rs


def _get_gating_series_and_gates(
    coordinates,
    animal_ids,
    window_size: int,
    supervised_annotations=None,
    embedding_gates: Any = "Center",
    keys: Optional[list] = None,
) -> Tuple[Dict[str, Dict], list]:
    """Return per-key gating series and the gate labels used downstream. keys: keys of the embeddings; those of
    per-animal embeddings ("<video>::<animal>") get the gating series of their video."""
    dist_series_dict = get_pairwise_distances(
        coordinates,
        window_size,
        supervised_annotations=supervised_annotations,
        embedding_gates=embedding_gates,
        behavior_combinations=True,
    )
    if keys is not None:
        sep = deepof.data.PER_ANIMAL_SEP
        for key in keys:
            if key not in dist_series_dict and sep in str(key):
                dist_series_dict[key] = dist_series_dict[str(key).rsplit(sep, 1)[0]]

    first_key = list(dist_series_dict.keys())[0]
    gates = list(dist_series_dict[first_key].keys())

    if len(animal_ids) == 1 or len(animal_ids) > 4:
        gates = gates[:1] if gates else [""]

    return dist_series_dict, gates


def compute_gate_edges(
    coordinates,
    animal_ids: list,
    *,
    keys: Optional[list] = None,
    window_size: int = 12,
    supervised_annotations=None,
    M_gates: int = 3,
    embedding_gates: Any = "Center",
    fixed_edges: Optional[list] = None,
) -> Optional[Dict[Any, np.ndarray]]: 
    """
    Precompute bin edges for distance-gated extraction.

    Behavior is intentionally identical to the original in-function logic:
    - supervised gating -> return None
    - fixed_edges provided -> validate and use them
    - otherwise -> compute quantile edges from the full gating series
    """
    if animal_ids is None:
        animal_ids = coordinates._animal_ids

    if not isinstance(embedding_gates, str):
        M_gates = 2 ** len(set(embedding_gates))

    dist_series_dict, gates = _get_gating_series_and_gates(
        coordinates=coordinates,
        animal_ids=animal_ids,
        window_size=window_size,
        supervised_annotations=supervised_annotations,
        embedding_gates=embedding_gates,
        keys=keys,
    )

    if keys is None:
        keys = list(dist_series_dict.keys())

    if len(animal_ids) == 1 or len(animal_ids) > 4:
        M_gates = 1

    if supervised_annotations is not None:
        return None

    if fixed_edges is not None:
        if len(fixed_edges) != M_gates + 1: # pragma: no cover
            raise ValueError("fixed_edges must have length \"M_gates\"+1")
        edges = np.asarray(fixed_edges, dtype=np.float64).copy()
        edges[0], edges[-1] = -np.inf, np.inf
        return {gate: edges.copy() for gate in gates}

    qs = np.linspace(0, 1, M_gates + 1)
    gate_edges = {}

    for gate in gates:
        full_g = np.concatenate([dist_series_dict[key][gate] for key in keys])
        edges = np.nanquantile(full_g, qs).astype(np.float64)
        edges[0], edges[-1] = -np.inf, np.inf
        gate_edges[gate] = edges

    return gate_edges


def _build_gate_masks(
    keys: list,
    emb_len: Dict[str, int],
    dist_series_dict: Dict[str, Dict],
    gates: list,
    M_gates: int,
    supervised_annotations=None,
    gate_edges: Optional[Dict[Any, np.ndarray]] = None,
) -> Dict[Any, Dict[int, Dict[str, np.ndarray]]]:  
    """Build per-(gate, bin, key) masks exactly as in the original code."""
    gate_masks: Dict[Any, Dict[int, Dict[str, np.ndarray]]] = {}

    for gate in gates:
        full_g = np.concatenate([dist_series_dict[key][gate] for key in keys])
        gate_masks[gate] = {}

        if supervised_annotations is not None:
            for b in range(M_gates):
                in_bin = (full_g == b)
                gate_masks[gate][b] = {}
                cum = 0
                for key in keys:
                    T = emb_len[key]
                    gate_masks[gate][b][key] = in_bin[cum:cum + T]
                    cum += T
        else:
            if gate_edges is None:
                raise ValueError(
                    "gate_edges must be provided when supervised_annotations is None. "
                    "Use compute_gate_edges() first."
                )

            edges = np.asarray(get_gate_entry(gate_edges, gate), dtype=np.float64)
            if len(edges) != M_gates + 1: # pragma: no cover
                raise ValueError(
                    f"gate_edges[{gate!r}] must have length {M_gates + 1}, got {len(edges)}"
                )

            for b in range(M_gates):
                in_bin = (full_g > edges[b]) & (full_g <= edges[b + 1])
                gate_masks[gate][b] = {}
                cum = 0
                for key in keys:
                    T = emb_len[key]
                    gate_masks[gate][b][key] = in_bin[cum:cum + T]
                    cum += T

    return gate_masks


def _reservoir_sample(segments: List[np.ndarray], n: int, seed: int = 0) -> np.ndarray: 
    """Reservoir-sample up to n rows from a list of 2-D arrays without full concat."""
    rng = np.random.default_rng(seed)
    total = sum(s.shape[0] for s in segments)
    if total <= n:
        return np.concatenate(segments, axis=0)

    # pre-allocate reservoir
    D = segments[0].shape[1]
    buf = np.empty((n, D), dtype=np.float32)
    filled = 0
    seen = 0

    for seg in segments:
        for row in seg:
            if filled < n:
                buf[filled] = row
                filled += 1
            else:
                j = int(rng.integers(0, seen + 1))
                if j < n:
                    buf[j] = row
            seen += 1

    return buf[:filled]


class _StreamingReservoir:
    """_reservoir_sample with the segments added one at a time: gives the same rows for the same segments in the same
    order, without keeping the segments (or the arrays they are views of) alive. total = number of rows that will be
    added (known beforehand from the gate masks)."""

    def __init__(self, n: int, total: int, seed: int = 0):
        self.n = int(n)
        self.keep_all = total <= self.n
        self.rng = np.random.default_rng(seed)
        self.parts: List[np.ndarray] = []
        self.buf = None
        self.filled = 0
        self.seen = 0

    def add(self, seg: np.ndarray):
        if self.keep_all:
            self.parts.append(np.array(seg, copy=True))
            return
        if self.buf is None:
            self.buf = np.empty((self.n, seg.shape[1]), dtype=np.float32)
        for row in seg:
            if self.filled < self.n:
                self.buf[self.filled] = row
                self.filled += 1
            else:
                j = int(self.rng.integers(0, self.seen + 1))
                if j < self.n:
                    self.buf[j] = row
            self.seen += 1

    def sample(self) -> np.ndarray:
        return np.concatenate(self.parts, axis=0) if self.keep_all else self.buf[:self.filled]


def _gating_series_from_distances(
    *,
    coordinates,
    keys,
    window_len: int,
    animal_pairs,
    bodypart: str,
) -> Dict[str, Dict]:
    """Compute per-window gating series based on pairwise bodypart distances."""
    out: Dict[str, Dict] = {}
    kern = np.ones(window_len, dtype=np.float32)

    for key in keys:
        tab = get_dt(coordinates._tables, key)
        out[key] = {}

        for a_id, b_id in animal_pairs:
            # Validate bodypart existence (at least for "x"; "y" checked implicitly later)
            cx = (f"{a_id}_{bodypart}", "x")
            if cx not in tab.columns:  # pragma: no cover
                raise KeyError(
                    f"Bodypart column {cx} not found in table '{key}'. "
                    f"Available: {[c for c in tab.columns if isinstance(c, tuple) and len(c) == 2 and c[1] == 'x'][:10]}..."
                )

            ax = tab[(f"{a_id}_{bodypart}", "x")].to_numpy(np.float64)
            ay = tab[(f"{a_id}_{bodypart}", "y")].to_numpy(np.float64)
            bx = tab[(f"{b_id}_{bodypart}", "x")].to_numpy(np.float64)
            by = tab[(f"{b_id}_{bodypart}", "y")].to_numpy(np.float64)

            dist_raw = np.sqrt((ax - bx) ** 2 + (ay - by) ** 2).astype(np.float32)

            # Guard against all-NaN
            mask = np.isfinite(dist_raw)
            if mask.any():
                idx = np.arange(dist_raw.size)
                dist_raw = np.interp(idx, idx[mask], dist_raw[mask]).astype(np.float32)
            else:
                dist_raw = np.zeros_like(dist_raw)

            out[key][(a_id, b_id)] = np.convolve(
                dist_raw, kern / window_len, mode="valid"
            )

    return out


def _gating_series_from_behaviors(
    *,
    coordinates,
    keys,
    window_len: int,
    supervised_annotations,
    behaviors: Sequence[str],
    behavior_combinations: bool,
) -> Dict[str, Dict]:
    """Compute per-window gating series based on supervised behavior(s)."""
    out: Dict[str, Dict] = {}
    kern = np.ones(window_len, dtype=np.float32)

    for key in keys:
        tab = get_dt(coordinates._tables, key)
        out[key] = {}

        sup = get_dt(supervised_annotations, key)

        cols = []
        for beh in behaviors:  # deterministic order supplied by dispatcher
            raw = sup[beh].to_numpy()
            win = (np.convolve(raw, kern, mode="valid") > 0).astype(np.int32)

            if not behavior_combinations:
                out[key][beh] = win
            else:
                cols.append(win)

        if behavior_combinations and cols:
            arr = np.array(cols, dtype=np.int32)  # (n_beh, T)
            powers = 2 ** np.arange(len(cols), dtype=np.int32)
            out[key]["behavior_combinations"] = (powers @ arr).astype(np.int32)

        # Keep behavior gating independent of pose-table length sanity checks;
        # if tables mismatch in length, it will fail naturally at convolution time.

    return out


def get_pairwise_distances(
    coordinates,
    window_len: int,
    supervised_annotations=None,
    embedding_gates: Any = "Nose",
    behavior_combinations: bool = True,
) -> Dict[str, Dict]:
    """
    Per-window gating series: pairwise distances OR behavior-combination codes.

    Fixes vs original:
      - deterministic behavior ordering (sorted, not set)
      - guards against all-NaN distance columns
      - reports which behaviors were dropped
      - validates bodypart existence in distance mode
    """
    animal_ids = coordinates._animal_ids
    keys = list(coordinates._tables.keys())

    # ---- decide mode + precompute gate definitions ----
    gating_mode = None
    animal_pairs = None
    behaviors = None

    # distance gating: only in multi-animal, unsupervised mode, and single bodypart string
    if (
        animal_ids
        and 2 <= len(animal_ids) <= 4
        and supervised_annotations is None
        and isinstance(embedding_gates, str)
    ):
        gating_mode = "distances"
        animal_pairs = list(combinations(list(animal_ids), 2))

    # behavior gating: supervised annotations available
    elif animal_ids and supervised_annotations is not None:
        if isinstance(embedding_gates, str):
            embedding_gates = [embedding_gates]

        requested = sorted(set(embedding_gates))

        first_key = list(supervised_annotations.keys())[0]
        available = set(
            get_dt(supervised_annotations, first_key, only_metainfo=True)["columns"]
        )

        valid = [b for b in requested if b in available]
        dropped = [b for b in requested if b not in available]

        if dropped:  # pragma: no cover
            print(f"[gating] Dropped unavailable behaviors: {dropped}")
        if valid:
            gating_mode = "behaviors"
            behaviors = valid
        else:  # pragma: no cover
            print("[gating] No valid behaviors remain; falling back to no gating.")

    # ---- compute series ----
    if gating_mode == "distances":
        return _gating_series_from_distances(
            coordinates=coordinates,
            keys=keys,
            window_len=window_len,
            animal_pairs=animal_pairs,
            bodypart=str(embedding_gates),
        )

    if gating_mode == "behaviors":
        return _gating_series_from_behaviors(
            coordinates=coordinates,
            keys=keys,
            window_len=window_len,
            supervised_annotations=supervised_annotations,
            behaviors=behaviors,
            behavior_combinations=behavior_combinations,
        )

    # ---- no gating fallback ----
    out: Dict[str, Dict] = {}
    kern = np.ones(window_len, dtype=np.float32)
    for key in keys:
        tab = get_dt(coordinates._tables, key)
        out[key] = {
            "": np.convolve(
                np.ones(tab.shape[0], dtype=np.float32),
                kern / window_len,
                mode="valid",
            )
        }

    return out

def get_gate_entry(gate_dict: dict, gate: Any) -> Any:
    """Return gate_dict[gate], treating animal pairs as unordered: ("a", "b") and ("b", "a") are the same gate."""
    if gate in gate_dict:
        return gate_dict[gate]
    if isinstance(gate, tuple) and gate[::-1] in gate_dict:
        return gate_dict[gate[::-1]]
    raise KeyError(f"Gate {gate!r} not found. Available gates: {list(gate_dict.keys())}")

def _gate_to_tag(gate: Any) -> str:
    """Convert a gate key to a filesystem-safe tag."""
    if isinstance(gate, tuple):
        return "_".join(map(str, gate))
    if gate in ("", None):
        return "all"
    return str(gate).replace(os.sep, "-").replace(" ", "_")


def _preprocess_gates(
    coordinates,
    embeddings: Dict[str, np.ndarray],
    animal_ids: Optional[List[str]],
    window_size: int,
    supervised_annotations,
    M_gates: int,
    embedding_gates: Any,
    gate_edges: Optional[Dict[Any, np.ndarray]],
) :

    keys = list(embeddings.keys())
    if not keys:
        raise ValueError("Embeddings are empty.")

    if animal_ids is None:
        animal_ids = coordinates._animal_ids

    # cache embeddings + lengths
    Z_by_key, emb_len = _cache_embeddings(coordinates, embeddings, keys)

    # compute effective number of bins (M_gates)
    M_gates_eff = int(M_gates)
    if not isinstance(embedding_gates, str):
        M_gates_eff = 2 ** len(set(embedding_gates))

    # Distance gates need animal pairs (a single gate for one animal, as in compute_gate_edges);
    # behavior gates work per animal and keep their gates
    if supervised_annotations is None and (len(animal_ids) == 1 or len(animal_ids) > 4):
        M_gates_eff = 1

    # gating series + masks
    dist_series_dict, gates = _get_gating_series_and_gates(
        coordinates=coordinates,
        animal_ids=animal_ids,
        window_size=window_size,
        supervised_annotations=supervised_annotations,
        embedding_gates=embedding_gates,
        keys=keys,
    )

    gate_masks = _build_gate_masks(
        keys=keys,
        emb_len=emb_len,
        dist_series_dict=dist_series_dict,
        gates=gates,
        M_gates=M_gates_eff,
        supervised_annotations=supervised_annotations,
        gate_edges=gate_edges,
    )

    return (
        keys,
        gates,
        gate_masks,
        Z_by_key,
        M_gates_eff,
    )

def get_contrastive_soft_counts_gmm(
    coordinates,
    embeddings: Dict[str, np.ndarray],
    animal_ids: list,
    window_size: int = 12,
    supervised_annotations=None,
    N_clusters_per_gate: list = [16,4,4],
    M_gates: int = 3,
    gate_edges: Optional[Dict[Any, np.ndarray]] = None,
    reg_covar: float = 1e-5,
    sample_size: int = 200000,
    random_state: int = 0,
    embedding_gates: Any = "Center",
    temporal_smooth_win: Optional[int] = 3,
    table_suffix: str = "",
):  
    """
    Distance/behavior-gated GMM decoder.

    table_suffix: appended to the names of the soft count tables saved in the project (very large projects), so that
        parallel runs on the same project (e.g. with different gates) do not overwrite each other's tables.

    Returns:
        Dict[Any, TableDict]: one soft-count TableDict per gate.
        For pairwise distance gating, keys are animal pairs like ("A", "B").
    """

    if isinstance(N_clusters_per_gate, int):
        N_clusters_per_gate = [N_clusters_per_gate]*M_gates
    elif isinstance(N_clusters_per_gate, List) and len(N_clusters_per_gate) != M_gates:
        N_clusters_per_gate=[N_clusters_per_gate[0]]*M_gates
        warning_message = (
            "\033[38;5;208m\n"  # Set text color to orange
            "Warning! If numbers of clusters per gate are given as a list, the list must be as long as the number\n"
            f"of gates that were given. For {M_gates} instead the clusters per gate {N_clusters_per_gate} will be used!.\n"
            "\033[0m"  # Reset text color
        )
        warnings.warn(warning_message)
    
    
    (
        keys,
        gates,
        gate_masks,
        Z_by_key,
        M_gates_eff,
    ) = _preprocess_gates(
        coordinates=coordinates,
        embeddings=embeddings,
        animal_ids=animal_ids,
        window_size=window_size,
        supervised_annotations=supervised_annotations,
        M_gates=M_gates,
        embedding_gates=embedding_gates,
        gate_edges=gate_edges,
    )
    # Only the effective gates get clusters (e.g. a single distance gate for one animal)
    N_clusters_per_gate = N_clusters_per_gate[:M_gates_eff]

    # ---- fit GMM per (gate, bin) ----
    models: Dict[Any, List] = {}
    total_steps = len(gates) * M_gates_eff

    with tqdm.tqdm(
        total=total_steps,
        desc=f"{'Fit GMMs':<{PROGRESS_BAR_FIXED_WIDTH}}",
        unit="gmm",
    ) as pbar:
        for gate_idx, gate in enumerate(gates):
            models[gate] = []
            for b in range(M_gates_eff):
                seed_b = int(random_state + 17 * b + 3 * gate_idx)

                bin_segments = []
                n_windows = 0
                for key in keys:
                    Z = _get_Z(Z_by_key, embeddings, key)
                    mask = gate_masks[gate][b][key]
                    idx = np.flatnonzero(mask)
                    n_windows += idx.size
                    if idx.size > 0:
                        bin_segments.append(Z[idx, :])

                if n_windows < max(10, N_clusters_per_gate[b]):
                    models[gate].append(None)
                    pbar.update(1)
                    continue

                X_fit = _reservoir_sample(bin_segments, int(sample_size), seed=seed_b)

                gmm = GaussianMixture(
                    n_components=int(N_clusters_per_gate[b]),
                    covariance_type="full",
                    reg_covar=float(reg_covar),
                    random_state=seed_b,
                    init_params="kmeans",
                    max_iter=200,
                    tol=1e-3,
                ).fit(X_fit)

                models[gate].append({"gmm": gmm})
                pbar.update(1)

    # ---- decode per gate ----
    K_total = np.sum(np.array(N_clusters_per_gate))
    soft_counts_out_by_gate = {gate: {} for gate in gates}
    table_path = os.path.join(
        coordinates._project_path, coordinates._project_name, "Tables"
    )
    N_cumulative_clusters=np.cumsum([0]+N_clusters_per_gate)

    for key in tqdm.tqdm(
        keys,
        desc=f"{'Decode softcounts (GMM)':<{PROGRESS_BAR_FIXED_WIDTH}}",
        unit="table",
    ):
        Z0 = _get_Z(Z_by_key, embeddings, key)

        for  gate_idx, gate in enumerate(gates):
            P = np.full((Z0.shape[0], K_total), float(1e-4), dtype=np.float32)

            for b in range(M_gates_eff):
                model = models[gate][b]
                mask = gate_masks[gate][b][key]
                block = slice(
                    N_cumulative_clusters[b],
                    N_cumulative_clusters[b+1],
                )

                if model is None:
                    if np.any(mask):
                        P[mask, block] = 1.0 / N_clusters_per_gate[b]
                    continue

                idx = np.flatnonzero(mask)
                if idx.size == 0:
                    continue

                Z = Z0[idx, :]
                R = model["gmm"].predict_proba(Z).astype(np.float32, copy=False)
                P[idx, block] = R

            if temporal_smooth_win and temporal_smooth_win > 1:
                P = _temporal_smooth(P, temporal_smooth_win)

            rs = P.sum(axis=1, keepdims=True)
            P = P / np.maximum(rs, 1e-12)

            gate_tag = _gate_to_tag(gate)
            table_path_key = os.path.join(
                table_path, key, f"{key}_soft_counts_gmm_{gate_tag}{table_suffix}"
            )
            soft_counts_out_by_gate[gate][key] = deepof.utils.save_dt(
                P, table_path_key, coordinates._very_large_project
            )

    return {
        gate: deepof.data.TableDict(
            soft_counts_out_by_gate[gate],
            typ="unsupervised_counts",
            table_path=table_path,
            exp_conditions=coordinates.get_exp_conditions,
        )
        for gate in gates
    }


class _WeightedScaler(StandardScaler):
    """StandardScaler followed by fixed column weights: the columns keep unequal shares of the distances used for the
    microstates and the decoding (e.g. the social part of per-animal embeddings, see soft_counts_from_embeddings)."""

    def __init__(self, column_weights=None, with_std=True):
        super().__init__(with_std=with_std)
        self.column_weights = column_weights

    def transform(self, X, copy=None):
        Xs = super().transform(X, copy=copy)
        return Xs * np.asarray(self.column_weights, dtype=Xs.dtype)[None, :]  # dtype kept (kmeans)


def _fit_microstates_kmeans(
    *,
    seg_spatial: List[np.ndarray],
    sample_size: int,
    seed: int,
    n_micro: int,
    min_micro_per_macro: int,
    N_clusters_per_gate: int,
    standardize: bool = True,
):
    """
    Fit scaler + kmeans microstates on sampled frames from seg_spatial.
    """
    X_fit = _reservoir_sample(seg_spatial, int(sample_size), seed=seed)
    return _fit_microstates_on_sample(X_fit, seed=seed, n_micro=n_micro, min_micro_per_macro=min_micro_per_macro,
                                      N_clusters_per_gate=N_clusters_per_gate, standardize=standardize)


def _fit_microstates_on_sample(X_fit: np.ndarray, *, seed: int, n_micro: int, min_micro_per_macro: int,
                               N_clusters_per_gate: int, column_weights: Optional[np.ndarray] = None,
                               standardize: bool = True):
    """Fit scaler + kmeans microstates on already sampled frames. column_weights: weights of the standardized
    columns (None: all columns count equally). standardize=False: the columns are only centred and keep their scale
    (embeddings in the view space, whose scale is meaningful)."""
    scaler = (StandardScaler(with_std=standardize) if column_weights is None
              else _WeightedScaler(column_weights, with_std=standardize))
    X_fit = scaler.fit_transform(X_fit)

    n_micro_eff = int(
        min(
            n_micro,
            max(
                min_micro_per_macro * N_clusters_per_gate,
                X_fit.shape[0] // 50,
            ),
        )
    )
    n_micro_eff = max(n_micro_eff, 2)

    kmeans = MiniBatchKMeans(
        n_clusters=n_micro_eff,
        batch_size=4096,
        max_iter=200,
        random_state=seed,
        init="k-means++",
        n_init="auto",
    ).fit(X_fit)

    return scaler, kmeans, n_micro_eff


def _segments_to_dtrajs(*, seg_temporal: List[np.ndarray], scaler, kmeans):
    """
    Convert temporal segments to discrete trajectories (microstate indices).
    """
    dtrajs = []
    for seg in seg_temporal:
        Xs = scaler.transform(seg)
        dtrajs.append(np.asarray(kmeans.predict(Xs), dtype=np.int32))
    return dtrajs


def _get_active_state_symbols(count_model, msm):
    """
    Try to extract active state symbols (microstate ids) robustly across model versions.
    Returns:
        active_syms: np.ndarray[int32] of shape (n_active,) or None
        n_msm: int or None
    """
    import types

    n_msm = msm.n_states if hasattr(msm, "n_states") else None
    active_syms = None

    for src in (count_model, msm):
        for attr in ("active_set", "state_symbols"):
            cand = getattr(src, attr, None)
            if (
                cand is not None
                and not isinstance(cand, types.MethodType)
                and not isinstance(cand, types.FunctionType)
            ):
                cand = np.asarray(cand, dtype=np.int32)
                if n_msm is None or cand.shape[0] == n_msm:
                    active_syms = cand
                    return active_syms, n_msm

    return None, n_msm


def _fit_pcca_memberships(
    *,
    dtrajs,
    lagtime: int,
    N_clusters_per_gate: int,
    pcca: bool = True,
):
    """
    Fit MSM + PCCA. With pcca=False only the MSM is fitted and the memberships are uniform placeholders (for the
    macro methods of _regroup_macrostates that replace them; PCCA+ takes minutes for many states).

    Returns dict with:
      active_syms : (n_active,) microstate ids in k-means label space
      chi         : (n_active, N_clusters_per_gate) PCCA memberships
      P_micro     : (n_active, n_active) MSM transition matrix at `lagtime`
      pi_micro    : (n_active,) stationary distribution
      P_macro     : (K, K) coarse-grained transitions  (K = N_clusters_per_gate)
      pi_macro    : (K,)
      lagtime     : int
    or None on failure.
    """
    counts_est = TransitionCountEstimator(
        lagtime=int(lagtime),
        count_mode="sliding",
    ).fit(dtrajs)
    count_model = counts_est.fetch_model()

    msm = MaximumLikelihoodMSM(reversible=True).fit(count_model).fetch_model()

    active_syms, n_msm = _get_active_state_symbols(count_model, msm)

    n_active = active_syms.shape[0] if active_syms is not None else (n_msm or 0)
    if n_active < 2:
        return None

    if active_syms is None:
        active_syms = np.arange(n_active, dtype=np.int32)

    K_request = int(min(N_clusters_per_gate, n_active))
    if K_request < 2:  # pragma: no cover
        return None

    # Transition matrix / stationary on the *active* set (same order as chi rows)
    P_micro = np.asarray(msm.transition_matrix, dtype=np.float64)
    if P_micro.shape != (n_active, n_active):  # pragma: no cover
        return None
    P_micro = _row_normalize(P_micro)

    if hasattr(msm, "stationary_distribution") and msm.stationary_distribution is not None:
        pi_micro = np.asarray(msm.stationary_distribution, dtype=np.float64).reshape(-1)
    else:  # pragma: no cover
        pi_micro = np.ones(n_active, dtype=np.float64)
    pi_micro = np.maximum(pi_micro, 0.0)
    pi_micro = pi_micro / max(pi_micro.sum(), 1e-12)

    pcca = msm.pcca(int(K_request)) if pcca else None
    chi_eff = None if pcca is not None else np.full((n_active, K_request), 1.0 / K_request, dtype=np.float32)
    for attr in ("memberships", "chi"):
        if hasattr(pcca, attr):
            chi_eff = np.asarray(getattr(pcca, attr), dtype=np.float32)
            break
    if chi_eff is None:  # pragma: no cover
        raise RuntimeError("Could not obtain PCCA memberships. Check deeptime version.")
    if chi_eff.shape[0] != n_active:  # pragma: no cover
        return None

    # Prefer deeptime's coarse matrix when it matches K_request
    P_macro_eff = None
    pi_macro_eff = None
    if hasattr(pcca, "coarse_grained_transition_matrix"):
        cand = np.asarray(pcca.coarse_grained_transition_matrix, dtype=np.float64)
        if cand.shape == (K_request, K_request) and np.all(np.isfinite(cand)):
            P_macro_eff = _row_normalize(np.clip(cand, 0.0, None))
    if hasattr(pcca, "coarse_grained_stationary_probability"):
        cand = np.asarray(pcca.coarse_grained_stationary_probability, dtype=np.float64).reshape(-1)
        if cand.shape[0] == K_request:
            pi_macro_eff = cand

    if P_macro_eff is None or pi_macro_eff is None:
        P_macro_eff, pi_macro_eff = _coarse_grain_transition(P_micro, pi_micro, chi_eff)

    # Pad to a fixed N_clusters_per_gate so decode blocks have constant width
    if chi_eff.shape[1] == N_clusters_per_gate:
        chi = chi_eff.astype(np.float32, copy=False)
        P_macro = P_macro_eff
        pi_macro = pi_macro_eff
    else:
        chi = np.zeros((n_active, N_clusters_per_gate), dtype=np.float32)
        chi[:, : chi_eff.shape[1]] = chi_eff
        rs = chi.sum(axis=1, keepdims=True)
        good = rs.squeeze(-1) > 0
        chi[good] /= rs[good]

        K = chi_eff.shape[1]
        P_macro = np.eye(N_clusters_per_gate, dtype=np.float64)
        P_macro[:K, :K] = P_macro_eff
        pi_macro = np.zeros(N_clusters_per_gate, dtype=np.float64)
        pi_macro[:K] = pi_macro_eff
        pi_macro = pi_macro / max(pi_macro.sum(), 1e-12)

    return {
        "active_syms": np.asarray(active_syms, dtype=np.int32),
        "chi": chi,
        "P_micro": P_micro,
        "pi_micro": pi_micro,
        "P_macro": P_macro,
        "pi_macro": pi_macro,
        "lagtime": int(lagtime),
        "counts": _transition_counts(dtrajs, active_syms, lagtime),  # observed, for macro_method="bace"
    }


def _build_micro2macro(
    *,
    n_micro_eff: int,
    N_clusters_per_gate: int,
    active_syms: np.ndarray,
    chi: np.ndarray,
):
    """
    Build microstate -> macrostate membership map.

    Inactive microstates get uniform membership.
    """
    micro2macro = np.full(
        (n_micro_eff, N_clusters_per_gate),
        1.0 / N_clusters_per_gate,
        dtype=np.float32,
    )

    for i in range(active_syms.shape[0]):
        s = int(active_syms[i])
        if 0 <= s < n_micro_eff:
            micro2macro[s, :] = chi[i, :]

    return micro2macro


def _transition_counts(dtrajs: List[np.ndarray], active_syms: np.ndarray, lagtime: int) -> np.ndarray:
    """Observed transition counts (sliding, lag lagtime) between the active microstates, in the order of active_syms;
    transitions from or to other microstates are left out."""
    active_syms = np.asarray(active_syms, dtype=np.int64)
    size = int(max([active_syms.max()] + [int(d.max()) for d in dtrajs if len(d)])) + 1
    index = np.full(size, -1, dtype=np.int64)
    index[active_syms] = np.arange(active_syms.shape[0])
    counts = np.zeros((active_syms.shape[0], active_syms.shape[0]), dtype=np.float64)
    for d in dtrajs:
        a = index[np.asarray(d, dtype=np.int64)]
        i, j = a[:-int(lagtime)], a[int(lagtime):]
        keep = (i >= 0) & (j >= 0)
        np.add.at(counts, (i[keep], j[keep]), 1.0)
    return counts


def _bace_groups(counts: np.ndarray, n_states: int) -> np.ndarray:
    """
    Agglomerative lumping of microstates by their transitions (after BACE, Bowman 2012): repeatedly merges the two
    states whose outgoing transition distributions are statistically most alike, until n_states are left.

    counts[i, j] are the OBSERVED transition counts i -> j (_transition_counts; symmetrized here), with the prior of
    BACE, a pseudocount of 1 / n per entry. Not the flux pi_i P_ij of the fitted reversible MSM: on CalMS21 the
    stationary distribution of the maximum likelihood MSM was up to 20 times above and 100 times below the observed
    population of single microstates (|flux - counts| / N up to 0.6; weakly connected microstates get their weight
    from a handful of transitions), and the merging on that flux lost the rare behaviours (mean F1 0.25 instead of
    0.71 at ~37 states on the same models, 2026-11-11).
    The cost of
    a merge is the log likelihood ratio of the two count rows against their pooled row, with the two states counted
    as one destination (two states that mostly exchange with each other are alike, although each row has its mass on
    its own diagonal). The cost grows with the counts, so weakly populated states merge first, into the state they
    behave like. Unlike PCCA no spectral gap after n_states processes is needed, and the states are nested (the
    grouping into n states is a merge of the one into n + 1).

    Returns the state (0..n_states-1) of each microstate.
    """
    from scipy.special import xlogy

    f = lambda x: xlogy(x, x)
    C = (np.asarray(counts, dtype=np.float64) + np.asarray(counts, dtype=np.float64).T) / 2
    C = C + 1.0 / C.shape[0]
    member = np.arange(C.shape[0])
    row = f(C).sum(1)  # sum_k f(C_ak)
    pooled = np.stack([f(C[i] + C).sum(1) for i in range(C.shape[0])])  # sum_k f(C_ak + C_bk)
    while C.shape[0] > max(int(n_states), 1):
        d, w, x = np.diag(C), C.sum(1), f(C)
        own = (row - f(w) - f(d))[:, None] - x + f(d[:, None] + C)  # row a, destinations a and b lumped
        both = pooled + f(d[:, None] + C + C.T + d[None]) - f(d[:, None] + C.T) - f(C + d[None])
        cost = own + own.T - both + f(w[:, None] + w[None])
        np.fill_diagonal(cost, np.inf)
        i, j = sorted(np.unravel_index(np.argmin(cost), cost.shape))
        for col in (C[:, i].copy(), C[:, j].copy()):  # the two destinations leave the sums over k ...
            pooled -= f(col[:, None] + col[None])
            row -= f(col)
        C[i] += C[j]
        C[:, i] += C[:, j]
        keep = np.arange(C.shape[0]) != j
        C, pooled, row = C[keep][:, keep], pooled[keep][:, keep], row[keep]
        pooled += f(C[:, i][:, None] + C[:, i][None])  # ... and come back as one
        row += f(C[:, i])
        pooled[i] = pooled[:, i] = f(C[i] + C).sum(1)  # the merged row changed in every destination
        row[i] = f(C[i]).sum()
        member[member == j] = i
        member[member > j] -= 1
    return member


def _modularity_groups(counts: np.ndarray, n_states: int) -> np.ndarray:
    """
    Greedy agglomeration of microstates maximizing the modularity of the graph of observed transitions: repeatedly
    merges the two states with the largest share of transitions between them beyond the product of their populations
    (e_ij - a_i a_j), until n_states are left. counts as for _bace_groups (symmetrized here).

    The gain is relative to the populations, so a rare state is only merged with states it exchanges with (bace
    merges weakly populated states first, whatever they do: rare but persistent behaviours such as grooming were
    lost), and no fitted MSM is involved (PCCA depends on it). On a synthetic chain with one rare persistent and one
    fast-exchanging behaviour it kept both from 20 states on, PCCA only the first, bace neither (2026-11-12);
    experimental, not yet validated on real data. The states are nested.

    Returns the state (0..n_states-1) of each microstate.
    """
    E = (np.asarray(counts, dtype=np.float64) + np.asarray(counts, dtype=np.float64).T) / 2
    E = E / max(E.sum(), 1e-300)
    member = np.arange(E.shape[0])
    while E.shape[0] > max(int(n_states), 1):
        a = E.sum(1)
        gain = E - np.outer(a, a)
        np.fill_diagonal(gain, -np.inf)
        i, j = sorted(np.unravel_index(np.argmax(gain), gain.shape))
        E[i] += E[j]
        E[:, i] += E[:, j]
        keep = np.arange(E.shape[0]) != j
        E = E[keep][:, keep]
        member[member == j] = i
        member[member > j] -= 1
    return member


def _regroup_macrostates(
    model: dict,
    n_macro: int,
    macro_method: str = "pcca",
    split_factor: Optional[float] = None,
    seed: int = 0,
) -> dict:
    """
    Replace or refine the PCCA macrostates of a fitted MSM model by geometric groups of its microstates.

    macro_method:
        "pcca": keep the PCCA macrostates; with split_factor, every macrostate holding more than split_factor / n_macro
            of the samples is split into round(share * n_macro) sub-states (k-means on the centroids of the
            microstates it owns, weighted by their population; each microstate passes its membership of the split
            macrostate on to the nearest sub-state). The split states are inserted in place. The share of a state is
            the stationary population of the microstates it owns (largest membership), as the decoding assigns them:
            the fuzzy PCCA+ memberships underrate large states that are a continuum (their microstates lend
            membership to small states, which then decode almost empty). States that own no microstate would stay
            empty and are dropped. With split_factor, the memberships are made crisp (each microstate belongs fully to
            the state that owns it), even if nothing is split: decoding with the fuzzy memberships drains small states
            (their few microstates lend most of their emission votes to the large neighbouring states) and smears the
            coarse-grained transitions (per-frame stay probabilities of ~0.3-0.5 instead of ~0.8-0.9).
        "kmeans": no PCCA; the microstates are grouped into n_macro states by population-weighted k-means on their
            centroids (geometric clustering at microstate resolution, about k-means on all samples).
        "bace": no PCCA; the microstates are merged into n_macro states by the similarity of their transitions (see
            _bace_groups). Kinetic states without PCCA's need for n_macro well separated slow processes: on CalMS21
            (2026-11, 90 models) PCCA lost attack / mount states in most models, bace did not. It merges rare
            microstates first, whatever they do: rare but persistent behaviours (grooming) can lose their state.
        "modularity" (experimental): no PCCA; microstates merged by their exchange beyond what their populations
            predict (see _modularity_groups), on the observed transition counts.
        "pcca_counts" (experimental): PCCA (inner simplex solution, soft memberships) on the transition matrix of the
            symmetrized observed counts instead of the fitted MSM, whose stationary distribution can be far from
            the observed populations.

    The transitions of the new states are coarse-grained from the microstate MSM, so the kinetic decoding (Viterbi,
    forward-backward) works unchanged. Returns the model unchanged without split_factor ("pcca").
    """
    from sklearn.cluster import KMeans

    active = np.asarray(model["active_syms"], dtype=np.int64)
    centers = np.asarray(model["kmeans"].cluster_centers_, dtype=np.float64)[active]
    pi = np.asarray(model["pi_micro"], dtype=np.float64)
    chi = np.asarray(model["chi"], dtype=np.float64)

    if macro_method in ("kmeans", "bace", "modularity", "pcca_counts"):
        k = int(min(n_macro, active.shape[0]))
        if macro_method != "kmeans" and model.get("counts") is None:
            raise ValueError(f"macro_method=\"{macro_method}\" needs the observed transition counts (model[\"counts\"])")
        chi_new = np.zeros((active.shape[0], n_macro), dtype=np.float64)
        if macro_method == "pcca_counts":
            sym = (np.asarray(model["counts"], dtype=np.float64) + np.asarray(model["counts"], dtype=np.float64).T) / 2
            sym = sym + 1e-9  # microstates without transitions keep a defined row
            chi_new[:, :k] = _pcca_memberships_fast(sym / sym.sum(1, keepdims=True), sym.sum(1) / sym.sum(), k)
        else:
            if macro_method == "bace":
                groups = _bace_groups(model["counts"], k)
            elif macro_method == "modularity":
                groups = _modularity_groups(model["counts"], k)
            else:
                groups = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(centers, sample_weight=pi + 1e-12)
            chi_new[np.arange(active.shape[0]), groups] = 1.0
    elif split_factor:
        owner = np.argmax(chi, axis=1)
        share = np.bincount(owner, weights=pi, minlength=chi.shape[1]) / max(pi.sum(), 1e-12)
        cols = []
        for m in range(chi.shape[1]):
            if not np.any(owner == m):
                continue
            n_sub = int(min(max(2, round(share[m] * n_macro)), np.sum(owner == m)))
            if share[m] > split_factor / n_macro and n_sub >= 2:
                weight = pi[owner == m] * chi[owner == m, m] + 1e-12
                sub = KMeans(n_clusters=n_sub, n_init=10, random_state=seed).fit(centers[owner == m], sample_weight=weight)
                nearest = sub.predict(centers)
                cols.extend(np.where(nearest == j, chi[:, m], 0.0) for j in range(n_sub))
            else:
                cols.append(chi[:, m])
        chi_new = np.stack(cols, axis=1)
        chi_new = np.eye(chi_new.shape[1])[np.argmax(chi_new, axis=1)]  # crisp memberships
    else:
        return model

    P_macro, pi_macro = _coarse_grain_transition(model["P_micro"], pi, chi_new)
    empty = pi_macro <= 0  # states without samples (padding) stay where they are
    P_macro[empty] = np.eye(chi_new.shape[1])[empty]
    chi_new = chi_new.astype(np.float32)
    return {
        **model,
        "chi": chi_new,
        "P_macro": P_macro,
        "pi_macro": pi_macro,
        "micro2macro": _build_micro2macro(
            n_micro_eff=int(model["n_micro_eff"]),
            N_clusters_per_gate=chi_new.shape[1],
            active_syms=model["active_syms"],
            chi=chi_new,
        ),
    }


def _fit_msmpcca_models(
    *,
    keys,
    gates,
    gate_masks,
    Z_by_key,
    embeddings,
    M_gates_eff: int,
    N_clusters_per_gate: list,
    sample_size: int,
    random_state: int,
    n_micro: int,
    min_micro_per_macro: int,
    lagtime: int,
    pcca: bool = True,
    column_weights: Optional[np.ndarray] = None,
    standardize: bool = True,
):
    """
    Fit MSM/PCCA models per (gate, bin). pcca=False: MSM only (see _fit_pcca_memberships).

    Returns:
        models: Dict[gate, List[model_or_None]] where list is length M_gates_eff and
                each model is a dict with {"scaler","kmeans","micro2macro"}.
    """
    models: Dict[Any, List] = {}
    total_steps = len(gates) * M_gates_eff

    # ---- 1) runs per (gate, bin), from the masks only ----
    # The embeddings are then streamed video by video in two passes (microstate sample, then microstate trajectories),
    # so that only the embeddings of one video are in memory at a time (very large projects). Same results as
    # collecting all segments first: per (gate, bin) the segments are visited in the same order.
    plan = {}
    for gate_idx, gate in enumerate(gates):
        for b in range(M_gates_eff):
            runs = {key: _mask_to_runs(gate_masks[gate][b][key], min_len=2) for key in keys}
            n_windows = sum(int(np.asarray(gate_masks[gate][b][key], dtype=bool).sum()) for key in keys)
            n_rows = sum(e - s for key_runs in runs.values() for s, e in key_runs)
            if n_rows == 0 or n_windows < max(50, 5 * N_clusters_per_gate[b]):
                continue
            seed_b = int(random_state + 1000 * gate_idx + 17 * b)
            plan[(gate, b)] = {"runs": runs, "seed": seed_b, "reservoir": _StreamingReservoir(sample_size, n_rows, seed_b),
                               "dtrajs": []}

    # ---- 2) fit microstates on a sample of each (gate, bin) ----
    for key in tqdm.tqdm(keys, desc=f"{'Sample microstates':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table"):
        Z = _get_Z(Z_by_key, embeddings, key)
        for p in plan.values():
            for s, e in p["runs"][key]:
                p["reservoir"].add(Z[s:e, :])
    for (gate, b), p in plan.items():
        p["scaler"], p["kmeans"], p["n_micro_eff"] = _fit_microstates_on_sample(
            p.pop("reservoir").sample(),
            seed=p["seed"],
            n_micro=n_micro,
            min_micro_per_macro=min_micro_per_macro,
            N_clusters_per_gate=N_clusters_per_gate[b],
            column_weights=column_weights,
            standardize=standardize,
        )

    # ---- 3) build dtrajs (runs long enough for the lag time) ----
    for key in tqdm.tqdm(keys, desc=f"{'Microstate trajectories':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table"):
        Z = _get_Z(Z_by_key, embeddings, key)
        for p in plan.values():
            p["dtrajs"].extend(_segments_to_dtrajs(
                seg_temporal=[Z[s:e, :] for s, e in p["runs"][key] if e - s >= lagtime + 2],
                scaler=p["scaler"],
                kmeans=p["kmeans"],
            ))

    with tqdm.tqdm(
        total=total_steps,
        desc=f"{'Fit MSM/PCCA':<{PROGRESS_BAR_FIXED_WIDTH}}",
        unit="model",
    ) as pbar:
        for gate_idx, gate in enumerate(gates):
            models[gate] = []

            for b in range(M_gates_eff):
                p = plan.get((gate, b))
                if p is None or not p["dtrajs"]:
                    models[gate].append(None)
                    pbar.update(1)
                    continue
                scaler, kmeans, n_micro_eff, dtrajs = p["scaler"], p["kmeans"], p["n_micro_eff"], p["dtrajs"]

                # ---- 4) MSM + PCCA ----
                try:
                    pcca_fit = _fit_pcca_memberships(
                        dtrajs=dtrajs,
                        lagtime=lagtime,
                        N_clusters_per_gate=N_clusters_per_gate[b],
                        pcca=pcca,
                    )
                except Exception:  # pragma: no cover
                    pcca_fit = None

                if pcca_fit is None:
                    models[gate].append(None)
                    pbar.update(1)
                    continue

                # ---- 5) micro -> macro mapping (kept for lookup / fallback) ----
                micro2macro = _build_micro2macro(
                    n_micro_eff=n_micro_eff,
                    N_clusters_per_gate=N_clusters_per_gate[b],
                    active_syms=pcca_fit["active_syms"],
                    chi=pcca_fit["chi"],
                )

                models[gate].append(
                    {
                        "scaler": scaler,
                        "kmeans": kmeans,
                        "micro2macro": micro2macro,
                        # kinetic decode
                        "active_syms": pcca_fit["active_syms"],
                        "chi": pcca_fit["chi"],
                        "P_micro": pcca_fit["P_micro"],
                        "pi_micro": pcca_fit["pi_micro"],
                        "P_macro": pcca_fit["P_macro"],
                        "pi_macro": pcca_fit["pi_macro"],
                        "lagtime": pcca_fit["lagtime"],
                        "counts": pcca_fit["counts"],
                        "n_micro_eff": int(n_micro_eff),
                    }
                )
                pbar.update(1)

    return models


def _decode_segment_kinetic(
    Z_seg: np.ndarray,
    model: dict,
    *,
    method: str = "viterbi_macro",
    sticky: float = 0.4,
    emit_tau: float = 1.0,
) -> np.ndarray:
    """
    Decode one contiguous gated run to a (T, n_macro) row-stochastic matrix.

    methods
    -------
    lookup:
        old behaviour — independent k-means, then χ lookup. No MSM at decode.
    viterbi_macro / forward_backward_macro:
        HMM on *macro* states. Transitions = coarse PCCA matrix (per-frame + sticky).
        Emissions = p(micro | z) @ χ, i.e. soft vote from distance to centroids.
        This is the recommended default: state space is small and matches the ethogram.
    viterbi_micro / forward_backward_micro:
        HMM on *active microstates*, then map the path/posterior through χ.
        Use if macros still flicker and you want kinetic smoothing at codebook level.

    Viterbi returns (near) one-hot rows; forward-backward returns posteriors.
    """
    scaler = model["scaler"]
    kmeans = model["kmeans"]
    m2m = model["micro2macro"]  # (n_micro, n_macro)
    n_macro = int(m2m.shape[1])

    Xs = scaler.transform(Z_seg).astype(np.float32, copy=False)
    T = int(Xs.shape[0])
    if T == 0:  # pragma: no cover
        return np.zeros((0, n_macro), dtype=np.float32)

    method = str(method).lower()

    # ----- old path (no MSM) -----
    if method == "lookup":
        d = np.asarray(kmeans.predict(Xs), dtype=np.int32)
        d = np.clip(d, 0, m2m.shape[0] - 1)
        return np.asarray(m2m[d, :], dtype=np.float32)

    # Need kinetic matrices; fall back to lookup if an old model dict is passed
    if "P_macro" not in model or "active_syms" not in model:
        d = np.asarray(kmeans.predict(Xs), dtype=np.int32)
        d = np.clip(d, 0, m2m.shape[0] - 1)
        return np.asarray(m2m[d, :], dtype=np.float32)

    active_syms = np.asarray(model["active_syms"], dtype=np.int32)
    chi = np.asarray(model["chi"], dtype=np.float64)  # (n_active, n_macro)
    n_active = int(active_syms.shape[0])
    if n_active < 2:
        d = np.asarray(kmeans.predict(Xs), dtype=np.int32)
        d = np.clip(d, 0, m2m.shape[0] - 1)
        return np.asarray(m2m[d, :], dtype=np.float32)

    centers_all = np.asarray(kmeans.cluster_centers_, dtype=np.float64)
    # Only MSM-active centroids participate (inactive cells have no kinetics)
    centers_act = centers_all[active_syms]
    log_emit_micro = _log_emissions_to_centers(Xs, centers_act, tau=emit_tau)  # (T, n_active)
    p_micro = np.exp(log_emit_micro)  # already log-softmaxed

    lagtime = int(model.get("lagtime", 1))

    if method.endswith("_micro"):
        P = _per_frame_transition(model["P_micro"], lagtime, sticky=sticky)
        pi = np.asarray(model["pi_micro"], dtype=np.float64).reshape(-1)
        pi = pi / max(pi.sum(), 1e-12)
        log_pi = _safe_log(pi)
        log_A = _safe_log(P)
        log_B = log_emit_micro

        if method.startswith("forward_backward"):
            gamma = _log_forward_backward(log_pi, log_A, log_B)  # (T, n_active)
            P_out = (gamma.astype(np.float64) @ chi).astype(np.float32)
        else:
            path = _log_viterbi(log_pi, log_A, log_B)  # indices in active set
            P_out = chi[path].astype(np.float32)
            # hard-ish: peak the decoded macro (χ can be diffuse)
            hard = np.zeros_like(P_out)
            hard[np.arange(T), np.argmax(P_out, axis=1)] = 1.0
            P_out = hard

    elif method.endswith("_macro"):
        P = _per_frame_transition(model["P_macro"], lagtime, sticky=sticky)
        pi = np.asarray(model["pi_macro"], dtype=np.float64).reshape(-1)
        pi = pi / max(pi.sum(), 1e-12)
        log_pi = _safe_log(pi)
        log_A = _safe_log(P)

        # Soft vote: p(macro | z) = p(micro | z) χ
        p_macro = p_micro @ chi  # (T, n_macro)
        p_macro = np.clip(p_macro, 0.0, None)
        p_macro = p_macro / np.maximum(p_macro.sum(axis=1, keepdims=True), 1e-12)
        log_B = _safe_log(p_macro)

        if method.startswith("forward_backward"):
            P_out = _log_forward_backward(log_pi, log_A, log_B)
        else:
            path = _log_viterbi(log_pi, log_A, log_B)
            P_out = np.zeros((T, n_macro), dtype=np.float32)
            P_out[np.arange(T), path] = 1.0
    else:
        raise ValueError(
            f"Unknown decode method '{method}'. "
            "Use lookup, viterbi_macro, viterbi_micro, "
            "forward_backward_macro, or forward_backward_micro."
        )

    rs = P_out.sum(axis=1, keepdims=True)
    P_out = P_out / np.maximum(rs, 1e-12)
    return P_out.astype(np.float32, copy=False)


def _row_normalize(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-stochastic; safe for all-zero rows."""
    P = np.asarray(P, dtype=np.float64)
    P = np.clip(P, 0.0, None)
    rs = P.sum(axis=1, keepdims=True)
    rs = np.maximum(rs, eps)
    return P / rs


def _safe_log(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.maximum(np.asarray(x, dtype=np.float64), eps))


def _per_frame_transition(
    P_lag: np.ndarray,
    lagtime: int,
    sticky: float = 0.4,
) -> np.ndarray:
    """
    MSM is estimated at lag τ, but we decode every frame.

    Using P_τ as a *per-frame* transition overstates jump probability
    (P_τ ≈ P_1^τ has more off-diagonal mass than P_1). Try P_1 ≈ P_τ^{1/τ};
    if that is not a valid stochastic matrix, keep P_τ and rely on `sticky`.

    sticky mixes in Identity so isolated 1-frame k-means flips are expensive.
    """
    P = _row_normalize(P_lag)
    lag = max(int(lagtime), 1)

    if lag > 1:
        try:
            P1 = np.real(fractional_matrix_power(P, 1.0 / lag))
            P1 = np.clip(P1, 0.0, None)
            if (not np.all(np.isfinite(P1))) or np.any(P1.sum(axis=1) <= 0):
                raise FloatingPointError("invalid fractional transition")
            P = _row_normalize(P1)
        except Exception:
            # Conservative fallback: stickier than the true P_1.
            P = _row_normalize(P)

    sticky = float(np.clip(sticky, 0.0, 1.0))
    if sticky > 0.0:
        P = (1.0 - sticky) * P + sticky * np.eye(P.shape[0], dtype=np.float64)
        P = _row_normalize(P)
    return P


def _coarse_grain_transition(
    P: np.ndarray,
    pi: np.ndarray,
    chi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reversible-style PCCA coarse-graining:
        W = χᵀ diag(π) P χ
        P_macro = row-normalise(W)
        π_macro = χᵀ π
    chi: (n_micro_active, n_macro)
    """
    P = _row_normalize(P)
    pi = np.asarray(pi, dtype=np.float64).reshape(-1)
    pi = np.maximum(pi, 0.0)
    pi = pi / max(pi.sum(), 1e-12)
    chi = np.asarray(chi, dtype=np.float64)

    W = chi.T @ (pi[:, None] * P) @ chi  # (M, M)
    P_macro = _row_normalize(W)
    pi_macro = chi.T @ pi
    pi_macro = np.maximum(pi_macro, 0.0)
    pi_macro = pi_macro / max(pi_macro.sum(), 1e-12)
    return P_macro, pi_macro


def _log_viterbi(
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
) -> np.ndarray:
    """
    Standard log-space Viterbi.

    log_pi: (K,)
    log_A:  (K, K)   log P(j | i)  [from row i to column j]
    log_B:  (T, K)   log emission
    returns path: (T,) int32
    """
    T, K = log_B.shape
    if T == 1:
        return np.array([int(np.argmax(log_pi + log_B[0]))], dtype=np.int32)

    delta = np.empty((T, K), dtype=np.float64)
    psi = np.empty((T, K), dtype=np.int32)

    delta[0] = log_pi + log_B[0]
    psi[0] = 0

    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A  # (K, K): from → to
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores.max(axis=0) + log_B[t]

    path = np.empty(T, dtype=np.int32)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def _log_forward_backward(
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
) -> np.ndarray:
    """
    Posterior γ_t(k) = P(s_t = k | observations). Returns (T, K) float32.
    """
    T, K = log_B.shape
    log_alpha = np.empty((T, K), dtype=np.float64)
    log_alpha[0] = log_pi + log_B[0]
    for t in range(1, T):
        log_alpha[t] = log_B[t] + logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)

    log_beta = np.empty((T, K), dtype=np.float64)
    log_beta[-1] = 0.0
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_A + (log_B[t + 1] + log_beta[t + 1])[None, :], axis=1)

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    return np.exp(log_gamma).astype(np.float32)


def _log_emissions_to_centers(
    Xs: np.ndarray,
    centers: np.ndarray,
    tau: float = 1.0,
) -> np.ndarray:
    """
    log p(z_t | state k) ∝ -||z_t - c_k||² / (2τ), then log-softmax over k.
    Xs, centers are in the *scaled* space used by k-means.
    """
    Xs = np.asarray(Xs, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    x2 = np.sum(Xs * Xs, axis=1, keepdims=True)
    c2 = np.sum(centers * centers, axis=1)[None, :]
    d2 = np.maximum(x2 + c2 - 2.0 * (Xs @ centers.T), 0.0)
    log_B = -0.5 * d2 / max(float(tau), 1e-8)
    log_B -= logsumexp(log_B, axis=1, keepdims=True)
    return log_B


def get_contrastive_soft_counts_msm_pcca(
    coordinates,
    embeddings: Dict[str, np.ndarray],
    animal_ids: list,
    window_size: int = 12,
    supervised_annotations=None,
    N_clusters_per_gate: Union[int, list] = 30,
    M_gates: int = 1,
    gate_edges: Optional[Dict[Any, np.ndarray]] = None,
    sample_size: int = 200000,
    random_state: int = 0,
    embedding_gates: Any = "Center",
    temporal_smooth_win: Optional[int] = 5,
    n_micro: int = 200,
    min_micro_per_macro: int = 3,
    lagtime: int = 3,
    # --- step 1: kinetic decode ---
    decode_method: str = "viterbi_macro",
    decode_sticky: float = 0.15,
    decode_emit_tau: float = 0.25,
    restrict_return_gates: Optional[Union[int, Sequence[int]]] = None,
    drop_out_of_gate: bool = True,
    macro_method: str = "modularity",
    split_factor: Optional[float] = None,
    table_suffix: str = "",
    column_weights: Optional[np.ndarray] = None,
    standardize: bool = True,
):
    """
    Distance/behavior-gated MSM with k-means microstates, grouped into states (macro_method).

    standardize:
        False: the embedding columns are only centred, not scaled to unit variance (embeddings in the view space).

    column_weights:
        Weights of the embedding columns after their standardization (one per column). None: all columns count
        equally.

    table_suffix:
        Appended to the names of the soft count tables saved in the project (very large projects), so that parallel
        runs on the same project (e.g. with different gates) do not overwrite each other's tables.

    macro_method:
        "modularity" (default) — microstates merged greedily by observed transition modularity (see _modularity_groups),
        with kinetic decoding.
        "bace" — microstates merged by the similarity of their transitions (see _bace_groups).
        "pcca" — PCCA macrostates (metastable sets).
        "pcca_counts" — PCCA on symmetrized observed transition counts (see _regroup_macrostates).
        "kmeans" — geometric states: population-weighted k-means on the microstate centroids, with the same
        kinetic decoding.

    split_factor:
        Only for "pcca". If given, every macrostate holding more than split_factor / N_clusters of the samples is split
        geometrically into round(share * N_clusters) sub-states (see _regroup_macrostates), e.g. N_clusters=10,
        split_factor=3: states above 30% are split. The number of returned clusters then grows accordingly. PCCA only
        finds states separated by kinetic barriers, so a continuum of behaviors without barriers otherwise ends up in
        one large state.

    decode_method:
        "viterbi_macro" (default) — MSM/PCCA Viterbi on macrostates.
        "lookup" — old per-frame k-means + χ (set temporal_smooth_win=3 to match before).
        "forward_backward_macro" — soft posteriors, same HMM.
        "*_micro" — same but hidden chain is the active microstates.

    decode_sticky:
        Mix Identity into the per-frame transition matrix in [0, 1].
        0.3–0.6 is a reasonable starting range.

    decode_emit_tau:
        Temperature on ||z - centroid||² emissions. Smaller → peakier votes.

    restrict_return_gates:
        If None, return all distance/behavior bins (current behavior).
        If int or sequence of ints, keep only those bin indices (0-based).
        Example: N_clusters_per_gate=[16, 4, 4] and restrict_return_gates=1
        returns the 4 clusters of bin 1. Rows not in a kept bin are NaN,
        unless drop_out_of_gate=True.

    drop_out_of_gate:
        Only used when restrict_return_gates is not None. If True, drop
        out-of-bin rows from the soft counts and return a second object:
        embeddings filtered to the same rows (dict[gate][key] -> ndarray).
        If False, keep original length and set out-of-bin rows to NaN.

    Returns:
        Dict[Any, TableDict]: one soft-count TableDict per gate.
        For pairwise distance gating, keys are animal pairs like ("A", "B").
        If drop_out_of_gate and restrict_return_gates is not None:
            (soft_counts_by_gate, embeddings_by_gate).
    """

    if isinstance(N_clusters_per_gate, int):
        N_clusters_per_gate = [N_clusters_per_gate] * M_gates
    elif isinstance(N_clusters_per_gate, list) and len(N_clusters_per_gate) != M_gates:
        N_clusters_per_gate = [N_clusters_per_gate[0]] * M_gates
        warning_message = (
            "\033[38;5;208m\n"  # Set text color to orange
            "Warning! If numbers of clusters per gate are given as a list, the list must be as long as the number\n"
            f"of gates that were given. For {M_gates} instead the clusters per gate {N_clusters_per_gate} will be used!.\n"
            "\033[0m"  # Reset text color
        )
        warnings.warn(warning_message)

    (
        keys,
        gates,
        gate_masks,
        Z_by_key,
        M_gates_eff,
    ) = _preprocess_gates(
        coordinates=coordinates,
        embeddings=embeddings,
        animal_ids=animal_ids,
        window_size=window_size,
        supervised_annotations=supervised_annotations,
        M_gates=M_gates,
        embedding_gates=embedding_gates,
        gate_edges=gate_edges,
    )

    if macro_method not in ("bace", "pcca", "kmeans", "modularity", "pcca_counts"):
        raise ValueError("macro_method needs to be \"bace\", \"pcca\", \"kmeans\", \"modularity\" or \"pcca_counts\", "
                         f"got {macro_method!r}")
    if split_factor is not None and not split_factor > 0:
        raise ValueError(f"split_factor needs to be > 0 or None, got {split_factor!r}")

    n_clusters = np.asarray(N_clusters_per_gate, dtype=int)
    if restrict_return_gates is None:
        keep_bins = list(range(M_gates_eff))
    else:
        if isinstance(restrict_return_gates, (int, np.integer)):
            keep_bins = [int(restrict_return_gates)]
        else:
            keep_bins = [int(b) for b in restrict_return_gates]
        keep_bins = sorted(set(keep_bins))
        for b in keep_bins:
            if b < 0 or b >= M_gates_eff:
                raise ValueError(
                    f"restrict_return_gates contains {b}, "
                    f"but valid bin indices are 0..{M_gates_eff - 1}"
                )
        if drop_out_of_gate is False:
            pass
        elif not isinstance(drop_out_of_gate, bool):
            raise TypeError("drop_out_of_gate must be a bool")

    # ---- fit per (gate, bin) ----
    models = _fit_msmpcca_models(
        keys=keys,
        gates=gates,
        gate_masks=gate_masks,
        Z_by_key=Z_by_key,
        embeddings=embeddings,
        M_gates_eff=M_gates_eff,
        N_clusters_per_gate=N_clusters_per_gate,
        sample_size=sample_size,
        random_state=random_state,
        n_micro=n_micro,
        min_micro_per_macro=min_micro_per_macro,
        lagtime=lagtime,
        pcca=macro_method == "pcca",
        column_weights=column_weights,
        standardize=standardize,
    )

    # ---- other states or split of oversized PCCA states; the number of columns can change per (gate, bin) ----
    if macro_method != "pcca" or split_factor:
        for gate_idx, gate in enumerate(gates):
            for b, model in enumerate(models[gate]):
                if model is not None:
                    models[gate][b] = _regroup_macrostates(model, int(n_clusters[b]), macro_method=macro_method,
                                                           split_factor=split_factor,
                                                           seed=int(random_state + 1000 * gate_idx + 17 * b))
    col_sizes = {gate: [int(models[gate][b]["chi"].shape[1]) if models[gate][b] is not None else int(n_clusters[b])
                        for b in keep_bins] for gate in gates}
    col_offsets = {gate: np.cumsum([0] + col_sizes[gate]) for gate in gates}
    if split_factor and macro_method == "pcca":
        changed = {gate: sizes for gate, sizes in col_sizes.items() if sizes != [int(n_clusters[b]) for b in keep_bins]}
        if changed:
            print("[33mInfo! Oversized macrostates were split; clusters per gate bin: "
                  + "; ".join(f"{gate}: {sizes}" for gate, sizes in changed.items()) + "[0m")

    # ---- decode per gate ----
    soft_counts_out_by_gate = {gate: {} for gate in gates}
    embeddings_out_by_gate = {gate: {} for gate in gates} if drop_out_of_gate else None
    table_path = os.path.join(
        coordinates._project_path, coordinates._project_name, "Tables"
    )

    do_drop = bool(drop_out_of_gate) and restrict_return_gates is not None

    for key in tqdm.tqdm(
        keys,
        desc=f"{'Decode softcounts (MSM/PCCA)':<{PROGRESS_BAR_FIXED_WIDTH}}",
        unit="table",
    ):
        Z0 = _get_Z(Z_by_key, embeddings, key)

        for gate_idx, gate in enumerate(gates):
            P = np.full((Z0.shape[0], int(col_offsets[gate][-1])), np.float32(1e-4), dtype=np.float32)
            in_keep = np.zeros(Z0.shape[0], dtype=bool)

            for i, b in enumerate(keep_bins):
                model = models[gate][b]
                mask = np.asarray(gate_masks[gate][b][key], dtype=bool)
                in_keep |= mask
                block = slice(int(col_offsets[gate][i]), int(col_offsets[gate][i + 1]))

                if model is None:  # pragma: no cover
                    if np.any(mask):
                        P[mask, block] = 1.0 / col_sizes[gate][i]
                    continue

                for s, e in _mask_to_runs(mask, min_len=1):
                    seg = Z0[s:e, :]
                    P[s:e, block] = _decode_segment_kinetic(
                        seg,
                        model,
                        method=decode_method,
                        sticky=decode_sticky,
                        emit_tau=decode_emit_tau,
                    )

            if temporal_smooth_win and temporal_smooth_win > 1:
                P = _temporal_smooth(P, temporal_smooth_win)

            rs = P.sum(axis=1, keepdims=True)
            P = P / np.maximum(rs, 1e-12)

            if restrict_return_gates is not None:
                if do_drop:
                    P = P[in_keep]
                    embeddings_out_by_gate[gate][key] = np.asarray(Z0)[in_keep]
                else:
                    P = np.array(P, copy=True)
                    P[~in_keep] = np.nan

            gate_tag = _gate_to_tag(gate)
            suffix = ""
            if restrict_return_gates is not None:
                suffix = "_bins" + "-".join(str(b) for b in keep_bins)
                if do_drop:
                    suffix += "_dropped"
            table_path_key = os.path.join(
                table_path, key, f"{key}_soft_counts_msmpcca_{gate_tag}{suffix}{table_suffix}"
            )
            soft_counts_out_by_gate[gate][key] = deepof.utils.save_dt(
                P, table_path_key, coordinates._very_large_project
            )

    soft_counts_tables = {
        gate: deepof.data.TableDict(
            soft_counts_out_by_gate[gate],
            typ="unsupervised_counts",
            table_path=table_path,
            exp_conditions=coordinates.get_exp_conditions,
        )
        for gate in gates
    }

    if do_drop:
        return soft_counts_tables, embeddings_out_by_gate
    return soft_counts_tables


def _modularity_merge_path(counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Full greedy modularity merge sequence matching _modularity_groups and modularity Q(K) for every K.

    Returns:
        groups: int32 array of shape (n + 1, n), where row K gives the state (0..K-1) of each microstate.
        q: float64 array of shape (n + 1,), where q[K] is the Newman modularity at K (q[0] is NaN).
    """
    E = (np.asarray(counts, dtype=np.float64) + np.asarray(counts, dtype=np.float64).T) / 2
    E = E / max(E.sum(), 1e-300)
    n = E.shape[0]
    member = np.arange(n, dtype=np.int32)
    groups = np.zeros((n + 1, n), dtype=np.int32)
    q = np.full(n + 1, np.nan, dtype=np.float64)
    groups[n] = member
    q[n] = np.trace(E) - np.sum(E.sum(1) ** 2)
    while E.shape[0] > 1:
        a = E.sum(1)
        gain = E - np.outer(a, a)
        np.fill_diagonal(gain, -np.inf)
        i, j = sorted(np.unravel_index(np.argmax(gain), gain.shape))
        E[i] += E[j]
        E[:, i] += E[:, j]
        keep = np.arange(E.shape[0]) != j
        E = E[keep][:, keep]
        member = member.copy()
        member[member == j] = i
        member[member > j] -= 1
        k = E.shape[0]
        groups[k] = member
        q[k] = np.trace(E) - np.sum(E.sum(1) ** 2)
    return groups, q


def _modularity_max_q(q: np.ndarray) -> int:
    """Return K >= 2 maximizing modularity Q(K)."""
    valid = np.where(np.arange(len(q)) >= 2, q, -np.inf)
    return int(np.nanargmax(valid))


def _nn_chain_average(D: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Frame-weighted average linkage (UPGMA) via nearest-neighbour chain (Murtagh 1983).

    D: (n, n) symmetric distance matrix (modified in place); weights: (n,) positive point weights.
    Returns (n - 1, 3) array of (a, b, height) merges.
    """
    n = D.shape[0]
    D = D.astype(np.float64, copy=False)
    np.fill_diagonal(D, np.inf)
    w = np.asarray(weights, dtype=np.float64).copy()
    active = np.ones(n, dtype=bool)
    merges = []
    chain = []
    while len(merges) < n - 1:
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        x = chain[-1]
        y = int(np.argmin(D[x]))
        if len(chain) > 1 and D[x, chain[-2]] <= D[x, y]:
            y = chain[-2]
        if len(chain) > 1 and y == chain[-2]:
            chain.pop()
            chain.pop()
            height = float(D[x, y])
            a, b = (x, y) if x < y else (y, x)
            row = (w[a] * D[a] + w[b] * D[b]) / (w[a] + w[b])
            row[a] = row[b] = np.inf
            D[a, :] = row
            D[:, a] = row
            D[b, :] = np.inf
            D[:, b] = np.inf
            w[a] += w[b]
            active[b] = False
            merges.append((a, b, height))
        else:
            chain.append(y)
    return np.asarray(merges, dtype=np.float64).reshape(-1, 3)


def _cut_merges(merges: np.ndarray, n: int, k: int) -> np.ndarray:
    """Cut an (n - 1, 3) merge tree from _nn_chain_average into k clusters (labels 0..k-1)."""
    parent = np.arange(n)

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    if len(merges) > 0:
        order = np.argsort(merges[:, 2], kind="stable")
        for a, b, _ in merges[order[:max(n - k, 0)]]:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


def _consensus_atom_coassoc(atoms: np.ndarray, counts: np.ndarray, atom_state: np.ndarray, k: int, n_labels: int) -> np.ndarray:
    """Mean co-association (n_atoms, k) of every label-tuple atom with each consensus state 0..k-1."""
    n_atoms, R = atoms.shape
    share = np.zeros((R, k, n_labels), dtype=np.float64)
    for r in range(R):
        np.add.at(share[r], (atom_state, atoms[:, r]), counts)
    share /= np.maximum(share.sum(axis=2, keepdims=True), 1e-300)
    score = np.zeros((n_atoms, k), dtype=np.float64)
    for r in range(R):
        score += share[r][:, atoms[:, r]].T
    return score / max(R, 1)


def _consensus_state_support(atoms: np.ndarray, counts: np.ndarray, atom_state: np.ndarray, k: int, n_labels: int) -> np.ndarray:
    """Per state 0..k-1: number of readouts (0..R) with a state whose plurality of frames lies in that state."""
    R = atoms.shape[1]
    support = np.zeros(k, dtype=np.int32)
    for r in range(R):
        table = np.zeros((n_labels, k), dtype=np.float64)
        np.add.at(table, (atoms[:, r], atom_state), counts)
        present = table.sum(axis=1) > 0
        owners = table.argmax(axis=1)[present]
        if len(owners):
            support[np.unique(owners)] += 1
    return support


def _viterbi_decode_consensus(
    labels: np.ndarray,
    valid: np.ndarray,
    inverse: np.ndarray,
    atom_coassoc: np.ndarray,
    k: int,
    segments: Sequence[Tuple[Any, int, int]],
    sticky: float = 0.15,
) -> np.ndarray:
    """Post-consensus temporal Viterbi decode over contiguous valid runs inside each segment."""
    n_frames = len(labels)
    if not segments or k < 2:
        return labels
    trans = np.full((k, k), 1e-9, dtype=np.float64)
    for seg_entry in segments:
        start, end = int(seg_entry[-2]), int(seg_entry[-1])
        seg = labels[start:end]
        if len(seg) < 2:
            continue
        ok = (seg[:-1] >= 0) & (seg[1:] >= 0)
        if np.any(ok):
            np.add.at(trans, (seg[:-1][ok], seg[1:][ok]), 1.0)
    P = trans / np.maximum(trans.sum(axis=1, keepdims=True), 1e-12)
    A = (1.0 - float(sticky)) * P + float(sticky) * np.eye(k, dtype=np.float64)
    A /= np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
    counts_s = np.bincount(labels[valid], minlength=k).astype(np.float64)
    pi = (counts_s + 1e-6) / max(counts_s.sum() + 1e-6 * k, 1e-12)
    log_pi = np.log(np.maximum(pi, 1e-12))
    log_A = np.log(np.maximum(A, 1e-12))

    emit = np.maximum(atom_coassoc, 0.0) + 1e-6
    emit /= emit.sum(axis=1, keepdims=True)
    log_emit_atom = np.log(emit)

    frame_atom = np.full(n_frames, -1, dtype=np.int32)
    frame_atom[valid] = inverse
    decoded = np.full(n_frames, -1, dtype=np.int16)
    for seg_entry in segments:
        start, end = int(seg_entry[-2]), int(seg_entry[-1])
        fa = frame_atom[start:end]
        ok = fa >= 0
        if not np.any(ok):
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            path = _log_viterbi(log_pi, log_A, log_emit_atom[fa[a:b]])
            decoded[start + a:start + b] = path.astype(np.int16)
    return decoded


def consensus_partition(
    labels_matrix: np.ndarray,
    k: int,
    max_atoms: int = 8000,
    min_support: float = 0.5,
    segments: Optional[Sequence[Tuple[Any, int, int]]] = None,
    decode_sticky: Optional[float] = 0.15,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build a cleaned consensus partition of R readout label sequences into k states.

    Combines R decoded partitions via frame-weighted average linkage on co-association over the top ``max_atoms``
    label-tuple atoms, eliminates unsupported orphan transition states via the support rule (``min_support``),
    orders states by descending frame count, and optionally applies post-consensus Viterbi decoding strictly within
    ``segments`` (each entry ending in ``(start, end)``).

    Args:
        labels_matrix: Integer array of shape ``(n_frames, R)`` with state labels (``-1`` = invalid/missing).
        k: Target number of consensus states.
        max_atoms: Maximum number of distinct label-tuple atoms used in exact UPGMA linkage (remaining atoms are
            assigned by highest mean co-association). Defaults to 8000.
        min_support: Minimum fraction of readouts (in ``[0, 1]``) that must each map a state into a consensus state
            for it to survive; unsupported states are absorbed into their highest co-association kept state while
            cutting the linkage tree deeper to preserve ``k`` states. Set to 0 to disable. Defaults to 0.5.
        segments: Optional sequence of ``(..., start, end)`` tuples marking contiguous video/animal segments for
            post-consensus Viterbi decoding. None disables post-consensus Viterbi.
        decode_sticky: Stickiness blended into the consensus transition matrix for post-consensus Viterbi (None or
            < 0 disables decoding). Defaults to 0.15.

    Returns:
        labels: int16 array of shape ``(n_frames,)`` with consensus state indices ``0..k-1`` (``-1`` where invalid).
        votes: float32 array of shape ``(n_frames,)`` giving per-frame readout agreement confidence in ``[0, 1]``
            (NaN where invalid).
        info: Dictionary of summary diagnostics (atoms, core_atoms, core_coverage, k_cut, orphans_merged,
            min_support_share, unsupported_states, viterbi_sticky).
    """
    L = np.asarray(labels_matrix)
    if L.ndim != 2 or L.shape[1] < 1:
        raise ValueError(f"labels_matrix must have shape (n_frames, R) with R >= 1, got {L.shape}")
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    n_frames, R = L.shape
    valid = (L >= 0).all(axis=1)
    Lv = np.ascontiguousarray(L[valid].astype(np.int32))
    if len(Lv) == 0:
        raise ValueError("No valid frames (all rows contain negative labels).")
    atoms, inverse, counts = np.unique(Lv, axis=0, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).reshape(-1)
    n_atoms = len(atoms)
    order = np.argsort(-counts, kind="stable")
    core = order[:min(int(max_atoms), n_atoms)]
    if len(core) < k:
        raise ValueError(f"Only {len(core)} distinct label tuples for K = {k}: too few frames or readouts.")
    A = atoms[core]
    co = np.zeros((len(core), len(core)), dtype=np.float32)
    for r in range(R):
        co += A[:, r][:, None] == A[:, r][None, :]
    D = 1.0 - co.astype(np.float64) / R
    del co
    merges = _nn_chain_average(D, counts[core])
    del D
    n_labels = int(Lv.max()) + 1
    rest = order[len(core):]

    def _assign_cut(k_cut):
        core_labels = _cut_merges(merges, len(core), k_cut)
        st = np.full(n_atoms, -1, dtype=np.int32)
        st[core] = core_labels
        if len(rest):
            share_c = np.zeros((R, k_cut, n_labels), dtype=np.float64)
            for r in range(R):
                np.add.at(share_c[r], (core_labels, A[:, r]), counts[core])
            share_c /= np.maximum(share_c.sum(axis=2, keepdims=True), 1e-300)
            sc = np.zeros((len(rest), k_cut), dtype=np.float64)
            for r in range(R):
                sc += share_c[r][:, atoms[rest, r]].T
            st[rest] = sc.argmax(axis=1)
        return st

    min_req = int(np.ceil(float(min_support) * R - 1e-12)) if (min_support is not None and min_support > 0) else 0
    k_cut_used = k
    if min_req <= 0 or len(core) == k:
        atom_state = _assign_cut(k)
    else:
        max_k_cut = min(len(core) - 1, k + max(2 * k, 40))
        best = None
        for k_cut in range(k, max_k_cut + 1):
            st = _assign_cut(k_cut)
            sup = _consensus_state_support(atoms, counts, st, k_cut, n_labels)
            n_sup = int((sup >= min_req).sum())
            if best is None or n_sup > best[0]:
                best = (n_sup, -k_cut, st, sup, k_cut)
            if n_sup >= k:
                break
        _, _, st_raw, sup_raw, k_cut_used = best
        if k_cut_used == k:
            atom_state = st_raw
        else:
            sizes_raw = np.bincount(st_raw, weights=counts, minlength=k_cut_used)
            rank_order = sorted(
                range(k_cut_used),
                key=lambda s: (int(sup_raw[s] >= min_req), int(sup_raw[s]), float(sizes_raw[s])),
                reverse=True,
            )
            kept = np.array(sorted(rank_order[:k]), dtype=np.int32)
            kept_map = np.full(k_cut_used, -1, dtype=np.int32)
            kept_map[kept] = np.arange(k, dtype=np.int32)
            atom_state = kept_map[st_raw]
            orphans = atom_state < 0
            if np.any(orphans):
                kept_mask = ~orphans
                share_k = np.zeros((R, k, n_labels), dtype=np.float64)
                for r in range(R):
                    np.add.at(share_k[r], (atom_state[kept_mask], atoms[kept_mask, r]), counts[kept_mask])
                share_k /= np.maximum(share_k.sum(axis=2, keepdims=True), 1e-300)
                sc_o = np.zeros((int(orphans.sum()), k), dtype=np.float64)
                for r in range(R):
                    sc_o += share_k[r][:, atoms[orphans, r]].T
                atom_state[orphans] = sc_o.argmax(axis=1)

    sizes = np.bincount(atom_state, weights=counts, minlength=k)
    rank = np.empty(k, dtype=np.int32)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(k)
    atom_state = rank[atom_state]

    labels = np.full(n_frames, -1, dtype=np.int16)
    labels[valid] = atom_state[inverse]

    viterbi_applied = False
    if segments is not None and decode_sticky is not None and decode_sticky >= 0 and k >= 2:
        atom_coassoc = _consensus_atom_coassoc(atoms, counts, atom_state, k, n_labels)
        labels = _viterbi_decode_consensus(labels, valid, inverse, atom_coassoc, k, segments, sticky=decode_sticky)
        dec_sizes = np.bincount(labels[valid], minlength=k)
        dec_rank = np.empty(k, dtype=np.int16)
        dec_rank[np.argsort(-dec_sizes, kind="stable")] = np.arange(k, dtype=np.int16)
        labels[valid] = dec_rank[labels[valid]]
        viterbi_applied = True

    final_valid = labels[valid].astype(np.int32)
    agree_frames = np.zeros(len(final_valid), dtype=np.float32)
    final_support = np.zeros(k, dtype=np.int32)
    for r in range(R):
        table = np.zeros((n_labels, k), dtype=np.float64)
        np.add.at(table, (Lv[:, r], final_valid), 1.0)
        present = table.sum(axis=1) > 0
        owners = table.argmax(axis=1)
        if np.any(present):
            final_support[np.unique(owners[present])] += 1
        agree_frames += (owners[Lv[:, r]] == final_valid)
    votes = np.full(n_frames, np.nan, dtype=np.float32)
    votes[valid] = agree_frames / max(R, 1)
    info = {
        "atoms": int(n_atoms),
        "core_atoms": int(len(core)),
        "core_coverage": float(counts[core].sum() / max(counts.sum(), 1)),
        "k_cut": int(k_cut_used),
        "orphans_merged": int(k_cut_used - k),
        "min_support_share": float(final_support.min() / max(R, 1)) if k else 0.0,
        "unsupported_states": int((final_support < min_req).sum()) if min_req > 0 else 0,
        "viterbi_sticky": float(decode_sticky) if viterbi_applied else None,
    }
    return labels, votes, info


def get_contrastive_soft_counts_consensus(
    coordinates,
    embeddings: Dict[str, np.ndarray],
    animal_ids: list,
    window_size: int = 12,
    supervised_annotations=None,
    N_clusters_per_gate: Optional[Union[int, str, list]] = None,
    n_consensus_seeds: int = 10,
    gate_edges: Optional[Dict[Any, np.ndarray]] = None,
    sample_size: int = 200000,
    random_state: int = 0,
    embedding_gates: Any = "Center",
    temporal_smooth_win: Optional[int] = 5,
    n_micro: int = 200,
    min_micro_per_macro: int = 3,
    lagtime: int = 3,
    decode_method: str = "viterbi_macro",
    decode_sticky: float = 0.15,
    decode_emit_tau: float = 0.25,
    max_atoms: int = 8000,
    min_support: float = 0.5,
    consensus_decode_sticky: Optional[float] = 0.15,
    table_suffix: str = "",
    column_weights: Optional[np.ndarray] = None,
    standardize: bool = True,
):
    """Multi-seed consensus modularity clustering of contrastive embeddings (no distance gates).

    Fits ``n_consensus_seeds`` independent modularity microstate readouts (seeds ``random_state .. random_state + R - 1``),
    selects ``K* = median(max_q)`` automatically when ``N_clusters_per_gate`` is ``None`` or ``"auto"``, decodes each
    seed at ``K``, and combines them via :func:`consensus_partition` (frame-weighted co-association linkage, support
    rule eliminating orphan transition states, and post-consensus Viterbi decoding).

    Each returned ``TableDict`` carries ``._window_size``, ``._consensus_votes`` (dict of per-frame confidence in
    ``[0, 1]`` per key), and ``._consensus_info`` (diagnostics including ``k``, ``max_q_per_seed``, ``orphans_merged``,
    and ``min_support_share``).
    """
    n_seeds = int(n_consensus_seeds)
    if n_seeds < 2:
        raise ValueError(f"n_consensus_seeds must be >= 2 for consensus clustering, got {n_consensus_seeds}")

    auto_k = N_clusters_per_gate is None or (isinstance(N_clusters_per_gate, str) and N_clusters_per_gate.lower() == "auto")
    if not auto_k:
        fixed_k = int(N_clusters_per_gate[0] if isinstance(N_clusters_per_gate, (list, tuple)) else N_clusters_per_gate)
        if fixed_k < 2:
            raise ValueError(f"N_clusters_per_gate must be >= 2 (or None/'auto'), got {N_clusters_per_gate!r}")
    else:
        fixed_k = None

    if gate_edges is None and supervised_annotations is None:
        gate_edges = compute_gate_edges(
            coordinates=coordinates,
            animal_ids=animal_ids,
            keys=list(embeddings.keys()),
            window_size=window_size,
            supervised_annotations=supervised_annotations,
            M_gates=1,
            embedding_gates=embedding_gates,
        )

    keys, gates, gate_masks, Z_by_key, _ = _preprocess_gates(
        coordinates=coordinates,
        embeddings=embeddings,
        animal_ids=animal_ids,
        window_size=window_size,
        supervised_annotations=supervised_annotations,
        M_gates=1,
        embedding_gates=embedding_gates,
        gate_edges=gate_edges,
    )

    seeds = [int(random_state) + i for i in range(n_seeds)]
    fit_k = fixed_k if fixed_k is not None else max(2, int(n_micro) // max(int(min_micro_per_macro), 1))

    # Fit microstate MSM + observed counts once per seed
    seed_models = {}
    max_qs_by_gate = {gate: [] for gate in gates}
    for s in seeds:
        models = _fit_msmpcca_models(
            keys=keys,
            gates=gates,
            gate_masks=gate_masks,
            Z_by_key=Z_by_key,
            embeddings=embeddings,
            M_gates_eff=1,
            N_clusters_per_gate=[fit_k],
            sample_size=sample_size,
            random_state=s,
            n_micro=n_micro,
            min_micro_per_macro=min_micro_per_macro,
            lagtime=lagtime,
            pcca=False,
            column_weights=column_weights,
            standardize=standardize,
        )
        seed_models[s] = models
        for gate in gates:
            m = models[gate][0]
            if m is not None and m.get("counts") is not None:
                _, q = _modularity_merge_path(m["counts"])
                max_qs_by_gate[gate].append(_modularity_max_q(q))

    table_path = os.path.join(coordinates._project_path, coordinates._project_name, "Tables")
    soft_counts_tables = {}

    for gate_idx, gate in enumerate(gates):
        max_qs = max_qs_by_gate[gate]
        if fixed_k is not None:
            k_target = fixed_k
        elif max_qs:
            k_target = max(2, int(np.rint(np.median(max_qs))))
        else:
            k_target = 2

        # Segment layout across keys
        lengths = [int(_get_Z(Z_by_key, embeddings, key).shape[0]) for key in keys]
        total_frames = int(sum(lengths))
        segments = []
        offset = 0
        for key, length in zip(keys, lengths):
            segments.append((key, offset, offset + length))
            offset += length

        # Regroup and decode each seed at k_target
        L = np.full((total_frames, n_seeds), -1, dtype=np.int16)
        for r, s in enumerate(seeds):
            model = seed_models[s][gate][0]
            if model is None:
                continue
            regrouped = _regroup_macrostates(
                model, k_target, macro_method="modularity", seed=int(s + 1000 * gate_idx),
            )
            for key, start, end in segments:
                Z0 = _get_Z(Z_by_key, embeddings, key)
                mask = np.asarray(gate_masks[gate][0][key], dtype=bool)
                P = np.full((Z0.shape[0], k_target), np.nan, dtype=np.float32)
                for seg_s, seg_e in _mask_to_runs(mask, min_len=1):
                    P[seg_s:seg_e, :] = _decode_segment_kinetic(
                        Z0[seg_s:seg_e, :],
                        regrouped,
                        method=decode_method,
                        sticky=decode_sticky,
                        emit_tau=decode_emit_tau,
                    )
                if temporal_smooth_win and temporal_smooth_win > 1:
                    finite_rows = np.isfinite(P).all(axis=1)
                    if np.any(finite_rows):
                        P_fill = np.where(np.isfinite(P), P, 0.0)
                        P_sm = _temporal_smooth(P_fill, temporal_smooth_win)
                        P_sm[~finite_rows] = np.nan
                        P = P_sm
                valid_rows = np.isfinite(P).all(axis=1)
                lab = np.full(Z0.shape[0], -1, dtype=np.int16)
                if np.any(valid_rows):
                    lab[valid_rows] = np.argmax(P[valid_rows], axis=1).astype(np.int16)
                L[start:end, r] = lab

        labels, votes, info = consensus_partition(
            L,
            k=k_target,
            max_atoms=max_atoms,
            min_support=min_support,
            segments=segments,
            decode_sticky=consensus_decode_sticky,
        )

        gate_tag = _gate_to_tag(gate)
        out_tables = {}
        votes_by_key = {}
        eye_k = np.eye(k_target, dtype=np.float32)
        for key, start, end in segments:
            lab = labels[start:end]
            onehot = np.full((len(lab), k_target), np.nan, dtype=np.float32)
            ok = lab >= 0
            if np.any(ok):
                onehot[ok] = eye_k[lab[ok]]
            table_path_key = os.path.join(
                table_path, key, f"{key}_soft_counts_consensus_{gate_tag}{table_suffix}"
            )
            out_tables[key] = deepof.utils.save_dt(
                onehot, table_path_key, coordinates._very_large_project
            )
            votes_by_key[key] = votes[start:end]

        td = deepof.data.TableDict(
            out_tables,
            typ="unsupervised_counts",
            table_path=table_path,
            exp_conditions=coordinates.get_exp_conditions,
        )
        td._window_size = int(window_size)
        td._consensus_votes = votes_by_key
        td._consensus_info = {
            **info,
            "k": int(k_target),
            "max_q_per_seed": [int(q) for q in max_qs],
            "seeds": list(seeds),
        }
        soft_counts_tables[gate] = td

    return soft_counts_tables


def _knee(k: np.ndarray, y: np.ndarray, increasing: bool) -> Optional[int]:
    """Knee of a curve (kneedle on the min-max normalized curve): K with the largest distance to the chord."""
    ok = np.isfinite(y)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0:
        return None
    x = (k[ok] - k[ok].min()) / np.ptp(k[ok])
    y = (y[ok] - y[ok].min()) / np.ptp(y[ok])
    return int(k[ok][np.argmax(y - x if increasing else y + x)])


def _fit_msm_on_dtrajs(dtrajs: List[np.ndarray], lagtime: int) -> Optional[dict]:
    """MSM on microstate trajectories: active microstates, transition matrix and stationary distribution."""
    import logging
    import deeptime.markov.msm._maximum_likelihood_msm as mlm

    count_model = TransitionCountEstimator(lagtime=int(lagtime), count_mode="sliding").fit(dtrajs).fetch_model()
    # deeptime logs every disconnected microstate it skips (common in bootstrap samples); only the active set is used
    logger = logging.getLogger(mlm.__file__)
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        msm = MaximumLikelihoodMSM(reversible=True).fit(count_model).fetch_model()
    finally:
        logger.setLevel(level)
    active, n_msm = _get_active_state_symbols(count_model, msm)
    if active is None:
        active = np.arange(n_msm or 0, dtype=np.int32)
    if active.shape[0] < 2:  # pragma: no cover
        return None
    pi = np.maximum(np.asarray(msm.stationary_distribution, dtype=np.float64).reshape(-1), 0.0)
    return {"msm": msm, "active": active, "P": _row_normalize(np.asarray(msm.transition_matrix, dtype=np.float64)),
            "pi": pi / max(pi.sum(), 1e-12), "counts": _transition_counts(dtrajs, active, lagtime)}


def _pcca_memberships_fast(P: np.ndarray, pi: np.ndarray, n_macrostates: int) -> np.ndarray:
    """PCCA+ memberships from the inner simplex algorithm only, without deeptime's rotation optimization (Nelder-Mead
    over (K-1)^2 parameters, minutes for K of 20 and more). Soft memberships are less refined; the hard assignments
    (argmax) mostly agree with full PCCA+. Needs a connected, reversible P (the active set of the MSM)."""
    from deeptime.markov.tools.analysis import eigenvectors
    from deeptime.markov.tools.analysis.dense._pcca import _pcca_connected_isa

    evecs = np.real(eigenvectors(P, int(n_macrostates)))
    evecs = evecs / np.sqrt(np.sum(evecs * pi[:, None] * evecs, axis=0))
    evecs[:, 0] = np.abs(evecs[:, 0])
    chi, _ = _pcca_connected_isa(evecs, int(n_macrostates))
    chi = np.clip(np.asarray(chi, dtype=np.float64), 0.0, None)
    empty = chi.sum(axis=1) <= 0
    chi[empty, 0] = 1.0  # pragma: no cover (rows clipped to zero)
    return (chi / chi.sum(axis=1, keepdims=True)).astype(np.float32)


def cluster_number_selection(
    embeddings: table_dict,
    method: str = "modularity",
    k_range: Sequence[int] = range(4, 41, 2),
    n_micro: int = 200,
    lagtime: int = 3,
    split_factor: float = 3.0,
    n_repeats: int = 5,
    sample_size: int = 200000,
    random_state: int = 0,
    standardize: Optional[bool] = None,
) -> pd.DataFrame:
    """Criteria for choosing the number of clusters of the MSM-based soft count extraction (embedding_per_video).

    The microstates (k-means with n_micro centroids) and their MSM are fitted once; every K is then clustered on the
    microstates only (PCCA, the split of "combined", or weighted k-means of "kmeans"), so a sweep takes seconds after
    the first fit. PCCA uses the fast inner simplex solution of PCCA+ (see _pcca_memberships_fast) instead of the
    optimized memberships of embedding_per_video, which take minutes per K for larger K. No gating (as M_gates=1).
    Criteria per K:
        explained_dispersion: share of the dispersion of the microstate centroids explained by the clusters
            (population-weighted, in the standardized embedding space); elbow
        metastability: mean probability to stay in the same cluster after lagtime frames; drops once clusters cut
            through regions the animals move through quickly
        stability: mean adjusted Rand index between the microstate labels of the full data and of n_repeats bootstrap
            samples of trajectory chunks (re-fitted MSM); is the clustering at this K reproducible?
        timescale_gap: ratio of the (K-1)th to the Kth implied timescale of the microstate MSM; large if the dynamics
            have K metastable states (independent of the method)
        max_share: largest cluster share, from the microstates each cluster owns (as decoded; no suggestion; shows
            oversized "leftover" clusters). n_clusters counts the clusters that own microstates.
    For an embedding without clear structure no K is "the" optimum: each criterion gets its own suggestion (knee for
    explained_dispersion and metastability, largest K within 0.01 of the maximum for stability, maximum for
    timescale_gap), stored in df.attrs["suggested"].

    Args:
        embeddings (table_dict): Embeddings per experiment (as returned by embedding_per_video).
        method (str): Soft count extraction method to evaluate: "modularity" (default), "bace", "msm" (PCCA), "kmeans", "combined" (PCCA with the
            split of oversized states; n_clusters then holds the final number of clusters per K), or "pcca_counts".
        k_range (Sequence[int]): Numbers of clusters (for "combined": PCCA states before the split) to evaluate.
        n_micro (int): Number of microstates, at least 3 * max(k_range) are used. Use the same as for embedding_per_video.
        lagtime (int): MSM lag time in frames, as in embedding_per_video.
        split_factor (float): Only for "combined", as in embedding_per_video.
        n_repeats (int): Number of bootstrap repeats for the stability (0: skip).
        sample_size (int): Number of samples for fitting the microstates.
        random_state (int): Random seed.
        standardize (bool): Whether to scale embedding columns to unit variance before fitting microstates. None (default):
            follows embeddings._view_space (False for view/bottleneck embeddings, True for backbone embeddings).

    Returns:
        pd.DataFrame: One row per K with the criteria; df.attrs["suggested"]: suggested K per criterion.
    """
    from sklearn.metrics import adjusted_rand_score

    if method not in ("bace", "msm", "kmeans", "combined", "modularity", "pcca_counts"):
        raise ValueError("method needs to be \"bace\", \"msm\", \"kmeans\", \"combined\", \"modularity\" or "
                         f"\"pcca_counts\", got {method!r}")
    k_values = np.array(sorted(set(int(k) for k in k_range)))
    if k_values.size == 0 or k_values.min() < 2:
        raise ValueError("k_range needs to contain numbers of clusters >= 2")
    if method == "combined" and not split_factor > 0:
        raise ValueError(f"split_factor needs to be > 0, got {split_factor!r}")

    # Contiguous runs of finite embeddings per experiment
    segments = []
    for key in embeddings.keys():
        Z = np.asarray(get_dt(embeddings, key), dtype=np.float32)
        segments.extend(Z[s:e] for s, e in _mask_to_runs(np.isfinite(Z).all(axis=1), min_len=lagtime + 2))
    if not segments:
        raise ValueError("No embedding segments long enough for the MSM lag time.")
    if standardize is None:
        standardize = not getattr(embeddings, "_view_space", False)
    k_max = int(k_values.max())
    scaler, kmeans, n_micro_eff = _fit_microstates_kmeans(
        seg_spatial=segments, sample_size=sample_size, seed=random_state, n_micro=max(int(n_micro), 3 * k_max),
        min_micro_per_macro=3, N_clusters_per_gate=k_max, standardize=bool(standardize))
    dtrajs = _segments_to_dtrajs(seg_temporal=segments, scaler=scaler, kmeans=kmeans)
    reference = _fit_msm_on_dtrajs(dtrajs, lagtime)
    if reference is None:  # pragma: no cover
        raise RuntimeError("The MSM of the microstates could not be fitted.")
    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float64)

    def memberships(fit, k, seed):
        """Cluster memberships (n_active, n_clusters) of the active microstates of an MSM fit."""
        model = {"active_syms": fit["active"], "kmeans": kmeans, "pi_micro": fit["pi"], "P_micro": fit["P"],
                 "n_micro_eff": n_micro_eff, "chi": np.ones((fit["active"].shape[0], 1), dtype=np.float32),
                 "counts": fit["counts"]}
        k = int(min(k, fit["active"].shape[0]))
        if method in ("kmeans", "bace", "modularity", "pcca_counts"):
            return _regroup_macrostates(model, k, macro_method=method, seed=seed)["chi"]
        chi = _pcca_memberships_fast(fit["P"], fit["pi"], k)
        if method == "combined":
            chi = _regroup_macrostates({**model, "chi": chi}, k, split_factor=split_factor, seed=seed)["chi"]
        return chi

    # Implied timescales of the microstate MSM (index i: ith slowest process, 0: stationary)
    eig = np.sort(np.clip(np.abs(np.linalg.eigvals(reference["P"])), 1e-12, 1 - 1e-12))[::-1]
    timescales = -lagtime / np.log(eig)

    # Bootstrap samples: trajectory chunks (keep the dynamics within a chunk), drawn with replacement
    rng = np.random.default_rng(random_state)
    chunk = max(50 * lagtime, 500)
    chunks = [d[s:s + chunk] for d in dtrajs for s in range(0, len(d), chunk) if len(d[s:s + chunk]) >= lagtime + 2]
    boot_fits = []
    for _ in range(n_repeats):
        fit = _fit_msm_on_dtrajs([chunks[i] for i in rng.integers(len(chunks), size=len(chunks))], lagtime)
        if fit is not None:
            boot_fits.append(fit)

    rows = []
    pi = reference["pi"]
    active_c = centers[reference["active"]]
    total = np.sum(pi * np.sum((active_c - pi @ active_c) ** 2, axis=1))
    for k in tqdm.tqdm(k_values, desc=f"{'Cluster number selection':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="K"):
        row = {"K": int(k)}
        try:
            chi = memberships(reference, k, random_state)
        except Exception:  # pragma: no cover  (PCCA can fail for single K)
            rows.append(row)
            continue
        labels = np.argmax(chi, axis=1)
        within = 0.0
        for c in np.unique(labels):
            w, x = pi[labels == c], active_c[labels == c]
            within += np.sum(w * np.sum((x - w @ x / max(w.sum(), 1e-12)) ** 2, axis=1))
        P_macro, pi_macro = _coarse_grain_transition(reference["P"], pi, chi)
        used = pi_macro > 0
        crisp = np.bincount(labels, weights=pi, minlength=chi.shape[1]) / max(pi.sum(), 1e-12)  # as decoded
        row.update(n_clusters=int(np.sum(crisp > 0)), explained_dispersion=1.0 - within / max(total, 1e-12),
                   metastability=float(np.mean(np.diag(P_macro)[used])), max_share=float(crisp.max()),
                   timescale_gap=float(timescales[k - 1] / timescales[k]) if k < len(timescales) else np.nan)
        scores = []
        for r, fit in enumerate(boot_fits):
            try:
                boot_labels = np.argmax(memberships(fit, k, random_state + r + 1), axis=1)
            except Exception:  # pragma: no cover
                continue
            _, i_ref, i_boot = np.intersect1d(reference["active"], fit["active"], return_indices=True)
            scores.append(adjusted_rand_score(labels[i_ref], boot_labels[i_boot]))
        row.update(stability=float(np.mean(scores)) if scores else np.nan,
                   stability_std=float(np.std(scores)) if scores else np.nan)
        rows.append(row)

    columns = ["K", "n_clusters", "explained_dispersion", "metastability", "stability", "stability_std",
               "timescale_gap", "max_share"]
    df = pd.DataFrame(rows).reindex(columns=columns)
    k_arr = df["K"].to_numpy(dtype=float)
    best = lambda col: int(df.loc[df[col].idxmax(), "K"]) if df[col].notna().any() else None
    # stability: largest K within 0.01 of the most stable one (ties are common, e.g. ARI 1 for several K)
    finest_best = lambda col: (int(df.loc[df[col] >= df[col].max() - 0.01, "K"].max())
                               if df[col].notna().any() else None)
    df.attrs["method"] = method
    df.attrs["suggested"] = {
        "explained_dispersion": _knee(k_arr, df["explained_dispersion"].to_numpy(dtype=float), increasing=True),
        "metastability": _knee(k_arr, df["metastability"].to_numpy(dtype=float), increasing=False),
        "stability": finest_best("stability"),
        "timescale_gap": best("timescale_gap"),
    }
    return df


def recluster(
    coordinates: coordinates,
    embeddings: table_dict,
    soft_counts: table_dict = None,
    min_confidence: float = 0.75,
    states: Union[str, int] = "aic",
    pretrained: Union[bool, str] = False,
    covariance_type: str = "diag",
    min_states: int = 2,
    max_states: int = 12,
    save: bool = True,
):
    """Recluster the data using a HMM-based approach. If soft_counts is provided, the model will use the soft cluster assignments as priors for a semi-supervised HMM.

    Args:
        coordinates: deepOF project where the data is stored.
        embeddings (table_dict): table dict with neural embeddings per animal experiment across time.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        min_confidence (float): minimum confidence the model should assign to a data point for the model to avoid resorting to a uniform prior around it.
        states: Number of states to use for the HMM. If "aic" or "bic", the number of states is chosen by minimizing the AIC or BIC criteria (respectively) over a predefined range of states.
        pretrained: Whether to use a pretrained model or not. If True, DeepOF will search for an existing file with the provided parameters. If a string, DeepOF will search for a file with the provided name.
        covariance_type: Type of covariance matrix to use for the HMM. Can be either "full", "diag", or "sphere".
        min_states: Minimum number of states to use for the HMM if automatic search is enabled.
        max_states: Maximum number of states to use for the HMM if automatic search is enabled.
        exclude_keys (list): list of keys to exclude
        save: Whether to save the trained model or not.

    Returns:
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time, using the new HMM-based segmentation on the embedding space.

    """

    # Expand dims of each element in the table dict, pad them all to the same length, and concatenate
    model_selection = []
    max_len = max([i.shape[0] for i in embeddings.values()])
    concat_embeddings = np.concatenate(
        [
            np.expand_dims(np.pad(i, ((0, max_len - i.shape[0]), (0, 0))), axis=0)
            for i in embeddings.values()
        ]
    )

    # Load Pretrained model if necessary, or train a new one if not
    if pretrained:  # pragma: no cover
        if isinstance(pretrained, str):
            hmm_model = pickle.load(open(pretrained, "rb"))[0]
        else:
            hmm_model = pickle.load(
                open(
                    os.path.join(
                        coordinates._project_path,
                        coordinates._project_name,
                        "Trained_models",
                        "hmm_trained_{}.pkl".format(states),
                    ),
                    "rb",
                )
            )[0]

    elif soft_counts is not None:
        concat_soft_counts = np.concatenate(
            [
                np.expand_dims(
                    np.pad(
                        i,
                        ((0, max_len - i.shape[0]), (0, 0)),
                        constant_values=1 / list(soft_counts.values())[0].shape[1],
                    ),
                    axis=0,
                )
                for i in soft_counts.values()
            ]
        )
        if min_confidence is not None:
            for st in concat_soft_counts:
                st[np.where(np.max(st, axis=1) <= min_confidence)[0]] = (
                    1 / list(soft_counts.values())[0].shape[1]
                )

        # Initialize and fit the model
        try:
            hmm_model = DenseHMM([Normal() for _ in range(concat_soft_counts.shape[2])])
            hmm_model = hmm_model.fit(X=concat_embeddings, priors=concat_soft_counts)
        except: # pragma: no cover
            hmm_model = DenseHMM(
                [
                    Normal(covariance_type="diag")
                    for _ in range(concat_soft_counts.shape[2])
                ]
            )
            hmm_model = hmm_model.fit(X=concat_embeddings, priors=concat_soft_counts)


    else:

        if isinstance(states, int):
            min_states = max_states = states

        # Fit a range of HMMs with different number of states
        hmm_model, model_selection = _fit_hmm_range(
            embeddings,
            states,
            min_states,
            max_states,
            covariance_type="diag",
        )

    # Save the best model
    if save:  # pragma: no cover
        pickle.dump(
            [hmm_model, model_selection],
            open(
                os.path.join(
                    coordinates._project_path,
                    coordinates._project_name,
                    "Trained_models",
                    "hmm_trained_{}.pkl".format(states),
                ),
                "wb",
            ),
        )

    # remove experiment conditions for which potentially no soft_counts were generated
    exp_conds=coordinates.get_exp_conditions
    exp_conds=exp_conds = {key: coordinates.get_exp_conditions[key] for key in embeddings.keys() if key in coordinates.get_exp_conditions}
    if len(exp_conds)==0:
        exp_conds=None

    # Predict on each animal experiment
    soft_counts = hmm_model.predict_proba(concat_embeddings)
    soft_counts = deepof.data.TableDict(
        {
            key: np.array(soft_counts[i][: embeddings[key].shape[0]])
            for i, key in enumerate(embeddings.keys())
        },
        typ="unsupervised_counts",
        table_path=os.path.join(coordinates._project_path, coordinates._project_name, "Tables"),
        exp_conditions=exp_conds,
    )

    if len(model_selection) > 0:
        return soft_counts, model_selection

    return soft_counts


def get_time_on_cluster(
    soft_counts: table_dict,
    normalize: bool = True,
    reduce_dim: bool = False,
    bin_info: Union[dict,np.ndarray] = None,
    roi_number: int = None,
    animals_in_roi: list = None,
):
    """Compute how much each animal spends on each cluster.

    Requires a set of cluster assignments.

    Args:
        soft_counts (TableDict): A dictionary of soft counts, where the keys are the names of the experimental conditions, and the values are the soft counts for each condition.
        normalize (bool): Whether to normalize the time by the total number of frames in each condition.
        reduce_dim (bool): Whether to reduce the dimensionality of the embeddings to 2D. If False, the embeddings are kept in their original dimensionality.
        bin_info (Union[dict,np.ndarray]): A dictionary or single array containing start and end positions of all sections for given embeddings and ROIs
        roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 

 
    Returns:
        A dataframe with the time spent on each cluster for each experiment.

    """
    hard_count_counters={}
    arr_ranges={}
    for key in soft_counts.keys():
        if isinstance(bin_info, np.ndarray):
            arr_ranges[key] = bin_info 
        elif isinstance(bin_info, dict):
            arr_ranges[key] = bin_info[key]["time"]
        elif bin_info is None:
            arr_ranges[key] = None

    preloaded = {}

    def load_single_key(key,arr_range):
        return key, get_dt(soft_counts, key, load_range=arr_range)

    max_workers = min(32, (cpu_count() or 1) + 4) 

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(load_single_key, key, arr_ranges[key]): key for key in soft_counts}
        for future in as_completed(futures):
            key, result = future.result()
            preloaded[key] = result

    for key in soft_counts.keys():
        
        # Determine most likely bin for each frame (N x n_bins) -> (N x 1)
        # Load full dataset (arr_range==None) or section
        #hard_counts = np.argmax(get_dt(soft_counts,key, load_range=arr_range), axis=1)
        hard_counts = deepof.utils.row_nanargmax(preloaded[key])

        if roi_number is not None:
            hard_counts = deepof.utils.get_unsupervised_behaviors_in_roi(hard_counts, bin_info[key], animals_in_roi)
            hard_counts=hard_counts[hard_counts >= 0]
        
        
        # Create dictionary with number of bin_occurences per bin
        hard_count_counters[key] = Counter(hard_counts[~np.isnan(hard_counts)])

        if normalize:
            hard_count_counters[key]={
                k: v / sum(list(hard_count_counters[key].values())) for k, v in hard_count_counters[key].items()
                }
    #reset function warning
    deepof.utils.get_unsupervised_behaviors_in_roi._warning_issued = False
            
    # Aggregate all videos in a dataframe
    counter_df = pd.DataFrame(hard_count_counters).T.fillna(0)
    counter_df = counter_df[sorted(counter_df.columns)]

    if reduce_dim:

        agg_pipeline = Pipeline(
            [("PCA", PCA(n_components=2)), ("scaler", StandardScaler())]
        )

        counter_df = pd.DataFrame(
            agg_pipeline.fit_transform(counter_df), index=counter_df.index
        )

    return counter_df


@deepof.data_loading._suppress_warning(
    warn_messages=[
        "Mean of empty slice"
    ]
)
def get_aggregated_embedding(
    embedding: np.ndarray, 
    reduce_dim: bool = False, 
    agg: str = "mean", 
    bin_info: Union[dict,np.ndarray] = None, 
    roi_number:int = None, 
    animals_in_roi: list = None, 
    roi_mode: str = "mousewise"
):
    """Aggregate the embeddings of a set of videos, using the specified aggregation method.

    Instead of an embedding per chunk, the function returns an embedding per experiment.

    Args:
        embedding (np.ndarray): A dictionary of embeddings, where the keys are the names of the experimental conditions, and the values are the embeddings for each condition.
        reduce_dim (bool): Whether to reduce the dimensionality of the embeddings to 2D. If False, the embeddings are kept in their original dimensionality.
        agg (str): The aggregation method to use. Can be either "mean" or "median".
        bin_info (Union[dict,np.ndarray]): A dictionary or single array containing start and end positions or indices of all sections for given embeddings
        roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded)       
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                                                       
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                

    Returns:
        A dataframe with the aggregated embeddings for each experiment.

    """
    
    # Aggregate the provided embeddings and cast to a dataframe
    agg_embedding={}
    preloaded = {}
    redundant_sets = []

    def load_single_key(key):
        arr_range = None
        if isinstance(bin_info, dict):
            arr_range = bin_info[key]["time"]
        else:
            arr_range = bin_info
        return key, get_dt(embedding, key, load_range=arr_range)
    
    # Not yet used
    #def collect_redundant(current_embedding: pd.DataFrame, corr_threshold: float = 0.90, min_obs: int = 10) -> set:
    #    """Collect columns with absolute correlation above threshold."""
    #    corr = current_embedding.corr(min_periods=min_obs).abs()
    #    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    #    return {c for c in upper.columns if any(upper[c] > corr_threshold)}

    max_workers = min(32, (cpu_count() or 1) + 4) 
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(load_single_key, key): key for key in embedding}
        for future in as_completed(futures):
            key, result = future.result()
            preloaded[key] = result


    for key in embedding.keys():
        
        current_embedding = preloaded[key]
        if roi_number is not None and type(current_embedding) == pd.DataFrame:
            current_embedding = deepof.utils.get_supervised_behaviors_in_roi(current_embedding, bin_info[key], animals_in_roi, roi_mode)
        elif roi_number is not None and type(current_embedding) == np.ndarray:
            current_embedding = deepof.utils.get_unsupervised_behaviors_in_roi(current_embedding, bin_info[key], animals_in_roi)

        # currently suboptimal, will be improved in a future version 
        if not type(current_embedding) == pd.DataFrame:  
            current_embedding = pd.DataFrame(current_embedding)

        if agg == "mean":
            agg_embedding[key] = np.nanmean(current_embedding, axis=0)
        elif agg == "median":
            agg_embedding[key] = np.nanmedian(current_embedding, axis=0)
    
    agg_embedding = pd.DataFrame(agg_embedding, index=current_embedding.columns).T

    # Drop columns that were redundant in ALL keys
    if True: #redundant_sets:
        cols_to_drop = [s for s in current_embedding.columns if 'distance' in str(s)] #set.intersection(*redundant_sets) & set(agg_embedding.columns)
        agg_embedding = agg_embedding.drop(columns=cols_to_drop)

    n_rows=agg_embedding.shape[0]

    if agg_embedding.isnull().any().any():
        agg_embedding_clean=agg_embedding.dropna()
        assert agg_embedding_clean.shape[0]>0, "agg_embeddings empty after NaN-row removal!"

        warning_message = (
            "\033[38;5;208m\n"  # Set text color to orange
            "Warning! Some rows of aggregated embeddings contained NaNs that were dropped! This can happen if the\n"
            "time bins are short or ROIs are strict, which leads to behaviors never occuring in some experiments.\n"
            f"In total {np.round((1-agg_embedding_clean.shape[0]/n_rows)*10000)/100} % of all rows were removed."
            "\033[0m"  # Reset text color
        )
        warnings.warn(warning_message)
    else:
        agg_embedding_clean=agg_embedding
    
    if reduce_dim:
        agg_pipeline = Pipeline(
            [("PCA", PCA(n_components=2)), ("scaler", StandardScaler())]
        )

        agg_embedding_clean = pd.DataFrame(
            agg_pipeline.fit_transform(agg_embedding_clean), index=agg_embedding_clean.index
        )
    
    agg_embedding = agg_embedding_clean.reindex(agg_embedding.index)

    deepof.utils.get_unsupervised_behaviors_in_roi._warning_issued = False

    return agg_embedding


def condition_distance_binning(
    embedding: table_dict,
    soft_counts: table_dict,
    exp_conditions: dict,
    start_bin: int = None,
    end_bin: int = None,
    step_bin: int = None,
    scan_mode: str = "growing_window",
    precomputed_bins: np.ndarray = None,
    agg: str = "mean",
    metric: str = "auc",
    n_jobs: int = cpu_count(),
):
    """Compute the distance between the embeddings of two conditions, using the specified aggregation method.

    Args:
        embedding (TableDict): A dictionary of embeddings, where the keys are the names of the experimental conditions, and the values are the embeddings for each condition.
        soft_counts (TableDict): A dictionary of soft counts, where the keys are the names of the experimental conditions, and the values are the soft counts for each condition.
        exp_conditions (dict): A dictionary of experimental conditions, where the keys are the names of the experiments, and the values are the names of their corresponding experimental conditions.
        start_bin (int): The index of the first bin to compute the distance for.
        end_bin (int): The index of the last bin to compute the distance for.
        step_bin (int): The step size of the bins to compute the distance for.
        scan_mode (str): The mode to use for computing the distance. Can be one of "growing-window" (used to select optimal binning), "per-bin" (used to evaluate how discriminability evolves in subsequent bins of a specified size) or "precomputed", which requires a numpy ndarray with bin IDs to be passed to precomputed_bins.
        precomputed_bins (np.ndarray): numpy array with integer bin sizes in frames, do not necessarily need to have the same size. Difference across conditions for each of these bins will be reported.
        agg (str): The aggregation method to use. Can be either "mean", "median", or "time_on_cluster".
        metric (str): The distance metric to use. Can be either "auc" (where the reported 'distance' is based on performance of a classifier when separating aggregated embeddings), or "wasserstein" (which computes distances based on optimal transport).
        n_jobs (int): The number of jobs to use for parallel processing.

    Returns:
        An array with distances between conditions across the resulting time bins

    """
    
    # Divide the embeddings in as many corresponding bins, and compute distances
    def embedding_distance(bin_index):

        nonlocal precomputed_cumsums

        if scan_mode == "per-bin":

            bin_info=np.array([bin_index*step_bin,(bin_index+1)*step_bin-1])

        elif scan_mode == "growing_window":
            bin_info=np.array([0,bin_index])

        else:
            assert precomputed_bins is not None, (
                "For precomputed binning, provide a numpy array with bin IDs under "
                "the precomputed_bins parameter"
            )
            
            bin_info=np.array([precomputed_cumsums[bin_index],precomputed_cumsums[bin_index+1]])

        return separation_between_conditions(
            embedding,
            soft_counts,
            bin_info,
            exp_conditions,
            agg,
            metric=metric,
        )

    if scan_mode == "per-bin":
        bin_range = range(end_bin // step_bin)
    elif scan_mode == "growing_window":
        bin_range = range(start_bin, end_bin, step_bin)
    else:
        bin_range = range(len(precomputed_bins))
        precomputed_cumsums=np.insert(np.cumsum(precomputed_bins), 0, 0)

    exp_condition_distance_array = Parallel(n_jobs=n_jobs)(
        delayed(embedding_distance)(bin_index) for bin_index in bin_range
    )

    return np.array(exp_condition_distance_array)


def separation_between_conditions(
    cur_embedding: table_dict,
    cur_soft_counts: table_dict,
    bin_info: Union[dict,np.ndarray],
    exp_conditions: dict,
    agg: str,
    metric: str,
):
    """Compute the distance between the embeddings of two conditions, using the specified aggregation method.

    Args:
        cur_embedding (TableDict): A dictionary of embeddings, where the keys are the names of the experimental conditions, and the values are the embeddings for each condition.
        cur_soft_counts (TableDict): A dictionary of soft counts, where the keys are the names of the experimental conditions, and the values are the soft counts for each condition.
        bin_info (Union[dict,np.ndarray]): A dictionary or single array containing start and end positions or indices of all sections for given embeddings
        exp_conditions (dict): A dictionary of experimental conditions, where the keys are the names of the experiments, and the values are the names of their corresponding experimental conditions.
        agg (str): The aggregation method to use. Can be one of "time on cluster", "mean", or "median".
        metric (str): The distance metric to use. Can be either "auc" (where the reported 'distance' is based on performance of a classifier when separating aggregated embeddings), or "wasserstein" (which computes distances based on optimal transport).

    Returns:
        The distance between the embeddings of the two conditions.

    """
    # Aggregate embeddings and add experimental conditions
    if agg == "time_on_cluster":
        aggregated_embeddings = get_time_on_cluster(
            cur_soft_counts, reduce_dim=True, bin_info=bin_info,
        )
    elif agg in ["mean", "median"]:
        aggregated_embeddings = get_aggregated_embedding(
            cur_embedding, agg=agg, reduce_dim=True, bin_info=bin_info,
        )

    if metric == "auc":

        # Compute AUC of a logistic regression classifying between conditions in the current bin
        y = LabelEncoder().fit_transform(
            aggregated_embeddings.index.map(exp_conditions)
        )

        current_clf = LogisticRegression(penalty=None)
        current_clf.fit(aggregated_embeddings, y)

        current_distance = roc_auc_score(
            y, current_clf.predict_proba(aggregated_embeddings)[:, 1]
        )

    else:

        aggregated_embeddings["exp_condition"] = aggregated_embeddings.index.map(
            exp_conditions
        )

        # Get arrays to compare, as time on cluster per condition in a list of arrays
        arrays_to_compare = [
            aggregated_embeddings.loc[aggregated_embeddings.exp_condition == cond]
            .drop("exp_condition", axis=1)
            .values
            for cond in set(exp_conditions.values())
        ]

        if metric == "wasserstein":
            # Compute Wasserstein distance between conditions in the current bin
            arrays_to_compare = [
                KernelDensity().fit(arr).sample(100, random_state=0)
                for arr in arrays_to_compare
            ]

            current_distance = ot.sliced_wasserstein_distance(
                *arrays_to_compare, n_projections=10000
            )

    return current_distance


def fit_normative_global_model(global_normal_embeddings: pd.DataFrame):
    """Fit a global model to the normal embeddings.

    Args:
        global_normal_embeddings (pd.DataFrame): A dictionary of embeddings, where the keys are the names of the experimental conditions, and the values are the embeddings for each condition.

    Returns:
        A fitted global model.

    """
    # Define the range of bandwidth values to search over
    params = {"bandwidth": np.linspace(0.1, 10, 200)}

    # Create an instance of the KernelDensity estimator
    kde = KernelDensity(kernel="gaussian")

    # Perform a grid search to find the optimal bandwidth value
    grid_search = GridSearchCV(
        kde, params, cv=np.minimum(10, global_normal_embeddings.shape[0])
    )
    grid_search.fit(global_normal_embeddings.values)

    kd_estimation = KernelDensity(
        kernel="gaussian", bandwidth=grid_search.best_params_["bandwidth"]
    ).fit(global_normal_embeddings.values)

    return kd_estimation


def enrichment_across_conditions(
    soft_counts: table_dict = None,
    supervised_annotations: table_dict = None,
    exp_conditions: dict = None,
    plot_speed: bool = False,
    bin_info: dict = None,
    roi_number: int = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    normalize: bool = False,
    custom_continuous_behavior_names: list = [],
    behaviors: list = None,
    animal_conditions: dict = None,
    exp_condition: str = None,
    animal_ids: list = None,
    pair_policy: str = "composition",
):
    """Compute the population of each cluster across conditions.

    Args:
        soft_counts (TableDict): A dictionary of soft counts, where the keys are the names of the experimental conditions, and the values are the soft counts for each condition.
        supervised_annotations (tableDict): table dict with supervised annotations per animal experiment across time.
        exp_conditions (dict): A dictionary of experimental conditions, where the keys are the names of the experiments, and the values are the names of their corresponding experimental conditions.
        plot_speed (bool): plot "speed" behavior
        bin_info (dict): A dictionary containing start and end positions or indices of all sections for given embeddings and ROIs
        roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                
        normalize (bool): Whether to normalize the population of each cluster across conditions.
        custom_continuous_behavior_names (list): list of potentially added names of custom continuous behaviors (should get sorted out)
        animal_conditions (dict): Animal-level conditions. If given together with supervised annotations, every behavior is
            attributed to the condition of the animal(s) involved (see deepof.conditions) instead of the video's condition.
        exp_condition (str): Name of the condition to use with animal_conditions.
        animal_ids (list): Animal ids of the project, needed with animal_conditions.
        pair_policy (str): Handling of undirected pair behaviors with animal_conditions: "composition", "both" or "exclude_mixed".

    Returns:
        A long format dataframe with the population of each cluster across conditions.

    """

    if supervised_annotations is None:
        keys = soft_counts.keys()
    else:
        keys = supervised_annotations.keys()


    counter_df = pd.DataFrame()
    if supervised_annotations is not None and animal_conditions is not None and behaviors is not None:
        # Behaviors may be given pooled over animals ("climb-arena"); select the matching annotation columns
        columns = get_dt(supervised_annotations, list(supervised_annotations.keys())[0], only_metainfo=True)["columns"]
        behaviors = deepof.conditions.expand_behaviors(behaviors, columns, animal_ids)


    if supervised_annotations is None:

        #assert list(current_eb.values())[0].shape[0] > 0

        # Extract time on cluster for all videos and add experimental information
        counter_df = get_time_on_cluster(
            soft_counts, normalize=normalize, reduce_dim=False, bin_info=bin_info, roi_number=roi_number, animals_in_roi=animals_in_roi,
        )
    else:
        
        for key in supervised_annotations.keys():
        
            #load and cut current data set
            current_sa=get_dt(supervised_annotations,key).iloc[bin_info[key]["time"]]
            if roi_number is not None:
                current_sa=deepof.utils.get_supervised_behaviors_in_roi(current_sa, bin_info[key], animals_in_roi,roi_mode)
            
            # drop non listed behaviors
            if behaviors is not None and not plot_speed:
                current_sa=current_sa.drop(columns=set(current_sa.columns) - set(behaviors))

            #only keep speed column or only drop speed column
            if plot_speed:
                selected_columns = [col for col in current_sa.columns if col.endswith("speed")]
            else:
                selected_columns = [col for col in current_sa.columns if not col.endswith(tuple(CONTINUOUS_BEHAVIORS+custom_continuous_behavior_names))]

            table = current_sa[selected_columns]

            # Extract time on each behaviour for all videos and add experimental information,
            # normalize to total experiment time if normalization is requested
            if normalize or plot_speed:
                counter_df[key] = (
                    np.sum(table) 
                / len(table)
                )       
            else:
                counter_df[key] = np.sum(table)
            
        counter_df = pd.DataFrame(counter_df).T

    counter_df["exp condition"] = counter_df.index.map(exp_conditions).astype(str)

    enrichment = (
        counter_df
        .reset_index(names="exp_id")
        .melt(
            id_vars=["exp_id", "exp condition"],
            var_name="cluster",
            value_name="time on cluster",
        )
    )
    if enrichment["cluster"][0]==0:
        enrichment["cluster"] = enrichment["cluster"].astype(float)
    else:    
        enrichment["cluster"] = enrichment["cluster"].astype(str)
    if supervised_annotations is not None and animal_conditions is not None:
        enrichment = deepof.conditions.attach_animal_conditions(
            enrichment, animal_conditions, exp_condition, animal_ids, pair_policy=pair_policy
        )

    return enrichment


def get_transitions(state_sequence: list, n_states: int, index_sequence: list=None):
    """Compute the transitions between states in a state sequence.

    Args:
        state_sequence (list): A list of states.
        n_states (int): The number of states.
        index_sequence (list): An optional list of index positions for the states. Will ensure that state transitions between non-neighboring sequence entries are skipped

    Returns:
        The resulting transition matrix.

    """
    transition_matrix = np.zeros([n_states, n_states])
    if index_sequence is None:
        for cur_state, next_state in zip(state_sequence[:-1], state_sequence[1:]):
            transition_matrix[cur_state, next_state] += 1
    else:
        for k, (cur_state, next_state) in enumerate(zip(state_sequence[:-1], state_sequence[1:])):
            if index_sequence[k+1]-index_sequence[k]==1:
                transition_matrix[cur_state, next_state] += 1
            else: # pragma: no cover
                continue

    return transition_matrix


def compute_transition_matrix_per_condition(
    soft_counts: table_dict,
    exp_conditions: dict,
    silence_diagonal: bool = False,
    bin_info: dict = None,
    roi_number: int = None,
    animals_in_roi: list = None,
    aggregate: str = True,
    normalize: str = True,
):
    """Compute the transition matrices specific to each condition.

    Args:
        soft_counts (TableDict): A dictionary of soft counts, where the keys are the names of the experimental conditions, and the values are the soft counts for each condition.
        exp_conditions (dict): A dictionary of experimental conditions, where the keys are the names of the experiments, and the values are the names of their corresponding
        silence_diagonal (bool): If True, diagonal elements on the transition matrix are set to zero.
        bin_info (dict): A dictionary containing start and end positions or indices of all sections for given embeddings and ROI information
        roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded        
        aggregate (str): Whether to aggregate the embeddings across time.
        normalize (str): Whether to normalize the population of each cluster across conditions.

    Returns:
        A dictionary of transition matrices, where the keys are the names of the experimental
        conditions, and the values are the transition matrices for each condition.

    """
    
    n_states = get_dt(soft_counts, list(soft_counts.keys())[0], only_metainfo=True)["num_cols"]

    transitions_dict = {}
    if aggregate: 
        for exp_cond in set(exp_conditions.values()):
            transitions_dict[exp_cond] = np.zeros([n_states, n_states])

    for key in soft_counts.keys():

        #Determine load range
        load_range = bin_info[key]["time"]
        if roi_number is not None:
            load_range=deepof.utils.get_behavior_frames_in_roi(None,bin_info[key],animals_in_roi)

        #load requested range from current soft counts
        current_sc = get_dt(soft_counts, key, load_range=load_range)

        # Get hard counts per video
        hard_counts = np.argmax(current_sc, axis=1)

        # Get transition counts per video
        transitions=get_transitions(hard_counts, n_states, index_sequence=load_range)

        # Exclude transitions accross gaps
         

        if silence_diagonal:
            np.fill_diagonal(transitions, 0)

        # Aggregate based on experimental condition if specified
        if aggregate:
            exp_cond=exp_conditions[key]
            transitions_dict[exp_cond] += transitions
        else:
            transitions_dict[key] = transitions
    # Reset warning
    deepof.utils.get_behavior_frames_in_roi._warning_issued = False

    # Normalize rows if specified
    if normalize:
        transitions_dict = {
            key: np.nan_to_num(value / value.sum(axis=1)[:, np.newaxis])
            for key, value in transitions_dict.items()
        } 

    return transitions_dict


def compute_steady_state(
    transition_matrices: dict, return_entropy: bool = False, n_iters: int = 100000
):
    """Compute the steady state of each transition matrix provided in a dictionary.

    Args:
        transition_matrices (dict): A dictionary of transition matrices, where the keys are the names of the experimental conditions, and the values are the transition matrices for each condition.
        return_entropy (bool): Whether to return the entropy of the steady state. If False, the steady states themselves are returned.
        n_iters (int): The number of iterations to use for the Markov chain.

    Returns:
        A dictionary of steady states, where the keys are the names of the experimental conditions, and the values are the steady states for each condition. If return_entropy is True, values correspond to the entropy of each steady state.

    """
    # Compute steady states by multiplying matrices by themselves n_iters times
    steady_states = {
        key: np.linalg.matrix_power(value, n_iters)
        for key, value in transition_matrices.items()
    }

    # Compute steady state probabilities per state
    steady_states = {
        key: np.nan_to_num(value.sum(axis=0) / value.sum())
        for key, value in steady_states.items()
    }

    # Compute entropy of the steady state distributions if required
    if return_entropy:
        steady_states = {
            key: stats.entropy(value) for key, value in steady_states.items()
        }

    return steady_states


def compute_UMAP(embeddings, cluster_assignments, random_state=0):  # pragma: no cover
    """Compute UMAP embeddings for visualization purposes."""
    
    # Check if clusters have collapsed
    assert np.unique(cluster_assignments).size > 1, "LDA could not be computed, as these soft_counts correspond to a collapsed model that only contains a single cluster!"
    
    lda = LinearDiscriminantAnalysis(
        n_components=np.min([embeddings.shape[1], len(set(cluster_assignments)) - 1]),
    )
    concat_embeddings = lda.fit_transform(embeddings, cluster_assignments)

    if random_state is None:
        n_jobs=-1
    else:
        n_jobs=1

    reducers = umap.UMAP(
        min_dist=0.99,
        n_components=2,
        random_state=random_state,
        n_jobs=n_jobs,
        transform_seed=random_state,
        init="random",
    )
    
    Z = reducers.fit_transform(concat_embeddings)

    return Z


def align_deepof_kinematics_with_unsupervised_labels(
    deepof_project: coordinates,
    kin_derivative: int = 1,
    center: str = "Center",
    align: str = "Spine_1",
    include_feature_derivatives: bool = False,
    include_distances: bool = True,
    include_angles: bool = True,
    include_areas: bool = True,
    animal_id: str = None,
    file_name: str = 'kinematics',
    return_path: bool = False,
):
    """Align kinematics with unsupervised labels.

    In order to annotate time chunks with as many relevant features as possible, this function aligns the kinematics
    of a deepof project (speed and acceleration of body parts, distances, and angles) with the hard cluster assignments
    obtained from the unsupervised pipeline.

    Args:
        deepof_project (coordinates): A deepof.Project object.
        kin_derivative (int): The order of the derivative to use for the kinematics. 1 = speed, 2 = acceleration, etc.
        center (str): Body part to center coordinates on. "Center" by default.
        align (str): Body part to rotationally align the body parts with. "Spine_1" by default.
        include_feature_derivatives (bool): Whether to compute speed on distances, angles, and areas, if they are included.
        include_distances (bool): Whether to include distances in the alignment.
        include_angles (bool): Whether to include angles in the alignment.
        include_areas (bool): Whether to include areas in the alignment.
        animal_id (str): The animal ID to use, in case of multi-animal projects.
        file_name (str): Name of table for saving 
        return_path (bool): if True, Return only the path to the processed table, if false, return the full table. 

    Returns:
        A dictionary of aligned kinematics, where the keys are the names of the experimental conditions, and the
        values are the aligned kinematics for each condition.

    """
    # Compute speeds and accelerations per bodypart
    table_keys=deepof_project.get_table_keys()
    kinematic_features={}

    for i, key in enumerate(table_keys):

        #load current quality table for later
        if any([include_distances, include_angles,include_areas]):
            quality=deepof_project.get_quality().filter_videos([key])
            #load table if not already loaded
            quality[key] = get_dt(quality,key)

        kin_features = pd.DataFrame()

        for der in range(kin_derivative + 1):

            if der == 0:
                cur_kin=pd.DataFrame()

            else:
            
                try:
                    cur_kin = deepof_project.get_coords_at_key(
                        key=key, scale=deepof_project._scales[key], quality=quality, center=center, align=align, speed=der
                    )
                except ValueError:

                    try:
                        cur_kin = deepof_project.get_coords_at_key(
                            key=key, scale=deepof_project._scales[key], quality=quality, center="Center", align="Spine_1", speed=der
                        )
                    except ValueError:
                        cur_kin = deepof_project.get_coords_at_key(
                            key=key, scale=deepof_project._scales[key], quality=quality, center="Center", align="Nose", speed=der
                        )


                # If specified, filter on specific animals
                if der != 0 and animal_id is not None:
                    cur_kin=deepof.utils.filter_animal_id_in_table(cur_kin,animal_id)


            if include_distances:
                if der == 0 or include_feature_derivatives:
                    cur_distances = deepof_project.get_distances_at_key(key=key, speed=der, quality=quality)

                    # If specified, filter on specific animals
                    if animal_id is not None:
                        cur_distances = deepof.utils.filter_animal_id_in_table(cur_distances,animal_id)

                    cur_kin = pd.concat([
                        cur_kin, 
                        cur_distances
                        ], axis=1)
                    

            if include_angles:
                if der == 0 or include_feature_derivatives:
                    cur_angles = deepof_project.get_angles_at_key(key=key, speed=der, quality=quality)

                    # If specified, filter on specific animals
                    if animal_id is not None:
                        cur_angles = deepof.utils.filter_animal_id_in_table(cur_angles,animal_id)

                    cur_kin = pd.concat([
                        cur_kin, 
                        cur_angles
                        ], axis=1)

            if include_areas:
                if der == 0 or include_feature_derivatives:
                    try:
                        cur_areas = deepof_project.get_areas_at_key(
                            key=key, speed=der, selected_id=animal_id, quality=quality 
                        )

                        cur_kin = pd.concat([
                            cur_kin, 
                            cur_areas
                        ], axis=1)

                    except ValueError:
                        warnings.warn(
                            "No areas found for animal ID {}. Skipping.".format(animal_id)
                        )

            # Add corresponding suffixes to most common moments
            if der == 0:
                suffix = "_raw"
            elif der == 1:
                suffix = "_speed"
            elif der == 2:
                suffix = "_acceleration"
            else:
                suffix = "_kinematics_{}".format(der)

            kin_features = pd.concat([kin_features, cur_kin.add_suffix(suffix)], axis=1)

        # save paths for modified tables
        table_path = os.path.join(deepof_project._project_path, deepof_project._project_name, 'Tables',key, key + '_' + file_name)
        kinematic_features[key] = save_dt(kin_features,table_path,return_path)

    # Return aligned kinematics
    return deepof.data.TableDict(
        kinematic_features, 
        typ="annotations",
        table_path=os.path.join(deepof_project._project_path, deepof_project._project_name, "Tables"), 
        )


def chunk_summary_statistics(chunked_dataset: np.ndarray, body_part_names: list):
    """Extract summary statistics from a chunked dataset using seglearn.

    Args:
        chunked_dataset (np.ndarray): Preprocessed training set (of shape chunks x time x features), where each entry corresponds to a time chunk of data.
        body_part_names (list): A list of the names of the body parts.

    Returns:
        A dataframe of kinematic features, of shape chunks by features.

    """
    # Extract time series features with ts-learn and seglearn
    extracted_features = FeatureRep(feature_functions.base_features()).fit_transform(
        chunked_dataset
    )

    # Convert to data frame and add feature names
    extracted_features = pd.DataFrame(extracted_features)
    columns = list(
        product(body_part_names, list(feature_functions.base_features().keys()))
    )
    extracted_features.columns = ["_".join(idx) for idx in columns]

    return extracted_features


def annotate_time_chunks(
    deepof_project: coordinates,
    soft_counts: table_dict,
    supervised_annotations: table_dict = None,
    window_size: int = None,
    window_step: int = 1,
    animal_id: str = None,
    samples: int = 10000,
    min_confidence: float = 0.0,
    kin_derivative: int = 1,
    include_distances: bool = True,
    include_angles: bool = True,
    include_areas: bool = True,
    aggregate: str = "mean",
):
    """Annotate time chunks produced after change-point detection using the unsupervised pipeline.

    Uses a set of summary statistics coming from kinematics, distances, angles, and supervised labels when provided.

    Args:
        deepof_project (coordinates): Project object.
        soft_counts (table_dict): matrix with soft cluster assignments produced by the unsupervised pipeline.
        supervised_annotations (table_dict): set of supervised annotations produced by the supervised pipeline withing deepof.
        window_size (int): Minimum size of the applied ruptures. If automatic_changepoints is False, specifies the size of the sliding window to pass through the data to generate training instances. None defaults to video frame-rate.
        window_step (int): Specifies the minimum jump for the rupture algorithms. If automatic_changepoints is False, specifies the step to take when sliding the aforementioned window. In this case, a value of 1 indicates a true sliding window, and a value equal to window_size splits the data into non-overlapping chunks.
        animal_id (str): The animal ID to use, in case of multi-animal projects.
        samples (int): Time chunks samples to take to reduce computational time. Defaults to the minimum between 10000 and the number of available chunks.
        min_confidence (float): minimum confidence in cluster assignments used for quality control filtering.
        kin_derivative (int): The order of the derivative to use for the kinematics. 1 = speed, 2 = acceleration, etc.
        include_distances (bool): Whether to include distances in the alignment. kin_derivative is taken into account.
        include_angles (bool): Whether to include angles in the alignment. kin_derivative is taken into account.
        include_areas (bool): Whether to include areas in the alignment. kin_derivative is taken into account.
        aggregate (str): aggregation mode. Can be either "mean" (computationally cheapest), just use the average per feature, or "seglearn" which runs a thorough feature extraction and selection pipeline on each time series.

    Returns:
        A dataframe of kinematic features, of shape chunks by features.

    """

    #name for intermediate saving 
    file_name='annot_time_chunks'

    # Extract (annotated) kinematic features
    comprehensive_features = align_deepof_kinematics_with_unsupervised_labels(
        deepof_project,
        kin_derivative=kin_derivative,
        include_distances=include_distances,
        include_angles=include_angles,
        include_areas=include_areas,
        animal_id=animal_id,
    )

    # Merge supervised labels if provided
    if supervised_annotations is not None:
        comprehensive_features = comprehensive_features.merge(
            supervised_annotations,
            save_as_paths=deepof_project._very_large_project, 
            file_name=file_name,
)

    first_key = list(comprehensive_features.keys())[0]
    feature_names = get_dt(comprehensive_features, first_key, only_metainfo=True)['columns']

    # Do some preprocessing and convert to numpy matrices 
    comprehensive_features = comprehensive_features.preprocess(
        coordinates=deepof_project,
        scale=False,
        test_videos=0,
        window_size=(
            window_size
            if window_size is not None
            else int(np.round(deepof_project._frame_rate))
        ),
        window_step=window_step,
        filter_low_variance=False,
        interpolate_normalized=False,
        save_as_paths=deepof_project._very_large_project,
        file_name=file_name,
    )[0][0]

    # Load sampled features and remove chunks with missing values
    # use up to 200% of requested samples to factor in data reduction by filtering downstream
    N_windows_tab = int(samples*2/len(comprehensive_features))
    sampled_features, bin_info=comprehensive_features.sample_windows_from_data(
        time_bin_info={}, 
        N_windows_tab=N_windows_tab, 
        no_nans=True
        )


    def sample_from_idcs(sampled_idcs_dict, idcs):

        # Sample from idcs_dict, keeping each animal's identity
        cumulative_idcs = 0
        subset_idcs_dict = {}
        for key in sampled_idcs_dict.keys():
            subset_idcs_dict[key] = sampled_idcs_dict[key][
                idcs[
                    (idcs >= cumulative_idcs)
                    & (idcs < cumulative_idcs + sampled_idcs_dict[key].shape[0])
                ]
                - cumulative_idcs
            ]
            cumulative_idcs += sampled_idcs_dict[key].shape[0]

        return subset_idcs_dict


    # Filter instances with less confidence than specified
    sampled_soft_counts, _=soft_counts.sample_windows_from_data(time_bin_info=bin_info)
    sampled_hard_counts=pd.Series(np.argmax(sampled_soft_counts, axis=1))

    qual_filter = (sampled_soft_counts.max(axis=1) > min_confidence)
    sampled_features = sampled_features[qual_filter]
    hard_counts = sampled_hard_counts[qual_filter].reset_index(drop=True)
    bin_info = sample_from_idcs(bin_info, np.where(qual_filter)[0])

    # Sample X and y matrices to increase computational efficiency
    if samples is not None:
        samples = np.minimum(samples, sampled_features.shape[0])

        random_idcs = np.random.choice(
            range(sampled_features.shape[0]), samples, replace=False
        )

        sampled_features = sampled_features[random_idcs]
        hard_counts = hard_counts[random_idcs]
        bin_info = sample_from_idcs(bin_info, random_idcs)

    # Aggregate summary statistics per chunk, by either taking the average or running seglearn
    if aggregate == "mean":
        sampled_features[sampled_features.sum(axis=2) == 0] = np.nan
        sampled_features = np.nanmean(sampled_features, axis=1)
        sampled_features = pd.DataFrame(
            sampled_features, columns=feature_names
        )

    elif aggregate == "seglearn":

        # Extract all relevant features for each cluster
        sampled_features = chunk_summary_statistics(
            sampled_features, feature_names
        )

    return sampled_features, hard_counts, bin_info


def chunk_cv_splitter(
    chunk_stats: pd.DataFrame,
    bin_info: dict,
    n_folds: int = None,
):
    """Split a dataset into training and testing sets, grouped by video.

    Given a matrix with extracted features per chunk, returns a list containing
    a set of cross-validation folds, grouped by experimental video. This makes
    sure that chunks coming from the same experiment will never be leaked between
    training and testing sets.

    Args:
        chunk_stats (pd.DataFrame): matrix with statistics per chunk, sorted by experiment.
        bin_info (dict): A dictionary containing start and end positions or indices of all sections for given embeddings
        n_folds (int): number of cross-validation folds to compute.

    Returns:
        list containing a training and testing set per CV fold.

    """
    # Extract number of experiments/folds
    n_experiments = len(bin_info)

    # Create a cross-validation loop, with one fold per video
    fold_lengths = np.array([len(value) for value in bin_info.values()])

    # Repeat experiment indices across chunks, to generate a valid splitter
    cv_indices = np.repeat(np.arange(n_experiments), fold_lengths)
    cv_splitter = GroupKFold(
        n_splits=(n_folds if n_folds is not None else n_experiments)
    ).split(chunk_stats, groups=cv_indices)

    return list(cv_splitter)


def train_supervised_cluster_detectors(
    chunk_stats: pd.DataFrame,
    hard_counts: np.ndarray,
    bin_info: dict,
    n_folds: int = None,
    verbose: int = 1,
):  # pragma: no cover
    """Train supervised models to detect clusters from kinematic features.

    Args:
        chunk_stats (pd.DataFrame): table with descriptive statistics for a series of sequences ('chunks').
        hard_counts (np.ndarray): cluster assignments for the corresponding 'chunk_stats' table.
        bin_info (dict): A dictionary containing start and end positions or indices of all sections for given embeddings
        n_folds (int): number of folds for cross validation. If None (default) leave-one-experiment-out CV is used.
        verbose (int): verbosity level. Must be an integer between 0 (nothing printed) and 3 (all is printed).

    Returns:
        full_cluster_clf (imblearn.pipeline.Pipeline): trained supervised model on the full dataset, mapping chunk stats to cluster assignments. Useful to run the SHAP explainability pipeline.
        cluster_gbm_performance (dict): cross-validated dictionary containing trained estimators and performance metrics.
        groups (list): cross-validation indices. Data from the same animal are never shared between train and test sets.

    """
    groups = chunk_cv_splitter(chunk_stats, bin_info, n_folds=n_folds)

    # Cross-validate GBM training across videos
    cluster_clf = Pipeline(
        [
            ("normalization", StandardScaler()),
            ("classifier", ResampledClassifier(
                estimator=CatBoostClassifier(verbose=(verbose > 2)),
                resampler=SimpleSMOTE(random_state=42),
            )),
        ]
    )

    if verbose:
        print("Training cross-validated models for performance estimation...")
    cluster_gbm_performance = cross_validate(
        cluster_clf,
        chunk_stats.values,
        hard_counts.values,
        scoring=[
            "roc_auc_ovo_weighted",
            "roc_auc_ovr_weighted",
        ],
        cv=groups,
        return_train_score=True,
        return_estimator=True,
        n_jobs=-1,
        verbose=(verbose > 1),
    )

    # Train full classifier for explainability testing
    full_cluster_clf = Pipeline(
        [
            ("normalization", StandardScaler()),
            ("classifier", ResampledClassifier(
                estimator=CatBoostClassifier(verbose=(verbose > 2)),
                resampler=SimpleSMOTE(random_state=42),
            )),
        ]
    )
    if verbose:
        print("Training on full dataset for feature importance estimation...")
    full_cluster_clf.fit(
        chunk_stats.values,
        hard_counts.values,
    )

    if verbose:
        print("Done!")
    return full_cluster_clf, cluster_gbm_performance, groups


@deepof.data_loading._suppress_warning(
    warn_messages=[
        "The default value of `n_init` will change from 10 to 'auto' in 1.4. Set the value of `n_init` explicitly to suppress the warning"
    ]
)
def explain_clusters(
    chunk_stats: pd.DataFrame,
    hard_counts: np.ndarray,
    full_cluster_clf: Pipeline,
    samples: int = 10000,
    n_jobs: int = -1,
):  # pragma: no cover
    """Compute SHAP feature importance for models mapping chunk_stats to cluster assignments.

    Args:
        chunk_stats (pd.DataFrame): matrix with statistics per chunk, sorted by experiment.
        hard_counts (np.ndarray): cluster assignments for the corresponding 'chunk_stats' table.
        full_cluster_clf (imblearn.pipeline.Pipeline): trained supervised model on the full dataset, mapping chunk stats to cluster assignments.
        samples (int): number of samples to draw from the original chunk_stats dataset.
        n_jobs (int): number of parallel jobs to run. If -1 (default), all CPUs are used.

    Returns:
        shap_values (list): shap_values per cluster.
        explainer (shap.explainers._kernel.Kernel): trained SHAP KernelExplainer.

    """
    # Pass the data through the scaler and oversampler before computing SHAP values
    scaler = full_cluster_clf.named_steps["normalization"]
    clfwrap = full_cluster_clf.named_steps["classifier"]

    X_scaled = scaler.transform(chunk_stats.values)

    resampler = getattr(clfwrap, "resampler_", None) or getattr(clfwrap, "resampler", None)
    if resampler is not None:
        X_scaled, _ = clone(resampler).fit_resample(X_scaled, hard_counts)

    processed_stats = pd.DataFrame(X_scaled, columns=chunk_stats.columns)

    n_clusters = len(np.unique(hard_counts))
    explainer = shap.KernelExplainer(
        clfwrap.predict_proba,  # this expects scaled input
        data=shap.kmeans(processed_stats, n_clusters),
        normalize=False,
    )
    if samples is not None and samples < chunk_stats.shape[0]:
        processed_stats = processed_stats.sample(samples)
    shap_values = explainer.shap_values(
        processed_stats, nsamples=samples, n_jobs=n_jobs
    )

    return shap_values, explainer, processed_stats

# @author lucasmiranda42 and NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

"""

Testing module for deepof.clustering

"""

import warnings
import re
import os
import random

import h5py

import networkx as nx
import deepof.clustering.dataset
import deepof.clustering.logging
import deepof.clustering.losses
import deepof.clustering.teacher_model
import deepof.clustering.training
from hypothesis import given, settings
from hypothesis import strategies as st
import pytest

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from types import SimpleNamespace
from typing import Optional

import deepof.clustering
import deepof.clustering.censNetConv_pt
import deepof.clustering.models_new
import deepof.clustering.model_utils_new
from tests.test_objects.test_objects import output_dir, patched


###################
# HELPER OBJECTS
###################


class TinyIndexedDataset(Dataset):
    def __init__(self, n=4, T=24, N=11, F_node=3, F_edge=1, return_angles=False):
        self.X = torch.randn(n, T, N, F_node)
        self.A = torch.randn(n, T, N, F_edge)
        self.x_shape = (T, N, F_node)
        self.a_shape = (T, N, F_edge)
        self.n_videos = n
        self.return_angles=return_angles
        # add angles to dataset
        if return_angles:
            self.angles=torch.randn(T, N, F_node)
            self.angles_shape=(T, N, F_node)


    def make_loader(
        self,
        batch_size: int = 512,
        shuffle: bool = True,
        num_workers: int = 0,
        drop_last: bool = False,
        iterable_for_h5: bool = True,
        pin_memory: bool = True,
        prefetch_factor: int = 0,
        persistent_workers: Optional[bool] = None,
        seed: Optional[int] = None,
        block_shuffle: bool = False,
        permute_within_block: bool = False,
        ddp_shard: bool = True,
    ) -> DataLoader:
        """Minimal loader compatible with extract_latents / fit_nodes_pca / build_prototypes."""
        if persistent_workers is None:
            persistent_workers = num_workers > 0

        gen = None
        if seed is not None:
            gen = torch.Generator()
            gen.manual_seed(int(seed))

        # In-memory dataset → no HDF5 iterable needed
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            generator=gen,
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        idx_t = torch.tensor(idx, dtype=torch.long)
        # Keep idx and vid equal here because validate_one_epoch_indexed currently
        # reads the 4th returned element as idx
        if self.return_angles:
            return self.X[idx], self.A[idx], self.angles[idx], idx_t, idx_t
        else:
            return self.X[idx], self.A[idx], idx_t, idx_t


class DummyWriter:
    def __init__(self):
        self.flushed = False
        self.closed = False

    def flush(self):
        self.flushed = True

    def close(self):
        self.closed = True

    def __getattr__(self, _):
        return lambda *args, **kwargs: None


def _tiny_setup(return_angles=False):
    ds = TinyIndexedDataset(return_angles=return_angles)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    N = ds.x_shape[1]
    names = [chr(65 + i) for i in range(N)]

    adjacency = np.zeros((N, N), dtype=np.float32)
    edge_columns = []
    for i in range(N - 1):
        edge_columns.append((names[i], names[i + 1]))
        adjacency[i, i + 1] = 1
        adjacency[i + 1, i] = 1
    edge_columns.append(("A", "C"))
    adjacency[0, 2] = 1
    adjacency[2, 0] = 1

    meta_info = {
        "node_columns": [(name, "x") for name in names],
        "edge_columns": edge_columns,
    }
    return loader, loader, adjacency, meta_info


###################
# VADE TESTS
###################


@settings(deadline=None, max_examples=3)
@given(model_name=st.sampled_from(["vade", "vqvae", "contrastive"]))
def test_embedding_model_fittingPT(model_name):
    """
    Tests that embedding_model_fittingPT:
    - correctly constructs configs, datasets, loaders, and writer
    - dispatches to the correct fit function based on model_name
    Does not actually run training (fit functions are mocked, separate tests are used for that)
    """
    out_path = output_dir("embedding_model_fittingPT_test")

    # Build minimal preprocessed_object that BatchDictDataset can consume
    # We'll mock BatchDictDataset to avoid actual HDF5 creation
    train_loader, val_loader, adjacency, meta_info = _tiny_setup()

    # Track which fit function was called and with what arguments
    fit_calls = {"vade": [], "vqvae": [], "contrastive": []}

    # Dummy return values (model_val, model_score, extra, log_summary)
    dummy_model = torch.nn.Linear(4, 4)
    dummy_return = (dummy_model, dummy_model, None, {"dummy": True})

    def fake_fit_vade(train_loader, val_loader, preprocessed_train, adjacency_matrix,
                        common_cfg, teacher_cfg, vade_cfg, writer, device):
        fit_calls["vade"].append({
            "train_loader": train_loader,
            "val_loader": val_loader,
            "adjacency_matrix": adjacency_matrix,
            "common_cfg": common_cfg,
            "teacher_cfg": teacher_cfg,
            "vade_cfg": vade_cfg,
            "writer": writer,
            "device": device,
        })
        return dummy_return

    def fake_fit_vqvae(train_loader, val_loader, preprocessed_train, adjacency_matrix,
                        common_cfg, teacher_cfg, writer, device, model=None, resume_state=None):
        fit_calls["vqvae"].append({
            "train_loader": train_loader,
            "val_loader": val_loader,
            "adjacency_matrix": adjacency_matrix,
            "common_cfg": common_cfg,
            "teacher_cfg": teacher_cfg,
            "writer": writer,
            "device": device,
        })
        return dummy_return

    def fake_fit_contrastive(train_loader, val_loader, preprocessed_train, adjacency_matrix,
                                meta_info, common_cfg, teacher_cfg, contrastive_cfg, writer, device, model, resume_state=None):
        fit_calls["contrastive"].append({
            "train_loader": train_loader,
            "val_loader": val_loader,
            "adjacency_matrix": adjacency_matrix,
            "meta_info": meta_info,
            "common_cfg": common_cfg,
            "teacher_cfg": teacher_cfg,
            "contrastive_cfg": contrastive_cfg,
            "writer": writer,
            "device": device,
            "model": model,
        })
        return dummy_return

    class FakeBatchDictDataset:
        """Minimal fake that returns our pre-built tiny loader."""
        _instance_count = 0

        def __init__(self, *args, **kwargs):
            FakeBatchDictDataset._instance_count += 1
            self._is_train = (FakeBatchDictDataset._instance_count % 2 == 1)
            self._loader = train_loader if self._is_train else val_loader
            # Copy attributes from underlying dataset
            self.x_shape = train_loader.dataset.x_shape
            self.a_shape = train_loader.dataset.a_shape

        def make_loader(self, **kwargs):
            return self._loader

        def memory_bytes(self):
            return 0

    FakeBatchDictDataset._instance_count = 0

    # Call the outer function, with the fit functions and the dataset faked
    with patched((deepof.clustering.training, "fit_VADE", fake_fit_vade),
                 (deepof.clustering.training, "fit_VQVAE", fake_fit_vqvae),
                 (deepof.clustering.training, "fit_contrastive", fake_fit_contrastive),
                 (deepof.clustering.dataset, "BatchDictDataset", FakeBatchDictDataset)):
        result = deepof.clustering.training.train_deepof_model(
            preprocessed_object=({}, {}),  # empty dicts, mocked anyway
            adjacency_matrix=adjacency,
            meta_info=meta_info,
            encoder_type="recurrent",
            batch_size=2,
            latent_dim=4,
            epochs=1,
            n_clusters=4,
            output_path=out_path,
            log_history=True,
            save_weights=False,
            model_name=model_name,
            use_turtle_teacher=False,
            num_workers=0,
            use_amp=False,
        )

    # Should return the dummy tuple
    assert result == dummy_return

    # Exactly one fit function should have been called
    assert len(fit_calls[model_name]) == 1
    for other_name in fit_calls:
        if other_name != model_name:
            assert len(fit_calls[other_name]) == 0

    # Verify the call received properly constructed objects
    call = fit_calls[model_name][0]

    # Loaders should be DataLoader instances
    assert isinstance(call["train_loader"], DataLoader)
    assert isinstance(call["val_loader"], DataLoader)

    # Adjacency should be passed through
    assert call["adjacency_matrix"] is adjacency

    # Common config should have expected attributes and values
    common_cfg = call["common_cfg"]
    assert hasattr(common_cfg, "model_name")
    assert hasattr(common_cfg, "latent_dim")
    assert hasattr(common_cfg, "n_components")
    assert hasattr(common_cfg, "epochs")
    assert hasattr(common_cfg, "encoder_type")
    assert hasattr(common_cfg, "save_weights")

    assert common_cfg.model_name == model_name
    assert common_cfg.latent_dim == 4
    assert common_cfg.n_components == 4
    assert common_cfg.epochs == 1
    assert common_cfg.encoder_type == "recurrent"
    assert common_cfg.save_weights == False

    # Teacher config should have expected attributes
    teacher_cfg = call["teacher_cfg"]
    assert hasattr(teacher_cfg, "use_turtle_teacher")
    assert hasattr(teacher_cfg, "lambda_distill")

    # Model-specific config checks
    if model_name == "vade":
        vade_cfg = call["vade_cfg"]
        assert hasattr(vade_cfg, "reg_cat_clusters")
        assert hasattr(vade_cfg, "freeze_gmm_epochs")
    elif model_name == "contrastive":
        contrastive_cfg = call["contrastive_cfg"]
        assert hasattr(contrastive_cfg, "temperature")
        assert hasattr(contrastive_cfg, "contrastive_similarity_function")
        assert call["meta_info"] is meta_info
    elif model_name == "vqvae":
        # no special VQVAE config
        pass

    # Writer should be a SummaryWriter (log_history=True)
    from torch.utils.tensorboard import SummaryWriter
    assert isinstance(call["writer"], SummaryWriter)

    # Clean up writer
    call["writer"].close()


@settings(deadline=None)
@given(
    use_teacher=st.booleans(),
    conf_weight=st.booleans(),
)
def test_compute_diagnostics_smoke(use_teacher, conf_weight):
    device = torch.device("cpu")
    train_loader, _, _, _ = _tiny_setup()
    n_components = 4

    class DummyDiagModel(torch.nn.Module):
        def __init__(self, n_components):
            super().__init__()
            self.n_components = n_components
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

    model = DummyDiagModel(n_components).to(device)
    model.train()  # check that training state gets restored afterwards

    def q_fn(model, x, a):
        # Sample-dependent but deterministic soft assignments [B, K]
        base = x.mean(dim=(1, 2, 3))  # [B]
        offsets = torch.linspace(-1.0, 1.0, model.n_components, device=x.device)
        logits = model.scale * base[:, None] * offsets[None, :]
        return F.softmax(logits, dim=-1)

    tau_star = None
    if use_teacher:
        tau_star = torch.softmax(
            torch.randn(len(train_loader.dataset), n_components, device=device), dim=-1
        )

    diag = deepof.clustering.logging.compute_diagnostics(
        model=model,
        dataloader=train_loader,
        q_fn=q_fn,
        device=device,
        n_components=n_components,
        tau_star=tau_star,
        distill_sharpen_T=0.5,
        distill_conf_weight=conf_weight,
        distill_conf_thresh=0.6,
        max_batches=2,
        extra_stats_fn=lambda m: {"diag/custom_stat": 123.0},
    )

    expected_keys = [
        "diag/q_mean_entropy",
        "diag/q_marginal_entropy",
        "diag/q_mean_max_prob",
        "diag/teacher_marginal_entropy",
        "diag/teacher_conf_mean",
        "diag/teacher_weight_mean",
        "diag/kl_marg_q_to_tau",
        "conf_norm",
        "bal_norm",
        "alignment_score",
        "diag/custom_stat",
    ]
    assert all(k in diag for k in expected_keys)

    # Generic outputs should always be finite and bounded
    assert np.isfinite(diag["diag/q_mean_entropy"])
    assert np.isfinite(diag["diag/q_marginal_entropy"])
    assert np.isfinite(diag["diag/q_mean_max_prob"])
    assert np.isfinite(diag["conf_norm"])
    assert np.isfinite(diag["bal_norm"])
    assert np.isfinite(diag["alignment_score"])

    assert 0.0 <= diag["diag/q_mean_max_prob"] <= 1.0
    assert 0.0 <= diag["conf_norm"] <= 1.0
    assert 0.0 <= diag["bal_norm"] <= 1.0
    assert 0.0 <= diag["alignment_score"] <= 1.0
    assert diag["diag/custom_stat"] == 123.0

    if use_teacher:
        assert np.isfinite(diag["diag/teacher_marginal_entropy"])
        assert np.isfinite(diag["diag/teacher_conf_mean"])
        assert np.isfinite(diag["diag/teacher_weight_mean"])
        assert np.isfinite(diag["diag/kl_marg_q_to_tau"])

        assert 0.0 <= diag["diag/teacher_conf_mean"] <= 1.0
        assert 0.0 <= diag["diag/teacher_weight_mean"] <= 1.0
        assert diag["diag/kl_marg_q_to_tau"] >= 0.0

        if not conf_weight:
            assert np.isclose(diag["diag/teacher_weight_mean"], 1.0)
    else:
        assert np.isnan(diag["diag/teacher_marginal_entropy"])
        assert np.isnan(diag["diag/teacher_conf_mean"])
        assert np.isnan(diag["diag/teacher_weight_mean"])
        assert np.isnan(diag["diag/kl_marg_q_to_tau"])

    # _compute_diagnostics should restore the original training state
    assert model.training


def test_compute_vade_specific_diagnostics():
    class DummyLatentSpace(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gmm_log_vars = torch.nn.Parameter(torch.tensor([-1.0, 0.5, 1.5]))
            self.prior = torch.tensor([0.2, 0.3, 0.5])

    class DummyVaDE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.latent_space = DummyLatentSpace()

    diag = deepof.clustering.logging.compute_vade_specific_diagnostics(DummyVaDE())

    assert "diag/gmm_logvar_min" in diag
    assert "diag/gmm_logvar_max" in diag
    assert "diag/prior_entropy" in diag

    assert np.isclose(diag["diag/gmm_logvar_min"], -1.0)
    assert np.isclose(diag["diag/gmm_logvar_max"], 1.5)
    assert np.isfinite(diag["diag/prior_entropy"])
    assert diag["diag/prior_entropy"] > 0.0

    # Models without latent_space should simply return {}
    assert deepof.clustering.logging.compute_vade_specific_diagnostics(
        torch.nn.Linear(2, 2)
    ) == {}
    

@settings(deadline=None)
@given(
    include_nodes_view=st.booleans(),
    include_edges_view=st.booleans(),
    include_angles_view=st.booleans(),
)  
def test_maybe_build_turtle_teacher(include_nodes_view,include_edges_view,include_angles_view):
    out_path = output_dir("test_maybe_build_turtle_teacher")
    #include_angles_view=False

    #train_loader, val_loader, adjacency, _ = _tiny_setup(return_angles=include_angles_view)
    ds = TinyIndexedDataset(return_angles=include_angles_view)
    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg()
    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg()
    vade_cfg = deepof.clustering.model_utils_new.VaDECfg()
    writer = DummyWriter()

    common_cfg.output_path = out_path
    common_cfg.epochs = 1
    common_cfg.save_weights = False
    common_cfg.latent_dim = 4
    common_cfg.n_components = 6
    common_cfg.diag_max_batches = 1
    common_cfg.encoder_type="recurrent"
    common_cfg.batch_size=4
    teacher_cfg.use_turtle_teacher=True
    teacher_cfg.teacher_outer_steps=10
    teacher_cfg.teacher_inner_steps=10
    teacher_cfg.pca_nodes_dim=4
    teacher_cfg.pca_angles_dim=4
    teacher_cfg.pca_edges_dim=4
    teacher_cfg.batch_size_nodes = 4
    teacher_cfg.batch_size_edges = 4
    teacher_cfg.batch_size_angles = 4
    teacher_cfg.teacher_batch_size=4
    teacher_cfg.include_latent_view = True
    teacher_cfg.include_nodes_view = include_nodes_view
    teacher_cfg.include_edges_view = include_edges_view
    teacher_cfg.include_angles_view = include_angles_view

    preprocessed_train={}
    preprocessed_train['vid_1']=(np.random.randn(4, 25, 33),np.random.randn(4, 25, 11),np.random.randn(4, 25, 18))

    teacher, tau_star, teacher_views = deepof.clustering.teacher_model.maybe_build_turtle_teacher(  
        teacher_cfg=teacher_cfg,  
        common_cfg=common_cfg,
        train_dataset = ds,  
        preprocessed_train = preprocessed_train,  
        data_path = out_path, 
        device = torch.device("cpu"),
        latent_view=torch.randn(4, 10),
    )
    # views are only calculated if selected
    assert (teacher_views['z'] is not None) == True 
    assert (teacher_views['pca_pos'] is not None) == include_nodes_view 
    assert (teacher_views['pca_spd'] is not None) == include_nodes_view
    assert (teacher_views['pca_edges'] is not None) == include_edges_view
    assert (teacher_views['pca_angles'] is not None) == include_angles_view
    # Tau has shape n_samples, n_components
    assert tau_star.shape == (4,6)
    # Turtle teacher is actualyl a Turtle teacher
    assert type(teacher)==deepof.clustering.teacher_model.TurtleTeacher


@settings(deadline=None)
@given(model_name=st.sampled_from(["vade", "vqvae", "contrastive"]))
def test_save_and_load_model(model_name):
    out_path = output_dir("save_load_model_test")

    device = torch.device("cpu")
    ckpt_path = os.path.join(out_path, f"model_{model_name}.pt")
    info_path = os.path.join(out_path, f"model_{model_name}_info.txt")

    # Model dimensions
    T, N, F_node = 24, 11, 3
    E, F_edge = 11, 1
    latent_dim = 4
    n_components = 4

    adjacency = np.eye(N, dtype=np.float32)
    x_shape = (T, N, F_node)
    a_shape = (T, E, F_edge)

    rebuild_spec = {
        "model_name": model_name,
        "x_shape": x_shape,
        "a_shape": a_shape,
        "adjacency_matrix": adjacency,
        "latent_dim": latent_dim,
        "n_components": n_components,
        "encoder_type": "recurrent",
        "use_gnn": True,
        "kmeans_loss": 1.0,
        "interaction_regularization": 0.0,
        "batch_size": 32,
    }
    if model_name=="contrastive":
        rebuild_spec["similarity_function"]="cosine"
        rebuild_spec["loss_function"]="nce"
        rebuild_spec["temperature"]=0.1
        rebuild_spec["beta"]=0.1
        rebuild_spec["tau"]=0.1
        rebuild_spec["window_len"]=16

    # Build the appropriate model
    if model_name == "vade":
        model = deepof.clustering.models_new.VaDEPT(
            input_shape=x_shape,
            edge_feature_shape=a_shape,
            adjacency_matrix=adjacency,
            latent_dim=latent_dim,
            n_components=n_components,
            encoder_type="recurrent",
            use_gnn=True,
            kmeans_loss=1.0,
            interaction_regularization=0.0,
        ).to(device)
        rebuild_spec = rebuild_spec

    elif model_name == "vqvae":
        model = deepof.clustering.models_new.VQVAEPT(
            input_shape=x_shape,
            edge_feature_shape=a_shape,
            adjacency_matrix=adjacency,
            latent_dim=latent_dim,
            n_components=n_components,
            encoder_type="recurrent",
            use_gnn=True,
            kmeans_loss=1.0,
            interaction_regularization=0.0,
        ).to(device)
        rebuild_spec = rebuild_spec

    elif model_name == "contrastive":
        model = deepof.clustering.models_new.ContrastivePT(
            input_shape=x_shape,
            edge_feature_shape=a_shape,
            adjacency_matrix=adjacency,
            latent_dim=latent_dim,
            encoder_type="recurrent",
            use_gnn=True,
            similarity_function="cosine",
            loss_function="nce",
            temperature=0.1,
            beta=0.1,
            tau=0.1,
            window_len=16,
        ).to(device)
        rebuild_spec = rebuild_spec

    # Materialize lazy layers by running a forward pass
    model.eval()
    x_dummy = torch.randn(1, T, N, F_node, device=device)
    a_dummy = torch.randn(1, T, E, F_edge, device=device)
    with torch.no_grad():
        _ = model(x_dummy, a_dummy)

    # Collect original parameters
    original_params = {name: p.clone() for name, p in model.named_parameters()}

    # Minimal configs
    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg()
    common_cfg.latent_dim = latent_dim
    common_cfg.n_components = n_components
    common_cfg.encoder_type = "recurrent"

    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg()

    log_summary = {
        "final_epoch": 10,
        "best_val_loss": 0.123,
    }

    # Save the model
    deepof.clustering.model_utils_new.save_model_info(
        ckpt_path,
        stage="best_val",
        epoch=10,
        train_steps=1000,
        val_total=0.123,
        score_value=0.85,
        common_cfg=common_cfg,
        teacher_cfg=teacher_cfg,
        model=model,
        log_summary=log_summary,
        rebuild_spec=rebuild_spec,
        save_weights=True,
    )

    # Checkpoint and info files should exist
    assert os.path.isfile(ckpt_path), f"Checkpoint file not created: {ckpt_path}"
    assert os.path.isfile(info_path), f"Info file not created: {info_path}"

    # Load the model using load_model_from_ckpt
    loaded_model1, loaded_log_summary, loaded_spec, load_report = \
        deepof.clustering.model_utils_new.load_model_from_ckpt(ckpt_path, device=device, strict=True)
    
    # alternative loading path using train_deepof_model
    loaded_model2, _ , _, loaded_log_summary2 = \
        deepof.clustering.training.train_deepof_model(
            pretrained=ckpt_path, device=device,
        )

    # Verify load report has no missing/unexpected keys
    assert len(load_report["missing"]) == 0, f"Missing keys: {load_report['missing']}"
    assert len(load_report["unexpected"]) == 0, f"Unexpected keys: {load_report['unexpected']}"

    # Verify log_summary was preserved
    assert loaded_log_summary["final_epoch"] == 10
    assert loaded_log_summary["best_val_loss"] == 0.123
    assert loaded_log_summary==loaded_log_summary2   

    # Verify rebuild_spec was preserved
    assert loaded_spec["model_name"] == model_name
    assert loaded_spec["latent_dim"] == latent_dim



    # Verify that all parameters match for both loading methods
    for loaded_model in [loaded_model1, loaded_model2]:
        
        # Verify model type matches
        if model_name == "vade":
            assert isinstance(loaded_model, deepof.clustering.models_new.VaDEPT)
        elif model_name == "vqvae":
            assert isinstance(loaded_model, deepof.clustering.models_new.VQVAEPT)
        elif model_name == "contrastive":
            assert isinstance(loaded_model, deepof.clustering.models_new.ContrastivePT)
            assert loaded_model.window_size == 16

        assert loaded_model.train_batch_size == 32
        loaded_params = dict(loaded_model.named_parameters())

        assert set(original_params.keys()) == set(loaded_params.keys()), \
            f"Parameter name mismatch.\nOriginal: {set(original_params.keys())}\nLoaded: {set(loaded_params.keys())}"

        for name in original_params:
            orig_p = original_params[name]
            load_p = loaded_params[name]
            assert orig_p.shape == load_p.shape, \
                f"Shape mismatch for {name}: {orig_p.shape} vs {load_p.shape}"
            assert torch.allclose(orig_p, load_p, atol=1e-6), \
                f"Value mismatch for {name}: max diff = {(orig_p - load_p).abs().max().item()}"

        # Verify forward pass produces identical output
        loaded_model.eval()
        with torch.no_grad():
            out_original = model(x_dummy, a_dummy)
            out_loaded = loaded_model(x_dummy, a_dummy)

        # Handle different return types
        if isinstance(out_original, tuple):
            for i, (o1, o2) in enumerate(zip(out_original, out_loaded)):
                if torch.is_tensor(o1) and torch.is_tensor(o2):
                    assert torch.allclose(o1, o2, atol=1e-5), \
                        f"Output {i} mismatch: max diff = {(o1 - o2).abs().max().item()}"
        elif torch.is_tensor(out_original):
            assert torch.allclose(out_original, out_loaded, atol=1e-5), \
                f"Output mismatch: max diff = {(out_original - out_loaded).abs().max().item()}"

    # Verify info file contents
    with open(info_path, "r", encoding="utf-8") as f:
        info_text = f.read()

    assert "stage: best_val" in info_text
    assert "epoch: 10" in info_text
    assert "ckpt_contains: bundle" in info_text



@settings(deadline=None)
@given(use_teacher=st.booleans(), encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]))
def test_fit_vade_smoke(use_teacher,encoder_type):
    out_path = output_dir("fit_contrastive_smoke")

    train_loader, val_loader, adjacency, _ = _tiny_setup()
    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg()
    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg()
    vade_cfg = deepof.clustering.model_utils_new.VaDECfg()
    writer = DummyWriter()

    common_cfg.output_path = out_path
    common_cfg.epochs = 10
    common_cfg.save_weights = True
    common_cfg.latent_dim = 4
    common_cfg.n_components = 4
    common_cfg.diag_max_batches = 1
    common_cfg.encoder_type=encoder_type
    teacher_cfg.use_turtle_teacher=use_teacher
    teacher_cfg.teacher_outer_steps=10
    teacher_cfg.teacher_inner_steps=10
    teacher_cfg.pca_nodes_dim=4
    teacher_cfg.teacher_batch_size=2
    teacher_cfg.teacher_refresh_every=5
    teacher_cfg.reinit_gmm_on_refresh=True
    vade_cfg.freeze_gmm_epochs = 4
    vade_cfg.freeze_decoder_epochs = 2
    
    seen_apply_distill = []

    orig_step = deepof.clustering.training.step_vade

    def wrapped_step_vade(model, batch, ctx):
        seen_apply_distill.append(bool(getattr(ctx.criterion, "lambda_scheduler", False)))
        return orig_step(model, batch, ctx)

    with patched((deepof.clustering.training, "step_vade", wrapped_step_vade)):
        model_val, model_score, _, _ = deepof.clustering.training.fit_VADE(
            train_loader=train_loader,
            val_loader=val_loader,
            preprocessed_train={},
            adjacency_matrix=adjacency,
            common_cfg=common_cfg,
            teacher_cfg=teacher_cfg,
            vade_cfg=vade_cfg,
            writer=writer,
            device=torch.device("cpu"),
        )

    assert isinstance(model_val, deepof.clustering.models_new.VaDEPT)
    assert isinstance(model_score, deepof.clustering.models_new.VaDEPT)
    assert writer.flushed and writer.closed
    assert seen_apply_distill
    assert False in seen_apply_distill
    # no teacher in pretraining
    if use_teacher:
        assert np.sum(seen_apply_distill)/len(seen_apply_distill) == 4/6
    else:
        assert not any(seen_apply_distill)
    assert (True in seen_apply_distill) == use_teacher


@settings(deadline=None)
@given(
    use_gnn=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    mode=st.sampled_from(["main","pretrain"]),
    latent_dim=st.sampled_from([4,8]),
    n_components=st.sampled_from([4,8]),
)
def test_vade_backward_step(use_gnn,encoder_type,mode,latent_dim,n_components):
    device = torch.device("cpu")

    B, T, N, F_node = 2, 24, 11, 3
    E, F_edge = 11, 1

    adjacency = np.eye(N, dtype=np.float32)

    model = deepof.clustering.models_new.VaDEPT(
        input_shape=(T, N, F_node),
        edge_feature_shape=(T, E, F_edge),
        adjacency_matrix=adjacency,
        latent_dim=latent_dim,
        n_components=n_components,
        encoder_type=encoder_type,
        use_gnn=use_gnn,
        interaction_regularization=0.0,
        kmeans_loss=1.0,
    ).to(device, non_blocking=True)
    step_fn = deepof.clustering.training.step_vade

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg(
        latent_dim = latent_dim,
        n_components = n_components,
        kmeans_loss=1.0,
    )
    vade_cfg = deepof.clustering.model_utils_new.VaDECfg(
        reg_cat_clusters=1.0,
        tf_cluster_weight=1.0,
        nonempty_weight=1.0,
        temporal_cohesion_weight=1.0,
        reg_scatter_weight=1.0,
        repel_weight=1.0,
        kmeans_loss_pretrain = 1.0,
        repel_weight_pretrain = 0.5,
        repel_length_scale_pretrain = 0.5,
        nonempty_weight_pretrain = 2e-2,
        nonempty_p_pretrain = 2.0,
        nonempty_floor_percent_pretrain = 0.05,
    )
    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
    )

    criterion = deepof.clustering.losses.VadeLoss(
        common_cfg=common_cfg,
        vade_cfg=vade_cfg,
        teacher_cfg=teacher_cfg,
    ).to(device)
    criterion.set_mode(mode)

    x = torch.randn(B, T, N, F_node, device=device)
    a = torch.randn(B, T, E, F_edge, device=device)
    idx = torch.arange(B, device=device)

    result = step_fn(model, (x, a, idx), SimpleNamespace(criterion=criterion, apply_distill=False))

    optimizer.zero_grad()
    result.loss.backward()
    optimizer.step()

    assert torch.isfinite(result.loss)
    losses = ['total_loss','reconstruct_loss','kl_div', 'cat_clust_loss', 'kmeans_loss', 'activity_l1', 'distill_loss','tf_clust_loss', 'nonempty_loss', 'temporal_loss', 'scatter_loss','repel_loss']
    main_train_losses=['cat_clust_loss', 'distill_loss','tf_clust_loss', 'temporal_loss', 'scatter_loss']
    # Check if all partial losses are present
    assert all(loss in result.logs for loss in losses)
    # losses summed up need to be equal to total loss
    assert np.isclose(
        result.logs["total_loss"],
        sum(v for k, v in result.logs.items() if k != "total_loss"),
        atol=1e-5,
        rtol=1e-5,
    )
    # Make sure some losses do not trigger in pretrain mode
    if mode=="pretrain":
        assert np.isclose(0.0,np.sum(np.abs([v for k, v in result.logs.items() if k in main_train_losses])))


@settings(deadline=None)
@given(
    use_gnn=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    latent_dim=st.sampled_from([4, 8]),
    n_components=st.sampled_from([4, 8]),
)
def test_vade_backward_step_with_teacher(use_gnn, encoder_type, latent_dim, n_components):
    device = torch.device("cpu")

    B, T, N, F_node = 2, 24, 11, 3
    E, F_edge = 11, 1
    adjacency = np.eye(N, dtype=np.float32)

    model = deepof.clustering.models_new.VaDEPT(
        input_shape=(T, N, F_node),
        edge_feature_shape=(T, E, F_edge),
        adjacency_matrix=adjacency,
        latent_dim=latent_dim,
        n_components=n_components,
        encoder_type=encoder_type,
        use_gnn=use_gnn,
        interaction_regularization=0.0,
        kmeans_loss=1.0,
    ).to(device, non_blocking=True)
    step_fn = deepof.clustering.training.step_vade

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg(
        latent_dim=latent_dim,
        n_components=n_components,
        kmeans_loss=1.0,
    )
    vade_cfg = deepof.clustering.model_utils_new.VaDECfg(
        tf_cluster_weight=1.0,
        reg_cat_clusters=1.0,
        nonempty_weight=1.0,
        temporal_cohesion_weight=1.0,
        reg_scatter_weight=1.0,
        repel_weight=1.0,
    )
    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        lambda_distill=1.0,
        distill_sharpen_T=0.5,
        distill_conf_weight=False,
        distill_conf_thresh=0.6,
    )

    criterion = deepof.clustering.losses.VadeLoss(
        common_cfg=common_cfg,
        vade_cfg=vade_cfg,
        teacher_cfg=teacher_cfg,
    ).to(device)
    criterion.set_mode("main")

    # Fake teacher assignments [N_dataset, K]
    tau_star = torch.softmax(torch.randn(B, n_components, device=device), dim=-1)
    criterion.set_teacher(tau_star=tau_star, lambda_distill=1.0)

    x = torch.randn(B, T, N, F_node, device=device)
    a = torch.randn(B, T, E, F_edge, device=device)
    idx = torch.arange(B, device=device)

    result = step_fn(
        model,
        (x, a, idx),
        SimpleNamespace(criterion=criterion, apply_distill=True),
    )

    optimizer.zero_grad()
    result.loss.backward()
    optimizer.step()
    
    # Check that teacher loss was generated
    assert torch.isfinite(result.loss)
    assert "distill_loss" in result.logs
    assert np.isfinite(result.logs["distill_loss"])
    assert result.logs["distill_loss"] > 0.0


###################
# VQVAE TESTS
###################


@settings(deadline=None)
@given(use_teacher=st.booleans(), encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]))
def test_fit_vqvae_smoke(use_teacher, encoder_type):
    out_path = output_dir("fit_contrastive_smoke")

    train_loader, val_loader, adjacency, _ = _tiny_setup()
    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg()
    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg()
    writer = DummyWriter()

    n_epochs=10
    common_cfg.output_path = out_path
    common_cfg.epochs = n_epochs
    common_cfg.save_weights = True
    common_cfg.latent_dim = 4
    common_cfg.n_components = 4
    common_cfg.diag_max_batches = 1
    common_cfg.encoder_type = encoder_type


    seen_apply_distill = []

    orig_step = deepof.clustering.training.step_vqvae_distill
    orig_teacher = deepof.clustering.teacher_model.maybe_build_turtle_teacher

    def wrapped_step_vqvae(model, batch, ctx):
        seen_apply_distill.append(bool(getattr(ctx, "apply_distill", False)))
        return orig_step(model, batch, ctx)

    def fake_teacher(**kwargs):
        if not use_teacher:
            return None, None, None
        n = kwargs["train_dataset"].n_videos
        k = kwargs["common_cfg"].n_components
        tau_star = torch.softmax(torch.randn(n, k), dim=-1)
        return object(), tau_star, None

    with patched((deepof.clustering.training, "step_vqvae_distill", wrapped_step_vqvae),
                 (deepof.clustering.teacher_model, "maybe_build_turtle_teacher", fake_teacher)):
        model_val, model_score, _, logs = deepof.clustering.training.fit_VQVAE(
            train_loader=train_loader,
            val_loader=val_loader,
            preprocessed_train={},
            adjacency_matrix=adjacency,
            common_cfg=common_cfg,
            teacher_cfg=teacher_cfg,
            writer=writer,
            device=torch.device("cpu"),
        )

    assert isinstance(model_val, deepof.clustering.models_new.VQVAEPT)
    assert isinstance(model_score, deepof.clustering.models_new.VQVAEPT)
    assert writer.flushed and writer.closed
    assert seen_apply_distill
    assert False in seen_apply_distill
    assert (True in seen_apply_distill) == use_teacher
    if use_teacher:
        assert len(logs["train"]['total_loss']) == n_epochs



@settings(deadline=None)
@given(
    use_gnn=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    latent_dim=st.sampled_from([4, 8]),
    n_components=st.sampled_from([4, 8]),
)
def test_vqvae_backward_step(use_gnn, encoder_type, latent_dim, n_components):
    device = torch.device("cpu")

    B, T, N, F_node = 4, 24, 11, 3
    E, F_edge = 11, 1

    adjacency = np.eye(N, dtype=np.float32)

    model = deepof.clustering.models_new.VQVAEPT(
        input_shape=(T, N, F_node),
        edge_feature_shape=(T, E, F_edge),
        adjacency_matrix=adjacency,
        latent_dim=latent_dim,
        n_components=n_components,
        encoder_type=encoder_type,
        use_gnn=use_gnn,
        interaction_regularization=0.0,
        kmeans_loss=1.0,
    ).to(device, non_blocking=True)

    step_fn = deepof.clustering.training.step_vqvae_distill
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(B, T, N, F_node, device=device)
    a = torch.randn(B, T, E, F_edge, device=device)
    idx = torch.arange(B, device=device)

    result = step_fn(
        model,
        (x, a, idx),
        SimpleNamespace(apply_distill=False),
    )

    optimizer.zero_grad()
    result.loss.backward()
    optimizer.step()

    assert torch.isfinite(result.loss)

    losses = [
        "total_loss",
        "enc_rec_loss",
        "reconstruct_loss",
        "vq_loss",
        "kmeans_loss",
        "number_of_populated_clusters",
        "distill_loss",
    ]
    assert all(loss in result.logs for loss in losses)

    assert np.isfinite(result.logs["total_loss"])
    assert np.isfinite(result.logs["enc_rec_loss"])
    assert np.isfinite(result.logs["reconstruct_loss"])
    assert np.isfinite(result.logs["vq_loss"])
    assert np.isfinite(result.logs["kmeans_loss"])
    assert np.isfinite(result.logs["number_of_populated_clusters"])
    assert np.isfinite(result.logs["distill_loss"])

    # Distillation is disabled in this test
    assert np.isclose(result.logs["distill_loss"], 0.0, atol=1e-8)

    # Logged total should equal the sum of its components
    total_expected = (
        result.logs["enc_rec_loss"]
        + result.logs["reconstruct_loss"]
        + result.logs["vq_loss"]
        + result.logs["kmeans_loss"]
        + result.logs["distill_loss"]
    )
    assert np.isclose(result.logs["total_loss"], total_expected, atol=1e-5, rtol=1e-5)

    # Populated code count should be valid
    assert 1 <= result.logs["number_of_populated_clusters"] <= n_components


@settings(deadline=None)
@given(
    use_gnn=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    latent_dim=st.sampled_from([4, 8]),
    n_components=st.sampled_from([4, 8]),
    wm_mode=st.sampled_from(["linear", "sigmoid", "tf_sigmoid"]),
)
def test_vqvae_backward_step_with_distillation(
    use_gnn,
    encoder_type,
    latent_dim,
    n_components,
    wm_mode,
):
    device = torch.device("cpu")

    B, T, N, F_node = 4, 24, 11, 3
    E, F_edge = 11, 1

    adjacency = np.eye(N, dtype=np.float32)

    model = deepof.clustering.models_new.VQVAEPT(
        input_shape=(T, N, F_node),
        edge_feature_shape=(T, E, F_edge),
        adjacency_matrix=adjacency,
        latent_dim=latent_dim,
        n_components=n_components,
        encoder_type=encoder_type,
        use_gnn=use_gnn,
        interaction_regularization=0.0,
        kmeans_loss=1.0,
    ).to(device, non_blocking=True)

    step_fn = deepof.clustering.training.step_vqvae_distill
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    distill_head = deepof.clustering.teacher_model.DiscriminativeHead(
        latent_dim=latent_dim,
        n_components=n_components,
    ).to(device)

    lambda_scheduler = deepof.clustering.losses.Dynamic_weight_manager(
        n_batches_per_epoch=1,
        mode=wm_mode,
        warmup_epochs=0,
        max_weight=1.0,
        at_max_epochs=0,
        cooldown_epochs=0,
        end_weight=1.0,
    )
    lambda_scheduler.step()  # ensure positive weight

    x = torch.randn(B, T, N, F_node, device=device)
    a = torch.randn(B, T, E, F_edge, device=device)
    idx = torch.arange(B, device=device)

    # Fake teacher assignments indexed by idx
    tau_star = torch.softmax(torch.randn(B, n_components, device=device), dim=-1)

    result = step_fn(
        model,
        (x, a, idx),
        SimpleNamespace(
            apply_distill=True,
            tau_star=tau_star,
            distill_head=distill_head,
            lambda_scheduler=lambda_scheduler,
            distill_sharpen_T=0.5,
            distill_conf_weight=False,   # keeps the test robust
            distill_conf_thresh=0.6,
        ),
    )

    optimizer.zero_grad()
    result.loss.backward()
    optimizer.step()

    assert torch.isfinite(result.loss)

    losses = [
        "total_loss",
        "enc_rec_loss",
        "reconstruct_loss",
        "vq_loss",
        "kmeans_loss",
        "number_of_populated_clusters",
        "distill_loss",
    ]
    assert all(loss in result.logs for loss in losses)

    assert np.isfinite(result.logs["total_loss"])
    assert np.isfinite(result.logs["enc_rec_loss"])
    assert np.isfinite(result.logs["reconstruct_loss"])
    assert np.isfinite(result.logs["vq_loss"])
    assert np.isfinite(result.logs["kmeans_loss"])
    assert np.isfinite(result.logs["number_of_populated_clusters"])
    assert np.isfinite(result.logs["distill_loss"])

    # Distillation should be active and contribute positively
    assert result.logs["distill_loss"] > 0.0

    # Logged total should equal the sum of its components
    total_expected = (
        result.logs["enc_rec_loss"]
        + result.logs["reconstruct_loss"]
        + result.logs["vq_loss"]
        + result.logs["kmeans_loss"]
        + result.logs["distill_loss"]
    )
    assert np.isclose(result.logs["total_loss"], total_expected, atol=1e-5, rtol=1e-5)

    # Populated code count should be valid
    assert 1 <= result.logs["number_of_populated_clusters"] <= n_components


def test_vq_losses_train_encoder_and_codebook():
    # The commitment loss reaches the encoder (its weight changes the gradient); the warm-up trains the bypass path only
    torch.manual_seed(0)
    model = deepof.clustering.models_new.VQVAEPT(
        input_shape=(24, 11, 3), edge_feature_shape=(24, 11, 1), adjacency_matrix=np.eye(11, dtype=np.float32),
        latent_dim=4, n_components=4, encoder_type="recurrent",
    )
    x, a, idx = torch.randn(8, 24, 11, 3), torch.randn(8, 24, 11, 1), torch.arange(8)
    grads = []
    for beta, warmup in ((0.25, False), (100.0, False), (0.25, True)):
        model.zero_grad()
        model.vq_layer.beta = beta
        deepof.clustering.training.step_vqvae_distill(
            model, (x, a, idx), SimpleNamespace(apply_distill=False, vq_warmup=warmup)).loss.backward()
        grads.append((model.encoder.head[-1].weight.grad.clone(), model.vq_layer.codebook.grad.clone()))
    assert not torch.allclose(grads[0][0], grads[1][0])
    assert grads[0][1].abs().sum() > 0 and grads[2][1].abs().sum() == 0


def test_vq_soft_counts_and_codebook_init():
    # Soft counts are a softmax over the scaled distances; the k-means init puts the codes on the data clusters
    vq = deepof.clustering.models_new.VectorQuantizerPT(n_components=3, embedding_dim=2, beta=0.25)
    centres = torch.tensor([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    z = centres.repeat_interleave(20, dim=0) + 0.1 * torch.randn(60, 2)
    centroids, assignments = deepof.clustering.training._kmeans(z, 3, spherical=False)
    vq.init_from_centroids(centroids, 0.01)
    vq.eval()
    _, soft_counts = vq(z, return_losses=False)
    assert torch.allclose(soft_counts.sum(1), torch.ones(60))
    assert (soft_counts.argmax(1) == assignments).all() and soft_counts.max(1).values.min() > 0.99


def test_decoder_log_prob_ignores_zero_frames():
    decoder = deepof.clustering.models_new.ProbabilisticDecoderPT(hidden_dim=4, data_dim=6)
    x = torch.randn(2, 5, 6)
    x[:, 0] = 0.0  # padding frame
    log_prob = decoder(torch.randn(2, 5, 4), ~torch.all(x == 0.0, dim=-1)).log_prob(x)
    assert torch.isfinite(log_prob).all() and (log_prob[:, 0] == 0).all()


def test_vq_ema_codebook_and_restarts():
    # EMA: a code becomes the running centroid of its windows and gets no gradient; a code whose usage share falls
    # below restart_below is moved to an encoder output of the batch
    torch.manual_seed(0)
    vq = deepof.clustering.models_new.VectorQuantizerPT(n_components=2, embedding_dim=2, beta=0.25, ema_decay=0.5)
    vq.init_from_centroids(torch.tensor([[0.0, 0.0], [9.0, 9.0]]), 0.01, usage=torch.tensor([1.0, 0.0]))
    z = (torch.tensor([[1.0, 1.0]]) + 0.1 * torch.randn(64, 2)).requires_grad_()
    for _ in range(30):
        _, _, losses = vq(z)
    losses["vq_loss"].backward()
    assert torch.allclose(vq.codebook[:, 0], z.detach().mean(0), atol=1e-4) and vq.codebook.grad is None
    assert torch.equal(vq.codebook[:, 1], torch.tensor([9.0, 9.0]))  # unused: keeps its position
    vq.restart_below = 0.1
    vq(z)
    assert vq.n_restarts == 1 and (vq.codebook[:, 1] - z.detach().mean(0)).norm() < 1.0


def test_vade_log_var_bound_keeps_gradient():
    # The posterior log-variance is bounded smoothly: far below the bound it still gets a gradient
    ls = deepof.clustering.models_new.GaussianMixtureLatentPT(input_dim=4, n_components=3, latent_dim=2, kmeans=0.0)
    with torch.no_grad():
        ls.encoder_log_var.bias.fill_(-30.0)
    _, z_log_var = ls._encode(torch.randn(5, 4))
    z_log_var.sum().backward()
    assert z_log_var.min() > -8.0 and (ls.encoder_log_var.bias.grad.abs() > 0).all()


###################
# CONTRASTIVE TESTS
###################


@settings(deadline=None)
@given(
    use_teacher=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    contrastive_window=st.sampled_from([12, 20]),
)
def test_fit_contrastive_smoke(use_teacher, encoder_type, contrastive_window):
    out_path = output_dir("fit_contrastive_smoke")

    train_loader, val_loader, adjacency, meta_info = _tiny_setup()
    common_cfg = deepof.clustering.model_utils_new.CommonFitCfg()
    teacher_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        use_turtle_teacher=use_teacher, teacher_mode="turtle",
    )
    contrastive_cfg = deepof.clustering.model_utils_new.ContrastiveCfg()
    writer = DummyWriter()

    n_epochs=10
    common_cfg.output_path = out_path
    common_cfg.epochs = n_epochs
    common_cfg.save_weights = True
    common_cfg.latent_dim = 4
    common_cfg.n_components = 4
    common_cfg.diag_max_batches = 1
    common_cfg.encoder_type = encoder_type
    contrastive_cfg.contrastive_window = contrastive_window

    seen_apply_distill = []

    orig_step = deepof.clustering.training.step_contrastive_distill
    orig_teacher = deepof.clustering.teacher_model.maybe_build_turtle_teacher

    def wrapped_step_contrastive(model, batch, ctx):
        seen_apply_distill.append(bool(getattr(ctx, "apply_distill", False)))
        return orig_step(model, batch, ctx)

    def fake_teacher(**kwargs):
        if not use_teacher:
            return None, None, None
        n = kwargs["train_dataset"].n_videos
        k = kwargs["common_cfg"].n_components
        tau_star = torch.softmax(torch.randn(n, k), dim=-1)
        return object(), tau_star, None

    with patched((deepof.clustering.training, "step_contrastive_distill", wrapped_step_contrastive),
                 (deepof.clustering.teacher_model, "maybe_build_turtle_teacher", fake_teacher)):
        model_val, model_score, _, logs = deepof.clustering.training.fit_contrastive(
            train_loader=train_loader,
            val_loader=val_loader,
            preprocessed_train={},
            adjacency_matrix=adjacency,
            meta_info=meta_info,
            common_cfg=common_cfg,
            teacher_cfg=teacher_cfg,
            contrastive_cfg=contrastive_cfg,
            writer=writer,
            device=torch.device("cpu"),
        )

    assert isinstance(model_val, deepof.clustering.models_new.ContrastivePT)
    assert isinstance(model_score, deepof.clustering.models_new.ContrastivePT)
    assert model_val.window_size == contrastive_window
    assert writer.flushed and writer.closed
    assert seen_apply_distill
    assert False in seen_apply_distill
    assert (True in seen_apply_distill) == use_teacher
    if use_teacher:
        assert len(logs["train"]['total_loss']) == n_epochs



@pytest.mark.parametrize("model_name", ["contrastive", "vqvae"])
def test_continue_training(model_name, monkeypatch):
    # An interrupted and resumed training ends exactly like an uninterrupted one; "distill" takes the architecture from
    # the checkpoint
    training = deepof.clustering.training
    utils = deepof.clustering.model_utils_new
    out_path = output_dir("continue_training_test")
    step_name = "step_contrastive_distill" if model_name == "contrastive" else "step_vqvae_distill"
    orig_step = getattr(training, step_name)

    def fit(run, stop_at=None, model=None, resume_state=None, cfgs=None):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        train_loader, val_loader, adjacency, meta_info = _tiny_setup()  # random data
        common_cfg, teacher_cfg, contrastive_cfg = cfgs or (
            utils.CommonFitCfg(model_name=model_name, encoder_type="TCN", output_path=out_path, run=run, epochs=4,
                               latent_dim=4, n_components=4, diag_max_batches=1),
            utils.TurtleTeacherCfg(pca_edges_dim=2), utils.ContrastiveCfg(contrastive_window=12),
        )

        def step(model_, batch, ctx):
            if ctx.epoch == stop_at:
                raise KeyboardInterrupt
            return orig_step(model_, batch, ctx)
        monkeypatch.setattr(training, step_name, step)
        if model_name == "contrastive":
            return training.fit_contrastive(train_loader, val_loader, {}, adjacency, meta_info, common_cfg, teacher_cfg,
                                            contrastive_cfg, DummyWriter(), model=model, resume_state=resume_state)
        return training.fit_VQVAE(train_loader, val_loader, {}, adjacency, common_cfg, teacher_cfg, DummyWriter(),
                                  model=model, resume_state=resume_state)

    model_full, _, _, logs_full = fit(run=0)
    with pytest.raises(KeyboardInterrupt):
        fit(run=1, stop_at=2)
    last_path = os.path.join(out_path, "models", model_name, "run_1", "last_model.pth")
    common_cfg, teacher_cfg, _, contrastive_cfg, model, _, state = training._load_continue_checkpoint(
        "resume", utils.CommonFitCfg(pretrained=last_path), utils.TurtleTeacherCfg(), utils.VaDECfg(),
        utils.ContrastiveCfg(), torch.device("cpu"),
    )
    assert state["epoch"] == 1 and common_cfg.epochs == 4 and common_cfg.run == 1
    model_resumed, _, _, logs_resumed = fit(1, model=model, resume_state=state,
                                            cfgs=(common_cfg, teacher_cfg, contrastive_cfg))
    assert logs_resumed["train"]["total_loss"] == logs_full["train"]["total_loss"]
    full, resumed = model_full.state_dict(), model_resumed.state_dict()
    assert all(torch.equal(full[k], resumed[k]) for k in full)

    # A finished training can not be resumed; "distill" overrides the architecture
    with pytest.raises(ValueError, match="already finished"):
        training._load_continue_checkpoint("resume", utils.CommonFitCfg(pretrained=last_path), utils.TurtleTeacherCfg(),
                                           utils.VaDECfg(), utils.ContrastiveCfg(), torch.device("cpu"))
    common_cfg, _, _, contrastive_cfg, _, _, state = training._load_continue_checkpoint(
        "distill", utils.CommonFitCfg(pretrained=last_path, latent_dim=8), utils.TurtleTeacherCfg(), utils.VaDECfg(),
        utils.ContrastiveCfg(slow_dim=16, social_dim=8, use_imputation_mask_input=False), torch.device("cpu"),
    )
    assert state is None and common_cfg.latent_dim == 4 and common_cfg.model_name == model_name
    assert model_name == "vqvae" or contrastive_cfg.contrastive_window == 12
    # also the social / slow pathways and the mask input (the new rebuild_spec is written from the configs)
    spec = torch.load(last_path, map_location="cpu", weights_only=False)["rebuild_spec"]
    assert model_name == "vqvae" or (contrastive_cfg.slow_dim, contrastive_cfg.social_dim,
                                     contrastive_cfg.use_imputation_mask_input) == (
        spec["slow_dim"], spec["social_dim"], spec["use_imputation_mask_input"])


@settings(deadline=None)
@given(
    use_gnn=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    latent_dim=st.sampled_from([4,8]),
    similarity_function=st.sampled_from(["cosine","dot","euclidean","edit"]),
    loss_function=st.sampled_from(["nce","dcl","fc","hard_dcl"]),
    shift_view_mode=st.sampled_from(["schedule", "off", "soft_positive"]),
    imputation_mask=st.booleans(),
)
def test_contrastive_backward_step(use_gnn,encoder_type,latent_dim,similarity_function,loss_function,shift_view_mode,imputation_mask):
    device = torch.device("cpu")

    B, T, N, F_node = 2, 24, 11, (4 if imputation_mask else 3)
    E, F_edge = 11, 1

    adjacency = np.eye(N, dtype=np.float32)

    # Create model
    model = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N, F_node),
        edge_feature_shape=(T, E, F_edge),
        adjacency_matrix=adjacency,
        latent_dim=latent_dim,
        encoder_type=encoder_type,
        use_gnn=use_gnn,
        similarity_function=similarity_function,
        loss_function=loss_function,
        temperature=0.1,
        beta=0.1,
        tau=0.1,
    ).to(device, non_blocking=True)
    step_fn = deepof.clustering.training.step_contrastive_distill

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    contrastive_cfg = deepof.clustering.model_utils_new.ContrastiveCfg(
        contrastive_similarity_function=similarity_function,
        contrastive_loss_function=loss_function,
        shift_view_mode=shift_view_mode,
        aug_min_shift = 1,
        aug_max_shift = 6,
        aug_p_shift = 0.5,
        aug_max_rot = 30, 
        aug_n_rot = 4, 
        aug_p_rot = 0.5,
        aug_max_interp = 8,
        aug_min_interp = 3,         
        aug_p_interp = 0.5, 
        aug_noise_sigma = 0.03,  
        aug_p_noise = 0.5, 
        aug_p_mask_drop = 0.5,
    )

    meta_info={}
    meta_info["node_columns"]=[('A','x'),('B','x'),('C','x'),('D','x'),('E','x'),('F','x'),('G','x'),('H','x'),('I','x'),('J','x'),('K','x')]
    meta_info["edge_columns"]=[('A','B'),('B','C'),('C','D'),('D','E'),('E','F'),('F','G'),('F','H'),('F','I'),('H','J'),('J','K'),('K','H')]

    edge_index_global, edge_index_local, _ = deepof.clustering.training._build_edge_from_metainfo(
    meta_info=meta_info,
    device=device,
    n_nodes=N,
    return_local=True,
    )
    rot_precomp = deepof.clustering.training.build_rotation_precomp(edge_index=edge_index_local, n_nodes=N, device=device)

    x = torch.randn(B, T, N, F_node, device=device)
    a = torch.randn(B, T, E, F_edge, device=device)
    idx = torch.arange(B, device=device)

    result = step_fn(model, (x, a, idx), SimpleNamespace(edge_index=edge_index_global, edge_index_local=edge_index_local, contrastive_cfg=contrastive_cfg, rot_precomp=rot_precomp, apply_distill=False, epoch=0, num_epochs=1))

    optimizer.zero_grad()
    result.loss.backward()
    optimizer.step()

    assert torch.isfinite(result.loss)
    
    losses = ['total_loss','pos_similarity','neg_similarity', 'distill_loss']
    # Check if all losses are present
    assert all(loss in result.logs for loss in losses)
    # positive and negative similarity are within specific ranges based on similarity function
    if similarity_function in {"cosine", "dot"}:
        assert -1.0001 <= result.logs["pos_similarity"] <= 1.0001
        assert -1.0001 <= result.logs["neg_similarity"] <= 1.0001
    elif similarity_function in {"euclidean", "edit"}:
        assert (1.0 / 3.0) - 1e-4 <= result.logs["pos_similarity"] <= 1.0001
        if loss_function in {"fc"}:
            assert 0.0 <= result.logs["neg_similarity"] <= 1.0001
        else:
            assert (1.0 / 3.0) - 1e-4 <= result.logs["neg_similarity"] <= 1.0001
    # Distill needs to be 0 (as it is disabled in this test)
    assert result.logs['distill_loss'] == 0


@settings(deadline=None)
@given(
    use_gnn=st.booleans(),
    encoder_type=st.sampled_from(["recurrent", "TCN", "transformer"]),
    latent_dim=st.sampled_from([4, 8]),
    n_components=st.sampled_from([4, 8]),
    wm_mode=st.sampled_from(["linear", "sigmoid","tf_sigmoid"]),
    similarity_function=st.sampled_from(["cosine", "dot", "euclidean", "edit"]),
    loss_function=st.sampled_from(["nce", "dcl", "fc", "hard_dcl"]),
)
def test_contrastive_backward_step_with_distillation(
    use_gnn,
    encoder_type,
    latent_dim,
    n_components,
    wm_mode,
    similarity_function,
    loss_function,
):
    device = torch.device("cpu")

    B, T, N, F_node = 4, 24, 11, 3
    E, F_edge = 11, 1

    adjacency = np.eye(N, dtype=np.float32)

    model = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N, F_node),
        edge_feature_shape=(T, E, F_edge),
        adjacency_matrix=adjacency,
        latent_dim=latent_dim,
        encoder_type=encoder_type,
        use_gnn=use_gnn,
        similarity_function=similarity_function,
        loss_function=loss_function,
        temperature=0.1,
        beta=0.1,
        tau=0.1,
    ).to(device, non_blocking=True)

    step_fn = deepof.clustering.training.step_contrastive_distill
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    contrastive_cfg = deepof.clustering.model_utils_new.ContrastiveCfg(
        contrastive_similarity_function=similarity_function,
        contrastive_loss_function=loss_function,
        aug_min_shift=1,
        aug_max_shift=6,
        aug_p_shift=0.5,
        aug_max_rot=30,
        aug_n_rot=4,
        aug_p_rot=0.5,
        aug_max_interp=8,
        aug_min_interp=3,
        aug_p_interp=0.5,
        aug_noise_sigma=0.03,
        aug_p_noise=0.5,
    )

    meta_info = {}
    meta_info["node_columns"] = [
        ("A", "x"), ("B", "x"), ("C", "x"), ("D", "x"), ("E", "x"),
        ("F", "x"), ("G", "x"), ("H", "x"), ("I", "x"), ("J", "x"), ("K", "x"),
    ]
    meta_info["edge_columns"] = [
        ("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "F"),
        ("F", "G"), ("F", "H"), ("F", "I"), ("H", "J"), ("J", "K"), ("K", "H"),
    ]

    edge_index_global, edge_index_local, _ = deepof.clustering.training._build_edge_from_metainfo(
        meta_info=meta_info,
        device=device,
        n_nodes=N,
        return_local=True,
    )
    rot_precomp = deepof.clustering.training.build_rotation_precomp(
        edge_index=edge_index_local,
        n_nodes=N,
        device=device,
    )

    distill_head = deepof.clustering.teacher_model.DiscriminativeHead(
        latent_dim=latent_dim,
        n_components=n_components,
    ).to(device)

    # Use the real scheduler
    lambda_scheduler = deepof.clustering.losses.Dynamic_weight_manager(
        n_batches_per_epoch=1,
        mode=wm_mode,
        warmup_epochs=0,
        max_weight=1.0,
        at_max_epochs=0,
        cooldown_epochs=0,
        end_weight=1.0,
    )
    lambda_scheduler.step()  # ensure get_weight() is 1.0

    x = torch.randn(B, T, N, F_node, device=device)
    a = torch.randn(B, T, E, F_edge, device=device)
    idx = torch.arange(B, device=device)

    tau_star = torch.softmax(torch.randn(B, n_components, device=device), dim=-1)

    result = step_fn(
        model,
        (x, a, idx),
        SimpleNamespace(
            edge_index=edge_index_global,
            edge_index_local=edge_index_local,
            contrastive_cfg=contrastive_cfg,
            rot_precomp=rot_precomp,
            apply_distill=True,
            tau_star=tau_star,
            distill_head=distill_head,
            lambda_scheduler=lambda_scheduler,
            distill_sharpen_T=0.5,
            distill_conf_weight=False,
            distill_conf_thresh=0.6,
            epoch=0,
            num_epochs=1,
        ),
    )

    optimizer.zero_grad()
    result.loss.backward()
    optimizer.step()

    assert torch.isfinite(result.loss)

    losses = ["total_loss", "pos_similarity", "neg_similarity", "distill_loss"]
    assert all(loss in result.logs for loss in losses)

    assert np.isfinite(result.logs["pos_similarity"])
    assert np.isfinite(result.logs["neg_similarity"])
    assert np.isfinite(result.logs["distill_loss"])

    # Check if Distillation is active and contributes positively
    assert result.logs["distill_loss"] > 0.0

    if similarity_function in {"cosine", "dot"}:
        assert -1.0001 <= result.logs["pos_similarity"] <= 1.0001
        assert -1.0001 <= result.logs["neg_similarity"] <= 1.0001
    elif similarity_function in {"euclidean", "edit"}:
        assert (1.0 / 3.0) - 1e-4 <= result.logs["pos_similarity"] <= 1.0001
        if loss_function == "fc":
            assert 0.0 <= result.logs["neg_similarity"] <= 1.0001
        else:
            assert (1.0 / 3.0) - 1e-4 <= result.logs["neg_similarity"] <= 1.0001


def test_global_shuffle_matches_permutation(tmp_path, monkeypatch):
    import h5py

    # small memory budget, so the two-pass shuffle uses many buckets
    monkeypatch.setattr(deepof.clustering.dataset, "_SHUFFLE_COPY_RAM", 20 * 1024)
    rng = np.random.default_rng(0)
    lengths = [30, 1, 75, 12]
    pre = {f"v{i}": (rng.normal(size=(n, 5, 6)).astype(np.float32), rng.normal(size=(n, 5, 4)).astype(np.float32),
                     rng.normal(size=(n, 5, 2)).astype(np.float32)) for i, n in enumerate(lengths)}
    d = deepof.clustering.dataset.BatchDictDataset(
        pre, str(tmp_path), "train_", h5_chunk_len=8, global_shuffle=True, shuffle_seed=5, return_angles=True
    )

    # final[s] = concatenated_videos[perm[s]], with the permutation of the shuffle seed
    perm = np.random.default_rng(5).permutation(sum(lengths))
    X = np.concatenate([deepof.clustering.dataset.reorder_and_reshape(v[0]) for v in pre.values()])[perm]
    ang = np.concatenate([v[2] for v in pre.values()])[perm][..., None]
    with h5py.File(d.X_path, "r") as fx, h5py.File(d.ang_path, "r") as fang:
        assert np.array_equal(fx["X"][:], X) and np.array_equal(fang["ang"][:], ang)
        assert fx.attrs["global_shuffle"] and fx.attrs["build_complete"]
    assert np.array_equal(np.load(d.idx_path), np.repeat(np.arange(len(lengths)), lengths)[perm])
    assert not [f for f in os.listdir(tmp_path) if f.endswith((".tmp", ".bucket.npy"))]
    # Shuffled batches, also within the block: every sample keeps its dataset index (teacher targets are indexed by it)
    loader = d.make_loader(batch_size=16, shuffle=True, drop_last=False, num_workers=0, iterable_for_h5=True,
                           pin_memory=False, block_shuffle=True, permute_within_block=True, prefetch_factor=0,
                           ddp_shard=False)
    for batch in loader:
        assert np.array_equal(batch[0].numpy(), X[batch[-2].numpy()])


def test_dataset_cache_rebuilds_on_changed_input(tmp_path, capsys):
    # The cached HDF5 must be rebuilt if the windows change without changing their shape (window_step, scaling)
    rng = np.random.default_rng(0)
    def pre(lengths, factor=1.0):
        return {f"v{i}": (rng.normal(size=(n, 5, 6)).astype(np.float32) * factor, np.ones((n, 5, 4), np.float32),
                          np.empty((0,))) for i, n in enumerate(lengths)}
    build = lambda p: deepof.clustering.dataset.BatchDictDataset(p, str(tmp_path), "train_")
    build(pre([40, 50]))
    build(pre([40, 50]))  # same counts, but different values (as after changed scaling)
    d = build(pre([4, 5]))  # fewer windows (as after a larger window_step)
    assert d.length == 9
    assert capsys.readouterr().out.count("Input data changed") == 2

def test_nce_soft_shift_weights():
    # Zero weights for the soft positive reduce the loss to the plain InfoNCE without shift term
    torch.manual_seed(0)
    h, f, s = (torch.nn.functional.normalize(torch.randn(8, 4), dim=1) for _ in range(3))
    sim = deepof.clustering.losses._SIMILARITIES["cosine"]
    off = deepof.clustering.losses.nce_loss_pt(h, f, s, sim, weighting_level=0.0)[0]
    zero = deepof.clustering.losses.nce_loss_pt(h, f, s, sim, weighting_level=-1.0, shift_weights=torch.zeros(8))[0]
    full = deepof.clustering.losses.nce_loss_pt(h, f, s, sim, weighting_level=-1.0, shift_weights=torch.ones(8))[0]
    assert torch.isclose(off, zero, atol=1e-6) and not torch.isclose(off, full)
    # As hard negative: weights 1 give the scalar weighting, weights 0 drop the shift term
    neg = deepof.clustering.losses.nce_loss_pt(h, f, s, sim, weighting_level=0.5)[0]
    ones = deepof.clustering.losses.nce_loss_pt(h, f, s, sim, weighting_level=0.5, shift_weights=torch.ones(8))[0]
    zero = deepof.clustering.losses.nce_loss_pt(h, f, s, sim, weighting_level=0.5, shift_weights=torch.zeros(8))[0]
    assert torch.isclose(neg, ones) and torch.isclose(off, zero, atol=1e-6)


def test_imputation_mask_channel():
    # The mask (fourth node channel) is reshaped like the other channels, kept by interpolation and node drop, zeroed
    # per window by the mask dropout, and rejected for VaDE / VQVAE
    flat = np.arange(2 * 3 * 4 * 5, dtype=float).reshape(2, 3, 20)  # 4 channels of 5 nodes as consecutive blocks
    out = deepof.clustering.dataset.reorder_and_reshape(flat, 4)
    assert out.shape == (2, 3, 5, 4) and np.array_equal(out[..., 3], flat[:, :, 15:])
    torch.manual_seed(0)
    x = torch.randn(64, 12, 6, 4)
    x[..., 3] = (torch.rand(64, 12, 6) < 0.3).float()
    edge_index = torch.tensor([[0, 1], [1, 2], [3, 4], [4, 5]])
    training = deepof.clustering.training
    interp = training._augment_linear_interpolate_segments(x, edge_index, min_len=3, max_len=5, p=1.0)
    dropped = training._augment_node_drop(x, edge_index, min_drop=1, max_drop=2, p=1.0)
    for aug in (interp, dropped):
        assert not torch.equal(aug[..., :3], x[..., :3]) and torch.equal(aug[..., 3], x[..., 3])
    no_mask = training._augment_mask_drop(x, p=0.5)
    zeroed = (no_mask[..., 3] == 0).flatten(1).all(dim=1)
    assert 0 < zeroed.sum() < 64 and torch.equal(no_mask[~zeroed], x[~zeroed]) and torch.equal(no_mask[..., :3], x[..., :3])
    utils = deepof.clustering.model_utils_new
    with pytest.raises(ValueError, match="imputation mask"):
        utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={"node_channels": 4},
                                 common_cfg=utils.CommonFitCfg(model_name="VaDE", encoder_type="TCN"))


def test_temperature_schedule():
    # Constant without temperature_end; ramp in sync with the shift negatives (up or down), linear, cycle;
    # validation always at temperature_end
    temp = deepof.clustering.training._temperature_at
    cfg = lambda **kw: deepof.clustering.model_utils_new.ContrastiveCfg(**{"temperature": 0.1, **kw})
    assert temp(cfg(), 0.1, 20, 40) == 0.1
    up, down = cfg(temperature_end=1.0), cfg(temperature=0.5, temperature_end=0.1)
    assert temp(up, 0.1, 0, 40) == 0.1 and temp(up, 0.1, 18, 40) == 1.0 and 0.1 < temp(up, 0.1, 10, 40) < 1.0
    assert temp(down, 0.5, 0, 40) == 0.5 and temp(down, 0.5, 30, 40) == 0.1 and temp(up, 0.1, 0, 40, train=False) == 1.0
    lin = cfg(temperature_end=1.0, temperature_schedule="linear")
    assert temp(lin, 0.1, 0, 41) == 0.1 and np.isclose(temp(lin, 0.1, 20, 41), 0.55) and temp(lin, 0.1, 40, 41) == 1.0
    cyc = cfg(temperature_end=1.0, temperature_schedule="cycle", temperature_cycle_epochs=10)
    assert temp(cyc, 0.1, 0, 40) == 0.1 and np.isclose(temp(cyc, 0.1, 5, 40), 1.0) and np.isclose(temp(cyc, 0.1, 10, 40), 0.1)


def test_shift_view_weights():
    # Schedule: hard negative decaying to ~0, off, soft positive ramping to -1
    sched = [deepof.clustering.training._shift_schedule_weight(e, 40) for e in range(40)]
    assert sched[0] == 1.0 and 0 < sched[17] < 0.01 and sched[18:22] == [0.0] * 4 and sched[-1] == -1.0
    assert all(a >= b for a, b in zip(sched, sched[1:]))
    neg = deepof.clustering.training._shift_negative_weight
    assert [neg(e, 40) for e in range(18)] == sched[:18] and neg(30, 40) == 0.0
    assert neg(0, 40, 0.2) == 1.0 and neg(30, 40, 0.2) == 0.2 and 0.2 < neg(10, 40, 0.2) < 1.0
    # Start weight and decay window: constant start, decay inside the window, floor after; floor = start: constant
    late = [neg(e, 40, 0.1, 2.0, (0.5, 0.75)) for e in range(40)]
    assert late[:20] == [2.0] * 20 and 0.1 < late[25] < 2.0 and late[30:] == [0.1] * 10
    assert all(a >= b for a, b in zip(late, late[1:])) and {neg(e, 40, 0.5, 0.5) for e in range(40)} == {0.5}
    utils = deepof.clustering.model_utils_new
    with pytest.raises(ValueError, match="shift_view_mode"):
        utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={},
                                 common_cfg=utils.CommonFitCfg(model_name="contrastive"),
                                 contrastive_cfg=utils.ContrastiveCfg(shift_view_mode="neg_aug"))


@pytest.mark.parametrize("encoder_type", ["recurrent", "TCN", "transformer"])
def test_contrastive_step_with_regression_teacher(encoder_type):
    # The regression loss reaches the backbone through return_backbone, for all encoders
    torch.manual_seed(0)
    T, N, window_len = 24, 11, 12
    model = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N, 3), edge_feature_shape=(T, N, 1), adjacency_matrix=np.eye(N, dtype=np.float32),
        window_len=window_len, latent_dim=4, encoder_type=encoder_type,
    )
    meta_info = {"node_columns": [(chr(65 + i), "x") for i in range(N)],
                 "edge_columns": [(chr(65 + i), chr(66 + i)) for i in range(N - 1)] + [("A", "C")]}
    edge_index_global, edge_index_local, _ = deepof.clustering.training._build_edge_from_metainfo(
        meta_info=meta_info, device=torch.device("cpu"), n_nodes=N, return_local=True,
    )
    x, a = torch.randn(4, T, N, 3), torch.randn(4, T, N, 1)
    backbone_dim = model(x[:, :window_len], a[:, :window_len], return_backbone=True)[1].shape[1]
    head = torch.nn.Linear(backbone_dim, 5)
    ctx = SimpleNamespace(
        edge_index=edge_index_global, edge_index_local=edge_index_local, window_len=window_len,
        contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(contrastive_window=window_len),
        rot_precomp=deepof.clustering.training.build_rotation_precomp(edge_index=edge_index_local, n_nodes=N, device="cpu"),
        apply_distill=False, epoch=0, num_epochs=1,
        regression_targets=torch.randn(10, 5), regression_head=head, lambda_regression=1.0,
        regression_views=deepof.clustering.training._regression_view_layout([("edges", 2), ("angles", 3)],
                                                                            {"angles": 0.5}),
    )
    result = deepof.clustering.training.step_contrastive_distill(model, (x, a, torch.tensor([0, 3, 5, 9])), ctx)
    result.loss.backward()
    assert result.logs["distill_loss"] > 0 and torch.isfinite(result.loss)
    # Weighted mean of the per-view errors
    logs = result.logs
    assert np.isclose(logs["distill_loss"], (logs["view_edges"] + 0.5 * logs["view_angles"]) / 1.5, rtol=1e-4)
    assert head.weight.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None) > 0


def test_predictive_loss():
    # The target is the own third view; the own anchor views are candidates, invalid windows are not scored
    training = deepof.clustering.training
    z3 = torch.eye(4)
    z1 = z2 = torch.roll(torch.eye(4), 1, dims=1)
    loss, acc = training.predictive_nce(z3 * 5, z1, z2, z3, torch.ones(4, dtype=torch.bool), temperature=0.1)
    assert acc == 1.0 and loss < 0.01
    loss, acc = training.predictive_nce(z1, z1, z2, z3, torch.tensor([True, True, False, False]), temperature=0.1)
    assert acc == 0.0 and loss > 1.0
    assert training.predictive_nce(z1, z1, z2, z3, torch.zeros(4, dtype=torch.bool), 0.1)[0] == 0.0

    # In the training step (nce with the time-shifted view), the loss reaches the head and the encoder
    torch.manual_seed(0)
    T, N, window_len = 24, 11, 12
    model = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N, 3), edge_feature_shape=(T, N, 1), adjacency_matrix=np.eye(N, dtype=np.float32),
        window_len=window_len, latent_dim=4,
    )
    meta_info = {"node_columns": [(chr(65 + i), "x") for i in range(N)],
                 "edge_columns": [(chr(65 + i), chr(66 + i)) for i in range(N - 1)] + [("A", "C")]}
    edge_index_global, edge_index_local, _ = training._build_edge_from_metainfo(
        meta_info=meta_info, device=torch.device("cpu"), n_nodes=N, return_local=True,
    )
    x, a = torch.randn(8, T, N, 3), torch.randn(8, T, N, 1)
    z, backbone = model(x[:, :window_len], a[:, :window_len], return_backbone=True)
    head = training.PredictiveHead(backbone.shape[1], z.shape[1])
    ctx = SimpleNamespace(
        edge_index=edge_index_global, edge_index_local=edge_index_local, window_len=window_len,
        contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(contrastive_window=window_len,
                                                                         predictive_weight=1.0),
        rot_precomp=training.build_rotation_precomp(edge_index=edge_index_local, n_nodes=N, device="cpu"),
        apply_distill=False, epoch=0, num_epochs=1, predictive_head=head, predictive_weight=1.0,
    )
    result = training.step_contrastive_distill(model, (x, a, torch.arange(8)), ctx)
    result.loss.backward()
    assert result.logs["pred_loss"] > 0 and 0 <= result.logs["pred_acc"] <= 1
    assert head.net[0].weight.grad.abs().sum() > 0
    # Without the contrastive loss, only the predictive loss is left
    ctx.contrastive_cfg = deepof.clustering.model_utils_new.ContrastiveCfg(
        contrastive_window=window_len, predictive_weight=1.0, contrastive_weight=0.0)
    logs = training.step_contrastive_distill(model, (x, a, torch.arange(8)), ctx).logs
    assert np.isclose(logs["total_loss"], logs["pred_loss"], rtol=1e-5)
    utils = deepof.clustering.model_utils_new
    with pytest.raises(ValueError, match="predictive_weight"):
        utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={},
                                 common_cfg=utils.CommonFitCfg(model_name="contrastive"),
                                 contrastive_cfg=utils.ContrastiveCfg(predictive_weight=1.0, shift_view_mode="off"))
    # Without the contrastive and the predictive loss, the regression teacher has to be on
    for teacher, fails in ((None, True), (utils.TurtleTeacherCfg(use_turtle_teacher=True, teacher_mode="regression",
                                                                 include_edges_view=True), False)):
        try:
            utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={},
                                     common_cfg=utils.CommonFitCfg(model_name="contrastive"), teacher_cfg=teacher,
                                     contrastive_cfg=utils.ContrastiveCfg(contrastive_weight=0.0, shift_view_mode="off"))
            message = ""
        except ValueError as error:
            message = str(error)
        assert ("\"contrastive_weight\"=0" in message) == fails


def test_regression_teacher_angle_view(tmp_path):
    # Segment means of the centre window, in dataset order, each view scaled to a mean squared norm of 1
    rng = np.random.default_rng(0)
    T, K, window_len = 10, 3, 6
    pre = {f"v{i}": (rng.normal(size=(n, T, 6)).astype(np.float32), rng.normal(size=(n, T, 4)).astype(np.float32),
                     rng.uniform(0, np.pi, size=(n, T, K)).astype(np.float32)) for i, n in enumerate([7, 5])}
    ds = deepof.clustering.dataset.BatchDictDataset(pre, str(tmp_path), "train_", h5_chunk_len=4)
    view = deepof.clustering.teacher_model.extract_angle_segments_view(ds, window_len, n_segments=2, batch_size=3)
    ang = np.concatenate([v[2] for v in pre.values()])[:, 2:8]
    assert np.allclose(view.numpy(), np.concatenate([ang[:, :3].mean(1), ang[:, 3:].mean(1)], axis=1), atol=1e-6)

    cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=False, include_angles_view=True, angle_segments=2,
    )
    targets, views = deepof.clustering.teacher_model.build_regression_targets(cfg, ds, window_len)
    assert targets.shape == (12, 2 * K) and views == [("angles", 2 * K)]
    assert np.isclose(targets.pow(2).sum(1).mean().item(), 1.0, atol=0.1)

    # Default regression_target_frames=None uses window_len (not the whole stored window) for edges/nodes PCA too
    teacher = deepof.clustering.teacher_model
    whole = teacher.extract_pca_edges_view(ds, n_components=2, batch_size=6)
    assert not np.allclose(whole.numpy(), teacher.extract_pca_edges_view(ds, n_components=2, batch_size=6, window_len=4).numpy())
    default_edges_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=False)
    explicit_edges_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=False,
        regression_target_frames=window_len)
    assert np.allclose(teacher.build_regression_targets(default_edges_cfg, ds, window_len)[0].numpy(),
                       teacher.build_regression_targets(explicit_edges_cfg, ds, window_len)[0].numpy(), atol=1e-6)
    # fit_nodes_pca excludes trailing social_nodes when meta_info["social_nodes"] > 0
    X_soc = rng.normal(size=(12, T, 12)).astype(np.float32)  # channel-major: 3 channels x (2 own + 2 social nodes)
    X_soc2 = X_soc.copy()
    X_soc2[:, :, [2, 3, 6, 7, 10, 11]] = rng.normal(size=(12, T, 6)).astype(np.float32)  # perturb only the 2 social nodes
    a_soc = rng.normal(size=(12, T, 4)).astype(np.float32)
    ds_soc1 = deepof.clustering.dataset.BatchDictDataset({"v": (X_soc, a_soc, np.empty((0,)))}, str(tmp_path), "soc1_", h5_chunk_len=4)
    ds_soc2 = deepof.clustering.dataset.BatchDictDataset({"v": (X_soc2, a_soc, np.empty((0,)))}, str(tmp_path), "soc2_", h5_chunk_len=4)
    nodes_cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=True, pca_nodes_dim=2, include_edges_view=False, include_angles_view=False,
        include_social_view=False)
    t1, _ = teacher.build_regression_targets(nodes_cfg, ds_soc1, window_len, meta_info={"social_nodes": 2})
    t2, _ = teacher.build_regression_targets(nodes_cfg, ds_soc2, window_len, meta_info={"social_nodes": 2})
    assert np.allclose(t1.numpy(), t2.numpy(), atol=1e-6)
    centred = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=True,
        regression_target_frames=4)
    targets, views = teacher.build_regression_targets(centred, ds, window_len)
    centre = torch.as_tensor(np.concatenate([v[2] for v in pre.values()])[:, 3:7].mean(1))
    assert views == [("edges", 2), ("angles", K)]
    assert np.allclose(targets[:, 2:].numpy(), ((centre - centre.mean(0)) / centre.std(0) / K ** 0.5).numpy(), atol=1e-5)
    centred.regression_target_frames = T + 1
    with pytest.raises(ValueError, match="regression_target_frames"):
        teacher.build_regression_targets(centred, ds, window_len)

    no_angles = {k: (v[0], v[1], np.empty((0,))) for k, v in pre.items()}
    ds = deepof.clustering.dataset.BatchDictDataset(no_angles, str(tmp_path), "other_", h5_chunk_len=4)
    with pytest.raises(ValueError, match="include_angles=True"):
        deepof.clustering.teacher_model.build_regression_targets(cfg, ds, window_len)


def test_regression_teacher_kinematics_view(tmp_path):
    # Kinematics after the angles in the third array, log1p(|x| / median of the centre frames), by kind: speed /
    # acceleration mean and max per segment, wavelet mean over the window, distance rate signed, the number of segments
    # from the frame rate; the angle view keeps only the angles; nodes_view_parts selects PCA views
    rng = np.random.default_rng(0)
    T, K, window_len, fps = 10, 3, 6, 5.0
    pre = {f"v{i}": (rng.normal(size=(n, T, 6)).astype(np.float32), rng.normal(size=(n, T, 4)).astype(np.float32),
                     np.concatenate([rng.uniform(0, np.pi, size=(n, T, K)), rng.gamma(2, 50, size=(n, T, 2)),
                                     rng.normal(0, 30, size=(n, T, 1)), rng.gamma(2, 50, size=(n, T, 1))],
                                    axis=2).astype(np.float32)) for i, n in enumerate([7, 5])}
    names = ["speed_median", "wave1hz_median", "dist_rate_Nose-Nose", "dist_acc_Nose-Nose"]
    meta_info = {"angle_columns": list(range(K)), "kinematics_columns": [("kinematics", c) for c in names],
                 "frame_rate": fps}
    ds = deepof.clustering.dataset.BatchDictDataset(pre, str(tmp_path), "train_", h5_chunk_len=4)
    teacher = deepof.clustering.teacher_model
    n_segments = teacher.kinematics_segments(window_len, fps, 3.0)  # 1.2 s x 3 per second
    view = teacher.extract_kinematics_segments_view(ds, window_len, K, n_segments=n_segments, batch_size=3,
                                                    columns=names)
    kin = np.concatenate([v[2] for v in pre.values()])[:, 2:8, K:]
    scale = np.sort(np.abs(kin[:, 3]), axis=0)[(len(kin) - 1) // 2]  # torch.median: the lower middle value
    x = np.sign(kin) * np.log1p(np.abs(kin) / scale)
    segments = np.array_split(x, n_segments, axis=1)
    expected = np.concatenate([s[..., 0].mean(1, keepdims=True) for s in segments]
                              + [s[..., 0].max(1, keepdims=True) for s in segments] + [x[..., 1].mean(1, keepdims=True)]
                              + [s[..., 2:].mean(1) for s in segments], axis=1)
    assert n_segments == 4 and view.shape[1] == 4 * n_segments + 1 and np.allclose(view.numpy(), expected, atol=1e-5)
    with pytest.raises(ValueError, match="column names"):
        teacher.extract_kinematics_segments_view(ds, window_len, K, n_segments=n_segments, columns=names[:2])

    cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=True, nodes_view_parts=("speeds",), pca_nodes_dim=2, include_angles_view=True,
        angle_segments=2, include_kinematics_view=True,
    )
    targets, views = teacher.build_regression_targets(cfg, ds, window_len, meta_info=meta_info)
    assert targets.shape == (12, 2 + 2 * K + 4 * n_segments + 1)
    assert views == [("nodes_speeds", 2), ("angles", 2 * K), ("kinematics", 4 * n_segments + 1)]
    with pytest.raises(ValueError, match="include_kinematics=True"):
        teacher.build_regression_targets(cfg, ds, window_len, meta_info=None)
    utils = deepof.clustering.model_utils_new
    with pytest.raises(ValueError, match="include_kinematics_view"):
        utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={"angle_columns": []},
                                 common_cfg=utils.CommonFitCfg(model_name="contrastive"),
                                 teacher_cfg=utils.TurtleTeacherCfg(use_turtle_teacher=True, teacher_mode="regression",
                                                                     include_kinematics_view=True))
    # View weights only for included views
    with pytest.raises(ValueError, match="regression_view_weights"):
        utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={},
                                 common_cfg=utils.CommonFitCfg(model_name="contrastive"),
                                 teacher_cfg=utils.TurtleTeacherCfg(use_turtle_teacher=True, teacher_mode="regression",
                                                                     regression_view_weights={"kinematics": 0.5}))


def test_regression_teacher_validation_targets(tmp_path):
    # Validation targets: the same views with the PCA fits, kinematics scales and standardization of the training
    # samples (extras["val_targets"]); the training samples given as validation set reproduce the training targets,
    # other samples are transformed, not refitted
    rng = np.random.default_rng(1)
    T, K, window_len, fps = 10, 3, 6, 5.0

    def data(n_videos, offset):
        return {f"v{i}": (rng.normal(offset, size=(n, T, 6)).astype(np.float32),
                          rng.normal(offset, size=(n, T, 4)).astype(np.float32),
                          np.concatenate([rng.uniform(0, np.pi, size=(n, T, K)), rng.gamma(2, 50, size=(n, T, 2))],
                                         axis=2).astype(np.float32)) for i, n in enumerate([7, 5, 6][:n_videos])}

    names = ["speed_median", "wave1hz_median"]
    meta_info = {"angle_columns": list(range(K)), "kinematics_columns": [("kinematics", c) for c in names],
                 "frame_rate": fps}
    teacher = deepof.clustering.teacher_model
    train = deepof.clustering.dataset.BatchDictDataset(data(2, 0.0), str(tmp_path), "train_", h5_chunk_len=4)
    other = deepof.clustering.dataset.BatchDictDataset(data(3, 1.0), str(tmp_path), "val_", h5_chunk_len=4)
    cfg = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        include_nodes_view=True, pca_nodes_dim=2, include_edges_view=True, pca_edges_dim=2, include_angles_view=True,
        angle_segments=2, include_kinematics_view=True, regression_future_shifts=(1,))
    extras = {}
    targets, views = teacher.build_regression_targets(cfg, train, window_len, meta_info=meta_info, extras=extras,
                                                      val_dataset=train)
    assert extras["val_targets"].shape == targets.shape and np.allclose(extras["val_targets"].numpy(), targets.numpy(),
                                                                         atol=1e-5)
    plain, plain_views = teacher.build_regression_targets(cfg, train, window_len, meta_info=meta_info)
    assert plain_views == views and np.allclose(plain.numpy(), targets.numpy(), atol=1e-6)  # training targets unchanged
    extras = {}
    teacher.build_regression_targets(cfg, train, window_len, meta_info=meta_info, extras=extras, val_dataset=other)
    val = extras["val_targets"].numpy()
    assert val.shape == (18, targets.shape[1]) and not np.allclose(val.mean(axis=0), 0, atol=0.05)  # not refitted


def _framed_windows(frames, T=8, K=2, seed=0):
    """Windows per key whose X encodes (key, first frame) in every value; angles + one kinematics column random."""
    rng = np.random.default_rng(seed)
    data = {}
    for i, (key, first) in enumerate(frames.items()):
        n = len(first)
        code = (1000 * (i + 1) + np.asarray(first, dtype=np.float32))[:, None, None]
        data[key] = (np.broadcast_to(code, (n, T, 6)).astype(np.float32).copy(),
                     rng.normal(size=(n, T, 4)).astype(np.float32),
                     rng.normal(size=(n, T, K + 1)).astype(np.float32))
    return data


@pytest.mark.parametrize("shuffle", [False, True])
def test_later_sample_window_frames(tmp_path, shuffle):
    # With window frames the window exactly offset * step frames later is found, also across removed windows (-1 where
    # it was removed or the video ends); without them the windows are taken as consecutive; stale frames are an error
    frames = {"v1::m1": [0, 1, 2, 5, 6, 7], "v1::m2": [0, 2, 4, 6], "v2::m1": [3, 4, 5]}
    data = _framed_windows(frames)
    Dataset = deepof.clustering.dataset.BatchDictDataset
    ds = Dataset(data, str(tmp_path), "train_", h5_chunk_len=4, global_shuffle=shuffle, window_frames=frames)
    with h5py.File(ds.X_path, "r") as f:
        code = f["X"][:, 0, 0, 0]  # stored order: 1000 * (key + 1) + first frame
    key_of, frame_of = (code // 1000).astype(int), (code % 1000).astype(int)
    stored = {(k, f): s for s, (k, f) in enumerate(zip(key_of, frame_of))}
    for offset, step in ((1, 1), (2, 1), (1, 2)):
        later = ds.later_sample(offset, step)
        for s in range(len(code)):
            target = stored.get((key_of[s], frame_of[s] + offset * step), -1)
            assert later[s] == target, (offset, step, s)
    assert (ds.later_sample(1) == -1).sum() == 7  # m1: 2 -> 3, 7 -> 8; m2: all four (step 2); v2: 5 -> 6
    # Without window frames: consecutive windows (2 -> 5 counts as one window later)
    plain = Dataset(data, str(tmp_path), "plain_", h5_chunk_len=4, global_shuffle=shuffle)
    later = plain.later_sample(1)
    s = stored[(1, 2)]
    with h5py.File(plain.X_path, "r") as f:
        plain_code = f["X"][:, 0, 0, 0]
    assert plain_code[later[list(plain_code).index(code[s])]] == 1005
    # Stale window frames: other data in the same files
    Dataset.write_window_frames(str(tmp_path), "plain_", _framed_windows({"v9::m1": [0, 1]}), {"v9::m1": [0, 1]})
    with pytest.raises(ValueError, match="does not belong"):
        plain.later_sample(1)
    for bad in ({"v1::m1": [0, 1, 2], "v1::m2": [0, 2, 4, 6], "v2::m1": [3, 4, 5]},
                {"v1::m1": [0, 2, 1, 5, 6, 7], "v1::m2": [0, 2, 4, 6], "v2::m1": [3, 4, 5]}):
        with pytest.raises(ValueError, match="window_frames of"):
            Dataset.write_window_frames(str(tmp_path), "x_", data, bad)


def test_target_cleaner():
    # Running median: a one-frame spike disappears, a ramp stays; Savitzky-Golay: a quadratic stays (inside the
    # window), jitter shrinks; any trailing shape; off without both
    teacher = deepof.clustering.teacher_model
    assert teacher.target_cleaner(0, 0) is None
    t = torch.arange(20, dtype=torch.float32)
    ramp = torch.stack([t, 2 * t], dim=-1)[None].repeat(3, 1, 1)  # (3, 20, 2)
    spiky = ramp.clone()
    spiky[:, 7, 0] += 50.0
    median = teacher.target_cleaner(3, 0)
    assert torch.allclose(median(ramp), ramp)  # a ramp stays; the spike goes (its frame takes a neighbour's value)
    assert (median(spiky) - ramp).abs().max() <= 1.0 and (spiky - ramp).abs().max() == 50.0
    quad = (0.1 * t ** 2 - t)[None, :, None, None].repeat(2, 1, 3, 2)  # (2, 20, 3, 2)
    smooth = teacher.target_cleaner(0, 7)
    assert smooth(quad).shape == quad.shape and torch.allclose(smooth(quad)[:, 3:-3], quad[:, 3:-3], atol=1e-4)
    torch.manual_seed(0)
    noisy = quad + 0.5 * torch.randn_like(quad)
    assert (smooth(noisy) - quad)[:, 3:-3].abs().mean() < 0.6 * (noisy - quad)[:, 3:-3].abs().mean()
    both = teacher.target_cleaner(3, 5, chunk=1)  # chunks of single windows give the same result
    assert torch.allclose(both(noisy), teacher.target_cleaner(3, 5)(noisy), atol=1e-6)


def test_regression_targets_cleaned_and_skipped(tmp_path):
    # Cleaner targets differ from the raw ones and are clipped to their quantiles; future targets of windows without a
    # window that much later are NaN with "skip" (left out of the loss) and the own view with "own"
    frames = {"v1::m1": [0, 1, 2, 5, 6, 7], "v1::m2": [0, 1, 2, 3], "v2::m1": [3, 4, 5]}
    K, window_len = 2, 6
    data = _framed_windows(frames, K=K)
    rng = np.random.default_rng(3)
    for key, (x, a, ang) in data.items():
        data[key] = (rng.normal(size=x.shape).astype(np.float32), a, ang)
    ds = deepof.clustering.dataset.BatchDictDataset(data, str(tmp_path), "train_", h5_chunk_len=4, window_frames=frames)
    meta_info = {"angle_columns": list(range(K)), "kinematics_columns": [("kinematics", "speed_median")],
                 "frame_rate": 5.0}
    teacher, utils = deepof.clustering.teacher_model, deepof.clustering.model_utils_new
    base = dict(include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=True,
                include_kinematics_view=True)
    raw = teacher.build_regression_targets(utils.TurtleTeacherCfg(**base), ds, window_len, meta_info=meta_info)[0]
    clean = teacher.build_regression_targets(
        utils.TurtleTeacherCfg(**base, regression_clean_median=3, regression_clean_smooth=5), ds, window_len,
        meta_info=meta_info)[0]
    assert clean.shape == raw.shape and not torch.allclose(clean, raw, atol=1e-3)
    clipped = teacher.build_regression_targets(utils.TurtleTeacherCfg(**base, regression_clean_clip=0.2), ds,
                                               window_len, meta_info=meta_info)[0].numpy()
    raw_np = raw.numpy()
    assert np.all(clipped >= np.quantile(raw_np, 0.2, axis=0) - 1e-5)
    assert np.all(clipped <= np.quantile(raw_np, 0.8, axis=0) + 1e-5)
    targets = {}
    for missing in ("own", "skip"):
        targets[missing], views = teacher.build_regression_targets(
            utils.TurtleTeacherCfg(**base, regression_future_shifts=(1,), shifted_target_missing=missing), ds,
            window_len, meta_info=meta_info)
    n_present = sum(d for name, d in views if "+" not in name)
    later = ds.later_sample(1)
    none = torch.as_tensor(later < 0)
    assert int(none.sum()) == 4  # 2 -> 3 and 7 -> 8 (m1), 3 -> 4 (m2), 5 -> 6 (v2)
    skip, own = targets["skip"], targets["own"]
    assert torch.isnan(skip[none, n_present:]).all() and not torch.isnan(skip[~none]).any()
    assert not torch.isnan(skip[:, :n_present]).any()
    assert torch.allclose(own[none, n_present:], own[none, :n_present])  # own view instead
    assert torch.allclose(skip[~none, n_present:], own[~none, n_present:])
    for kwargs in (dict(regression_clean_median=2), dict(regression_clean_smooth=3), dict(regression_clean_clip=0.5),
                   dict(shifted_target_missing="drop")):
        with pytest.raises(ValueError):
            utils.check_model_inputs(preprocessed_object=({}, {}), adjacency_matrix=np.eye(6), meta_info={},
                                     common_cfg=utils.CommonFitCfg(model_name="contrastive"),
                                     teacher_cfg=utils.TurtleTeacherCfg(use_turtle_teacher=True, teacher_mode="regression",
                                                                         include_edges_view=True, **kwargs))


def test_augment_tracking_noise():
    # Gaps: one body part per window on a straight line, marked in the imputation mask; jitter: every body part moves
    # by about sigma body lengths; spikes: 1-3 body parts jump for 1-2 frames; the speed channel follows; off at p 0
    torch.manual_seed(0)
    B, T, N = 64, 20, 5
    t = torch.linspace(0, 1, T)[None, :, None, None]
    pos = torch.randn(B, 1, N, 2) + torch.randn(B, 1, N, 2) * t  # straight movements: speed = constant per part
    speed = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1)
    x = torch.cat([pos, torch.cat([speed[:, :1], speed], dim=1)[..., None] * 3.0 - 1.0,
                   torch.zeros(B, T, N, 1)], dim=-1)  # speed channel: 3 * distance - 1 (scaled), mask channel
    noise = deepof.clustering.training._augment_tracking_noise
    assert noise(x) is x
    gaps = noise(x, p_gap=1.0, gap_min=3, gap_max=6)
    moved = (gaps[..., :2] != x[..., :2]).any(dim=-1)  # (B, T, N)
    assert (moved.any(dim=1).sum(dim=1) <= 1).all() and moved.any()
    marked = gaps[..., 3] > 0
    assert not (moved & ~marked).any()  # moved frames are marked as imputed
    assert marked.sum(dim=(1, 2)).min() >= 3 and (marked.sum(dim=1) > 0).sum(dim=1).max() == 1
    for b in range(4):  # straight line through the marked frames and their neighbours
        frames, part = torch.nonzero(marked[b], as_tuple=True)
        seg = gaps[b, frames.min() - 1:frames.max() + 2, part[0], :2]
        assert torch.allclose(seg[2:] - 2 * seg[1:-1] + seg[:-2], torch.zeros(1), atol=1e-5)
    jitter = noise(x, p_jitter=1.0, jitter_sigma=0.05)
    body = 2 * (x[..., :2] - x[..., :2].mean(dim=2, keepdim=True)).norm(dim=-1).amax(dim=2).mean(dim=1)
    ratio = ((jitter - x)[..., :2].std(dim=(1, 2, 3)) / body).mean()
    assert 0.04 < ratio < 0.06 and not torch.equal(jitter[..., 2], x[..., 2])
    spikes = noise(x, p_spike=1.0, spike_size=(0.5, 0.5))
    moved = (spikes[..., :2] != x[..., :2]).any(dim=-1)
    assert (moved.sum(dim=(1, 2)) >= 1).all() and moved.sum(dim=(1, 2)).max() <= 6
    jump = (spikes - x)[..., :2].norm(dim=-1)
    single = moved.sum(dim=(1, 2)) == 1  # one moved point (two spikes on the same point add up: rare)
    ratio = jump[single].amax(dim=(1, 2)) / body[single]
    assert ((ratio - 0.5).abs() < 1e-4).float().mean() > 0.8 and ratio.max() <= 1.5 + 1e-4
    # speed channel: 3 * (new - old distance) where the positions moved (the slope of the batch: 3)
    d_old = (x[:, 1:, :, :2] - x[:, :-1, :, :2]).norm(dim=-1)
    d_new = (spikes[:, 1:, :, :2] - spikes[:, :-1, :, :2]).norm(dim=-1)
    assert torch.allclose(spikes[:, 1:, :, 2] - x[:, 1:, :, 2], 3.0 * (d_new - d_old), atol=1e-3)
    # In the augmented view only the body parts get them, not the social context nodes
    n_social = 2
    xs = torch.cat([x[..., :3], torch.randn(B, T, n_social, 3)], dim=2)
    edge_index = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])
    rot = deepof.clustering.training.build_rotation_precomp(edge_index=edge_index, n_nodes=N, device="cpu")
    view, _ = deepof.clustering.training._make_augmented_view(
        xs, torch.randn(B, T, 4, 1), edge_index, T, rot, p_shift=0.0, p_rot=0.0, p_interp=0.0, p_noise=0.0,
        p_node_drop=0.0, n_social=n_social, p_gap=1.0, p_jitter=1.0, p_spike=1.0)
    assert torch.equal(view[:, :, N:], xs[:, :, N:]) and not torch.equal(view[:, :, :N], xs[:, :, :N])


def test_contrastive_step_with_missing_targets():
    # NaN targets (shifted views without a later window, shifted_target_missing="skip") are left out: the view loss is
    # the mean over the windows that have it, the loss stays finite
    torch.manual_seed(0)
    T, N, window_len = 24, 11, 12
    model, edge_index_global, edge_index_local = _contrastive_test_setup(T, N, window_len)
    x, a = torch.randn(4, T, N, 3), torch.randn(4, T, N, 1)
    backbone_dim = model(x[:, :window_len], a[:, :window_len], return_backbone=True)[1].shape[1]
    head = torch.nn.Linear(backbone_dim, 5)
    targets = torch.randn(10, 5)
    targets[[3, 9], 2:] = float("nan")  # the second view is missing for two of the four windows of the batch
    idx = torch.tensor([0, 3, 5, 9])
    ctx = SimpleNamespace(
        edge_index=edge_index_global, edge_index_local=edge_index_local, window_len=window_len,
        contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(contrastive_window=window_len),
        rot_precomp=deepof.clustering.training.build_rotation_precomp(edge_index=edge_index_local, n_nodes=N, device="cpu"),
        apply_distill=False, epoch=0, num_epochs=1, regression_targets=targets, regression_missing=True,
        regression_head=head, lambda_regression=1.0,
        regression_views=deepof.clustering.training._regression_view_layout([("edges", 2), ("edges+3", 3)], None),
    )
    result = deepof.clustering.training.step_contrastive_distill(model, (x, a, idx), ctx)
    result.loss.backward()
    assert torch.isfinite(result.loss) and np.isfinite(result.logs["view_edges+3"])
    assert head.weight.grad.abs().sum() > 0 and torch.isfinite(head.weight.grad).all()
    # A head predicting zeros: each view loss is the mean squared norm of its targets over the windows that have them
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    logs = deepof.clustering.training.step_contrastive_distill(model, (x, a, idx), ctx).logs
    assert np.isclose(logs["view_edges"], targets[idx, :2].pow(2).sum(dim=1).mean().item(), rtol=1e-5)
    assert np.isclose(logs["view_edges+3"], targets[[0, 5], 2:].pow(2).sum(dim=1).mean().item(), rtol=1e-5)


def _contrastive_test_setup(T=24, N=11, window_len=12):
    model = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N, 3), edge_feature_shape=(T, N, 1), adjacency_matrix=np.eye(N, dtype=np.float32),
        window_len=window_len, latent_dim=4, encoder_type="TCN",
    )
    meta_info = {"node_columns": [(chr(65 + i), "x") for i in range(N)],
                 "edge_columns": [(chr(65 + i), chr(66 + i)) for i in range(N - 1)] + [("A", "C")]}
    edge_index_global, edge_index_local, _ = deepof.clustering.training._build_edge_from_metainfo(
        meta_info=meta_info, device=torch.device("cpu"), n_nodes=N, return_local=True,
    )
    return model, edge_index_global, edge_index_local


@pytest.mark.parametrize("space", ["backbone", "projection"])
def test_contrastive_step_with_prototypes(space):
    # The prototype loss is added to the contrastive loss and reaches the encoder, in both spaces
    torch.manual_seed(0)
    T, N, window_len = 24, 11, 12
    model, edge_index_global, edge_index_local = _contrastive_test_setup(T, N, window_len)
    batch = (torch.randn(4, T, N, 3), torch.randn(4, T, N, 1), torch.tensor([0, 3, 5, 9]))
    dim = model(batch[0][:, :window_len], batch[1][:, :window_len], return_backbone=True)[space == "backbone"].shape[1]
    prototypes = [(torch.nn.functional.normalize(torch.randn(k, dim), dim=1), torch.randint(k, (10,)), torch.full((k,), 0.1))
                  for k in (2, 3)]
    ctx = SimpleNamespace(
        edge_index=edge_index_global, edge_index_local=edge_index_local, window_len=window_len,
        contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(contrastive_window=window_len, proto_space=space),
        rot_precomp=deepof.clustering.training.build_rotation_precomp(edge_index=edge_index_local, n_nodes=N, device="cpu"),
        apply_distill=False, epoch=0, num_epochs=1, prototypes=prototypes, proto_weight=1.0,
    )
    result = deepof.clustering.training.step_contrastive_distill(model, batch, ctx)
    result.loss.backward()
    assert result.logs["proto_loss"] > 0 and torch.isfinite(result.loss)
    assert sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None) > 0
    ctx.prototypes = None
    assert deepof.clustering.training.step_contrastive_distill(model, batch, ctx).logs["proto_loss"] is None


def test_contrastive_edges():
    # Inference edges are recomputed from the nodes with the training edge index
    _, edge_index_global, _ = _contrastive_test_setup()
    meta_info = {"node_columns": [(chr(65 + i), "x") for i in range(11)],
                 "edge_columns": [(chr(65 + i), chr(66 + i)) for i in range(10)] + [("A", "C")]}
    x = torch.randn(3, 12, 11, 3)
    assert torch.equal(deepof.clustering.model_utils_new.contrastive_edges(x, meta_info),
                       deepof.clustering.model_utils_new.recompute_edges(x, edge_index_global))


def test_kmeans_and_concentration():
    # Three well separated directions are recovered; loose clusters get higher temperatures, with mean temperature
    gen = torch.Generator().manual_seed(0)
    centres = torch.eye(3)
    spread = torch.tensor([0.02, 0.05, 0.1])
    labels = torch.arange(3).repeat_interleave(50)
    z = torch.nn.functional.normalize(centres[labels] + spread[labels, None] * torch.randn(150, 3, generator=gen), dim=1)
    centroids, assignments = deepof.clustering.training._kmeans(z, 3, generator=gen)
    assert all(len(torch.unique(assignments[labels == c])) == 1 for c in range(3))
    assert len(torch.unique(assignments)) == 3
    phi = deepof.clustering.training._prototype_concentration(z, centroids, assignments, temperature=0.1)
    order = assignments[[0, 50, 100]]
    assert phi[order[0]] < phi[order[2]] and np.isclose(phi.mean().item(), 0.1)
    with pytest.raises(ValueError, match="proto_clusters"):
        deepof.clustering.training._kmeans(z, 151)


def test_build_prototypes(tmp_path):
    # Clusters of the unaugmented centre windows of all training samples, in dataset order
    torch.manual_seed(0)
    T, N, window_len = 24, 11, 12
    model, edge_index_global, _ = _contrastive_test_setup(T, N, window_len)
    rng = np.random.default_rng(0)
    pre = {f"v{i}": (rng.normal(size=(n, T, 3 * N)).astype(np.float32), rng.normal(size=(n, T, N)).astype(np.float32),
                     np.empty((0,))) for i, n in enumerate([7, 5])}
    ds = deepof.clustering.dataset.BatchDictDataset(pre, str(tmp_path), "train_", h5_chunk_len=4)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    a = deepof.clustering.model_utils_new.recompute_edges(x, edge_index_global)
    with torch.no_grad():  # batch norm statistics, otherwise all eval outputs are nearly the same
        for _ in range(20):
            model(x[:, 6:18], a[:, 6:18])
    model.eval()
    with torch.no_grad():
        expected = model(x[:, 6:18], a[:, 6:18])
    model.train()
    z = deepof.clustering.training._embed_centre_windows(model, ds, edge_index_global, window_len, torch.device("cpu"),
                                                         batch_size=5)
    assert model.training and z.std(dim=0).sum() > 0.1
    assert torch.allclose(z, torch.nn.functional.normalize(expected, dim=1), atol=1e-5)

    cfg = deepof.clustering.model_utils_new.ContrastiveCfg(contrastive_window=window_len, proto_clusters=(2, 4))
    prototypes = deepof.clustering.training.build_prototypes(
        model, ds, edge_index_global, window_len, cfg, torch.device("cpu"))
    backbone_dim = model(x[:, 6:18], a[:, 6:18], return_backbone=True)[1].shape[1]  # default proto_space
    assert [tuple(p[0].shape) for p in prototypes] == [(2, backbone_dim), (4, backbone_dim)]
    assert all(p[1].shape == (12,) and p[1].max() < p[0].shape[0] and p[2].shape == (p[0].shape[0],) for p in prototypes)


def _fit_contrastive(out_path, epochs=2, teacher=None, **contrastive):
    utils = deepof.clustering.model_utils_new
    train_loader, val_loader, adjacency, meta_info = _tiny_setup()
    common_cfg = utils.CommonFitCfg(output_path=out_path, epochs=epochs, latent_dim=4, n_components=4, diag_max_batches=1,
                                    encoder_type="TCN")
    return deepof.clustering.training.fit_contrastive(
        train_loader=train_loader, val_loader=val_loader, preprocessed_train={}, adjacency_matrix=adjacency,
        meta_info=meta_info, common_cfg=common_cfg,
        teacher_cfg=teacher or utils.TurtleTeacherCfg(use_turtle_teacher=False),
        contrastive_cfg=utils.ContrastiveCfg(contrastive_window=12, **contrastive), writer=DummyWriter(),
        device=torch.device("cpu"),
    )


def test_fit_contrastive_options(tmp_path):
    # Optional parts of the contrastive training at once: regression teacher (nodes view), predictive loss,
    # prototypes from the first epoch, and scheduled third view
    teacher = deepof.clustering.model_utils_new.TurtleTeacherCfg(
        use_turtle_teacher=True, teacher_mode="regression", include_nodes_view=True, include_edges_view=False,
        regression_bottleneck_dim=0, pca_nodes_dim=2)
    model_val, _, _, logs = _fit_contrastive(
        str(tmp_path), teacher=teacher, contrastive_loss_function="nce", predictive_weight=1.0, proto_weight=0.5,
        proto_clusters=(2,), proto_warmup_epochs=0, shift_view_mode="schedule")
    assert isinstance(model_val, deepof.clustering.models_new.ContrastivePT)
    assert len(logs["train"]["total_loss"]) == 2 and all(torch.isfinite(torch.tensor(logs["train"]["total_loss"])))
    # Regression teacher only: no contrastive or predictive loss, no third view
    teacher.regression_target_frames = 4  # targets from the centre frames of the 12-frame view
    logs = _fit_contrastive(str(tmp_path), epochs=1, teacher=teacher, contrastive_weight=0.0, shift_view_mode="off")[3]
    assert np.isfinite(logs["train"]["total_loss"]).all() and logs["train"]["total_loss"][0] > 0


def test_vicreg_loss():
    # Invariance: mean squared difference of the views; variance: hinge on the per-dimension standard deviation (a
    # collapsed batch costs about gamma per view); covariance: off-diagonal covariances (correlated dimensions)
    torch.manual_seed(0)
    vicreg = deepof.clustering.losses.vicreg_loss_pt
    z = torch.randn(256, 4) * 2
    total, inv, var, cov = vicreg(z, z + 1, lambda_inv=2.0, lambda_var=3.0, lambda_cov=0.5)
    assert np.isclose(inv.item(), 1.0) and var.item() == 0
    assert np.isclose(total.item(), 2.0 * inv.item() + 3.0 * var.item() + 0.5 * cov.item())
    collapsed = torch.ones(8, 4)
    assert np.isclose(vicreg(collapsed, collapsed)[2].item(), 2 * (1 - 1e-2), atol=1e-4)
    correlated = torch.cat([z[:, :1], z[:, :1], z[:, 2:]], dim=1)
    assert vicreg(correlated, correlated)[3] > 10 * cov

    # In the training step its terms are logged instead of the similarities
    T, N, window_len = 24, 11, 12
    model, edge_index_global, edge_index_local = _contrastive_test_setup(T, N, window_len)
    model.loss_function = "vicreg"
    ctx = SimpleNamespace(
        edge_index=edge_index_global, edge_index_local=edge_index_local, window_len=window_len,
        contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(contrastive_window=window_len,
                                                                         contrastive_loss_function="vicreg"),
        rot_precomp=deepof.clustering.training.build_rotation_precomp(edge_index=edge_index_local, n_nodes=N, device="cpu"),
        apply_distill=False, epoch=0, num_epochs=1,
    )
    result = deepof.clustering.training.step_contrastive_distill(
        model, (torch.randn(4, T, N, 3), torch.randn(4, T, N, 1), torch.arange(4)), ctx)
    result.loss.backward()
    assert torch.isfinite(result.loss) and result.logs["pos_similarity"] is None
    assert all(result.logs[k] >= 0 for k in ("invariance_loss", "variance_loss", "covariance_loss"))


def test_continue_training_errors(tmp_path):
    # Unknown modes, missing checkpoints, checkpoints without the needed content and VaDE are refused before training
    training, utils = deepof.clustering.training, deepof.clustering.model_utils_new
    assert training._continue_mode(None) is False and training._continue_mode("Resume") == "resume"
    with pytest.raises(ValueError, match="continue_training"):
        training._continue_mode("restart")
    with pytest.raises(ValueError, match="existing checkpoint"):
        training.train_deepof_model(preprocessed_object=({}, {}), adjacency_matrix=np.eye(4), meta_info={},
                                    model_name="contrastive", continue_training="resume",
                                    pretrained=str(tmp_path / "missing.pth"))
    path = str(tmp_path / "checkpoint.pth")
    for content, mode, error, match in [
        ({}, "distill", ValueError, "rebuild_spec"),
        ({"rebuild_spec": {"model_name": "VaDE"}}, "distill", NotImplementedError, "VaDE"),
        ({"rebuild_spec": {"model_name": "contrastive"}}, "resume", ValueError, "last_model.pth"),
    ]:
        torch.save(content, path)
        with pytest.raises(error, match=match):
            training._load_continue_checkpoint(mode, utils.CommonFitCfg(pretrained=path), utils.TurtleTeacherCfg(),
                                               utils.VaDECfg(), utils.ContrastiveCfg(), torch.device("cpu"))


def test_dataset_labels_angles_bootstrap_and_rebuild_reasons(tmp_path, capsys, monkeypatch):
    # Labels and angles are stored and returned with their windows (also permuted within a batch); the block bootstrap
    # draws full batches from within one video (i.i.d. batches after a global shuffle); workers get disjoint batches;
    # every stored setting that changed is a reason to rebuild
    dataset = deepof.clustering.dataset
    rng = np.random.default_rng(0)
    T, N, lengths = 5, 2, [12, 9]
    pre = {f"v{i}": (rng.normal(size=(n, T, 3 * N)).astype(np.float32), rng.normal(size=(n, T, N)).astype(np.float32),
                     rng.uniform(size=(n, T, 3)).astype(np.float32)) for i, n in enumerate(lengths)}
    labels = {k: (np.arange(len(v[0]))[:, None] + 100 * i).astype(np.float32) for i, (k, v) in enumerate(pre.items())}
    build = lambda folder, **kw: dataset.BatchDictDataset(pre, str(tmp_path / folder), "train_", return_angles=True,
                                                         supervised_dict=labels, h5_chunk_len=4, **kw)
    ds = build("plain")
    x, a, ang, y, idx, vid = ds[13]  # second video, second window
    assert y.item() == 101 and vid == 1 and idx.item() == 13
    assert np.allclose(ang.numpy().squeeze(-1), pre["v1"][2][1])

    loader = ds.make_loader(batch_size=4, shuffle=True, block_shuffle=True, permute_within_block=True, seed=1)
    seen = []
    for x, a, ang, y, idx, vid in loader:
        rows = [ds[int(i)] for i in idx]
        assert torch.equal(x, torch.stack([r[0] for r in rows])) and torch.equal(y, torch.stack([r[3] for r in rows]))
        assert torch.equal(ang, torch.stack([r[2] for r in rows]))
        seen += idx.tolist()
    assert sorted(seen) == list(range(sum(lengths)))

    bootstrap = list(ds.make_loader(batch_size=4, shuffle=True, seed=0, bootstrap_training=True, bootstrap_block_len=8))
    assert len(bootstrap) == len(loader) and all(len(b[0]) == 4 and len(set(b[-1].tolist())) == 1 for b in bootstrap)
    shuffled = build("shuffled", global_shuffle=True)
    iid = list(shuffled.make_loader(batch_size=4, shuffle=True, seed=0, bootstrap_training=True, bootstrap_block_len=8))
    assert len(iid) == len(loader) and "i.i.d. batch bootstrap" in capsys.readouterr().out

    iterable = ds.make_loader(batch_size=4, shuffle=False).dataset
    monkeypatch.setattr(dataset, "get_worker_info", lambda: SimpleNamespace(id=1, num_workers=2))
    assert [b[-2][0].item() for b in iterable] == [4, 12, 20]  # every second batch
    monkeypatch.undo()

    reason = lambda d: d._does_need_build(pre)[1]
    ds = build("reasons")  # never read through __getitem__ (memory-mapped files can not be changed on Windows)
    assert reason(ds) == "Dataset up-to-date"
    changed = build("reasons", read_only=True)  # read_only takes the stored settings: change them afterwards
    changed.global_shuffle = True
    assert reason(changed) == "global_shuffle setting changed"
    shuffled.shuffle_seed = 3
    assert reason(shuffled) == "shuffle_seed changed"
    np.save(ds.idx_path, np.zeros(sum(lengths), dtype=np.int64))
    assert reason(ds) == "Video count mismatch"
    with h5py.File(ds.y_path, "a") as f:
        del f["y"]
        f.create_dataset("y", data=np.zeros((sum(lengths), 2), np.float32))
    assert reason(ds) == "Y shape mismatch"
    with h5py.File(ds.X_path, "a") as f:
        f.attrs["build_complete"] = False
    assert reason(ds) == "Previous build incomplete"
    open(ds.a_path, "wb").write(b"not an hdf5 file")
    with h5py.File(ds.X_path, "a") as f:
        f.attrs["build_complete"] = True
    assert reason(ds).startswith("Error reading files")
    with h5py.File(ds.X_path, "w"):
        pass
    assert reason(ds) == "Corrupted X_data.h5"
    os.remove(ds.y_path)
    assert reason(ds) == "Missing: train_y_data.h5"


def test_censnet_graph_ops():
    # D^-1 (A + I) has rows summing to 1, the symmetric filter is symmetric with eigenvalues in [-1, 1]; a batch gives
    # the graphs' own filters; dense and sparse transposes agree; a single unbatched graph propagates as well;
    # unsupported inputs are refused
    cn = deepof.clustering.censNetConv_pt
    torch.manual_seed(0)
    A = torch.triu((torch.rand(6, 6) > 0.4).float(), 1)
    A = A + A.T
    walk = cn.gcn_filter_pt(A, symmetric=False)
    sym = cn.gcn_filter_pt(A)
    assert torch.allclose(walk.sum(dim=1), torch.ones(6)) and torch.allclose(sym, sym.T)
    assert torch.linalg.eigvalsh(sym).abs().max() <= 1 + 1e-5
    other = torch.ones(6, 6) - torch.eye(6)
    batch = cn.gcn_filter_pt(torch.stack([A, other]), symmetric=False)
    assert torch.allclose(batch[0], walk) and torch.allclose(batch[1], cn.gcn_filter_pt(other, symmetric=False))
    with pytest.raises(ValueError):
        cn.gcn_filter_pt(torch.zeros(2, 2, 2, 2))

    x = torch.randn(3, 4)
    assert torch.equal(cn.transpose_pt(x), x.T) and torch.equal(cn.transpose_pt(x.to_sparse()).to_dense(), x.T)
    assert torch.equal(cn.reshape_pt(x, (2, 6)), x.reshape(2, 6))
    with pytest.raises(NotImplementedError):
        cn.transpose_pt(torch.randn(2, 3, 4).to_sparse(), (0, 2, 1))
    with pytest.raises(NotImplementedError):
        cn.reshape_pt(x.to_sparse(), (2, 6))
    with pytest.raises(ValueError):
        cn.modal_dot_pt(torch.randn(2, 2, 2, 2), torch.randn(2, 2))
    with pytest.raises(NotImplementedError):
        cn.CensNetConvPT(4, 2, activation="tanh")

    layer = cn.CensNetConvPT(4, 2, activation=None, use_bias=False)
    ops = cn.CensNetConvPT.preprocess(A)
    n_edges = ops[2].shape[-1]
    nodes, edges = layer((torch.randn(6, 3), ops, torch.randn(n_edges, 5)))
    assert nodes.shape == (6, 4) and edges.shape == (n_edges, 2) and layer.node_bias is None
    kernel = layer.node_kernel
    layer._build((6, 3), (n_edges, 5))  # built once, the parameters stay
    assert layer.node_kernel is kernel


def test_norm_and_activation_choices():
    # Every supported normalization keeps the shape (group norm: 8 groups if possible), every activation name maps to
    # its module; unknown normalizations are refused
    models = deepof.clustering.models_new
    x = torch.randn(4, 16, 10)
    for kind, cls in [(None, torch.nn.Identity), ("bn", torch.nn.BatchNorm1d), ("ln", models.ChannelLayerNorm1d),
                      ("gn", torch.nn.GroupNorm)]:
        norm = models._make_norm(kind, 16)
        assert isinstance(norm, cls) and norm(x).shape == x.shape
    assert models._make_norm("gn", 16).num_groups == 8 and models._make_norm("gn", 12).num_groups == 1
    with pytest.raises(ValueError):
        models._make_norm("instance", 16)
    for name, cls in [(None, torch.nn.ReLU), ("GELU", torch.nn.GELU), ("tanh", torch.nn.Tanh), ("leaky_relu", torch.nn.LeakyReLU),
                      ("linear", torch.nn.Identity)]:
        assert isinstance(models._act(name), cls)


def test_encoder_input_layout():
    """The graph encoders give their per-node / per-edge temporal networks one stream per node / edge over time (input
    layout "nodes", deepof >= 0.9.1); "legacy" reproduces the layout of the models up to 0.9.0 (a TensorFlow-style
    reshape that mixed frames, body parts and channels), which checkpoints without a stored version keep."""
    from deepof.clustering.models_new import TCNEncoderPT, group_streams, input_layout_for_version

    B, W, N, F_node = 2, 6, 3, 2
    x = torch.arange(B * W * N * F_node, dtype=torch.float32).reshape(B, W, N, F_node)
    streams = group_streams(x, "nodes")
    for n in range(N):
        assert torch.equal(streams[:, n], x[:, :, n, :])
    legacy = group_streams(x, "legacy")
    assert torch.equal(legacy, x.reshape(B, W, N * F_node).permute(2, 1, 0).reshape(F_node, W, N, B).permute(3, 2, 1, 0))
    assert not torch.equal(legacy, streams)
    assert [input_layout_for_version(v) for v in (None, "0.9.0", "0.9.1", "1.0", "unknown")] == [
        "legacy", "legacy", "nodes", "nodes", "legacy"]

    # The node and edge TCNs of a real encoder get exactly these streams
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)  # a chain: 2 edges
    a = torch.randn(B, W, 2, 1)
    for layout in ("nodes", "legacy"):
        encoder = TCNEncoderPT((W, N, F_node), (W, 2, 1), adjacency, latent_dim=4, conv_filters=4, conv_stacks=1,
                               conv_dilations=(1,), input_layout=layout).eval()
        seen = {}
        encoder.node_tcn.register_forward_hook(lambda module, inputs, output: seen.__setitem__("node", inputs[0]))
        encoder.edge_tcn.register_forward_hook(lambda module, inputs, output: seen.__setitem__("edge", inputs[0]))
        with torch.no_grad():
            encoder(x, a)
        assert torch.equal(seen["node"], group_streams(x, layout).reshape(B * N, W, F_node))
        assert torch.equal(seen["edge"], group_streams(a, layout).reshape(B * 2, W, 1))
    with pytest.raises(ValueError):
        TCNEncoderPT((W, N, F_node), (W, 2, 1), adjacency, latent_dim=4, input_layout="other")


def test_checkpoint_input_layout(tmp_path):
    """Saved models store the deepof version and their input layout; checkpoints without them (deepof <= 0.9.0) load
    with the legacy layout, so that they give the embeddings they were trained with."""
    from deepof.config import DEEPOF_VERSION

    T, N, F_node, E = 16, 3, 3, 2
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    model = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N, F_node), edge_feature_shape=(T, E, 1), adjacency_matrix=adjacency, window_len=8,
        latent_dim=4, encoder_type="TCN", tcn_conv_filters=4, tcn_conv_stacks=1, tcn_conv_dilations=(1,)).eval()
    with torch.no_grad():
        model(torch.randn(1, 8, N, F_node), torch.randn(1, 8, E, 1))  # builds the lazy layers
    spec = dict(model_name="contrastive", x_shape=(T, N, F_node), a_shape=(T, E, 1), adjacency_matrix=adjacency,
                window_len=8, latent_dim=4, n_components=2, encoder_type="TCN", tcn_conv_filters=4, tcn_kernel_size=4,
                tcn_conv_stacks=1, tcn_conv_dilations=(1,))  # (no version / layout: save_model_info adds them)
    path = str(tmp_path / "model.pth")
    deepof.clustering.model_utils_new.save_model_info(
        path, stage="best_val", epoch=0, common_cfg=deepof.clustering.model_utils_new.CommonFitCfg(),
        teacher_cfg=deepof.clustering.model_utils_new.TurtleTeacherCfg(), model=model, log_summary={},
        rebuild_spec=spec, save_weights=True)
    loaded, _, loaded_spec, _ = deepof.clustering.model_utils_new.load_model_from_ckpt(
        path, device=torch.device("cpu"), print_info=False)
    assert loaded_spec["input_layout"] == "nodes" and loaded_spec["deepof_version"] == DEEPOF_VERSION
    assert loaded.encoder.input_layout == "nodes" and loaded.input_layout == "nodes"

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)  # as saved by deepof <= 0.9.0
    for key in ("input_layout", "deepof_version"):
        del checkpoint["rebuild_spec"][key]
    torch.save(checkpoint, path)
    old, _, _, _ = deepof.clustering.model_utils_new.load_model_from_ckpt(
        path, device=torch.device("cpu"), print_info=False)
    assert old.encoder.input_layout == "legacy"


def test_slow_pathway(tmp_path):
    """Slow whole-body pathway: off by default (no extra modules); with slow_dim it adds slow_dim backbone columns
    between the own and the social part, gets gradients, changes less than the own part when the window moves by a
    frame, and survives a checkpoint round trip."""
    T, N, F_node, E, S = 30, 6, 3, 5, 6
    adjacency = np.zeros((N, N), dtype=np.float32)
    for i in range(N - 1):
        adjacency[i, i + 1] = adjacency[i + 1, i] = 1

    def build(**extra):
        torch.manual_seed(0)
        return deepof.clustering.models_new.ContrastivePT(
            input_shape=(44, N + S, F_node), edge_feature_shape=(44, E, 1), adjacency_matrix=adjacency, window_len=T,
            latent_dim=8, encoder_type="TCN", tcn_conv_filters=8, tcn_conv_stacks=1, tcn_conv_dilations=(1, 2),
            social_nodes=S, social_partners=2, social_dim=8, **extra)

    assert not any(k.startswith("slow") for k in build().state_dict())
    torch.manual_seed(1)
    x, a = torch.randn(4, T + 1, N + S, F_node), torch.randn(4, T + 1, E, 1)
    plain = build()(x[:, :T], a[:, :T], return_backbone=True)[1]
    model = build(slow_dim=4, slow_stride=8)
    projection, backbone = model(x[:, :T], a[:, :T], return_backbone=True)
    assert backbone.shape[1] == plain.shape[1] + 4 and projection.shape == (4, 8)
    projection.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.slow_tcn.parameters())
    own = plain.shape[1] - 8
    with torch.no_grad():
        b0 = model(x[:, :T], a[:, :T], return_backbone=True)[1]
        b1 = model(x[:, 1:], a[:, 1:], return_backbone=True)[1]
    change = lambda cols: float((b1[:, cols] - b0[:, cols]).norm() / b0[:, cols].norm())
    assert change(slice(own, own + 4)) < change(slice(0, own))

    model.eval()
    spec = dict(model_name="contrastive", x_shape=(44, N + S, F_node), a_shape=(44, E, 1), adjacency_matrix=adjacency,
                window_len=T, latent_dim=8, n_components=2, encoder_type="TCN", tcn_conv_filters=8, tcn_kernel_size=4,
                tcn_conv_stacks=1, tcn_conv_dilations=(1, 2), social_nodes=S, social_partners=2, social_dim=8,
                slow_dim=4, slow_stride=8)
    path = str(tmp_path / "model.pth")
    deepof.clustering.model_utils_new.save_model_info(
        path, stage="best_val", epoch=0, common_cfg=deepof.clustering.model_utils_new.CommonFitCfg(),
        teacher_cfg=deepof.clustering.model_utils_new.TurtleTeacherCfg(), model=model, log_summary={},
        rebuild_spec=spec, save_weights=True)
    loaded = deepof.clustering.model_utils_new.load_model_from_ckpt(path, device=torch.device("cpu"),
                                                                    print_info=False)[0].eval()
    assert loaded.slow_dim == 4 and loaded.slow_stride == 8
    with torch.no_grad():
        assert torch.allclose(model(x[:, :T], a[:, :T]), loaded(x[:, :T], a[:, :T]))


def test_sort_social_partners():
    """Social view targets: partners ordered by proximity per sample (nearest first, ties by id), so the targets do
    not depend on the partners' ids, which the summing social encoder can not see."""
    from deepof.clustering.teacher_model import sort_partners_by_proximity

    B, T, P, per, C = 2, 4, 3, 6, 3
    x = torch.zeros(B, T, P * per, C)
    for p in range(P):
        x[:, :, p * per:(p + 1) * per, 0] = p + 1  # the partner's id in channel 0
    fade = [p * per + 1 for p in range(P)]
    x[0, :, fade, 2] = torch.tensor([0.1, 0.9, 0.5])
    s = sort_partners_by_proximity(x, fade)
    assert [int(s[0, 0, p * per, 0]) for p in range(P)] == [2, 3, 1]
    assert [int(s[1, 0, p * per, 0]) for p in range(P)] == [1, 2, 3]  # all equally far: id order
    permuted = x.reshape(B, T, P, per, C)[:, :, [2, 0, 1]].reshape(B, T, P * per, C)
    assert torch.equal(sort_partners_by_proximity(permuted, fade)[0], s[0])


def test_node_animals():
    """Animal of every node: one for per-animal and single-animal data, the "<id>_" prefix otherwise; data prepared
    before the ids were stored keep the earlier rule (name up to the first "_")."""
    from deepof.clustering.training import _node_animals

    names = ["Center", "Left_ear", "Tail_base"]
    assert _node_animals(names, {"per_animal": True, "animal_ids": ["B", "W"]}) == ["", "", ""]
    assert _node_animals(names, {"animal_ids": []}) == ["", "", ""]
    assert _node_animals(["B_Nose", "B_Left_ear", "W_Nose"], {"animal_ids": ["B", "W"]}) == ["B", "B", "W"]
    assert _node_animals(names, {}) == ["", "Left", "Tail"]


def test_in_memory_loader(tmp_path):
    """make_loader(in_memory=True): every window once per epoch, its data at its index, and a new random batch
    composition every epoch and seed (HDF5 loaders read fixed blocks of consecutive windows)."""
    rng = np.random.default_rng(0)
    T = 6
    pre = {f"v{i}": (rng.normal(size=(n, T, 6)).astype(np.float32), rng.normal(size=(n, T, 4)).astype(np.float32),
                     rng.uniform(0, np.pi, size=(n, T, 3)).astype(np.float32)) for i, n in enumerate([40, 25])}
    ds = deepof.clustering.dataset.BatchDictDataset(pre, str(tmp_path), "train_", h5_chunk_len=8, node_channels=3)
    assert ds.memory_bytes() > 0
    stored = ds.load_arrays()

    def epochs(loader, n=2):
        out = []
        for _ in range(n):
            batches = [(x, idx) for x, a, idx, vid in loader]
            out.append([set(idx.tolist()) for _, idx in batches])
            for x, idx in batches:  # the windows are the ones at their indices
                assert torch.allclose(x, torch.from_numpy(stored["X"][idx.numpy()]).float())
        return out

    first, second = epochs(ds.make_loader(batch_size=8, shuffle=True, in_memory=True, seed=0, pin_memory=False))
    assert sorted(i for b in first for i in b) == list(range(65)) and sorted(i for b in second for i in b) == list(range(65))
    assert first != second  # a new composition every epoch
    other_seed = epochs(ds.make_loader(batch_size=8, shuffle=True, in_memory=True, seed=1, pin_memory=False), n=1)[0]
    assert other_seed != first
    blocks = epochs(ds.make_loader(batch_size=8, shuffle=True, in_memory=False, seed=0, pin_memory=False))
    assert sorted(map(sorted, blocks[0])) == sorted(map(sorted, blocks[1]))  # HDF5: the same blocks every epoch


def test_vamp2_softclt_lejepa_losses_and_bottleneck(tmp_path):
    """VAMP-2, Target-guided SoftCLT, and LeJEPA+SIGReg: finite losses/gradients, collapse penalty, and 1-epoch
    end-to-end training with shared bottleneck (loss_space='bottleneck') and lagged windows (temporal_lag_frames)."""
    from deepof.clustering.losses import lejepa_loss_pt, sigreg_loss_pt, softclt_loss_pt, vamp2_loss_pt

    torch.manual_seed(0)
    z1 = torch.randn(32, 8, requires_grad=True)
    z2 = (z1.detach() + 0.1 * torch.randn(32, 8)).requires_grad_(True)
    z3 = (z1.detach() + 0.2 * torch.randn(32, 8)).requires_grad_(True)
    pred = (z3.detach() + 0.1 * torch.randn(32, 8)).requires_grad_(True)
    targets = torch.randn(32, 12)

    lv, v_score, _, _ = vamp2_loss_pt(z1, z3, eps=1e-2)
    assert 0.0 <= lv.item() <= 1.0 and v_score.item() > 0.5
    lv.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()

    ls, _, _, _ = softclt_loss_pt(z1.detach().requires_grad_(True), z2, z3, targets=targets, shift_targets=targets)
    assert torch.isfinite(ls) and ls.item() > 0.0
    ls.backward()

    ll, _, sig, _ = lejepa_loss_pt(z1.detach().requires_grad_(True), z2, z3, pred_shift=pred)
    assert torch.isfinite(ll) and torch.isfinite(sig)
    assert sigreg_loss_pt(torch.zeros(32, 8)).item() > 5.0 * sigreg_loss_pt(torch.randn(32, 8)).item()
    ll.backward()

    # End-to-end 1-epoch training on synthetic 4-node graph with shared bottleneck + temporal_lag_frames
    rng = np.random.default_rng(1)
    T, N_nodes, E = 12, 4, 3
    adj = np.zeros((N_nodes, N_nodes), dtype=np.float32)
    for u, v in ((0, 1), (1, 2), (2, 3)):
        adj[u, v] = adj[v, u] = 1.0
    mk = lambda n: (rng.normal(size=(n, T, N_nodes * 3)).astype(np.float32),
                    rng.normal(size=(n, T, E)).astype(np.float32),
                    rng.uniform(0, np.pi, size=(n, T, 2)).astype(np.float32))
    train_d = {"v0": mk(20), "v1": mk(20)}
    val_d = {"v2": mk(12)}
    bps = ["Nose", "Center", "Spine_1", "Tail_base"]
    meta = {
        "node_columns": [(bp, c) for c in ("x", "y", "speed") for bp in bps],
        "edge_columns": [("Nose", "Center"), ("Center", "Spine_1"), ("Spine_1", "Tail_base")],
        "angle_columns": ["a0", "a1"],
        "frame_rate": 30.0,
        "window_step": 1,
        "node_channels": 3,
    }
    common = dict(
        preprocessed_object=(train_d, val_d), adjacency_matrix=adj, meta_info=meta,
        model_name="Contrastive", encoder_type="TCN", latent_dim=8, epochs=1, batch_size=8,
        tcn_conv_filters=8, tcn_kernel_size=2, tcn_conv_stacks=1, tcn_conv_dilations=(1, 2),
        contrastive_window=6, aug_min_shift=1, aug_max_shift=1, aug_p_shift=0.5,
        aug_p_rot=0.0, aug_p_interp=0.0, aug_p_noise=0.0, aug_p_node_drop=0.0,
        predictive_weight=0.0, use_ddp=False, save_weights=False, random_seed=0,
    )
    h5_dir = str(tmp_path / "h5")
    for loss_fn in ("vamp2", "softclt", "lejepa"):
        m, _, _, logs = deepof.clustering.training.train_deepof_model(
            **common, output_path=str(tmp_path / f"bn_{loss_fn}"), h5_dataset_folder=h5_dir,
            use_turtle_teacher=True, teacher_mode="regression", regression_bottleneck_dim=8,
            include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=True,
            loss_space="bottleneck", contrastive_loss_function=loss_fn, contrastive_weight=0.25,
            temporal_lag_frames=2,
        )
        assert np.isfinite(logs["train"]["total_loss"][-1]) and np.isfinite(logs["val"]["total_loss"][-1])
        assert m.view_projection is not None and "bottleneck" in m.view_projection
    # Pure SSL (no teacher, loss_space='projection')
    for loss_fn in ("vamp2", "lejepa"):
        _, _, _, logs = deepof.clustering.training.train_deepof_model(
            **common, output_path=str(tmp_path / f"pure_{loss_fn}"), h5_dataset_folder=h5_dir,
            use_turtle_teacher=False, loss_space="projection",
            contrastive_loss_function=loss_fn, contrastive_weight=1.0, temporal_lag_frames=2,
        )
        assert np.isfinite(logs["train"]["total_loss"][-1]) and np.isfinite(logs["val"]["total_loss"][-1])


def test_occlusion_view_and_zero_masking(tmp_path):
    """Per-part occlusion regression view + zero-masking of imputed nodes/edges + checkpoint round-trip."""
    rng = np.random.default_rng(7)
    T, N_nodes, E = 12, 4, 3
    adj = np.zeros((N_nodes, N_nodes), dtype=np.float32)
    for u, v in ((0, 1), (1, 2), (2, 3)):
        adj[u, v] = adj[v, u] = 1.0
    bps = ["Nose", "Center", "Spine_1", "Tail_base"]
    edge_cols = [("Nose", "Center"), ("Center", "Spine_1"), ("Spine_1", "Tail_base")]

    # Direct unit test of ContrastivePT._apply_imputation_mask
    x_t = torch.ones(2, 6, N_nodes, 4)
    x_t[..., 3] = 0.0
    x_t[0, 2, 0, 3] = 1.0  # Nose masked at b=0, t=2 -> edge 0 (Nose-Center) must be zeroed
    x_t[1, 4, 2, 3] = 1.0  # Spine_1 masked at b=1, t=4 -> edges 1 & 2 must be zeroed
    a_t = torch.ones(2, 6, E, 1) * 5.0
    m_zm = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N_nodes, 4), edge_feature_shape=(T, E, 1), adjacency_matrix=adj,
        window_len=6, latent_dim=8, encoder_type="TCN", tcn_conv_filters=8, tcn_kernel_size=2,
        tcn_conv_stacks=1, tcn_conv_dilations=(1, 2), use_imputation_mask_input=True,
        zero_mask_imputed=True, mask_edge_index=[[0, 1], [1, 2], [2, 3]],
    )
    xm, am = m_zm._apply_imputation_mask(x_t, a_t)
    assert xm.shape[-1] == 4
    assert torch.all(xm[0, 2, 0, :3] == 0.0) and xm[0, 2, 0, 3].item() == 1.0
    assert torch.all(xm[0, 2, 1, :3] == 1.0)
    assert am[0, 2, 0, 0].item() == 0.0 and am[0, 2, 1, 0].item() == 5.0
    assert am[1, 4, 0, 0].item() == 5.0 and am[1, 4, 1, 0].item() == 0.0 and am[1, 4, 2, 0].item() == 0.0

    m_drop = deepof.clustering.models_new.ContrastivePT(
        input_shape=(T, N_nodes, 4), edge_feature_shape=(T, E, 1), adjacency_matrix=adj,
        window_len=6, latent_dim=8, encoder_type="TCN", tcn_conv_filters=8, tcn_kernel_size=2,
        tcn_conv_stacks=1, tcn_conv_dilations=(1, 2), use_imputation_mask_input=False,
        zero_mask_imputed=False,
    )
    xd, ad = m_drop._apply_imputation_mask(x_t, a_t)
    assert xd.shape[-1] == 3 and torch.all(xd == 1.0) and torch.all(ad == 5.0)

    # End-to-end 1-epoch training + checkpoint reload for both arms on shared 4-channel data
    def mk(n):
        coords = rng.normal(size=(n, T, N_nodes * 3)).astype(np.float32)
        mask = (rng.uniform(size=(n, T, N_nodes)) < 0.25).astype(np.float32)
        return (np.concatenate([coords, mask], axis=-1),
                rng.normal(size=(n, T, E)).astype(np.float32),
                rng.uniform(0, np.pi, size=(n, T, 2)).astype(np.float32))

    train_d, val_d = {"v0": mk(16), "v1": mk(16)}, {"v2": mk(10)}
    meta = {
        "node_columns": [(bp, c) for c in ("x", "y", "speed", "mask") for bp in bps],
        "edge_columns": edge_cols,
        "angle_columns": ["a0", "a1"],
        "frame_rate": 30.0,
        "window_step": 1,
        "node_channels": 4,
    }
    common = dict(
        preprocessed_object=(train_d, val_d), adjacency_matrix=adj, meta_info=meta,
        model_name="Contrastive", encoder_type="TCN", latent_dim=8, epochs=1, batch_size=8,
        tcn_conv_filters=8, tcn_kernel_size=2, tcn_conv_stacks=1, tcn_conv_dilations=(1, 2),
        contrastive_window=6, aug_min_shift=1, aug_max_shift=1, aug_p_shift=0.5,
        aug_p_rot=0.0, aug_p_interp=0.0, aug_p_noise=0.0, aug_p_node_drop=0.0,
        predictive_weight=0.0, use_ddp=False, save_weights=True, random_seed=0,
        use_turtle_teacher=True, teacher_mode="regression", regression_bottleneck_dim=8,
        include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=True,
        include_occlusion_view=True, regression_view_weights={"occlusion": 0.3},
        loss_space="bottleneck", contrastive_loss_function="softclt", contrastive_weight=0.5,
        temporal_lag_frames=2,
    )
    h5_dir = str(tmp_path / "h5_occ")
    arms = [
        ("occ_only", dict(use_imputation_mask_input=False, zero_mask_imputed=False, aug_p_mask_drop=0.0)),
        ("occ_zeromask", dict(use_imputation_mask_input=True, zero_mask_imputed=True, aug_p_mask_drop=0.0)),
    ]
    for name, kw in arms:
        out_dir = tmp_path / name
        m, _, _, logs = deepof.clustering.training.train_deepof_model(
            **common, output_path=str(out_dir), h5_dataset_folder=h5_dir, **kw,
        )
        assert np.isfinite(logs["train"]["total_loss"][-1]) and np.isfinite(logs["val"]["total_loss"][-1])
        assert any(name_v == "occlusion" and (end_v - start_v) == N_nodes
                   for name_v, start_v, end_v in m.view_projection["layout"])
        ckpt = out_dir / "models" / "contrastive" / "run_0" / "last_model.pth"
        loaded, _, spec, _ = deepof.clustering.model_utils_new.load_model_from_ckpt(str(ckpt), device="cpu", print_info=False)
        assert loaded.use_imputation_mask_input == kw["use_imputation_mask_input"]
        assert loaded.zero_mask_imputed == kw["zero_mask_imputed"]
        assert bool(spec["zero_mask_imputed"]) == kw["zero_mask_imputed"]
        m.cpu().eval()
        loaded.eval()
        with torch.no_grad():
            assert torch.allclose(m(x_t, a_t), loaded(x_t, a_t), atol=1e-5)

    # Validation refuses occlusion view / zero_mask_imputed on 3-channel data
    meta3 = {**meta, "node_channels": 3}
    with pytest.raises(ValueError, match="include_occlusion_view"):
        deepof.clustering.model_utils_new.check_model_inputs(
            preprocessed_object=(train_d, val_d), adjacency_matrix=adj, meta_info=meta3,
            common_cfg=deepof.clustering.model_utils_new.CommonFitCfg(model_name="Contrastive"),
            teacher_cfg=deepof.clustering.model_utils_new.TurtleTeacherCfg(
                use_turtle_teacher=True, teacher_mode="regression", include_occlusion_view=True),
            contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(),
        )
    with pytest.raises(ValueError, match="zero_mask_imputed"):
        deepof.clustering.model_utils_new.check_model_inputs(
            preprocessed_object=(train_d, val_d), adjacency_matrix=adj, meta_info=meta3,
            common_cfg=deepof.clustering.model_utils_new.CommonFitCfg(model_name="Contrastive"),
            teacher_cfg=deepof.clustering.model_utils_new.TurtleTeacherCfg(use_turtle_teacher=False),
            contrastive_cfg=deepof.clustering.model_utils_new.ContrastiveCfg(zero_mask_imputed=True),
        )


def test_contrastive_config_defaults_and_ddp_hooks():
    """Config dataclasses + resolve_model_configs act as the single source of truth for the finalized contrastive
    recipe without silently falling back to projection space; teacher_model loaders disable DDP sharding."""
    utils = deepof.clustering.model_utils_new
    meta = {"frame_rate": 30.0, "angle_columns": ["a1"], "kinematics_columns": ["k1"], "shape_train": [(100, 44, 12)]}

    # Default Contrastive config resolves to the finalized SoftCLT + 48-D bottleneck + equal 1:1:1:1 views recipe
    common = utils.CommonFitCfg()
    teacher = utils.TurtleTeacherCfg()
    contrastive = utils.ContrastiveCfg()
    utils.resolve_model_configs(common, teacher, contrastive, meta_info=meta)
    assert common.model_name == "Contrastive" and common.encoder_type == "TCN"
    assert teacher.use_turtle_teacher is True and teacher.teacher_mode == "regression"
    assert teacher.regression_bottleneck_dim == 48 and teacher.regression_view_weights is None
    assert teacher.include_edges_view is True and teacher.include_angles_view is True
    assert teacher.include_kinematics_view is True and teacher.include_nodes_view is False
    assert contrastive.contrastive_loss_function == "softclt" and contrastive.loss_space == "bottleneck"
    assert contrastive.contrastive_weight == 2.0 and contrastive.temperature == 0.2
    assert contrastive.contrastive_window == 30 and contrastive.temporal_lag_frames == 15

    # Explicit bottleneck dim without explicit loss_space stays in bottleneck space (no silent projection fallback)
    teacher64 = utils.TurtleTeacherCfg(regression_bottleneck_dim=64)
    contrastive64 = utils.ContrastiveCfg()
    utils.resolve_model_configs(utils.CommonFitCfg(), teacher64, contrastive64, meta_info=meta)
    assert teacher64.regression_bottleneck_dim == 64 and contrastive64.loss_space == "bottleneck"

    # Disabling teacher or bottleneck resolves loss_space to "projection" cleanly
    teacher_off = utils.TurtleTeacherCfg(use_turtle_teacher=False)
    contrastive_off = utils.ContrastiveCfg()
    utils.resolve_model_configs(utils.CommonFitCfg(), teacher_off, contrastive_off, meta_info=meta)
    assert contrastive_off.loss_space == "projection"

    teacher_nobn = utils.TurtleTeacherCfg(regression_bottleneck_dim=0)
    contrastive_nobn = utils.ContrastiveCfg()
    utils.resolve_model_configs(utils.CommonFitCfg(), teacher_nobn, contrastive_nobn, meta_info=meta)
    assert teacher_nobn.regression_bottleneck_dim is None and contrastive_nobn.loss_space == "projection"

    # VaDE/VQVAE resolve to turtle teacher off by default
    teacher_vade = utils.TurtleTeacherCfg()
    utils.resolve_model_configs(utils.CommonFitCfg(model_name="VaDE"), teacher_vade, None, meta_info=meta)
    assert teacher_vade.use_turtle_teacher is False and teacher_vade.teacher_mode == "turtle"
    assert teacher_vade.include_nodes_view is True and teacher_vade.include_edges_view is False

    # DDP hygiene: fit_contrastive materializes lazy parameters BEFORE DDP wrap, and teacher_model disables ddp_shard
    import inspect
    fit_src = inspect.getsource(deepof.clustering.training.fit_contrastive)
    assert fit_src.index("_build_lazy_parameters(") < fit_src.index("model = DDP(")
    tm_src = inspect.getsource(deepof.clustering.teacher_model)
    assert tm_src.count("make_loader(") == tm_src.count("ddp_shard=False")


def test_contrastive_checkpoint_naming_and_prefetch_factor(tmp_path):
    """Contrastive saves global best_model_val.pth and clean epoch_<n>.pth snapshots; prefetch_factor=0 with
    num_workers>0 does not crash DataLoader."""
    utils = deepof.clustering.model_utils_new
    # prefetch_factor=0 with num_workers>0 resolves safely instead of raising ValueError/AssertionError
    T, N = 16, 4
    rng = np.random.default_rng(0)
    pre = {"v0": (rng.normal(size=(8, T, 3 * N)).astype(np.float32), rng.normal(size=(8, T, N)).astype(np.float32),
                  np.empty((0,)))}
    ds = deepof.clustering.dataset.BatchDictDataset(pre, str(tmp_path), "pf_", h5_chunk_len=4)
    loader_nw = ds.make_loader(batch_size=4, num_workers=2, prefetch_factor=0, iterable_for_h5=True)
    loader_zw = ds.make_loader(batch_size=4, num_workers=0, prefetch_factor=0, iterable_for_h5=True)
    assert loader_nw.prefetch_factor == 2
    assert loader_zw.prefetch_factor is None  # num_workers == 0 unchanged
    import inspect
    for fn in (
        deepof.clustering.teacher_model.extract_latents,
        deepof.clustering.teacher_model.fit_nodes_pca,
        deepof.clustering.teacher_model.extract_pca_edges_view,
    ):
        assert "prefetch_factor=0," not in inspect.getsource(fn)

    train_loader, val_loader, adjacency, meta_info = _tiny_setup()

    common_cfg = utils.CommonFitCfg(
        output_path=str(tmp_path), epochs=10, latent_dim=4, n_components=4,
        diag_max_batches=1, encoder_type="TCN", save_weights=True,
    )
    model_val, _, _, _ = deepof.clustering.training.fit_contrastive(
        train_loader=train_loader, val_loader=val_loader, preprocessed_train={}, adjacency_matrix=adjacency,
        meta_info=meta_info, common_cfg=common_cfg,
        teacher_cfg=utils.TurtleTeacherCfg(use_turtle_teacher=False),
        contrastive_cfg=utils.ContrastiveCfg(contrastive_window=12), writer=DummyWriter(),
        device=torch.device("cpu"),
    )
    assert isinstance(model_val, deepof.clustering.models_new.ContrastivePT)
    run_dir = tmp_path / "models" / "contrastive" / f"run_{common_cfg.run}"
    assert (run_dir / "best_model_val.pth").is_file()
    assert (run_dir / "epoch_9.pth").is_file()
    assert not list(run_dir.glob("best_model_val_*.pth"))
    assert "stage: best_val" in (run_dir / "best_model_val_info.txt").read_text()
    assert "stage: epoch_9" in (run_dir / "epoch_9_info.txt").read_text()


def test_best_checkpoint_view_projection_matches_weights(tmp_path):
    """load_best_checkpoints takes the view projection from the checkpoint it loads (weights and regression head of
    the same epoch, on the CPU), keeps the current one when nothing is loaded and ignores a path of None (a file of an
    earlier training in the same run folder); fit_contrastive returns model_val with the weights and the projection
    stored in best_model_val.pth."""
    utils = deepof.clustering.model_utils_new
    proj = lambda v: {"weight": torch.full((2, 3), float(v)), "bias": torch.full((2,), float(v)), "layout": None}

    def linear(value):
        m = torch.nn.Linear(3, 2)
        with torch.no_grad():
            m.weight.fill_(value)
        m.view_projection = proj(value)  # projection of the "last epoch"
        return m

    path = str(tmp_path / "best_model_val.pth")
    utils.save_model_info(path, stage="best_val", epoch=0, model=linear(2.0),
                          rebuild_spec={"view_projection": proj(2.0)})
    model_val, model_score = utils.load_best_checkpoints(linear(1.0), path, str(tmp_path / "none.pth"), "cpu", True)
    assert torch.all(model_val.weight == 2.0) and torch.all(model_val.view_projection["weight"] == 2.0)
    assert torch.all(model_score.weight == 1.0) and torch.all(model_score.view_projection["weight"] == 1.0)
    # save_weights=False or a path of None: weights and projection stay those of the last epoch (stale file ignored)
    for args in ((path, None, "cpu", False), (None, None, "cpu", True)):
        kept, _ = utils.load_best_checkpoints(linear(1.0), *args)
        assert torch.all(kept.weight == 1.0) and torch.all(kept.view_projection["weight"] == 1.0)
    if torch.cuda.is_available():  # map_location moves the stored projection to the GPU; readouts need it on the CPU
        on_gpu, _ = utils.load_best_checkpoints(linear(1.0).cuda(), path, None, torch.device("cuda"), True)
        assert on_gpu.weight.is_cuda and on_gpu.view_projection["weight"].device.type == "cpu"

    # End to end with the regression teacher (bottleneck readout): model_val == best_model_val.pth
    rng = np.random.default_rng(2)
    T, N_nodes, E = 12, 4, 3
    adj = np.zeros((N_nodes, N_nodes), dtype=np.float32)
    for u, v in ((0, 1), (1, 2), (2, 3)):
        adj[u, v] = adj[v, u] = 1.0
    mk = lambda n: (rng.normal(size=(n, T, N_nodes * 3)).astype(np.float32),
                    rng.normal(size=(n, T, E)).astype(np.float32),
                    rng.uniform(0, np.pi, size=(n, T, 2)).astype(np.float32))
    bps = ["Nose", "Center", "Spine_1", "Tail_base"]
    meta = {
        "node_columns": [(bp, c) for c in ("x", "y", "speed") for bp in bps],
        "edge_columns": [("Nose", "Center"), ("Center", "Spine_1"), ("Spine_1", "Tail_base")],
        "angle_columns": ["a0", "a1"], "frame_rate": 30.0, "window_step": 1, "node_channels": 3,
    }
    out = tmp_path / "e2e"
    m, _, _, _ = deepof.clustering.training.train_deepof_model(
        preprocessed_object=({"v0": mk(20), "v1": mk(20)}, {"v2": mk(12)}), adjacency_matrix=adj, meta_info=meta,
        model_name="Contrastive", encoder_type="TCN", latent_dim=8, epochs=3, batch_size=8,
        tcn_conv_filters=8, tcn_kernel_size=2, tcn_conv_stacks=1, tcn_conv_dilations=(1, 2),
        contrastive_window=6, aug_min_shift=1, aug_max_shift=1, aug_p_shift=0.5,
        aug_p_rot=0.0, aug_p_interp=0.0, aug_p_noise=0.0, aug_p_node_drop=0.0,
        predictive_weight=0.0, use_ddp=False, save_weights=True, random_seed=0,
        output_path=str(out), h5_dataset_folder=str(tmp_path / "h5"),
        use_turtle_teacher=True, teacher_mode="regression", regression_bottleneck_dim=8,
        include_nodes_view=False, include_edges_view=True, pca_edges_dim=2, include_angles_view=True,
        loss_space="bottleneck", contrastive_loss_function="softclt", contrastive_weight=0.25,
    )
    ckpt = torch.load(out / "models" / "contrastive" / "run_0" / "best_model_val.pth", map_location="cpu",
                      weights_only=False)
    stored = ckpt["rebuild_spec"]["view_projection"]
    assert m.view_projection["weight"].device.type == "cpu"
    for key in ("weight", "bias"):
        assert torch.equal(m.view_projection[key], stored[key].float())
    for key, value in stored["bottleneck"].items():
        assert torch.equal(m.view_projection["bottleneck"][key], value.float())
    for key, value in m.state_dict().items():
        assert torch.equal(value.cpu(), ckpt["state_dict"][key].cpu()), key


def test_short_windows_and_odd_latent_dim():
    """The interpolation augmentation works on windows of up to max_len + 1 frames (low frame rates), and the
    transformer decoder takes an odd latent_dim (fewer heads; IndexError / assertion error until 0.9.1)."""
    training = deepof.clustering.training
    for T in (3, 5, 9):
        x = torch.randn(32, T, 4, 3)
        out = training._augment_linear_interpolate_segments(x, None, min_len=3, max_len=8, p=1.0)
        assert out.shape == x.shape and torch.equal(out[:, 0], x[:, 0]) and torch.equal(out[:, -1], x[:, -1])
    x = torch.randn(32, 12, 4, 3)
    torch.manual_seed(0)
    long_window = training._augment_linear_interpolate_segments(x, None, min_len=3, max_len=8, p=1.0)
    assert not torch.equal(long_window, x)

    decoder = deepof.clustering.models_new.TFMDecoderPT((12, 10), latent_dim=5, num_heads=8)
    assert decoder.layers[0].num_heads == 5  # largest divisor of 4 * 5 up to 8
    assert deepof.clustering.models_new.TFMDecoderPT((12, 10), latent_dim=8, num_heads=8).layers[0].num_heads == 8


@pytest.mark.parametrize("model_name", ["vqvae", "vade", "contrastive"])
def test_load_0_9_0_checkpoints(model_name, tmp_path):
    """TCN models of deepof 0.9.0 (batch normalization layers bn1, bn2; no stored window length) load completely;
    recurrent and transformer models, whose networks have changed, raise an error that says so."""
    T, N, E = 30, 4, 3
    adjacency = np.eye(N, k=1, dtype=np.float32) + np.eye(N, k=-1, dtype=np.float32)
    spec = dict(model_name=model_name, x_shape=(T, N, 3), a_shape=(T, E, 1), adjacency_matrix=adjacency, latent_dim=4,
                n_components=3, encoder_type="TCN", use_gnn=True, interaction_regularization=0.0)
    kwargs = dict(input_shape=(T, N, 3), edge_feature_shape=(T, E, 1), adjacency_matrix=adjacency, latent_dim=4,
                  encoder_type="TCN", legacy_tcn=True, input_layout="legacy")
    if model_name == "contrastive":
        kwargs["window_len"] = T // 2
    else:
        kwargs["n_components"] = 3
    models = deepof.clustering.models_new
    model = {"vqvae": models.VQVAEPT, "vade": models.VaDEPT, "contrastive": models.ContrastivePT}[model_name](**kwargs)
    for block in model.modules():  # the TCN blocks of 0.9.0
        if isinstance(block, models.TemporalBlockPT):
            block.n1, block.n2 = (torch.nn.BatchNorm1d(block.conv2.out_channels, eps=1e-3) for _ in range(2))
    window = T // 2 if model_name == "contrastive" else T
    x, a = torch.randn(16, window, N, 3), torch.rand(16, window, E, 1)
    model.train()
    with torch.no_grad():
        model.encoder(x, a)  # running statistics that differ from the initial ones
        expected = model.eval().encoder(x, a)
    state = {re.sub(r"(tcn\.blocks\.\d+)\.n([12])\.", r"\1.bn\2.", key): value for key, value in model.state_dict().items()
             if key not in ("vq_layer.code_variance", "vq_layer.ema_count", "vq_layer.ema_sum")}
    assert any(".bn1.running_mean" in key for key in state)
    path = str(tmp_path / "old.pth")
    torch.save(dict(state_dict=state, rebuild_spec=spec), path)

    load = deepof.clustering.model_utils_new.load_model_from_ckpt
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded, _, _, report = load(path, device=torch.device("cpu"), print_info=False)
    assert not report["missing"] and not report["unexpected"]
    if model_name == "contrastive":
        assert loaded.window_size == T // 2
    with torch.no_grad():
        embedding = loaded.encoder(x, a)
        assert torch.equal(embedding, expected)
        if model_name == "vqvae":  # soft counts of 0.9.0: normalized inverse squared distances
            similarity = torch.cdist(embedding, loaded.vq_layer.codebook.T) ** -4.0
            _, soft_counts = loaded.vq_layer(embedding, return_losses=False)
            assert torch.allclose(soft_counts, similarity / similarity.sum(1, keepdim=True), atol=1e-3)

    for encoder_type in ("recurrent", "transformer"):
        torch.save(dict(state_dict=state, rebuild_spec={**spec, "encoder_type": encoder_type}), path)
        with pytest.raises(RuntimeError, match="deepof 0.9.0"):
            load(path, device=torch.device("cpu"), print_info=False)

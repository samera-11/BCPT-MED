#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BCPT-Med: frozen multi-view features, centroid-initialized residual fused head.
Use --split val for development and --fused-head mlp for the matched control.
Transductive outputs are isolated by split, architecture and experiment tag.
Model selection uses unlabeled data. See --help for offline run options."""
from __future__ import annotations

import argparse
import datetime as _datetime
import importlib.util
import os
import shutil
import socket
import sys
import traceback
import zipfile
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("BCPT_PROJECT_ROOT", str(_SCRIPT_DIR))
os.environ.setdefault("BCPT_DATA_ROOT", str(_SCRIPT_DIR / "medmnist_data"))
os.environ.setdefault("BCPT_FEATURE_CACHE", str(_SCRIPT_DIR / "bcpt_med_feature_cache"))
os.environ.setdefault("BCPT_RESULTS_DIR", str(_SCRIPT_DIR / "results"))
os.environ.setdefault("TORCH_HOME", str(_SCRIPT_DIR / "model_cache" / "torch"))
os.environ.setdefault("HF_HOME", str(_SCRIPT_DIR / "model_cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(_SCRIPT_DIR / "model_cache" / "huggingface" / "hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
IS_COLAB = False
EXCLUDED_DATASETS = frozenset({"pathmnist"})
ENABLED_DATASETS = ["bloodmnist", "dermamnist", "tissuemnist", "organamnist"]

def _parse_seeds(spec: str) -> list[int]:
    result = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not result or len(result) != len(set(result)) or min(result) < 0:
        raise argparse.ArgumentTypeError("--seeds must be unique non-negative integers (e.g. 0,1,2,3,4)")
    return result

def _cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run label-free BCPT-Med on four existing 224px MedMNIST+ archives (never PathMNIST)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--split", choices=("val", "test"), default="val",
                   help="transductive cohort split; val is the development default")
    p.add_argument("--fused-head", choices=("residual", "mlp"), default="residual",
                   help="both heads use the same outer-seed augmented anchor")
    p.add_argument("--mode", choices=("run", "check", "status", "compare", "self-test", "prepare-features", "smoke"),
                   default="run", help="run = all four clean datasets; check = no training/download")
    p.add_argument("--datasets", nargs="+", choices=ENABLED_DATASETS,
                   default=ENABLED_DATASETS.copy(), help="which of the four datasets to run")
    p.add_argument("--seeds", type=_parse_seeds, default=[0,1,2,3,4],
                   help="outer seed IDs, comma-separated")
    p.add_argument("--candidates", type=int, default=5, help="independent candidate heads per seed")
    p.add_argument("--epochs", type=int, default=60, help="epochs per candidate head")
    p.add_argument("--batch-size", type=int, default=512, help="head training batch size")
    p.add_argument("--feature-batch-size", type=int, default=64, help="foundation encoder batch size; reduce if GPU OOM")
    p.add_argument("--workers", type=int, default=0, help="image-extraction DataLoader workers")
    p.add_argument("--log-every", type=int, default=5, help="print epoch metrics every N epochs")
    p.add_argument("--data-root", type=Path, default=None, help="override ~/sam/medmnist_data")
    p.add_argument("--feature-cache", type=Path, default=None, help="override ~/sam/bcpt_med_feature_cache")
    p.add_argument("--results-dir", type=Path, default=None, help="override ~/sam/results")
    p.add_argument("--allow-cpu", action="store_true", help="only for debugging; full study requires CUDA for reasonable speed")
    p.add_argument("--long-tail", action="store_true", help="also run IR10/50/100 for BloodMNIST")
    p.add_argument("--experimental-tag", type=str, default="", help="isolate non-paper configurations under tag_<name>")
    p.add_argument("--fusion-mode", choices=("fixed", "auto"), default="fixed",
                   help="unlabeled geometry-only fusion selection, or fixed weights")
    p.add_argument("--spectral-weight", type=float, default=0.25,
                   help="spectral embedding share of fused squared norm; 0 disables it")
    p.add_argument("--dino-weight", type=float, default=0.5,
                   help="DINOv2 relative fusion weight; BiomedCLIP receives 1 minus this")
    p.add_argument("--xview-min-vote", type=float, default=1.0,
                   help="minimum fraction of aligned teachers with same hard assignment")
    p.add_argument("--xview-min-neighbor-purity", type=float, default=0.35,
                   help="minimum consensus-graph neighborhood pseudo-label purity")
    p.add_argument("--xview-min-cluster-coverage", type=float, default=0.08,
                   help="minimum attempted reliable coverage in each predicted cluster")
    p.add_argument("--student-self-labels", action="store_true",
                   help="ablation: use student rather than EMA teacher self targets")
    p.add_argument("--lambda-xview", type=float, default=0.0,
                   help="confidence-aware cross-view distillation coefficient; 0 disables it")
    p.add_argument("--prediction-mode", choices=("consensus", "selected"),
                   default="consensus", help="aligned multi-head consensus or one selected head")
    p.add_argument("--no-baseline-candidates", action="store_true",
                   help="disable augmented/spectral safeguard candidates")
    p.add_argument("--ema-half-life", type=float, default=5.0,
                   help="EMA half-life in epochs; 0 preserves V3 fixed per-minibatch EMA")
    p.add_argument("--keep-trivial-spectral", action="store_true",
                   help="retain the leading trivial eigenvector on connected graphs (V3 behavior)")
    p.add_argument("--fusion-auto-n-init", type=int, default=5,
                   help="k-means initializations for the primary auto-fusion restart")
    p.add_argument("--no-split-merge", action="store_true",
                   help="ablation: disable conductance-guided split–merge")
    p.add_argument("--no-anchor-retention", action="store_true",
                   help="ablation: disable the anchor-retention loss")
    p.add_argument("--verify-md5", action="store_true", help="verify full archives with MD5 (reads 7.9 GB)")
    return p.parse_args()

if __name__ == "__main__" and any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    _cli()

# Globals used by the original notebook's experiment/manifest functions.
RUN_QUICK_TEST = False
RUN_PREPARE_FEATURES = False
RUN_PAPER_EXPERIMENTS = True
RUN_LONG_TAIL_EXPERIMENTS = False
RUN_INDUCTIVE_EXPERIMENTS = False
RUN_ABLATIONS = False
RUN_FULL_SENSITIVITY = False
PRIMARY_DATASETS = ["bloodmnist"]
EXTENDED_DATASETS = ["dermamnist", "tissuemnist", "organamnist"]
ALL_PAPER_DATASETS = PRIMARY_DATASETS + EXTENDED_DATASETS
SELECTED_PAPER_DATASETS = ALL_PAPER_DATASETS.copy()
LONG_TAIL_IRS = [10.0, 50.0, 100.0]
PAPER_SEEDS = [0, 1, 2, 3, 4]
PAPER_CANDIDATES = 5
REQUIRE_CUDA_FOR_PAPER = True

class _Tee:
    """Duplicate existing print/traceback streams to an on-disk log."""
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile
    def write(self, s):
        self.stream.write(s)
        self.logfile.write(s)
        self.logfile.flush()
        return len(s)
    def flush(self):
        self.stream.flush()
        self.logfile.flush()
    def isatty(self):
        return False
    def __getattr__(self, key):
        return getattr(self.stream, key)

_LOG_FH = None

def setup_logging(project: Path) -> Path:
    global _LOG_FH
    log_dir = project / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = _datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = log_dir / f"bct_{timestamp}_{os.getpid()}.log"
    _LOG_FH = filename.open("a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, _LOG_FH)
    sys.stderr = _Tee(sys.stderr, _LOG_FH)
    return filename

def stamp(message: str) -> None:
    print(f"[{_datetime.datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)




# ===== Original BCT_sim_fixed notebook, code cell 07 =====
import os
import sys
import gc
import json
import math
import time
import copy
import random
import warnings
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    f1_score,
    balanced_accuracy_score,
    recall_score,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("[RUNTIME] PyTorch:", torch.__version__)
print("[RUNTIME] CUDA available:", torch.cuda.is_available())
print("[RUNTIME] Device:", DEVICE)
if DEVICE.type == "cuda":
    print("[RUNTIME] GPU:", torch.cuda.get_device_name(0))
    print("[RUNTIME] GPU memory GiB:",
          round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2))
else:
    print("[RUNTIME] No CUDA GPU detected. Select an NVIDIA-equipped server, or use --allow-cpu (slow).")

@dataclass
class BCPTConfig:
    # Main protocol (paper)
    epochs: int = 60
    batch_size: int = 512
    k_nn: int = 20
    nbr_per_anchor: int = 10
    spectral_dim: Optional[int] = None  # Set to K at runtime (m = K)
    ema_momentum: float = 0.996
    ot_epsilon: float = 0.07
    sinkhorn_iters: int = 40
    rho_start: float = 0.35
    rho_end: float = 0.95
    rho_warmup_fraction: float = 0.70
    lambda_ot_max: float = 0.35
    lambda_ot_warmup_fraction: float = 0.35
    lambda_anchor_start: float = 0.30
    lambda_anchor_end: float = 0.05

    # Head / optimizer settings
    hidden_dim: int = 512
    fused_head: str = "residual"
    data_split: str = "val"
    projection_dim: int = 128
    head_dropout: float = 0.10
    feature_dropout: float = 0.05
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0

    # Loss coefficients in Eq. (21)
    lambda_sep: float = 0.50
    lambda_floor: float = 3.0
    floor_scale: float = 0.35
    beta: float = 0.60

    # Credal marginal
    marginal_ema: float = 0.90
    marginal_floor_fraction: float = 0.01
    minimum_radius_fraction: float = 0.02
    sampling_radius_multiplier: float = 2.0

    # Partial transport / rejection
    cost_cap: float = 20.0
    self_label_start_fraction: float = 0.45
    self_label_weight: float = 0.25
    self_label_confidence_base: float = 0.90
    self_label_tail_relaxation: float = 0.15
    self_label_neighbor_purity: float = 0.50
    self_label_reliability: float = 0.50
    self_label_acceptance: float = 0.50

    # Confidence-aware cross-view teacher -> fused-student distillation.
    # Default zero preserves the original BCPT-Med objective exactly.
    lambda_xview: float = 0.0
    xview_warmup_fraction: float = 0.15
    xview_temperature: float = 0.70
    xview_min_confidence: float = 0.60
    xview_min_agreement: float = 0.60
    xview_min_graph_agreement: float = 0.35
    # New reliability checks are label-free: view hard-vote and graph-neighbor purity.
    xview_min_vote_fraction: float = 1.0
    xview_min_neighbor_purity: float = 0.35
    # Within each *predicted* cluster, admit reliable candidates first, allowing
    # a small confidence relaxation for clusters underrepresented in distillation.
    xview_min_cluster_coverage: float = 0.08
    xview_tail_confidence_relax: float = 0.10
    xview_balance_power: float = 0.50
    xview_balance_cap: float = 3.0
    self_labels_from_teacher: bool = True

    # Feature fusion. 0.50 and (0.5, 0.5) reproduce the old representation.
    spectral_weight: float = 0.25
    view_weights: Tuple[float, float] = (0.5, 0.5)
    fusion_mode: str = "fixed"  # fixed | auto (uses only image features)
    fusion_auto_n_init: int = 5

    # V4 label-free output selection. "selected" + no baselines + peer weight
    # 0.05 reproduces the V3 ranking rule (before other V4 changes).
    prediction_mode: str = "consensus"  # consensus | selected
    use_baseline_candidates: bool = True
    selection_peer_weight: float = 0.20
    selection_view_graph_weight: float = 0.25
    selection_original_margin_weight: float = 0.50

    # Anchor and split–merge
    anchor_n_init: int = 30
    view_kmeans_n_init: int = 10
    anchor_weight_tail_power: float = 0.50
    split_merge_start_fraction: float = 0.30
    split_merge_end_fraction: float = 0.70
    split_merge_interval: int = 5
    split_merge_eta: float = 0.50

    # Runtime / logging
    knn_chunk_size: int = 512
    approximate_knn_threshold: int = 20000
    faiss_hnsw_m: int = 32
    faiss_ef_search: int = 128
    feature_batch_size: int = 64
    num_workers: int = 0
    log_every: int = 5
    # Experimentally inspect (never silently ignore) numerical constraint residuals
    transport_tolerance: float = 1e-6
    solver_max_extra_iters: int = 600
    # Leave-one-out experimental controls. Defaults define COMPLETE BCPT-Med.
    marginal_mode: str = "envelope"  # envelope | shared_teacher | point
    transport_mode: str = "interval"  # interval | midpoint_projected
    reject_mode: str = "reliability"   # reliability | constant | none
    use_spectral_input: bool = True
    use_split_merge: bool = True
    use_anchor_retention: bool = True
    use_selection_gate: bool = False
    use_anchor_nmi_gate: bool = False  # base-style add-back, threshold below
    anchor_nmi_threshold: float = 0.60
    use_anchor_blend: bool = False  # add-back: 90% head, 10% original anchor
    use_batch_slack: bool = True
    # None preserves V3 fixed per-minibatch EMA; otherwise the half-life is
    # measured in epochs so datasets with different batch counts behave alike.
    ema_half_life_epochs: Optional[float] = 5.0
    # Remove only the leading eigenvector, and only for a connected graph.
    spectral_drop_trivial: bool = True
    cluster_count_offset: int = 0  # explicit K misspecification test
    run_tag: str = ""  # distinct folder for sensitivity sweeps

CFG = BCPTConfig()


def _config_json_safe(cfg: BCPTConfig) -> Dict[str, Any]:
    """Match persisted JSON representation (tuples become lists on disk)."""
    return json.loads(json.dumps(asdict(cfg)))


# Four enabled cohorts. PathMNIST is explicitly omitted from every data path.
# These identifiers match MedMNIST metadata.
DATASETS = ["bloodmnist", "dermamnist", "tissuemnist", "organamnist"]
assert all(ds not in EXCLUDED_DATASETS for ds in DATASETS)
OUTER_SEEDS = [0, 1, 2, 3, 4]
CANDIDATE_HEADS = 5

# Existing ~/sam installations are detected automatically; all destinations
# can be overridden without editing this notebook.
PROJECT_ROOT = Path(os.environ["BCPT_PROJECT_ROOT"]).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("BCPT_DATA_ROOT", str(PROJECT_ROOT / "medmnist_data"))).expanduser()
FEATURE_CACHE = Path(os.environ.get("BCPT_FEATURE_CACHE", str(PROJECT_ROOT / "bcpt_med_feature_cache"))).expanduser()
OUTPUT_ROOT = Path(os.environ.get("BCPT_RESULTS_DIR", str(PROJECT_ROOT / "results"))).expanduser()
for directory in (FEATURE_CACHE, OUTPUT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)
print(f"Paper results directory: {OUTPUT_ROOT.resolve()}")
print(f"Dataset source directory: {DATA_ROOT.resolve()}")
print(f"Persistent feature-cache directory: {FEATURE_CACHE.resolve()}")
if IS_COLAB:
    # Torch Hub honors TORCH_HOME (set before importing torch in the setup cell).
    # Explicitly set its directory in case a previous Colab import cached it.
    torch.hub.set_dir(str(Path(os.environ["TORCH_HOME"]) / "hub"))
    print("Torch Hub cache:", torch.hub.get_dir())

IMAGE_SIZE = 224
DINO_MODEL_NAME = "dinov2_vitb14"
BIOMEDCLIP_HF_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

PROVISIONAL_CHOICES = {
    "graph_agreement_a_i": "sqrt(mean pairwise kNN Jaccard * mean rescaled local cosine quality)",
    "initial_EMA_histograms": "uniform 1/K for fused and all view sources",
    "multi-head_fallback": "if all heads fail, return the original anchor with the highest Eq. (20) utility among candidate runs",
    "view_graph_weights": "row-normalized (1 + cosine_similarity) / 2 on reciprocal edges",
    "empty_reciprocal_row_fallback": "first-view directed kNN with row-normalized positive cosine weights",
    "beta": CFG.beta,
    "C_max": CFG.cost_cap,
    "T_sm_epochs": CFG.split_merge_interval,
    "L_sep": "mean squared positive off-diagonal cosine similarity between prototypes",
    "L_floor": "sum ReLU(floor_scale * lower_marginal - batch_mean_probability)",
    "L_self": "0.25 * (mean CE for two dropout views), gated by configured confidence/purity/reliability/acceptance thresholds",
    "sinkhorn_solver": "KL-Dykstra alternating projections with log stabilization; residual-checked extra iterations are recorded",
    "js_divergence_normalizer": "log(2) (two augmentations)",
    "source_ema_indexing": "view-native EMA histograms; Hungarian alignment applied after EMA",
    "cross_view_distillation": {
        "default_enabled": False,
        "loss": "confidence-weighted, Hungarian-aligned teacher consensus -> fused student KL",
        "warmup_fraction": CFG.xview_warmup_fraction,
        "temperature": CFG.xview_temperature,
        "minimum_consensus_confidence": CFG.xview_min_confidence,
        "minimum_inter_view_agreement": CFG.xview_min_agreement,
        "minimum_graph_agreement": CFG.xview_min_graph_agreement,
        "v3_additions": "independent hard-vote, neighbor-purity, class-coverage, temporal-weight reliability",
    },
    "v3_feature_fusion": {
        "mode": CFG.fusion_mode,
        "view_weights": CFG.view_weights,
        "spectral_weight": CFG.spectral_weight,
        "auto_selection": "unlabeled graph agreement + original-view centroid margin + restart stability",
        "no_test_label_selection": True,
    },
    "v4_output_selection": {
        "prediction_mode": CFG.prediction_mode,
        "baseline_candidates": CFG.use_baseline_candidates,
        "consensus": "uniform mean after Hungarian alignment to the maximum-peer-NMI medoid",
        "independent_terms": "per-view graph agreement and original frozen-view centroid margins",
        "ema_half_life_epochs": CFG.ema_half_life_epochs,
        "spectral_drop_trivial": CFG.spectral_drop_trivial,
        "no_ground_truth_labels": True,
    },
    "self_label_thresholds": {
        "confidence_base": CFG.self_label_confidence_base,
        "tail_relaxation": CFG.self_label_tail_relaxation,
        "neighbor_purity": CFG.self_label_neighbor_purity,
        "reliability": CFG.self_label_reliability,
        "accepted_mass": CFG.self_label_acceptance,
    },
}
print("Configuration loaded.")
print(json.dumps(PROVISIONAL_CHOICES, indent=2))



# ===== Original BCT_sim_fixed notebook, code cell 09 =====
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic kernels are preferable for reproducibility; set to False
    # only if strict reproducibility is not required and speed is critical.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)

def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    true_ids = np.unique(y_true)
    pred_ids = np.unique(y_pred)
    contingency = np.zeros((len(pred_ids), len(true_ids)), dtype=np.int64)
    pred_map = {v: i for i, v in enumerate(pred_ids)}
    true_map = {v: i for i, v in enumerate(true_ids)}
    for p, t in zip(y_pred, y_true):
        contingency[pred_map[p], true_map[t]] += 1
    rows, cols = linear_sum_assignment(-contingency)
    mapping = {int(pred_ids[r]): int(true_ids[c]) for r, c in zip(rows, cols)}
    matched = contingency[rows, cols].sum()
    return float(matched / max(1, len(y_true))), mapping

def evaluate_clustering(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    acc, mapping = clustering_accuracy(y_true, y_pred)
    majority = int(np.bincount(y_true).argmax())
    y_mapped = np.asarray([mapping.get(int(p), majority) for p in y_pred], dtype=int)
    labels = np.unique(y_true)
    recalls = recall_score(y_true, y_mapped, labels=labels, average=None, zero_division=0)
    out = {
        "ACC": acc,
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "MacroF1": float(f1_score(y_true, y_mapped, average="macro", zero_division=0)),
        "BalancedACC": float(balanced_accuracy_score(y_true, y_mapped)),
        "WorstClassRecall": float(np.min(recalls)) if len(recalls) else 0.0,
        "RareClassRecall": float(recalls[np.argmin(np.bincount(y_true)[labels])]) if len(recalls) else 0.0,
    }
    for label, value in zip(labels, recalls):
        out[f"Recall_class_{int(label)}"] = float(value)
    return out

def summarize_results(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metric_cols = [
        c for c in df.columns
        if c not in {"dataset", "experiment", "seed", "method", "fallback",
                     "selected_head", "selected_source_head", "robust_selection_score"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    summary = []
    if "experiment" not in df.columns:
        df["experiment"] = "unspecified"
    for (dataset, experiment, method), group in df.groupby(["dataset", "experiment", "method"]):
        row = {
            "dataset": dataset, "experiment": experiment,
            "method": method, "n_runs": len(group)
        }
        for col in metric_cols:
            row[f"{col}_mean"] = group[col].mean()
            row[f"{col}_std"] = group[col].std(ddof=1) if len(group) > 1 else 0.0
        summary.append(row)
    return pd.DataFrame(summary)



# ===== Original BCT_sim_fixed notebook, code cell 11 =====
import os
import gc
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 1. PATHS CONFIGURED IN CELL 2 (never reset them here)
# ============================================================
# DATA_ROOT, FEATURE_CACHE, OUTPUT_ROOT, DATASETS, IMAGE_SIZE and encoder IDs
# originate in the configuration cell and can be overridden by environment.

# ============================================================
# 2. VERIFY EXISTING DATASET FILES
# ============================================================

def verify_local_dataset(name, image_size=224):
    if str(name).lower() in EXCLUDED_DATASETS:
        raise ValueError("PathMNIST is explicitly excluded; do not access its 11.76 GiB archive.")
    if str(name).lower() not in DATASETS:
        raise ValueError(f"Dataset {name!r} is not enabled; allowed datasets: {DATASETS}")
    file_path = DATA_ROOT / f"{name}_{image_size}.npz"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset missing: {file_path}\n"
            "Place the existing 224px MedMNIST .npz archive in DATA_ROOT "
            f"({DATA_ROOT}). Automatic dataset downloads are disabled."
        )

    required_keys = {
        f"{split}_{kind}.npy"
        for split in ("train", "val", "test")
        for kind in ("images", "labels")
    }

    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            available = set(archive.namelist())
            missing = required_keys - available

            if missing:
                raise ValueError(
                    f"{file_path.name} is missing arrays: "
                    f"{sorted(missing)}"
                )

    except (zipfile.BadZipFile, EOFError) as exc:
        raise RuntimeError(
            f"Invalid or incomplete dataset: {file_path}\n"
            "The earlier download may have been interrupted. "
            "Resume or re-download this file."
        ) from exc

    size_gb = file_path.stat().st_size / (1024 ** 3)

    print(
        f"[FOUND] {file_path.name} | "
        f"{size_gb:.2f} GiB | ZIP structure OK"
    )

    return file_path



# ============================================================
# 3. IMAGE-ONLY WRAPPER
# ============================================================

class ImageOnlyDataset(Dataset):

    def __init__(self, medmnist_dataset):
        self.dataset = medmnist_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]

        image = (
            item[0]
            if isinstance(item, (tuple, list))
            else item
        )

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        return image.convert("RGB")


# ============================================================
# 4. LOAD PRETRAINED DINOv2
# ============================================================

OFFLINE_MODELS = PROJECT_ROOT / "model_cache" / "offline"
DINO_REPO = OFFLINE_MODELS / "dinov2"
DINO_WEIGHTS = OFFLINE_MODELS / "dinov2_vitb14_pretrain.pth"
BIOMED_WEIGHTS = OFFLINE_MODELS / "open_clip_pytorch_model.bin"
BIOMED_CONFIG = OFFLINE_MODELS / "open_clip_config.json"


def _require_offline_file(path: Path, name: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing offline {name}: {path}\n"
            "Download that pretrained encoder asset on your Windows laptop and "
            "transfer it to ~/sam/model_cache/offline/. "
            "This server script never attempts an internet download."
        )


def _load_dinov2(device: torch.device):
    """Build the official DINOv2 ViT-B/14 from local source and STRICTLY load weights."""
    _require_offline_file(DINO_REPO / "dinov2" / "hub" / "backbones.py", "DINOv2 source")
    _require_offline_file(DINO_WEIGHTS, "DINOv2 ViT-B/14 weights")
    print(f"[MODEL] DINOv2 local source: {DINO_REPO}", flush=True)
    print(f"[MODEL] DINOv2 checkpoint: {DINO_WEIGHTS} ({DINO_WEIGHTS.stat().st_size / 1e6:.1f} MB)", flush=True)
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    if str(DINO_REPO) not in sys.path:
        sys.path.insert(0, str(DINO_REPO))
    from dinov2.hub.backbones import dinov2_vitb14
    model = dinov2_vitb14(pretrained=False)
    state_dict = torch.load(str(DINO_WEIGHTS), map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model = model.eval().to(device)
    print("[MODEL] DINOv2 official pretrained ViT-B/14 ready (offline, strict checkpoint load)", flush=True)
    return model


class _BiomedCLIPVisualEncoder(nn.Module):
    """Only the BiomedCLIP image tower; matches OpenCLIP's encode_image pathway."""
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def encode_image(self, images):
        return self.visual(images)


def _load_biomedclip(device: torch.device):
    """Load official pretrained BiomedCLIP visual tower without HF/text downloads."""
    _require_offline_file(BIOMED_CONFIG, "BiomedCLIP model config")
    _require_offline_file(BIOMED_WEIGHTS, "BiomedCLIP pretrained checkpoint")
    print(f"[MODEL] BiomedCLIP checkpoint: {BIOMED_WEIGHTS} ({BIOMED_WEIGHTS.stat().st_size / 1e6:.1f} MB)", flush=True)
    import open_clip
    from open_clip.timm_model import TimmModel
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    with BIOMED_CONFIG.open("r", encoding="utf-8") as fh:
        config = json.load(fh)
    model_cfg = config["model_cfg"]
    vision_cfg = model_cfg["vision_cfg"]
    visual = TimmModel(
        model_name=vision_cfg["timm_model_name"],
        embed_dim=model_cfg["embed_dim"],
        image_size=vision_cfg.get("image_size", 224),
        pool=vision_cfg.get("timm_pool", "avg"),
        proj=vision_cfg.get("timm_proj", "linear"),
        pretrained=False,
    )
    state = torch.load(str(BIOMED_WEIGHTS), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    visual_state = {name[len("visual."):]: param
                    for name, param in state.items()
                    if isinstance(name, str) and name.startswith("visual.")}
    if not visual_state:
        raise RuntimeError("BiomedCLIP checkpoint contains no 'visual.' state-dict entries")
    visual.load_state_dict(visual_state, strict=True)
    model = _BiomedCLIPVisualEncoder(visual).eval().to(device)
    preprocess_cfg = config["preprocess_cfg"]
    size = vision_cfg.get("image_size", 224)
    if isinstance(size, (tuple, list)):
        size = size[0]
    preprocess = transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=preprocess_cfg["mean"], std=preprocess_cfg["std"]),
    ])
    print("[MODEL] BiomedCLIP pretrained visual tower ready (offline, strict checkpoint load)", flush=True)
    return model, preprocess


# ============================================================
# 6. DINOv2 IMAGE PREPROCESSING
# ============================================================

def _dino_transform(image_size: int):

    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    return transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])


# ============================================================
# 7. EXTRACT FOUNDATION MODEL FEATURES
# ============================================================

@torch.no_grad()
def extract_encoder_view(
    dataset,
    encoder_name: str,
    device: torch.device,
    image_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 0
) -> np.ndarray:

    loader = DataLoader(
        ImageOnlyDataset(dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: batch
    )

    if encoder_name == "dinov2":

        model = _load_dinov2(device)
        preprocess = _dino_transform(image_size)

        def encode(batch):
            return model(batch)

    elif encoder_name == "biomedclip":

        model, preprocess = _load_biomedclip(device)

        def encode(batch):
            return model.encode_image(batch)

    else:
        raise ValueError(
            "encoder_name must be 'dinov2' or 'biomedclip'"
        )

    features = []
    use_amp = device.type == "cuda"

    try:
        for step, images in enumerate(loader, start=1):

            batch = torch.stack([
                preprocess(im) for im in images
            ]).to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):
                output = encode(batch)

            output = output.float()

            if output.ndim > 2:
                output = output.flatten(1)

            features.append(
                output.cpu().numpy().astype(np.float32)
            )

            if step % 20 == 0 or step == len(loader):
                processed = min(
                    step * batch_size,
                    len(dataset)
                )

                print(
                    f"[{encoder_name}] "
                    f"{processed}/{len(dataset)} images"
                )

        if not features:
            raise ValueError("Dataset contains no images.")

        result = l2_normalize_np(
            np.concatenate(features, axis=0)
        )

        return result

    finally:
        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

        gc.collect()


# ============================================================
# 8. LOAD LOCAL MEDMNIST DATA AND EXTRACT BOTH VIEWS
# ============================================================

def load_medmnist_views(
    dataset_name: str,
    split: str = "test",
    image_size: int = IMAGE_SIZE,
    device: torch.device = DEVICE
):
    """Use existing Drive/local NPZ, and avoid loading images on cache hits.

    Reads only the small labels member from NPZ for post-hoc metrics. If the
    frozen-view features already exist on Drive, never instantiate MedMNIST's
    image dataset; that avoids decompressing large 224px training arrays on
    every resumed seed and reduces Colab RAM demand. No dataset downloading.
    """
    import io
    import medmnist
    from medmnist import INFO

    name = dataset_name.lower()
    if name not in DATASETS or name not in INFO:
        raise ValueError(f"Unknown or disabled MedMNIST cohort: {name}")
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val', or 'test'")

    archive_path = verify_local_dataset(name, image_size)
    info = INFO[name]
    k = len(info["label"])
    # Labels are reserved for assessment only, not encoder input or training.
    with zipfile.ZipFile(archive_path, "r") as archive:
        with archive.open(f"{split}_labels.npy") as member:
            labels_for_evaluation_only = (
                np.load(io.BytesIO(member.read()), allow_pickle=False)
                  .reshape(-1).astype(np.int64)
            )
    n = len(labels_for_evaluation_only)
    print(f"[DATA] {name}/{split}: {n} samples, {k} classes; dataset archive={archive_path}")

    encoder_names = ("dinov2", "biomedclip")
    cached_views = {}
    for encoder_name in encoder_names:
        cache_path = FEATURE_CACHE / f"{name}_{split}_{encoder_name}_{image_size}.npz"
        if not cache_path.is_file():
            continue
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                X = np.asarray(cache["features"], dtype=np.float32)
            if X.ndim != 2 or X.shape[0] != n or X.shape[1] < 2:
                raise ValueError(f"Unexpected cached feature shape {X.shape}; expected {n} rows")
            if not np.isfinite(X).all():
                raise ValueError("Non-finite cached values")
            cached_views[encoder_name] = l2_normalize_np(X)
            print(f"[CACHE HIT] {name}/{split}/{encoder_name}: {X.shape}")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
            print(f"[CACHE INVALID] {cache_path}: {e}; re-extracting view")

    missing_views = [encoder for encoder in encoder_names if encoder not in cached_views]
    if missing_views:
        # MedMNIST reads only the requested split. Train splits can be much
        # larger than Colab's RAM: use a high-RAM runtime for inductive studies.
        DatasetClass = getattr(medmnist, info["python_class"])
        print(f"[DATA] Loading image arrays for missing views: {missing_views}")
        med_dataset = DatasetClass(split=split, transform=None,
                                   download=False, size=image_size,
                                   root=str(DATA_ROOT))
        if len(med_dataset) != n:
            raise RuntimeError("Labels and image count disagree in the dataset archive")
        try:
            for encoder_name in missing_views:
                print(f"[EXTRACT] {name}/{split}: {encoder_name} (offline pretrained weights)")
                X = extract_encoder_view(
                    med_dataset, encoder_name, device, image_size=image_size,
                    batch_size=CFG.feature_batch_size, num_workers=CFG.num_workers
                )
                if X.ndim != 2 or X.shape[0] != n or not np.isfinite(X).all():
                    raise RuntimeError(f"Invalid extracted {encoder_name} features")
                cache_path = FEATURE_CACHE / f"{name}_{split}_{encoder_name}_{image_size}.npz"
                temp_path = cache_path.with_name(cache_path.stem + ".staging.npz")
                np.savez_compressed(temp_path, features=X)
                os.replace(temp_path, cache_path)
                print(f"[SAVED ON DRIVE/LOCAL] {cache_path} {X.shape}")
                cached_views[encoder_name] = l2_normalize_np(X)
        finally:
            del med_dataset
            gc.collect()

    view_arrays = [cached_views[name] for name in encoder_names]
    print(f"[READY] {name}/{split}: {len(view_arrays)} frozen views, {n} images")
    return view_arrays, labels_for_evaluation_only, k, info


# ============================================================
# 9. CONFIRM DATASET STATUS
# ============================================================

print("\n" + "=" * 55)
print("BCPT-MED DATA LOADER INITIALIZED")
print("=" * 55)
print("Dataset directory:", DATA_ROOT)
print("Image resolution:", IMAGE_SIZE)
print("Configured datasets:", DATASETS)
print("Dataset downloads: ALWAYS DISABLED (Google Drive or existing local files)")
print("Feature cache:", FEATURE_CACHE)
print("Device:", DEVICE)
print("=" * 55)
print("Local archives are checked only when a dataset run is requested.")
print("A missing dataset will produce an explicit FileNotFoundError.")
print("Run the experiment cell to load images")
print("and extract or reuse cached features.")




# ===== Original BCT_sim_fixed notebook, code cell 13 =====
def cosine_knn(X: np.ndarray, k: int, chunk_size: int = 512,
               device: torch.device = DEVICE):
    X_np = l2_normalize_np(X)
    n, dim = X_np.shape
    k = min(int(k), n - 1)

    # Large inductive training splits can exceed 20k samples. Use HNSW when
    # FAISS is available; otherwise fall back to exact chunked cosine search.
    if n >= CFG.approximate_knn_threshold:
        try:
            import faiss
            index = faiss.IndexHNSWFlat(dim, CFG.faiss_hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = CFG.faiss_ef_search
            index.add(X_np.astype(np.float32))
            values, indices = index.search(X_np.astype(np.float32), min(k + 2, n))
            all_idx = np.empty((n, k), dtype=np.int64)
            all_sim = np.empty((n, k), dtype=np.float32)
            for i in range(n):
                keep = [(int(j), float(s)) for j, s in zip(indices[i], values[i])
                        if int(j) >= 0 and int(j) != i]
                keep = keep[:k]
                if len(keep) < k:
                    raise RuntimeError("HNSW returned too few non-self neighbors")
                all_idx[i] = [j for j, _ in keep]
                all_sim[i] = [s for _, s in keep]
            print(f"[kNN] FAISS HNSW approximate search: N={n}, k={k}")
            return all_idx, all_sim
        except ImportError:
            warnings.warn(
                f"N={n} exceeds the approximate-kNN threshold but FAISS is unavailable; "
                "falling back to exact chunked cosine search. Install faiss-cpu for HNSW."
            )

    X_t = torch.as_tensor(X_np, dtype=torch.float32, device=device)
    all_idx = np.empty((n, k), dtype=np.int64)
    all_sim = np.empty((n, k), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sims = X_t[start:end] @ X_t.T
            rows = torch.arange(start, end, device=device)
            sims[torch.arange(end - start, device=device), rows] = -2.0
            values, indices = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
            all_idx[start:end] = indices.cpu().numpy()
            all_sim[start:end] = values.cpu().numpy()
    return all_idx, all_sim

def _reciprocal_mask(knn_idx: np.ndarray) -> np.ndarray:
    n, k = knn_idx.shape
    neighbor_sets = [set(row.tolist()) for row in knn_idx]
    mask = np.zeros((n, k), dtype=bool)
    for i in range(n):
        for slot, j in enumerate(knn_idx[i]):
            mask[i, slot] = i in neighbor_sets[int(j)]
    return mask

def _pad_neighbor_rows(rows_idx, rows_w, width):
    n = len(rows_idx)
    idx_out = np.zeros((n, width), dtype=np.int64)
    w_out = np.zeros((n, width), dtype=np.float32)
    for i, (ids, weights) in enumerate(zip(rows_idx, rows_w)):
        m = min(len(ids), width)
        if m:
            idx_out[i, :m] = np.asarray(ids[:m], dtype=np.int64)
            w = np.asarray(weights[:m], dtype=np.float32)
            w_out[i, :m] = w / max(float(w.sum()), 1e-12)
    return idx_out, w_out

def build_consensus_graph(views: List[np.ndarray], k_nn: int = 20,
                          chunk_size: int = 512,
                          device: torch.device = DEVICE) -> Dict[str, Any]:
    n = views[0].shape[0]
    if any(v.shape[0] != n for v in views):
        raise ValueError("All views must have the same number of samples")
    V = len(views)
    per_view = [cosine_knn(v, k_nn, chunk_size, device) for v in views]
    reciprocal = [_reciprocal_mask(idx) for idx, _ in per_view]

    view_indices, view_weights = [], []
    for v, (idx, sim) in enumerate(per_view):
        rows_i, rows_w = [], []
        for i in range(n):
            keep = reciprocal[v][i]
            ids = idx[i, keep]
            sims = sim[i, keep]
            if len(ids) == 0:  # explicit fallback for an empty reciprocal row
                ids, sims = idx[i], sim[i]
            weights = np.clip((1.0 + sims) / 2.0, 1e-8, None)
            rows_i.append(ids.tolist())
            rows_w.append(weights.tolist())
        vi, vw = _pad_neighbor_rows(rows_i, rows_w, k_nn)
        view_indices.append(vi)
        view_weights.append(vw)

    consensus_rows_i, consensus_rows_w = [], []
    for i in range(n):
        edge_sims: Dict[int, List[float]] = {}
        for v, (idx, sim) in enumerate(per_view):
            for slot, j in enumerate(idx[i]):
                if reciprocal[v][i, slot]:
                    edge_sims.setdefault(int(j), []).append(float(sim[i, slot]))
        if not edge_sims:
            # Paper specifies first-view fallback but leaves exact fallback
            # weights open. Use positive cosine affinity, then row-normalize.
            idx0, sim0 = per_view[0]
            edge_sims = {int(j): [float(sim0[i, s])] for s, j in enumerate(idx0[i])}
        ids, scores = [], []
        for j, similarities in edge_sims.items():
            reciprocal_support = len(similarities) / float(V)
            mean_similarity = float(np.mean(similarities))
            score = reciprocal_support * (1.0 + mean_similarity) / 2.0
            ids.append(j)
            scores.append(max(score, 1e-8))
        order = np.argsort(-np.asarray(scores))
        consensus_rows_i.append([ids[o] for o in order])
        consensus_rows_w.append([scores[o] for o in order])

    width = V * k_nn
    consensus_idx, consensus_w = _pad_neighbor_rows(
        consensus_rows_i, consensus_rows_w, width
    )
    row_ids = np.repeat(np.arange(n), width)
    W = csr_matrix(
        (consensus_w.reshape(-1), (row_ids, consensus_idx.reshape(-1))),
        shape=(n, n),
        dtype=np.float64,
    )
    W.eliminate_zeros()
    row_sums = np.asarray(W.sum(axis=1)).reshape(-1)
    W = diags(1.0 / np.maximum(row_sums, 1e-12)) @ W
    W = W.tocsr()

    # Sample-level graph agreement a_i. The manuscript states that it combines
    # neighbor-set Jaccard overlap and local cosine quality but leaves the exact
    # formula to be filled; this is the explicit provisional formula used here.
    sim_quality = np.mean(
        np.stack([np.clip((sim + 1.0) / 2.0, 0.0, 1.0) for _, sim in per_view]),
        axis=(0, 2),
    )
    if V == 1:
        jaccard = np.ones(n, dtype=np.float32)
    else:
        pairwise = []
        sets = [[set(row.tolist()) for row in per_view[v][0]] for v in range(V)]
        for va in range(V):
            for vb in range(va + 1, V):
                scores = np.zeros(n, dtype=np.float32)
                for i in range(n):
                    union = sets[va][i] | sets[vb][i]
                    inter = sets[va][i] & sets[vb][i]
                    scores[i] = len(inter) / max(1, len(union))
                pairwise.append(scores)
        jaccard = np.mean(np.stack(pairwise), axis=0)
    agreement = np.sqrt(np.clip(jaccard * sim_quality, 0.0, 1.0)).astype(np.float32)

    S = ((W + W.T) * 0.5).tocsr()
    degree = np.asarray(S.sum(axis=1)).reshape(-1)
    return {
        "consensus_idx": consensus_idx,
        "consensus_w": consensus_w,
        "view_idx": np.stack(view_indices, axis=0),
        "view_w": np.stack(view_weights, axis=0),
        "agreement": agreement,
        "W": W,
        "S": S,
        "degree": degree,
        "per_view_knn": per_view,
    }

def compute_spectral_coordinates(graph: Dict[str, Any], k: int,
                                 drop_trivial: bool = False):
    n = graph["S"].shape[0]
    m = min(int(k), n - 1)
    if m < 1:
        raise ValueError("Spectral decomposition requires at least two samples")
    degree = np.maximum(graph["degree"], 1e-12)
    inv_sqrt_degree = 1.0 / np.sqrt(degree)
    D_inv = diags(inv_sqrt_degree)
    A_norm = (D_inv @ graph["S"] @ D_inv).tocsr()

    # On a connected normalized-adjacency graph, the leading eigenvector is
    # the trivial degree vector. On disconnected graphs, leading eigenvectors
    # can encode real connected components, so do not discard them.
    from scipy.sparse.csgraph import connected_components
    n_components = int(connected_components(
        graph["S"], directed=False, return_labels=False
    ))
    remove_leading = bool(drop_trivial and n_components == 1 and m < n - 1)
    requested = m + int(remove_leading)
    eigenvalues, eigenvectors = eigsh(A_norm, k=requested, which="LA",
                                       v0=np.random.default_rng(2027).normal(size=n))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.asarray(eigenvalues[order], dtype=np.float64)
    eigenvectors = np.asarray(eigenvectors[:, order], dtype=np.float32)
    if remove_leading:
        eigenvalues = eigenvalues[1:]
        eigenvectors = eigenvectors[:, 1:]
    phi = l2_normalize_np(eigenvectors)
    graph["A_norm"] = A_norm
    graph["eigenvalues"] = eigenvalues
    graph["eigenvectors"] = eigenvectors
    graph["spectral_coordinates"] = phi
    graph["spectral_n_components"] = n_components
    graph["spectral_dropped_trivial"] = remove_leading
    return phi

def build_augmented_features(
    views: List[np.ndarray],
    spectral_coordinates: np.ndarray,
    use_spectral: bool = True,
    spectral_weight: float = 0.50,
    view_weights: Optional[Tuple[float, ...]] = None,
):
    """Unit-norm, energy-controlled view and spectral fusion (no labels).

    The defaults reproduce the original 50/50 concatenation, assuming the
    cached frozen features were L2-normalized. Multiplying each view by sqrt(w)
    makes its squared-norm contribution w. Keep all view dimensions even when
    a weight is zero, so inductive train/test dimensions remain identical.
    """
    if len(views) < 1:
        raise ValueError("At least one view is required")
    if view_weights is None:
        view_weights = tuple(1.0 for _ in views)
    weights = np.asarray(view_weights, dtype=np.float64)
    if weights.shape != (len(views),) or not np.all(np.isfinite(weights)):
        raise ValueError("view_weights must contain one finite number per view")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("view_weights must be nonnegative with positive sum")
    if not (np.isfinite(spectral_weight) and 0 <= spectral_weight < 1):
        raise ValueError("spectral_weight must be in [0,1)")
    weights = weights / weights.sum()
    fused = l2_normalize_np(np.concatenate([
        np.sqrt(float(w)) * l2_normalize_np(v)
        for v, w in zip(views, weights)
    ], axis=1))
    if not use_spectral or spectral_weight == 0:
        return fused, fused.copy()
    phi = l2_normalize_np(spectral_coordinates)
    x_hat = l2_normalize_np(np.concatenate([
        np.sqrt(1 - spectral_weight) * fused,
        np.sqrt(spectral_weight) * phi,
    ], axis=1))
    return fused, x_hat


def _view_centroid_margin(X: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Evaluate a partition against ONE unmodified frozen feature view."""
    centroids = np.zeros((k, X.shape[1]), dtype=np.float32)
    for c in range(k):
        idx = labels == c
        if idx.any():
            centroids[c] = X[idx].mean(axis=0)
    centroids = l2_normalize_np(centroids)
    sim = X @ centroids.T
    assigned = sim[np.arange(len(X)), labels]
    sim[np.arange(len(X)), labels] = -np.inf
    return float(np.mean(assigned - sim.max(axis=1)))


def choose_unsupervised_fusion(
    views: List[np.ndarray],
    spectral_coordinates: np.ndarray,
    graph: Dict[str, Any],
    k: int,
    cfg: BCPTConfig,
) -> Tuple[Tuple[float, ...], float, List[Dict[str, Any]]]:
    """Choose feature fusion by *unlabeled* graph/geometry/stability scores.

    This is a model-selection heuristic, NOT an ACC optimizer. It never reads
    labels, and all choices are made before any per-seed BCPT training.
    """
    if len(views) != 2:
        raise ValueError("Auto fusion currently expects DINOv2 and BiomedCLIP")
    prepared_views = [l2_normalize_np(v) for v in views]
    if cfg.use_spectral_input:
        spectra = (0.0, 0.15, 0.35, 0.50, 0.70)
    else:
        spectra = (0.0,)
    candidates = ((0.5, 0.5), (0.75, 0.25), (0.25, 0.75))
    n = len(prepared_views[0])
    idx = graph["consensus_idx"]
    graph_w = graph["consensus_w"]
    view_idx = graph["view_idx"]
    view_w = graph["view_w"]
    ranked = []
    for w in candidates:
        for spectral in spectra:
            fused, X_aug = build_augmented_features(
                prepared_views, spectral_coordinates,
                cfg.use_spectral_input, spectral, w
            )
            pred1, _ = spherical_kmeans_labels(
                X_aug, k, max(1, cfg.fusion_auto_n_init), seed=1361
            )
            # Multiple independent restarts make the stability term less noisy.
            restart_predictions = [pred1]
            for restart_seed in (9381, 5447):
                pred_restart, _ = spherical_kmeans_labels(
                    X_aug, k, 1, seed=restart_seed
                )
                restart_predictions.append(pred_restart)
            consensus_agreement = float(
                (graph_w * (pred1[idx] == pred1[:, None])).sum(axis=1).mean()
            )
            per_view_agreement = []
            for v in range(len(prepared_views)):
                vi, vw = view_idx[v], view_w[v]
                per_view_agreement.append(float(
                    (vw * (pred1[vi] == pred1[:, None])).sum(axis=1).mean()
                ))
            # Most graph evidence is independent of the consensus graph used to
            # construct phi; retaining a small consensus term preserves global
            # cross-view coherence without making the selection fully circular.
            agreement = (
                0.25 * consensus_agreement
                + 0.75 * float(np.mean(per_view_agreement))
            )
            margins = [
                _view_centroid_margin(v, pred1, k) for v in prepared_views
            ]
            # Stability does not require matching cluster IDs.
            stability = float(np.median([
                normalized_mutual_info_score(pred1, other)
                for other in restart_predictions[1:]
            ]))
            frequencies = np.bincount(pred1, minlength=k) / n
            active = int((frequencies >= max(1.0 / n, 0.001)).sum())
            score = (
                agreement + 0.5 * float(np.mean(margins))
                + 0.15 * stability - 0.25 * (k - active) / k
            )
            ranked.append({
                "view_weights": [float(q) for q in w],
                "spectral_weight": float(spectral),
                "graph_agreement": agreement,
                "consensus_graph_agreement": consensus_agreement,
                "per_view_graph_agreement": per_view_agreement,
                "original_view_margins": margins,
                "partition_stability_nmi": stability,
                "occupied_clusters": active,
                "selection_utility": float(score),
                "scope": "unlabeled_only_not_test_ACC",
            })
            del X_aug, fused
    ranked.sort(key=lambda r:r["selection_utility"],reverse=True)
    best = ranked[0]
    print("[FUSION AUTO] chosen view_weights=",best["view_weights"],
          "spectral_weight=",best["spectral_weight"],
          "unlabeled_score=",round(best["selection_utility"],5),flush=True)
    return tuple(best["view_weights"]),float(best["spectral_weight"]),ranked

print("Graph and spectral functions defined.")



# ===== Original BCT_sim_fixed notebook, code cell 15 =====
class ClusterHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, projection_dim: int,
                 n_clusters: int, dropout: float = 0.10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(n_clusters, projection_dim) * 0.02)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.10)))

    def embed(self, x):
        return F.normalize(self.encoder(x), dim=-1)

    def forward(self, x):
        z = self.embed(x)
        prototypes = F.normalize(self.prototypes, dim=-1)
        temperature = self.log_temperature.exp().clamp(0.02, 1.0)
        logits = (z @ prototypes.T) / temperature
        return z, logits, F.softmax(logits, dim=-1)

class ResidualClusterHead(ClusterHead):
    """Cosine prototypes in augmented-feature coordinates with a learned residual."""
    def __init__(self, input_dim, hidden_dim, projection_dim, n_clusters, dropout):
        super().__init__(input_dim, hidden_dim, input_dim, n_clusters, dropout)
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def embed(self, x):
        unit = F.normalize(x, dim=-1)
        return F.normalize(unit + self.encoder(unit), dim=-1)


@torch.no_grad()
def initialize_head_from_labels(head: ClusterHead, features: torch.Tensor,
                                labels: np.ndarray):
    was_training = head.training
    head.eval()
    z = head.embed(features)
    labels_t = torch.as_tensor(labels, dtype=torch.long, device=features.device)
    for c in range(head.prototypes.shape[0]):
        mask = labels_t == c
        if mask.any():
            head.prototypes[c].copy_(F.normalize(z[mask].mean(dim=0), dim=0))
        else:
            head.prototypes[c].copy_(F.normalize(torch.randn_like(head.prototypes[c]), dim=0))
    if was_training:
        head.train()

@torch.no_grad()
def ema_update(student: nn.Module, teacher: nn.Module, momentum: float):
    for p_student, p_teacher in zip(student.parameters(), teacher.parameters()):
        p_teacher.data.mul_(momentum).add_(p_student.data, alpha=1.0 - momentum)
    for b_student, b_teacher in zip(student.buffers(), teacher.buffers()):
        b_teacher.data.copy_(b_student.data)

@torch.no_grad()
def predict_all(head: ClusterHead, X: torch.Tensor, chunk_size: int = 4096):
    head.eval()
    outputs = []
    for start in range(0, len(X), chunk_size):
        _, _, p = head(X[start:start + chunk_size])
        outputs.append(p)
    return torch.cat(outputs, dim=0)

def gather_neighbor_probabilities(all_probs: torch.Tensor, neighbor_idx: torch.Tensor,
                                  neighbor_w: torch.Tensor, batch_ids: torch.Tensor,
                                  n_neighbors: int):
    idx = neighbor_idx[batch_ids, :n_neighbors]
    weights = neighbor_w[batch_ids, :n_neighbors]
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return all_probs[idx], weights

def prior_normalized_neighbor_agreement(p_student: torch.Tensor,
                                        p_teacher_neighbors: torch.Tensor,
                                        neighbor_weights: torch.Tensor,
                                        prior: torch.Tensor,
                                        beta: float):
    denominator = prior.clamp_min(1e-8).pow(beta).view(1, 1, -1)
    agreement = (p_student[:, None, :] * p_teacher_neighbors / denominator).sum(dim=-1)
    agreement = agreement.clamp_min(1e-8)
    return -(neighbor_weights * agreement.log()).sum(dim=1).mean()

def prototype_separation_loss(head: ClusterHead):
    prototypes = F.normalize(head.prototypes, dim=-1)
    similarity = prototypes @ prototypes.T
    k = similarity.shape[0]
    off_diagonal = similarity[~torch.eye(k, dtype=torch.bool, device=similarity.device)]
    if off_diagonal.numel() == 0:
        return similarity.new_tensor(0.0)
    return off_diagonal.clamp_min(0).square().mean()

def occupancy_floor_loss(mean_probability: torch.Tensor, lower: torch.Tensor,
                          scale: float):
    # Operationalization of the manuscript's lower-bound anti-collapse term.
    return F.relu(scale * lower - mean_probability).sum()

@torch.no_grad()
def align_view_probabilities_to_fused(fused_probs: torch.Tensor,
                                      view_probs: torch.Tensor):
    # Soft co-occurrence M[c_fused, c_view] = sum_i p_fused(i,c) p_view(i,d).
    cooccurrence = fused_probs.T @ view_probs
    rows, cols = linear_sum_assignment(-cooccurrence.detach().cpu().numpy())
    order = np.empty(fused_probs.shape[1], dtype=np.int64)
    order[rows] = cols
    return view_probs[:, torch.as_tensor(order, device=view_probs.device)]

@torch.no_grad()
def source_prevalence_estimate(probabilities: torch.Tensor,
                               neighbor_idx: torch.Tensor,
                               neighbor_w: torch.Tensor,
                               graph_agreement: torch.Tensor,
                               floor_fraction: float = 0.01):
    k = probabilities.shape[1]
    confidence = probabilities.max(dim=1).values
    confidence_weight = ((confidence - 1.0 / k) / max(1.0 - 1.0 / k, 1e-8)).clamp(0, 1)
    omega = (graph_agreement.clamp(0, 1) * confidence_weight).clamp_min(1e-4)
    smoothed = (
        neighbor_w.unsqueeze(-1) * probabilities[neighbor_idx]
    ).sum(dim=1)
    histogram = (omega[:, None] * smoothed).sum(dim=0) / omega.sum().clamp_min(1e-8)
    histogram = histogram / histogram.sum().clamp_min(1e-12)
    return histogram, omega

@torch.no_grad()
def credal_interval_from_sources(source_histograms: torch.Tensor,
                                 source_weights: List[torch.Tensor],
                                 cfg: BCPTConfig):
    # source_histograms: [V+1, K], already aligned to fused cluster indices.
    hbar = source_histograms
    pi = hbar.mean(dim=0)
    m_minus = hbar.min(dim=0).values
    m_plus = hbar.max(dim=0).values

    effective_sizes = []
    for omega in source_weights:
        effective_sizes.append(
            omega.sum().square() / omega.square().sum().clamp_min(1e-8)
        )
    n_eff = torch.stack(effective_sizes).min().clamp_min(1.0)

    k = pi.numel()
    sampling_margin = cfg.sampling_radius_multiplier * torch.sqrt(
        pi * (1.0 - pi) / n_eff
    )
    minimum_margin = torch.full_like(pi, cfg.minimum_radius_fraction / k)
    delta = torch.maximum(sampling_margin, minimum_margin)

    lower_floor = torch.minimum(
        torch.full_like(pi, cfg.marginal_floor_fraction / k), pi
    )
    lower = torch.maximum(m_minus - delta, lower_floor)
    upper = torch.minimum(m_plus + delta, torch.ones_like(pi))
    lower = torch.minimum(lower, pi)
    upper = torch.maximum(upper, pi)
    return pi, lower, upper, n_eff, delta

print("Head, EMA, source prevalence, and credal interval functions defined.")



# ===== Original BCT_sim_fixed notebook, code cell 17 =====
@torch.no_grad()
def interval_partial_sinkhorn(
    teacher_probabilities: torch.Tensor,
    reliability: torch.Tensor,
    marginal_center: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    transported_fraction: float,
    cfg: BCPTConfig,
):
    """Entropic OT with row equality, real-column intervals and fixed rejection.

    Uses KL-Dykstra projections in log space. Directly overwriting the column
    multiplier in a naive alternating-scaling scheme can leave large row/column
    residuals; these are checked and additional iterations are counted. Returns
    [B, K+1] Qbar=BQ, even when reject_mode='none' (zero reject mass).
    """
    p_t = teacher_probabilities.detach().float().clamp_min(1e-12)
    gamma = reliability.detach().float().clamp(0.0, 1.0)
    B, K = p_t.shape
    if B < 1 or K < 2:
        raise ValueError("Partial transport requires B>=1 and K>=2")
    no_reject = cfg.reject_mode == "none"
    rho = 1.0 if no_reject else float(transported_fraction)
    if not (0 < rho <= 1.0):
        raise ValueError("rho must be in (0,1]")

    lower = lower.float()
    upper = upper.float()
    pi = marginal_center.float()
    if cfg.use_batch_slack and cfg.marginal_mode != "point":
        slack = torch.sqrt(pi.clamp(0, 1) * (1 - pi.clamp(0, 1)) / B)
    else:
        slack = torch.zeros_like(pi)
    lower_floor = torch.minimum(torch.full_like(pi, cfg.marginal_floor_fraction / K), pi)
    lower_B = torch.maximum(lower - slack, lower_floor)
    upper_B = torch.minimum(upper + slack, torch.ones_like(upper))

    # A projected-midpoint point marginal uses the current teacher demand,
    # projected into the feasible simplex-box, then solved with equality sums.
    if cfg.transport_mode == "midpoint_projected":
        midpoint = 0.5 * (p_t.mean(dim=0) + pi)
        q_fixed = project_capped_simplex(midpoint, lower_B, upper_B)
        lower_B = upper_B = q_fixed
    if cfg.marginal_mode == "point":
        lower_B = upper_B = pi
    if float(lower_B.sum()) > 1 + 1e-6 or float(upper_B.sum()) < 1 - 1e-6:
        raise RuntimeError("Infeasible credal column interval")

    real_cost = (-torch.log(p_t)).clamp(max=cfg.cost_cap)
    if cfg.reject_mode == "constant":
        reject_cost = torch.full((B,), float(-math.log(0.5)), device=p_t.device)
    else:
        reject_cost = -(1.0 - gamma).clamp_min(math.exp(-cfg.cost_cap)).log()
    reject_cost = reject_cost.clamp(max=cfg.cost_cap)
    if no_reject:
        cost = real_cost
        lo, hi = rho * lower_B, rho * upper_B
    else:
        cost = torch.cat([real_cost, reject_cost[:, None]], dim=1)
        lo = torch.cat([rho * lower_B, torch.tensor([1 - rho], device=p_t.device)])
        hi = torch.cat([rho * upper_B, torch.tensor([1 - rho], device=p_t.device)])
    logQ = -cost / cfg.ot_epsilon
    log_row_target = -math.log(B)
    log_correction_row = torch.zeros((B, 1), dtype=logQ.dtype, device=logQ.device)
    log_correction_col = torch.zeros((1, logQ.shape[1]), dtype=logQ.dtype, device=logQ.device)
    lo = lo.clamp_min(0.0)
    hi = hi.clamp_min(0.0)
    # Zero-mass reject is omitted above; all remaining bounds are positive.
    min_iters = max(1, int(cfg.sinkhorn_iters))
    max_iters = min_iters + max(0, int(cfg.solver_max_extra_iters))
    final_error = float("inf")
    for iteration in range(max_iters):
        # KL projection on exact row masses, retaining Dykstra correction.
        work = logQ + log_correction_row
        row_log_mass = torch.logsumexp(work, dim=1, keepdim=True)
        row_shift = log_row_target - row_log_mass
        logQ = work + row_shift
        log_correction_row = -row_shift
        # KL projection on bounded column masses, retaining correction.
        work = logQ + log_correction_col
        col_log_mass = torch.logsumexp(work, dim=0, keepdim=True)
        col_mass = torch.exp(col_log_mass)
        target = torch.minimum(torch.maximum(col_mass, lo[None, :]), hi[None, :])
        col_shift = target.clamp_min(1e-35).log() - col_log_mass
        logQ = work + col_shift
        log_correction_col = -col_shift
        if iteration + 1 >= min_iters and ((iteration + 1) % 10 == 0 or iteration + 1 == max_iters):
            Q_check = torch.exp(logQ)
            row_error = float((Q_check.sum(dim=1) - 1.0 / B).abs().max())
            col_actual = Q_check.sum(dim=0)
            interval_error = max(
                float(torch.relu(lo - col_actual).max()),
                float(torch.relu(col_actual - hi).max()),
            )
            final_error = max(row_error, interval_error)
            if final_error <= cfg.transport_tolerance:
                break

    Q = torch.exp(logQ)
    if no_reject:
        Q = torch.cat([Q, torch.zeros((B, 1), device=Q.device)], dim=1)
    Qbar = B * Q
    accepted = Qbar[:, :K].sum(dim=1)
    rejected = Qbar[:, K]
    actual = Q[:, :K].sum(dim=0)
    realized_marginal = actual / rho
    real_lower, real_upper = rho * lower_B, rho * upper_B
    lower_violation = torch.relu(real_lower - actual).max()
    upper_violation = torch.relu(actual - real_upper).max()
    tolerance = max(cfg.transport_tolerance * 3, 1e-5)
    active_real = ((actual - real_lower).abs() <= tolerance) | (
        (actual - real_upper).abs() <= tolerance
    )
    diagnostics = {
        "row_mass_max_error": float((Q.sum(dim=1) - 1 / B).abs().max()),
        "real_column_interval_error": float(torch.maximum(lower_violation, upper_violation)),
        "reject_mass_error": float(abs(Q[:, K].sum().item() - (1 - rho))),
        "active_real_bound_fraction": float(active_real.float().mean()),
        "any_active_real_bound": int(bool(active_real.any())),
        "mean_accepted_mass": float(accepted.mean()),
        "mean_rejected_mass": float(rejected.mean()),
        "iterations": int(iteration + 1),
        "converged": bool(final_error <= cfg.transport_tolerance),
        "max_residual": float(final_error),
    }
    return Qbar, accepted, rejected, realized_marginal, diagnostics


def project_capped_simplex(values: torch.Tensor, lower: torch.Tensor,
                           upper: torch.Tensor, steps: int = 80):
    """Euclidean projection onto {q: sum q=1, lower<=q<=upper}."""
    if float(lower.sum()) > 1 + 1e-6 or float(upper.sum()) < 1 - 1e-6:
        raise ValueError("Infeasible capped simplex")
    left = float((values - upper).min()) - 1.0
    right = float((values - lower).max()) + 1.0
    for _ in range(steps):
        midpoint = 0.5 * (left + right)
        mass = float(torch.clamp(values - midpoint, min=lower, max=upper).sum())
        if mass > 1:
            left = midpoint
        else:
            right = midpoint
    q = torch.clamp(values - (left + right) * 0.5, min=lower, max=upper)
    return q / q.sum().clamp_min(1e-12)

print("Log-domain KL-Dykstra bounded partial OT ready (constraint-checked).")




# ===== Original BCT_sim_fixed notebook, code cell 19 =====
def _spherical_kmeans_single(X: np.ndarray, k: int, seed: int,
                             max_iter: int = 100):
    X = l2_normalize_np(X)
    # Euclidean k-means supplies a stable initialization; the optimization
    # itself then alternates cosine assignment and normalized mean updates.
    initializer = KMeans(
        n_clusters=k, n_init=1, max_iter=200,
        algorithm="lloyd", random_state=seed
    ).fit(X)
    centers = l2_normalize_np(initializer.cluster_centers_)
    previous = None

    for _ in range(max_iter):
        similarities = X @ centers.T
        labels = similarities.argmax(axis=1)
        new_centers = np.zeros_like(centers)
        assigned_similarity = similarities[np.arange(len(X)), labels]
        for c in range(k):
            members = X[labels == c]
            if len(members):
                new_centers[c] = members.mean(axis=0)
            else:
                # Re-seed an empty prototype at a currently poorly represented sample.
                farthest = int(np.argmin(assigned_similarity))
                new_centers[c] = X[farthest]
        centers = l2_normalize_np(new_centers)
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels.copy()

    similarities = X @ centers.T
    labels = similarities.argmax(axis=1).astype(np.int64)
    objective = float(np.sum(1.0 - similarities[np.arange(len(X)), labels]))
    return labels, objective

def spherical_kmeans_labels(X: np.ndarray, k: int, n_init: int, seed: int):
    X = l2_normalize_np(X)
    best_labels, best_objective = None, float("inf")
    for run in range(n_init):
        labels, objective = _spherical_kmeans_single(X, k, seed + run)
        if objective < best_objective:
            best_objective = objective
            best_labels = labels
    return best_labels, best_objective

def anchor_sample_weights(anchor_labels: np.ndarray, graph: Dict[str, Any],
                          tail_power: float = 0.50):
    y = np.asarray(anchor_labels, dtype=np.int64)
    k = int(y.max()) + 1
    counts = np.bincount(y, minlength=k).astype(np.float64)
    mean_count = counts.mean()
    inverse_frequency = (mean_count / np.maximum(counts, 1.0)) ** tail_power
    inverse_frequency = inverse_frequency / max(inverse_frequency.mean(), 1e-12)

    idx = graph["consensus_idx"]
    weights = graph["consensus_w"]
    neighbor_labels = y[idx]
    local_coherence = (weights * (neighbor_labels == y[:, None])).sum(axis=1)
    # Eq. (18): sqrt(n_bar / n_{y_i^a}) * (0.25 + 0.75 g_i^a).
    nu = inverse_frequency[y] * (0.25 + 0.75 * local_coherence)
    nu = nu / max(nu.mean(), 1e-12)
    return nu.astype(np.float32), local_coherence.astype(np.float32)

def _cut_between(S: csr_matrix, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    rows = np.flatnonzero(mask_a)
    cols = np.flatnonzero(mask_b)
    if len(rows) == 0 or len(cols) == 0:
        return 0.0
    return float(S[rows][:, cols].sum())

def _conductance_like(A: np.ndarray, B: np.ndarray, S: csr_matrix,
                      degree: np.ndarray) -> float:
    vol_a = float(degree[A].sum())
    vol_b = float(degree[B].sum())
    if vol_a <= 1e-12 or vol_b <= 1e-12:
        return float("inf")
    mask_a = np.zeros(len(degree), dtype=bool); mask_a[A] = True
    mask_b = np.zeros(len(degree), dtype=bool); mask_b[B] = True
    cut = _cut_between(S, mask_a, mask_b)
    return cut / min(vol_a, vol_b)

def conductance_guided_split_merge(
    fused_teacher_labels: np.ndarray,
    anchor_labels_working: np.ndarray,
    spectral_coordinates: np.ndarray,
    graph: Dict[str, Any],
    lower: np.ndarray,
    epoch: int,
    cfg: BCPTConfig,
    seed: int,
):
    """V4.7 experimental, label-free, multi-proposal split-merge.

    Score each candidate by weighted, chance-adjusted agreement in BOTH frozen
    view graphs. No reference labels or evaluation metrics are used. The score
    is computed from exact edge/marginal changes, not a subsampled graph.
    """
    y = np.asarray(fused_teacher_labels, dtype=np.int64).copy()
    anchor = np.asarray(anchor_labels_working, dtype=np.int64).copy()
    k = len(lower)
    n = len(y)
    if (y.ndim != 1 or anchor.shape != y.shape or n == 0 or k < 3
            or np.any((y < 0) | (y >= k))
            or np.any((anchor < 0) | (anchor >= k))):
        raise ValueError("Invalid split-merge labels")
    counts = np.bincount(y, minlength=k)
    S = graph["S"]
    degree = np.maximum(np.asarray(graph["degree"]).ravel(), 1e-12)
    X = np.asarray(spectral_coordinates)
    if X.ndim != 2 or X.shape[0] != n or not np.isfinite(X).all():
        raise ValueError("Invalid spectral coordinates")
    # Fixed experimental guards, not dataset-specific or label-tuned.
    min_active = max(1, int(math.ceil(0.01 * n)))
    max_reused_mass_delta = 0.03 * n
    max_merge_mass = 0.05 * n
    max_changed = 0.08 * n
    min_mean_gain = 1e-4
    eta = float(cfg.split_merge_eta)
    ids = [np.flatnonzero(y == c) for c in range(k)]
    old_active = int(np.count_nonzero(counts >= min_active))
    anchor_counts = np.bincount(anchor, minlength=k)
    old_anchor_active = int(np.count_nonzero(anchor_counts >= min_active))

    def report(reason, **stats):
        details = " ".join(f"{key}={value}" for key, value in stats.items())
        print(f"[SM V4.7] epoch={epoch} seed={seed} {reason} {details}", flush=True)

    if np.any(counts == 0):
        report("REJECT", reason_detail="teacher_has_empty_clusters")
        return y, anchor, None

    # Precompute each directed view's weighted edge contingency and endpoint
    # marginals. Expected agreement = dot(source_mass, destination_mass),
    # which corrects the otherwise automatic reward for merging large groups.
    view_graphs = []
    view_idx = graph["view_idx"]
    view_w = graph["view_w"]
    if len(view_idx) != len(view_w) or len(view_idx) < 2:
        raise ValueError("V4.7 requires both independent frozen-view graphs")
    for idx, w in zip(view_idx, view_w):
        idx = np.asarray(idx, dtype=np.int64)
        w = np.asarray(w, dtype=np.float64)
        if (idx.ndim != 2 or idx.shape != w.shape or idx.shape[0] != n
                or np.any((idx < 0) | (idx >= n))
                or not np.isfinite(w).all() or np.any(w < 0)):
            raise ValueError("Invalid frozen-view graph")
        total = float(w.sum())
        if total <= 0:
            raise ValueError("Empty frozen-view graph")
        u = w.sum(axis=1) / total
        v = np.bincount(idx.ravel(), weights=w.ravel(), minlength=n) / total
        p = np.bincount(y, weights=u, minlength=k)
        q = np.bincount(y, weights=v, minlength=k)
        edge = np.bincount(
            (y[:, None] * k + y[idx]).ravel(),
            weights=w.ravel(), minlength=k*k
        ).reshape(k, k) / total
        observed = float(np.trace(edge))
        expected = float(p @ q)
        base = (observed - expected) / max(1.0 - expected, 1e-12)
        view_graphs.append((idx, w, total, u, v, p, q, edge,
                            observed, expected, base))

    # One deterministic two-way proposal per non-empty parent, reused for all
    # merge pairs. Both choices of which child inherits the vacated ID are tried.
    splits = []
    for c, parent in enumerate(ids):
        min_child = max(8, min_active, int(math.ceil(0.10 * len(parent))))
        if len(parent) < 2 * min_child:
            continue
        child = KMeans(n_clusters=2, n_init=10,
                       random_state=(seed + epoch + c) % (2**32 - 1)
                       ).fit_predict(X[parent])
        a, b = parent[child == 0], parent[child == 1]
        if min(len(a), len(b)) < min_child:
            continue
        psi = _conductance_like(a, b, S, degree)
        if not np.isfinite(psi):
            continue
        membership = np.full(n, -1, dtype=np.int8)
        membership[a] = 0
        membership[b] = 1
        split_terms = []
        for idx, w, total, u, v, *_ in view_graphs:
            dst = membership[idx]
            cut = ((membership[:, None] >= 0) & (dst >= 0)
                   & (membership[:, None] != dst))
            loss = float(w[cut].sum()) / total
            e_loss = float(u[a].sum()*v[b].sum() + u[b].sum()*v[a].sum())
            split_terms.append((loss, e_loss))
        splits.append((c, a, b, float(psi), split_terms))

    checked = mass_ok = geometry_ok = view_ok = anchor_ok = 0
    best = None
    best_key = None
    for i in range(k):
        for j in range(i + 1, k):
            # Preserve original conductance definition; use index arrays, as
            # _conductance_like supports them (not boolean masks).
            phi = _conductance_like(ids[i], ids[j], S, degree)
            if not np.isfinite(phi) or phi <= 0:
                continue
            for target, source in ((i, j), (j, i)):
                if counts[source] > max_merge_mass:
                    continue
                for c, a, b, psi, terms in splits:
                    if c in (i, j):
                        continue
                    for child0, child1 in ((a, b), (b, a)):
                        checked += 1
                        # Mass difference is not the number changed: enforce both.
                        if abs(int(counts[source]) - len(child1)) > max_reused_mass_delta:
                            continue
                        changed = int(counts[source]) + len(child1)
                        if changed > max_changed:
                            continue
                        after = counts.copy()
                        after[target] += after[source]
                        after[source] = len(child1)
                        after[c] = len(child0)
                        if (np.any(after == 0)
                                or np.count_nonzero(after >= min_active) < old_active):
                            continue
                        mass_ok += 1
                        if not psi < eta * phi:
                            continue
                        geometry_ok += 1
                        gains = []
                        for g, (loss, e_loss) in zip(view_graphs, terms):
                            _, _, _, _, _, p, q, edge, obs, exp, base = g
                            gain = float(edge[i, j] + edge[j, i])
                            e_gain = float(p[i]*q[j] + p[j]*q[i])
                            next_obs = obs + gain - loss
                            next_exp = exp + e_gain - e_loss
                            score = (next_obs-next_exp) / max(1.0-next_exp, 1e-12)
                            gains.append(float(score - base))
                        worst_gain = min(gains)
                        mean_gain = float(np.mean(gains))
                        if (not np.isfinite(gains).all() or worst_gain < -1e-10
                                or mean_gain < min_mean_gain):
                            continue
                        view_ok += 1
                        # Preserve unrelated working anchors. Synchronize both
                        # split children, then also guard the anchor perturbation.
                        next_anchor = anchor.copy()
                        next_anchor[anchor == source] = target
                        next_anchor[child0] = c
                        next_anchor[child1] = source
                        anchor_changed = int(np.count_nonzero(next_anchor != anchor))
                        ac = np.bincount(next_anchor, minlength=k)
                        if (anchor_changed > max_changed or np.any(ac == 0)
                                or np.count_nonzero(ac >= min_active) < old_anchor_active):
                            continue
                        anchor_ok += 1
                        # Prefer improvement in the weaker view, then the mean,
                        # then conductance margin, then the smaller intervention.
                        key = (worst_gain, mean_gain, float(eta*phi-psi), -changed)
                        if best_key is None or key > best_key:
                            best_key = key
                            best = (target, source, c, child0, child1,
                                    float(phi), psi, gains, changed,
                                    next_anchor, anchor_changed, after)

    stats = dict(proposals=checked, mass_ok=mass_ok, geometry_ok=geometry_ok,
                 all_views_ok=view_ok, anchor_ok=anchor_ok)
    if best is None:
        report("REJECT", **stats)
        return y, anchor, None

    target, source, c, child0, child1, phi, psi, gains, changed, next_anchor, anchor_changed, after = best
    new_y = y.copy()
    new_y[y == source] = target
    new_y[child0] = c
    new_y[child1] = source
    if (int(np.count_nonzero(new_y != y)) != changed
            or not np.array_equal(np.bincount(new_y, minlength=k), after)):
        raise RuntimeError("V4.7 split-merge invariant violated")
    move = {
        "epoch": int(epoch),
        "merged_from": int(source), "merged_into": int(target),
        "split_cluster": int(c), "split_child_to_new_index": int(source),
        "phi_pair": float(phi), "psi_split": float(psi),
        "child0_size": int(len(child0)), "child1_size": int(len(child1)),
        "changed_assignments": int(changed),
        "changed_fraction": float(changed/n),
        "anchor_changed_assignments": int(anchor_changed),
        "reused_mass_delta": int(abs(counts[source]-len(child1))),
        "view_gain_min": float(min(gains)),
        "view_gain_mean": float(np.mean(gains)),
        **{f"view_gain_{v}": float(gain) for v, gain in enumerate(gains)},
        **stats,
    }
    report("ACCEPT", **move)
    return new_y, next_anchor, move

@torch.no_grad()
def reset_prototypes_after_split_merge(
    student: ClusterHead,
    teacher: ClusterHead,
    optimizer: torch.optim.Optimizer,
    X_augmented: torch.Tensor,
    new_labels: np.ndarray,
    affected_clusters: List[int],
):
    labels_t = torch.as_tensor(new_labels, dtype=torch.long, device=X_augmented.device)
    student_was_training = student.training
    student.eval()
    teacher.eval()
    z_student = student.embed(X_augmented)
    z_teacher = teacher.embed(X_augmented)
    for c in affected_clusters:
        mask = labels_t == c
        if mask.any():
            student.prototypes[c].copy_(F.normalize(z_student[mask].mean(0), dim=0))
            teacher.prototypes[c].copy_(F.normalize(z_teacher[mask].mean(0), dim=0))
            state = optimizer.state.get(student.prototypes, {})
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key][c].zero_()
    if student_was_training:
        student.train()

def label_free_utility(prediction: np.ndarray, X_augmented: np.ndarray,
                       graph: Dict[str, Any], lower: np.ndarray):
    y = np.asarray(prediction, dtype=np.int64)
    n, k = len(y), len(lower)
    counts = np.bincount(y, minlength=k)
    occupied = (counts / max(n, 1)) >= (np.asarray(lower) / 2.0)
    k_active = int(occupied.sum())

    # G(y): average row-normalized consensus-graph agreement.
    same = (y[graph["consensus_idx"]] == y[:, None]).astype(np.float32)
    graph_agreement = float((graph["consensus_w"] * same).sum(axis=1).mean())

    # M(y): assigned-centroid cosine margin in augmented feature space.
    centers = np.zeros((k, X_augmented.shape[1]), dtype=np.float32)
    for c in range(k):
        if counts[c] > 0:
            centers[c] = X_augmented[y == c].mean(axis=0)
    centers = l2_normalize_np(centers)
    similarities = X_augmented @ centers.T
    assigned = similarities[np.arange(n), y]
    if k > 1:
        other = similarities.copy()
        other[np.arange(n), y] = -np.inf
        second = other.max(axis=1)
    else:
        second = np.zeros(n, dtype=np.float32)
    margin = float(np.mean(assigned - second))
    utility = graph_agreement + 0.25 * margin - (k - k_active) / k
    return {
        "utility": float(utility),
        "graph_agreement": graph_agreement,
        "centroid_margin": margin,
        "occupied_clusters": k_active,
        "all_clusters_occupied": bool(k_active == k),
        "cluster_fractions": (counts / max(n, 1)).tolist(),
    }

print("Anchor, split–merge, and label-free selection utilities defined.")



# ===== Original BCT_sim_fixed notebook, code cell 21 =====
@torch.no_grad()
def align_view_probabilities_to_fused(fused_probs: torch.Tensor,
                                      view_probs: torch.Tensor):
    cooccurrence = fused_probs.T @ view_probs
    rows, cols = linear_sum_assignment(-cooccurrence.detach().cpu().numpy())
    order = np.empty(fused_probs.shape[1], dtype=np.int64)
    order[rows] = cols
    aligned = view_probs[:, torch.as_tensor(order, device=view_probs.device)]
    return aligned, order


@torch.no_grad()
def build_cross_view_consensus_targets(
    fused_teacher_probs: torch.Tensor,
    view_teacher_probs: List[torch.Tensor],
    graph_agreement: torch.Tensor,
    cfg: BCPTConfig,
    neighbor_idx: Optional[torch.Tensor] = None,
    neighbor_w: Optional[torch.Tensor] = None,
    previous_targets: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Align independent view teachers and build reliable soft targets.

    Every view is Hungarian-aligned to the current fused EMA teacher's cluster
    index system. Teacher confidence controls each view's contribution, while
    Jensen-Shannon agreement and the consensus-graph agreement gate unreliable
    samples. No class labels are read by this function.
    """
    if len(view_teacher_probs) < 2:
        raise ValueError(
            "Cross-view distillation requires at least two independent view teachers"
        )
    if fused_teacher_probs.ndim != 2:
        raise ValueError("fused_teacher_probs must have shape [N, K]")

    n, k = fused_teacher_probs.shape
    if any(p.shape != (n, k) for p in view_teacher_probs):
        raise ValueError("All view teacher predictions must have shape [N, K]")
    if graph_agreement.shape != (n,):
        raise ValueError("graph_agreement must have shape [N]")
    if not (0.0 < cfg.xview_temperature):
        raise ValueError("xview_temperature must be positive")

    aligned_views, alignment_orders = [], []
    for view_probs in view_teacher_probs:
        aligned, order = align_view_probabilities_to_fused(
            fused_teacher_probs.detach(), view_probs.detach()
        )
        aligned = aligned.clamp_min(1e-8)
        aligned = aligned / aligned.sum(dim=1, keepdim=True).clamp_min(1e-8)
        aligned_views.append(aligned)
        alignment_orders.append(order)

    # [V, N, K]; probabilities remain detached EMA-teacher targets.
    stacked = torch.stack(aligned_views, dim=0)
    num_views = stacked.shape[0]
    confidence = stacked.max(dim=-1).values  # [V, N]
    confidence_scaled = (
        (confidence - 1.0 / k) / max(1.0 - 1.0 / k, 1e-8)
    ).clamp(0.0, 1.0)
    view_weights = confidence_scaled.square() + 1e-3

    weighted_consensus = (
        view_weights.unsqueeze(-1) * stacked
    ).sum(dim=0)
    weighted_consensus = weighted_consensus / (
        view_weights.sum(dim=0).unsqueeze(-1).clamp_min(1e-8)
    )

    # Temperature sharpening is applied to the teacher consensus. The matching
    # student temperature and T^2 factor are applied in the minibatch loss.
    target_logits = weighted_consensus.clamp_min(1e-8).log()
    targets = F.softmax(target_logits / cfg.xview_temperature, dim=1).detach()

    mean_view = stacked.mean(dim=0).clamp_min(1e-8)
    per_view_kl = (
        stacked * (stacked.clamp_min(1e-8).log() - mean_view.log().unsqueeze(0))
    ).sum(dim=-1)
    js_divergence = per_view_kl.mean(dim=0).clamp_min(0.0)
    inter_view_agreement = (
        1.0 - js_divergence / math.log(float(num_views))
    ).clamp(0.0, 1.0)

    consensus_confidence = targets.max(dim=1).values
    graph_quality = graph_agreement.detach().clamp(0.0, 1.0)
    consensus_confidence_scaled = (
        (consensus_confidence - 1.0 / k) / max(1.0 - 1.0 / k, 1e-8)
    ).clamp(0.0, 1.0)
    reliability_weight = (
        consensus_confidence_scaled
        * inter_view_agreement
        * graph_quality
    ).clamp_min(1e-6)

    predicted = targets.argmax(dim=1)
    hard_vote_fraction = (stacked.argmax(dim=2) == predicted.unsqueeze(0)).float().mean(dim=0)
    # Unlike JS agreement, hard voting rejects aligned teachers that put their
    # maximum probability on different classes. A moderate neighbor-purity
    # threshold reduces reinforcement of isolated pseudo-label mistakes.
    if neighbor_idx is not None and neighbor_w is not None:
        if neighbor_idx.shape != neighbor_w.shape or neighbor_idx.shape[0] != n:
            raise ValueError("Neighbor index/weights must have shape [N,knn]")
        w = neighbor_w / neighbor_w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        neighbor_purity = (
            w * (predicted[neighbor_idx] == predicted.unsqueeze(1)).float()
        ).sum(dim=1)
    else:
        neighbor_purity = torch.ones(n,device=targets.device)

    vote_and_graph = (
        (hard_vote_fraction >= cfg.xview_min_vote_fraction)
        & (inter_view_agreement >= cfg.xview_min_agreement)
        & (graph_quality >= cfg.xview_min_graph_agreement)
        & (neighbor_purity >= cfg.xview_min_neighbor_purity)
    )
    reliable_mask = vote_and_graph & (consensus_confidence >= cfg.xview_min_confidence)

    # Protect *predicted* minority clusters against a global confidence cutoff:
    # relax the cutoff slightly, but never relax vote, graph or purity gates.
    # This does NOT use ground-truth class prevalence or oracle labels.
    if cfg.xview_min_cluster_coverage > 0:
        for c in range(k):
            ids = torch.nonzero(predicted == c, as_tuple=False).flatten()
            target_n = int(math.ceil(cfg.xview_min_cluster_coverage * len(ids)))
            have = int(reliable_mask[ids].sum().item())
            if target_n <= have or not len(ids):
                continue
            acceptable = (
                (predicted == c) & vote_and_graph & (~reliable_mask)
                & (consensus_confidence >= max(
                    1.0 / k + 0.05,
                    cfg.xview_min_confidence - cfg.xview_tail_confidence_relax
                ))
            )
            candidate_ids = torch.nonzero(acceptable,as_tuple=False).flatten()
            if not len(candidate_ids):
                continue
            ranks = reliability_weight[candidate_ids]
            take = min(target_n-have,len(candidate_ids))
            chosen = candidate_ids[torch.topk(ranks,k=take).indices]
            reliable_mask[chosen] = True

    selected_counts = torch.bincount(predicted[reliable_mask],minlength=k)
    # Protect against a cluster with virtually no reliable samples dominating
    # the gradient by capping inverse-frequency weights.
    active_counts = selected_counts[selected_counts>0].float()
    reference = active_counts.mean() if active_counts.numel() else targets.new_tensor(1.0)
    balancing = (reference / selected_counts.clamp_min(1).float()).pow(cfg.xview_balance_power)
    balancing = balancing.clamp(1.0/cfg.xview_balance_cap,cfg.xview_balance_cap)
    reliability_weight = reliability_weight * balancing[predicted]
    reliability_weight = reliability_weight * (0.5+0.5*neighbor_purity)
    if previous_targets is not None and previous_targets.shape == targets.shape:
        # Soft temporal attenuation; do not hard-exclude rare assignments that
        # are still settling during early epochs.
        temporal_gap = (targets-previous_targets).abs().sum(dim=1)
        reliability_weight *= (0.5+0.5*torch.exp(-2*temporal_gap))

    return {
        "targets": targets,
        "reliable_mask": reliable_mask,
        "reliability_weight": reliability_weight,
        "consensus_confidence": consensus_confidence,
        "inter_view_agreement": inter_view_agreement,
        "hard_vote_fraction": hard_vote_fraction,
        "neighbor_purity": neighbor_purity,
        "selected_per_cluster": selected_counts,
        "occupied_selected_clusters": int((selected_counts>0).sum().item()),
        "alignment_orders": alignment_orders,
        "aligned_view_probs": stacked,
    }


def _source_state_for_epoch(
    fused_teacher_probs: torch.Tensor,
    view_teacher_probs: List[torch.Tensor],
    graph_tensors: Dict[str, torch.Tensor],
    hbar_native: torch.Tensor,
    cfg: BCPTConfig,
):
    """EMA histograms in **native** indices; only then align to fused indices.

    This avoids averaging different cluster identities if Hungarian alignment
    changes from one epoch to the next.
    """
    number_of_views = graph_tensors["view_idx"].shape[0]
    shared = cfg.marginal_mode == "shared_teacher"
    source_probs = ([fused_teacher_probs] * (number_of_views + 1)
                    if shared else [fused_teacher_probs] + list(view_teacher_probs))
    graphs = [(graph_tensors["consensus_idx"], graph_tensors["consensus_w"])]
    graphs += [(graph_tensors["view_idx"][v], graph_tensors["view_w"][v])
               for v in range(number_of_views)]
    current_histograms, source_weights = [], []
    for p, (idx, w) in zip(source_probs, graphs):
        h, omega = source_prevalence_estimate(
            p, idx, w, graph_tensors["agreement"],
            floor_fraction=cfg.marginal_floor_fraction
        )
        current_histograms.append(h)
        source_weights.append(omega)
    current = torch.stack(current_histograms, dim=0)
    hbar_native = cfg.marginal_ema * hbar_native + (1 - cfg.marginal_ema) * current
    aligned_hbar = [hbar_native[0]]
    orders = []
    if shared:
        aligned_hbar.extend([hbar_native[v + 1] for v in range(number_of_views)])
        orders = [np.arange(hbar_native.shape[1]) for _ in range(number_of_views)]
    else:
        for v, p in enumerate(view_teacher_probs):
            _, order = align_view_probabilities_to_fused(fused_teacher_probs, p)
            orders.append(order)
            aligned_hbar.append(hbar_native[v + 1, torch.as_tensor(order, device=hbar_native.device)])
    stacked = torch.stack(aligned_hbar, dim=0)
    pi, lower, upper, n_eff, delta = credal_interval_from_sources(stacked, source_weights, cfg)
    if cfg.marginal_mode == "point":
        lower, upper = pi.clone(), pi.clone()
    return hbar_native, pi, lower, upper, n_eff, delta, source_weights, orders, stacked

def train_one_candidate(
    views_np: List[np.ndarray],
    X_augmented_np: np.ndarray,
    graph: Dict[str, Any],
    k: int,
    cfg: BCPTConfig,
    seed: int,
    device: torch.device = DEVICE,
    verbose: bool = True,
    shared_anchor=None,
):
    set_seed(seed)
    n = X_augmented_np.shape[0]
    batches_per_epoch = int(math.ceil(n / cfg.batch_size))
    if cfg.ema_half_life_epochs is None:
        ema_momentum = float(cfg.ema_momentum)
    else:
        if cfg.ema_half_life_epochs <= 0:
            raise ValueError("ema_half_life_epochs must be positive or None")
        ema_momentum = float(0.5 ** (
            1.0 / (cfg.ema_half_life_epochs * batches_per_epoch)
        ))
    views_t = [
        torch.as_tensor(v, dtype=torch.float32, device=device)
        for v in views_np
    ]
    X_aug_t = torch.as_tensor(X_augmented_np, dtype=torch.float32, device=device)

    graph_t = {
        "consensus_idx": torch.as_tensor(graph["consensus_idx"], dtype=torch.long, device=device),
        "consensus_w": torch.as_tensor(graph["consensus_w"], dtype=torch.float32, device=device),
        "view_idx": torch.as_tensor(graph["view_idx"], dtype=torch.long, device=device),
        "view_w": torch.as_tensor(graph["view_w"], dtype=torch.float32, device=device),
        "agreement": torch.as_tensor(graph["agreement"], dtype=torch.float32, device=device),
    }

    # Anchor: spherical k-means on augmented features, selected by inertia.
    if shared_anchor is None:
        shared_anchor = spherical_kmeans_labels(X_augmented_np, k, cfg.anchor_n_init, seed + 1000)
    anchor_original, anchor_inertia = shared_anchor
    anchor_working = anchor_original.copy()

    # Fused head is initialized from the anchor; each view head from its own
    # view-specific spherical k-means partition.
    fused_head_type = {"residual": ResidualClusterHead, "mlp": ClusterHead}[cfg.fused_head]
    fused_student = fused_head_type(
        X_aug_t.shape[1], cfg.hidden_dim, cfg.projection_dim, k, cfg.head_dropout
    ).to(device)
    initialize_head_from_labels(fused_student, X_aug_t, anchor_original)
    epoch0_labels = predict_all(fused_student, X_aug_t).argmax(dim=1).cpu().numpy()
    matched = epoch0_labels == anchor_original
    counts = np.bincount(anchor_original, minlength=k)
    hits = np.bincount(anchor_original[matched], minlength=k)
    per_cluster = [round(float(h / c), 4) if c else None for h, c in zip(hits, counts)]
    print(f"[INITIALIZATION] head={cfg.fused_head} seed={seed} "
          f"anchor_agreement={matched.mean():.5f} per_cluster={per_cluster}", flush=True)
    fused_teacher = copy.deepcopy(fused_student).to(device).eval()
    for parameter in fused_teacher.parameters():
        parameter.requires_grad_(False)

    view_students, view_teachers, view_optimizers = [], [], []
    for v, Xv in enumerate(views_t):
        view_anchor, _ = spherical_kmeans_labels(
            views_np[v], k, cfg.view_kmeans_n_init, seed + 2000 + v * 101
        )
        student_v = ClusterHead(
            Xv.shape[1], cfg.hidden_dim, cfg.projection_dim, k, cfg.head_dropout
        ).to(device)
        initialize_head_from_labels(student_v, Xv, view_anchor)
        teacher_v = copy.deepcopy(student_v).to(device).eval()
        for parameter in teacher_v.parameters():
            parameter.requires_grad_(False)
        view_students.append(student_v)
        view_teachers.append(teacher_v)
        view_optimizers.append(torch.optim.AdamW(
            student_v.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        ))

    fused_optimizer = torch.optim.AdamW(
        fused_student.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    fused_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        fused_optimizer, T_max=cfg.epochs, eta_min=cfg.learning_rate * 0.01
    )
    view_schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.epochs, eta_min=cfg.learning_rate * 0.01
        )
        for opt in view_optimizers
    ]

    hbar = torch.full((len(views_t) + 1, k), 1.0 / k, device=device)
    running_cluster_size = torch.full((k,), 1.0 / k, device=device)
    history, split_merge_moves = [], []
    previous_xview_target = None
    m = min(cfg.nbr_per_anchor, graph_t["consensus_idx"].shape[1])

    for epoch in range(1, cfg.epochs + 1):
        epoch_wall_start = time.perf_counter()
        fused_teacher_probs = predict_all(fused_teacher, X_aug_t)
        view_teacher_probs = [
            predict_all(view_teachers[v], views_t[v])
            for v in range(len(views_t))
        ]
        (
            hbar, pi, lower, upper, n_eff, delta, source_weights, view_orders, aligned_histograms
        ) = _source_state_for_epoch(
            fused_teacher_probs, view_teacher_probs, graph_t, hbar, cfg
        )

        # Conductance-guided split–merge, at most one move per scheduled check.
        progress = (epoch - 1) / max(1, cfg.epochs - 1)
        split_start = cfg.split_merge_start_fraction
        split_end = cfg.split_merge_end_fraction
        scheduled = (
            split_start <= progress <= split_end
            and ((epoch - 1) % max(1, cfg.split_merge_interval) == 0)
        )
        if scheduled and cfg.use_split_merge:
            fused_labels = fused_teacher_probs.argmax(dim=1).cpu().numpy()
            new_fused_labels, new_anchor, move = conductance_guided_split_merge(
                fused_labels,
                anchor_working,
                graph["spectral_coordinates"],
                graph,
                lower.cpu().numpy(),
                epoch,
                cfg,
                seed,
            )
            if move is not None:
                anchor_working = new_anchor
                reset_prototypes_after_split_merge(
                    fused_student, fused_teacher, fused_optimizer,
                    X_aug_t, new_fused_labels,
                    [move["merged_into"], move["split_cluster"], move["merged_from"]],
                )
                split_merge_moves.append(move)
                # Split-merge reuses cluster IDs: old temporal targets are invalid.
                previous_xview_target = None
                fused_teacher_probs = predict_all(fused_teacher, X_aug_t)
                # Re-align the unchanged view heads to the re-indexed fused
                # teacher and refresh the envelope after this structural move.
                (
                    hbar, pi, lower, upper, n_eff, delta,
                    source_weights, view_orders, aligned_histograms
                ) = _source_state_for_epoch(
                    fused_teacher_probs, view_teacher_probs, graph_t, hbar, cfg
                )
                if verbose:
                    print(
                        f"  [split-merge] epoch={epoch} merge "
                        f"{move['merged_from']}->{move['merged_into']}, "
                        f"split={move['split_cluster']} into "
                        f"{move['split_cluster']}/{move['split_child_to_new_index']}, "
                        f"Phi={move['phi_pair']:.4f}, Psi={move['psi_split']:.4f}"
                    )

        # Build targets once per epoch, after split-merge has finished changing
        # the fused cluster index system. The view teachers remain in their own
        # native cluster orders and are explicitly re-aligned here.
        xview_state = None
        if cfg.lambda_xview > 0.0:
            xview_state = build_cross_view_consensus_targets(
                fused_teacher_probs,
                view_teacher_probs,
                graph_t["agreement"],
                cfg,
                neighbor_idx=graph_t["consensus_idx"],
                neighbor_w=graph_t["consensus_w"],
                previous_targets=previous_xview_target,
            )
            previous_xview_target = xview_state["targets"].clone()
            if verbose and (epoch == 1 or epoch % cfg.log_every == 0):
                print(
                    f"  [XVIEW] epoch={epoch} "
                    f"accepted={xview_state['reliable_mask'].float().mean().item():.3f} "
                    f"confidence={xview_state['consensus_confidence'].mean().item():.3f} "
                    f"agreement={xview_state['inter_view_agreement'].mean().item():.3f} "
                    f"covered_clusters={xview_state['occupied_selected_clusters']}/{k} "
                    f"min_selected={xview_state['selected_per_cluster'].min().item()} "
                    f"orders={[o.tolist() for o in xview_state['alignment_orders']]}"
                )

        anchor_weights_np, _ = anchor_sample_weights(
            anchor_working, graph, cfg.anchor_weight_tail_power
        )
        anchor_weights_t = torch.as_tensor(anchor_weights_np, dtype=torch.float32, device=device)
        anchor_labels_t = torch.as_tensor(anchor_working, dtype=torch.long, device=device)

        # Paper schedules: rho rises from .35 to .95 over the first 70%;
        # lambda_OT warms to .35; lambda_anchor decays from .30 to .05.
        rho_progress = min(1.0, (epoch - 1) / max(1.0, cfg.rho_warmup_fraction * cfg.epochs))
        rho = cfg.rho_start + rho_progress * (cfg.rho_end - cfg.rho_start)
        ot_warm = min(1.0, epoch / max(1.0, cfg.lambda_ot_warmup_fraction * cfg.epochs))
        lambda_ot = cfg.lambda_ot_max * ot_warm
        lambda_anchor = (
            cfg.lambda_anchor_start
            + (epoch - 1) / max(1, cfg.epochs - 1)
            * (cfg.lambda_anchor_end - cfg.lambda_anchor_start)
        ) if cfg.use_anchor_retention else 0.0
        self_label_enabled = epoch >= int(cfg.self_label_start_fraction * cfg.epochs)
        xview_warmup_epochs = max(
            1.0, cfg.xview_warmup_fraction * cfg.epochs
        )
        lambda_xview = cfg.lambda_xview * min(
            1.0, epoch / xview_warmup_epochs
        )

        fused_student.train()
        for model in view_students:
            model.train()

        permutation = torch.randperm(n, device=device)
        epoch_logs = {
            "loss": 0.0, "pna": 0.0, "ot": 0.0, "anchor": 0.0,
            "sep": 0.0, "floor": 0.0, "self": 0.0,
            "xview": 0.0, "xview_used_fraction": 0.0,
            "xview_confidence": 0.0, "xview_agreement": 0.0,
            "xview_covered_clusters": 0.0, "xview_neighbor_purity": 0.0,
            "accepted": 0.0, "rejected": 0.0, "active_bounds": 0.0,
            "any_active_bounds": 0.0, "ot_converged_fraction": 0.0,
            "max_row_residual": 0.0, "max_col_residual": 0.0,
            "max_reject_residual": 0.0, "sinkhorn_iterations": 0.0,
        }
        n_batches = 0

        for start in range(0, n, cfg.batch_size):
            batch_ids = permutation[start:start + cfg.batch_size]
            B = len(batch_ids)

            # ---------------- Fused head: Eq. (21) ----------------
            x_batch = X_aug_t[batch_ids]
            x1 = F.dropout(x_batch, p=cfg.feature_dropout, training=True)
            x2 = F.dropout(x_batch, p=cfg.feature_dropout, training=True)
            _, logits1, p1 = fused_student(x1)
            _, logits2, p2 = fused_student(x2)
            p_mean = 0.5 * (p1 + p2)

            p_teacher_neighbors, w_neighbors = gather_neighbor_probabilities(
                fused_teacher_probs, graph_t["consensus_idx"],
                graph_t["consensus_w"], batch_ids, m
            )
            L_pna = 0.5 * (
                prior_normalized_neighbor_agreement(
                    p1, p_teacher_neighbors, w_neighbors, pi, cfg.beta
                )
                + prior_normalized_neighbor_agreement(
                    p2, p_teacher_neighbors, w_neighbors, pi, cfg.beta
                )
            )
            L_sep = prototype_separation_loss(fused_student)
            L_floor = occupancy_floor_loss(
                p_mean.mean(dim=0), lower, cfg.floor_scale
            )

            # Eq. (18): anchor weights are normalized to unit mean.
            anchor_target = anchor_labels_t[batch_ids]
            logp1 = F.log_softmax(logits1, dim=1)
            logp2 = F.log_softmax(logits2, dim=1)
            anchor_logp = 0.5 * (
                logp1[torch.arange(B, device=device), anchor_target]
                + logp2[torch.arange(B, device=device), anchor_target]
            )
            L_anchor = -(anchor_weights_t[batch_ids] * anchor_logp).mean()

            # Eq. (11): c_i from EMA teacher; b_i from two feature-dropout views.
            teacher_batch = fused_teacher_probs[batch_ids]
            teacher_confidence = teacher_batch.max(dim=1).values
            p_mean_safe = p_mean.clamp_min(1e-8)
            js = 0.5 * (
                (p1 * (p1.clamp_min(1e-8).log() - p_mean_safe.log())).sum(dim=1)
                + (p2 * (p2.clamp_min(1e-8).log() - p_mean_safe.log())).sum(dim=1)
            )
            augmentation_agreement = (
                1.0 - js / math.log(2.0)
            ).clamp(0.0, 1.0)
            gamma = (
                teacher_confidence.clamp_min(1e-8)
                * graph_t["agreement"][batch_ids].clamp_min(1e-8)
                * augmentation_agreement.clamp_min(1e-8)
            ).pow(1.0 / 3.0).detach()

            rho_effective = 1.0 if cfg.reject_mode == "none" else rho
            Q_bar, accepted, rejected, realized_q, ot_diag = interval_partial_sinkhorn(
                teacher_batch, gamma, pi, lower, upper, rho_effective, cfg
            )
            mean_logp = 0.5 * (logp1 + logp2)
            # Eq. (17): do not divide rows by their accepted mass.
            L_ot = -(
                Q_bar[:, :k] * mean_logp
            ).sum() / (B * rho_effective)

            L_self = torch.tensor(0.0, device=device)
            if self_label_enabled:
                hard = (teacher_batch.argmax(dim=1) if cfg.self_labels_from_teacher
                        else p_mean.argmax(dim=1))
                size_ratio = running_cluster_size / running_cluster_size.max().clamp_min(1e-8)
                tau_c = (
                    cfg.self_label_confidence_base
                    - cfg.self_label_tail_relaxation * (1.0 - size_ratio)
                )
                self_label_confidence = (teacher_confidence if cfg.self_labels_from_teacher
                                         else p_mean.max(dim=1).values)
                confidence_ok = self_label_confidence >= tau_c[hard]
                neighbor_hard = p_teacher_neighbors.argmax(dim=2)
                purity = (
                    w_neighbors * (neighbor_hard == hard[:, None]).float()
                ).sum(dim=1)
                reliable = (
                    confidence_ok
                    & (purity >= cfg.self_label_neighbor_purity)
                    & (gamma >= cfg.self_label_reliability)
                    & (accepted >= cfg.self_label_acceptance)
                )
                if reliable.any():
                    L_self = cfg.self_label_weight * 0.5 * (
                        F.cross_entropy(logits1[reliable], hard[reliable])
                        + F.cross_entropy(logits2[reliable], hard[reliable])
                    )

            # ---------------- Cross-view teacher distillation ----------------
            L_xview = torch.zeros((), device=device)
            xview_used_fraction = torch.zeros((), device=device)
            xview_confidence_mean = torch.zeros((), device=device)
            xview_agreement_mean = torch.zeros((), device=device)
            xview_purity_mean = torch.zeros((), device=device)
            xview_covered_clusters = torch.zeros((), device=device)
            if xview_state is not None:
                xview_covered_clusters = torch.tensor(float(
                    xview_state["occupied_selected_clusters"]),device=device)
                xview_mask = xview_state["reliable_mask"][batch_ids]
                xview_used_fraction = xview_mask.float().mean()
                if xview_mask.any():
                    xview_target = xview_state["targets"][batch_ids][xview_mask]
                    xview_weight = xview_state["reliability_weight"][batch_ids][xview_mask]
                    xview_weight = xview_weight / xview_weight.mean().clamp_min(1e-8)
                    temperature = cfg.xview_temperature
                    student_logp1_t = F.log_softmax(
                        logits1[xview_mask] / temperature, dim=1
                    )
                    student_logp2_t = F.log_softmax(
                        logits2[xview_mask] / temperature, dim=1
                    )
                    kl1 = F.kl_div(
                        student_logp1_t, xview_target,
                        reduction="none", log_target=False
                    ).sum(dim=1)
                    kl2 = F.kl_div(
                        student_logp2_t, xview_target,
                        reduction="none", log_target=False
                    ).sum(dim=1)
                    L_xview = (temperature ** 2) * 0.5 * (
                        (xview_weight * kl1).sum()
                        + (xview_weight * kl2).sum()
                    ) / xview_weight.sum().clamp_min(1e-8)
                    xview_confidence_mean = xview_state[
                        "consensus_confidence"
                    ][batch_ids][xview_mask].mean()
                    xview_agreement_mean = xview_state[
                        "inter_view_agreement"
                    ][batch_ids][xview_mask].mean()
                    xview_purity_mean = xview_state[
                        "neighbor_purity"
                    ][batch_ids][xview_mask].mean()

            loss = (
                L_pna
                + cfg.lambda_sep * L_sep
                + cfg.lambda_floor * L_floor
                + lambda_ot * L_ot
                + lambda_anchor * L_anchor
                + L_self
                + lambda_xview * L_xview
            )
            fused_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fused_student.parameters(), cfg.grad_clip)
            fused_optimizer.step()
            ema_update(fused_student, fused_teacher, ema_momentum)

            with torch.no_grad():
                batch_occupancy = torch.bincount(
                    p_mean.argmax(dim=1), minlength=k
                ).float() / B
                running_cluster_size.mul_(0.90).add_(batch_occupancy, alpha=0.10)

            epoch_logs["loss"] += float(loss.detach())
            epoch_logs["pna"] += float(L_pna.detach())
            epoch_logs["ot"] += float(L_ot.detach())
            epoch_logs["anchor"] += float(L_anchor.detach())
            epoch_logs["sep"] += float(L_sep.detach())
            epoch_logs["floor"] += float(L_floor.detach())
            epoch_logs["self"] += float(L_self.detach())
            epoch_logs["xview"] += float(L_xview.detach())
            epoch_logs["xview_used_fraction"] += float(xview_used_fraction.detach())
            epoch_logs["xview_confidence"] += float(xview_confidence_mean.detach())
            epoch_logs["xview_agreement"] += float(xview_agreement_mean.detach())
            epoch_logs["xview_neighbor_purity"] += float(xview_purity_mean.detach())
            epoch_logs["xview_covered_clusters"] += float(xview_covered_clusters.detach())
            epoch_logs["accepted"] += float(accepted.mean().detach())
            epoch_logs["rejected"] += float(rejected.mean().detach())
            epoch_logs["active_bounds"] += ot_diag["active_real_bound_fraction"]
            epoch_logs["any_active_bounds"] += ot_diag["any_active_real_bound"]
            epoch_logs["ot_converged_fraction"] += float(ot_diag["converged"])
            epoch_logs["max_row_residual"] = max(epoch_logs["max_row_residual"], ot_diag["row_mass_max_error"])
            epoch_logs["max_col_residual"] = max(epoch_logs["max_col_residual"], ot_diag["real_column_interval_error"])
            epoch_logs["max_reject_residual"] = max(epoch_logs["max_reject_residual"], ot_diag["reject_mass_error"])
            epoch_logs["sinkhorn_iterations"] += ot_diag["iterations"]

            # ---------------- Independent view heads ----------------
            for v, (student_v, teacher_v, optimizer_v) in enumerate(
                zip(view_students, view_teachers, view_optimizers)
            ):
                Xv = views_t[v]
                xv_batch = Xv[batch_ids]
                xv1 = F.dropout(xv_batch, p=cfg.feature_dropout, training=True)
                xv2 = F.dropout(xv_batch, p=cfg.feature_dropout, training=True)
                _, lv1, pv1 = student_v(xv1)
                _, lv2, pv2 = student_v(xv2)
                pv_mean = 0.5 * (pv1 + pv2)

                view_neighbors, view_neighbor_w = gather_neighbor_probabilities(
                    view_teacher_probs[v],
                    graph_t["view_idx"][v],
                    graph_t["view_w"][v],
                    batch_ids,
                    min(cfg.nbr_per_anchor, graph_t["view_idx"].shape[2]),
                )
                # hbar is aligned to fused cluster IDs. Map it back to this
                # view head's native prototype order for its own PNA loss.
                # The native view histogram is already indexed by this view's
                # unchanged prototype IDs (no inverse permutation required).
                view_prior = hbar[v + 1]
                L_view_pna = 0.5 * (
                    prior_normalized_neighbor_agreement(
                        pv1, view_neighbors, view_neighbor_w, view_prior, cfg.beta
                    )
                    + prior_normalized_neighbor_agreement(
                        pv2, view_neighbors, view_neighbor_w, view_prior, cfg.beta
                    )
                )
                L_view_sep = prototype_separation_loss(student_v)
                L_view_floor = occupancy_floor_loss(
                    pv_mean.mean(dim=0), view_prior, cfg.floor_scale
                )
                view_loss = (
                    L_view_pna
                    + cfg.lambda_sep * L_view_sep
                    + cfg.lambda_floor * L_view_floor
                )
                optimizer_v.zero_grad(set_to_none=True)
                view_loss.backward()
                torch.nn.utils.clip_grad_norm_(student_v.parameters(), cfg.grad_clip)
                optimizer_v.step()
                ema_update(student_v, teacher_v, ema_momentum)

            n_batches += 1

        fused_scheduler.step()
        for scheduler_v in view_schedulers:
            scheduler_v.step()

        for key in epoch_logs:
            if not key.startswith("max_"):
                epoch_logs[key] /= max(1, n_batches)
        epoch_logs.update({
            "epoch": epoch,
            "rho": rho,
            "lambda_ot": lambda_ot,
            "lambda_anchor": lambda_anchor,
            "lambda_xview": lambda_xview,
            "ema_momentum": ema_momentum,
            "effective_n": float(n_eff.cpu()),
            "mean_interval_width": float((upper - lower).mean().cpu()),
            "min_marginal": float(pi.min().cpu()),
            "max_marginal": float(pi.max().cpu()),
            "envelope_spread_mean": float((aligned_histograms.max(dim=0).values - aligned_histograms.min(dim=0).values).mean().cpu()),
            "split_merge_moves": len(split_merge_moves),
        })
        epoch_logs["epoch_sec"] = round(time.perf_counter() - epoch_wall_start, 3)
        if device.type == "cuda":
            epoch_logs["gpu_allocated_gib"] = round(torch.cuda.memory_allocated(device) / 1024**3, 3)
        history.append(epoch_logs)

        if verbose and (
            epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs
        ):
            print(
                f"  epoch {epoch:03d}/{cfg.epochs} "
                f"loss={epoch_logs['loss']:.4f} "
                f"PNA={epoch_logs['pna']:.4f} OT={epoch_logs['ot']:.4f} "
                f"XView={epoch_logs['xview']:.4f} "
                f"XUse={epoch_logs['xview_used_fraction']:.3f} "
                f"XAgree={epoch_logs['xview_agreement']:.3f} "
                f"XPurity={epoch_logs['xview_neighbor_purity']:.3f} "
                f"XCovered={epoch_logs['xview_covered_clusters']:.0f}/{k} "
                f"accept={epoch_logs['accepted']:.3f} "
                f"width={epoch_logs['mean_interval_width']:.4f} "
                f"n_eff={epoch_logs['effective_n']:.1f} "
                f"time={epoch_logs['epoch_sec']:.1f}s"
            )

    # Final EMA predictions and final marginal interval.
    fused_teacher_probs = predict_all(fused_teacher, X_aug_t)
    view_teacher_probs = [
        predict_all(view_teachers[v], views_t[v])
        for v in range(len(views_t))
    ]
    hbar, pi, lower, upper, n_eff, delta, _, _, aligned_histograms = _source_state_for_epoch(
        fused_teacher_probs, view_teacher_probs, graph_t, hbar, cfg
    )

    fused_teacher = fused_teacher.cpu().eval()
    return {
        "epoch0_labels": epoch0_labels,
        "probs": fused_teacher_probs.cpu().numpy().astype(np.float32),
        "anchor_original": anchor_original.copy(),
        "anchor_working": anchor_working.copy(),
        "lower": lower.cpu().numpy(),
        "upper": upper.cpu().numpy(),
        "marginal": pi.cpu().numpy(),
        "effective_n": float(n_eff.cpu()),
        "source_histograms": aligned_histograms.cpu().numpy(),
        "model": fused_teacher,
        "history": history,
        "split_merge_moves": split_merge_moves,
        "anchor_inertia": float(anchor_inertia),
        "ema_momentum": ema_momentum,
        "seed": int(seed),
    }

print("Complete candidate-training routine defined.")




# ===== Original BCT_sim_fixed notebook, code cell 23 =====
def _anchor_centers(X_augmented: np.ndarray, labels: np.ndarray, k: int):
    centers = np.zeros((k, X_augmented.shape[1]), dtype=np.float32)
    for c in range(k):
        mask = labels == c
        if mask.any():
            centers[c] = X_augmented[mask].mean(axis=0)
    return l2_normalize_np(centers)

def _align_probabilities_np(reference: np.ndarray, other: np.ndarray):
    """Hungarian-align other probabilities to the reference cluster order."""
    reference = np.asarray(reference, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if reference.shape != other.shape or reference.ndim != 2:
        raise ValueError("Probability matrices must have identical [N,K] shapes")
    cooccurrence = reference.T @ other
    rows, cols = linear_sum_assignment(-cooccurrence)
    order = np.empty(reference.shape[1], dtype=np.int64)
    order[rows] = cols
    return other[:, order].astype(np.float32), order


def _candidate_peer_scores(predictions: List[np.ndarray]):
    scores = []
    for i, pred in enumerate(predictions):
        peers = [
            normalized_mutual_info_score(pred, predictions[j])
            for j in range(len(predictions)) if j != i
        ]
        scores.append(float(np.mean(peers)) if peers else 1.0)
    return scores


def _per_view_graph_agreement(prediction: np.ndarray, graph: Dict[str, Any]):
    values = []
    for idx, weights in zip(graph["view_idx"], graph["view_w"]):
        same = (prediction[idx] == prediction[:, None]).astype(np.float32)
        values.append(float((weights * same).sum(axis=1).mean()))
    return values


def select_bcpt_head(candidates: List[Dict[str, Any]],
                     X_augmented: np.ndarray,
                     graph: Dict[str, Any],
                     k: int,
                     cfg: BCPTConfig = CFG,
                     views: Optional[List[np.ndarray]] = None):
    """Select a label-free output from trained, consensus and safeguard pools.

    Consensus probabilities are aligned to the maximum-peer-NMI medoid. The
    augmented anchor and same-graph spectral partition are always eligible when
    ``use_baseline_candidates`` is enabled, preventing the learned output from
    being chosen merely because it passes an internal utility gate.
    """
    if not candidates:
        raise ValueError("No candidate heads to select")
    if cfg.prediction_mode not in {"selected", "consensus"}:
        raise ValueError("prediction_mode must be 'selected' or 'consensus'")

    trained_predictions = [c["probs"].argmax(axis=1) for c in candidates]
    peer_scores = _candidate_peer_scores(trained_predictions)
    reference_index = int(np.argmax(peer_scores))

    pool = []
    for i, candidate in enumerate(candidates):
        entry = dict(candidate)
        entry.update({
            "output_type": "trained",
            "source_candidate_index": i,
            "fallback": False,
        })
        pool.append(entry)

    if cfg.prediction_mode == "consensus":
        reference_probs = candidates[reference_index]["probs"]
        aligned_probs, consensus_orders = [], []
        for candidate in candidates:
            aligned, order = _align_probabilities_np(
                reference_probs, candidate["probs"]
            )
            aligned_probs.append(aligned)
            consensus_orders.append(order)
        consensus = dict(candidates[reference_index])
        consensus.update({
            "probs": np.mean(np.stack(aligned_probs), axis=0).astype(np.float32),
            "output_type": "consensus",
            "source_candidate_index": reference_index,
            "consensus_orders": consensus_orders,
            "consensus_models": [c["model"] for c in candidates],
            "fallback": False,
        })
        pool.append(consensus)

    if cfg.use_baseline_candidates:
        anchor_source = candidates[reference_index]
        anchor_labels = anchor_source["anchor_original"].copy()
        anchor_entry = dict(anchor_source)
        anchor_entry.update({
            "probs": np.eye(k, dtype=np.float32)[anchor_labels],
            "model": None,
            "output_type": "anchor",
            "source_candidate_index": reference_index,
            "anchor_centers": _anchor_centers(X_augmented, anchor_labels, k),
            "fallback_anchor": anchor_labels,
            "fallback": True,
        })
        pool.append(anchor_entry)

        phi = graph.get("spectral_coordinates")
        if phi is not None:
            spectral_model = KMeans(
                n_clusters=k, n_init=20, max_iter=500,
                random_state=2029, algorithm="lloyd"
            ).fit(phi)
            spectral_labels = spectral_model.labels_.astype(np.int64)
            spectral_entry = dict(anchor_source)
            spectral_entry.update({
                "probs": np.eye(k, dtype=np.float32)[spectral_labels],
                "model": None,
                "output_type": "spectral",
                "source_candidate_index": reference_index,
                "spectral_model": spectral_model,
                "fallback": True,
            })
            pool.append(spectral_entry)

    pool_predictions = [c["probs"].argmax(axis=1) for c in pool]
    eligible, candidate_diagnostics = [], []
    for i, candidate in enumerate(pool):
        pred = pool_predictions[i]
        lower = candidate["lower"]
        quality = label_free_utility(pred, X_augmented, graph, lower)
        anchor_quality = label_free_utility(
            candidate["anchor_original"], X_augmented, graph, lower
        )
        if candidate["output_type"] == "trained":
            mean_peer_nmi = peer_scores[i] if len(candidates) > 1 else 0.0
        else:
            mean_peer_nmi = float(np.mean([
                normalized_mutual_info_score(pred, trained_pred)
                for trained_pred in trained_predictions
            ]))
        per_view_graph = _per_view_graph_agreement(pred, graph)
        original_margins = (
            [_view_centroid_margin(v, pred, k) for v in views]
            if views is not None else []
        )
        view_graph_score = float(np.mean(per_view_graph))
        original_margin = float(np.mean(original_margins)) if original_margins else 0.0
        anchor_nmi = normalized_mutual_info_score(
            pred, candidate["anchor_original"]
        )
        is_baseline = candidate["output_type"] in {"anchor", "spectral"}
        passes = is_baseline or ((not cfg.use_selection_gate or (
            quality["all_clusters_occupied"]
            and quality["utility"] >= anchor_quality["utility"]
        )) and (not cfg.use_anchor_nmi_gate or anchor_nmi >= cfg.anchor_nmi_threshold))
        if cfg.prediction_mode == "consensus" and candidate["output_type"] == "trained":
            passes = False
        ranking_score = (
            quality["utility"]
            + cfg.selection_peer_weight * mean_peer_nmi
            + cfg.selection_view_graph_weight * view_graph_score
            + cfg.selection_original_margin_weight * original_margin
        )
        record = {
            "candidate_index": i,
            "source_candidate_index": int(candidate["source_candidate_index"]),
            "output_type": candidate["output_type"],
            "eligible": bool(passes),
            "utility": quality["utility"],
            "anchor_utility": anchor_quality["utility"],
            "mean_peer_nmi": mean_peer_nmi,
            "view_graph_agreement": view_graph_score,
            "original_view_margin": original_margin,
            "anchor_nmi": float(anchor_nmi),
            "ranking_score": float(ranking_score),
            "occupied_clusters": quality["occupied_clusters"],
            "cluster_fractions": quality["cluster_fractions"],
        }
        candidate_diagnostics.append(record)
        if passes:
            eligible.append((float(ranking_score), i))

    # V4.7 strict learned-only safeguard: never report an anchor as BCPT.
    if cfg.prediction_mode == "selected" and not cfg.use_baseline_candidates:
        viable = []
        preferred = []
        for v47_index, v47_record in enumerate(candidate_diagnostics):
            if v47_record.get("output_type") != "trained":
                continue
            if int(v47_record["occupied_clusters"]) != k:
                continue
            v47_candidate = pool[v47_index]
            v47_probs = np.asarray(v47_candidate["probs"])
            v47_score = float(v47_record["ranking_score"])
            if (v47_candidate.get("model") is None
                    or v47_probs.ndim != 2 or v47_probs.shape[1] != k
                    or not np.isfinite(v47_probs).all()
                    or not np.isfinite(v47_score)
                    or len(np.unique(v47_probs.argmax(axis=1))) != k):
                continue
            viable.append((v47_score, v47_index))
            if bool(v47_record.get("eligible", False)):
                preferred.append((v47_score, v47_index))
        if not viable:
            raise RuntimeError("V4.7 strict learned-only mode: no noncollapsed trained head")
        # Keep the existing gate's preferences when a viable head passes.
        # Otherwise choose the best noncollapsed trained head, never the anchor.
        v47_score, v47_index = max(preferred or viable)
        v47_result = dict(pool[v47_index])
        v47_result.update({
            "selected_candidate_index": int(v47_index),
            "selection_diagnostics": candidate_diagnostics,
            "selection_utility": float(candidate_diagnostics[v47_index]["utility"]),
            "robust_selection_score": float(v47_score),
            "fallback": False,
            "output_type": "trained",
        })
        v47_result.setdefault("anchor_centers", None)
        print(f"[STRICT V4.7] head={v47_index} score={v47_score:.5f} "
              f"eligible={bool(preferred)} fallback=False", flush=True)
        return v47_result

    if eligible:
        _, best_index = max(eligible)
        selected = dict(pool[best_index])
        selected["fallback"] = bool(
            selected["output_type"] in {"anchor", "spectral"}
        )
        selected["selected_candidate_index"] = int(best_index)
        selected["selection_diagnostics"] = candidate_diagnostics
        selected["selection_utility"] = candidate_diagnostics[best_index]["utility"]
        selected["robust_selection_score"] = candidate_diagnostics[best_index]["ranking_score"]
        selected.setdefault("anchor_centers", None)
        if cfg.use_anchor_blend and not selected["fallback"]:
            # Explicit add-back control: 90% learned prediction and 10% original
            # anchor one-hot; never present as the complete-method default.
            anchor = np.eye(k, dtype=np.float32)[selected["anchor_original"]]
            selected["probs"] = 0.90 * selected["probs"] + 0.10 * anchor
        return selected

    # V3-compatible last resort when safeguards are disabled and no head passes.
    anchor_scores = []
    for i, candidate in enumerate(candidates):
        score = label_free_utility(
            candidate["anchor_original"], X_augmented, graph, candidate["lower"]
        )["utility"]
        anchor_scores.append((score, i))
    best_anchor_score, best_index = max(anchor_scores)
    fallback_candidate = candidates[best_index]
    anchor_labels = fallback_candidate["anchor_original"].copy()
    result = dict(fallback_candidate)
    result.update({
        "probs": np.eye(k, dtype=np.float32)[anchor_labels],
        "model": None,
        "output_type": "anchor",
        "source_candidate_index": int(best_index),
        "fallback": True,
        "selected_candidate_index": int(best_index),
        "selection_diagnostics": candidate_diagnostics,
        "selection_utility": float(best_anchor_score),
        "robust_selection_score": float(best_anchor_score),
        "anchor_centers": _anchor_centers(X_augmented, anchor_labels, k),
        "fallback_anchor": anchor_labels,
    })
    return result

def make_long_tailed_indices(labels: np.ndarray, k: int,
                             imbalance_ratio: float, seed: int = 0):
    """Controlled exponential long-tail subset; labels are used only to build the benchmark."""
    if imbalance_ratio < 1.0:
        raise ValueError("imbalance_ratio must be >= 1")
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=k)
    if np.any(counts == 0):
        raise ValueError("Every class must be represented before long-tail sampling")
    rng = np.random.default_rng(seed)
    order = rng.permutation(k)
    relative = imbalance_ratio ** (-np.arange(k) / max(k - 1, 1))
    scale = float(np.min(counts[order] / relative))
    targets_ordered = np.maximum(1, np.floor(scale * relative).astype(int))
    targets = np.zeros(k, dtype=int)
    targets[order] = targets_ordered
    selected = []
    for c in range(k):
        ids = np.flatnonzero(labels == c)
        selected.append(rng.choice(ids, size=min(targets[c], len(ids)), replace=False))
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return indices.astype(np.int64), targets

print("Label-free candidate selection and long-tail benchmark helper defined.")

def experiment_variant_name(cfg: BCPTConfig) -> str:
    flags = {
        "marginal": cfg.marginal_mode,
        "transport": cfg.transport_mode,
        "reject": cfg.reject_mode,
        "spectral": cfg.use_spectral_input,
        "split_merge": cfg.use_split_merge,
        "anchor_retention": cfg.use_anchor_retention,
        "selection_gate": cfg.use_selection_gate,
        "anchor_nmi_gate": cfg.use_anchor_nmi_gate,
        "anchor_blend": cfg.use_anchor_blend,
        "batch_slack": cfg.use_batch_slack,
        "prediction_mode": cfg.prediction_mode,
        "baseline_candidates": cfg.use_baseline_candidates,
        "ema_half_life": cfg.ema_half_life_epochs,
        "drop_trivial": cfg.spectral_drop_trivial,
    }
    if flags == {
        "marginal": "envelope", "transport": "interval",
        "reject": "reliability", "spectral": True, "split_merge": True,
        "anchor_retention": True, "selection_gate": True,
        "anchor_nmi_gate": False, "anchor_blend": False, "batch_slack": True,
        "prediction_mode": "consensus", "baseline_candidates": True,
        "ema_half_life": 5.0, "drop_trivial": True,
    } and not cfg.run_tag and cfg.cluster_count_offset == 0:
        return "complete"
    changed = []
    if cfg.marginal_mode != "envelope": changed.append(cfg.marginal_mode + "_marginal")
    if cfg.transport_mode != "interval": changed.append(cfg.transport_mode)
    if cfg.reject_mode != "reliability": changed.append(cfg.reject_mode + "_reject")
    for key, enabled in [
        ("spectral", cfg.use_spectral_input),
        ("split_merge", cfg.use_split_merge),
        ("anchor_retention", cfg.use_anchor_retention),
        ("selection_gate", cfg.use_selection_gate),
        ("batch_slack", cfg.use_batch_slack),
    ]:
        if not enabled: changed.append("no_" + key)
    if cfg.use_anchor_nmi_gate: changed.append("anchor_nmi_gate")
    if cfg.use_anchor_blend: changed.append("anchor_blend")
    if cfg.prediction_mode != "consensus": changed.append(cfg.prediction_mode + "_heads")
    if not cfg.use_baseline_candidates: changed.append("no_baseline_candidates")
    if cfg.ema_half_life_epochs != 5.0:
        ema_tag = "fixed" if cfg.ema_half_life_epochs is None else f"{cfg.ema_half_life_epochs:g}"
        changed.append("ema_" + ema_tag)
    if not cfg.spectral_drop_trivial: changed.append("keep_trivial_spectral")
    if cfg.cluster_count_offset: changed.append(f"Koffset{cfg.cluster_count_offset:+d}")
    if cfg.run_tag: changed.append("tag_" + cfg.run_tag)
    return "__".join(changed) or "complete"




# ===== Original BCT_sim_fixed notebook, code cell 25 =====
def record_run_progress(dataset: str, experiment: str, stage: str,
                        seed=None, candidate=None, detail: str = ""):
    """Durably report actual execution progress. This file has NO metrics."""
    from datetime import datetime, timezone
    progress_file = OUTPUT_ROOT / "run_progress.json"
    try:
        if progress_file.is_file():
            with open(progress_file, encoding="utf-8") as fh:
                state = json.load(fh)
        else:
            state = {"schema": 1, "runs": {}}
        if not isinstance(state.get("runs"), dict):
            state["runs"] = {}
    except (OSError, json.JSONDecodeError, ValueError):
        state = {"schema": 1, "runs": {}}
    entry = {
        "dataset": str(dataset), "experiment": str(experiment),
        "stage": str(stage), "outer_seed": None if seed is None else int(seed),
        "candidate_index": None if candidate is None else int(candidate),
        "detail": str(detail)[:1500],
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    state["runs"][f"{dataset}/{experiment}"] = entry
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    temp = progress_file.with_suffix(".json.tmp")
    with open(temp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
    os.replace(temp, progress_file)
    print(f"[PROGRESS] {dataset}/{experiment}: {stage}"
          + (f"; seed={seed}" if seed is not None else "")
          + (f"; head={candidate+1}" if candidate is not None else "")
          + (f"; {detail}" if detail else ""), flush=True)


def run_transductive_dataset(
    dataset_name: str,
    cfg: BCPTConfig = CFG,
    outer_seeds: List[int] = OUTER_SEEDS,
    candidate_heads: int = CANDIDATE_HEADS,
    imbalance_ratio: Optional[float] = None,
    verbose: bool = True,
):
    start_time = time.time()
    experiment_label = "clean" if imbalance_ratio is None else f"IR{imbalance_ratio:g}"
    pre_dir = (OUTPUT_ROOT / "paper" / dataset_name / experiment_label
               / experiment_variant_name(cfg))
    seed_file, cfg_file = pre_dir / "per_seed_results.csv", pre_dir / "run_config.json"
    if seed_file.is_file() and cfg_file.is_file():
        with cfg_file.open(encoding="utf-8") as fh:
            prev_config = json.load(fh)
        if prev_config.get("config") == _config_json_safe(cfg) and int(prev_config.get("candidate_heads", -1)) == candidate_heads:
            previous_rows = pd.read_csv(seed_file)
            if {"method", "seed", "scope", "run_complete"}.issubset(previous_rows.columns):
                complete = previous_rows.loc[
                    previous_rows["method"].eq("BCPT-Med") &
                    previous_rows["scope"].eq("measured_medmnist") &
                    previous_rows["run_complete"].astype(str).str.lower().isin(["true", "1"]), "seed"
                ].astype(int)
                if set(map(int, outer_seeds)).issubset(set(complete.tolist())):
                    stamp(f"[RESUME COMPLETE] {dataset_name}/{experiment_label}: "
                          f"all requested outer seeds saved; no features or graph reloaded")
                    record_run_progress(dataset_name, experiment_label, "experiment_completed",
                                        detail="resume_all_seeds_completed")
                    return previous_rows.to_dict(orient="records")
    record_run_progress(dataset_name, experiment_label, "loading_or_extracting_features")
    views, labels_eval, k, info = load_medmnist_views(
        dataset_name, split=cfg.data_split, image_size=IMAGE_SIZE, device=DEVICE
    )

    stamp(f"[TIMING] {dataset_name}/{experiment_label} views ready after {time.time()-start_time:.1f}s")
    true_k = k
    if cfg.cluster_count_offset:
        k += cfg.cluster_count_offset
        if k < 2 or k >= len(labels_eval):
            raise ValueError(f"Invalid requested K={k}")
    # Optional controlled long-tail construction. The returned labels are not
    # passed into graph construction or any training/selection function.
    if imbalance_ratio is not None:
        subset_idx, target_counts = make_long_tailed_indices(
            labels_eval, true_k, imbalance_ratio, seed=0
        )
        views = [v[subset_idx] for v in views]
        labels_eval = labels_eval[subset_idx]
        print(f"[long-tail] IR={imbalance_ratio}; target counts={target_counts.tolist()}")

    graph = build_consensus_graph(
        views, k_nn=cfg.k_nn, chunk_size=cfg.knn_chunk_size, device=DEVICE
    )
    spectral_m = (k - 1 if cfg.spectral_dim == "K-1" else
                  k if cfg.spectral_dim is None else int(cfg.spectral_dim))
    phi = compute_spectral_coordinates(
        graph, spectral_m, drop_trivial=cfg.spectral_drop_trivial
    )
    fusion_diagnostics = None
    if cfg.fusion_mode == "auto":
        effective_view_weights, effective_spectral_weight, fusion_diagnostics = choose_unsupervised_fusion(
            views, phi, graph, k, cfg
        )
    else:
        effective_view_weights = tuple(cfg.view_weights)
        effective_spectral_weight = cfg.spectral_weight
    fused_features, X_augmented = build_augmented_features(
        views, phi, use_spectral=cfg.use_spectral_input,
        spectral_weight=effective_spectral_weight,
        view_weights=effective_view_weights,
    )
    stamp(f"[FUSION] {dataset_name} mode={cfg.fusion_mode} "
          f"view_weights={effective_view_weights} spectral_weight={effective_spectral_weight}")

    stamp(f"[TIMING] {dataset_name}/{experiment_label} graph and spectral ready after {time.time()-start_time:.1f}s")
    record_run_progress(dataset_name, experiment_label, "graph_ready",
                        detail=f"samples={len(labels_eval)}, classes={k}")
    result_rows = []
    selected_predictions = {}
    seed_diagnostics = []
    epoch_rows, interval_rows, selection_rows, move_rows, class_rows = [], [], [], [], []

    # Checkpoint after EVERY outer seed. An interrupted five-seed experiment
    # preserves all seeds that completed. Resuming a run with a different config
    # is rejected to prevent mixing non-comparable settings in one CSV.
    output_dir = (OUTPUT_ROOT / "paper" / dataset_name / experiment_label
                  / experiment_variant_name(cfg))
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_config_file = output_dir / "run_config.json"
    existing_per_seed_file = output_dir / "per_seed_results.csv"
    if existing_per_seed_file.exists() and existing_config_file.exists():
        with open(existing_config_file, encoding="utf-8") as fh:
            old_config = json.load(fh)
        if old_config.get("config") != _config_json_safe(cfg) or int(old_config.get("candidate_heads", -1)) != candidate_heads:
            raise RuntimeError(
                f"Results in {output_dir} were produced with a different configuration "
                "or candidate-head count. Select a fresh BCPT_RESULTS_DIR/run_tag "
                "instead of silently mixing them."
            )
    elif existing_per_seed_file.exists():
        raise RuntimeError(f"Found {existing_per_seed_file} without run_config.json; resolve before resuming")

    def _previous_csv(name):
        path = output_dir / name
        if path.is_file():
            return pd.read_csv(path).to_dict(orient="records")
        return []

    if existing_per_seed_file.is_file():
        prior_rows = _previous_csv("per_seed_results.csv")
        completed = set()
        for seed in outer_seeds:
            exact = [r for r in prior_rows if str(r.get("method")) == "BCPT-Med"
                     and int(r.get("seed", -1)) == int(seed)
                     and str(r.get("scope")) == "measured_medmnist"
                     and str(r.get("run_complete", "")).lower() in ("true", "1")]
            if len(exact) == 1:
                completed.add(int(seed))
        result_rows = [r for r in prior_rows if int(r.get("seed", -1)) in completed]
        epoch_rows = [r for r in _previous_csv("epoch_diagnostics.csv") if int(r.get("seed", -1)) in completed]
        interval_rows = [r for r in _previous_csv("credal_intervals.csv") if int(r.get("seed", -1)) in completed]
        selection_rows = [r for r in _previous_csv("candidate_selection.csv") if int(r.get("seed", -1)) in completed]
        move_rows = [r for r in _previous_csv("split_merge_events.csv") if int(r.get("seed", -1)) in completed]
        class_rows = [r for r in _previous_csv("per_class_recall.csv") if int(r.get("seed", -1)) in completed]
        diagnostics_file = output_dir / "seed_diagnostics.json"
        if diagnostics_file.exists():
            with open(diagnostics_file, encoding="utf-8") as f:
                seed_diagnostics = [d for d in json.load(f) if int(d.get("outer_seed", -1)) in completed]
        prediction_file = output_dir / "predictions_and_eval_labels.npz"
        if prediction_file.exists():
            with np.load(prediction_file) as pred_data:
                selected_predictions = {k: pred_data[k].copy() for k in pred_data.files
                                        if k != "labels_for_posthoc_evaluation"
                                        and any(k.endswith(f"seed_{j}") for j in completed)}
        if completed:
            print(f"[RESUME] {dataset_name}/{experiment_label}: skipping completed outer seeds {sorted(completed)}")
    else:
        completed = set()

    def _save_progress():
        def _atomic_csv(name, rows, template):
            dataframe = pd.DataFrame(rows) if rows else pd.DataFrame(columns=template)
            tmp = output_dir / ("." + name + ".tmp")
            dataframe.to_csv(tmp, index=False)
            os.replace(tmp, output_dir / name)
        _atomic_csv("per_seed_results.csv", result_rows,
                    ["dataset", "experiment", "seed", "method", "ACC", "NMI", "ARI", "scope"])
        _atomic_csv("summary_mean_std.csv", summarize_results(result_rows).to_dict(orient="records"),
                    ["dataset", "experiment", "method"])
        for name, rows, cols in [
            ("per_class_recall.csv", class_rows, ["dataset", "experiment", "seed", "true_class", "recall"]),
            ("epoch_diagnostics.csv", epoch_rows, ["dataset", "experiment", "seed", "candidate", "epoch"]),
            ("credal_intervals.csv", interval_rows, ["dataset", "experiment", "seed", "candidate", "lower", "upper"]),
            ("candidate_selection.csv", selection_rows, ["dataset", "experiment", "seed", "candidate_index", "eligible"]),
            ("split_merge_events.csv", move_rows, ["dataset", "experiment", "seed", "candidate", "epoch"]),
        ]:
            _atomic_csv(name, rows, cols)
        tmp_npz = output_dir / ".predictions_and_eval_labels.tmp.npz"
        np.savez_compressed(tmp_npz, labels_for_posthoc_evaluation=labels_eval, **selected_predictions)
        os.replace(tmp_npz, output_dir / "predictions_and_eval_labels.npz")
        files_to_save = {
            "fusion_selection.json": {
                "mode": cfg.fusion_mode,
                "effective_view_weights": list(effective_view_weights),
                "effective_spectral_weight": effective_spectral_weight,
                "ranked_label_free_candidates": fusion_diagnostics or [],
                "note": "No ground-truth labels were used to select fusion.",
            },
            "run_config.json": {"config": _config_json_safe(cfg), "dataset": dataset_name,
                                "experiment": experiment_label, "outer_seeds": list(outer_seeds),
                                "candidate_heads": candidate_heads,
                                "encoder_ids": [DINO_MODEL_NAME, BIOMEDCLIP_HF_ID],
                                "image_size": IMAGE_SIZE, "results_are_measured": True,
                                "scope": "measured_medmnist"},
            "provisional_choices.json": PROVISIONAL_CHOICES,
            "seed_diagnostics.json": seed_diagnostics,
        }
        for name, value in files_to_save.items():
            tmp = output_dir / ("." + name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(value, fh, indent=2)
            os.replace(tmp, output_dir / name)
        # Update the status report immediately, not only at the end of Run All.
        manifest_file = OUTPUT_ROOT / "run_manifest.csv"
        if manifest_file.is_file():
            manifest = pd.read_csv(manifest_file)
            which = ((manifest["dataset"] == dataset_name)
                     & (manifest["experiment"] == experiment_label)
                     & (manifest["variant"] == experiment_variant_name(cfg)))
            if which.any():
                done = len({int(r["seed"]) for r in result_rows
                            if r.get("method") == "BCPT-Med" and r.get("scope") == "measured_medmnist"})
                manifest.loc[which, "completed_outer_seeds"] = done
                manifest.loc[which, "status"] = ("completed" if done >= len(PAPER_SEEDS)
                                                 else "partial" if done else "not_run")
                manifest.loc[which, "scope"] = ("measured_medmnist" if done else "planned_only_no_metrics")
                tmp = manifest_file.with_suffix(".tmp")
                manifest.to_csv(tmp, index=False)
                os.replace(tmp, manifest_file)

    for outer_seed in outer_seeds:
        if int(outer_seed) in completed:
            continue
        print(
            f"\n[{dataset_name}] outer seed={outer_seed}; "
            f"training {candidate_heads} independent candidate heads", flush=True
        )
        record_run_progress(dataset_name, experiment_label, "outer_seed_started", seed=outer_seed)
        shared_anchor = spherical_kmeans_labels(X_augmented, k, cfg.anchor_n_init, outer_seed + 40000)
        candidates = []
        for head_index in range(candidate_heads):
            candidate_seed = int(outer_seed * 10007 + head_index * 101 + 17)
            print(f" candidate {head_index + 1}/{candidate_heads}, seed={candidate_seed}", flush=True)
            record_run_progress(dataset_name, experiment_label, "candidate_training",
                                seed=outer_seed, candidate=head_index)
            candidate_start = time.perf_counter()
            candidate = train_one_candidate(
                views, X_augmented, graph, k, cfg, candidate_seed,
                device=DEVICE, verbose=verbose, shared_anchor=shared_anchor
            )
            candidates.append(candidate)
            stamp(f"[CANDIDATE DONE] {dataset_name} seed={outer_seed} "
                  f"head={head_index+1}/{candidate_heads} "
                  f"duration={time.perf_counter()-candidate_start:.1f}s "
                  f"last_loss={candidate['history'][-1]['loss']:.5f}")

        selected = select_bcpt_head(
            candidates, X_augmented, graph, k, cfg, views=views
        )
        prediction = selected["probs"].argmax(axis=1)
        metrics = evaluate_clustering(labels_eval, prediction)
        # Evaluation-time oracle diagnostics ONLY; no semantic labels are fed
        # to any clustering, transport or model selection function.
        _, semantic_mapping = clustering_accuracy(labels_eval, prediction)
        true_prevalence = np.bincount(labels_eval, minlength=true_k) / len(labels_eval)
        oracle_by_predicted_cluster = np.array([
            true_prevalence[semantic_mapping[c]] if c in semantic_mapping else np.nan
            for c in range(k)
        ], dtype=float)
        finite = np.isfinite(oracle_by_predicted_cluster)
        coverage = float(np.mean(
            (oracle_by_predicted_cluster[finite] >= selected["lower"][finite]) &
            (oracle_by_predicted_cluster[finite] <= selected["upper"][finite])
        )) if finite.any() else float("nan")
        marginal_error = (float(np.sum(abs(oracle_by_predicted_cluster - selected["marginal"])))
                          if finite.all() else float("nan"))
        result_rows.append({
            "dataset": dataset_name,
            "experiment": experiment_label,
            "seed": outer_seed,
            "method": "BCPT-Med",
            "fallback": bool(selected["fallback"]),
            "selected_head": int(selected["selected_candidate_index"]),
            "selected_source_head": int(selected["source_candidate_index"]),
            "selected_output_type": selected["output_type"],
            "robust_selection_score": float(selected["robust_selection_score"]),
            "split_merge_moves": len(selected["split_merge_moves"]),
            "effective_n": float(selected["effective_n"]),
            "mean_interval_width": float(np.mean(selected["upper"] - selected["lower"])),
            "selection_utility": float(selected["selection_utility"]),
            "method_variant": experiment_variant_name(cfg),
            "n_samples": len(labels_eval), "n_clusters": k,
            "n_candidate_heads": candidate_heads,
            "training_epochs": cfg.epochs,
            "run_complete": True,
            "scope": "measured_medmnist",
            "true_k": true_k,
            "posthoc_component_coverage": coverage,
            "posthoc_marginal_l1_error": marginal_error,
            "active_clusters_1pct": int((np.bincount(prediction, minlength=k)/len(prediction) >= .01).sum()),
            **metrics,
        })
        for j, candidate in enumerate(candidates):
            selected_predictions[f"initial_head_{j}_seed_{outer_seed}"] = candidate["epoch0_labels"]
            selected_predictions[f"final_head_{j}_seed_{outer_seed}"] = candidate["probs"].argmax(axis=1)
        selected_predictions[f"bcpt_seed_{outer_seed}"] = prediction
        for c_id in np.unique(labels_eval):
            class_rows.append({
                "dataset": dataset_name, "experiment": experiment_label,
                "method": "BCPT-Med", "variant": experiment_variant_name(cfg),
                "seed": outer_seed, "true_class": int(c_id),
                "true_class_count": int((labels_eval == c_id).sum()),
                "true_class_fraction": float((labels_eval == c_id).mean()),
                "recall": float(metrics[f"Recall_class_{int(c_id)}"]),
            })
        for candidate_index, candidate in enumerate(candidates):
            for rec in candidate["history"]:
                epoch_rows.append({"dataset": dataset_name, "experiment": experiment_label,
                                   "seed": outer_seed, "candidate": candidate_index,
                                   "variant": experiment_variant_name(cfg), **rec})
            for c_id, (pi_c, low_c, high_c) in enumerate(zip(
                candidate["marginal"], candidate["lower"], candidate["upper"]
            )):
                source_column = candidate["source_histograms"][:, c_id]
                interval_rows.append({
                    "dataset": dataset_name, "experiment": experiment_label,
                    "seed": outer_seed, "candidate": candidate_index,
                    "cluster_id_unsupervised": c_id,
                    "center": float(pi_c), "lower": float(low_c),
                    "upper": float(high_c), "width": float(high_c-low_c),
                    "source_spread": float(source_column.max()-source_column.min()),
                    "effective_n": float(candidate["effective_n"]),
                    "selected": bool(candidate_index == selected["selected_candidate_index"]),
                    "variant": experiment_variant_name(cfg),
                })
            for move in candidate["split_merge_moves"]:
                move_rows.append({"dataset": dataset_name, "experiment": experiment_label,
                                  "seed": outer_seed, "candidate": candidate_index,
                                  "variant": experiment_variant_name(cfg), **move})
        for selection in selected["selection_diagnostics"]:
            # Selection is complete before evaluation labels enter this block.
            development_metrics = {}
            if cfg.data_split == "val" and selection["output_type"] == "trained":
                head = candidates[selection["source_candidate_index"]]
                for stage, labels in (("initial", head["epoch0_labels"]),
                                      ("final", head["probs"].argmax(axis=1))):
                    report = evaluate_clustering(labels_eval, labels)
                    for metric in ("ACC", "NMI", "ARI", "MacroF1", "BalancedACC", "WorstClassRecall"):
                        development_metrics[f"val_{stage}_{metric}"] = float(report[metric])
            selection_rows.append({"dataset": dataset_name, "experiment": experiment_label,
                                   "seed": outer_seed, "variant": experiment_variant_name(cfg),
                                   "fallback": bool(selected["fallback"]),
                                   "selected": selection["candidate_index"] == selected["selected_candidate_index"],
                                   **selection, **development_metrics})
        seed_diagnostics.append({
            "outer_seed": int(outer_seed),
            "fallback": bool(selected["fallback"]),
            "selected_candidate_index": int(selected["selected_candidate_index"]),
            "selected_source_head": int(selected["source_candidate_index"]),
            "selected_output_type": selected["output_type"],
            "selection_utility": float(selected["selection_utility"]),
            "robust_selection_score": float(selected["robust_selection_score"]),
            "marginal": np.asarray(selected["marginal"]).tolist(),
            "lower": np.asarray(selected["lower"]).tolist(),
            "upper": np.asarray(selected["upper"]).tolist(),
            "effective_n": float(selected["effective_n"]),
            "split_merge_moves": selected["split_merge_moves"],
            "selection_diagnostics": selected["selection_diagnostics"],
            "selected_training_history": selected["history"],
            "source_histograms": selected["source_histograms"].tolist(),
        })
        print(
            f" [BCPT-Med] NMI={metrics['NMI']:.4f} ARI={metrics['ARI']:.4f} "
            f"MacroF1={metrics['MacroF1']:.4f} "
            f"ACC={metrics['ACC']:.4f} "
            f"BAcc={metrics['BalancedACC']:.4f} "
            f"WR={metrics['WorstClassRecall']:.4f} "
            f"output={selected['output_type']} "
            f"fallback={selected['fallback']}"
        )

        # Classical fused-feature k-means control.
        km_labels, _ = spherical_kmeans_labels(
            fused_features, k, n_init=30, seed=outer_seed
        )
        km_metrics = evaluate_clustering(labels_eval, km_labels)
        result_rows.append({
            "dataset": dataset_name, "experiment": experiment_label, "seed": outer_seed,
            "method": "Spherical-k-means", "scope": "measured_medmnist", "fallback": False,
            "selected_head": -1, "split_merge_moves": 0,
            **km_metrics,
        })
        selected_predictions[f"kmeans_seed_{outer_seed}"] = km_labels.astype(int)

        # Same-graph spectral control: use the exact consensus graph S and
        # its leading normalized-affinity eigenvectors, without learned heads.
        spectral_km = KMeans(
            n_clusters=k, n_init=20, max_iter=500,
            random_state=outer_seed, algorithm="lloyd"
        ).fit(phi)
        spectral_metrics = evaluate_clustering(labels_eval, spectral_km.labels_)
        result_rows.append({
            "dataset": dataset_name, "experiment": experiment_label, "seed": outer_seed,
            "method": "Spectral-kNN (same graph)", "scope": "measured_medmnist", "fallback": False,
            "selected_head": -1, "split_merge_moves": 0,
            **spectral_metrics,
        })
        selected_predictions[f"spectral_seed_{outer_seed}"] = spectral_km.labels_.astype(int)

        augmented_labels, _ = shared_anchor
        augmented_metrics = evaluate_clustering(labels_eval, augmented_labels)
        result_rows.append({
            "dataset": dataset_name, "experiment": experiment_label, "seed": outer_seed,
            "method": "Spherical-k-means (augmented)", "scope": "measured_medmnist",
            "fallback": False, "selected_head": -1, "split_merge_moves": 0,
            **augmented_metrics,
        })
        selected_predictions[f"augmented_kmeans_seed_{outer_seed}"] = augmented_labels.astype(int)
        # The seed is complete only after *all* its metrics and controls exist.
        # Persist immediately, so a later interruption does not lose this seed.
        _save_progress()
        record_run_progress(dataset_name, experiment_label, "outer_seed_saved", seed=outer_seed,
                            detail=str(output_dir / "per_seed_results.csv"))
        print(f"[CHECKPOINT] {dataset_name}/{experiment_label} seed={outer_seed}: saved to {output_dir}", flush=True)
        stamp(f"[DATASET TIMING] {dataset_name} elapsed={time.time()-start_time:.1f}s; "
              f"GPU peak GiB=" +
              (f"{torch.cuda.max_memory_allocated() / 1024**3:.2f}" if DEVICE.type == "cuda" else "N/A"))

    # In the resume-only case no training was needed; all prior rows are kept.
    for row in result_rows:
        row.setdefault("runtime_sec_dataset", time.time() - start_time)
    if result_rows:
        _save_progress()
        print(f"[saved] {output_dir} (outer seeds: "
              f"{sorted({int(x['seed']) for x in result_rows if x['method']=='BCPT-Med'})})")
    record_run_progress(dataset_name, experiment_label, "experiment_completed",
                        detail=f"requested_outer_seeds={list(outer_seeds)}")
    return result_rows

def run_all_transductive(
    datasets: List[str] = DATASETS,
    cfg: BCPTConfig = CFG,
    outer_seeds: List[int] = OUTER_SEEDS,
    candidate_heads: int = CANDIDATE_HEADS,
    imbalance_ratios: Optional[List[float]] = None,
    imbalance_datasets: Optional[List[str]] = None,
    verbose: bool = True,
):
    all_rows = []
    for dataset_name in datasets:
        try:
            all_rows.extend(run_transductive_dataset(
                dataset_name, cfg, outer_seeds, candidate_heads,
                imbalance_ratio=None, verbose=verbose
            ))
        except Exception as exc:
            record_run_progress(dataset_name, "clean", "error", detail=repr(exc))
            raise
        run_imbalance = (
            bool(imbalance_ratios)
            and (imbalance_datasets is None or dataset_name in imbalance_datasets)
        )
        if run_imbalance:
            for ratio in imbalance_ratios:
                try:
                    all_rows.extend(run_transductive_dataset(
                        dataset_name, cfg, outer_seeds, candidate_heads,
                        imbalance_ratio=ratio, verbose=verbose
                    ))
                except Exception as exc:
                    record_run_progress(dataset_name, f"IR{ratio:g}", "error", detail=repr(exc))
                    raise
    results = pd.DataFrame(all_rows)
    results_path = OUTPUT_ROOT / "paper" / "all_per_seed_results.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    summary = summarize_results(all_rows)
    summary_path = OUTPUT_ROOT / "paper" / "summary_mean_std.csv"
    summary.to_csv(summary_path, index=False)
    print("\\nPer-seed results:", results_path)
    print("\\nSummary:")
    print(summary.to_string(index=False) if not summary.empty else "No completed seed results yet.")
    return results, summary

print("Transductive experiment runner defined.")




# ===== Original BCT_sim_fixed notebook, code cell 27 =====
def cross_view_consensus_neighbors(
    new_views: List[np.ndarray],
    reference_views: List[np.ndarray],
    k_nn: int = 20,
):
    n_new = new_views[0].shape[0]
    V = len(new_views)
    per_view = []
    for Xnew, Xref in zip(new_views, reference_views):
        Xnew = l2_normalize_np(Xnew)
        Xref = l2_normalize_np(Xref)
        k = min(k_nn, Xref.shape[0])
        idx_all = np.empty((n_new, k), dtype=np.int64)
        val_all = np.empty((n_new, k), dtype=np.float32)
        for start in range(0, n_new, 256):
            end = min(start + 256, n_new)
            sim = Xnew[start:end] @ Xref.T
            idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
            row = np.arange(end - start)[:, None]
            vals = sim[row, idx]
            order = np.argsort(-vals, axis=1)
            idx_all[start:end] = np.take_along_axis(idx, order, axis=1)
            val_all[start:end] = np.take_along_axis(vals, order, axis=1)
        per_view.append((idx_all, val_all))

    all_idx, all_w, all_degree = [], [], []
    width = V * k_nn
    for i in range(n_new):
        agg: Dict[int, List[float]] = {}
        for v in range(V):
            ids, sims = per_view[v]
            for j, s in zip(ids[i], sims[i]):
                agg.setdefault(int(j), []).append(float(s))
        ids_out, scores = [], []
        for j, values in agg.items():
            score = (len(values) / V) * (1.0 + float(np.mean(values))) / 2.0
            ids_out.append(j)
            scores.append(max(score, 1e-8))
        order = np.argsort(-np.asarray(scores))
        ids_out = [ids_out[o] for o in order][:width]
        scores = [scores[o] for o in order][:width]
        degree = max(float(np.sum(scores)), 1e-12)
        all_degree.append(degree)
        scores = np.asarray(scores, dtype=np.float32)
        scores = scores / max(float(scores.sum()), 1e-12)
        all_idx.append(ids_out)
        all_w.append(scores.tolist())

    idx_pad, w_pad = _pad_neighbor_rows(all_idx, all_w, width)
    return idx_pad, w_pad, np.asarray(all_degree, dtype=np.float64)

def nystrom_extend_spectral(new_views: List[np.ndarray],
                            reference_views: List[np.ndarray],
                            reference_graph: Dict[str, Any],
                            k_nn: int = 20):
    idx, row_weights, new_degree = cross_view_consensus_neighbors(
        new_views, reference_views, k_nn
    )
    ref_degree = np.maximum(reference_graph["degree"], 1e-12)
    eigvals = reference_graph["eigenvalues"]
    eigvecs = reference_graph["eigenvectors"]

    # Use raw cross-affinity scale for the normalized-adjacency Nyström formula.
    # The row-normalized weights preserve the local neighbor distribution.
    rows = []
    for i in range(len(idx)):
        valid = row_weights[i] > 0
        js = idx[i, valid]
        ws = row_weights[i, valid]
        raw_affinity = ws * new_degree[i]
        normalized_affinity = raw_affinity / np.sqrt(
            max(new_degree[i], 1e-12) * ref_degree[js]
        )
        rows.append((normalized_affinity[:, None] * eigvecs[js]).sum(axis=0))
    extended = np.stack(rows, axis=0)
    extended = extended / np.maximum(eigvals[None, :], 1e-8)
    return l2_normalize_np(extended.astype(np.float32))

def run_inductive_dataset(
    dataset_name: str,
    cfg: BCPTConfig = CFG,
    outer_seed: int = 0,
    candidate_heads: int = CANDIDATE_HEADS,
):
    # Fit on unlabeled official training split.
    train_views, _train_labels_unused, k, _ = load_medmnist_views(
        dataset_name, split="train", image_size=IMAGE_SIZE, device=DEVICE
    )
    test_views, test_labels_eval_only, k_test, _ = load_medmnist_views(
        dataset_name, split="test", image_size=IMAGE_SIZE, device=DEVICE
    )
    if k_test != k:
        raise ValueError("Train/test MedMNIST metadata disagree on K")

    graph_train = build_consensus_graph(
        train_views, cfg.k_nn, cfg.knn_chunk_size, DEVICE
    )
    spectral_m = (k - 1 if cfg.spectral_dim == "K-1" else
                  k if cfg.spectral_dim is None else int(cfg.spectral_dim))
    phi_train = compute_spectral_coordinates(
        graph_train, spectral_m, drop_trivial=cfg.spectral_drop_trivial
    )
    if cfg.fusion_mode == "auto":
        vw, sw, _ = choose_unsupervised_fusion(train_views, phi_train, graph_train, k, cfg)
    else:
        vw, sw = cfg.view_weights, cfg.spectral_weight
    fused_train, X_aug_train = build_augmented_features(
        train_views, phi_train, use_spectral=cfg.use_spectral_input,
        spectral_weight=sw, view_weights=vw
    )

    shared_anchor = spherical_kmeans_labels(X_aug_train, k, cfg.anchor_n_init, outer_seed + 30000)
    candidates = []
    for h in range(candidate_heads):
        candidates.append(train_one_candidate(
            train_views, X_aug_train, graph_train, k, cfg,
            seed=outer_seed * 10007 + h * 101 + 17,
            device=DEVICE, verbose=True, shared_anchor=shared_anchor
        ))
    selected = select_bcpt_head(
        candidates, X_aug_train, graph_train, k, cfg, views=train_views
    )

    # Extend the training spectral basis to unseen test samples.
    phi_test = nystrom_extend_spectral(
        test_views, train_views, graph_train, cfg.k_nn
    )
    fused_test, X_aug_test = build_augmented_features(
        test_views, phi_test, use_spectral=cfg.use_spectral_input,
        spectral_weight=sw, view_weights=vw
    )

    if selected["output_type"] == "spectral":
        test_prediction = selected["spectral_model"].predict(phi_test)
    elif selected["output_type"] == "anchor":
        centers = selected["anchor_centers"]
        test_prediction = (X_aug_test @ centers.T).argmax(axis=1)
    elif selected["output_type"] == "consensus":
        Xtest_t = torch.as_tensor(X_aug_test, dtype=torch.float32, device=DEVICE)
        test_aligned = []
        for model, order in zip(
            selected["consensus_models"], selected["consensus_orders"]
        ):
            model = model.to(DEVICE).eval()
            probabilities = predict_all(model, Xtest_t).cpu().numpy()
            test_aligned.append(probabilities[:, order])
            model.cpu()
        test_prob = np.mean(np.stack(test_aligned), axis=0)
        test_prediction = test_prob.argmax(axis=1)
    else:
        model = selected["model"].to(DEVICE).eval()
        Xtest_t = torch.as_tensor(X_aug_test, dtype=torch.float32, device=DEVICE)
        test_prob = predict_all(model, Xtest_t)
        test_prediction = test_prob.argmax(dim=1).cpu().numpy()
        selected["model"] = model.cpu()

    metrics = evaluate_clustering(test_labels_eval_only, test_prediction)
    result = {
        "dataset": dataset_name,
        "protocol": "inductive_train_to_test", "experiment": "inductive",
        "method": "BCPT-Med", "scope": "measured_medmnist",
        "variant": experiment_variant_name(cfg),
        "seed": outer_seed,
        "fallback": bool(selected["fallback"]),
        "selected_output_type": selected["output_type"],
        "selected_source_head": int(selected["source_candidate_index"]),
        "split_merge_moves": len(selected["split_merge_moves"]),
        **metrics,
    }
    output_dir = OUTPUT_ROOT / "paper" / dataset_name / "inductive" / experiment_variant_name(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Train-only inductive controls. Test labels are used AFTER predicting.
    km_train, _ = spherical_kmeans_labels(fused_train, k, cfg.anchor_n_init, outer_seed)
    km_centers = _anchor_centers(fused_train, km_train, k)
    km_prediction = np.argmax(fused_test @ km_centers.T, axis=1)
    spectral_model = KMeans(n_clusters=k, n_init=20, random_state=outer_seed).fit(phi_train)
    spectral_prediction = spectral_model.predict(phi_test)
    augmented_train, _ = shared_anchor
    augmented_centers = _anchor_centers(X_aug_train, augmented_train, k)
    augmented_prediction = np.argmax(X_aug_test @ augmented_centers.T, axis=1)
    rows = [result]
    for name, pred in [
        ("Spherical-k-means", km_prediction),
        ("Spectral-kNN (Nyström)", spectral_prediction),
        ("Spherical-k-means (augmented)", augmented_prediction),
    ]:
        rows.append({"dataset": dataset_name, "experiment": "inductive",
                     "protocol": "inductive_train_to_test", "seed": outer_seed,
                     "method": name, "variant": experiment_variant_name(cfg),
                     "scope": "measured_medmnist", "fallback": False,
                     **evaluate_clustering(test_labels_eval_only, pred)})
    per_seed_file = output_dir / "per_seed_results.csv"
    new_rows = pd.DataFrame(rows)
    if per_seed_file.exists():
        previous_rows = pd.read_csv(per_seed_file)
        previous_rows = previous_rows[previous_rows["seed"] != outer_seed]
        new_rows = pd.concat([previous_rows, new_rows], ignore_index=True)
    new_rows.to_csv(per_seed_file, index=False)
    summarize_results(new_rows.to_dict(orient="records")).to_csv(
        output_dir / "summary_mean_std.csv", index=False)
    np.savez_compressed(
        output_dir / f"inductive_predictions_seed{outer_seed}.npz",
        prediction=test_prediction,
        spectral_prediction=spectral_prediction,
        kmeans_prediction=km_prediction,
        augmented_kmeans_prediction=augmented_prediction,
        labels_for_posthoc_evaluation=test_labels_eval_only,
    )
    print(result)
    return result

print("Inductive Nyström extension and runner defined.")



# ===== Original BCT_sim_fixed notebook, code cell 29 =====
def run_algorithmic_self_tests(write_csv: bool = True):
    records = []
    def record(test, passed, detail=""):
        records.append({"test": test, "passed": bool(passed),
                        "scope": "synthetic_validation_not_paper_result",
                        "detail": str(detail)})
        if not passed:
            raise AssertionError(f"{test} failed: {detail}")

    set_seed(7)
    cfg_test = copy.deepcopy(CFG)
    cfg_test.sinkhorn_iters = 40
    cfg_test.solver_max_extra_iters = 750
    B, K = 48, 4
    p = F.softmax(torch.randn(B, K, device=DEVICE), dim=1)
    pi = torch.tensor([.4, .3, .2, .1], device=DEVICE)
    lo = torch.tensor([.30, .20, .10, .04], device=DEVICE)
    hi = torch.tensor([.50, .40, .30, .20], device=DEVICE)
    gamma = torch.linspace(.05, .98, B, device=DEVICE)
    rho = .73
    Qbar, accepted, rejected, q, diag = interval_partial_sinkhorn(
        p, gamma, pi, lo, hi, rho, cfg_test
    )
    record("OT row sums", diag["row_mass_max_error"] < 1e-4, diag)
    record("OT fixed reject mass", diag["reject_mass_error"] < 1e-4, diag)
    record("OT column feasibility", diag["real_column_interval_error"] < 1e-4, diag)
    record("OT accepted + rejected per row", bool(torch.allclose(
        accepted + rejected, torch.ones(B, device=DEVICE), atol=1e-4)), diag)

    cfg_point = copy.deepcopy(cfg_test)
    cfg_point.marginal_mode = "point"
    _, _, _, q_point, dpoint = interval_partial_sinkhorn(
        p, gamma, pi, pi, pi, rho, cfg_point
    )
    record("point marginal equality", float((q_point-pi).abs().max()) < 1e-4, dpoint)

    # Cross-view alignment test: view 2 uses a deliberately permuted cluster order.
    # V3 fusion tests: relative squared norms must match requested weights.
    dummy_views = [np.eye(6,dtype=np.float32)[:4],
                   np.roll(np.eye(6,dtype=np.float32),1,axis=1)[:4]]
    dummy_phi = np.eye(4,dtype=np.float32)
    fused_v3, aug_v3 = build_augmented_features(
        dummy_views, dummy_phi, spectral_weight=0.25,
        view_weights=(0.75,0.25)
    )
    record("v3 fusion finite dimensions", bool(
        fused_v3.shape == (4,12) and aug_v3.shape == (4,16)
        and np.all(np.isfinite(aug_v3))
    ))
    record("v3 view energy weighting",bool(
        np.allclose((fused_v3[:,:6]**2).sum(axis=1),0.75,atol=1e-5)
        and np.allclose((fused_v3[:,6:]**2).sum(axis=1),0.25,atol=1e-5)
        and np.allclose((aug_v3[:,:12]**2).sum(axis=1),0.75,atol=1e-5)
    ))
    cfg_xview_test = copy.deepcopy(cfg_test)
    cfg_xview_test.xview_temperature = 0.70
    cfg_xview_test.xview_min_confidence = 0.60
    cfg_xview_test.xview_min_agreement = 0.95
    cfg_xview_test.xview_min_graph_agreement = 0.10
    cfg_xview_test.xview_min_vote_fraction = 1.0
    cfg_xview_test.xview_min_neighbor_purity = 0.0
    labels_xv = torch.arange(40, device=DEVICE) % 4
    fused_xv = torch.full((40, 4), 0.02, device=DEVICE)
    fused_xv[torch.arange(40, device=DEVICE), labels_xv] = 0.94
    permutation_xv = torch.tensor([2, 0, 3, 1], device=DEVICE)
    view_xv_native = fused_xv[:, permutation_xv]
    xview_state_test = build_cross_view_consensus_targets(
        fused_xv, [fused_xv, view_xv_native],
        torch.ones(40, device=DEVICE), cfg_xview_test
    )
    record(
        "cross-view Hungarian alignment and reliable targets",
        bool(xview_state_test["reliable_mask"].all())
        and bool(torch.allclose(
            xview_state_test["aligned_view_probs"][1], fused_xv, atol=1e-5
        ))
        and bool(torch.allclose(
            xview_state_test["targets"].sum(dim=1),
            torch.ones(40, device=DEVICE), atol=1e-6
        )),
        {"accepted_fraction": float(xview_state_test["reliable_mask"].float().mean()),
         "alignment_orders": [o.tolist() for o in xview_state_test["alignment_orders"]]}
    )

    # V4 NumPy alignment must undo an arbitrary cluster permutation exactly.
    ref_np = np.eye(4, dtype=np.float32)[np.arange(40) % 4]
    perm_np = np.array([2, 0, 3, 1], dtype=np.int64)
    aligned_np, order_np = _align_probabilities_np(ref_np, ref_np[:, perm_np])
    record(
        "v4 NumPy Hungarian probability alignment",
        bool(np.allclose(aligned_np, ref_np, atol=1e-6)
             and np.array_equal(order_np, np.argsort(perm_np))),
        {"alignment_order": order_np.tolist()},
    )

    cfg_none = copy.deepcopy(cfg_test)
    cfg_none.reject_mode = "none"
    _, acc_none, rej_none, _, dnone = interval_partial_sinkhorn(
        p, gamma, pi, lo, hi, 1.0, cfg_none
    )
    record("no-reject full acceptance", float((acc_none - 1).abs().max()) < 1e-4
           and float(rej_none.abs().max()) < 1e-8, dnone)

    n = 120
    rng = np.random.default_rng(5)
    synthetic_labels = np.repeat(np.arange(4), n // 4)
    centers = rng.normal(size=(4, 12)).astype(np.float32)
    v1 = l2_normalize_np(centers[synthetic_labels] + .25*rng.normal(size=(n,12)))
    v2 = l2_normalize_np(centers[synthetic_labels] + .30*rng.normal(size=(n,12)))
    graph = build_consensus_graph([v1, v2], k_nn=10, chunk_size=64, device=DEVICE)
    phi = compute_spectral_coordinates(graph, 4)
    _, augmented = build_augmented_features([v1, v2], phi)
    record("symmetric graph, finite spectral input", bool(np.all(np.isfinite(phi))
           and phi.shape == (n,4) and augmented.shape[0] == n))

    cfg_mini = copy.deepcopy(CFG)
    cfg_mini.epochs = 2
    cfg_mini.batch_size = 64
    cfg_mini.k_nn = 10
    cfg_mini.nbr_per_anchor = 5
    cfg_mini.anchor_n_init = 2
    cfg_mini.view_kmeans_n_init = 2
    cfg_mini.hidden_dim = 32
    cfg_mini.projection_dim = 16
    cfg_mini.log_every = 1
    cfg_mini.use_split_merge = False
    cfg_mini.lambda_xview = 0.05
    cfg_mini.xview_min_confidence = 0.0
    cfg_mini.xview_min_agreement = 0.0
    cfg_mini.xview_min_graph_agreement = 0.0
    mini = train_one_candidate([v1, v2], augmented, graph, 4, cfg_mini, 7,
                               device=DEVICE, verbose=False)
    record("complete head forward/backprop synthetic", bool(np.isfinite(mini["probs"]).all()
           and len(mini["history"]) == 2 and mini["source_histograms"].shape == (3,4)
           and all("xview" in row and "xview_used_fraction" in row for row in mini["history"])))
    check_head = ResidualClusterHead(4, 8, 4, 4, 0.).to(DEVICE)
    eye = torch.eye(4, device=DEVICE)
    initialize_head_from_labels(check_head, eye, np.arange(4))
    record("identity initialization and cosine prototypes",
           torch.allclose(check_head.embed(eye), eye) and
           torch.equal(check_head(eye)[1].argmax(1), torch.arange(4, device=DEVICE)))
    cfg_mini.prediction_mode = "consensus"
    cfg_mini.use_baseline_candidates = False
    candidate_choice = select_bcpt_head([mini], augmented, graph, 4, cfg_mini)
    record("label-free candidate selection", candidate_choice["probs"].shape == (n,4))

    # Exact permuted candidates should produce the reference probabilities after
    # consensus alignment; a collapsed learned pool must be safeguarded.
    consensus_a = dict(mini)
    consensus_b = dict(mini)
    consensus_b["probs"] = mini["probs"][:, perm_np]
    cfg_consensus = copy.deepcopy(cfg_mini)
    cfg_consensus.prediction_mode = "consensus"
    cfg_consensus.use_selection_gate = False
    cfg_consensus.use_baseline_candidates = False
    consensus_choice = select_bcpt_head(
        [consensus_a, consensus_b], augmented, graph, 4, cfg_consensus
    )
    record(
        "v4 consensus permutation invariance",
        bool(consensus_choice["output_type"] == "consensus"
             and np.allclose(consensus_choice["probs"], mini["probs"], atol=1e-6)),
        {"output_type": consensus_choice["output_type"]},
    )

    collapsed_a = dict(mini)
    collapsed_a["probs"] = np.eye(4, dtype=np.float32)[np.zeros(n, dtype=int)]
    collapsed_b = dict(collapsed_a)
    cfg_guard = copy.deepcopy(cfg_mini)
    cfg_guard.prediction_mode = "consensus"
    cfg_guard.use_selection_gate = True
    cfg_guard.use_baseline_candidates = True
    guard_choice = select_bcpt_head(
        [collapsed_a, collapsed_b], augmented, graph, 4, cfg_guard,
        views=[v1, v2]
    )
    record(
        "v4 collapsed-head safeguard",
        bool(guard_choice["fallback"]
             and guard_choice["output_type"] in {"anchor", "spectral"}),
        {"output_type": guard_choice["output_type"]},
    )

    validation_path = OUTPUT_ROOT / "validation"
    if write_csv:
        validation_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(validation_path / "synthetic_self_tests.csv", index=False)
        pd.DataFrame(mini["history"]).to_csv(validation_path / "synthetic_epoch_trace.csv", index=False)
    print("Self-tests passed:", len(records))
    if write_csv: print("Synthetic validation CSVs:", validation_path.resolve())
    return pd.DataFrame(records)





# ===== Experiment controls, reporting, and manifest from notebook =====
def preflight_paper_runs():
    import importlib.util
    needed = ["medmnist", "open_clip"]
    missing_packages = [name for name in needed if importlib.util.find_spec(name) is None]
    if missing_packages:
        raise RuntimeError(
            "Missing packages: " + ", ".join(missing_packages)
            + ". Enable INSTALL_DEPENDENCIES in Cell 1 or install "
              "the requirements in your GPU environment."
        )
    if REQUIRE_CUDA_FOR_PAPER and (not torch.cuda.is_available() or DEVICE.type != "cuda"):
        raise RuntimeError(
            "No CUDA GPU detected on this server. Check `nvidia-smi`, CUDA drivers and "
            "your PyTorch CUDA build; for a slow CPU debug run use --allow-cpu."
        )
    required = set(SELECTED_PAPER_DATASETS if
                   (RUN_PAPER_EXPERIMENTS or RUN_PREPARE_FEATURES) else [])
    if RUN_QUICK_TEST:
        required.add("bloodmnist")
    if RUN_INDUCTIVE_EXPERIMENTS:
        required.update(d for d in PRIMARY_DATASETS if d in SELECTED_PAPER_DATASETS)
    if RUN_ABLATIONS or RUN_FULL_SENSITIVITY:
        required.update(d for d in PRIMARY_DATASETS if d in SELECTED_PAPER_DATASETS)
    prohibited = set(SELECTED_PAPER_DATASETS) & EXCLUDED_DATASETS
    if prohibited:
        raise ValueError(f"Excluded datasets cannot be run: {sorted(prohibited)}")
    unknown = set(SELECTED_PAPER_DATASETS) - set(ALL_PAPER_DATASETS)
    if unknown or len(SELECTED_PAPER_DATASETS) != len(set(SELECTED_PAPER_DATASETS)):
        raise ValueError(f"SELECTED_PAPER_DATASETS must be unique and chosen from {ALL_PAPER_DATASETS}: got {SELECTED_PAPER_DATASETS}")
    missing_archives = [str(DATA_ROOT / f"{dataset}_{IMAGE_SIZE}.npz")
                        for dataset in sorted(required)
                        if not (DATA_ROOT / f"{dataset}_{IMAGE_SIZE}.npz").is_file()]
    if missing_archives:
        raise FileNotFoundError(
            "Missing required MedMNIST archives. Dataset downloads are intentionally "
            "disabled to prevent surprise multi-GB transfers. Place the official "
            "224px .npz files in BCPT_DATA_ROOT, then re-run:\n- "
            + "\n- ".join(missing_archives)
        )
    for dataset in sorted(required):
        verify_local_dataset(dataset, IMAGE_SIZE)
    if set(required) & EXCLUDED_DATASETS:
        raise AssertionError("Preflight unexpectedly requested a disabled dataset")
    print(f"[PREFLIGHT PASSED] {len(required)} Drive/local MedMNIST cohorts verified: {sorted(required)}")
    print("[EXCLUDED] pathmnist_224.npz will not be read or included in new results")
    print("DATA_ROOT:", DATA_ROOT)
    print("CSV results destination:", OUTPUT_ROOT)


def config_for_ablation(name: str, base: BCPTConfig = CFG):
    x = copy.deepcopy(base)
    changes = {
        "point_marginal": {"marginal_mode": "point"},
        "shared_teacher_interval": {"marginal_mode": "shared_teacher"},
        "midpoint_projected": {"transport_mode": "midpoint_projected"},
        "without_reject": {"reject_mode": "none"},
        "without_reliability_reject_cost": {"reject_mode": "constant"},
        "without_spectral": {"use_spectral_input": False},
        "without_split_merge": {"use_split_merge": False},
        "without_anchor_retention": {"use_anchor_retention": False},
        "without_selection_gate": {"use_selection_gate": False},
        "with_anchor_nmi_gate_and_blend": {
            "use_anchor_nmi_gate": True, "use_anchor_blend": True
        },
        "without_batch_slack": {"use_batch_slack": False},
        "beta_0": {"beta": 0.0},
    }
    if name not in changes:
        raise KeyError(f"Unknown ablation {name!r}; available: {sorted(changes)}")
    for key, val in changes[name].items():
        setattr(x, key, val)
    return x


def combine_csv_results(output_root: Path = OUTPUT_ROOT):
    """Combine real, completed per-seed CSVs; never import validation outputs."""
    paper_dir = output_root / "paper"
    paths = sorted(p for p in paper_dir.glob("*/**/per_seed_results.csv")
                   if "validation" not in p.parts
                   and p.relative_to(paper_dir).parts[0] in ALL_PAPER_DATASETS)
    rows = []
    for p in paths:
        df = pd.read_csv(p)
        if df.empty:
            continue
        if "dataset" not in df.columns:
            raise ValueError(f"Missing dataset column in results: {p}")
        df = df.loc[df["dataset"].isin(ALL_PAPER_DATASETS)].copy()
        if df.empty:
            continue
        if not (df.get("scope", pd.Series(dtype=str)) == "measured_medmnist").all():
            raise ValueError(f"Non-medical or unverified scores: {p}")
        df["source_path"] = str(p.relative_to(output_root))
        rows.append(df)
    if not rows:
        print("No completed MedMNIST per-seed experiments found. No numeric results fabricated.")
        return pd.DataFrame(), pd.DataFrame()
    combined = pd.concat(rows, ignore_index=True)
    combined.to_csv(paper_dir / "all_per_seed_results.csv", index=False)
    summary = summarize_results(combined.to_dict(orient="records"))
    # Separate variants explicitly: the same method name otherwise conflates
    # leave-one-out experiments with the complete method.
    keycols = [c for c in ["dataset", "experiment", "method", "method_variant"]
               if c in combined.columns]
    numeric = [c for c in ["ACC", "NMI", "ARI", "MacroF1", "BalancedACC",
                             "WorstClassRecall", "RareClassRecall"] if c in combined]
    grp = combined.groupby(keycols, dropna=False)
    grouped = grp[numeric].agg(["mean", "std", "count"])
    grouped.columns = [f"{met}_{stat}" for met, stat in grouped.columns]
    grouped.reset_index().to_csv(paper_dir / "paper_table_summary.csv", index=False)
    summary.to_csv(paper_dir / "summary_mean_std.csv", index=False)
    return combined, grouped.reset_index()


# Only enabled experiments are listed in the manifest. This avoids misleading
# 'not_run' rows for long-tail or inductive protocols deliberately switched off.
def enabled_manifest_scenarios():
    scenarios = []
    if RUN_PAPER_EXPERIMENTS:
        scenarios += [(dataset, "clean") for dataset in SELECTED_PAPER_DATASETS]
        if RUN_LONG_TAIL_EXPERIMENTS:
            scenarios += [(dataset, f"IR{int(ir)}")
                          for dataset in PRIMARY_DATASETS if dataset in SELECTED_PAPER_DATASETS
                          for ir in LONG_TAIL_IRS]
    if RUN_INDUCTIVE_EXPERIMENTS:
        scenarios += [(dataset, "inductive") for dataset in PRIMARY_DATASETS
                      if dataset in SELECTED_PAPER_DATASETS]
    return list(dict.fromkeys(scenarios))


def initialize_run_manifest_if_missing():
    """Refresh a manifest from measured seed CSVs; never manufacture metrics."""
    manifest_file = OUTPUT_ROOT / "run_manifest.csv"
    scenarios = enabled_manifest_scenarios()
    progress_file = OUTPUT_ROOT / "run_progress.json"
    progress_runs = {}
    if progress_file.is_file():
        try:
            with open(progress_file, encoding="utf-8") as fh:
                progress_runs = json.load(fh).get("runs", {})
        except (OSError, ValueError, json.JSONDecodeError):
            progress_runs = {}
    manifest = []
    for dataset, exp in scenarios:
        result_dir = Path("paper") / dataset / exp / experiment_variant_name(CFG)
        per_seed_file = OUTPUT_ROOT / result_dir / "per_seed_results.csv"
        completed = 0
        if per_seed_file.is_file():
            old = pd.read_csv(per_seed_file)
            if {"method", "seed", "scope"}.issubset(old.columns):
                valid = old["method"].eq("BCPT-Med") & old["scope"].eq("measured_medmnist")
                if "run_complete" in old.columns:
                    valid &= old["run_complete"].astype(str).str.lower().isin(["true", "1"])
                completed = int(old.loc[valid & old["seed"].isin(PAPER_SEEDS), "seed"].nunique())
        previous = progress_runs.get(f"{dataset}/{exp}", {})
        stage = previous.get("stage", "")
        if completed >= len(PAPER_SEEDS):
            status = "completed"
        elif stage == "error":
            status = "failed_after_partial" if completed else "failed"
        elif completed:
            status = "partial"
        elif stage in {"loading_or_extracting_features", "graph_ready",
                       "outer_seed_started", "candidate_training", "outer_seed_saved"}:
            status = "started_unfinished"
        else:
            status = "not_run"
        manifest.append({
            "dataset": dataset, "experiment": exp, "variant": experiment_variant_name(CFG),
            "status": status,
            "completed_outer_seeds": completed, "required_outer_seeds": len(PAPER_SEEDS),
            "result_directory": str(result_dir),
            "scope": "measured_medmnist" if completed else "planned_only_no_metrics",
            "last_stage": stage,
            "last_progress_utc": previous.get("updated_utc", ""),
        })
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_file.with_suffix(".tmp")
    pd.DataFrame(manifest).to_csv(tmp, index=False)
    os.replace(tmp, manifest_file)
    print(f"[MANIFEST] {len(manifest)} actually ENABLED experiment configurations; PathMNIST excluded")

def refresh_inductive_manifest(dataset):
    manifest_file = OUTPUT_ROOT / "run_manifest.csv"
    result_file = (OUTPUT_ROOT / "paper" / dataset / "inductive" /
                   experiment_variant_name(CFG) / "per_seed_results.csv")
    if not (manifest_file.exists() and result_file.exists()):
        return
    df = pd.read_csv(result_file)
    done = df.loc[(df["method"] == "BCPT-Med") &
                  (df["scope"] == "measured_medmnist"), "seed"].nunique()
    manifest = pd.read_csv(manifest_file)
    which = ((manifest["dataset"] == dataset) &
             (manifest["experiment"] == "inductive") &
             (manifest["variant"] == experiment_variant_name(CFG)))
    if which.any():
        manifest.loc[which, "completed_outer_seeds"] = done
        manifest.loc[which, "status"] = ("completed" if done >= len(PAPER_SEEDS)
                                        else "partial" if done else "not_run")
        manifest.loc[which, "scope"] = ("measured_medmnist" if done else "planned_only_no_metrics")
        temp = manifest_file.with_suffix(".tmp")
        manifest.to_csv(temp, index=False)
        os.replace(temp, manifest_file)









def _check_environment(require_cuda=True, verify_md5=False):
    import importlib.util
    stamp(f"[SERVER] host={socket.gethostname()} Python={sys.version.split()[0]} "
          f"torch={torch.__version__} CUDA={torch.cuda.is_available()} device={DEVICE}")
    if torch.cuda.is_available():
        stamp(f"[GPU] {torch.cuda.get_device_name(0)}; "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")
    if hasattr(os, 'sysconf'):
        try:
            ram_gib = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3
            stamp(f"[RAM] total={ram_gib:.1f} GiB")
        except (OSError, ValueError):
            pass
    stamp(f"[PATHS] project={PROJECT_ROOT} data={DATA_ROOT} feature_cache={FEATURE_CACHE}")
    stamp(f"[PATHS] results={OUTPUT_ROOT}; torch_cache={os.environ['TORCH_HOME']}; hf_cache={os.environ['HF_HOME']}")
    stamp(f"[EXCLUDED] pathmnist_224.npz: never opened or downloaded")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check `nvidia-smi` and `python -c \"import torch;print(torch.cuda.is_available())\"`. "
            "Install the CUDA-enabled PyTorch wheel for your NVIDIA GPU, or use --allow-cpu for debugging."
        )
    required_imports = ["medmnist", "open_clip", "torchvision", "scipy", "sklearn", "pandas", "PIL"]
    missing = [x for x in required_imports if importlib.util.find_spec(x) is None]
    if missing:
        raise RuntimeError("Missing Python imports: " + ", ".join(missing) +
                           ". Install on the server (the datasets themselves are never downloaded).")
    if importlib.util.find_spec('faiss') is None:
        stamp("[WARNING] faiss not installed; on large sets kNN may use slow exact search. Install faiss-cpu.")
    for name in SELECTED_PAPER_DATASETS:
        verify_local_dataset(name, IMAGE_SIZE)
    if verify_md5:
        import hashlib
        expected = {
            "bloodmnist": "b718ff6835fcbdb22ba9eacccd7b2601",
            "dermamnist": "8974907d8e169bef5f5b96bc506ae45d",
            "tissuemnist": "b077128c4a949f0a4eb01517f9037b9c",
            "organamnist": "50747347e05c87dd3aaf92c49f9f3170",
        }
        for name in SELECTED_PAPER_DATASETS:
            fname = DATA_ROOT / f"{name}_{IMAGE_SIZE}.npz"
            digest = hashlib.md5()
            with fname.open('rb') as fh:
                for block in iter(lambda: fh.read(16 * 1024 * 1024), b''):
                    digest.update(block)
            match = digest.hexdigest() == expected[name]
            stamp(f"[MD5] {name}: {'OK' if match else 'MISMATCH'} {digest.hexdigest()}")
            if not match:
                raise RuntimeError(f"Invalid MD5 for {fname}; aborting")
    required_models = (
        (DINO_REPO / "dinov2" / "hub" / "backbones.py", "DINOv2 source"),
        (DINO_WEIGHTS, "DINOv2 checkpoint"),
        (BIOMED_WEIGHTS, "BiomedCLIP checkpoint"),
        (BIOMED_CONFIG, "BiomedCLIP config"),
    )
    missing_models = [f"{label}: {path}" for path, label in required_models if not path.is_file()]
    if missing_models:
        raise FileNotFoundError(
            "Offline pretrained encoders are incomplete. No internet downloads will be attempted:\n- "
            + "\n- ".join(missing_models)
        )
    stamp("[MODEL CHECK PASSED] DINOv2 and BiomedCLIP local source/checkpoint files present.")
    stamp("[CHECK PASSED] Selected datasets available; no downloads required.")


def compare_v3_to_original(datasets: List[str], cfg: BCPTConfig = CFG):
    """Post-hoc paired metrics only; never used for unlabeled model selection."""
    if not cfg.run_tag:
        raise ValueError("--mode compare requires --experimental-tag of the finished V3 run")
    metrics = ("ACC", "NMI", "ARI", "MacroF1", "BalancedACC", "WorstClassRecall")
    variants = ("complete", experiment_variant_name(cfg))
    entries = []
    print("[POSTHOC] Original BCPT-Med versus experimental V3; shared outer seeds only.")
    for name in datasets:
        base = OUTPUT_ROOT / "paper" / name / "clean"
        files = [base / v / "per_seed_results.csv" for v in variants]
        if not all(p.is_file() for p in files):
            print(f"[COMPARE SKIP] {name}: missing {files}")
            continue
        frames = []
        for fn in files:
            df = pd.read_csv(fn)
            df = df.loc[df["method"] == "BCPT-Med", ["seed", *metrics]].copy()
            if df["seed"].duplicated().any():
                raise ValueError(f"Repeated BCPT seed in {fn}")
            df = df.set_index("seed")
            frames.append(df)
        common = sorted(set(frames[0].index) & set(frames[1].index))
        if not common:
            print(f"[COMPARE SKIP] {name}: no shared completed outer seeds")
            continue
        original, revised = [df.loc[common] for df in frames]
        print(f"\n[{name}] paired seeds={common}")
        for met in metrics:
            base_values = original[met].astype(float)
            new_values = revised[met].astype(float)
            difference = new_values - base_values
            entry = {
                "dataset": name, "metric": met, "paired_seeds": len(common),
                "original_mean": float(base_values.mean()),
                "v3_mean": float(new_values.mean()),
                "delta_v3_minus_original": float(difference.mean()),
                "paired_delta_sd": float(difference.std(ddof=1)) if len(common)>1 else float("nan"),
                "experimental_variant":variants[1],
            }
            entries.append(entry)
            print(f"  {met:17s} original={entry['original_mean']:.4f} "
                  f"v3={entry['v3_mean']:.4f} delta={entry['delta_v3_minus_original']:+.4f}")
    if entries:
        path = OUTPUT_ROOT / "paper" / f"comparison_{cfg.run_tag}.csv"
        pd.DataFrame(entries).to_csv(path,index=False)
        print(f"\n[COMPARE SAVED] {path}")
    else:
        print("[COMPARE] No paired results found yet.")
    return entries


def _show_status():
    initialize_run_manifest_if_missing()
    path = OUTPUT_ROOT / "run_manifest.csv"
    print("\n[MANIFEST]", path)
    df = pd.read_csv(path)
    print(df.to_string(index=False))
    progress = OUTPUT_ROOT / "run_progress.json"
    if progress.exists():
        with progress.open(encoding="utf-8") as fh:
            runs = json.load(fh).get("runs", {})
        print("\n[LAST PROGRESS]")
        for key, entry in sorted(runs.items()):
            if key.split('/')[0] in ALL_PAPER_DATASETS:
                print(key, entry.get("stage"), "seed=", entry.get("outer_seed"),
                      "head=", entry.get("candidate_index"), "at", entry.get("updated_utc"))
    print("\n[RESULT DIRECTORY]", OUTPUT_ROOT / "paper")


def main() -> int:
    global DATA_ROOT, FEATURE_CACHE, OUTPUT_ROOT, PROJECT_ROOT, CFG
    global SELECTED_PAPER_DATASETS, PAPER_SEEDS, PAPER_CANDIDATES
    global REQUIRE_CUDA_FOR_PAPER, RUN_PAPER_EXPERIMENTS, RUN_LONG_TAIL_EXPERIMENTS
    args = _cli()
    if len(args.datasets) != len(set(args.datasets)):
        raise ValueError("Duplicate names in --datasets")
    if args.epochs <= 0 or args.candidates <= 0 or args.batch_size <= 0 or args.feature_batch_size <= 0:
        raise ValueError("Epochs, candidates, and batch sizes must be positive")
    if args.log_every <= 0:
        raise ValueError("--log-every must be >= 1")
    if args.experimental_tag and not args.experimental_tag.replace('_','').replace('-','').isalnum():
        raise ValueError("--experimental-tag may contain only letters, numbers, _ and -")
    if not math.isfinite(args.lambda_xview) or args.lambda_xview < 0.0:
        raise ValueError("--lambda-xview must be a finite non-negative number")
    if not math.isfinite(args.ema_half_life) or args.ema_half_life < 0.0:
        raise ValueError("--ema-half-life must be finite and >= 0 (0 selects fixed V3 EMA)")
    if args.fusion_auto_n_init <= 0:
        raise ValueError("--fusion-auto-n-init must be positive")
    if not math.isfinite(args.spectral_weight) or not 0 <= args.spectral_weight < 1:
        raise ValueError("--spectral-weight must be in [0,1)")
    if not math.isfinite(args.dino_weight) or not 0 <= args.dino_weight <= 1:
        raise ValueError("--dino-weight must be in [0,1]")
    for name in ("xview_min_vote", "xview_min_neighbor_purity", "xview_min_cluster_coverage"):
        value = getattr(args,name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"--{name.replace('_','-')} must be in [0,1]")
    if args.mode == 'smoke':
        args.datasets = ['bloodmnist']
        args.seeds = [0]
        args.candidates = 1
        args.epochs = 3
        args.batch_size = min(args.batch_size, 256)
        args.experimental_tag = 'smoke'
    if args.mode == 'run' and not args.experimental_tag:
        raise ValueError(
            "V4 is experimental. Use --experimental-tag NAME so existing "
            "complete and xview_005 baseline results cannot be overwritten."
        )
    if args.mode == 'run' and (args.epochs != 60 or args.candidates != 5) and not args.experimental_tag:
        raise ValueError("Nonstandard epochs/candidates require --experimental-tag NAME "
                         "to avoid presenting a shortened run as the complete protocol")
    if args.data_root is not None: DATA_ROOT = args.data_root.expanduser().resolve()
    if args.feature_cache is not None: FEATURE_CACHE = args.feature_cache.expanduser().resolve()
    if args.results_dir is not None: OUTPUT_ROOT = args.results_dir.expanduser().resolve()
    if args.mode == 'smoke' and args.results_dir is None:
        OUTPUT_ROOT = PROJECT_ROOT / 'results' / 'validation' / 'smoke'
    OUTPUT_ROOT = OUTPUT_ROOT / "bcpt" / args.split / args.fused_head
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SELECTED_PAPER_DATASETS = list(args.datasets)
    PAPER_SEEDS = list(args.seeds)
    PAPER_CANDIDATES = args.candidates
    REQUIRE_CUDA_FOR_PAPER = not args.allow_cpu
    CFG.data_split = args.split
    CFG.fused_head = args.fused_head
    CFG.epochs = args.epochs
    CFG.batch_size = args.batch_size
    CFG.feature_batch_size = args.feature_batch_size
    CFG.num_workers = args.workers
    CFG.log_every = args.log_every
    CFG.run_tag = f"bcpt_{args.split}_{args.fused_head}_{args.experimental_tag}".rstrip("_")
    CFG.lambda_xview = float(args.lambda_xview)
    CFG.spectral_weight = float(args.spectral_weight)
    CFG.view_weights = (float(args.dino_weight),float(1.0-args.dino_weight))
    CFG.fusion_mode = args.fusion_mode
    CFG.fusion_auto_n_init = int(args.fusion_auto_n_init)
    CFG.prediction_mode = args.prediction_mode
    CFG.use_baseline_candidates = not args.no_baseline_candidates
    CFG.ema_half_life_epochs = (
        None if args.ema_half_life == 0 else float(args.ema_half_life)
    )
    CFG.spectral_drop_trivial = not args.keep_trivial_spectral
    if args.no_split_merge:
        CFG.use_split_merge = False
    if args.no_anchor_retention:
        CFG.use_anchor_retention = False
    CFG.xview_min_vote_fraction = float(args.xview_min_vote)
    CFG.xview_min_neighbor_purity = float(args.xview_min_neighbor_purity)
    CFG.xview_min_cluster_coverage = float(args.xview_min_cluster_coverage)
    CFG.self_labels_from_teacher = not args.student_self_labels
    if args.mode == 'smoke':
        CFG.anchor_n_init = 3
        CFG.view_kmeans_n_init = 3
        CFG.use_split_merge = False
    RUN_PAPER_EXPERIMENTS = args.mode in ('run', 'smoke')
    RUN_LONG_TAIL_EXPERIMENTS = args.long_tail and RUN_PAPER_EXPERIMENTS
    if args.mode in ('check', 'prepare-features', 'self-test'):
        RUN_PAPER_EXPERIMENTS = args.mode == 'prepare-features'
    log_path = setup_logging(PROJECT_ROOT)
    start = time.perf_counter()
    stamp(f"[START] mode={args.mode} command={' '.join(sys.argv)}")
    stamp(f"[LOG] {log_path}")
    stamp(f"[PLAN] cohorts={SELECTED_PAPER_DATASETS}, seeds={PAPER_SEEDS}, "
          f"candidates={PAPER_CANDIDATES}, epochs={CFG.epochs} batch={CFG.batch_size}")
    try:
        if args.mode == 'compare':
            compare_v3_to_original(SELECTED_PAPER_DATASETS,CFG)
            return 0
        if args.mode == 'status':
            # Status can be inspected without GPU/data archives or model downloads.
            RUN_PAPER_EXPERIMENTS = True
            _show_status()
            return 0
        if args.mode == 'self-test':
            run_algorithmic_self_tests(write_csv=True)
            return 0
        _check_environment(require_cuda=REQUIRE_CUDA_FOR_PAPER,
                           verify_md5=args.verify_md5)
        if args.mode == 'check':
            stamp('[READY] Preflight complete; no training was launched.')
            return 0
        if args.mode == 'prepare-features':
            for dataset in SELECTED_PAPER_DATASETS:
                stamp(f"[PREPARE] {dataset} {args.split} split frozen features")
                views, labels, k, info = load_medmnist_views(
                    dataset, split=args.split, image_size=IMAGE_SIZE, device=DEVICE)
                stamp(f"[PREPARED] {dataset}: n={len(labels)} K={k} "
                      f"dims={[tuple(v.shape) for v in views]}")
                del views, labels
                gc.collect()
            return 0
        # Training mode. This call REALLY runs the model; manifest is reporting only.
        initialize_run_manifest_if_missing()
        stamp('[TRAINING] Starting four-cohort BCPT-Med transductive pipeline.')
        results, summary = run_all_transductive(
            datasets=SELECTED_PAPER_DATASETS, cfg=CFG,
            outer_seeds=PAPER_SEEDS, candidate_heads=PAPER_CANDIDATES,
            imbalance_ratios=LONG_TAIL_IRS if RUN_LONG_TAIL_EXPERIMENTS else [],
            imbalance_datasets=PRIMARY_DATASETS, verbose=True,
        )
        initialize_run_manifest_if_missing()
        combine_csv_results(OUTPUT_ROOT)
        _show_status()
        stamp(f'[TRAINING COMPLETE] {len(results)} rows; elapsed={time.perf_counter()-start:.1f}s')
        return 0
    except KeyboardInterrupt:
        stamp('[INTERRUPTED] Completed seeds remain saved; rerun the identical command to resume.')
        return 130
    except Exception as err:
        stamp(f'[ERROR] {type(err).__name__}: {err}')
        traceback.print_exc()
        stamp('[RESUME] Any fully completed seed results are preserved in results/paper/.')
        return 1
    finally:
        stamp(f'[FINISHED] wall_time={time.perf_counter()-start:.1f}s')
        stamp(f'[LOG] saved at {log_path}')


if __name__ == '__main__':
    raise SystemExit(main())

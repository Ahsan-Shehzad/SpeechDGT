from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def resolve_device(device: str) -> torch.device:
    if device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_logger(name: str, log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def init_tensorboard(log_dir: Path) -> SummaryWriter:
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))


def make_group_kfold_splits(
    manifest_df: pd.DataFrame,
    n_splits: int,
    group_col: str,
    stratify_col: str,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = manifest_df[stratify_col].to_numpy()
    groups = manifest_df[group_col].to_numpy()
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for train_idx, test_idx in splitter.split(manifest_df, y=y, groups=groups):
        splits.append((train_idx, test_idx))
    return splits


def make_group_validation_split(
    train_df: pd.DataFrame,
    val_ratio: float,
    group_col: str,
    stratify_col: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_splits = max(2, int(round(1.0 / val_ratio)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = train_df[stratify_col].to_numpy()
    groups = train_df[group_col].to_numpy()
    indices = np.arange(len(train_df))
    split_iter = splitter.split(indices, y=y, groups=groups)
    train_idx, val_idx = next(split_iter)
    return train_idx, val_idx


def compute_classification_metrics(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float
) -> Dict[str, float]:
    y_true_np = np.asarray(y_true).astype(int)
    y_prob_np = np.asarray(y_prob).astype(float)
    y_pred_np = (y_prob_np >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true_np, y_pred_np)),
        "precision": float(precision_score(y_true_np, y_pred_np, zero_division=0)),
        "recall": float(recall_score(y_true_np, y_pred_np, zero_division=0)),
        "f1": float(f1_score(y_true_np, y_pred_np, zero_division=0)),
        "auc": compute_auc(y_true_np, y_prob_np),
    }
    return metrics


def compute_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    y_true_np = np.asarray(y_true).astype(int)
    y_prob_np = np.asarray(y_prob).astype(float)
    if np.unique(y_true_np).size < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true_np, y_prob_np))
    except ValueError:
        return float("nan")


def aggregate_fold_metrics(metrics_list: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not metrics_list:
        raise ValueError("metrics_list cannot be empty")

    keys = sorted(metrics_list[0].keys())
    out: Dict[str, float] = {}
    for key in keys:
        values = np.asarray([m[key] for m in metrics_list], dtype=np.float64)
        out[f"{key}_mean"] = float(np.nanmean(values))
        out[f"{key}_std"] = float(np.nanstd(values, ddof=0))
    return out


def make_attention_mask_from_lengths(lengths: Iterable[int] | torch.Tensor, t_max: int) -> torch.Tensor:
    if not torch.is_tensor(lengths):
        lengths = torch.tensor(list(lengths), dtype=torch.long)
    idx = torch.arange(t_max, device=lengths.device).unsqueeze(0)
    return idx < lengths.unsqueeze(1)


def pad_sequence_2d(
    list_of_tx_d: Sequence[torch.Tensor], pad_value: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not list_of_tx_d:
        raise ValueError("list_of_tx_d cannot be empty")
    lengths = torch.tensor([x.shape[0] for x in list_of_tx_d], dtype=torch.long)
    padded = pad_sequence(list_of_tx_d, batch_first=True, padding_value=pad_value)
    mask = make_attention_mask_from_lengths(lengths, t_max=padded.shape[1])
    return padded, mask


def fit_feature_standardizer(
    feature_paths: Sequence[str | Path],
    key: str = "x_multimodal",
    eps: float = 1e-8,
) -> Dict[str, np.ndarray]:
    count = 0
    sum_vec: np.ndarray | None = None
    sum_sq_vec: np.ndarray | None = None

    for path in feature_paths:
        with np.load(path, allow_pickle=True) as payload:
            x = payload[key].astype(np.float64)
        if x.ndim != 2:
            raise ValueError(f"Feature tensor must be [N, D], got {x.shape} from {path}")
        if sum_vec is None:
            sum_vec = x.sum(axis=0)
            sum_sq_vec = (x * x).sum(axis=0)
        else:
            sum_vec += x.sum(axis=0)
            sum_sq_vec += (x * x).sum(axis=0)
        count += x.shape[0]

    if count == 0 or sum_vec is None or sum_sq_vec is None:
        raise ValueError("No frames found while fitting feature standardizer")

    mean = sum_vec / count
    var = np.maximum(sum_sq_vec / count - mean * mean, eps)
    std = np.sqrt(var)
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "count": np.asarray([count], dtype=np.int64),
    }


def apply_feature_standardizer(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (x - mean) / std


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(path: str | Path, df: pd.DataFrame) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def hash_audio_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def cache_load(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def cache_save(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(obj, f)


def save_checkpoint(
    path: Path,
    model_state: Dict[str, Any],
    optim_state: Dict[str, Any],
    scheduler_state: Dict[str, Any],
    epoch: int,
    best_metric: float,
    cfg_dict: Dict[str, Any],
    scaler_stats: Dict[str, np.ndarray],
    extra: Dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model_state,
        "optim_state": optim_state,
        "scheduler_state": scheduler_state,
        "epoch": epoch,
        "best_metric": best_metric,
        "cfg": cfg_dict,
        "scaler_stats": scaler_stats,
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)

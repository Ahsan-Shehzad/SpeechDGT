from __future__ import annotations

import argparse
import copy
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import SpeechDGTConfig, get_config
from Diagnostic_Readout import DiagnosticReadout
from Dynamic_Speech_Graph_Construction import DynamicSpeechGraphConstruction
from Dynamic_Speech_Graph_Transformer import DynamicSpeechGraphTransformer
from Multimodal_Feature_Extraction import MultimodalFeatureExtractor
from Speech_Data_Preprocessing import SpeechDataPreprocessor
from utils import (
    aggregate_fold_metrics,
    apply_feature_standardizer,
    compute_classification_metrics,
    fit_feature_standardizer,
    get_logger,
    init_tensorboard,
    load_checkpoint,
    make_group_kfold_splits,
    make_group_validation_split,
    pad_sequence_2d,
    resolve_device,
    save_checkpoint,
    save_json,
    set_seed,
)


class FeatureDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        scaler_stats: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.scaler_stats = scaler_stats

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        feature_path = Path(str(row["feature_path"]))
        with np.load(feature_path, allow_pickle=True) as payload:
            x = payload["x_multimodal"].astype(np.float32)
            duration_sec = float(payload["duration_sec"][0])

        if self.scaler_stats is not None:
            x = apply_feature_standardizer(x=x, mean=self.scaler_stats["mean"], std=self.scaler_stats["std"])

        sample = {
            "x": torch.from_numpy(x),
            "duration_sec": torch.tensor(duration_sec, dtype=torch.float32),
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
            "sample_id": str(row["sample_id"]),
            "participant_id": str(row["participant_id"]),
            "dataset": str(row["dataset"]),
        }
        return sample


def collate_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    x_list = [item["x"] for item in batch]
    x_pad, window_mask = pad_sequence_2d(x_list)

    durations = torch.stack([item["duration_sec"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)

    return {
        "x": x_pad.float(),
        "window_mask": window_mask.bool(),
        "duration_sec": durations.float(),
        "labels": labels.float(),
        "sample_id": [item["sample_id"] for item in batch],
        "participant_id": [item["participant_id"] for item in batch],
        "dataset": [item["dataset"] for item in batch],
    }


class SpeechDGTModel(torch.nn.Module):
    def __init__(self, cfg: SpeechDGTConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.graph_module = DynamicSpeechGraphConstruction(
            d_total=cfg.model.d_total,
            d=cfg.model.d,
            gat_layers=cfg.model.gat_layers,
            gat_heads=cfg.model.gat_heads,
            d_b=cfg.model.d_b,
            k_max=cfg.moment.k_max,
            tau=cfg.moment.tau,
            hop_sec=cfg.window.hop_sec,
            dropout=cfg.model.dropout,
        )
        self.temporal_module = DynamicSpeechGraphTransformer(
            d_in=cfg.model.d,
            d_model=cfg.model.d_model,
            num_layers=cfg.model.transformer_layers,
            num_heads=cfg.model.transformer_heads,
            d_b=cfg.model.d_b,
            rel_time_clip=cfg.moment.rel_time_clip,
            rel_time_bin_size_sec=cfg.moment.rel_time_bin_size_sec,
            dropout=cfg.model.dropout,
            ffn_multiplier=cfg.model.ffn_multiplier,
        )
        self.readout_module = DiagnosticReadout(
            d_model=cfg.model.d_model,
            hidden_dim=cfg.model.classifier_hidden,
            dropout=cfg.model.dropout,
            monotonic_weight=cfg.moment.monotonic_weight,
        )

    def forward(
        self,
        x: torch.Tensor,
        window_mask: torch.Tensor,
        duration_sec: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
        top_k_salience: int = 5,
    ) -> Dict[str, Any]:
        graph_out = self.graph_module(x=x, window_mask=window_mask, duration_sec=duration_sec)
        temporal_out = self.temporal_module(
            moment_embeddings=graph_out["moment_embeddings"],
            moment_centers_sec=graph_out["moment_centers_sec"],
            transition_embed=graph_out["transition_embed"],
            moment_mask=graph_out["moment_mask"],
        )
        readout_out = self.readout_module(
            cls_embedding=temporal_out["cls_embedding"],
            last_attn_map=temporal_out["last_attn_map"],
            moment_mask=graph_out["moment_mask"],
            moment_centers_sec=graph_out["moment_centers_sec"],
            labels=labels,
            mono_loss=graph_out["mono_loss"],
            pos_weight=pos_weight,
            threshold=threshold,
            top_k_salience=top_k_salience,
        )
        return {
            **graph_out,
            **temporal_out,
            **readout_out,
        }


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved = dict(batch)
    moved["x"] = batch["x"].to(device)
    moved["window_mask"] = batch["window_mask"].to(device)
    moved["duration_sec"] = batch["duration_sec"].to(device)
    moved["labels"] = batch["labels"].to(device)
    return moved


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float) -> LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_dataloaders(
    cfg: SpeechDGTConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_stats: Dict[str, np.ndarray],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = FeatureDataset(df=train_df, scaler_stats=scaler_stats)
    val_ds = FeatureDataset(df=val_df, scaler_stats=scaler_stats)
    test_ds = FeatureDataset(df=test_df, scaler_stats=scaler_stats)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_batch,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_batch,
        drop_last=False,
    )
    return train_loader, val_loader, test_loader


def compute_pos_weight(train_df: pd.DataFrame, device: torch.device) -> Optional[torch.Tensor]:
    labels = train_df["label"].to_numpy().astype(int)
    pos = int((labels == 1).sum())
    neg = int((labels == 0).sum())
    if pos == 0 or neg == 0:
        return None
    return torch.tensor(float(neg) / float(pos), dtype=torch.float32, device=device)


def run_epoch_train(
    model: SpeechDGTModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    cfg: SpeechDGTConfig,
    pos_weight: Optional[torch.Tensor],
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0

    amp_enabled = cfg.train.mixed_precision and device.type == "cuda"
    for batch in loader:
        batch = move_batch_to_device(batch, device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            out = model(
                x=batch["x"],
                window_mask=batch["window_mask"],
                duration_sec=batch["duration_sec"],
                labels=batch["labels"],
                pos_weight=pos_weight,
                threshold=cfg.eval.threshold,
                top_k_salience=cfg.inference.top_k_salience,
            )
            loss = out["loss_total"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if cfg.train.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        batch_size = batch["x"].shape[0]
        total_loss += float(loss.detach().item()) * batch_size
        total_count += batch_size

    return total_loss / max(1, total_count)


@torch.no_grad()
def run_epoch_eval(
    model: SpeechDGTModel,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    top_k_salience: int,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()

    y_true: List[int] = []
    y_prob: List[float] = []
    rows: List[Dict[str, Any]] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device=device)
        out = model(
            x=batch["x"],
            window_mask=batch["window_mask"],
            duration_sec=batch["duration_sec"],
            labels=None,
            pos_weight=None,
            threshold=threshold,
            top_k_salience=top_k_salience,
        )

        probs = out["probs"].detach().cpu().numpy()
        preds = out["preds"].detach().cpu().numpy()
        labels = batch["labels"].detach().cpu().numpy()

        for i in range(len(probs)):
            y_true.append(int(labels[i]))
            y_prob.append(float(probs[i]))
            rows.append(
                {
                    "sample_id": batch["sample_id"][i],
                    "participant_id": batch["participant_id"][i],
                    "dataset": batch["dataset"][i],
                    "y_true": int(labels[i]),
                    "y_prob": float(probs[i]),
                    "y_pred": int(preds[i]),
                }
            )

    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, threshold=threshold)
    pred_df = pd.DataFrame(rows)
    return metrics, pred_df


def split_train_val(
    trainval_df: pd.DataFrame,
    cfg: SpeechDGTConfig,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_idx, val_idx = make_group_validation_split(
        train_df=trainval_df,
        val_ratio=cfg.eval.val_ratio,
        group_col=cfg.eval.group_col,
        stratify_col=cfg.eval.label_col,
        seed=seed,
    )
    train_df = trainval_df.iloc[train_idx].reset_index(drop=True)
    val_df = trainval_df.iloc[val_idx].reset_index(drop=True)
    return train_df, val_df


def fit_single_split(
    cfg: SpeechDGTConfig,
    run_dir: Path,
    split_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    logger,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    device = resolve_device(cfg.train.device)

    scaler_stats = fit_feature_standardizer(train_df["feature_path"].tolist(), key="x_multimodal")
    scaler_path = run_dir / f"{split_name}_scaler.npz"
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(scaler_path, **scaler_stats)

    train_loader, val_loader, test_loader = build_dataloaders(
        cfg=cfg,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        scaler_stats=scaler_stats,
    )

    model = SpeechDGTModel(cfg=cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    total_steps = max(1, cfg.train.epochs * max(1, len(train_loader)))
    scheduler = build_scheduler(optimizer=optimizer, total_steps=total_steps, warmup_ratio=cfg.train.warmup_ratio)
    amp_scaler = torch.cuda.amp.GradScaler(enabled=(cfg.train.mixed_precision and device.type == "cuda"))

    pos_weight = compute_pos_weight(train_df=train_df, device=device)

    split_dir = run_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = split_dir / "best.pt"

    writer = init_tensorboard(cfg.paths.logs_dir / run_dir.name / split_name)

    best_score = -float("inf")
    best_state: Optional[Dict[str, Any]] = None
    patience = 0

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss = run_epoch_train(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=amp_scaler,
            device=device,
            cfg=cfg,
            pos_weight=pos_weight,
        )

        val_metrics, _ = run_epoch_eval(
            model=model,
            loader=val_loader,
            device=device,
            threshold=cfg.eval.threshold,
            top_k_salience=cfg.inference.top_k_salience,
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("metrics/val_auc", val_metrics["auc"], epoch)
        writer.add_scalar("metrics/val_f1", val_metrics["f1"], epoch)

        score = val_metrics["auc"]
        if np.isnan(score):
            score = val_metrics["f1"]

        logger.info(
            "%s | epoch=%d | train_loss=%.5f | val_auc=%.4f | val_f1=%.4f",
            split_name,
            epoch,
            train_loss,
            val_metrics["auc"],
            val_metrics["f1"],
        )

        if score > best_score:
            best_score = score
            patience = 0
            best_state = copy.deepcopy(model.state_dict())

            save_checkpoint(
                path=best_ckpt_path,
                model_state=model.state_dict(),
                optim_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                epoch=epoch,
                best_metric=float(best_score),
                cfg_dict=cfg.to_dict(),
                scaler_stats=scaler_stats,
                extra={"split_name": split_name},
            )
        else:
            patience += 1
            if patience >= cfg.train.early_stopping_patience:
                logger.info("%s | early stopping at epoch %d", split_name, epoch)
                break

    writer.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        ckpt = load_checkpoint(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])

    test_metrics, pred_df = run_epoch_eval(
        model=model,
        loader=test_loader,
        device=device,
        threshold=cfg.eval.threshold,
        top_k_salience=cfg.inference.top_k_salience,
    )

    pred_path = split_dir / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    logger.info("%s | test metrics: %s", split_name, test_metrics)

    return test_metrics, pred_df


def run_cross_validation(
    cfg: SpeechDGTConfig,
    feature_manifest_path: Path,
    run_name: str,
    dataset_filter: Optional[List[str]],
    logger,
) -> Dict[str, Any]:
    df = pd.read_csv(feature_manifest_path)
    if "status" in df.columns:
        df = df[df["status"] == "ok"].reset_index(drop=True)

    if dataset_filter:
        df = df[df[cfg.eval.dataset_col].isin(dataset_filter)].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No samples available for cross-validation after filtering")

    splits = make_group_kfold_splits(
        manifest_df=df,
        n_splits=cfg.eval.n_splits,
        group_col=cfg.eval.group_col,
        stratify_col=cfg.eval.label_col,
        seed=cfg.train.seed,
    )

    run_dir = cfg.paths.checkpoints_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics: List[Dict[str, float]] = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(splits, start=1):
        split_name = f"fold_{fold_idx}"
        trainval_df = df.iloc[trainval_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        train_df, val_df = split_train_val(trainval_df=trainval_df, cfg=cfg, seed=cfg.train.seed + fold_idx)

        logger.info(
            "%s | train=%d val=%d test=%d",
            split_name,
            len(train_df),
            len(val_df),
            len(test_df),
        )

        metrics, _ = fit_single_split(
            cfg=cfg,
            run_dir=run_dir,
            split_name=split_name,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            logger=logger,
        )
        metrics["fold"] = float(fold_idx)
        fold_metrics.append(metrics)

    fold_df = pd.DataFrame(fold_metrics)
    result_dir = cfg.paths.results_dir / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics_path = result_dir / "fold_metrics.csv"
    fold_df.to_csv(fold_metrics_path, index=False)

    summary = aggregate_fold_metrics([{k: v for k, v in m.items() if k != "fold"} for m in fold_metrics])
    summary["n_folds"] = float(cfg.eval.n_splits)
    summary["dataset_filter"] = dataset_filter or ["ALL"]

    save_json(result_dir / "cv_summary.json", summary)
    logger.info("Cross-validation summary: %s", summary)
    return summary


def run_zero_shot_evaluation(
    cfg: SpeechDGTConfig,
    feature_manifest_path: Path,
    run_name: str,
    logger,
) -> Optional[Dict[str, Any]]:
    df = pd.read_csv(feature_manifest_path)
    if "status" in df.columns:
        df = df[df["status"] == "ok"].reset_index(drop=True)

    train_df = df[df[cfg.eval.dataset_col].isin(cfg.eval.train_datasets)].reset_index(drop=True)
    test_df = df[df[cfg.eval.dataset_col] == cfg.eval.zero_shot_dataset].reset_index(drop=True)

    if len(train_df) == 0 or len(test_df) == 0:
        logger.warning("Skipping zero-shot evaluation due to missing train or zero-shot dataset rows")
        return None

    train_sub_df, val_df = split_train_val(trainval_df=train_df, cfg=cfg, seed=cfg.train.seed + 1000)

    run_dir = cfg.paths.checkpoints_dir / run_name
    split_name = "zero_shot"

    metrics, _ = fit_single_split(
        cfg=cfg,
        run_dir=run_dir,
        split_name=split_name,
        train_df=train_sub_df,
        val_df=val_df,
        test_df=test_df,
        logger=logger,
    )

    result_dir = cfg.paths.results_dir / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    save_json(result_dir / "wls_zero_shot.json", metrics)
    logger.info("Zero-shot metrics: %s", metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechDGT end-to-end training pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--run_name", type=str, default="speechdgt_run", help="Run name")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["preprocess", "features", "train", "all"],
        help="Pipeline stage",
    )
    parser.add_argument("--manifest", type=str, default=None, help="Raw manifest CSV path")
    parser.add_argument("--preprocess_manifest", type=str, default=None, help="Preprocess manifest CSV path")
    parser.add_argument("--feature_manifest", type=str, default=None, help="Feature manifest CSV path")
    parser.add_argument(
        "--dataset_filter",
        type=str,
        default=None,
        help="Comma-separated dataset names for CV, for example Pitt,Delaware",
    )
    parser.add_argument(
        "--skip_zero_shot",
        action="store_true",
        help="Skip held-out zero-shot evaluation",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=None,
        help="Config override key=value, repeatable",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(args.config, overrides=args.override)

    set_seed(cfg.train.seed)

    logger = get_logger("speechdgt_training", cfg.paths.logs_dir / f"{args.run_name}.log")
    logger.info("Starting pipeline stage=%s", args.stage)
    logger.info("Train config: %s", asdict(cfg.train))

    manifest_path = Path(args.manifest) if args.manifest else cfg.paths.manifest_path
    preprocess_manifest_path = (
        Path(args.preprocess_manifest)
        if args.preprocess_manifest
        else cfg.paths.preprocess_dir / "preprocess_manifest.csv"
    )
    feature_manifest_path = (
        Path(args.feature_manifest)
        if args.feature_manifest
        else cfg.paths.features_dir / "feature_manifest.csv"
    )

    if args.stage in {"preprocess", "all"}:
        preprocessor = SpeechDataPreprocessor(cfg=cfg, logger=logger)
        preprocessor.run(manifest_path=manifest_path)

    if args.stage in {"features", "all"}:
        extractor = MultimodalFeatureExtractor(cfg=cfg, logger=logger)
        extractor.run(preprocess_manifest_path=preprocess_manifest_path)

    if args.stage in {"train", "all"}:
        dataset_filter = None
        if args.dataset_filter:
            dataset_filter = [x.strip() for x in args.dataset_filter.split(",") if x.strip()]

        cv_summary = run_cross_validation(
            cfg=cfg,
            feature_manifest_path=feature_manifest_path,
            run_name=args.run_name,
            dataset_filter=dataset_filter,
            logger=logger,
        )
        logger.info("CV summary: %s", cv_summary)

        if not args.skip_zero_shot:
            run_zero_shot_evaluation(
                cfg=cfg,
                feature_manifest_path=feature_manifest_path,
                run_name=args.run_name,
                logger=logger,
            )


if __name__ == "__main__":
    main()

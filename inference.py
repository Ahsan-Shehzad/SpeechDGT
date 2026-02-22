from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from config import get_config
from Multimodal_Feature_Extraction import MultimodalFeatureExtractor
from Speech_Data_Preprocessing import SpeechDataPreprocessor
from training import SpeechDGTModel
from utils import get_logger, load_checkpoint, resolve_device, set_seed


def load_scaler_stats(
    checkpoint_payload: Dict[str, Any],
    scaler_npz_path: Optional[Path],
) -> Optional[Dict[str, np.ndarray]]:
    if "scaler_stats" in checkpoint_payload and checkpoint_payload["scaler_stats"] is not None:
        stats = checkpoint_payload["scaler_stats"]
        if "mean" in stats and "std" in stats:
            return {
                "mean": np.asarray(stats["mean"], dtype=np.float32),
                "std": np.asarray(stats["std"], dtype=np.float32),
            }

    if scaler_npz_path is not None:
        with np.load(scaler_npz_path) as payload:
            return {
                "mean": payload["mean"].astype(np.float32),
                "std": payload["std"].astype(np.float32),
            }

    return None


def predict_feature_file(
    model: SpeechDGTModel,
    feature_path: Path,
    scaler_stats: Optional[Dict[str, np.ndarray]],
    device: torch.device,
    threshold: float,
    top_k_salience: int,
) -> Dict[str, Any]:
    with np.load(feature_path, allow_pickle=True) as payload:
        x = payload["x_multimodal"].astype(np.float32)
        duration_sec = float(payload["duration_sec"][0])
        sample_id = str(payload["sample_id"][0]) if "sample_id" in payload else feature_path.stem
        participant_id = str(payload["participant_id"][0]) if "participant_id" in payload else sample_id
        dataset = str(payload["dataset"][0]) if "dataset" in payload else "inference"

    if scaler_stats is not None:
        x = (x - scaler_stats["mean"]) / scaler_stats["std"]

    x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    window_mask = torch.ones((1, x.shape[0]), dtype=torch.bool, device=device)
    duration_tensor = torch.tensor([duration_sec], dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        out = model(
            x=x_tensor,
            window_mask=window_mask,
            duration_sec=duration_tensor,
            labels=None,
            pos_weight=None,
            threshold=threshold,
            top_k_salience=top_k_salience,
        )

    prob = float(out["probs"].squeeze(0).detach().cpu().item())
    pred = int(out["preds"].squeeze(0).detach().cpu().item())
    top_moments = out["top_moments"][0]

    return {
        "sample_id": sample_id,
        "participant_id": participant_id,
        "dataset": dataset,
        "feature_path": str(feature_path.resolve()),
        "probability": prob,
        "prediction": pred,
        "threshold": threshold,
        "top_moments": top_moments,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechDGT inference")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--audio_path", type=str, default=None, help="Single audio path for inference")
    parser.add_argument("--manifest", type=str, default=None, help="Batch manifest with audio_path column")
    parser.add_argument("--scaler", type=str, default=None, help="Optional scaler .npz path")
    parser.add_argument("--output_json", type=str, default=None, help="Output json/jsonl path")
    parser.add_argument("--threshold", type=float, default=None, help="Decision threshold")
    parser.add_argument("--top_k_salience", type=int, default=None, help="Top-k salient moments to return")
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

    logger = get_logger("speechdgt_inference", cfg.paths.logs_dir / "inference.log")

    if (args.audio_path is None) == (args.manifest is None):
        raise ValueError("Provide exactly one of --audio_path or --manifest")

    checkpoint_path = Path(args.checkpoint)
    device = resolve_device(cfg.train.device)
    ckpt = load_checkpoint(checkpoint_path, map_location=device)

    model = SpeechDGTModel(cfg=cfg).to(device)
    model.load_state_dict(ckpt["model_state"]) 

    scaler_stats = load_scaler_stats(
        checkpoint_payload=ckpt,
        scaler_npz_path=Path(args.scaler) if args.scaler is not None else None,
    )

    threshold = (
        args.threshold
        if args.threshold is not None
        else (cfg.inference.threshold if cfg.inference.threshold is not None else cfg.eval.threshold)
    )
    top_k = args.top_k_salience if args.top_k_salience is not None else cfg.inference.top_k_salience

    preprocessor = SpeechDataPreprocessor(cfg=cfg, logger=logger)
    extractor = MultimodalFeatureExtractor(cfg=cfg, logger=logger)

    results: List[Dict[str, Any]] = []

    if args.audio_path is not None:
        audio_path = Path(args.audio_path)
        prep_record = preprocessor.process_audio_file(audio_path=audio_path)
        if prep_record["status"] != "ok":
            raise RuntimeError(f"Preprocessing failed: {prep_record}")

        feat_record = extractor.extract_single_preprocessed(prep_record)
        if feat_record["status"] != "ok":
            raise RuntimeError(f"Feature extraction failed: {feat_record}")

        pred = predict_feature_file(
            model=model,
            feature_path=Path(feat_record["feature_path"]),
            scaler_stats=scaler_stats,
            device=device,
            threshold=threshold,
            top_k_salience=top_k,
        )
        results.append(pred)
    else:
        manifest_df = pd.read_csv(Path(args.manifest))
        if "audio_path" not in manifest_df.columns:
            raise ValueError("Manifest must include audio_path column")

        for row in manifest_df.itertuples(index=False):
            row_dict = row._asdict()
            audio_path = Path(str(row_dict["audio_path"]))
            sample_id = row_dict.get("sample_id", audio_path.stem)
            participant_id = row_dict.get("participant_id", sample_id)
            dataset = row_dict.get("dataset", "inference")

            prep_record = preprocessor.process_audio_file(
                audio_path=audio_path,
                sample_id=str(sample_id),
                participant_id=str(participant_id),
                dataset=str(dataset),
                label=-1,
            )
            if prep_record["status"] != "ok":
                logger.warning("Skipping sample %s due to preprocess failure", sample_id)
                continue

            feat_record = extractor.extract_single_preprocessed(prep_record)
            if feat_record["status"] != "ok":
                logger.warning("Skipping sample %s due to feature extraction failure", sample_id)
                continue

            pred = predict_feature_file(
                model=model,
                feature_path=Path(feat_record["feature_path"]),
                scaler_stats=scaler_stats,
                device=device,
                threshold=threshold,
                top_k_salience=top_k,
            )
            results.append(pred)

    if args.output_json is not None:
        out_path = Path(args.output_json)
    else:
        out_path = cfg.paths.inference_dir / ("prediction.json" if len(results) == 1 else "predictions.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if len(results) == 1:
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results[0], f, indent=2, ensure_ascii=True)
    else:
        with out_path.open("w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")

    logger.info("Saved %d predictions to %s", len(results), out_path)


if __name__ == "__main__":
    main()

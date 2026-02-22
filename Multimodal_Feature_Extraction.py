from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import spacy
import torch
import torchaudio
from tqdm import tqdm

from config import SpeechDGTConfig, get_config
from utils import get_logger, save_json


class MultimodalFeatureExtractor:
    def __init__(self, cfg: SpeechDGTConfig, logger: Optional[logging.Logger] = None) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger(__name__)
        self._smile = self._build_smile_extractor()
        self._nlp = spacy.load(cfg.feature.spacy_model)
        self._pos_tags = list(cfg.feature.pos_tags)
        self._pos_index = {tag: i for i, tag in enumerate(self._pos_tags)}
        self._filler_set = set(t.lower() for t in cfg.feature.filler_lexicon)

    def _build_smile_extractor(self):
        try:
            import opensmile
        except ImportError as exc:
            raise ImportError("opensmile is required. Install opensmile==2.5.*") from exc

        feature_set = getattr(opensmile.FeatureSet, self.cfg.feature.opensmile_feature_set)
        feature_level = getattr(opensmile.FeatureLevel, self.cfg.feature.opensmile_feature_level)
        return opensmile.Smile(feature_set=feature_set, feature_level=feature_level)

    @staticmethod
    def _load_windows_table(windows_path: Path) -> pd.DataFrame:
        if windows_path.suffix.lower() == ".parquet":
            return pd.read_parquet(windows_path)
        return pd.read_csv(windows_path)

    def _extract_acoustic(self, window_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if window_signal.size == 0:
            return np.zeros((self.cfg.feature.d_a,), dtype=np.float32)

        feat_df = self._smile.process_signal(window_signal.astype(np.float32), sampling_rate=sample_rate)
        vec = feat_df.to_numpy().reshape(-1).astype(np.float32)

        if vec.size > self.cfg.feature.d_a:
            vec = vec[: self.cfg.feature.d_a]
        elif vec.size < self.cfg.feature.d_a:
            vec = np.pad(vec, (0, self.cfg.feature.d_a - vec.size), mode="constant")

        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        return vec

    @staticmethod
    def _compute_mattr(tokens: Sequence[str], window_size: int = 20) -> float:
        n = len(tokens)
        if n == 0:
            return 0.0
        w = min(window_size, n)
        if n <= w:
            return float(len(set(tokens)) / n)

        ttrs: List[float] = []
        for i in range(0, n - w + 1):
            chunk = tokens[i : i + w]
            ttrs.append(len(set(chunk)) / w)
        return float(np.mean(ttrs)) if ttrs else 0.0

    @staticmethod
    def _dependency_tree_depth(token) -> int:
        children = list(token.children)
        if not children:
            return 1
        return 1 + max(MultimodalFeatureExtractor._dependency_tree_depth(child) for child in children)

    def _extract_linguistic(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        is_empty = 1.0 if len(text) == 0 else 0.0

        if len(text) == 0:
            base = np.zeros((self.cfg.feature.d_l,), dtype=np.float32)
            base[-1] = 1.0
            return base

        doc = self._nlp(text.lower())
        tokens = [t.text for t in doc if not t.is_space]
        alpha_tokens = [t for t in doc if t.is_alpha]
        alpha_text = [t.text for t in alpha_tokens]

        num_tokens = float(len(tokens))
        num_alpha = float(len(alpha_tokens))
        mean_token_len = float(np.mean([len(t) for t in tokens])) if tokens else 0.0

        unique_tokens = len(set(tokens))
        ttr = float(unique_tokens / len(tokens)) if tokens else 0.0
        mattr = self._compute_mattr(tokens=tokens, window_size=20)

        pos_dist = np.zeros((len(self._pos_tags),), dtype=np.float32)
        if alpha_tokens:
            for tok in alpha_tokens:
                idx = self._pos_index.get(tok.pos_)
                if idx is not None:
                    pos_dist[idx] += 1.0
            pos_dist /= float(len(alpha_tokens))

        if alpha_tokens:
            dep_distances = [abs(tok.i - tok.head.i) for tok in alpha_tokens]
            mean_dep_dist = float(np.mean(dep_distances))
        else:
            mean_dep_dist = 0.0

        sentence_roots = [sent.root for sent in doc.sents] if doc.has_annotation("SENT_START") else []
        if sentence_roots:
            max_tree_depth = float(max(self._dependency_tree_depth(root) for root in sentence_roots))
        else:
            max_tree_depth = 0.0

        subordinate_labels = {"ccomp", "xcomp", "advcl"}
        if alpha_tokens:
            subordinate_frac = float(
                sum(1 for tok in alpha_tokens if tok.dep_ in subordinate_labels) / len(alpha_tokens)
            )
        else:
            subordinate_frac = 0.0

        filler_count = float(sum(1 for tok in alpha_text if tok in self._filler_set))
        unigram_repeat = float(sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1]))

        bigram_repeat = 0.0
        for i in range(3, len(tokens)):
            prev_bigram = (tokens[i - 3], tokens[i - 2])
            curr_bigram = (tokens[i - 1], tokens[i])
            if prev_bigram == curr_bigram:
                bigram_repeat += 1.0

        feature = np.concatenate(
            [
                np.asarray([num_tokens, num_alpha, mean_token_len, ttr, mattr], dtype=np.float32),
                pos_dist.astype(np.float32),
                np.asarray([mean_dep_dist, max_tree_depth, subordinate_frac], dtype=np.float32),
                np.asarray([filler_count, unigram_repeat, bigram_repeat], dtype=np.float32),
                np.asarray([is_empty], dtype=np.float32),
            ],
            axis=0,
        )

        if feature.size != self.cfg.feature.d_l:
            raise ValueError(
                f"Linguistic feature dim mismatch: got {feature.size}, expected {self.cfg.feature.d_l}"
            )
        return feature

    def extract_record(self, row: pd.Series) -> Dict[str, Any]:
        sample_id = str(row["sample_id"])
        sample_dir = Path(str(row["sample_dir"]))
        participant_audio_path = Path(str(row["participant_audio_path"]))
        windows_path = Path(str(row["windows_path"]))
        label = int(row.get("label", -1))
        participant_id = str(row.get("participant_id", sample_id))
        dataset = str(row.get("dataset", "unknown"))

        out_feature_path = self.cfg.paths.features_dir / f"{sample_id}.npz"
        out_meta_path = self.cfg.paths.features_dir / f"{sample_id}.json"

        try:
            waveform, sr = torchaudio.load(str(participant_audio_path))
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if sr != self.cfg.preprocess.sample_rate:
                waveform = torchaudio.functional.resample(
                    waveform,
                    orig_freq=sr,
                    new_freq=self.cfg.preprocess.sample_rate,
                )
                sr = self.cfg.preprocess.sample_rate

            windows_df = self._load_windows_table(windows_path)
            if windows_df.empty:
                raise ValueError("Window table is empty")

            x_acoustic: List[np.ndarray] = []
            x_linguistic: List[np.ndarray] = []

            full_wave = waveform.squeeze(0).numpy().astype(np.float32)
            for win in windows_df.itertuples(index=False):
                start_sec = float(win.start_sec)
                end_sec = float(win.end_sec)
                start_idx = max(0, int(round(start_sec * sr)))
                end_idx = min(full_wave.shape[0], int(round(end_sec * sr)))
                window_signal = full_wave[start_idx:end_idx]
                text = str(getattr(win, "text", ""))

                acoustic_vec = self._extract_acoustic(window_signal=window_signal, sample_rate=sr)
                linguistic_vec = self._extract_linguistic(text=text)

                x_acoustic.append(acoustic_vec)
                x_linguistic.append(linguistic_vec)

            x_a = np.stack(x_acoustic, axis=0).astype(np.float32)
            x_l = np.stack(x_linguistic, axis=0).astype(np.float32)
            x_m = np.concatenate([x_a, x_l], axis=1).astype(np.float32)

            duration_sec = float(full_wave.shape[0] / sr)
            np.savez_compressed(
                out_feature_path,
                x_acoustic=x_a,
                x_linguistic=x_l,
                x_multimodal=x_m,
                window_start_sec=windows_df["start_sec"].to_numpy(dtype=np.float32),
                window_end_sec=windows_df["end_sec"].to_numpy(dtype=np.float32),
                duration_sec=np.asarray([duration_sec], dtype=np.float32),
                label=np.asarray([label], dtype=np.int64),
                sample_id=np.asarray([sample_id]),
                participant_id=np.asarray([participant_id]),
                dataset=np.asarray([dataset]),
            )

            record = {
                "sample_id": sample_id,
                "participant_id": participant_id,
                "dataset": dataset,
                "label": label,
                "feature_path": str(out_feature_path.resolve()),
                "n_windows": int(x_m.shape[0]),
                "d_total": int(x_m.shape[1]),
                "duration_sec": duration_sec,
                "sample_dir": str(sample_dir.resolve()),
                "status": "ok",
            }
            save_json(out_meta_path, record)
            return record
        except Exception as exc:
            self.logger.exception("Feature extraction failed for sample_id=%s", sample_id)
            record = {
                "sample_id": sample_id,
                "participant_id": participant_id,
                "dataset": dataset,
                "label": label,
                "status": "failed",
                "error": str(exc),
            }
            save_json(out_meta_path, record)
            return record

    def run(self, preprocess_manifest_path: Path) -> pd.DataFrame:
        df = pd.read_csv(preprocess_manifest_path)
        if "status" not in df.columns:
            raise ValueError("preprocess manifest must include a status column")

        ok_df = df[df["status"] == "ok"].reset_index(drop=True)
        records: List[Dict[str, Any]] = []

        for row in tqdm(ok_df.itertuples(index=False), total=len(ok_df), desc="Feature Extraction"):
            record = self.extract_record(pd.Series(row._asdict()))
            records.append(record)

        out_df = pd.DataFrame(records)
        out_path = self.cfg.paths.features_dir / "feature_manifest.csv"
        out_df.to_csv(out_path, index=False)
        self.logger.info("Saved feature manifest to %s", out_path)
        return out_df

    def extract_single_preprocessed(self, preprocessed_record: Dict[str, Any]) -> Dict[str, Any]:
        row = pd.Series(preprocessed_record)
        return self.extract_record(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechDGT multimodal feature extraction")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--preprocess_manifest",
        type=str,
        default=None,
        help="Path to preprocess_manifest.csv",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=None,
        help="Config override in key=value format, repeatable",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(args.config, overrides=args.override)

    preprocess_manifest_path = (
        Path(args.preprocess_manifest)
        if args.preprocess_manifest is not None
        else cfg.paths.preprocess_dir / "preprocess_manifest.csv"
    )

    logger = get_logger("feature_extraction", cfg.paths.logs_dir / "feature_extraction.log")
    logger.info("Starting feature extraction with config: %s", asdict(cfg.feature))

    extractor = MultimodalFeatureExtractor(cfg=cfg, logger=logger)
    extractor.run(preprocess_manifest_path=preprocess_manifest_path)


if __name__ == "__main__":
    main()

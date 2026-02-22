from __future__ import annotations

import argparse
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

from config import SpeechDGTConfig, get_config
from utils import get_logger, hash_audio_file, save_json


class SpeechDataPreprocessor:
    def __init__(self, cfg: SpeechDGTConfig, logger: Optional[logging.Logger] = None) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger(__name__)
        self._diarization_pipeline = None
        self._asr_model = None

    def _load_audio(self, audio_path: Path) -> Tuple[torch.Tensor, int]:
        waveform, sample_rate = torchaudio.load(str(audio_path))
        return waveform, int(sample_rate)

    def _to_mono_resample(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform with shape [C, T], got {waveform.shape}")
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        target_sr = self.cfg.preprocess.sample_rate
        if sample_rate != target_sr:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=target_sr)
        return waveform

    def _rms_normalize(self, waveform: torch.Tensor) -> torch.Tensor:
        eps = self.cfg.preprocess.rms_eps
        rms = torch.sqrt(torch.mean(waveform.pow(2)) + eps)
        return waveform / rms

    def _trim_leading_trailing_silence(self, waveform: torch.Tensor) -> torch.Tensor:
        sample_rate = self.cfg.preprocess.sample_rate
        frame_len = max(1, int(self.cfg.preprocess.trim_frame_ms * sample_rate / 1000.0))
        hop = max(1, int(self.cfg.preprocess.trim_hop_ms * sample_rate / 1000.0))
        threshold = self.cfg.preprocess.trim_energy_threshold

        if waveform.shape[-1] < frame_len:
            return waveform

        x = waveform.squeeze(0)
        frames = x.unfold(dimension=0, size=frame_len, step=hop)
        energy = frames.pow(2).mean(dim=1)
        keep = torch.where(energy >= threshold)[0]

        if keep.numel() == 0:
            return waveform

        start_idx = int(keep[0].item() * hop)
        end_idx = int(min(x.numel(), keep[-1].item() * hop + frame_len))
        if end_idx <= start_idx:
            return waveform
        return waveform[:, start_idx:end_idx]

    def _get_diarization_pipeline(self):
        if self._diarization_pipeline is not None:
            return self._diarization_pipeline

        try:
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise ImportError(
                "pyannote.audio is required for diarization. Install pyannote.audio==3.1."
            ) from exc

        auth_token = self.cfg.preprocess.diarization_auth_token
        if auth_token is None:
            auth_token = os.environ.get(self.cfg.preprocess.diarization_auth_env)

        pipeline = Pipeline.from_pretrained(self.cfg.preprocess.diarization_model, use_auth_token=auth_token)

        device_name = self.cfg.preprocess.diarization_device
        if device_name == "cuda" and torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
        else:
            pipeline.to(torch.device("cpu"))

        self._diarization_pipeline = pipeline
        return pipeline

    def _run_diarization(self, waveform: torch.Tensor) -> List[Dict[str, Any]]:
        duration_sec = waveform.shape[-1] / self.cfg.preprocess.sample_rate
        if duration_sec <= 0.0:
            return []

        try:
            pipeline = self._get_diarization_pipeline()
            diarization = pipeline({"waveform": waveform, "sample_rate": self.cfg.preprocess.sample_rate})
            segments: List[Dict[str, Any]] = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append(
                    {
                        "start": float(turn.start),
                        "end": float(turn.end),
                        "speaker": str(speaker),
                    }
                )
            if segments:
                return segments
        except Exception as exc:
            self.logger.warning("Diarization failed, falling back to single-speaker mode: %s", exc)

        return [{"start": 0.0, "end": float(duration_sec), "speaker": "SPEAKER_00"}]

    @staticmethod
    def _speaker_durations(segments: List[Dict[str, Any]]) -> Dict[str, float]:
        durations: Dict[str, float] = {}
        for seg in segments:
            speaker = str(seg["speaker"])
            durations[speaker] = durations.get(speaker, 0.0) + max(0.0, float(seg["end"]) - float(seg["start"]))
        return durations

    def _select_participant_speaker(
        self,
        segments: List[Dict[str, Any]],
        interviewer_label_hint: Optional[str] = None,
    ) -> str:
        durations = self._speaker_durations(segments)
        if not durations:
            return "SPEAKER_00"

        interviewer_labels = set(self.cfg.preprocess.interviewer_labels)
        if interviewer_label_hint:
            interviewer_labels.add(str(interviewer_label_hint))

        candidates = {spk: dur for spk, dur in durations.items() if spk not in interviewer_labels}
        if not candidates:
            candidates = durations

        participant_speaker = max(candidates.items(), key=lambda kv: kv[1])[0]
        return participant_speaker

    def _merge_segments(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not segments:
            return []
        segments_sorted = sorted(segments, key=lambda x: (float(x["start"]), float(x["end"])))
        merged: List[Dict[str, Any]] = [dict(segments_sorted[0])]
        gap = self.cfg.preprocess.merge_gap_sec

        for seg in segments_sorted[1:]:
            prev = merged[-1]
            if float(seg["start"]) - float(prev["end"]) < gap:
                prev["end"] = max(float(prev["end"]), float(seg["end"]))
            else:
                merged.append(dict(seg))
        return merged

    def _concatenate_segments(
        self,
        waveform: torch.Tensor,
        segments: List[Dict[str, Any]],
    ) -> torch.Tensor:
        sample_rate = self.cfg.preprocess.sample_rate
        pieces: List[torch.Tensor] = []
        total_samples = waveform.shape[-1]

        for seg in segments:
            start = max(0, int(round(float(seg["start"]) * sample_rate)))
            end = min(total_samples, int(round(float(seg["end"]) * sample_rate)))
            if end > start:
                pieces.append(waveform[:, start:end])

        if not pieces:
            return torch.zeros((1, 0), dtype=waveform.dtype)
        return torch.cat(pieces, dim=-1)

    def _get_asr_model(self):
        if self._asr_model is not None:
            return self._asr_model

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is required for ASR. Install faster-whisper==1.0.*"
            ) from exc

        device = self.cfg.asr.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        compute_type = self.cfg.asr.compute_type
        if device == "cpu" and compute_type == "float16":
            compute_type = "float32"

        self._asr_model = WhisperModel(
            self.cfg.asr.model_name,
            device=device,
            compute_type=compute_type,
        )
        return self._asr_model

    def _run_asr(self, waveform: torch.Tensor) -> List[Dict[str, Any]]:
        if waveform.shape[-1] == 0:
            return []

        model = self._get_asr_model()
        audio = waveform.squeeze(0).detach().cpu().numpy().astype(np.float32)

        segments, _ = model.transcribe(
            audio,
            beam_size=self.cfg.asr.beam_size,
            language=self.cfg.asr.language,
            vad_filter=False,
            word_timestamps=False,
        )

        output: List[Dict[str, Any]] = []
        for seg in segments:
            output.append(
                {
                    "text": str(seg.text).strip(),
                    "start": float(seg.start),
                    "end": float(seg.end),
                }
            )
        return output

    def _build_windows(self, duration_sec: float) -> pd.DataFrame:
        L = self.cfg.window.length_sec
        H = self.cfg.window.hop_sec

        if duration_sec <= 0.0:
            return pd.DataFrame(columns=["window_id", "start_sec", "end_sec"])

        if duration_sec < L:
            starts = np.array([0.0], dtype=np.float64)
            ends = np.array([duration_sec], dtype=np.float64)
        else:
            n_windows = int(np.floor((duration_sec - L) / H) + 1)
            starts = np.arange(n_windows, dtype=np.float64) * H
            ends = starts + L

        df = pd.DataFrame(
            {
                "window_id": np.arange(1, len(starts) + 1, dtype=np.int64),
                "start_sec": starts,
                "end_sec": ends,
            }
        )
        return df

    @staticmethod
    def _window_text(window_start: float, window_end: float, asr_segments: List[Dict[str, Any]]) -> str:
        texts: List[str] = []
        for seg in asr_segments:
            if float(seg["end"]) > window_start and float(seg["start"]) < window_end:
                text = str(seg["text"]).strip()
                if text:
                    texts.append(text)
        return " ".join(texts).strip()

    def _write_windows_table(self, df: pd.DataFrame, sample_dir: Path) -> Path:
        parquet_path = sample_dir / "windows.parquet"
        csv_path = sample_dir / "windows.csv"

        try:
            df.to_parquet(parquet_path, index=False)
            if csv_path.exists():
                csv_path.unlink()
            return parquet_path
        except Exception:
            df.to_csv(csv_path, index=False)
            return csv_path

    def process_row(self, row: pd.Series) -> Dict[str, Any]:
        audio_path = Path(str(row["audio_path"]))
        sample_id = str(row.get("sample_id", audio_path.stem))
        participant_id = str(row.get("participant_id", sample_id))
        dataset = str(row.get("dataset", "unknown"))
        label = int(row.get("label", -1))
        interviewer_label_hint = row.get("interviewer_label_hint")
        sample_dir = self.cfg.paths.preprocess_dir / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        base_record: Dict[str, Any] = {
            "sample_id": sample_id,
            "participant_id": participant_id,
            "dataset": dataset,
            "label": label,
            "audio_path": str(audio_path.resolve()),
            "sample_dir": str(sample_dir.resolve()),
        }

        try:
            waveform, sample_rate = self._load_audio(audio_path)
            waveform = self._to_mono_resample(waveform, sample_rate)
            waveform = self._rms_normalize(waveform)
            waveform = self._trim_leading_trailing_silence(waveform)

            diarization_segments = self._run_diarization(waveform)
            participant_speaker = self._select_participant_speaker(
                diarization_segments, interviewer_label_hint=str(interviewer_label_hint) if pd.notna(interviewer_label_hint) else None
            )
            participant_segments = [s for s in diarization_segments if s["speaker"] == participant_speaker]
            participant_segments = self._merge_segments(participant_segments)

            participant_waveform = self._concatenate_segments(waveform, participant_segments)
            retained_sec = participant_waveform.shape[-1] / self.cfg.preprocess.sample_rate

            if retained_sec < self.cfg.preprocess.min_retained_sec:
                record = {
                    **base_record,
                    "status": "excluded_short_speech",
                    "retained_sec": float(retained_sec),
                    "n_windows": 0,
                }
                save_json(sample_dir / "meta.json", record)
                return record

            asr_segments = self._run_asr(participant_waveform)
            windows_df = self._build_windows(retained_sec)
            if windows_df.empty:
                record = {
                    **base_record,
                    "status": "excluded_no_windows",
                    "retained_sec": float(retained_sec),
                    "n_windows": 0,
                }
                save_json(sample_dir / "meta.json", record)
                return record

            windows_df["text"] = [
                self._window_text(float(r.start_sec), float(r.end_sec), asr_segments)
                for r in windows_df.itertuples(index=False)
            ]

            participant_audio_path = sample_dir / "participant.wav"
            torchaudio.save(str(participant_audio_path), participant_waveform, self.cfg.preprocess.sample_rate)
            windows_path = self._write_windows_table(windows_df, sample_dir)
            diarization_path = sample_dir / "diarization.json"
            asr_path = sample_dir / "asr_segments.json"

            save_json(diarization_path, {"segments": diarization_segments, "participant_speaker": participant_speaker})
            save_json(asr_path, {"segments": asr_segments})

            record = {
                **base_record,
                "status": "ok",
                "retained_sec": float(retained_sec),
                "n_windows": int(len(windows_df)),
                "participant_audio_path": str(participant_audio_path.resolve()),
                "windows_path": str(windows_path.resolve()),
                "diarization_path": str(diarization_path.resolve()),
                "asr_path": str(asr_path.resolve()),
                "audio_sha256": hash_audio_file(audio_path),
            }
            save_json(sample_dir / "meta.json", record)
            return record
        except Exception as exc:
            self.logger.exception("Preprocessing failed for sample_id=%s", sample_id)
            record = {
                **base_record,
                "status": "failed",
                "error": str(exc),
                "retained_sec": 0.0,
                "n_windows": 0,
            }
            save_json(sample_dir / "meta.json", record)
            return record

    def run(self, manifest_path: Path) -> pd.DataFrame:
        manifest_df = pd.read_csv(manifest_path)
        required_cols = {"audio_path"}
        missing = required_cols.difference(manifest_df.columns)
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        if "sample_id" not in manifest_df.columns:
            manifest_df["sample_id"] = manifest_df["audio_path"].map(lambda p: Path(str(p)).stem)
        if "participant_id" not in manifest_df.columns:
            manifest_df["participant_id"] = manifest_df["sample_id"]
        if "dataset" not in manifest_df.columns:
            manifest_df["dataset"] = "unknown"
        if "label" not in manifest_df.columns:
            manifest_df["label"] = -1

        records: List[Dict[str, Any]] = []
        for row in tqdm(manifest_df.itertuples(index=False), total=len(manifest_df), desc="Preprocessing"):
            record = self.process_row(pd.Series(row._asdict()))
            records.append(record)

        out_df = pd.DataFrame(records)
        out_path = self.cfg.paths.preprocess_dir / "preprocess_manifest.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        self.logger.info("Saved preprocess manifest to %s", out_path)
        return out_df

    def process_audio_file(
        self,
        audio_path: Path,
        sample_id: Optional[str] = None,
        participant_id: Optional[str] = None,
        dataset: str = "inference",
        label: int = -1,
    ) -> Dict[str, Any]:
        row = pd.Series(
            {
                "audio_path": str(audio_path),
                "sample_id": sample_id or audio_path.stem,
                "participant_id": participant_id or (sample_id or audio_path.stem),
                "dataset": dataset,
                "label": label,
            }
        )
        return self.process_row(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechDGT speech preprocessing pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--manifest", type=str, default=None, help="Path to raw manifest CSV")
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
    manifest_path = Path(args.manifest) if args.manifest is not None else cfg.paths.manifest_path

    logger = get_logger("speech_preprocess", cfg.paths.logs_dir / "speech_preprocess.log")
    logger.info("Starting preprocessing with config: %s", asdict(cfg.preprocess))

    preprocessor = SpeechDataPreprocessor(cfg=cfg, logger=logger)
    preprocessor.run(manifest_path=manifest_path)


if __name__ == "__main__":
    main()

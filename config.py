from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


UNIVERSAL_POS_TAGS: List[str] = [
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
]


@dataclass
class PathsConfig:
    data_dir: Path = Path("data")
    manifest_path: Path = Path("data/manifest.csv")
    artifacts_dir: Path = Path("artifacts")
    preprocess_dir: Path = Path("artifacts/preprocess")
    features_dir: Path = Path("artifacts/features")
    checkpoints_dir: Path = Path("checkpoints")
    results_dir: Path = Path("results")
    logs_dir: Path = Path("logs")
    cache_dir: Path = Path("artifacts/cache")
    inference_dir: Path = Path("results/inference")


@dataclass
class PreprocessConfig:
    sample_rate: int = 16000
    rms_eps: float = 1e-8
    trim_frame_ms: float = 25.0
    trim_hop_ms: float = 10.0
    trim_energy_threshold: float = 0.01
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    diarization_auth_token: Optional[str] = None
    diarization_auth_env: str = "HUGGINGFACE_TOKEN"
    interviewer_labels: List[str] = field(default_factory=list)
    merge_gap_sec: float = 0.2
    min_retained_sec: float = 30.0
    diarization_device: str = "cuda"


@dataclass
class ASRConfig:
    model_name: str = "base"
    beam_size: int = 5
    language: str = "en"
    compute_type: str = "float16"
    device: str = "cuda"


@dataclass
class WindowConfig:
    length_sec: float = 4.0
    hop_sec: float = 2.0
    min_retained_speech_sec: float = 30.0


@dataclass
class FeatureConfig:
    opensmile_feature_set: str = "eGeMAPSv02"
    opensmile_feature_level: str = "Functionals"
    spacy_model: str = "en_core_web_trf"
    filler_lexicon: List[str] = field(default_factory=lambda: ["um", "uh", "er"])
    pos_tags: List[str] = field(default_factory=lambda: UNIVERSAL_POS_TAGS.copy())
    d_a: int = 88
    d_l: int = 29


@dataclass
class ModelConfig:
    d: int = 128
    d_model: int = 256
    gat_layers: int = 2
    gat_heads: int = 4
    transformer_layers: int = 4
    transformer_heads: int = 8
    d_b: int = 64
    ffn_multiplier: int = 4
    classifier_hidden: int = 128
    dropout: float = 0.1
    d_total: Optional[int] = None


@dataclass
class MomentConfig:
    tau: float = 8.0
    k_max: int = 64
    monotonic_weight: float = 0.1
    rel_time_bin_size_sec: float = 1.0
    rel_time_clip: int = 32


@dataclass
class TrainConfig:
    batch_size: int = 8
    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 1e-2
    gradient_clip: float = 1.0
    warmup_ratio: float = 0.05
    early_stopping_patience: int = 10
    num_workers: int = 4
    seed: int = 42
    mixed_precision: bool = False
    log_every_n_steps: int = 20
    device: str = "cuda"


@dataclass
class EvalConfig:
    n_splits: int = 5
    val_ratio: float = 0.1
    threshold: float = 0.5
    deletion_top_r: int = 0
    group_col: str = "participant_id"
    label_col: str = "label"
    dataset_col: str = "dataset"
    train_datasets: List[str] = field(default_factory=lambda: ["Pitt", "Delaware"])
    zero_shot_dataset: str = "WLS"


@dataclass
class InferenceConfig:
    threshold: Optional[float] = None
    top_k_salience: int = 5


@dataclass
class SpeechDGTConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    moment: MomentConfig = field(default_factory=MomentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce_paths(cfg: SpeechDGTConfig) -> None:
    for field_obj in dataclasses.fields(cfg.paths):
        value = getattr(cfg.paths, field_obj.name)
        if isinstance(value, str):
            setattr(cfg.paths, field_obj.name, Path(value))


def _resolve_relative_paths(cfg: SpeechDGTConfig, cfg_path: Path) -> None:
    root = cfg_path.parent.resolve()
    for field_obj in dataclasses.fields(cfg.paths):
        value = getattr(cfg.paths, field_obj.name)
        if isinstance(value, Path) and not value.is_absolute():
            setattr(cfg.paths, field_obj.name, (root / value).resolve())


def _ensure_dirs(cfg: SpeechDGTConfig) -> None:
    for field_obj in dataclasses.fields(cfg.paths):
        value = getattr(cfg.paths, field_obj.name)
        if not isinstance(value, Path):
            continue
        if field_obj.name.endswith("_path"):
            continue
        value.mkdir(parents=True, exist_ok=True)
    cfg.paths.manifest_path.parent.mkdir(parents=True, exist_ok=True)


def _validate(cfg: SpeechDGTConfig) -> None:
    if cfg.preprocess.sample_rate <= 0:
        raise ValueError("preprocess.sample_rate must be > 0")
    if cfg.window.length_sec <= 0 or cfg.window.hop_sec <= 0:
        raise ValueError("window.length_sec and window.hop_sec must be > 0")
    if cfg.window.length_sec < cfg.window.hop_sec:
        raise ValueError("window.length_sec must be >= window.hop_sec")
    if cfg.preprocess.min_retained_sec < cfg.window.length_sec:
        raise ValueError("preprocess.min_retained_sec must be >= window.length_sec")
    if cfg.model.d_model % cfg.model.transformer_heads != 0:
        raise ValueError("model.d_model must be divisible by model.transformer_heads")
    if cfg.model.d % cfg.model.gat_heads != 0:
        raise ValueError("model.d must be divisible by model.gat_heads")
    if not (0.0 <= cfg.model.dropout < 1.0):
        raise ValueError("model.dropout must be in [0, 1)")
    if cfg.model.ffn_multiplier < 1:
        raise ValueError("model.ffn_multiplier must be >= 1")
    if cfg.feature.d_a <= 0 or cfg.feature.d_l <= 0:
        raise ValueError("feature.d_a and feature.d_l must be > 0")
    if cfg.moment.k_max <= 0:
        raise ValueError("moment.k_max must be > 0")
    if cfg.moment.tau <= 0:
        raise ValueError("moment.tau must be > 0")
    if cfg.train.batch_size <= 0 or cfg.train.epochs <= 0:
        raise ValueError("train.batch_size and train.epochs must be > 0")
    if cfg.eval.n_splits < 2:
        raise ValueError("eval.n_splits must be >= 2")
    if not (0.0 < cfg.eval.val_ratio < 0.5):
        raise ValueError("eval.val_ratio must be in (0, 0.5)")
    if cfg.eval.deletion_top_r < 0:
        raise ValueError("eval.deletion_top_r must be >= 0")
    if cfg.inference.top_k_salience <= 0:
        raise ValueError("inference.top_k_salience must be > 0")
    if cfg.inference.threshold is not None and not (0.0 < cfg.inference.threshold < 1.0):
        raise ValueError("inference.threshold must be in (0, 1)")

    derived_d_total = cfg.feature.d_a + cfg.feature.d_l
    if cfg.model.d_total is None:
        cfg.model.d_total = derived_d_total
    elif cfg.model.d_total != derived_d_total:
        raise ValueError(
            "model.d_total is inconsistent with feature dims: "
            f"{cfg.model.d_total} != {derived_d_total}"
        )
    if len(cfg.feature.pos_tags) != 17:
        raise ValueError("feature.pos_tags must contain 17 Universal POS tags")
    if cfg.eval.threshold <= 0 or cfg.eval.threshold >= 1:
        raise ValueError("eval.threshold must be in (0, 1)")


def _update_dataclass(instance: Any, updates: Dict[str, Any]) -> Any:
    for key, value in updates.items():
        if not hasattr(instance, key):
            raise KeyError(f"Unknown config key: {key}")
        current = getattr(instance, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"Expected dict for nested config key '{key}'")
            _update_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def _infer_typed_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered == "none":
        return None
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        pass
    if raw.startswith("[") and raw.endswith("]"):
        return yaml.safe_load(raw)
    return raw


def _apply_overrides(payload: Dict[str, Any], overrides: Optional[List[str]]) -> Dict[str, Any]:
    if not overrides:
        return payload
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected key=value format.")
        key, value_raw = item.split("=", 1)
        value = _infer_typed_value(value_raw)
        keys = key.split(".")
        node: Dict[str, Any] = payload
        for part in keys[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Override path '{key}' conflicts with scalar value")
        node[keys[-1]] = value
    return payload


def get_config(path: str | Path, overrides: Optional[List[str]] = None) -> SpeechDGTConfig:
    cfg = SpeechDGTConfig()
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    payload = _apply_overrides(payload, overrides)
    _update_dataclass(cfg, payload)
    _coerce_paths(cfg)
    _resolve_relative_paths(cfg, cfg_path=cfg_path)
    _ensure_dirs(cfg)
    _validate(cfg)
    return cfg

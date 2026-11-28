"""Load and validate config.yaml; resolve all paths relative to the project root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.common.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

_REQUIRED_KEYS: dict[str, list[str]] = {
    "paths": ["raw_dir", "processed_dir", "reports_dir", "logs_dir", "models_dir"],
    "synthetic": ["seed", "n_customers", "n_days", "start_date", "fraud_rate", "inject_quality_issues"],
    "features": ["min_history_txns", "max_gap_seconds"],
    "split": ["train_frac", "val_frac", "min_frauds_per_split"],
    "models": ["random_state", "fp_cost", "bootstrap_samples", "creditcard_csv"],
    "autoencoder": ["hidden_dims", "latent_dim", "epochs", "batch_size", "learning_rate",
                    "weight_decay", "patience", "alarm_percentile"],
    "risk": ["anchor_probability", "category_cuts", "max_reference_rows", "explain_min_rarity", "top_signals"],
}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config, check required keys, and turn paths into absolute Paths."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise ConfigError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ConfigError("Config file is empty or not a mapping.")

    for section, keys in _REQUIRED_KEYS.items():
        if section not in cfg:
            raise ConfigError(f"Missing config section: '{section}'")
        for key in keys:
            if key not in cfg[section]:
                raise ConfigError(f"Missing config key: '{section}.{key}'")

    split = cfg["split"]
    if not 0 < split["train_frac"] + split["val_frac"] < 1:
        raise ConfigError("split.train_frac + split.val_frac must be between 0 and 1.")
    if not 0 < cfg["synthetic"]["fraud_rate"] < 0.5:
        raise ConfigError("synthetic.fraud_rate must be between 0 and 0.5.")

    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    cfg["models"]["creditcard_csv"] = PROJECT_ROOT / cfg["models"]["creditcard_csv"]
    return cfg

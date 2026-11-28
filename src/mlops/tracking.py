"""Experiment tracking: record params, metrics and artifacts for every run.

Uses MLflow when installed (pip install mlflow); otherwise writes the same information to JSON files so
the project works anywhere. The call site is identical either way, which is the point of a thin wrapper.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.common.logger import get_logger

logger = get_logger(__name__)
try:                                         # optional dependency
    import mlflow
except ImportError:
    mlflow = None


def log_run(runs_dir: Path, experiment: str, run_name: str, params: dict, metrics: dict,
            tags: dict | None = None, artifacts: list[Path] | None = None) -> str:
    """Returns the run id. Metrics must be real measured numbers; this function never invents any."""
    flat_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    if mlflow is not None:
        try:
            mlflow.set_tracking_uri(f"file:{Path(runs_dir).resolve()}")
            mlflow.set_experiment(experiment)
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics(flat_metrics)
                if tags:
                    mlflow.set_tags(tags)
                for a in artifacts or []:
                    mlflow.log_artifact(str(a))
                return run.info.run_id
        except Exception:                    # tracking must never break training
            logger.exception("MLflow logging failed; falling back to JSON run log")
    run_id = uuid.uuid4().hex[:12]
    path = Path(runs_dir) / experiment / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": run_id, "run_name": run_name, "started": datetime.now(timezone.utc).isoformat(),
                                "params": params, "metrics": flat_metrics, "tags": tags or {},
                                "artifacts": [str(a) for a in artifacts or []]}, indent=2, default=str), encoding="utf-8")
    return run_id


def data_fingerprint(df) -> str:
    """Short hash of the data a model was trained on (shape + column names + a content hash)."""
    import hashlib
    import pandas as pd
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    h.update(",".join(map(str, df.columns)).encode())
    return f"{df.shape[0]}x{df.shape[1]}:{h.hexdigest()[:16]}"

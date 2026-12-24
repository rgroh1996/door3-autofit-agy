"""Logging helpers for persisting experiment metrics and metadata to disk."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def log_experiment(
    name: str,
    metrics: dict,
    params: dict,
    *,
    description: str = "",
    status: str = "success",
    oof_indices: np.ndarray | None = None,
    oof_preds: np.ndarray | None = None,
    oof_probas: np.ndarray | None = None,
    experiment_dir: str | Path,
    log_path: str = "experiments.jsonl",
) -> dict:
    """Log experiment results to the experiment directory and JSONL index.

    OOF arrays are per-repeat stacks with a leading repeat axis — (R, n) for
    oof_preds, (R, n, C) for oof_probas; R=1 when CV is not repeated.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    run_dir = Path(experiment_dir)

    if oof_indices is not None:
        np.save(run_dir / "oof_indices.npy", oof_indices)
    if oof_preds is not None:
        np.save(run_dir / "oof_preds.npy", oof_preds)
    if oof_probas is not None:
        np.save(run_dir / "oof_probas.npy", oof_probas)

    record = {
        "timestamp": timestamp,
        "name": name,
        "status": status,
        "metrics": metrics,
        "params": params,
        "description": description,
        "dir": str(run_dir),
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2))

    with Path(log_path).open("a") as f:
        f.write(json.dumps(record) + "\n")

    print(f"  Saved to {run_dir}/")
    return record


def update_last_record(
    record: dict,
    *,
    log_path: str = "experiments.jsonl",
) -> None:
    """Replace the last JSONL line with the record and mirror it to result.json."""
    path = Path(log_path)
    lines = path.read_text().splitlines()
    lines[-1] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")

    run_dir = Path(record.get("dir", ""))
    if run_dir.exists():
        (run_dir / "result.json").write_text(json.dumps(record, indent=2))

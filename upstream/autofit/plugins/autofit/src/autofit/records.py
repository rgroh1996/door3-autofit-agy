"""Reading a session's records: `experiments.jsonl`, `_budget.json`, the direction.

One place for what the report, the leaderboard and the progress snapshot all
read, so they agree on what a session holds and which way its metric points.
It imports nothing heavy: the CLI and the sidebar's reads load it.
"""

from __future__ import annotations

import json
from pathlib import Path

LOWER_IS_BETTER = {"rmse", "mae", "log_loss"}
# What the fit built as the final model, in the experiments folder.
FINAL_MODEL_FILE = "final_model.json"
# An experiment's out-of-fold predictions: probabilities, or regression values.
OOF_FILES = ("oof_probas.npy", "oof_preds.npy")


def read_jsonl(path: str | Path) -> list[dict]:
    """The JSON lines of a file ([] if missing); unreadable lines are skipped."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line still being written
    return out


def read_json(path: str | Path) -> dict:
    """A JSON object from a file ({} if missing or unreadable)."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def read_records(session_dir: str | Path) -> list[dict]:
    """A session's experiment records, in the order they were logged."""
    return [
        r
        for r in read_jsonl(Path(session_dir) / "experiments.jsonl")
        if isinstance(r, dict)
    ]


def experiment_dir_name(
    session_dir: str | Path,
    ref: object,
    *,
    scored: bool = False,
    succeeded: bool = False,
) -> str:
    """The folder name of an experiment that ran, by number, name or folder name.

    Match a folder or number first, then the recorded name, then the folder
    suffix. Prefer a success when attempts share a name.
    `succeeded` requires a successful run. `scored` requires out-of-fold
    predictions for the ensemble.
    """
    session = Path(session_dir)
    text = str(ref).strip()
    if not text:
        raise ValueError("give an experiment number or name")
    records = {Path(r["dir"]).name: r for r in read_records(session) if r.get("dir")}
    identifiers = []
    named = []
    suffixes = []
    for name in sorted(p.name for p in session.iterdir() if p.is_dir()):
        number, _, rest = name.partition("_")
        if text == name or (
            text.isdecimal() and number.isdecimal() and int(text) == int(number)
        ):
            identifiers.append(name)
        elif text == records.get(name, {}).get("name"):
            named.append(name)
        elif text == rest:
            suffixes.append(name)
    matches = identifiers or named or suffixes
    ran = [m for m in matches if m in records]
    if not ran and matches:
        raise ValueError(
            f"experiment {text!r} never ran (skipped, or not run yet): only "
            "experiments with a result can be used"
        )
    if not ran:
        raise ValueError(f"no experiment {text!r} in this session")
    if scored:
        usable = [m for m in ran if any((session / m / f).exists() for f in OOF_FILES)]
        if not usable:
            raise ValueError(
                f"experiment {text!r} has no scored predictions to ensemble"
            )
        ran = usable
    else:
        successful = [m for m in ran if records[m].get("status") == "success"]
        if successful:
            ran = successful
    key = ran[-1]
    status = records[key].get("status")
    if succeeded and status != "success":
        raise ValueError(
            f"experiment {key} did not succeed ({status}): it has no model"
        )
    if len(ran) > 1 and (scored or status == "success"):
        raise ValueError(f"experiment {text!r} is ambiguous, use its folder name")
    return key


def read_budget(session_dir: str | Path) -> dict:
    """A session's `_budget.json`: metric, direction, budget ({} before setup ends)."""
    return read_json(Path(session_dir) / "_budget.json")


def greater_is_better(budget: dict, metric: str | None = None) -> bool:
    """Which way the session's metric points: the budget's flag, else the metric's."""
    if "greater_is_better" in budget:
        return bool(budget["greater_is_better"])
    return (budget.get("metric") or metric) not in LOWER_IS_BETTER


def better(a: float, b: float, greater: bool) -> bool:
    """Whether score `a` beats score `b` in the metric's direction."""
    return a > b if greater else a < b


def score_of(record: dict) -> float | None:
    """A record's cross-validated score; None for a failed run."""
    if record.get("status") != "success":
        return None
    score = (record.get("metrics") or {}).get("score")
    return float(score) if isinstance(score, (int, float)) else None


def change_text(
    score: float | None, baseline: float | None, greater_is_better: bool
) -> str:
    """A score against the baseline in the metric's units, then in percent.

    The difference keeps its own sign and the percent says which way is better,
    so a gain does not read larger than it is and an RMSE that drops does not
    read as a rise: 0.80 → 0.82 on ROC AUC is `+0.0200 (2.5% better)`, 10 → 9
    on RMSE `-1.00 (10.0% better)`. The difference has four decimals on scores
    under 10 and two above, more when that would round a change to zero. With a
    baseline of 0 there is no percent: `+0.5000 (better)`. Empty without both
    numbers.
    """
    if score is None or baseline is None:
        return ""
    raw = score - baseline
    decimals = 4 if abs(baseline) < 10 else 2
    while raw and round(raw, decimals) == 0 and decimals < 12:
        decimals += 1
    diff = round(raw, decimals)
    diff_text = f"±{0:.{decimals}f}" if diff == 0 else f"{diff:+,.{decimals}f}"
    change = change_pct(score, baseline, greater_is_better)
    if change is None:  # a baseline of 0
        if raw == 0:
            return diff_text
        way = "better" if better(score, baseline, greater_is_better) else "worse"
        return f"{diff_text} ({way})"
    pct_decimals = 2 if abs(change) < 1 else 1
    if change == 0:
        return f"{diff_text} (±{0:.{pct_decimals}f}%)"
    word = "better" if change > 0 else "worse"
    return f"{diff_text} ({abs(change):.{pct_decimals}f}% {word})"


def change_pct(
    score: float | None, baseline: float | None, greater_is_better: bool
) -> float | None:
    """A score against the baseline in percent of it, plus for better.

    Two decimals under 1%, one above, so a small gain on a large error
    (1103.53 → 1102.98 on MAE, 0.05%) does not read as no change. None without
    both numbers or with a baseline of 0.
    """
    if score is None or baseline is None or baseline == 0:
        return None
    change = (score - baseline) / abs(baseline) * 100
    change = change if greater_is_better else -change
    return round(change, 2) if abs(round(change, 2)) < 1 else round(change, 1)

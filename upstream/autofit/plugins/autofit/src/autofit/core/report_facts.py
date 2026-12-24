"""Every number the report shows, computed once into `report_facts.json`.

`build_facts` reads a session folder (its records, budget, scripts and saved
out-of-fold predictions) and returns a JSON-ready dict. The HTML report renders
it, and the language model that writes the report's text reads it: whatever
number appears in the report comes from here, formatted here.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from autofit import diffs
from autofit.core.metrics import display_name
from autofit.core.postprocess import describe, fitted_text
from autofit.records import (
    FINAL_MODEL_FILE,
    better,
    change_pct,
    change_text,
    greater_is_better,
    read_budget,
    read_json,
    read_records,
    score_of,
)

_logger = logging.getLogger(__name__)

FACTS_VERSION = 1
FACTS_FILE = "report_facts.json"
# Lines of one experiment's diff the report keeps; the rest is cut.
DIFF_LINES = 120
# Classes a confusion matrix shows; more and the report leaves it out.
MAX_CLASSES = 12
CALIBRATION_BINS = 10
DESCRIPTION_CHARS = 600


def fmt_score(value: float | None) -> str:
    """A score as the report writes it: 4 decimals, fewer for large values."""
    if value is None:
        return ""
    size = abs(value)
    if size < 10:
        return f"{value:.4f}"
    if size < 1000:
        return f"{value:.2f}"
    return f"{value:,.0f}"


def fmt_share(share: float) -> str:
    """A share of the ensemble or of rows, as a whole percent."""
    return f"{share:.0%}"


def fmt_count(n: int) -> str:
    """A count with thousands separators."""
    return f"{n:,}"


def _run_id(record: dict, i: int) -> str:
    return Path(record.get("dir") or "").name or record.get("name") or f"{i + 1:03d}"


def _bare_name(record: dict, run_id: str) -> str:
    """The experiment's name without its number (`004_bins` → `bins`)."""
    name = str(record.get("name") or run_id)
    return diffs.EXPERIMENT_DIR.sub("", name) if name == run_id else name


def _one_line(text: object, limit: int) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _final_ensemble(records: list[dict], excluded: set[str]) -> dict | None:
    """The latest ensemble without excluded members, as Autofit picks it.

    For a session without `final_model.json`.
    """
    for record in reversed(records):
        ensemble = record.get("ensemble") or {}
        weights = ensemble.get("weights")
        if weights and not excluded & set(weights):
            return ensemble
    return None


def experiment_diff(directory: Path, session: Path, ran: set[str]) -> dict | None:
    """The experiment's change against the script it started from, cut to fit."""
    work = session.parent
    run_id = directory.name
    script = directory / "train.py"
    if not diffs.inside(script, work):
        return None
    try:
        new = diffs.script_lines(script)
    except (OSError, UnicodeDecodeError):
        return None
    candidates = [
        (path, label)
        for path, label in diffs.earlier_scripts(
            session, diffs.experiment_number(run_id), ran
        )
        if diffs.inside(path, work)
    ]
    found = diffs.base_hunks(new, candidates, run_id, diffs.based_on(script))
    if found is None:
        return None
    against, hunks = found
    lines = [line for hunk in hunks for line in hunk]
    return {
        "against": against,
        "lines": lines[:DIFF_LINES],
        "more": len(lines) > DIFF_LINES,
        "added": sum(1 for line in lines if line.startswith("+")),
        "removed": sum(1 for line in lines if line.startswith("-")),
    }


def _metric_source(budget: dict, session: Path) -> str | None:
    """The source of the session's metric file, as it scored the experiments.

    None for a built-in or pickled metric, and for a file changed since the start.
    """
    name = budget.get("metric_file")
    if not name or not name.endswith(".py"):
        return None
    try:
        data = (session.parent / name).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != budget.get("metric_sha256"):
        return None
    return data.decode("utf-8")


def _baseline_script(records: list[dict], session: Path) -> str | None:
    """The baseline's script, which every diff goes back to."""
    for record in records[:1]:
        script = Path(record.get("dir") or "") / "train.py"
        for path in (script, session.parent / "train.py"):
            if not diffs.inside(path, session.parent):
                continue
            try:
                return "".join(diffs.script_lines(path)).rstrip()
            except (OSError, UnicodeDecodeError):
                continue
    return None


def _minutes(records: list[dict]) -> int | None:
    stamps = []
    for record in records:
        try:
            stamps.append(datetime.fromisoformat(str(record.get("timestamp"))))
        except ValueError:
            continue
    if len(stamps) < 2:
        return None
    return max(1, round((max(stamps) - min(stamps)).total_seconds() / 60))


def _target(work: Path) -> np.ndarray | None:
    """The training target as the experiments saw it (`target` in `train.csv`).

    For a report built without the fit at hand: the fit passes its `y`. Only the
    `target` column is kept, with pandas' default parsing; the whole file is
    still read once.
    """
    import pandas as pd

    path = work / "train.csv"
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path, usecols=["target"], float_precision="round_trip")
    except ValueError:  # no `target` column: several targets
        return None
    return frame["target"].to_numpy()


def _calibration(p: np.ndarray, hit: np.ndarray) -> list[dict]:
    """Predicted chance against how often it happened, in tenths of the range."""
    edges = np.linspace(0.0, 1.0, CALIBRATION_BINS + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, CALIBRATION_BINS - 1)
    out = []
    for b in range(CALIBRATION_BINS):
        mask = which == b
        n = int(mask.sum())
        if n:
            out.append(
                {
                    "lo": float(edges[b]),
                    "hi": float(edges[b + 1]),
                    "predicted": float(p[mask].mean()),
                    "observed": float(hit[mask].mean()),
                    "rows": n,
                }
            )
    return out


def _regression_bins(pred: np.ndarray, y: np.ndarray) -> list[dict]:
    """Predicted against actual: rows in ten equal groups by prediction."""
    order = np.argsort(pred, kind="stable")
    out = []
    for chunk in np.array_split(order, min(CALIBRATION_BINS, len(order))):
        if len(chunk):
            out.append(
                {
                    "predicted": float(pred[chunk].mean()),
                    "actual": float(y[chunk].mean()),
                    "rows": int(len(chunk)),
                }
            )
    return out


def _columns(work: Path) -> int | None:
    """The table's feature columns, from `train.csv`'s header."""
    try:
        header = (work / "train.csv").open(encoding="utf-8").readline()
    except OSError:
        return None
    import csv

    names = next(csv.reader([header]), [])
    return len([n for n in names if n != "target"]) or None


def _final_predictions(
    session: Path, shares: dict[str, float], task: str | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """The final model's out-of-fold predictions: its members', averaged by share.

    Each member's saved stack (one array per CV repeat) is averaged over repeats
    first, as the final model predicts one value per row. None when a member's
    arrays are missing or the members cover different rows.
    """
    suffix = "preds" if task == "regression" else "probas"
    rows: np.ndarray | None = None
    total: np.ndarray | None = None
    for name, share in shares.items():
        run = session / name
        stack_path, index_path = run / f"oof_{suffix}.npy", run / "oof_indices.npy"
        if not (diffs.inside(stack_path, session) and stack_path.exists()):
            return None
        if not index_path.exists():
            return None
        index = np.load(index_path)
        if rows is None:
            rows = index
        elif not np.array_equal(rows, index):
            return None
        part = share * np.asarray(np.load(stack_path), dtype=float).mean(axis=0)
        total = part if total is None else total + part
    if rows is None or total is None:
        return None
    return rows, total


def _diagnostics(
    session: Path,
    task: str | None,
    shares: dict[str, float],
    source: str,
    y_all: np.ndarray | None,
) -> dict | None:
    """How the final model's out-of-fold predictions look.

    From the final model's own members (`_final_predictions`). `source` is
    `ensemble` or `experiment`. Classification: a calibration table and a
    confusion matrix (counts at the most likely class); regression: predicted
    against actual in ten groups and the size of the errors.
    """
    if y_all is None:
        return None
    found = _final_predictions(session, shares, task)
    if found is None:
        return None
    idx, predictions = found
    y = y_all[idx]
    if task == "regression":
        pred = predictions.reshape(-1)
        if len(pred) != len(y):
            return None
        y = np.asarray(y, dtype=float)
        error = np.abs(pred - y)
        return {
            "kind": "regression",
            "source": source,
            "rows": int(len(y)),
            "bins": _regression_bins(pred, y),
            "median_abs_error": float(np.median(error)),
            "p90_abs_error": float(np.quantile(error, 0.9)),
        }

    probas = predictions
    classes = np.unique(y_all)
    if probas.ndim != 2 or probas.shape != (len(y), len(classes)):
        return None
    predicted = classes[np.argmax(probas, axis=1)]
    labels = [str(c) for c in classes]
    if len(classes) == 2:
        positive = classes[1]
        hit = y == positive
        flagged = predicted == positive
        tp, fn = int((hit & flagged).sum()), int((hit & ~flagged).sum())
        fp, tn = int((~hit & flagged).sum()), int((~hit & ~flagged).sum())
        return {
            "kind": "binary",
            "source": source,
            "rows": int(len(y)),
            "positive": labels[1],
            "negative": labels[0],
            "calibration": _calibration(probas[:, 1], hit.astype(float)),
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            # Of the rows that are positive, the share predicted so; of the rows
            # predicted positive, the share that are.
            "caught_text": fmt_share(tp / (tp + fn)) if tp + fn else "n/a",
            "right_text": fmt_share(tp / (tp + fp)) if tp + fp else "n/a",
        }
    if len(classes) > MAX_CLASSES:
        return None
    matrix = [
        [int(((y == t) & (predicted == p)).sum()) for p in classes] for t in classes
    ]
    correct = int((predicted == y).sum())
    return {
        "kind": "multiclass",
        "source": source,
        "rows": int(len(y)),
        "labels": labels,
        "matrix": matrix,
        "correct": correct,
        "correct_text": fmt_share(correct / len(y)) if len(y) else "n/a",
    }


def build_facts(
    session_dir: str | Path,
    *,
    task: str | None = None,
    labels: dict | None = None,
    use_ensemble: bool = True,
    y: np.ndarray | None = None,
    now: datetime | None = None,
) -> dict:
    """The report's facts from a session folder: JSON-ready, numbers formatted.

    `labels` names what the session folder does not know: `title`, `data` (the
    table's file name), `target` (its column), `session_id`, `model` (the saved
    model's path) and `context` (the user's own words about the task). `y` is
    the training target in `train.csv`'s row order (read from it when absent).
    The final model is the one `final_model.json` names (written when the fit
    retrains it); without that file it is picked as Autofit picks it.
    """
    from autofit.steering import ensemble_control, single_model

    session = Path(session_dir)
    records = read_records(session)
    budget = read_budget(session)
    cv = read_json(session / "_cv_config.json")
    metric_id = str(budget.get("metric") or "score")
    greater = greater_is_better(budget, metric_id)
    labels = {k: v for k, v in (labels or {}).items() if v}
    # The user's words, as given: not `context.md`, which the agent can write.
    context = str(labels.pop("context", "") or "").strip()

    scored = [(i, s) for i, r in enumerate(records) if (s := score_of(r)) is not None]
    baseline_i, baseline = scored[0] if scored else (None, None)

    excluded = ensemble_control(session)[1] if session.exists() else set()
    chosen = read_json(session / FINAL_MODEL_FILE)
    if chosen:
        ensemble = (
            {"weights": chosen["weights"], "score": chosen.get("score")}
            if chosen.get("weights")
            else None
        )
    else:
        ensemble = (
            _final_ensemble(records, excluded)
            if use_ensemble and not single_model(session)
            else None
        )
    weights = (ensemble or {}).get("weights") or {}
    total_weight = sum(weights.values()) or 1.0
    shares = {name: w / total_weight for name, w in weights.items()}

    ran = {Path(r["dir"]).name for r in records if r.get("dir")}
    experiments: list[dict] = []
    top: float | None = None
    for i, record in enumerate(records):
        run_id = _run_id(record, i)
        score = score_of(record)
        new_best = False
        if score is not None:
            new_best = top is not None and better(score, top, greater)
            if top is None or better(score, top, greater):
                top = score
        change = change_pct(score, baseline, greater) if i != baseline_i else None
        share = shares.get(run_id)
        number = diffs.experiment_number(run_id)
        experiments.append(
            {
                "number": number if number >= 0 else i + 1,
                "id": run_id,
                "name": _bare_name(record, run_id),
                "status": "success" if score is not None else "failed",
                "baseline": i == baseline_i,
                "score": score,
                "score_text": fmt_score(score) if score is not None else "failed",
                "change": change,
                "change_text": "baseline"
                if i == baseline_i
                else change_text(score, baseline, greater),
                "beats_baseline": None
                if score is None or i == baseline_i or baseline is None
                else better(score, baseline, greater),
                "new_best": new_best,
                "description": _one_line(record.get("description"), DESCRIPTION_CHARS),
                "error": _one_line((record.get("metrics") or {}).get("error"), 300)
                if score is None
                else "",
                "share": share,
                "share_text": fmt_share(share) if share is not None else "",
                "diff": experiment_diff(Path(record["dir"]), session, ran)
                if i and record.get("dir")
                else None,
            }
        )

    def ref(exp: dict | None) -> dict | None:
        if exp is None:
            return None
        keys = (
            "id",
            "number",
            "name",
            "score",
            "score_text",
            "change",
            "change_text",
            "description",
        )
        return {k: exp[k] for k in keys}

    by_id = {e["id"]: e for e in experiments}
    baseline_exp = experiments[baseline_i] if baseline_i is not None else None
    best_exp = None
    for exp in experiments:
        if exp["score"] is not None and (
            best_exp is None or better(exp["score"], best_exp["score"], greater)
        ):
            best_exp = exp

    members = [
        {
            **ref(by_id[name]),
            "share": share,
            "share_text": fmt_share(share),
        }
        for name, share in sorted(shares.items(), key=lambda kv: -kv[1])
        if name in by_id
    ]
    if ensemble is not None and ensemble.get("score") is not None:
        final_score = float(ensemble["score"])
        final = {
            "kind": "ensemble",
            "score": final_score,
            "score_text": fmt_score(final_score),
            "change": change_pct(final_score, baseline, greater),
            "change_text": change_text(final_score, baseline, greater),
            "members": members,
        }
    else:
        # The single experiment the final model retrains: the one Autofit named,
        # else the best one the user did not exclude.
        allowed = [e for e in experiments if e["score"] is not None]
        allowed = [e for e in allowed if e["id"] not in excluded] or allowed
        single = by_id.get(str(chosen.get("best"))) if chosen.get("best") else None
        if single is None:
            for exp in allowed:
                if single is None or better(exp["score"], single["score"], greater):
                    single = exp
        final = (
            {
                "kind": "experiment",
                **{
                    k: single[k]
                    for k in ("score", "score_text", "change", "change_text")
                },
                "members": [{**ref(single), "share": 1.0, "share_text": "100%"}],
            }
            if single is not None
            else None
        )

    others = [e for e in experiments if e["score"] is not None and not e["baseline"]]
    n_better = sum(1 for e in others if e["beats_baseline"])
    diagnostics = None
    rows = None
    try:
        y_all = np.asarray(y) if y is not None else _target(session.parent)
        rows = None if y_all is None else int(len(y_all))
        if final is not None:
            source = "ensemble" if final["kind"] == "ensemble" else "experiment"
            final_shares = {m["id"]: m["share"] for m in final["members"]}
            diagnostics = _diagnostics(session, task, final_shares, source, y_all)
    except Exception as e:  # a missing or odd file must not cost the report
        _logger.warning("Report diagnostics skipped: %s", e)

    return {
        "version": FACTS_VERSION,
        "generated": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M UTC"),
        "labels": labels,
        "task": task,
        "metric": {
            "id": metric_id,
            "name": display_name(metric_id),
            "greater_is_better": greater,
            "direction": "higher is better" if greater else "lower is better",
            # What a metric file says it measures; None for a built-in metric.
            "description": budget.get("metric_description"),
            # The step fit on out-of-fold predictions before every score, if any.
            "postprocess": describe(
                budget.get("postprocess"), bool(budget.get("metric_postprocess"))
            ),
            # The final model's fitted step, in words (a built-in step only).
            "postprocess_fitted": fitted_text(
                ((chosen or {}).get("postprocess") or {}).get("name"),
                ((chosen or {}).get("postprocess") or {}).get("state"),
            ),
        },
        "cv": {
            "n_splits": cv.get("n_splits"),
            "n_repeats": cv.get("n_repeats"),
            "single_fold": bool(cv.get("single_fold")),
        },
        "context": context,
        "rows": rows,
        "columns": _columns(session.parent),
        "budget": budget.get("max_iterations"),
        "minutes": _minutes(records),
        "counts": {
            "experiments": len(experiments),
            "better": n_better,
            "not_better": len(others) - n_better,
            "failed": sum(1 for e in experiments if e["score"] is None),
        },
        "baseline": ref(baseline_exp),
        "best": ref(best_exp),
        "final": final,
        "experiments": experiments,
        "baseline_script": _baseline_script(records, session),
        "metric_source": _metric_source(budget, session),
        "diagnostics": diagnostics,
        "text": None,
    }

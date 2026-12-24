"""The state of a session, derived from its files: what every view renders.

`build_progress` reads the Autofit session directory (`experiments.jsonl`,
`_budget.json`) plus what only the host knows (phase, LLM usage) and returns an
`AutofitProgress`. Every number a view shows is computed here; the views only
render the snapshot.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from autofit.diffs import EXPERIMENT_DIR as _EXPERIMENT_DIR
from autofit.records import better as _better
from autofit.records import greater_is_better as greater_is_better_of
from autofit.records import read_budget, read_jsonl

_SETUP_NAME = re.compile(r"^(baseline|portfolio_\w+)$")


@dataclass
class UsageInfo:
    """What the agent's LLM has cost so far, over every round."""

    llm_cost_usd: float = 0.0
    llm_tokens: int = 0

    def to_dict(self) -> dict:
        """JSON-ready form for the host protocol."""
        return asdict(self)


@dataclass
class ExperimentRow:
    """One logged experiment as the views show it."""

    number: int
    name: str
    description: str
    status: str  # "success" | "error"
    score: float | None = None
    ensemble_score: float | None = None
    # The scores before the session's post-processing step; None without one.
    score_raw: float | None = None
    ensemble_score_raw: float | None = None
    new_best: bool = False
    # Scored better than the baseline (the first successful run); None without
    # a score or for the baseline itself.
    beats_baseline: bool | None = None
    setup: bool = False
    error: str | None = None
    runtime_s: float | None = None
    logged: float | None = None  # when it was logged, in epoch seconds
    dir: str | None = None
    ensemble_weight: float | None = None  # its share of the latest ensemble

    def to_dict(self) -> dict:
        """JSON-ready form for the host protocol."""
        return dict(self.__dict__)


@dataclass
class AutofitProgress:
    """Snapshot of a session: experiments, best, ensemble, budget, usage."""

    session_id: str
    phase: str
    metric: str | None = None
    greater_is_better: bool = True
    max_iterations: int | None = None
    experiments: list[ExperimentRow] = field(default_factory=list)
    best: ExperimentRow | None = None
    baseline_score: float | None = None
    ensemble_score: float | None = None
    ensemble_score_raw: float | None = None  # before the post-processing step
    usage: UsageInfo = field(default_factory=UsageInfo)
    model: str | None = None
    session_dir: str | None = None

    @property
    def n_done(self) -> int:
        """Experiments logged so far (setup runs included)."""
        return len(self.experiments)

    def to_dict(self) -> dict:
        """JSON-ready form for the host protocol."""
        out = {k: v for k, v in self.__dict__.items()}
        out["experiments"] = [e.to_dict() for e in self.experiments]
        out["best"] = self.best.to_dict() if self.best else None
        out["usage"] = self.usage.to_dict()
        out["n_done"] = self.n_done
        return out


def logged_at(record: dict) -> float | None:
    """When an experiment was logged; None when the record does not say."""
    try:
        return datetime.fromisoformat(str(record.get("timestamp"))).timestamp()
    except ValueError:
        return None


def pace(
    experiments: list[ExperimentRow], *, since: float, left: int | None
) -> dict | None:
    """How long the agent's experiments of this round take.

    The median time between the agent's experiments logged since `since`,
    counted from the round's start or its last setup run: the agent's writing,
    the scoring, and a wait for the user's decision. Unlike a mean, one pause
    at a usage limit, which can last hours, does not set it. `seconds_left` is
    that times `left` experiments. None before the first one.
    """
    current = [
        e.logged
        for e in experiments
        if not e.setup and e.logged is not None and e.logged >= since
    ]
    setup = [e.logged for e in experiments if e.setup and e.logged is not None]
    start = max([since, *setup])
    if not current or start <= 0:
        return None
    times = [start, *current]
    per = statistics.median([b - a for a, b in zip(times, times[1:])])
    return {
        "experiments": len(current),
        "seconds_each": round(per),
        "seconds_left": None if left is None else round(per * left),
    }


def find_session_dir(work_dir: Path) -> Path | None:
    """The Autofit session inside a working dir: the most recently written one."""
    candidates = [d for d in work_dir.glob("experiments*") if d.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.stat().st_mtime)


def build_progress(
    work_dir: Path | None,
    *,
    session_id: str,
    phase: str,
    metric: str | None = None,
    greater_is_better: bool | None = None,
    llm_cost_usd: float = 0.0,
    llm_tokens: int = 0,
    model: str | None = None,
) -> AutofitProgress:
    """Snapshot a session from its files plus the host's phase and LLM spend."""
    session = find_session_dir(work_dir) if work_dir is not None else None
    budget = read_budget(session) if session else {}
    records = read_jsonl(session / "experiments.jsonl") if session else []

    metric = budget.get("metric", metric)
    if "greater_is_better" not in budget and greater_is_better is not None:
        gib = greater_is_better
    else:
        gib = greater_is_better_of(budget, metric)

    rows: list[ExperimentRow] = []
    best: ExperimentRow | None = None
    in_setup = True

    for i, rec in enumerate(records, start=1):
        metrics = rec.get("metrics") or {}
        exp_dir = Path(rec.get("dir") or "")
        match = _EXPERIMENT_DIR.match(exp_dir.name)
        name = str(rec.get("name") or f"experiment_{i}")
        # A run that failed before logging is recorded under its dir name.
        bare = _EXPERIMENT_DIR.sub("", name) if match and name == exp_dir.name else ""
        row = ExperimentRow(
            number=int(match.group(1)) if match else i,
            name=bare or name,
            description=rec.get("description", ""),
            status=rec.get("status", "error"),
            runtime_s=metrics.get("runtime_s"),
            logged=logged_at(rec),
            dir=rec.get("dir"),
        )
        # Setup records (the baseline, the portfolio probes) come first, under
        # names Autofit gives them; until _budget.json is written at the end of
        # setup, everything logged so far is setup.
        in_setup = in_setup and (not budget or _SETUP_NAME.match(name) is not None)
        row.setup = in_setup
        if row.status != "success":
            row.error = metrics.get("error")
            rows.append(row)
            continue

        row.score = metrics.get("score")
        row.ensemble_score = metrics.get("score_ensemble")
        row.score_raw = metrics.get("score_raw")
        row.ensemble_score_raw = metrics.get("score_ensemble_raw")
        if row.score is not None and (
            best is None or best.score is None or _better(row.score, best.score, gib)
        ):
            row.new_best = best is not None
            best = row
        rows.append(row)

    baseline = next((r for r in rows if r.status == "success"), None)
    if baseline is not None and baseline.score is not None:
        for r in rows:
            if r is not baseline and r.score is not None:
                r.beats_baseline = _better(r.score, baseline.score, gib)
    # The latest ensemble, unless the latest one failed: an older one is not it.
    latest, weights = None, {}
    for row, rec in zip(reversed(rows), reversed(records)):
        if (rec.get("metrics") or {}).get("ensemble_error"):
            break
        if latest is None and row.ensemble_score is not None:
            latest = row
        if not weights and (rec.get("ensemble") or {}).get("weights"):
            weights = rec["ensemble"]["weights"]
        if latest is not None and weights:
            break
    ensemble = latest.ensemble_score if latest else None
    # The greedy ensemble's weights are picks per member; predict divides by their
    # sum, so each member's share is its weight over the total.
    total = sum(weights.values())
    for row in rows:
        weight = weights.get(Path(row.dir or "").name)
        row.ensemble_weight = weight / total if weight is not None and total else None

    return AutofitProgress(
        session_id=session_id,
        phase=phase,
        metric=metric,
        greater_is_better=gib,
        max_iterations=budget.get("max_iterations"),
        experiments=rows,
        best=best,
        baseline_score=baseline.score if baseline else None,
        ensemble_score=ensemble,
        ensemble_score_raw=latest.ensemble_score_raw if latest else None,
        usage=UsageInfo(llm_cost_usd=llm_cost_usd, llm_tokens=llm_tokens),
        model=model,
        session_dir=str(session) if session else None,
    )

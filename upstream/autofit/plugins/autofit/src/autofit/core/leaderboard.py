"""Render the experiment leaderboard from a session's `experiments.jsonl`."""

from __future__ import annotations

import sys
from pathlib import Path

from autofit.records import greater_is_better, read_budget, read_records


def _direction(experiments_dir: Path, lower_is_better: bool | None) -> bool:
    """Whether lower is better: the caller's word, else the session budget's."""
    if lower_is_better is not None:
        return lower_is_better
    return not greater_is_better(read_budget(experiments_dir))


def format_leaderboard(
    experiments_dir: str | Path, *, lower_is_better: bool | None = None
) -> str:
    """Return a markdown leaderboard sorted best-first, with the best row flagged."""
    exp_dir = Path(experiments_dir)
    records = read_records(exp_dir)
    if not records:
        return "No experiments logged yet."

    lower = _direction(exp_dir, lower_is_better)
    rows = []
    for r in records:
        metrics = r.get("metrics", {})
        rows.append(
            {
                "name": r.get("name", "?"),
                "status": r.get("status", "?"),
                "score": metrics.get("score"),
                "ensemble": metrics.get("score_ensemble"),
                "raw": metrics.get("score_raw"),
                "note": metrics.get("error", r.get("description", "")),
            }
        )

    scored = [r for r in rows if r["status"] == "success" and r["score"] is not None]
    failed = [r for r in rows if r not in scored]
    scored.sort(key=lambda r: r["score"], reverse=not lower)

    best_score = scored[0]["score"] if scored else None
    # With a post-processing step, also the score before it.
    raw = any(r["raw"] is not None for r in scored)
    lines = [
        f"# Leaderboard ({len(scored)} successful, {len(failed)} failed)",
        f"Direction: {'lower is better' if lower else 'higher is better'}",
        "",
        "| rank | experiment | score |"
        + (" before the step |" if raw else "")
        + " ensemble | |",
        "|---|---|---|" + ("---|" if raw else "") + "---|---|",
    ]
    for i, r in enumerate(scored, 1):
        ens = f"{r['ensemble']:.5f}" if r["ensemble"] is not None else "-"
        before = ""
        if raw:
            before = f" {r['raw']:.5f} |" if r["raw"] is not None else " - |"
        flag = " ⭐ best" if r["score"] == best_score else ""
        lines.append(
            f"| {i} | {r['name']} | {r['score']:.5f} |{before} {ens} |{flag} |"
        )
    for r in failed:
        note = str(r["note"]).splitlines()[0][:60] if r["note"] else r["status"]
        gap = " - |" if raw else ""
        lines.append(f"| - | {r['name']} | {r['status']} |{gap} - | {note} |")
    return "\n".join(lines) + "\n"


def write_leaderboard(
    experiments_dir: str | Path, *, lower_is_better: bool | None = None
) -> Path:
    """Write `leaderboard.md` into the session directory and return its path."""
    exp_dir = Path(experiments_dir)
    path = exp_dir / "leaderboard.md"
    path.write_text(format_leaderboard(exp_dir, lower_is_better=lower_is_better))
    return path


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    print(format_leaderboard(target))

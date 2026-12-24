"""What an experiment's `train.py` changes against the script it started from.

The approval card, `autofit diff` and the report all show the same diff: against
the script the experiment names as its start (`based_on=` in its `evaluate()`
call), else against the earlier script most like it. Either way an experiment
that builds on 008 is compared with 008, not with whatever ran just before it.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from autofit import steering

# `evaluate()` arguments every experiment sets anew; they show as no change.
OWN_LINE = re.compile(
    r"^\s*(experiment_dir|experiments_dir|log_path|experiment_name|description"
    r"|based_on)\s*="
)
EXPERIMENT_DIR = re.compile(r"^(\d+)_")


def experiment_number(name: str) -> int:
    """The number an experiment folder starts with (`004_bins` → 4); -1 for none."""
    match = EXPERIMENT_DIR.match(name)
    return int(match.group(1)) if match else -1


def inside(path: Path, root: Path) -> bool:
    """Whether `path` lies under `root`, reached without a symlink.

    Paths in `experiments.jsonl` are written by code the agent controls: a view
    reads a script or an array only from inside the session's own folder.
    """
    try:
        return (
            not path.is_symlink()
            and not path.parent.is_symlink()
            and path.resolve().is_relative_to(root.resolve())
        )
    except OSError:
        return False


def script_lines(path: Path) -> list[str]:
    """A script's lines without the ones every experiment sets anew."""
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
        if not OWN_LINE.match(line)
    ]


def based_on(path: Path) -> str | None:
    """The script's `based_on=`: the experiment folder it started from or `baseline`."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return steering.evaluate_strings(text, ("based_on",))["based_on"]


def earlier_scripts(
    experiments: Path, number: int, ran: set[str]
) -> list[tuple[Path, str]]:
    """The scripts an experiment can be compared with, labeled as the views say them.

    The baseline template (`train.py` next to the session folder) and every
    experiment in `ran` numbered below `number`, oldest first.
    """
    return [(experiments.parent / "train.py", "baseline")] + [
        (experiments / name / "train.py", name)
        for name in sorted(ran)
        if -1 < experiment_number(name) < number
    ]


def base_hunks(
    new: list[str],
    candidates: list[tuple[Path, str]],
    name: str,
    base: str | None,
    *,
    context: int = 1,
) -> tuple[str, list[list[str]]] | None:
    """The label of the script `new` is compared with and the diff's hunks against it.

    That script is the candidate labeled `base` if it can be read, else the one
    `new` differs from least, the oldest on a tie: two experiments built on one
    script differ from it by as much as from each other. Each hunk is a list of
    lines starting with its `@@` header. A candidate that cannot be read is
    passed over; None when none can be.
    """
    named = [c for c in candidates if c[1] == base]
    found = _closest(new, named) or _closest(new, candidates)
    if found is None:
        return None
    label, old = found
    hunks: list[list[str]] = []
    for line in difflib.unified_diff(old, new, label, name, n=context):
        if line.startswith("@@"):
            hunks.append([])
        if hunks:
            hunks[-1].append(line.rstrip("\n"))
    return label, hunks


def _closest(
    new: list[str], candidates: list[tuple[Path, str]]
) -> tuple[str, list[str]] | None:
    """The readable candidate `new` differs from least, the oldest on a tie."""
    closest: tuple[float, str, list[str]] | None = None
    for candidate, label in candidates:
        try:
            old = script_lines(candidate)
        except (OSError, UnicodeDecodeError):
            continue
        ratio = difflib.SequenceMatcher(None, old, new).ratio()
        if closest is None or ratio > closest[0]:
            closest = (ratio, label, old)
    return None if closest is None else (closest[1], closest[2])

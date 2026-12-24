"""Utilities for creating and naming experiment session directories."""

from __future__ import annotations

import re
import secrets
from pathlib import Path


def new_session(prefix: str = "experiments") -> str:
    """Create a new session directory with a random suffix.

    Returns the path string (e.g. 'experiments_a3f1b2').
    """
    suffix = secrets.token_hex(3)
    session_dir = f"{prefix}_{suffix}"
    Path(session_dir).mkdir(exist_ok=True)
    print(f"Session: {session_dir}/")
    return session_dir


def _next_experiment_number(experiments_dir: Path) -> int:
    """Find the next experiment number by scanning existing directories."""
    existing = [
        int(d.name.split("_")[0])
        for d in experiments_dir.iterdir()
        if d.is_dir() and d.name.split("_")[0].isdigit()
    ]
    return max(existing, default=0) + 1


def new_experiment(
    name: str,
    *,
    template: str = "train.py",
    experiments_dir: str,
) -> Path:
    """Create a new experiment directory with a copy of the template train.py.

    Injects experiment_dir, experiments_dir, and log_path into the evaluate() call.

    Returns the path to the new train.py (e.g. experiments_a3f1b2/001_my-exp/train.py).
    """
    exp_dir = Path(experiments_dir)
    exp_dir.mkdir(exist_ok=True)

    # Resolve the template independent of the current working directory: a bare
    # "train.py" lives in the working dir, i.e. the session dir's parent.
    # Validate it *before* creating the run dir so a missing template doesn't
    # leave a dangling empty experiment directory behind.
    template_path = Path(template)
    if not template_path.exists():
        template_path = exp_dir.parent / template
    if not template_path.exists():
        raise FileNotFoundError(
            f"Template '{template}' not found (looked in the working directory "
            f"and {exp_dir.parent})"
        )

    content = template_path.read_text()

    num = _next_experiment_number(exp_dir)
    run_dir = exp_dir / f"{num:03d}_{name}"
    run_dir.mkdir()

    # Add Path import if not present
    if "from pathlib import Path" not in content:
        lines = content.split("\n")
        insert_idx = 0
        if lines[0].startswith('"""') or lines[0].startswith("'''"):
            quote = lines[0][:3]
            for i, line in enumerate(lines):
                if i > 0 and quote in line:
                    insert_idx = i + 1
                    break
            else:
                insert_idx = 0
        content = "\n".join(
            lines[:insert_idx] + ["from pathlib import Path", ""] + lines[insert_idx:]
        )

    # Inject paths into evaluate() call if not present
    if "experiment_dir" not in content:
        inject = (
            "    experiment_dir=Path(__file__).parent,\n"
            "    experiments_dir=str(Path(__file__).parent.parent),\n"
            '    log_path=str(Path(__file__).parent.parent / "experiments.jsonl"),\n'
        )
        content = re.sub(
            r"(evaluate\(\s*\n(?:.*\n)*?)(^\))",
            rf"\g<1>{inject})",
            content,
            count=1,
            flags=re.MULTILINE,
        )

    dest = run_dir / "train.py"
    dest.write_text(content)

    print(f"Created {dest}")
    return dest

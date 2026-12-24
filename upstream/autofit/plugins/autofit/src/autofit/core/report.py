"""The session report: its facts, then one self-contained HTML page.

`save_report` computes the facts (`report_facts.build_facts`), has a language
model write the text (`report_text.write_text`, checked, with a template
fallback), and writes `report.html` and `report_facts.json` into the session
folder, and the page to `output_path` too. The facts file is the report in a
form a program (or Claude) reads: every number on the page is in it.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from autofit.core.report_facts import FACTS_FILE, build_facts
from autofit.core.report_html import render_html
from autofit.core.report_text import DEADLINE_S, Complete, write_text

_logger = logging.getLogger(__name__)
# A round's report and the text written into the round before it can race in one
# host: the check that a report is unchanged and its rewrite happen under this.
_WRITE_LOCK = threading.Lock()


def _write(path: Path, content: str) -> None:
    """Write a file whole: a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _write_all(session: Path, output_path: str | Path | None, facts: dict) -> Path:
    """The facts and the page in the session folder, and the page at `output_path`."""
    page = render_html(facts)
    _write(session / FACTS_FILE, json.dumps(facts, indent=1, default=str))
    _write(session / "report.html", page)
    target = session / "report.html"
    if output_path is not None:
        target = Path(output_path).with_suffix(".html")
        _write(target, page)
    return target


def save_report(
    session_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    task: str | None = None,
    labels: dict | None = None,
    use_ensemble: bool = True,
    y: object = None,
    text_model: str | None = None,
    complete: Complete | None = None,
) -> Path:
    """Write the report; return the page's path (`output_path`, else the session's).

    The session folder gets `report.html` and `report_facts.json`; `output_path`
    gets the page as well (with an `.html` suffix). With `text_model` the model
    writes the text before anything is written; the fit writes the template page
    first instead and calls `add_text` after (see `Autofit.fit`).
    """
    session = Path(session_dir)
    facts = build_facts(
        session, task=task, labels=labels, use_ensemble=use_ensemble, y=y
    )
    facts["text"] = write_text(facts, model=text_model, complete=complete)
    with _WRITE_LOCK:
        target = _write_all(session, output_path, facts)
    _logger.info("Report saved → %s", target)
    return target


def add_text(
    session_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    model: str,
    complete: Complete | None = None,
    deadline_s: float = DEADLINE_S,
) -> dict | None:
    """Have the model write the text of a report already saved; return that text.

    The page is rewritten only when the model's text passes the check; else the
    template stays, with the reason in its note. A report that changed meanwhile
    (a new round wrote its own) is left alone. None without a saved report.
    """
    session = Path(session_dir)
    path = session / FACTS_FILE
    try:
        stamp = path.stat().st_mtime_ns
        facts = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text = write_text(facts, model=model, complete=complete, deadline_s=deadline_s)
    if text["source"] == "llm":
        facts["text"] = text
    else:
        facts["text"] = {
            **(facts.get("text") or {}),
            "note": text.get("note"),
            "cost_usd": text.get("cost_usd"),
        }
    with _WRITE_LOCK:
        try:
            if path.stat().st_mtime_ns != stamp:
                return text
        except OSError:
            return text
        _write_all(session, output_path, facts)
    return text

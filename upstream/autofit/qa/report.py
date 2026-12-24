"""Checks a scenario's `result.json` against its spec, and writes a run's report.

    uv run python qa/report.py --check <scenario folder>   # exits 1 on problems
    uv run python qa/report.py <run folder>                # writes <run>/report.md
    uv run python qa/report.py <run folder> --against <earlier run folder>

The report takes the checks from each scenario's own copy of its spec
(`<scenario>/scenario.md`), not from what the result lists: a check the result
leaves out shows as `not recorded`. Each check and recorded value is compared
with the latest earlier run of the same scenario under the same `runs/` folder,
or with `--against`, next to any setup difference that may explain a change
(commit, Claude Code, driver, permissions, layout, a changed spec).

A run shared for comparison needs only `run.json`, `*/scenario.md` and
`*/result.json`.

A scenario's `result.json`, written by whoever drove it:

    {"scenario": "smoke", "pane": "220x60",
     "started": "2026-11-24T10:02:11Z", "ended": "2026-11-24T10:16:40Z",
     "sessions": ["9b834c"],
     "llm_cost_usd": 0.35,
     "checks": [{"id": "smoke.start-gate", "result": "pass",
                 "evidence": "sessions --json: []"}],
     "findings": [{"text": "a permission prompt for curl",
                   "evidence": "screens/1-permission.txt"}],
     "record": {"smoke.holdout-autofit": 0.9018}}

- `checks`: one entry per Expect ID of the spec, `result` one of pass, fail,
  unclear, skipped, with evidence (a quote, a JSON value, a screen file).
- `llm_cost_usd`: one number, Autofit's agent cost summed over the scenario's
  sessions (`status --json`); per-session costs go in `record`.
- `record`: the spec's Record IDs and their values.
- `findings`: anything wrong outside the checks.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RESULTS = ("pass", "fail", "unclear", "skipped")
SPEC_ID = re.compile(r"^- \*\*`([a-z0-9.-]+)`\*\*")
# The run.json fields that change what a result means when they differ.
CONTEXT = (
    "commit",
    "dirty",
    "claude_code",
    "driver",
    "permissions",
    "os",
    "layout",
    "columns",
    "rows",
)


def load(path: Path) -> dict | None:
    """A JSON file, or None when it is missing or broken."""
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def spec_ids(spec: str) -> dict[str, list[str]]:
    """The IDs a scenario spec defines, under `expect` and `record`."""
    ids: dict[str, list[str]] = {"expect": [], "record": []}
    section = None
    for line in spec.splitlines():
        if line.startswith("## "):
            section = line[3:].strip().lower()
        elif section in ids and (match := SPEC_ID.match(line)):
            ids[section].append(match.group(1))
    return ids


def spec_body(spec: str) -> str:
    """A spec without its `minutes:` line, which changes no check."""
    return re.sub(r"^minutes:.*\n", "", spec, count=1, flags=re.M)


def is_number(value: object) -> bool:
    """A real number: an int or float, not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def problems(folder: Path) -> tuple[list[str], list[str]]:
    """What is wrong with `<folder>/result.json` (errors), and what is missing."""
    spec_path = folder / "scenario.md"
    if not spec_path.exists():
        return [f"no scenario.md in {folder}"], []
    result = load(folder / "result.json")
    if result is None:
        return ["result.json is missing or not valid JSON"], []
    ids = spec_ids(spec_path.read_text())
    errors, warnings = [], []
    seen: list[str] = []
    for check in result.get("checks", []):
        cid, value = check.get("id"), check.get("result")
        if cid in seen:
            errors.append(f"check {cid} is listed twice")
        seen.append(cid)
        if cid not in ids["expect"]:
            errors.append(f"check {cid} is not an Expect ID of the spec")
        if value not in RESULTS:
            errors.append(f"check {cid}: result {value!r} is not one of {RESULTS}")
        if value != "skipped" and not check.get("evidence"):
            warnings.append(f"check {cid} has no evidence")
    errors += [
        f"check {cid} is not recorded" for cid in ids["expect"] if cid not in seen
    ]
    cost = result.get("llm_cost_usd")
    if cost is not None and not is_number(cost):
        errors.append(f"llm_cost_usd must be one number, not {cost!r}")
    record = result.get("record") or {}
    errors += [
        f"record {key} is not a Record ID" for key in record if key not in ids["record"]
    ]
    warnings += [
        f"record {key} has no value" for key in ids["record"] if key not in record
    ]
    return errors, warnings


def previous(run: Path, scenario: str, against: Path | None) -> Path | None:
    """The run to compare `scenario` with: `against`, else the latest earlier one."""
    if against:
        return against if (against / scenario / "result.json").exists() else None
    for other in sorted(run.parent.iterdir(), reverse=True):
        if other.is_dir() and other.name < run.name:
            if (other / scenario / "result.json").exists():
                return other
    return None


def cell(text: object) -> str:
    """Text that fits in one Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def setup_changes(run: Path, info: dict, other: Path, name: str) -> list[str]:
    """How the setup of scenario `name` differs between `other` and `run`."""
    old_info = load(other / "run.json") or {}

    def value(run_info: dict, key: str) -> object:
        # Runs before the fullscreen-only QA kept layout and columns per scenario.
        scenario = run_info.get("scenarios", {}).get(name, {})
        return run_info[key] if key in run_info else scenario.get(key)

    # A field the earlier run did not record (rows, before 144x40) is unknown,
    # not a change.
    changes = [
        f"{key} {value(old_info, key)} → {value(info, key)}"
        for key in CONTEXT
        if value(old_info, key) is not None and value(old_info, key) != value(info, key)
    ]
    # The pane's real size: a tool may not give it the columns asked for.
    panes = [(load(r / name / "result.json") or {}).get("pane") for r in (other, run)]
    if panes[0] != panes[1]:
        changes.append(f"pane {panes[0]} → {panes[1]}")
    # A Kaggle scenario's notes, by hash: an edit changes what Claude reads.
    old_notes = value(old_info, "notes_sha256")
    if old_notes is not None and old_notes != value(info, "notes_sha256"):
        changes.append("the competition notes changed")
    try:
        old_spec = (other / name / "scenario.md").read_text()
    except OSError:
        return changes + ["no scenario.md in the earlier run"]
    new_spec = (run / name / "scenario.md").read_text()
    if spec_body(old_spec) != spec_body(new_spec):
        before, after = spec_ids(old_spec)["expect"], spec_ids(new_spec)["expect"]
        added = [i for i in after if i not in before]
        removed = [i for i in before if i not in after]
        detail = ", ".join(
            [f"added {', '.join(added)}"] * bool(added)
            + [f"removed {', '.join(removed)}"] * bool(removed)
        )
        changes.append(f"the spec changed{f' ({detail})' if detail else ''}")
    return changes


def section(run: Path, info: dict, name: str, against: Path | None) -> list[str]:
    """The report's part on scenario `name`."""
    folder = run / name
    result = load(folder / "result.json")
    if not result:
        return [f"## {name}: no result.json", ""]
    ids = spec_ids((folder / "scenario.md").read_text())
    results = {c.get("id"): c for c in result.get("checks", [])}
    order = ids["expect"] + [i for i in results if i not in ids["expect"]]
    status = {
        i: results[i].get("result") if i in results else "not recorded" for i in order
    }

    other = previous(run, name, against)
    old = load(other / name / "result.json") if other else None
    old_status = {c.get("id"): c.get("result") for c in (old or {}).get("checks", [])}
    old_record = (old or {}).get("record") or {}

    expected = ids["expect"]
    counts = {
        k: sum(status[i] == k for i in expected) for k in (*RESULTS, "not recorded")
    }
    summary = f"{counts['pass']}/{len(expected)} passed" + "".join(
        f" · {n} {k}" for k, n in counts.items() if n and k != "pass"
    )
    cost = result.get("llm_cost_usd")
    facts = [
        f"sessions {', '.join(result.get('sessions', [])) or 'none'}",
        f"Autofit agent ${cost:.2f}" if is_number(cost) else "",
        f"pane {result['pane']}" if result.get("pane") else "",
        f"{result.get('started', '?')} to {result.get('ended', '?')}",
    ]
    lines = [
        f"## {name}: {summary}",
        "",
        " · ".join(f for f in facts if f),
        "",
        "| Check | Result | Evidence |",
        "| --- | --- | --- |",
    ]
    for i in order:
        evidence = cell(results.get(i, {}).get("evidence", ""))
        lines.append(f"| `{i}` | {status[i]} | {evidence} |")

    errors, warnings = problems(folder)
    if errors or warnings:
        lines += ["", "Problems with result.json:"]
        lines += [f"- {p}" for p in errors + warnings]
    if result.get("findings"):
        lines += ["", "Findings:"]
        for f in result["findings"]:
            where = f" ({f['evidence']})" if f.get("evidence") else ""
            lines.append(f"- {f.get('text')}{where}")
    record = result.get("record") or {}
    if record:
        lines += ["", "Recorded:"]
        for key, value in record.items():
            was = f" (was {old_record[key]})" if key in old_record else ""
            lines.append(f"- `{key}`: {value}{was}")

    if other:
        changes = setup_changes(run, info, other, name)
        setup = "; ".join(changes) if changes else "same setup"
        lines += ["", f"Compared with {other.name}: {setup}"]
        changed = [
            f"- `{i}`: {old_status.get(i, 'absent')} → {status.get(i, 'not recorded')}"
            for i in dict.fromkeys(order + list(old_status))
            if old_status.get(i, "absent") != status.get(i, "not recorded")
        ]
        lines += changed or ["- no check changed result"]
    return lines + [""]


def check(folder: Path) -> None:
    """Prints the problems with one scenario's result.json; exits 1 on errors."""
    errors, warnings = problems(folder)
    for p in errors:
        print(f"error: {p}")
    for p in warnings:
        print(f"warning: {p}")
    if errors:
        raise SystemExit(1)
    print(f"{folder / 'result.json'}: ok")


def report(run: Path, against: Path | None) -> Path:
    """Writes `<run>/report.md` and returns its path."""
    info = load(run / "run.json")
    if not info:
        raise SystemExit(f"no run.json in {run}")
    results = [load(run / name / "result.json") or {} for name in info["scenarios"]]
    costs = [r["llm_cost_usd"] for r in results if is_number(r.get("llm_cost_usd"))]
    dirty = "yes" if info.get("dirty") else "no"
    lines = [
        f"# Autofit QA {info['run_id']}",
        "",
        f"Commit {info.get('commit')} on {info.get('branch')} (dirty: {dirty})"
        f" · plugin {info.get('plugin_version')} from {info.get('plugin_dir')}"
        f" · {info.get('claude_code')}",
        "",
        f"Driven with {info.get('driver') or 'an unnamed tool'} on {info.get('os')}"
        f" · permissions {info.get('permissions')}",
        "",
        f"Scenarios: {', '.join(info['scenarios'])}"
        f" · Autofit agent ${sum(costs):.2f} in all"
        " (Claude Code's own usage and TabPFN not counted)",
        "",
    ]
    lines += [f"Warning: {w}" for w in info.get("warnings", [])]
    lines += [""] * bool(info.get("warnings"))
    for name in info["scenarios"]:
        lines += section(run, info, name, against)
    path = run / "report.md"
    path.write_text("\n".join(lines))
    return path


def main() -> None:
    """Runs `--check` on a scenario folder, or writes a run's report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "folder", type=Path, help="a run folder, or a scenario folder with --check"
    )
    parser.add_argument(
        "--check", action="store_true", help="check one scenario's result.json"
    )
    parser.add_argument("--against", type=Path, help="the run folder to compare with")
    args = parser.parse_args()
    folder = args.folder.expanduser().resolve()
    if args.check:
        check(folder)
        return
    against = args.against.expanduser().resolve() if args.against else None
    print(report(folder, against))


if __name__ == "__main__":
    main()

"""The live page: one HTML file the host rewrites while a session runs.

`render_live` draws a progress snapshot (`build_progress`) with what runs and
what waits now. The page reloads itself every few seconds while the session
fits, so any browser can follow it without a server; it shows clock times, not
elapsed ones, so the file only changes when the session does. Refresh pauses
while a script diff is open.
"""

from __future__ import annotations

import time
from pathlib import Path

from autofit.core.metrics import display_name
from autofit.core.report_facts import experiment_diff, fmt_score
from autofit.core.report_html import (
    BLUE,
    BRAND,
    CSS,
    MEMBER_COLORS,
    chart_legend,
    diff_block,
    e,
    scores_chart,
)
from autofit.records import change_text
from autofit.session.progress import AutofitProgress, ExperimentRow

REFRESH_S = 5

LIVE_CSS = """
.pillst{display:inline-flex;gap:8px;align-items:center;padding:4px 10px;border-radius:999px;font-size:12px}
.pillst i{width:7px;height:7px;border-radius:999px;display:inline-block}
@keyframes afp{0%{opacity:1}50%{opacity:.25}100%{opacity:1}}
.pulse{animation:afp 1.6s cubic-bezier(.2,0,0,1) infinite}
@keyframes afs{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}
.slide{position:absolute;top:0;bottom:0;width:40%;background:#101075;animation:afs 1.8s cubic-bezier(.4,0,.2,1) infinite}
@media (prefers-reduced-motion:reduce){.pulse,.slide{animation:none}}
.nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));background:#fff;border:1px solid #cfcfe3}
.nums>div{padding:18px 20px;border-right:1px solid #cfcfe3;display:flex;flex-direction:column;gap:10px}
.nums>div:last-child{border-right:0}
.n{font-weight:600;font-size:30px;line-height:1;color:#101075}
.slots{display:flex;gap:3px}.slots i{flex:1;height:6px;display:block}
.wait{background:#101075;color:#f8f8f9;padding:20px 24px;display:flex;flex-wrap:wrap;gap:16px 32px;justify-content:space-between}
.wait .eyebrow{color:#ffd400}
.feed .it{display:flex;flex-wrap:wrap;gap:6px 16px;padding:14px 0;border-bottom:1px solid #cfcfe3;align-items:baseline}
.change{width:100%;min-width:0}
.change summary{cursor:pointer;color:#101075;font-size:13px;font-weight:600;width:fit-content}
.change summary:hover{text-decoration:underline}
.change .diff{margin:8px 0 0;color:#0c0c0c;overflow-wrap:anywhere}
.change .hide,.change[open] .view{display:none}
.change[open] .hide{display:inline}
.wait .change summary{color:#ffd400}
.wait .change .muted{color:#e7e7f1}
.feed .it,.aside,.wait{overflow-wrap:anywhere}
.tag{font-size:11px;padding:1px 6px}
.gold{background:#ffd400;color:#101075}
.plumt{color:#b6698d;border:1px solid #b6698d}
.cols{display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start}
.cols .main{flex:999 1 600px;min-width:0;display:flex;flex-direction:column;gap:24px}
.cols .aside{flex:1 1 300px;min-width:0;display:flex;flex-direction:column;gap:24px}
.prog{height:4px;background:#f1f1f7;overflow:hidden;position:relative}
"""


def _clock(ts: float | None) -> str:
    return time.strftime("%H:%M", time.localtime(ts)) if ts else ""


def _status_pill(state: str, phase: str, pending: list, paused: bool) -> str:
    if state == "fitting" and pending:
        text, bg, ink, dot = (
            f"waiting for you · {pending[0]['experiment'][:3]}",
            "#ffd400",
            BLUE,
            BLUE,
        )
    elif state == "fitting" and paused:
        text, bg, ink, dot = "paused", "#e7e7f1", BLUE, "#9c9cc3"
    elif state == "fitting":
        word = {"setup": "scoring the baseline", "retrain": "building the final model"}
        text, bg, ink, dot = word.get(phase, "fitting"), BLUE, "#f8f8f9", "#ffd400"
    elif state == "fitted":
        text, bg, ink, dot = "done", "#e7e7f1", BLUE, BLUE
    else:
        text, bg, ink, dot = state, "#e7e7f1", BLUE, "#9c9cc3"
    pulse = " pulse" if state == "fitting" and not paused else ""
    return (
        f'<span class="pillst mono" style="background:{bg};color:{ink}">'
        f'<i class="{pulse.strip()}" style="background:{dot}"></i>{e(text)}</span>'
    )


def _feed_item(
    row: ExperimentRow,
    progress: AutofitProgress,
    baseline: int | None,
    change_block: str,
) -> str:
    gib = progress.greater_is_better
    ok = row.status == "success" and row.score is not None
    is_baseline = row.number == baseline
    change = (
        "baseline"
        if is_baseline
        else change_text(row.score, progress.baseline_score, gib)
        if ok
        else "n/a"
    )
    tags = ""
    if row.new_best:
        tags += '<span class="tag gold mono">new best when it ran</span>'
    if row.ensemble_weight is not None:
        tags += '<span class="tag plumt mono">in the ensemble</span>'
    if row.setup:
        tags += (
            '<span class="tag mono muted" style="border:1px solid #cfcfe3">setup</span>'
        )
    what = row.description or (f"Failed: {row.error}" if row.error else "")
    chip = "chip up" if row.beats_baseline else "chip"
    return (
        '<div class="it">'
        f'<span class="num mono">{row.number:03d}</span>'
        '<div style="flex:1 1 320px;min-width:0;display:flex;flex-direction:column;gap:4px">'
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:baseline">'
        f'<span class="mono" style="font-size:14px;color:{BLUE}">{e(row.name)}</span>{tags}</div>'
        f'<div style="font-size:14px;line-height:1.45">{e(what)}</div></div>'
        '<div style="display:flex;gap:10px;align-items:baseline">'
        f'<span class="mono" style="font-size:14px">{e(fmt_score(row.score) if ok else "failed")}</span>'
        f'<span class="{chip} mono">{e(change)}</span></div>{change_block}</div>'
    )


def render_live(
    progress: AutofitProgress,
    *,
    state: str,
    running: list[dict],
    pending: list[dict],
    paused: bool,
    agent_account: str | None,
    agent_vendor: str = "Claude",
    labels: dict | None = None,
    report: str | None = None,
    now: float | None = None,
) -> str:
    """The live page for one moment of a session.

    `agent_account` is who pays for the agent's use (`Agent.account`), whose use
    it is `agent_vendor` says (Claude, Codex): on a `plan` its spend is the use at
    API prices.
    """
    labels = labels or {}
    now = now or time.time()
    gib = progress.greater_is_better
    rows = progress.experiments
    live = state == "fitting"
    total = progress.max_iterations or 0
    done = progress.n_done
    best = progress.best
    metric = display_name(progress.metric or "score")
    direction = "higher is better" if gib else "lower is better"
    session = progress.session_id
    folder = Path(progress.session_dir) if progress.session_dir else None
    ran = {Path(r.dir).name for r in rows if r.dir}
    has_diffs = False

    def changes(directory: str, error: str | None = None) -> str:
        nonlocal has_diffs
        if not folder:
            return ""
        diff = experiment_diff(folder / directory, folder, ran)
        if not diff:
            return ""
        has_diffs = True
        note = (
            '<div class="small muted">Live updates pause while a diff is open.</div>'
            if live
            else ""
        )
        return (
            '<details class="change"><summary><span class="view">View diff</span>'
            '<span class="hide">Hide diff</span> '
            f'<span class="mono">+{diff["added"]} &minus;{diff["removed"]}</span>'
            f"</summary>{note}{diff_block(diff, error)}</details>"
        )

    banner = ""
    if live and pending:
        w = pending[0]
        banner = (
            '<div class="wait"><div style="flex:999 1 420px;min-width:0;display:flex;'
            'flex-direction:column;gap:6px"><div class="eyebrow mono">Waits for your '
            f'decision</div><div style="font-weight:600;font-size:20px">{e(w["experiment"])}'
            f'</div><div style="font-size:14px;color:#9c9cc3">{e(w.get("description") or "")}'
            "</div></div><div>Ask your coding agent to approve or skip this experiment.</div>"
            f"{changes(w['experiment'])}</div>"
        )
    elif state == "fitted":
        link = (
            f'<a href="{e(report.rsplit("/", 1)[-1])}" style="color:#f8f8f9">'
            f"{e(report.rsplit('/', 1)[-1])}</a>"
            if report
            else "the report"
        )
        banner = (
            '<div class="wait"><div style="display:flex;flex-direction:column;gap:6px">'
            '<div class="eyebrow mono">Done</div><div style="font-size:18px">The session '
            f"has ended. Read {link} for the result.</div></div></div>"
        )

    def slot(i: int) -> str:
        if i < done:
            color = BLUE
        elif i == done and live:
            color = "#ffd400" if pending else "#9c9cc3"
        else:
            color = "#e7e7f1"
        cls = ' class="pulse"' if i == done and live else ""
        return f'<i{cls} style="background:{color}"></i>'

    slots = "".join(slot(i) for i in range(max(total, done))) if total else ""
    members = [r for r in rows if r.ensemble_weight is not None]
    members.sort(key=lambda r: -(r.ensemble_weight or 0))
    ensemble_bar = "".join(
        f'<div style="width:{(r.ensemble_weight or 0) * 100:.2f}%;'
        f'background:{MEMBER_COLORS[i % len(MEMBER_COLORS)]}"></div>'
        for i, r in enumerate(members)
    )
    numbers = (
        '<div class="nums">'
        '<div><div class="eyebrow mono">Progress</div>'
        f'<div class="n">{done} <span style="font-weight:400;font-size:18px;color:#596773">'
        f'of {total or "?"}</span></div><div class="slots">{slots}</div></div>'
        '<div><div class="eyebrow mono">Best so far</div>'
        f'<div style="display:flex;align-items:baseline;gap:10px"><span class="n">'
        f"{e(fmt_score(best.score) if best else '')}</span>"
        f'<span class="mono" style="color:{BLUE}">'
        f"{e(change_text(best.score if best else None, progress.baseline_score, gib))}"
        f'</span></div><div class="mono small muted">'
        f"{e(f'{best.number:03d} {best.name}' if best else '')}</div></div>"
        '<div><div class="eyebrow mono">Ensemble so far</div>'
        f'<div style="display:flex;align-items:baseline;gap:10px"><span class="n" '
        f'style="color:#b6698d">{e(fmt_score(progress.ensemble_score))}</span>'
        f'<span class="mono" style="color:{BLUE}">'
        f"{e(change_text(progress.ensemble_score, progress.baseline_score, gib))}"
        f'</span></div><div style="display:flex;height:6px">{ensemble_bar}</div></div>'
        '<div><div class="eyebrow mono">Baseline</div>'
        f'<div class="n" style="color:#596773">{e(fmt_score(progress.baseline_score))}</div>'
        f'<div class="small muted">plain TabPFN · {e(metric)}, {e(direction)}</div></div>'
        "</div>"
    )

    best_number = best.number if best else None
    first = next((r for r in rows if r.status == "success"), None)
    baseline_number = first.number if first else None
    points = [
        {
            "number": r.number,
            "score": r.score if r.status == "success" else None,
            "baseline": r.number == baseline_number,
            "best": r.number == best_number and r.number != baseline_number,
            "up": bool(r.beats_baseline),
            "member": r.ensemble_weight is not None,
            "label": f"{r.number:03d} {r.name}: "
            + (fmt_score(r.score) if r.score is not None else "failed"),
        }
        for r in rows
    ]
    next_number = (
        (max((r.number for r in rows), default=0) + 1) if live and running else None
    )
    chart = (
        scores_chart(
            points,
            baseline=progress.baseline_score,
            final=progress.ensemble_score,
            final_label="ensemble",
            greater=gib,
            slots=total or None,
            running=next_number,
            font=17,
        )
        if points
        else ""
    )
    chart_block = (
        '<div class="panel" style="display:flex;flex-direction:column;gap:12px">'
        f'<div class="titlerow" style="justify-content:space-between"><div class="pt">Scores so far'
        f"</div>{chart_legend('in the ensemble')}</div>{chart}</div>"
        if chart
        else ""
    )
    feed = "".join(
        _feed_item(
            r,
            progress,
            baseline_number,
            changes(r.dir, r.error) if r.dir and r is not rows[0] else "",
        )
        for r in reversed(rows)
    )
    failed = sum(1 for r in rows if r.status != "success")
    feed_block = (
        '<div class="feed"><div style="display:flex;justify-content:space-between;align-items:'
        f'baseline;padding-bottom:10px;border-bottom:1px solid {BLUE}"><div class="pt">'
        'Experiments, newest first</div><div class="mono small muted">'
        f"{done} done"
        + (f" · {failed} failed" if failed else "")
        + f"</div></div>{feed}</div>"
        if rows
        else '<div class="muted">The baseline is being scored; experiments follow.</div>'
    )

    if live and running:
        now_block = "".join(
            f'<div class="mono" style="font-size:14px;color:{BLUE}">{e(r["experiment"])}</div>'
            f'<div style="font-size:14px;line-height:1.45">{e(r.get("description") or "")}</div>'
            '<div class="prog"><div class="slide"></div></div>'
            f'<div class="mono small muted">scoring, started {_clock(r.get("ts"))}</div>'
            f"{changes(r['experiment'])}"
            for r in running
        )
    elif live and pending:
        now_block = f'<div class="small muted">Nothing runs while {e(pending[0]["experiment"])} waits for your decision.</div>'
    elif live and paused:
        now_block = (
            '<div class="small muted">Paused. Ask your coding agent to resume.</div>'
        )
    elif live:
        now_block = (
            '<div class="small muted">The agent is writing its next experiment.</div>'
        )
    else:
        now_block = '<div class="small muted">Nothing runs.</div>'
    members_block = (
        "".join(
            f'<div style="display:flex;align-items:center;gap:10px"><span style="width:10px;height:10px;'
            f'background:{MEMBER_COLORS[i % len(MEMBER_COLORS)]};flex-shrink:0"></span>'
            f'<span class="mono" style="flex:1;font-size:13px;color:{BLUE};overflow:hidden;'
            f'text-overflow:ellipsis;white-space:nowrap">{r.number:03d} {e(r.name)}</span>'
            f'<span class="mono" style="font-size:13px">{(r.ensemble_weight or 0):.0%}</span></div>'
            for i, r in enumerate(members)
        )
        or '<div class="small muted">No ensemble yet: it needs two scored experiments.</div>'
    )
    # While the fit runs, the agent's spend is an estimate that misses most output
    # tokens; the agent's own figure replaces it when its turn ends.
    what = f"{agent_vendor} at API prices" if agent_account == "plan" else agent_vendor
    if live:
        spend = f"{what}; an estimate, low until the round ends"
    elif agent_account == "plan":
        spend = f"{what}; counts toward your plan"
    else:
        spend = f"{agent_vendor}, writing experiments"
    usd = f"{'~' if live else ''}${progress.usage.llm_cost_usd:.2f}"
    aside = (
        '<div class="aside">'
        '<div class="panel" style="display:flex;flex-direction:column;gap:12px">'
        f'<div class="eyebrow mono">Now</div>{now_block}</div>'
        '<div class="panel" style="display:flex;flex-direction:column;gap:12px">'
        f'<div class="eyebrow mono">The ensemble so far</div>{members_block}</div>'
        '<div class="panel" style="display:flex;flex-direction:column;gap:10px">'
        '<div class="eyebrow mono">Spend</div><div class="kv" style="border:0;padding:0">'
        f'<span class="muted">{spend}</span>'
        f'<b class="mono">{usd}</b></div></div></div>'
    )

    refresh = f'<meta http-equiv="refresh" content="{REFRESH_S}">' if live else ""
    if live and has_diffs:
        refresh = (
            f"<noscript>{refresh}</noscript>"
            "<script>setInterval(() => {"
            "if (!document.querySelector('details[open]')) location.reload()"
            f"}}, {REFRESH_S * 1000})</script>"
        )
    data = labels.get("data") or ""
    title = f"Autofit live · {data or session}"
    updated = time.strftime("%H:%M:%S", time.localtime(now))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"{refresh}<title>{e(title)}</title><style>{CSS}{LIVE_CSS}</style></head><body>"
        '<div class="top"><div class="wrap"><div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap">'
        f"{BRAND}"
        f'<span class="mono small muted">{e(data + " · " if data else "")}session {e(session)}</span>'
        f"{_status_pill(state, progress.phase, pending if live else [], paused)}</div>"
        f'<div class="mono small muted">updated {updated}'
        + (f" · refreshes every {REFRESH_S} s" if live else "")
        + "</div></div></div>"
        '<div class="wrap" style="padding-top:28px;padding-bottom:56px;display:flex;flex-direction:column;gap:24px">'
        f'{banner}{numbers}<div class="cols"><div class="main">{chart_block}{feed_block}</div>{aside}</div>'
        "</div></body></html>"
    )

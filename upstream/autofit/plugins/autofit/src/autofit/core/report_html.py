"""The report as one self-contained HTML page, and the charts the live page shares.

Everything is inline: styles, SVG charts, no scripts, fonts or network. The page
renders `report_facts` as they are; it computes positions, never numbers.
"""

from __future__ import annotations

from base64 import b64encode
from html import escape
from pathlib import Path

from autofit.core.report_facts import fmt_count, fmt_score

BLUE = "#101075"
PLUM = "#b6698d"
PURPLE = "#3f2670"
GOLD = "#ffd400"
GRAY = "#596773"
LINE = "#cfcfe3"
FAINT = "#e7e7f1"
SUNKEN = "#f1f1f7"
MEMBER_COLORS = [BLUE, PLUM, PURPLE, GOLD, "#9c9cc3", "#4c4c97"]
MEMBER_INK = ["#f8f8f9", "#0c0c0c", "#f8f8f9", BLUE, BLUE, "#f8f8f9"]

_ICON = b64encode((Path(__file__).parent.parent / "icon.png").read_bytes()).decode(
    "ascii"
)
BRAND = (
    f'<span class="brand"><img width="30" height="30" alt="" '
    f'src="data:image/png;base64,{_ICON}">Autofit</span>'
)

CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:#f8f8f9;color:#0c0c0c;
 font-family:"Saans",system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
 font-size:16px;line-height:1.5;-webkit-font-smoothing:antialiased}
.mono,code,pre{font-family:"Saans SemiMono",ui-monospace,"SF Mono",Menlo,Consolas,monospace}
a{color:#101075}a:hover{color:#3f2670}
.top{background:#fff;border-bottom:1px solid #cfcfe3}
.wrap{max-width:1120px;margin:0 auto;padding:0 clamp(16px,5vw,56px)}
.top .wrap{display:flex;flex-wrap:wrap;gap:8px 24px;align-items:baseline;justify-content:space-between;padding-top:16px;padding-bottom:16px}
.brand{display:inline-flex;align-items:center;gap:8px;font-weight:600;font-size:18px;color:#101075;letter-spacing:-.01em}
.muted{color:#596773}
.small{font-size:13px}
.mono.small{overflow-wrap:anywhere}
.meta{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;color:#596773}
.eyebrow{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#596773}
h1{margin:0;font-weight:600;font-size:clamp(32px,5vw,48px);line-height:1.1;letter-spacing:-.02em;color:#101075;max-width:860px}
h2{margin:0;font-weight:600;font-size:26px;line-height:1.25;letter-spacing:-.01em;color:#101075}
.head{padding:48px 0 28px;display:flex;flex-direction:column;gap:14px}
.band{background:#101075;color:#f8f8f9;padding:clamp(24px,4vw,40px);display:flex;flex-direction:column;gap:28px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:28px}
.card{display:flex;flex-direction:column;gap:10px;border-top:1px solid rgba(248,248,249,.32);padding-top:16px}
.card .eyebrow{color:#9c9cc3}
.big{font-weight:600;font-size:clamp(38px,5vw,54px);line-height:1;letter-spacing:-.02em}
.chg{font-size:18px;color:#ffd400}
.bar{height:6px;background:rgba(248,248,249,.14);position:relative}
.bar i{position:absolute;left:0;top:0;bottom:0}
.band .note{font-size:13px;color:#9c9cc3;max-width:860px}
.band .note code{color:#f8f8f9}
section{padding:52px 0;border-bottom:1px solid #cfcfe3;display:flex;flex-direction:column;gap:20px}
.row{display:flex;flex-wrap:wrap;gap:32px 48px}
.grow{flex:999 1 520px;min-width:0}
.side{flex:1 1 260px;min-width:0}
.prose p{margin:0 0 14px;font-size:17px;line-height:1.55;max-width:690px}
.pill{font-size:11px;color:#101075;border:1px solid #cfcfe3;padding:3px 9px;border-radius:999px;background:#fff;white-space:nowrap}
.pill.off{color:#596773;border-style:dashed;background:transparent}
.titlerow{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center}
.kv{display:flex;justify-content:space-between;gap:16px;padding:10px 0;border-bottom:1px solid #cfcfe3;font-size:15px}
.kv b{font-weight:500;color:#101075}
.panel{background:#fff;border:1px solid #cfcfe3;padding:20px}
.legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:13px;color:#596773;align-items:center}
.legend span{display:inline-flex;gap:6px;align-items:center}
.dot{width:10px;height:10px;border-radius:999px;display:inline-block}
.stack{display:flex;height:40px;width:100%}
.stack div{display:flex;align-items:center;padding:0 10px;font-size:13px;overflow:hidden;white-space:nowrap}
.members{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:0 32px}
.member{display:flex;gap:12px;padding:16px 0;border-top:1px solid #cfcfe3}
.member .sw{width:10px;height:10px;margin-top:7px;flex-shrink:0}
.group{display:flex;flex-wrap:wrap;gap:16px 40px}
.group .gl{flex:1 1 230px;min-width:0;display:flex;flex-direction:column;gap:6px}
.group .gr{flex:999 1 560px;min-width:0}
.gt{font-weight:600;font-size:18px;color:#101075}
details.x{border-top:1px solid #cfcfe3}
details.x>summary{list-style:none;cursor:pointer;display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 14px;padding:10px 0}
details>summary::-webkit-details-marker{display:none}
.chev{display:inline-block;width:10px;color:#101075;transition:transform .22s cubic-bezier(.2,0,0,1)}
details[open]>summary .chev{transform:rotate(90deg)}
.num{font-size:13px;color:#596773;width:30px}
.what{flex:1 1 260px;min-width:0;font-size:15px;line-height:1.4}
.what code{font-size:13px;color:#101075;font-weight:500;margin-right:6px}
.sc{font-size:13px;width:64px;text-align:right}
.chip{font-size:12px;padding:2px 7px;min-width:56px;text-align:center;border:1px solid #cfcfe3;color:#596773;background:#fff}
.chip.up{background:#101075;border-color:#101075;color:#f8f8f9}
.mem{width:12px;height:12px;border-radius:999px;align-self:center;border:1px solid transparent}
.mem.on{border:2.5px solid #b6698d}
.diff{margin:0 0 14px 24px;border:1px solid #cfcfe3;background:#fff}
.diff .dh{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 16px;padding:8px 14px;border-bottom:1px solid #cfcfe3;font-size:12px;color:#596773}
.diff pre{margin:0;padding:8px 0;overflow-x:auto;font-size:13px;line-height:1.6}
.diff pre span{display:block;padding:0 14px;white-space:pre}
.diff .a{background:#f1f1f7;color:#101075}
.diff .d{background:#f6eef2;color:#7a3f5b}
.diff .h{color:#9c9cc3}
.diff .c{color:#596773}
.diff .err{border-top:1px solid #cfcfe3;padding:8px 14px;font-size:12px;color:#7a3f5b}
.diags{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px}
.diags .panel{display:flex;flex-direction:column;gap:12px}
.pt{font-weight:600;font-size:16px;color:#101075}
.cm{display:grid;gap:4px;font-size:13px}
.cm .cell{padding:16px 8px;text-align:center;display:flex;flex-direction:column;gap:2px}
.cm .cell b{font-weight:600;font-size:21px}
.cm .lab{font-size:11px;color:#596773;display:flex;align-items:center;justify-content:center}
.code{background:#f1f1f7;padding:16px 20px;font-size:14px;line-height:1.7;color:#101075;overflow-x:auto;white-space:pre;margin:0}
.tbl{overflow-x:auto}
table{border-collapse:collapse;width:100%;min-width:760px;font-size:14px}
th{font-size:11px;color:#596773;text-transform:uppercase;letter-spacing:.06em;font-weight:400;text-align:left;padding:8px 10px 8px 0;border-bottom:1px solid #101075}
td{padding:9px 10px 9px 0;border-bottom:1px solid #cfcfe3;vertical-align:baseline}
td.r,th.r{text-align:right}
details.ap{border-top:1px solid #cfcfe3}
details.ap:last-of-type{border-bottom:1px solid #cfcfe3}
details.ap>summary{list-style:none;cursor:pointer;padding:16px 0;display:flex;gap:10px;align-items:center;font-weight:600;font-size:18px;color:#101075}
.apin{padding:0 0 20px 22px}
.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px 32px;font-size:14px}
.how b{display:block;font-weight:500;font-size:12px;color:#101075;padding-bottom:4px}
footer{padding:24px 0 56px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;font-size:12px;color:#596773}
svg text{font-family:"Saans SemiMono",ui-monospace,Menlo,monospace}
.hv{cursor:default;outline:none}
.hv .tip{opacity:0;pointer-events:none;transition:opacity .14s cubic-bezier(.2,0,0,1)}
.hv:hover .tip,.hv:focus .tip{opacity:1}
.hv:hover .ring,.hv:focus .ring{stroke:#101075}
@media (prefers-reduced-motion:reduce){.chev{transition:none}}
"""


def e(text: object) -> str:
    """Text as HTML, escaped."""
    return escape(str(text if text is not None else ""), quote=True)


def _pct(x: float) -> str:
    return f"{x:.2f}%"


# -- the scores chart (the report and the live page) --------------------------


def hover(
    cx: float,
    cy: float,
    label: str,
    *,
    font: int,
    bounds: tuple[float, float, float, float],
    radius: float = 14,
) -> str:
    """A point's hover label, drawn by the page itself: no script, no delay.

    A transparent circle catches the pointer (larger than the dot, so it is easy
    to hit) and shows a box with `label` above the point, or below it near the
    top; the box stays inside `bounds` (left, top, right, bottom). Keyboard focus
    shows it too. Put these after every dot, so the box draws on top of them.
    """
    left, top, right, _ = bounds
    pad = font * 0.6
    width = len(label) * font * 0.62 + 2 * pad
    height = font + 2 * pad
    x0 = min(max(cx - width / 2, left), right - width)
    y0 = cy - radius - 4 - height
    if y0 < top - font:
        y0 = cy + radius + 4
    return (
        f'<g class="hv" tabindex="0" aria-label="{e(label)}">'
        f'<circle class="ring" cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="#fff" '
        'fill-opacity="0" stroke="none"/>'
        f'<g class="tip"><rect x="{x0:.1f}" y="{y0:.1f}" width="{width:.1f}" '
        f'height="{height:.1f}" fill="{BLUE}"/>'
        f'<text x="{x0 + pad:.1f}" y="{y0 + pad + font * 0.82:.1f}" font-size="{font}" '
        f'fill="#f8f8f9">{e(label)}</text></g></g>'
    )


def _worse_limit(
    scored: list[float], baseline: float | None, final: float | None, greater: bool
) -> float | None:
    """The score beyond which a point is drawn at the chart's edge instead.

    One run far worse than the rest would squash every other point into a thin
    band: the axis reaches four times the usual spread below the baseline (the
    best's and the final's distance from it, or the scores' interquartile range).
    """
    if baseline is None or len(scored) < 4:
        return None
    ordered = sorted(scored)
    q1, q3 = ordered[len(ordered) // 4], ordered[(3 * len(ordered)) // 4]
    tops = [
        v for v in (final, max(scored) if greater else min(scored)) if v is not None
    ]
    spread = max([abs(v - baseline) for v in tops] + [q3 - q1, abs(baseline) * 0.002])
    return baseline - 4 * spread if greater else baseline + 4 * spread


def scores_chart(
    points: list[dict],
    *,
    baseline: float | None,
    final: float | None,
    final_label: str = "final ensemble",
    greater: bool = True,
    slots: int | None = None,
    running: int | None = None,
    font: int = 12,
) -> str:
    """Every experiment's score in the order it ran, as an inline SVG.

    `points` hold `number`, `score` (None for a failed run), `label` (the hover
    text), and the flags `best`, `member` and `baseline`. The axis is drawn so
    that better is up whichever way the metric points. `slots` widens the axis to
    the budget (the live page), `running` marks the experiment that runs now,
    `font` sizes its text in chart units (larger for a narrower chart).
    """
    width, height = 1000, 340
    left, right, top, bottom = 76, 976, 22, 288
    scored = [p["score"] for p in points if p.get("score") is not None]
    if not scored and baseline is None and final is None:
        return ""
    floor = _worse_limit(scored, baseline, final, greater)

    def off_axis(v: float) -> bool:
        return floor is not None and ((v < floor) if greater else (v > floor))

    values = [v for v in scored if not off_axis(v)]
    values += [v for v in (baseline, final) if v is not None]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.12 or abs(hi) * 0.01 or 0.01
    lo, hi = lo - pad, hi + pad
    numbers = [p["number"] for p in points] + ([running] if running else [])
    first = min(numbers)
    last = max(numbers + ([first + slots - 1] if slots else []))
    span = max(last - first, 1)

    def x(n: float) -> float:
        return left + (n - first) / span * (right - left)

    def y(v: float) -> float:
        share = (v - lo) / (hi - lo)
        return bottom - (share if greater else 1 - share) * (bottom - top)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Each experiment\'s score in the order it ran">'
    ]
    for i in range(5):
        v = lo + (hi - lo) * (0.1 + 0.8 * i / 4)
        yy = y(v)
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{FAINT}"/>'
            f'<text x="{left - 10}" y="{yy + 4:.1f}" font-size="{font}" fill="{GRAY}" '
            f'text-anchor="end">{e(fmt_score(v))}</text>'
        )
    parts.append(
        f'<line x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}" stroke="{LINE}"/>'
    )
    if slots and last > max(p["number"] for p in points):
        start = x(max(p["number"] for p in points) + 0.5)
        parts.append(
            f'<rect x="{start:.1f}" y="{top}" width="{right - start:.1f}" '
            f'height="{bottom - top}" fill="{SUNKEN}"/>'
        )
    ticks = sorted({first, last, *range(5 * ((first + 4) // 5), last + 1, 5)})
    for n in ticks:
        parts.append(
            f'<text x="{x(n):.1f}" y="{bottom + 22}" font-size="{font}" fill="{GRAY}" '
            f'text-anchor="middle">{n:03d}</text>'
        )
    # Each line's label above it; when the two lines are close, the lower one's
    # label goes below its line.
    label_y = {}
    if baseline is not None:
        label_y["baseline"] = y(baseline) - 7
    if final is not None:
        label_y["final"] = y(final) - 7
    if baseline is not None and final is not None and abs(y(final) - y(baseline)) < 18:
        lower = "baseline" if y(baseline) >= y(final) else "final"
        label_y[lower] = (y(baseline) if lower == "baseline" else y(final)) + 17
    if baseline is not None:
        yy = y(baseline)
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRAY}" '
            f'stroke-dasharray="4 4"/><text x="{right - 20}" y="{label_y["baseline"]:.1f}" '
            f'font-size="{font}" fill="{GRAY}" text-anchor="end">baseline '
            f"{e(fmt_score(baseline))}</text>"
        )
    if final is not None:
        yy = y(final)
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{PLUM}" '
            f'stroke-width="1.5"/><text x="{right - 20}" y="{label_y["final"]:.1f}" '
            f'font-size="{font}" fill="{PLUM}" text-anchor="end">{e(final_label)} '
            f"{e(fmt_score(final))}</text>"
        )
    # Best so far: a step line through each new best.
    path, best = "", None
    for p in points:
        s = p.get("score")
        if s is None:
            continue
        if best is None:
            path, best = f"M{x(p['number']):.1f} {y(s):.1f}", s
        elif (s > best) if greater else (s < best):
            path += f" H{x(p['number']):.1f} V{y(s):.1f}"
            best = s
    if path:
        end = x(running if running else max(p["number"] for p in points))
        path += f" H{end:.1f}"
        parts.append(f'<path d="{path}" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    hovers = []
    bounds = (left - 60, top, right + 20, bottom)
    for p in points:
        cx = x(p["number"])
        label = str(p.get("label", ""))
        s = p.get("score")
        if s is None:
            parts.append(
                f'<rect x="{cx - 5:.1f}" y="{bottom + 30 - 5}" width="10" height="10" '
                f'transform="rotate(45 {cx:.1f} {bottom + 30})" fill="#fff" stroke="{GRAY}" '
                'stroke-width="1.5"/>'
            )
            hovers.append(
                hover(cx, bottom + 30, label, font=font, bounds=bounds, radius=10)
            )
            continue
        if off_axis(s):
            # Far worse than the rest: pinned to the edge, its score in the label.
            edge = bottom - 4
            parts.append(
                f'<path d="M{cx - 6:.1f} {edge - 8} H{cx + 6:.1f} L{cx:.1f} {edge} Z" '
                f'fill="#fff" stroke="#9c9cc3" stroke-width="1.5"/>'
                f'<text x="{cx:.1f}" y="{edge - 13}" font-size="{font - 1}" fill="{GRAY}" '
                f'text-anchor="middle">{e(fmt_score(s))}</text>'
            )
            hovers.append(hover(cx, edge - 4, label, font=font, bounds=bounds))
            continue
        cy = y(s)
        if p.get("member"):
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="none" stroke="{PLUM}" '
                'stroke-width="1.5"/>'
            )
        if p.get("baseline"):
            dot = 'r="5.5" fill="#9c9cc3"'
        elif p.get("best"):
            dot = f'r="7.5" fill="{GOLD}" stroke="{BLUE}" stroke-width="2"'
        elif p.get("up"):
            dot = f'r="5.5" fill="{BLUE}"'
        else:
            dot = 'r="5" fill="#fff" stroke="#9c9cc3" stroke-width="1.5"'
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" {dot}/>')
        hovers.append(hover(cx, cy, label, font=font, bounds=bounds))
    if running:
        cx = x(running)
        parts.append(
            f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{top}" y2="{bottom}" stroke="{BLUE}" '
            f'stroke-dasharray="2 4"/><text x="{cx:.1f}" y="{top - 6}" font-size="{font}" '
            f'fill="{BLUE}" text-anchor="middle">{running:03d} now</text>'
        )
    parts += hovers
    parts.append("</svg>")
    return "".join(parts)


def chart_legend(final_label: str | None = "in the final ensemble") -> str:
    """What the scores chart's marks mean; no member mark without `final_label`."""
    member = (
        f'<span><i class="dot" style="border:1.5px solid {PLUM};width:14px;height:14px"></i>{e(final_label)}</span>'
        if final_label
        else ""
    )
    return (
        '<div class="legend">'
        f'<span><i class="dot" style="background:{BLUE}"></i>better than the baseline</span>'
        '<span><i class="dot" style="background:#fff;border:1.5px solid #9c9cc3;width:9px;height:9px"></i>not better</span>'
        f"{member}"
        f'<span><i style="width:16px;border-top:2px solid {BLUE};display:inline-block"></i>best so far</span>'
        f'<span><i style="width:8px;height:8px;border:1.5px solid {GRAY};transform:rotate(45deg);display:inline-block"></i>failed</span>'
        f"<span>{'up is better'}</span>"
        "</div>"
    )


def stack_bar(members: list[dict]) -> str:
    """The ensemble's members side by side, each as wide as its share."""
    cells = []
    for i, m in enumerate(members):
        color = MEMBER_COLORS[i % len(MEMBER_COLORS)]
        ink = MEMBER_INK[i % len(MEMBER_INK)]
        label = e(m["share_text"]) if m["share"] >= 0.07 else ""
        cells.append(
            f'<div class="mono" style="width:{_pct(m["share"] * 100)};background:{color};color:{ink}" '
            f'title="{e(m["id"])} {e(m["share_text"])}">{label}</div>'
        )
    return f'<div class="stack">{"".join(cells)}</div>'


# -- the report page ----------------------------------------------------------


def diff_block(diff: dict | None, error: str | None) -> str:
    """The script changes and any error from running the experiment."""
    if not diff:
        body = (
            '<div class="dh"><span>No script to compare: a setup run Autofit '
            "made itself.</span></div>"
        )
    else:
        lines = []
        for line in diff["lines"]:
            kind = {"+": "a", "-": "d", "@": "h"}.get(line[:1], "c")
            lines.append(f'<span class="{kind}">{e(line)}</span>')
        if diff.get("more"):
            lines.append(
                '<span class="h">... more lines in the experiment\'s train.py</span>'
            )
        body = (
            f'<div class="dh mono"><span>against {e(diff["against"])}, the script '
            f'it started from</span><span><span style="color:{BLUE}">+{diff["added"]}</span>'
            f'  <span style="color:#7a3f5b">&minus;{diff["removed"]}</span> lines</span></div>'
            f'<pre class="mono">{"".join(lines) or "<span class=c>(no change)</span>"}</pre>'
        )
    if error:
        body += f'<div class="err mono">{e(error)}</div>'
    return f'<div class="diff">{body}</div>'


def _experiment_row(exp: dict) -> str:
    up = exp.get("beats_baseline")
    change = exp["change_text"] or ("n/a" if exp["score"] is None else "")
    member = exp.get("share") is not None
    what = exp["description"] or ("Failed" if exp["score"] is None else "")
    tip = f' title="In the final model: {e(exp["share_text"])}"' if member else ""
    return (
        '<details class="x"><summary>'
        '<span class="chev mono">&rsaquo;</span>'
        f'<span class="num mono">{exp["number"]:03d}</span>'
        f'<span class="what"><code>{e(exp["name"])}</code>{e(what)}</span>'
        f'<span class="sc mono">{e(exp["score_text"])}</span>'
        f'<span class="chip mono{" up" if up else ""}">{e(change)}</span>'
        f'<span class="mem{" on" if member else ""}"{tip}></span>'
        f"</summary>{diff_block(exp.get('diff'), exp.get('error'))}</details>"
    )


def _band(facts: dict) -> str:
    baseline, best, final = facts.get("baseline"), facts.get("best"), facts.get("final")
    cards = []
    changes = [
        c
        for c in ((best or {}).get("change"), (final or {}).get("change"))
        if isinstance(c, (int, float)) and c > 0
    ]
    top = max(changes) if changes else 0

    def width(change: float | None) -> str:
        if not top or not isinstance(change, (int, float)) or change <= 0:
            return "2px"
        return _pct(change / top * 100)

    if baseline:
        cards.append(
            (
                "Baseline",
                baseline["score_text"],
                "",
                "2px",
                "#9c9cc3",
                "Plain TabPFN on the columns as they are. The changes compare to it.",
            )
        )
    if best and baseline and best["id"] != baseline["id"]:
        cards.append(
            (
                "Best experiment",
                best["score_text"],
                best["change_text"],
                width(best.get("change")),
                "#f8f8f9",
                f"{best['id']}",
            )
        )
    if final:
        ensemble = final["kind"] == "ensemble"
        n = len(final.get("members") or [])
        cards.append(
            (
                "Final ensemble" if ensemble else "Final model",
                final["score_text"],
                final["change_text"],
                width(final.get("change")),
                PLUM,
                f"An ensemble of {n} experiments. This is the model Autofit saved."
                if ensemble
                else "The best experiment, retrained on all rows.",
            )
        )
    html = []
    for label, score, change, bar, color, note in cards:
        html.append(
            f'<div class="card"><div class="eyebrow mono">{e(label)}</div>'
            f'<div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap">'
            f'<span class="big">{e(score)}</span><span class="chg mono">{e(change)}</span></div>'
            f'<div class="bar"><i style="width:{bar};background:{color}"></i></div>'
            f'<div style="font-size:14px">{e(note)}</div></div>'
        )
    metric, cv = facts["metric"], facts.get("cv") or {}
    if cv.get("single_fold"):
        how = "on one held-out fold of the training data"
    elif cv.get("n_splits"):
        repeats = cv.get("n_repeats") or 1
        how = f"on {cv['n_splits']} folds of the training data" + (
            f", repeated {repeats} times" if repeats > 1 else ""
        )
    else:
        how = "with cross-validation on the training data"
    session = (facts.get("labels") or {}).get("session_id")
    holdout = (
        f" To score held-out rows: <code>autofit score -s {e(session)} holdout.csv</code>."
        if session
        else ""
    )
    return (
        '<div class="band"><div class="cards">' + "".join(html) + "</div>"
        f'<div class="note">{e(metric["name"])}, {e(metric["direction"])}. '
        + (
            f"A custom metric: {e(metric['description'])} "
            if metric.get("description")
            else ""
        )
        + (
            f"Every score comes after a post-processing step, "
            f"{e(metric['postprocess'])}, fit on the out-of-fold predictions it "
            "scores; the final model applies the step to new rows"
            + (
                f" ({e(metric['postprocess_fitted'])}). "
                if metric.get("postprocess_fitted")
                else ". "
            )
            if metric.get("postprocess")
            else ""
        )
        + "Scored "
        f"{e(how)}: each row is predicted by a model that did not train on it, so "
        "every score is on rows the model had not seen. Each change is the "
        "difference from the baseline in the metric's units, then in percent of "
        f"it.{holdout}</div></div>"
    )


def _summary(facts: dict) -> str:
    text = facts.get("text") or {}
    counts = facts.get("counts") or {}
    if text.get("source") == "llm":
        pill = (
            f'<span class="pill mono">written by {e(text.get("model"))} · '
            f"{text.get('numbers_checked', 0)} numbers checked</span>"
        )
    else:
        pill = '<span class="pill mono off">template text</span>'
    paragraphs = "".join(f"<p>{e(p)}</p>" for p in text.get("summary") or [])
    glance = [
        (
            "Experiments",
            f"{counts.get('experiments', 0)}"
            + (f" of {facts['budget']}" if facts.get("budget") else ""),
        ),
        ("Better than the baseline", counts.get("better", 0)),
        ("Not better", counts.get("not_better", 0)),
        ("Failed", counts.get("failed", 0)),
    ]
    if facts.get("rows"):
        glance.append(("Rows", fmt_count(facts["rows"])))
    if facts.get("columns"):
        glance.append(("Columns", fmt_count(facts["columns"])))
    if facts.get("minutes"):
        glance.append(("Time", f"{facts['minutes']} min"))
    kv = "".join(
        f'<div class="kv"><span class="muted">{e(k)}</span><b class="mono">{e(v)}</b></div>'
        for k, v in glance
    )
    return (
        '<section><div class="row"><div class="grow">'
        f'<div class="titlerow" style="margin-bottom:16px"><h2>What happened</h2>{pill}</div>'
        f'<div class="prose">{paragraphs}</div></div>'
        f'<div class="side"><div class="eyebrow mono" style="padding-bottom:10px;'
        f'border-bottom:1px solid {LINE}">At a glance</div>{kv}</div></div></section>'
    )


def _chart_section(facts: dict) -> str:
    final = facts.get("final") or {}
    best = facts.get("best") or {}
    points = [
        {
            "number": x["number"],
            "score": x["score"],
            "baseline": x["baseline"],
            "best": x["id"] == best.get("id") and not x["baseline"],
            "up": bool(x["beats_baseline"]),
            "member": x.get("share") is not None and final.get("kind") == "ensemble",
            "label": f"{x['id']}: {x['score_text']}"
            + (f" · {x['change_text']}" if x["change_text"] else ""),
        }
        for x in facts["experiments"]
    ]
    ensemble = final.get("kind") == "ensemble"
    chart = scores_chart(
        points,
        baseline=(facts.get("baseline") or {}).get("score"),
        final=final.get("score") if ensemble else None,
        greater=facts["metric"]["greater_is_better"],
    )
    if not chart:
        return ""
    failed = [x["id"] for x in facts["experiments"] if x["score"] is None]
    note = "Hover a point for its name and score."
    if failed:
        note += f" Failed, without a score: {', '.join(failed)}."
    return (
        '<section><div class="titlerow" style="justify-content:space-between">'
        f"<h2>Every experiment, in the order it ran</h2>"
        f"{chart_legend() if ensemble else chart_legend(None)}</div>"
        f'<div class="panel">{chart}</div><div class="small muted">{e(note)}</div></section>'
    )


def _final_section(facts: dict) -> str:
    final = facts.get("final")
    if not final or final["kind"] != "ensemble":
        return ""
    members = final["members"]
    rows = []
    for i, m in enumerate(members):
        color = MEMBER_COLORS[i % len(MEMBER_COLORS)]
        rows.append(
            f'<div class="member"><span class="sw" style="background:{color}"></span>'
            '<div style="display:flex;flex-direction:column;gap:6px;min-width:0">'
            f'<div class="mono" style="font-size:14px;color:{BLUE}">{e(m["id"])}</div>'
            f'<div style="font-size:15px;line-height:1.4">{e(m["description"])}</div>'
            f'<div class="mono small muted">{e(m["share_text"])} of the ensemble · '
            f"{e(m['score_text'])} · {e(m['change_text'])}</div></div></div>"
        )
    return (
        '<section><div style="display:flex;flex-direction:column;gap:8px">'
        "<h2>The final ensemble</h2>"
        f'<div class="muted" style="max-width:690px">It averages the predictions of '
        f"{len(members)} experiments, each with its share: {e(final['score_text'])} on "
        f"the same folds, {e(final['change_text'])} against the baseline.</div></div>"
        f'{stack_bar(members)}<div class="members">{"".join(rows)}</div></section>'
    )


def _groups_section(facts: dict) -> str:
    text = facts.get("text") or {}
    by_id = {x["id"]: x for x in facts["experiments"]}
    groups = text.get("groups") or []
    blocks = []
    for g in groups:
        members = [by_id[i] for i in g.get("experiments") or [] if i in by_id]
        if not members:
            continue
        members.sort(key=lambda x: x["number"])
        counts = (
            f"{g.get('tried', 0)} tried · {g.get('better', 0)} better than the baseline"
            + (f" · {g['failed']} failed" if g.get("failed") else "")
        )
        blocks.append(
            '<div class="group"><div class="gl">'
            f'<div class="gt">{e(g.get("title"))}</div>'
            f'<div class="small muted">{e(g.get("line"))}</div>'
            f'<div class="mono small" style="color:{BLUE};padding-top:4px">{e(counts)}</div></div>'
            f'<div class="gr">{"".join(_experiment_row(x) for x in members)}</div></div>'
        )
    if not blocks:
        return ""
    pill = (
        f'<span class="pill mono">grouped by {e(text.get("model"))} · counts by Autofit</span>'
        if text.get("source") == "llm"
        else ""
    )
    return (
        f'<section><div class="titlerow"><h2>What the agent tried</h2>{pill}'
        '<span class="small muted">Open a row for its code change.</span></div>'
        + "".join(blocks)
        + "</section>"
    )


def _calibration_svg(rows: list[dict]) -> str:
    def x(p: float) -> float:
        return 40 + p * 250

    def y(o: float) -> float:
        return 260 - o * 250

    path = " ".join(
        f"{'M' if i == 0 else 'L'}{x(r['predicted']):.1f} {y(r['observed']):.1f}"
        for i, r in enumerate(rows)
    )
    dots = "".join(
        f'<circle cx="{x(r["predicted"]):.1f}" cy="{y(r["observed"]):.1f}" r="4" fill="{BLUE}"/>'
        for r in rows
    ) + "".join(
        hover(
            x(r["predicted"]),
            y(r["observed"]),
            f"{r['rows']:,} rows: predicted {r['predicted']:.2f}, were {r['observed']:.2f}",
            font=10,
            bounds=(2, 2, 298, 288),
            radius=8,
        )
        for r in rows
    )
    return (
        '<svg viewBox="0 0 300 290" width="100%" role="img" aria-label="Predicted '
        'chance against how often it happened">'
        f'<line x1="40" y1="260" x2="290" y2="260" stroke="{LINE}"/>'
        f'<line x1="40" y1="10" x2="40" y2="260" stroke="{LINE}"/>'
        f'<line x1="40" y1="260" x2="290" y2="10" stroke="#9c9cc3" stroke-dasharray="4 4"/>'
        f'<path d="{path}" fill="none" stroke="{BLUE}" stroke-width="1.5"/>{dots}'
        f'<text x="40" y="280" font-size="10" fill="{GRAY}">0</text>'
        f'<text x="290" y="280" font-size="10" fill="{GRAY}" text-anchor="end">1</text>'
        f'<text x="165" y="280" font-size="10" fill="{GRAY}" text-anchor="middle">predicted chance</text>'
        f'<text x="32" y="14" font-size="10" fill="{GRAY}" text-anchor="end">1</text>'
        f'<text x="32" y="262" font-size="10" fill="{GRAY}" text-anchor="end">0</text></svg>'
    )


def _binned_svg(rows: list[dict]) -> str:
    values = [r["predicted"] for r in rows] + [r["actual"] for r in rows]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad

    def s(v: float) -> float:
        return (v - lo) / (hi - lo) * 250

    path = " ".join(
        f"{'M' if i == 0 else 'L'}{40 + s(r['predicted']):.1f} {260 - s(r['actual']):.1f}"
        for i, r in enumerate(rows)
    )
    dots = "".join(
        f'<circle cx="{40 + s(r["predicted"]):.1f}" cy="{260 - s(r["actual"]):.1f}" r="4" fill="{BLUE}"/>'
        for r in rows
    ) + "".join(
        hover(
            40 + s(r["predicted"]),
            260 - s(r["actual"]),
            f"{r['rows']:,} rows: predicted {fmt_score(r['predicted'])}, actual {fmt_score(r['actual'])}",
            font=10,
            bounds=(2, 2, 298, 288),
            radius=8,
        )
        for r in rows
    )
    return (
        '<svg viewBox="0 0 300 290" width="100%" role="img" aria-label="Predicted '
        'against actual, rows in ten groups">'
        f'<line x1="40" y1="260" x2="290" y2="260" stroke="{LINE}"/>'
        f'<line x1="40" y1="10" x2="40" y2="260" stroke="{LINE}"/>'
        f'<line x1="40" y1="260" x2="290" y2="10" stroke="#9c9cc3" stroke-dasharray="4 4"/>'
        f'<path d="{path}" fill="none" stroke="{BLUE}" stroke-width="1.5"/>{dots}'
        f'<text x="40" y="280" font-size="10" fill="{GRAY}">{e(fmt_score(lo))}</text>'
        f'<text x="290" y="280" font-size="10" fill="{GRAY}" text-anchor="end">{e(fmt_score(hi))}</text>'
        f'<text x="165" y="280" font-size="10" fill="{GRAY}" text-anchor="middle">predicted</text>'
        f'<text x="32" y="14" font-size="10" fill="{GRAY}" text-anchor="end">actual</text></svg>'
    )


def _matrix(labels: list[str], matrix: list[list[int]]) -> str:
    n = len(labels)
    peak = max((v for row in matrix for v in row), default=1) or 1
    cells = ["<div></div>"] + [
        f'<div class="lab mono">predicted {e(lab)}</div>' for lab in labels
    ]
    for i, row in enumerate(matrix):
        cells.append(f'<div class="lab mono">is {e(labels[i])}</div>')
        for j, v in enumerate(row):
            strength = v / peak
            if i == j:
                bg, ink = (
                    (BLUE, "#f8f8f9") if strength > 0.35 else ("#4c4c97", "#f8f8f9")
                )
            else:
                bg, ink = ("#cfcfe3", BLUE) if strength > 0.1 else (FAINT, BLUE)
            cells.append(
                f'<div class="cell" style="background:{bg};color:{ink}"><b>{fmt_count(v)}</b></div>'
            )
    return (
        f'<div class="cm" style="grid-template-columns:96px repeat({n},minmax(0,1fr))">'
        + "".join(cells)
        + "</div>"
    )


def _diagnostics_section(facts: dict) -> str:
    d = facts.get("diagnostics")
    if not d:
        return ""
    whose = (
        "The final ensemble's predictions"
        if d["source"] == "ensemble"
        else "The final model's predictions"
    )
    panels = []
    if d["kind"] == "binary":
        tp, fn, fp, tn = d["tp"], d["fn"], d["fp"], d["tn"]
        positive, negative = d["positive"], d["negative"]
        panels.append(
            '<div class="panel"><div class="pt">Predicted chance against what happened</div>'
            f"{_calibration_svg(d['calibration'])}"
            f'<div class="small muted">Each dot is the rows whose predicted chance of '
            f"{e(positive)} falls in one tenth of the range; up is how many of them were "
            f"{e(positive)}. On the dashed line the two match.</div></div>"
        )
        caught, right = d["caught_text"], d["right_text"]
        panels.append(
            '<div class="panel"><div class="pt">At the most likely class</div>'
            + _matrix([positive, negative], [[tp, fn], [fp, tn]])
            + f'<div class="small muted">Of {fmt_count(tp + fn)} rows that are {e(positive)}, '
            f"{fmt_count(tp)} ({caught}) are predicted {e(positive)}. Of "
            f"{fmt_count(tp + fp)} predicted {e(positive)}, {fmt_count(tp)} ({right}) "
            "are.</div></div>"
        )
    elif d["kind"] == "multiclass":
        panels.append(
            '<div class="panel" style="grid-column:1/-1"><div class="pt">Predicted '
            "class against the true class</div>"
            + _matrix(d["labels"], d["matrix"])
            + f'<div class="small muted">{fmt_count(d["correct"])} of {fmt_count(d["rows"])} '
            f"rows ({e(d['correct_text'])}) get their true class.</div></div>"
        )
    elif d["kind"] == "regression":
        panels.append(
            '<div class="panel"><div class="pt">Predicted against actual</div>'
            f"{_binned_svg(d['bins'])}"
            '<div class="small muted">The rows in ten equal groups by prediction: each '
            "dot is a group's mean prediction against its mean actual value. On the "
            "dashed line the two match.</div></div>"
        )
        panels.append(
            '<div class="panel"><div class="pt">Size of the errors</div>'
            f'<div class="kv"><span class="muted">Half the rows are off by at most</span>'
            f'<b class="mono">{e(fmt_score(d["median_abs_error"]))}</b></div>'
            f'<div class="kv"><span class="muted">Nine in ten rows by at most</span>'
            f'<b class="mono">{e(fmt_score(d["p90_abs_error"]))}</b></div>'
            '<div class="small muted">Absolute error, in the target\'s own units.</div></div>'
        )
    return (
        '<section><div style="display:flex;flex-direction:column;gap:8px">'
        f'<h2>{e(whose)}</h2><div class="muted">From its out-of-fold predictions on '
        f"{fmt_count(d['rows'])} rows: each row predicted by a model that did not "
        f'train on it.</div></div><div class="diags">{"".join(panels)}</div></section>'
    )


def _use_section(facts: dict) -> str:
    labels = facts.get("labels") or {}
    session = labels.get("session_id")
    if session:
        code = (
            f"autofit predict -s {e(session)} new_rows.csv\n"
            f"autofit continue -s {e(session)} 10      "
            '<span class="muted"># another round of 10</span>'
        )
    else:
        code = (
            'model = autofit  <span class="muted"># the fitted Autofit</span>\n'
            "model.predict(X_new)"
        )
    where = (
        f'<div class="mono small muted">{e(labels["model"])}</div>'
        if labels.get("model")
        else ""
    )
    final = facts.get("final") or {}
    what = (
        "The model file is the final ensemble: its experiments and their shares."
        if final.get("kind") == "ensemble"
        else "The model file is the best experiment, retrained on all rows."
    )
    return (
        '<section><div class="row"><div class="side" style="display:flex;flex-direction:column;gap:8px">'
        f'<h2>Use the model</h2><div class="muted" style="font-size:15px">Ask Claude, or run it '
        f'yourself. {e(what)}</div></div><div class="grow" style="display:flex;flex-direction:column;gap:12px">'
        f'<pre class="code mono">{code}</pre>{where}</div></div></section>'
    )


def _appendix(facts: dict) -> str:
    rows = []
    for x in facts["experiments"]:
        ink = BLUE if x["id"] == (facts.get("best") or {}).get("id") else "#0c0c0c"
        what = x["description"] or x["error"]
        rows.append(
            f'<tr><td class="mono muted">{x["number"]:03d}</td>'
            f'<td class="mono" style="color:{BLUE}">{e(x["name"])}</td>'
            f'<td class="mono r" style="color:{ink}">{e(x["score_text"])}</td>'
            f'<td class="mono r muted">{e(x["change_text"])}</td>'
            f"<td>{e(what)}</td>"
            f'<td class="mono r" style="color:{PLUM}">{e(x["share_text"])}</td></tr>'
        )
    metric = facts["metric"]["name"]
    table = (
        '<div class="tbl"><table><thead><tr><th>#</th><th>Experiment</th>'
        f'<th class="r">{e(metric)}</th><th class="r">vs baseline</th><th>What it changed</th>'
        f'<th class="r">Ensemble</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )
    script = facts.get("baseline_script")
    text = facts.get("text") or {}
    if text.get("source") == "llm":
        cost = text.get("cost_usd")
        writer = (
            f"Written by {e(text['model'])} from report_facts.json, one call"
            + (f", ${cost:.2f}" if isinstance(cost, (int, float)) and cost else "")
            + ". It names what each experiment changed, in the agent's words."
        )
        check = (
            f"{text.get('numbers_checked', 0)} numbers in the text, all found in the "
            "facts. No words that judge a difference. Every experiment in exactly one group."
        )
    else:
        writer = "Template sentences; the experiments grouped by outcome." + (
            f" {e(text['note'])[:1].upper()}{e(text['note'])[1:]}."
            if text.get("note")
            else ""
        )
        check = "No language model text on this page."
    parts = [
        '<details class="ap" open><summary><span class="chev mono">&rsaquo;</span>'
        f"All {len(facts['experiments'])} experiments</summary>"
        f'<div style="padding-bottom:16px">{table}</div></details>'
    ]
    if script:
        parts.append(
            '<details class="ap"><summary><span class="chev mono">&rsaquo;</span>The '
            "baseline script, which every diff goes back to</summary>"
            f'<div class="apin"><pre class="code mono">{e(script)}</pre></div></details>'
        )
    if facts.get("metric_source"):
        parts.append(
            '<details class="ap"><summary><span class="chev mono">&rsaquo;</span>The '
            f"metric file, which scored every experiment ({e(metric)})</summary>"
            f'<div class="apin"><pre class="code mono">{e(facts["metric_source"])}'
            "</pre></div></details>"
        )
    parts.append(
        '<details class="ap"><summary><span class="chev mono">&rsaquo;</span>How this '
        'report was made</summary><div class="apin how">'
        '<div><b class="mono">Numbers and charts</b>Computed by Autofit from '
        "experiments.jsonl and the saved out-of-fold predictions, into report_facts.json.</div>"
        f'<div><b class="mono">Text</b>{writer}</div>'
        f'<div><b class="mono">Checks</b>{e(check)}</div></div></details>'
    )
    return (
        '<section style="border-bottom:0;gap:0"><div class="eyebrow mono" '
        'style="padding-bottom:12px">Appendix</div>' + "".join(parts) + "</section>"
    )


def _title(facts: dict) -> str:
    labels = facts.get("labels") or {}
    if labels.get("title"):
        return str(labels["title"])
    if labels.get("target"):
        return f"Predicting {labels['target']}"
    return "Autofit report"


def render_html(facts: dict) -> str:
    """The whole report page."""
    labels = facts.get("labels") or {}
    meta = [
        f"session {labels['session_id']}" if labels.get("session_id") else "",
        labels.get("data", ""),
        facts.get("generated", ""),
    ]
    sub = [
        f"{fmt_count(facts['rows'])} rows" if facts.get("rows") else "",
        f"{fmt_count(facts['columns'])} columns" if facts.get("columns") else "",
        f"target: {labels['target']}" if labels.get("target") else "",
        f"{facts['metric']['name']}, {facts['metric']['direction']}",
    ]
    title = _title(facts)
    body = "".join(
        [
            _band(facts),
            _summary(facts),
            _chart_section(facts),
            _final_section(facts),
            _groups_section(facts),
            _diagnostics_section(facts),
            _use_section(facts),
            _appendix(facts),
        ]
    )
    if not facts.get("experiments"):
        body = '<section><p class="muted">No experiments in this session yet.</p></section>'
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{e(title)}: Autofit report</title><style>{CSS}</style></head><body>"
        '<div class="top"><div class="wrap"><div style="display:flex;gap:10px;align-items:baseline">'
        f'{BRAND}<span class="mono small muted">report</span></div>'
        f'<div class="meta mono">{"".join(f"<span>{e(m)}</span>" for m in meta if m)}</div></div></div>'
        '<div class="wrap"><div class="head">'
        f"<h1>{e(title)}</h1>"
        f'<div class="meta mono" style="font-size:15px">{"".join(f"<span>{e(s)}</span>" for s in sub if s)}</div>'
        f'</div>{body}<footer class="mono"><span>Autofit by Prior Labs</span>'
        "<span>Every number on this page is in report_facts.json</span></footer></div>"
        "</body></html>"
    )

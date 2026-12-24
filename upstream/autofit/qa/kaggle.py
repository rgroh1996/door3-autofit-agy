"""Kaggle's scores and leaderboard places for the Kaggle scenarios, and the benchmark.

    uv run python qa/kaggle.py leaderboards        # once: the private leaderboards
    uv run python qa/kaggle.py sources [key ...]   # the raw research for the notes
    uv run python qa/kaggle.py scores <folder>     # e.g. <run>/kaggle-amazon-access
    uv run python qa/kaggle.py benchmark [N]       # newest run per competition

`leaderboards` builds each competition's final private leaderboard from Meta
Kaggle (Kaggle's CLI gives only the public one) into
`<home>/data/kaggle/leaderboards/<slug>.csv` (home: `$AUTOFIT_QA_HOME`, else
`~/autofit-qa`). It downloads about 3.7 GB of Meta Kaggle and deletes it after.

`sources` writes `<home>/data/kaggle/sources/<slug>.md` for each competition
that has none yet: its description, evaluation, data description and winners
pages, and its most voted forum topics (solution write-ups first), each with
its top replies. The checked-in `kaggle/notes/<key>.md`, which every run gives
Claude as `competition-notes.md`, is a short brief written from it. One Kaggle
call at a time, a few seconds apart.

`scores` prints and saves `<scenario folder>/kaggle.json`:
- `submissions`: this account's submissions to the competition made since the
  run started (`run.json`), newest first, with Kaggle's status and scores;
- `submission`: the newest scored one, with `public_rank` and `private_rank`,
  where its scores would place on each leaderboard (rank and team count). The
  CLI rounds scores and Meta Kaggle does not, so a near tie can place one off;
- `earlier`: the newest scored earlier submission per description (a trailing
  `YYYYMMDD-HHMMSS` stamp ignored; by its ref when it has none), e.g. a plain
  TabPFN-4 submission, placed the same way.

`benchmark` writes `<home>/kaggle-benchmark-<N>.md` and `.csv` from the newest
`kaggle.json` of each competition under `<home>/runs` whose run had a budget of
N experiments (default 40), so a quick test does not replace a full run. Next
to Kaggle's scores it puts the account's earlier plain TabPFN-4 submission
(`REFERENCE`), the cross-validation scores and Autofit agent cost from the
scenario's `result.json`, and the wall time from the Claude under test's first
message (its transcript) to the submission.

Uses the Kaggle CLI through `uvx`, with the account it is logged in to. Stdlib only.
"""

from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Iterator
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch import cache_dir  # noqa: E402

COMPETITIONS = Path(__file__).with_name("kaggle") / "competitions.json"
# kaggle 2.x imports six without declaring it.
KAGGLE_CLI = ["uvx", "--with", "six", "kaggle"]
STAMP = re.compile(r"\s*\d{8}-\d{6}$")
# Plain TabPFN-4, the model Autofit builds on: the newest earlier submission
# whose description says so.
REFERENCE = re.compile(r"\bplain TabPFN-4(?![\w-])")
PAGES = ("Description", "Evaluation", "data-description", "Winners")
TOPICS = 12  # the most voted forum topics in the sources
REPLIES = 5  # the most voted replies under each
SOLUTION = re.compile(r"\b(solution|place|winning|approach|write-?up)", re.I)
PAUSE = 3  # seconds between Kaggle calls
# Each table is read in one pass; the CSV module needs room for long text fields.
csv.field_size_limit(sys.maxsize)


def kaggle(*args: str) -> str:
    """The Kaggle CLI's output; exits with its error when it fails."""
    out = subprocess.run(
        [*KAGGLE_CLI, *args], capture_output=True, text=True, timeout=3600
    )
    if out.returncode:
        raise SystemExit(f"kaggle {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def competitions() -> dict[str, dict]:
    """The Kaggle competitions, by key."""
    return json.loads(COMPETITIONS.read_text())


def leaderboard_path(slug: str) -> Path:
    """Where `leaderboards` keeps `slug`'s private leaderboard."""
    return cache_dir() / "data" / "kaggle" / "leaderboards" / f"{slug}.csv"


def rows(path: Path) -> Iterator[dict[str, str]]:
    """The rows of a Meta Kaggle table, as dicts."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def build_leaderboards() -> None:
    """Writes every competition's private leaderboard from Meta Kaggle."""
    # Meta Kaggle may spell a slug in another case; files take ours.
    slugs = {c["slug"].lower(): c["slug"] for c in competitions().values()}
    meta = cache_dir() / "data" / "kaggle" / "meta-kaggle"
    meta.mkdir(parents=True, exist_ok=True)
    for table in ("Competitions.csv", "Teams.csv", "Submissions.csv"):
        if not (meta / table).exists():
            kaggle(
                "datasets",
                "download",
                "kaggle/meta-kaggle",
                "-f",
                table,
                "-p",
                str(meta),
            )
    ids = {
        r["Id"]: slugs[r["Slug"].lower()]
        for r in rows(meta / "Competitions.csv")
        if r["Slug"].lower() in slugs
    }
    missing = set(slugs.values()) - set(ids.values())
    if missing:
        raise SystemExit(f"not in Meta Kaggle: {', '.join(sorted(missing))}")
    teams = {
        r["PrivateLeaderboardSubmissionId"]: (ids[r["CompetitionId"]], r)
        for r in rows(meta / "Teams.csv")
        if r["CompetitionId"] in ids
        and r["IsBenchmark"] != "True"
        and r["PrivateLeaderboardRank"]
        and r["PrivateLeaderboardSubmissionId"]
    }
    boards: dict[str, list[tuple[int, str, float]]] = {s: [] for s in ids.values()}
    for r in rows(meta / "Submissions.csv"):
        if r["Id"] in teams and r["PrivateScoreFullPrecision"]:
            slug, team = teams[r["Id"]]
            score = float(r["PrivateScoreFullPrecision"])
            boards[slug].append(
                (int(team["PrivateLeaderboardRank"]), team["TeamName"], score)
            )
    for slug, board in boards.items():
        path = leaderboard_path(slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Rank", "TeamName", "Score"])
            writer.writerows(sorted(board))
        print(f"{slug}: {len(board)} teams → {path}")
    shutil.rmtree(meta)


def sources_path(slug: str) -> Path:
    """Where `sources` keeps `slug`'s raw research."""
    return cache_dir() / "data" / "kaggle" / "sources" / f"{slug}.md"


class _Text(HTMLParser):
    """Kaggle's post HTML as plain Markdown: paragraphs, list items, links."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.href: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in ("p", "br", "div", "tr", "pre"):
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in ("h1", "h2", "h3", "h4"):
            self.parts.append("\n**")
        elif tag == "a":
            self.href = dict(attrs).get("href")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("h1", "h2", "h3", "h4"):
            self.parts.append("**\n")
        elif tag == "a" and self.href:
            self.parts.append(f" ({self.href})")
            self.href = None

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def markdown(post: str) -> str:
    """A post's HTML as Markdown text."""
    parser = _Text()
    parser.feed(html.unescape(post))
    text = re.sub(r"[ \t\xa0]+", " ", "".join(parser.parts))
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def kaggle_json(*args: str) -> list[dict]:
    """A Kaggle CLI command's JSON output, a few seconds after the last call."""
    time.sleep(PAUSE)
    text = kaggle(*args, "--format", "json")
    if "[" not in text:
        return []
    # Paged commands print "Next Page Token = …" after the JSON.
    return json.JSONDecoder().raw_decode(text, text.index("["))[0]


def write_sources(comp: dict) -> Path:
    """Writes the raw research of one competition and returns its path."""
    slug = comp["slug"]
    pages = {
        p["name"]: p["content"]
        for p in kaggle_json("competitions", "pages", "list", "--content", slug)
    }
    topics: list[dict] = []
    for page in range(1, 6):
        batch = kaggle_json("competitions", "topics", "list", "-p", str(page), slug)
        topics += batch
        if len(batch) < 20:
            break
    by_votes = sorted(topics, key=lambda t: -t["votes"])
    solutions = [t for t in by_votes if t["votes"] and SOLUTION.search(t["title"])]
    chosen = list({t["id"]: t for t in solutions + by_votes}.values())[:TOPICS]
    url = f"https://www.kaggle.com/competitions/{slug}"
    lines = [
        f"# {comp['title']}: research sources",
        "",
        f"From {url}, fetched {datetime.now():%Y-%m-%d} with the Kaggle CLI: the",
        "competition's pages, and its most voted forum topics (solution write-ups",
        f"first), each with its {REPLIES} most voted replies.",
    ]
    for name in PAGES:
        if pages.get(name):
            lines += ["", f"## {name}", "", markdown(pages[name])]
    lines += ["", "## Forum topics"]
    for topic in chosen:
        messages = kaggle_json(
            "competitions",
            "topic-messages",
            slug,
            str(topic["id"]),
            "-s",
            "top",
            "-n",
            str(REPLIES + 1),
        )
        lines += [
            "",
            f"### {topic['title']} ({topic['votes']} votes)",
            "",
            f"{url}/discussion/{topic['id']}",
        ]
        for i, message in enumerate(messages):
            label = "Post" if i == 0 else f"Reply ({message['votes']} votes)"
            lines += ["", f"**{label}:**", "", markdown(message["content"])]
    path = sources_path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def build_sources(keys: list[str]) -> None:
    """Writes the sources of the named competitions, or all, that have none yet."""
    comps = competitions()
    unknown = [key for key in keys if key not in comps]
    if unknown:
        raise SystemExit(f"unknown {', '.join(unknown)}; keys: {', '.join(comps)}")
    for key in keys or comps:
        if sources_path(comps[key]["slug"]).exists():
            print(f"{key}: sources exist")
            continue
        path = write_sources(comps[key])
        print(f"{key}: {path.stat().st_size // 1024} KB → {path}")


def submissions(slug: str) -> list[dict]:
    """This account's recent submissions to `slug`, newest first."""
    text = kaggle("competitions", "submissions", "-c", slug, "--csv")
    # With no submissions, the CLI prints a message and no CSV.
    if "ref," not in text:
        return []
    return [
        {
            "ref": row["ref"],
            "date": row["date"],
            "description": row["description"],
            "status": row["status"].removeprefix("SubmissionStatus."),
            "public": float(row["publicScore"]) if row["publicScore"] else None,
            "private": float(row["privateScore"]) if row["privateScore"] else None,
        }
        for row in csv.DictReader(io.StringIO(text[text.index("ref,") :]))
    ]


def public_leaderboard(slug: str) -> list[float]:
    """The scores on `slug`'s public leaderboard."""
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("competitions", "leaderboard", "-c", slug, "--download", "-p", tmp)
        (archive,) = Path(tmp).glob("*.zip")
        with zipfile.ZipFile(archive) as z:
            (name,) = z.namelist()
            text = z.read(name).decode("utf-8-sig")
    return [float(row["Score"]) for row in csv.DictReader(io.StringIO(text))]


def private_leaderboard(slug: str) -> list[float]:
    """The scores on `slug`'s final private leaderboard, from `leaderboards`."""
    path = leaderboard_path(slug)
    if not path.exists():
        raise SystemExit(f"no {path}: run `uv run python qa/kaggle.py leaderboards`")
    return [float(r["Score"]) for r in rows(path)]


def rank(score: float, scores: list[float], higher_is_better: bool) -> int:
    """The place `score` would take among `scores`, ties sharing the better place."""
    better = [s for s in scores if (s > score if higher_is_better else s < score)]
    return len(better) + 1


def scores(folder: Path) -> dict:
    """Kaggle's scores for the scenario in `folder`, saved as `kaggle.json`."""
    comp = competitions()[folder.name.removeprefix("kaggle-")]
    slug, higher = comp["slug"], comp["higher_is_better"]
    run = json.loads((folder.parent / "run.json").read_text())
    # Kaggle gives UTC dates without a zone; run.json's has one.
    since = datetime.fromisoformat(run["started"]).replace(tzinfo=None)

    every = submissions(slug)
    ours = [s for s in every if datetime.fromisoformat(s["date"]) >= since]
    earlier: dict[str, dict] = {}
    for s in every:
        if s not in ours and s["status"] == "COMPLETE":
            # A submission without a description goes by its ref.
            key = STAMP.sub("", s["description"]) or f"submission {s['ref']}"
            earlier.setdefault(key, s)
    public, private = public_leaderboard(slug), private_leaderboard(slug)

    def place(s: dict) -> dict:
        return s | {
            "public_rank": {
                "rank": rank(s["public"], public, higher),
                "teams": len(public),
            },
            "private_rank": {
                "rank": rank(s["private"], private, higher),
                "teams": len(private),
            },
        }

    scored = [s for s in ours if s["status"] == "COMPLETE"]
    result = {
        "competition": slug,
        "metric": comp["metric"],
        "higher_is_better": higher,
        "budget": run["kaggle_budget"],
        "submissions": ours,
        "submission": place(scored[0]) if scored else None,
        "earlier": {d: place(s) for d, s in earlier.items()},
    }
    (folder / "kaggle.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def top_pct(place: dict) -> float:
    """A leaderboard place as the percentage of teams at or above it."""
    return round(100 * place["rank"] / place["teams"], 1)


def reference(earlier: dict[str, dict]) -> tuple[str, dict] | None:
    """The plain TabPFN-4 submission among `earlier`, and its description."""
    plain = [(d, s) for d, s in earlier.items() if REFERENCE.search(d)]
    return max(plain, key=lambda p: p[1]["date"]) if plain else None


def first_number(value: object) -> float | None:
    """A recorded score: the number, or the first number in its text."""
    if isinstance(value, int | float):
        return float(value)
    found = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    return float(found[0]) if found else None


def transcript_dir(cwd: Path) -> Path:
    """Where Claude Code keeps the transcripts of sessions started in `cwd`."""
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return config / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(cwd))


def wall_minutes(folder: Path, submitted: str) -> float | None:
    """Minutes from the Claude under test's first message to the submission."""
    # The working folder moved from `project/` to `user/project/`; runs before
    # `project/` started Claude in the scenario folder itself.
    cwd = next(
        (folder / p for p in ("user/project", "project") if (folder / p).is_dir()),
        folder,
    )
    starts = []
    for path in transcript_dir(cwd).glob("*.jsonl"):
        for line in path.open():
            record = json.loads(line)
            if record.get("type") == "user" and record.get("timestamp"):
                starts.append(record["timestamp"])
                break
    if not starts:
        return None
    first = datetime.fromisoformat(min(starts).replace("Z", "+00:00"))
    # Kaggle gives UTC dates without a zone.
    end = datetime.fromisoformat(submitted).replace(tzinfo=first.tzinfo)
    return round((end - first).total_seconds() / 60)


def benchmark(runs: Path, budget: int) -> list[dict]:
    """The newest scored `kaggle.json` of `budget` experiments per competition."""
    newest: dict[str, Path] = {}
    for path in sorted(runs.glob("*/kaggle-*/kaggle.json")):
        result = json.loads(path.read_text())
        if result["submission"] and result["budget"] == budget:
            newest[path.parent.name.removeprefix("kaggle-")] = path.parent
    entries = []
    for key in competitions():
        if key not in newest:
            continue
        folder = newest[key]
        result = json.loads((folder / "kaggle.json").read_text())
        spec = folder / "result.json"
        qa = json.loads(spec.read_text()) if spec.exists() else {}
        record = qa.get("record", {})
        sub = result["submission"]
        private, public = sub["private_rank"], sub["public_rank"]
        found = reference(result["earlier"])
        ref = found[1] if found else None
        entries.append(
            {
                "competition": key,
                "metric": result["metric"],
                "higher_is_better": result["higher_is_better"],
                "baseline_cv": first_number(record.get("kaggle.baseline-cv")),
                "best_cv": first_number(record.get("kaggle.best-cv")),
                "ensemble_cv": first_number(record.get("kaggle.final-cv")),
                "public_score": sub["public"],
                "public_rank": public["rank"],
                "public_teams": public["teams"],
                "private_score": sub["private"],
                "private_rank": private["rank"],
                "private_teams": private["teams"],
                "private_top_pct": top_pct(private),
                "reference": found[0] if found else None,
                "reference_private_score": ref["private"] if ref else None,
                "reference_private_rank": ref["private_rank"]["rank"] if ref else None,
                "reference_private_top_pct": top_pct(ref["private_rank"])
                if ref
                else None,
                "llm_cost_usd": qa.get("llm_cost_usd"),
                "wall_minutes": wall_minutes(folder, sub["date"])
                if sub.get("date")
                else None,
                "run": folder.parent.name,
            }
        )
    return entries


def cell(value: object, fmt: str = "") -> str:
    """A table cell: the value, or a dash when there is none."""
    return "–" if value is None else format(value, fmt)


def write_benchmark(entries: list[dict], budget: int) -> Path:
    """Writes `kaggle-benchmark-<budget>.md` and `.csv`; returns the .md."""
    home = cache_dir()
    with (home / f"kaggle-benchmark-{budget}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    md = [
        "# Autofit Kaggle benchmark",
        "",
        f"Each competition's newest scored run of {budget} experiments. Rank: where",
        "the submission's score would place on the final private leaderboard.",
        "TabPFN-4: the account's newest earlier submission described as `plain",
        "TabPFN-4`, placed the same way. CV: on Autofit's own folds and metric, from",
        "`result.json`. Agent cost: Autofit's own agent. Wall time: from the first",
        "message to the Kaggle submission.",
        "",
        "| Competition | Metric | Baseline CV | Best CV | Ensemble CV"
        " | Kaggle public | Kaggle private | Private rank | Top %"
        " | TabPFN-4 private | Its rank | Its top % | Agent cost (USD)"
        " | Wall time (min) | Run |",
        "|" + " --- |" * 15,
    ]
    for r in entries:
        ref = r["reference_private_score"] is not None
        md.append(
            "| "
            + " | ".join(
                [
                    r["competition"],
                    f"{r['metric']} {'↑' if r['higher_is_better'] else '↓'}",
                    cell(r["baseline_cv"], ".6g"),
                    cell(r["best_cv"], ".6g"),
                    cell(r["ensemble_cv"], ".6g"),
                    cell(r["public_score"]),
                    cell(r["private_score"]),
                    f"{r['private_rank']}/{r['private_teams']}",
                    cell(r["private_top_pct"]),
                    cell(r["reference_private_score"]),
                    f"{r['reference_private_rank']}/{r['private_teams']}"
                    if ref
                    else "–",
                    cell(r["reference_private_top_pct"]),
                    cell(r["llm_cost_usd"], ".2f"),
                    cell(r["wall_minutes"]),
                    r["run"],
                ]
            )
            + " |"
        )
    mean = sum(r["private_top_pct"] for r in entries) / len(entries)
    md += [
        "",
        f"Mean private top %: Autofit {mean:.1f} over {len(entries)} of "
        f"{len(competitions())} competitions.",
    ]
    refs = [r for r in entries if r["reference_private_score"] is not None]
    if refs:
        ref_mean = sum(r["reference_private_top_pct"] for r in refs) / len(refs)
        own = sum(r["private_top_pct"] for r in refs) / len(refs)
        # How far Autofit is ahead, in the metric's own direction.
        ahead = [
            (r["private_score"] - r["reference_private_score"])
            * (1 if r["higher_is_better"] else -1)
            for r in refs
        ]
        better, worse = sum(a > 0 for a in ahead), sum(a < 0 for a in ahead)
        md += [
            f"On the {len(refs)} with a TabPFN-4 submission: mean private top %"
            f" Autofit {own:.1f}, TabPFN-4 {ref_mean:.1f}; Autofit's private score"
            f" is better on {better} and worse on {worse}.",
        ]
    costs = [r["llm_cost_usd"] for r in entries if r["llm_cost_usd"] is not None]
    if costs:
        md.append(f"Autofit agent cost: {sum(costs):.2f} USD in all.")
    path = home / f"kaggle-benchmark-{budget}.md"
    path.write_text("\n".join(md) + "\n")
    return path


def main() -> None:
    """Runs the command the command line names."""
    match sys.argv[1:]:
        case ["leaderboards"]:
            build_leaderboards()
        case ["sources", *keys]:
            build_sources(keys)
        case ["scores", folder]:
            result = scores(Path(folder).expanduser().resolve())
            print(json.dumps(result, indent=2))
        case ["benchmark", *budget] if len(budget) <= 1:
            n = int(budget[0]) if budget else 40
            entries = benchmark(cache_dir() / "runs", n)
            if not entries:
                raise SystemExit(f"no scored kaggle.json of {n} experiments yet")
            print(write_benchmark(entries, n).read_text())
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

# Autofit QA

Live tests of Autofit the way a user meets it: a real Claude Code with this
checkout's plugin, on real data, with the real TabPFN API.
- A Claude Code session you run (the orchestrator) gives each scenario to a
  subagent.
- The subagent plays the user in a second Claude Code (the *Claude under
  test*), checks what happens, and records the results.
- The orchestrator then writes a report.

The unit tests in `tests/` fake Claude and TabPFN. This doesn't, so it costs
money and does not run in CI.

## Running it

In Claude Code, from the repository root, use `/autofit-qa`:

    /autofit-qa smoke
    /autofit-qa leakage steering
    /autofit-qa full
    /autofit-qa kaggle-amazon-access
    /autofit-qa with Rex, open a new pane, run Autofit there and test it by training a model on Titanic; check how it works with permissions turned off

The orchestrator drives the terminal with the tool you use. It knows Rex, Herdr
and tmux (notes in `drivers/`). For another tool, it reads that tool's help and
says in the report how it drove it. If you don't name a tool, it detects one, or
asks.

You need:
- `claude` on PATH and logged in;
- a TabPFN token: sign in once with `autofit login` (it saves
  `~/.autofit/login_token`). `TABPFN_TOKEN` works too, but only if the panes your
  terminal tool opens inherit it;
- one of the terminal tools;
- `uv`;
- for the Kaggle scenarios: the Kaggle CLI logged in (`~/.kaggle`), and the
  competitions' rules accepted on kaggle.com.

## Kaggle scenarios

`kaggle-<key>` runs one competition of `kaggle/competitions.json`, `kaggle` runs
all of them; `full` leaves them out. Each is `kaggle/scenario.md` filled in with the
competition. The user gives Claude the competition's link and their notes on it
(`competition-notes.md`), asks for Autofit with the gist of the notes, takes the
recommended answers with a budget of 40 (one fold on the large tables), and has
Claude submit once the fit ends. The competition's target, metric and files
in the spec are for the checks, never for Claude.

A competition with more than one table, or with rows that are not independent,
adds optional keys to its entry: `tables` (each lookup table's name as Autofit
should get it, its file and key, and `"optional": true` for one Claude may
leave out), `folds` (`time` with the holdout period, or `group` with the
column), `predict_rows` (what Claude predicts, when it is not `test_file` as it
is), `autofit_metric` (wording of its own for the metric), and `checks` and
`records` (more Expect and Record lines). The scenario then checks that the
tables reach Autofit with `--table` instead of being joined beforehand, that
the experiments join them inside the folds, and how the folds were built; the
user picks the time or grouped rows answer. `prepare.py` refuses an unknown
key or fold kind.

The notes are checked in, as `kaggle/notes/<key>.md`, so research does not vary
between runs: a few bullets per competition with the task, its magic feature
if it has one, and any data quirk big enough to change the features. Nothing
more, so the benchmark still shows what feature engineering Autofit finds on its
own. They were written from the raw
research that `uv run python qa/kaggle.py sources` fetches with the Kaggle CLI
into `~/autofit-qa/data/kaggle/sources/`: the competition's description,
evaluation, data and winners pages, and its 12 most voted forum topics, solution
write-ups first, each with its 5 most voted replies. To change a brief, edit it
and commit; the report says when a run's notes differ from the last run's.

Each records its cross-validation scores and, from `kaggle.py scores`, Kaggle's
public and private scores, where they would place on the public and final
private leaderboards, and earlier submissions on your account (a plain TabPFN-4
submission of your own, say) for reference. The report compares each competition
with its last run.

`prepare.py --kaggle-budget 5` makes a quick test of them (40 by default). The
benchmark collects the newest scored run of each competition with one budget:

    uv run python qa/kaggle.py benchmark        # 40 experiments; `benchmark 5` for quick tests

It writes `kaggle-benchmark-<budget>.md` and `.csv` in `~/autofit-qa`. Per
competition:
- the baseline, best experiment and final ensemble CV scores, from
  `result.json`;
- Autofit's public and private scores, private rank and top %;
- the same for the account's newest earlier submission described as
  `plain TabPFN-4` (`REFERENCE` in `kaggle.py`); a competition without one
  leaves these columns empty, so submit plain TabPFN-4 predictions with that
  description first to compare against it;
- the Autofit agent cost, and the wall time from the first message to the
  submission.

Below the table: the mean private top % of each, and on how many competitions
Autofit's private score beats plain TabPFN-4's. Kaggle's CLI gives only
the public leaderboard, so run `uv run python qa/kaggle.py leaderboards` once
first: it builds the private leaderboards from Meta Kaggle (a 3.7 GB download
it deletes after).

The Claude under test gets a `kaggle` command on its PATH (`kaggle/bin/kaggle`,
which runs the CLI through `uvx`), as a user with the Kaggle CLI installed has.

Each Kaggle run starts from scratch: the user asks Claude not to use earlier
Autofit sessions or submissions, and Autofit sees only the scenario's own
sessions.

## Cost and safety

The orchestrator shows you these points and asks before each run.

- **Cost.** Three parts, all on your accounts.
  - Driving: the orchestrator and its subagents read the screen and act at
    every step. This is the largest part.
  - The Claude under test: one Claude Code per scenario, on your login.
  - Autofit: its own agent, and every experiment calls the TabPFN API on your
    token.

  `smoke` takes about 15 minutes. `full` runs all 12 scenarios in parallel, so
  the longest one sets the wall time (about 35 minutes, `multitable`).

  A Kaggle scenario runs 40 experiments, for about 20 minutes to two hours.
  All Kaggle scenarios start together, so the longest one sets the wall time
  (up to 2.5 hours for `kaggle`).
- **What the Claude under test does.** It downloads public datasets (GitHub,
  OpenML), writes and runs Python in the run folder, and sends those tables to
  the TabPFN API. It runs without your settings, CLAUDE.md or memory, without
  the environment of the Claude Code that started the terminal, and with this
  checkout's Autofit, never an installed copy.
- **Kaggle.** A Kaggle scenario's Claude under test downloads the competition
  with your Kaggle login and submits to it under your account: a late
  submission, which uses one of the day's submissions and shows in your
  submission list.
- **Permissions.**
  - **`auto`** (the default): Claude Code's auto mode. A classifier approves
    the Claude under test's tool calls without asking you, and a permission
    prompt counts as a finding.
  - **`--permissions default`**: brings the normal prompts back, and the
    orchestrator answers them as the user.
  - **`--permissions bypass`**: skips all checks, so the Claude under test runs
    whatever it writes. Use it only in a sandbox, or on a machine and account
    where that is fine. `prepare.py` refuses it unless `AUTOFIT_QA_ALLOW_BYPASS=1`
    is set, and the orchestrator always asks first.
- **Secrets.** Nobody types a token into a pane: the plugin reads the saved
  one. Saved screens and reports show your paths and username, so check them
  before you share a report.
- **Your `autofit` command.** Starting a Claude Code with this checkout's plugin
  points `~/.autofit/bin/autofit` at this checkout's install (the last session
  started wins). After a run, the `autofit` in your shell runs this checkout's
  code until you start a Claude Code with the installed plugin again.
- **Panes.** Each Claude under test runs in Claude Code's fullscreen layout,
  the one the Autofit sidebar needs, in a pane of at least 144x40. The
  orchestrator opens them minimized in its own tab where the tool allows it
  (Rex), else up to four in a tab, as many as the tab's size allows. They
  stay open at the end so you can scroll back through them, and each keeps its
  Claude Code and Autofit processes running until it is closed. The
  orchestrator offers to close them all.
- **Disk.** Runs stay in `~/autofit-qa/runs/` until you delete them. A `full`
  run takes about 500 MB, mostly `large`'s `sessions/*/train.pkl` and CSVs.
  A Kaggle scenario keeps the competition's files in its folder, up to several
  hundred MB for the large ones. With lookup tables, every experiment's
  `pipeline.pkl` holds them too: 2 to 4 GB for Recruit and Home Depot.
  Comparisons need only `run.json`, `*/scenario.md` and `*/result.json`, so
  the rest can go once the report is written.

## Layout

| Path | What it is |
| --- | --- |
| `scenarios/*.md` | what to set up, what the user does, what to expect and record |
| `drivers/*.md` | one terminal tool: detect it, open and size a pane, the `pane` file |
| `screen.sh` | state, settle, say, keys, tail and save, with any tool, from a scenario's `pane` file |
| `datasets.json`, `fetch.py` | datasets that need preparing (URL, sha256, holdout share), and their download |
| `prepare.py` | the run folder, each scenario's data and `claude-under-test.sh`, `run.json` |
| `kaggle/` | the Kaggle competitions, and the scenario each of them fills in |
| `kaggle.py` | Kaggle scores and leaderboard ranks of a Kaggle scenario's submission, the private leaderboards, the benchmark |
| `autofit.sh` | the checkout's `autofit` CLI on one scenario's sessions |
| `watch.sh` | waits until a fit of the run needs its driver: it ended, waits for a decision, paused, or failed |
| `report.py` | `--check` a scenario's `result.json` against its spec; `report.md` for a run |

A run lives in `~/autofit-qa/runs/<UTC time>-<tool>/` (or under
`$AUTOFIT_QA_HOME`):

    run.json                  commit, dirty, plugin folder and version, Claude Code, tool, OS, permissions, layout, smallest pane (columns, rows)
    report.md
    <scenario>/
      scenario.md             the spec as it ran
      claude-under-test.sh    the clean launch: run it in any pane
      pane                    which pane, and the tool's commands for screen.sh
      result.json             each check by ID: pass, fail, unclear or skipped, with evidence
      screens/  sessions/
      user/project/           the working folder of the Claude under test: its data, downloads, reports

The Claude under test starts in `user/project/`. `user/` holds nothing else, so
the harness files (`pane`, `scenario.md`, `screens/`) are neither in its way nor
in what `ls ..` shows it. A scenario's "working folder" is `user/project/`. Its
transcripts are under `~/.claude/projects/`, in the folder named after
`user/project/`'s path, with each character other than a letter or digit as
`-`.

Every check and recorded value has a stable ID (`smoke.start-gate`,
`smoke.holdout-autofit`), so `report.py` can compare runs check by check, even
when they were made by different people with different tools.
- A check missing from a result shows as `not recorded`, never as a pass.
- Next to each change, the report names the setup differences: commit, Claude
  Code, tool, permissions, layout, a changed spec.
- To compare with someone else's run, ask them for its `run.json`,
  `*/scenario.md` and `*/result.json`, then run
  `uv run python qa/report.py <your run> --against <their run>`.

## Writing a scenario

A scenario is a short spec in plain language, with no terminal commands:

```markdown
---
dataset: titanic           # a key of datasets.json, or openml-<id> when Claude fetches the data
files: [titanic.csv]       # copied into the working folder; [] when Claude fetches the data
minutes: 20                # how long it should take
---
# Name: what it is about

## Intent
What this proves, in a paragraph.

## Data
The facts the checks rely on: rows, columns, the repeats or leaks in it.

## As the user
Numbered steps in plain words: what the user asks, how they answer questions
(the recommended option unless said otherwise), when they wait.

## Expect
- **`name.check-id`**: the behavior, and where the evidence comes from
  (the screen, `status --json`, `recap --json`, a file).

## Record
- **`name.value-id`**: a value to note that is not pass or fail: a duration, a score.
```

`smoke` is `smoke.md`, and `full` is every file here.

Data:
- The easiest data comes from OpenML: the user asks Claude to fetch it ("Get
  <name> from OpenML (id <n>) and …"). An OpenML id and version never change, so
  the checks can rely on its rows and columns.
- Data that needs preparing (a holdout split) goes in `datasets.json` with a URL
  and its sha256, never in the repository.

Keep budgets small (3 to 7 experiments). Judge behavior, not wording. Once an ID
has been used, keep it: rename it only if its meaning changes, since the report
compares runs by ID. `tests/test_qa.py` checks the format.

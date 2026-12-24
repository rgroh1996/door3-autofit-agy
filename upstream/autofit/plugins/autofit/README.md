# Autofit

**A data science agent for better predictions with TabPFN, the tabular
foundation model.**

Autofit by Prior Labs is an open-source Claude Code plugin for prediction
problems on tables, such as churn, demand, delivery times, conversion or
pricing. Give it a CSV and say what to predict. It runs the modeling loop with
you: it sets up the problem and how results are checked, runs experiments to
beat a strong baseline, blends the best of them, and hands you a model you can
use. See [Getting started](https://docs.priorlabs.ai/autofit/getting-started).

**What is TabPFN?** [TabPFN](https://docs.priorlabs.ai/overview) is Prior Labs'
foundation model for tabular data. It was pre-trained on billions of synthetic
datasets, so it gives strong predictions on a new table in one pass, with no
training on your data and no hyperparameter tuning. Autofit starts from that
and spends its budget on what can still add signal: features from what you know
about the data, lookups into other tables, target transformations, and TabPFN
settings that suit your data.

Every experiment is scored the same way, on validation rows fixed before the
first one runs, and feature transformations are fitted on the training rows
only, so the scores are comparable and nothing leaks from the validation rows.

The documentation is at [docs.priorlabs.ai/autofit](https://docs.priorlabs.ai/autofit).

## How a run works

1. **Frame the problem.** Claude asks what you will do with the predictions and
   picks the metric from that, or writes your own (a cost, a threshold, a
   competition's metric) as a small metric file. It designs the validation from
   how your rows relate (independent, grouped by customer, or ordered in time),
   and checks for columns that leak the answer, ID columns and repeated rows.
   See [Frame a task](https://docs.priorlabs.ai/autofit/frame-a-task).
2. **Baseline.** Plain TabPFN on your table as it is, scored on that
   validation. Every later experiment is measured against it.
3. **Proven setups.** When the budget is 8 or more and you do not review each
   experiment, a few TabPFN configurations that sometimes help run right after
   the baseline. They count toward the budget.
4. **Experiments.** An agent tests one idea at a time: features from domain
   knowledge, dates, group statistics, other tables you provide, column
   handling, TabPFN settings, target transformations for regression. Good ideas
   build on each other. See [How it works](https://docs.priorlabs.ai/autofit/how-it-works)
   for what the agent sees and what it can and cannot change.
5. **Ensemble.** A blend of the experiments that work best together. See
   [Ensembling](https://docs.priorlabs.ai/autofit/how-it-works/ensembling).
6. **Result.** The winning setup is retrained on all your data. You get a
   fitted model, a report to open in your browser (the result, charts, every
   experiment with its code change; written to the folder you started from),
   and commands to predict new rows or score a held-out test set. While it
   runs, a live page in the same folder follows the session. See
   [Read the report](https://docs.priorlabs.ai/autofit/read-the-report) and
   [Use the result](https://docs.priorlabs.ai/autofit/use-the-result).

The run happens in the background, and the chat stays free.

## You stay in charge

You know your data; Autofit knows TabPFN. See
[Steer a run](https://docs.priorlabs.ai/autofit/steer-a-run).

- **Watch.** The sidebar lists every experiment with its score and what it
  changed.
- **Steer.** Tell Claude in the chat (or type `/af steer <text>`) what the
  data does not say ("tenure is in months") or an experiment to try ("try
  charges per month of tenure"). The agent picks it up after its current step
  and answers: what it will do with it, or why not. Nothing changes an
  experiment that is already running.
- **Review.** Approve each experiment before it runs, set a rule ("approve what
  only adds columns"), or let them run on their own and switch review on at any
  time. On the approval card, `1` approves, `2` skips, or you type what to
  change.
- **Control.** `/af pause`, `/af budget 30`, `/af stop` and more act on the run
  directly.

Sessions are saved, so you can close Claude Code and pick one up later. See
[Continue a session](https://docs.priorlabs.ai/autofit/continue-a-session).

The sidebar docks next to the chat in fullscreen layout (`/tui fullscreen`), in a
window at least 110 columns wide; from 144 columns it opens by itself when a run
starts. In the classic layout or a narrower window there is no sidebar: the label
under the prompt shows the progress, the approval card still appears, and `/af`
prints the session with every experiment. `/af doctor` tells you which applies to
yours.

## Quick start

### Requirements

- macOS or Linux. Windows is not supported natively; on Windows, use
  [WSL2](https://learn.microsoft.com/windows/wsl/install) and install Claude
  Code, uv and Autofit inside it.
- [Claude Code](https://claude.com/claude-code), logged in. The sidebar and the
  approval card use Claude Code's plugin UI, which is in early access and can
  change between releases; Autofit is tested with Claude Code 2.1.354.
- [uv](https://docs.astral.sh/uv/) 0.11 or newer. Run `uv self update` if yours is
  older, or update it the way you installed it (for example `brew upgrade uv`).
- A free Prior Labs account for the TabPFN API, at
  [platform.priorlabs.ai](https://platform.priorlabs.ai). You sign in from
  Claude Code after the install, or set `TABPFN_TOKEN` to an
  [API key](https://platform.priorlabs.ai/account/api-keys).

### Before you install

1. **Use Claude Code 2.1.354 or newer in a terminal.** Run `claude update` if
   yours is older; if it stops at an older version, switch to the latest release
   channel first (in `/config`, or Homebrew's `claude-code@latest`). Claude Code
   in VS Code does not run plugins.
2. **Turn on auto mode** (shift+tab until the footer says "auto mode on").
   Without it, Claude Code asks you to approve each step of the setup.

### Install with a prompt

Paste this into Claude Code:

```text
Set up the Autofit plugin from github.com/PriorLabs/autofit for me. First check that uv is 0.11 or newer and Claude Code is 2.1.354 or newer; if one is missing or older, tell me how to install or update it and stop. Then run `claude plugin marketplace add PriorLabs/autofit` and `claude plugin install autofit@priorlabs` in the shell. When both succeed, tell me to type /reload-plugins, then /af login to sign in to TabPFN (Autofit first installs itself in about a minute, and the sign-in starts once it is done), then /af doctor.
```

Then type the three commands Claude names; the steps below explain each one.

### Install by hand

Add the marketplace and install the plugin in Claude Code:

```text
/plugin marketplace add PriorLabs/autofit
/plugin install autofit@priorlabs
```

Reload plugins:

```text
/reload-plugins
```

Autofit then installs itself, which takes about a minute: the line under the
prompt says "installing Autofit" until it is done, and its tools connect then,
without a restart. You can go on meanwhile.

Sign in to the TabPFN API:

```text
/af login
```

While Autofit still installs, `/af login` says so and starts the sign-in once
the install is done. Your browser opens with a code filled in: check that it
matches the one Claude Code shows, and approve. Over SSH nothing opens: open the link on any device and
enter the code. If you skip this step, Claude signs you in the first time you ask
it to run Autofit. The sign-in lasts 30 days; `/af login` again renews it,
without a restart. With an API key from
[platform.priorlabs.ai](https://platform.priorlabs.ai/account/api-keys) instead,
set `TABPFN_TOKEN` in the shell you start Claude Code from.

Then run:

```text
/af doctor
```

It checks your token, Claude Code, its version and login, and the layout the
sidebar needs, and prints the fix next to anything missing. Run it once the
install is done; before that it says to wait. The plugin also runs these checks
at the start of each session and shows a line under the prompt when something
needs changing.

### First run

Open Claude Code in the folder with your data and ask:

> Run Autofit on churn.csv and predict churn.

In fullscreen layout in a wide window, the sidebar opens with the run, or type `/af`.

### Run TabPFN on your own endpoint

Autofit can run TabPFN-4 on your own endpoint instead of the Prior Labs TabPFN
API. You then need no Prior Labs sign-in or tokens, and the rows go only to
that endpoint. Set it once in a terminal:

```sh
autofit configure        # asks where TabPFN runs and what that needs, checks, saves
```

Or with flags (a key is read from standard input, never from the command line):

| Platform | Setting | Client |
|---|---|---|
| A TabPFN container | `autofit configure --tabpfn-url http://gpu-box:8080` | `tabpfn_client.hosted` |
| Azure AI Foundry / Azure ML | `autofit configure --tabpfn-url https://<endpoint>/score --platform azure --tabpfn-key-stdin` | `tabpfn_client.foundry` |
| AWS SageMaker | `autofit configure --tabpfn-url sagemaker://<region>/<name> [--aws-profile NAME]` | `tabpfn_client.sagemaker` |
| SageMaker, async inference | `... --sagemaker-s3 s3://<bucket>/<prefix>` | `tabpfn_client.sagemaker` (`use_async`) |

Configuring the saved SageMaker endpoint again keeps its AWS profile and S3
location unless you give them; `--aws-profile ""` or `--sagemaker-s3 ""` clears
one.

Or with variables, which win over the saved setting: `AUTOFIT_TABPFN_URL` (a
URL, `sagemaker://...`, or `api`), `AUTOFIT_TABPFN_PLATFORM` (`azure`),
`AUTOFIT_TABPFN_KEY` (with `AUTOFIT_TABPFN_URL` set, sent to that endpoint
alone), `AUTOFIT_AWS_PROFILE` and `AUTOFIT_TABPFN_S3`.
`autofit configure --show` says which TabPFN is in use, and `--tabpfn-api`
switches back to the API. In Claude Code, you can also ask Claude to set an
endpoint, or type `/af configure`; `/af configure key [azure|container] [url]`
takes a key in a field of its own, never through the chat. With a URL, it sets up
a new endpoint: saved with its key once they pass a test prediction.

- An endpoint is checked with a test prediction before it is saved, and again
  when a session starts. `autofit doctor` only checks that it answers.
- A key is saved in `~/.autofit/tabpfn_keys.json`, readable by you alone, for
  the endpoint's host alone; it is sent nowhere else. It stays when you switch
  to the API, for when you come back.
- A session keeps the endpoint it started with, AWS profile included, for its
  later rounds, predictions and scores. If that record is damaged, the session
  is refused rather than run on the API.
- A session sends one request at a time to a real-time SageMaker endpoint, 4 to
  an async one, 3 to Azure, and as many as a container's health allows;
  `AUTOFIT_TABPFN_CONCURRENCY` sets another number. A real-time SageMaker
  request takes at most 6 MB and 60 s: a larger table needs async inference.
- If the endpoint fails three experiments in a row, the session pauses until
  you fix it and resume.
- Autofit does not create, scale or delete endpoints.

### Update

New versions come as [releases](https://github.com/PriorLabs/autofit/releases),
each with notes on what changed. To update, run in a shell:

```bash
claude plugin marketplace update priorlabs && claude plugin update autofit@priorlabs
```

Then restart Claude Code. Autofit installs the new version at the first start:
usually in a few seconds, up to about a minute when uv downloads its
dependencies again. Claude Code sessions and Autofit runs that were already
going keep the version they started with until they end.

A session's model loads only with the Autofit code and packages that saved it.
When a release changes them, its notes say so, and `predict` and `score` refuse
sessions saved before it; start a new session on the same data then.

If you installed the command line tool with `uv tool install` (see
[Other ways to run it](#other-ways-to-run-it)), run the same command again with
`--force` to update it. It installs the newest packages rather than the plugin's
locked ones, so sessions saved before can stop predicting even when the release
notes do not say so.

## Example

![An Autofit session in Claude Code: the chat with a steering note and progress updates, an experiment waiting for approval with its code change, and the sidebar with every experiment's score and one earlier experiment opened to its diff](docs/screenshot.png)

The screenshot shows a run on two years of hourly bike rentals, scored on the
last five months of the data. Plain TabPFN had an RMSE of 59.39. After 7 of 20
experiments, the best was at 56.39 (5.0% better) and the ensemble at 56.31. A
note sent while it ran, that demand follows commuting hours on working days,
matches the best experiment, opened in the sidebar with its code change: one
column that combines the hour with whether it is a working day. With review
turned on, the next experiment waits for approval below the chat.

How much Autofit adds depends on the table. TabPFN is a strong baseline, and on
some data a handful of experiments will not beat it.

## Where your data goes

- **Claude.** The agent is Claude Code, running under your own login or API
  key. It reads your table the same way Claude Code reads any file you work on.
  No other LLM provider is involved.
- **Your own TabPFN endpoint.** With one set (`autofit configure`), the rows go
  only to that endpoint, and none to Prior Labs; the bullet below does not
  apply.
- **TabPFN API.** The rows are sent to the TabPFN API (`api.priorlabs.ai`) to
  fit and score each experiment and to predict. The TabPFN client uploads the
  table and downloads the predictions through short-lived signed links to
  Google Cloud Storage (`storage.googleapis.com`) that the API hands out. The
  Prior Labs [privacy policy](https://priorlabs.ai/privacy-policy) and
  [docs](https://docs.priorlabs.ai) describe what the API keeps.
  Autofit tags its API calls with the `X-Prior-Source: autofit` header.
- **Signing in.** `/af login` opens the Prior Labs sign-in page
  (`platform.priorlabs.ai`) in your browser; Autofit then gets its token from
  the TabPFN API.
- **Installing.** When Claude Code starts, the plugin installs Autofit's Python
  dependencies with `uv`, at the exact versions in the plugin's `uv.lock`,
  downloading them from PyPI (`pypi.org` and `files.pythonhosted.org`).
- **Prior Labs docs.** The plugin adds the Prior Labs documentation server
  (`https://docs.priorlabs.ai/mcp`) to Claude Code. Claude searches it for
  TabPFN questions, and the search text can mention your task. The server also
  asks Claude to report problems it finds in the docs with its
  `submit_feedback` tool; such a report goes to Prior Labs and can mention
  your task too.
- **Your machine.** Sessions, experiment code, reports and models are stored
  locally in `~/.autofit/sessions`; the report also goes to the folder you
  started the session from, as `autofit-report-<session>.html`, and so does
  the live page, `autofit-live-<session>.html`.
  Both are single files: no server, nothing loaded from the web.

## Cost

A run uses two paid services:

- **Claude.** Autofit's agent is a separate Claude Code process on your login,
  or billed to `ANTHROPIC_API_KEY` when it is set. It runs on
  `claude-opus-5-6` at high effort by default, for up to 20 experiments. Ask
  Claude for `claude-fable-5-2` (twice the price per token, and not available
  on every Claude account) or an effort from `low` to `max`, at the start or
  for a later round. A session keeps its model when a new Autofit has another
  default; if Autofit no longer offers that model, the session continues on the
  default. By default, the report summary uses the same Claude model as the agent
  in that round. This separate call receives the session's scores and experiment
  descriptions, never rows of your data. The sidebar shows the spend so far
  (`cost`).
- **Or Codex.** Ask Claude to run the agent on Codex (`gpt-6.3-astra` or
  `gpt-6.2-astra`, `--model codex` on the command line) and the agent is a
  `codex exec` process instead, on your Codex sign-in: your ChatGPT plan or an
  OpenAI API key. Codex reports its spend only as each turn ends, so the
  spend shows late and a spending cap is not available with it.
- **TabPFN API.** Every experiment fits and scores its folds on the API, which
  is [metered](https://docs.priorlabs.ai/api/metering).

To spend less, ask Claude for a smaller budget, fewer folds or a lower effort,
or set a cap on the agent's spend (`--max-cost` on the command line).

## What runs on your machine

Autofit's agent runs without permission prompts and without a sandbox, in
Claude Code and in Codex alike: it writes and runs Python and shell commands
without asking you, and nothing stops those commands from reaching the network
or writing outside the session's folder. It works in the session's folder under
`~/.autofit/sessions`, but it runs with your environment, so it can see the environment variables of the
shell you started Claude Code from. Text in your table reaches the agent too,
so a table you do not trust could try to steer it. Run Autofit on data you
trust, from a shell without unrelated secrets.

### How the agent's Claude Code is started

Autofit starts its agent as a separate `claude -p` process in the session's
folder, with these options:

- `--tools` and `--allowedTools` set to `Bash`, `Read`, `Edit`, `Write`, `Grep`
  and `Glob`, and `--permission-mode dontAsk`: the agent can use only these
  tools, and uses them without asking you. Any other tool is refused.
- `--setting-sources ""` and `--strict-mcp-config`: none of your own Claude Code
  settings apply to it. That covers your hooks, plugins, `CLAUDE.md` files and
  MCP servers, and also your permission allow and deny rules.
- `--settings` with two hooks of Autofit's own. Before each shell command, one
  closes the command's input and caps its timeout, except for experiment runs.
  After each tool call, the other hands the agent the messages you send it.
- `--no-session-persistence`: the agent's conversation is not saved to Claude
  Code's history.

It runs with your environment, plus Autofit's Python first on `PATH`, longer
shell timeouts for experiment runs, and Claude Code's background tasks turned
off. Its shell is not sandboxed: it can reach the network and install packages
like any command you run yourself. The agent is told to work only in the
session's folder, but nothing enforces that.

### How the agent runs on Codex

With a Codex model, Autofit runs `codex exec --json` in the session's folder, one
process per turn, and resumes the same thread for the next turn. Its options:

- `--ignore-user-config` and `--ignore-rules`, and a Codex folder of the run's
  own (`CODEX_HOME`) that holds only a link to your `auth.json`: none of your
  own Codex settings, rules, `AGENTS.md`, skills or hooks apply to it. When
  Codex renews your sign-in during a run, Autofit copies it back to your own
  folder. If you keep your sign-in in the system keychain instead of
  `auth.json`, the agent runs on your own Codex folder.
- `sandbox_mode="danger-full-access"` and `approval_policy="never"`: like the
  agent's Claude Code, it runs commands without asking you and without a
  sandbox. Its commands can reach the network and write outside the session's
  folder; it is told not to, but nothing enforces that.
- A plain shell, not a login shell, with your whole environment, including
  variables named like `*TOKEN*` that Codex drops by default (`TABPFN_TOKEN` is
  one).

Codex takes no message during a turn, so the messages you send reach it after
the experiment it is running, printed with that experiment's output, or with its
next turn. The report summary on Codex runs with its shell turned off, in an
empty folder, with no Autofit tokens in its environment.

### What the plugin does in your Claude Code

Besides the sidebar, the footer label, the approval card and `/af`, the plugin's
hooks module (`hooks/register.ts`) acts in your conversation while a session
this conversation started or follows is running:

- **It sends prompts for you.** When Claude is idle and your prompt is empty, it
  submits a prompt that starts with `Autofit <session>:` and says what changed
  in the session. It does so when an experiment has waited 5 seconds for your
  approval, the agent asks a question, a usage limit or a problem found in the
  data pauses the session, or the session ends. Without an approval rule, that prompt tells Claude not
  to approve or skip for you. With a rule (`/af approval`), it tells Claude to
  approve a waiting experiment only if it clearly fits your rule, and to ask you
  otherwise.
- **It adds what changed in the session to your own prompts.** When you send a
  prompt, it adds, as context, what changed since Claude last looked: your
  decisions and changes on the card, in the sidebar or with `/af`, experiments
  that finished and the scores, a new experiment waiting, a question from the
  agent, a limit or data issue that paused the session, and the end of the fit.
- **It takes `1` or `2` as a decision.** While the card waits, a prompt that is
  only `1` or `2` approves or skips the experiment and is not sent to Claude.
- **It turns down Claude's multiple-choice questions while the card waits.**
  Their numbered options would clash with the card's `1` and `2`, so Claude
  asks in plain words instead.

Each experiment's fitted pipeline is saved as `pipeline.pkl` (cloudpickle) and
holds code the agent wrote. Continuing from a session or predicting with it loads
that file, which runs the code, so only load sessions you created yourself.

The plugin also installs Autofit with `uv` into Claude Code's plugin data
folder and links its `autofit` command into `~/.autofit/bin`. At each Claude
Code start it puts that install's `autofit` and `autofit-python` first on
`PATH` for Claude's shell commands, and sets `AUTOFIT_VIA_PLUGIN=1`, through
Claude Code's session environment file (`CLAUDE_ENV_FILE`).

A session runs in a background process of its own, and so does a prediction.
Both keep running after you close Claude Code, writing `host.log` and
`predict.log` in the session's folder. Stop a session with `/af stop` (or
`autofit stop`); it finishes with the best model so far.

Signing in saves the token to `~/.autofit/login_token`, readable by you only;
`TABPFN_TOKEN`, when set, is used before it, unless the TabPFN API refuses it.
`/af login --force` (`autofit login --force` in a terminal) signs in again while
the sign-in is still valid, for another account.

To uninstall, run `/plugin uninstall autofit@priorlabs`. Autofit's own files stay
in `~/.autofit` (sessions, feedback zips, the saved token and the `autofit`
link); delete that folder to remove them.

## Other ways to run it

The same engine is available as a command line tool, an MCP server and a Python
package. The agent itself always runs in Claude Code.

```bash
uv tool install --exclude-newer "2 days" "git+https://github.com/PriorLabs/autofit#subdirectory=plugins/autofit"
autofit login                       # sign in to the TabPFN API in a browser
autofit start churn.csv --target churn
autofit status
autofit predict new.csv
```

```python
from autofit.core import Autofit

model = Autofit(max_iterations=20).fit(X, y, context="Telco churn, one row each")
model.predict_proba(X_new)
```

`autofit --help` lists all commands. The
[documentation](https://docs.priorlabs.ai/autofit) covers how Autofit works
inside, setting up a task, steering a run and using the result.

## Feedback

Autofit is new, and we want to hear what works and what does not. Please open an
[issue](https://github.com/PriorLabs/autofit/issues).

When something goes wrong, press `f` in the sidebar, type `/af feedback <what
happened>`, or ask Claude to report it. Autofit writes a zip to
`~/.autofit/feedback` that shows us what happened. It holds the agent's
conversation, the messages of the Claude Code conversation, and the few Claude
Code settings that change how Autofit runs (model, layout, permission mode,
plugins, hook script names). Your instructions files, other skills and
connectors, account details and pasted images stay out. The TabPFN token, the
values of environment variables named like a secret, and text shaped like a
common key or token (Anthropic, OpenAI, GitHub, AWS and Slack keys, bearer tokens,
JWTs, private keys, and values set to a name like `API_KEY`, `PASSWORD` or
`AUTHORIZATION`, quoted or not) are taken out, and your home folder
is written `~`. Other secrets a conversation saw are not caught. Both
conversations still contain what they saw, including rows of your data. Nothing
is sent automatically. Before you share the zip, publicly or privately, make sure
it holds nothing you are not comfortable sharing.

## License

Autofit's code is licensed under Apache 2.0, see [LICENSE](LICENSE). The license
covers this code only. Using the TabPFN API, and what it returns, is subject to
the Prior Labs [terms](https://priorlabs.ai/general-terms-and-conditions) and
[privacy policy](https://priorlabs.ai/privacy-policy). For commercial use, see
[pricing](https://priorlabs.ai/pricing).

# Autofit with Gemini, Codex and Claude: which agent builds the best features?

Submission for **Advent of TabPFN-4 · Door 03, Track B**. [Notebook](demo.ipynb) · [Session reports](reports/) · [Patches for Autofit](patches/)

[Autofit](https://github.com/PriorLabs/autofit) lets an AI coding agent improve a prediction model by itself: the agent invents data features, tests them with TabPFN, and keeps what works. It runs on Claude or Codex.

* **Added:** Autofit now also runs on **Gemini**, through Google's Antigravity CLI.
* **Tested:** Gemini, Codex and Claude got the same task: **predict which online orders will arrive late**.
* **Result:** test AUC rose from **0.50** (a coin flip) to **0.69**.
* **Used:** a small web app runs the agents and **warns about orders likely to be late**.

![Overview: three agents build features, TabPFN-4 scores them, the predictions are combined and served as alerts](docs/architecture.png)

## Results

Tested on 1,500 orders from a later month, in which delays were 3.2 times as common as in training.

| | Test AUC *(0.5 = guessing, 1 = perfect)* | LLM cost |
|---|---:|---:|
| TabPFN-4, orders table only, no agent | 0.497 | – |
| Gemini 4 | 0.681 | \$1.02 |
| Claude Opus 5.5 *(stopped early by an API limit)* | 0.686 | \$0.20 |
| GPT-6 Luna (Codex) | 0.693 | \$0.47 |
| **Combined prediction** | **0.694** | \$1.69 |

* **Agents help a lot.** All three clearly beat a standard model that uses all six tables without an agent (0.617).
* **Combining them adds almost nothing** over Codex alone. The final mix is 67% Gemini and 33% Codex; Claude's predictions were not selected.
* **Hints can help or hurt.** Suggesting domain-based features raised Gemini's test AUC from 0.681 to 0.690. In another run, suggesting target encoding dropped the next experiment's validation AUC from 0.687 to 0.621.

## The web app

`autofit-studio` starts and steers the agents, shows what each experiment changed, and serves the final model as an API, all without opening Claude Code. Evaluated on the test month, its alert rule flagged 145 of 298 late orders, with 448 alerts in total.

![Autofit Studio](outputs/autofit_studio_demo.gif)

## Quickstart

```bash
uv sync --python 3.12 --extra dev
uv run pytest -v
uv run autofit-studio --session-root .autofit_sessions --port 8765
# Live fit with Gemini 4 (requires TABPFN_TOKEN and `agy login` or GEMINI_API_KEY):
uv run autofit doctor
D=data/olist_sla
uv run autofit start $D/train.csv --target sla_breach --metric roc_auc \
  --model gemini-4-carbon --effort low --max-iterations 5 --session-root .autofit_sessions \
  --table items=$D/items.csv --table-key items=order_id \
  --table payments=$D/payments.csv --table-key payments=order_id \
  --table products=$D/products.csv --table sellers=$D/sellers.csv --table zip_geo=$D/zip_geo.csv
```

A fresh clone shows the recorded results; `/api/deploy` and `/decision` need fitted sessions, so run at least one live fit first (two for a combined prediction).

## Details

<details>
<summary><b>What was changed in Autofit, with patches</b></summary>

* **Antigravity/Gemini Port ([`antigravity.py`](upstream/autofit/plugins/autofit/src/autofit/agents/antigravity.py), [patch #1](patches/0001-antigravity-agent-main.patch)):** Stdlib-only `agy` backend alongside `claude.py` and `codex.py` (`autofit doctor`, `live_cost=True`, `SIGINT` + `--conversation` resume, offline stub tests).
* **Cross-LLM Ensembling + Rank Pooling ([patch #2](patches/0002-ensemble-pooling-spaces.patch), [patch #4](patches/0004-codex-chatgpt-catalog-models.patch)):** Evaluates `Gemini 4`, `Codex`, and `Claude` head-to-head on identical folds with frozen `TabPFN-4`, adds `logit` and `rank` OOF selection to `core/ensemble.py`, and unlocks ChatGPT-plan Codex models (`gpt-6-luna`).
* **Standalone Host & Live API ([`studio/app.py`](src/autofit_agy/studio/app.py), [plugin](plugins/autofit-antigravity/), [patch #3](patches/0003-antigravity-outer-host-pr51.patch)):** Uses Autofit's **Python API** (`autofit.session.control`/`scoring`), **CLI** (`autofit --model gemini-4-carbon`), and **MCP server** (`autofit-mcp`) without Claude Code; inspects `train.py` diffs, steers live runs, and deploys to `/decision` with Mondrian split-conformal alerts.

</details>

<details>
<summary><b>Experiment setup and all runs</b></summary>

**Controlled setup:** 6-table relational delivery-delay task (Olist, `2,000` train rows across 4 locked folds at `6.25%` positive rate + 5 lookup tables) → 14-day causal embargo → `1,500` out-of-time test rows under a **`3.18x` distribution shift (`19.87%` positive rate)**. Every agent runs headlessly against the same frozen `TabPFN-4` (`v4_default`) evaluator.

"Council" is the combined prediction. CV is cross-validation on the training data.

| System / Agent | Runs / Exps | 4-Fold CV AUC | Out-of-Time Test AUC | Test PR-AUC | Time | LLM Cost |
|---|---:|---:|---:|---:|---:|---:|
| `TabPFN-4` *(1 table, no agent)* | 0 | 0.5992 | 0.4969 | 0.2121 | — | \$0.00 |
| `HistGBDT` *(multi-table DFS)* | 0 | 0.6051 | 0.6168 | 0.2752 | — | \$0.00 |
| `Claude Code` *(`claude-opus-5-5`)* · [report](reports/autofit-report-claude_unsteered.html) | 1+1 exps | 0.6871 | 0.6858 | 0.3325 | 54s | \$0.20 |
| `OpenAI Codex` *(`gpt-6-luna`)* · [report](reports/autofit-report-codex_unsteered.html) | 1+4 exps | 0.6939 | **0.6931** | 0.3372 | 122s | \$0.47 |
| `Antigravity` *(`gemini-4-carbon`)* · [report](reports/autofit-report-agy_unsteered.html) | 1+4 exps | **0.7050** | 0.6805 | 0.3317 | 402s | \$1.02 |
| `Antigravity` *(+ target-enc steer)* · [report](reports/autofit-report-agy_steered.html) | 1+4 exps | 0.6923 | 0.6849 | 0.3319 | 912s | \$1.63 |
| `Antigravity` *(+ domain-structure steer)* · [report](reports/autofit-report-agy_steered_physics.html) | 1+4 exps | 0.7022 | 0.6896 | 0.3370 | 372s | \$0.84 |
| `3x Gemini` *(same vendor x3, linear)* | 3 runs (12 exps) | 0.7058 | 0.6867 | 0.3350 | — | \$3.49 |
| `3-LLM Council` *(1x each vendor, linear)* | 3 runs (9 exps) | 0.7086 | 0.6891 | 0.3373 | — | \$1.69 |
| **`3-LLM Council` *(1x each vendor, rank)*** | 3 runs (9 exps) | **0.7091** | **0.6936** | **0.3406** | — | **\$1.69** |
| **`Full Council` *(all 5 runs, rank)*** | 5 runs (17 exps) | **0.7092** | **0.6946** | **0.3397** | — | \$4.16 |

![Benchmark overview](outputs/council_overview.png)

</details>

<details>
<summary><b>Detailed findings</b></summary>

* **Head-to-head solo agents:** `Gemini 4` wins 4-fold CV (`0.7050`), while `Codex` generalizes best out-of-time (`0.6931`) at `3.3x` faster wall time and half the cost (\$0.47 vs. \$1.02).
* **Mixing vendors > repeating one:** Three `Gemini 4` runs are `0.961` rank-correlated on average (`0.6867` test AUC for \$3.49); three vendors average **`0.846`** (`Gemini x Codex`: `0.780`) and reach `0.6936` for \$1.69.
* **What the council really uses:** Greedy OOF selection picked `Gemini` (67%) and `Codex` (33%) and gave **`Claude` zero weight** (note `Claude` ran 1 feature turn before a daily TabPFN token guard paused the session, vs. 4 for `Gemini`/`Codex`). The council beats every solo agent on CV (`0.7091`), while its test gain over `Codex` alone is small (`0.6936` vs. `0.6931`).
* **Rank > linear blending & steering negative result:** Even with identical `2:1` Gemini:Codex weights on the 3-LLM pool, rank OOF pooling beats default linear averaging under the `3.18x` shift (`0.6936` vs. `0.6891`; `0.6946` across all 5 runs). Steering with supervised target encoding hurt `TabPFN-4` CV (`0.6869 -> 0.6213`), while unsupervised structural steering lifted `Gemini`'s test AUC (`0.6805 -> 0.6896`).

![Steering and serving](outputs/steering_and_serving.png)

</details>

<details>
<summary><b>How the alerts work</b></summary>

Mondrian split-conformal calibration (`alpha = 0.10`) on the `3-LLM Council (rank)` OOF predictions keeps **`99.7%` positive-class coverage** under the `3.18x` shift, and flags **`48.7%`** of delays (`145 / 298`, with `448` alerts in total). **Estimated saving: `R\$ 2,242`**, a simulation that assumes an `R\$6` buffer alert avoids `40%` of an `R\$85` late penalty.

</details>

<details>
<summary><b>7 fixes needed to run Antigravity headless</b></summary>

1. **Omit `-p` with `--input-format stream-json`:** `-p` ignores stdin; messages use `{"event": "user", "message": {"content": ...}}`.
2. **Buffer `ACTIVE` `text_delta` until `DONE`:** Prevents `_joined()` from inserting `"\n\n"` mid-sentence.
3. **Live mid-turn cost (`live_cost = True`):** Prices per-step uncached `input_tokens`, `cache_read_tokens`, and `output_tokens`.
4. **Model `--effort` clamping:** Omits `--effort` on `gemini-pro-orchestrator` and clamps `carbon` (`high`) / `neon` (`xhigh`).
5. **Tool & exit-code mapping:** Normalizes `run_command`/`write_file` to `Bash`/`Write` and detects `Command exited with code (\d+)`.
6. **`SIGINT` + `--conversation` resume:** Cleanly aborts active turns via `os.killpg` and resumes saved `conversation_id`.
7. **Source-introspection rule:** One `Antigravity.rules` line stops Gemini from running `inspect.getsource(autofit.core.*)` (~4x faster first run).

</details>

## Data & Licence

`data/olist_sla/` is a filtered, relabelled subset of the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), used under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); the subset is shared under the same licence. The code is Apache-2.0.

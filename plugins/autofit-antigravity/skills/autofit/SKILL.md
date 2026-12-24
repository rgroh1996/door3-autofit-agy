---
name: autofit
description: Run, steer, review, and deploy Prior Labs Autofit tabular ML sessions on top of TabPFN-4 directly inside Antigravity using Gemini 4 (`agy`), Codex, or Claude. Activate whenever the user wants to train, improve, steer, ensemble, or serve a tabular or multi-table prediction model with Autofit.
---

# Autofit for Antigravity (`autofit-antigravity`)

Autofit improves on **TabPFN-4** for tabular and multi-table prediction tasks: an inner headless coding agent (`Antigravity CLI` on Gemini 4, `Codex`, or `Claude Code`) writes sklearn `Pipeline` / `ExtraTablesTransformer` experiments, scores each on locked cross-validation folds through the TabPFN API, and greedy-ensembles the best out-of-fold predictions.

## 1. Preflight (`check_setup` & `quote_tabpfn_tokens`)

1. Call `check_setup` first. Verify `tabpfn_token` is valid and the requested inner coding agent (`antigravity` for Gemini 4, `codex` for GPT, `claude` for Claude) is ready.
   - If `tabpfn_token` is missing, instruct the user to run `autofit login` or export `TABPFN_TOKEN` (or call `sign_in_to_tabpfn` if exposed by the MCP host).
   - If `antigravity_login` fails, tell the user to run `agy login` in their terminal (or set `GEMINI_API_KEY`).
2. Inspect the CSV header and shape (`head -n 5` or pandas `.dtypes` / `.shape` — never dump full CSVs into context).
3. Call `quote_tabpfn_tokens` to estimate TabPFN API usage before starting.

## 2. Frame the Task with the User (Use `ask_question`)

Before calling `start_session`, confirm with the user:
- **Target column & task** (`classification` or `regression`) and **metric** (`roc_auc`, `average_precision`, `log_loss`, `rmse`, `mae`, `r2`, `qwk`, or a `metric_file`).
- **Causal prediction timestamp & leakage columns**: drop any post-outcome timestamps or ID leak columns via `drop_columns`.
- **Multi-table relational context**: pass child event tables in `tables={"items": "/abs/path/items.csv", ...}` with `table_keys={"items": "order_id"}` and unkeyed reference catalogs (`products`, `zip_geo`) in `tables` without a key in `table_keys`.
- **Inner coding agent**:
  - `gemini-4-neon` or `gemini-4-carbon` (runs headless `agy` on Gemini 4 — supports live mid-turn cost caps `max_cost_usd`!)
  - `gemini-helium` or `gemini-4-hydrogen` (fast, high-efficiency Gemini models available on all Google AI tiers)
  - `gpt-6-luna` / `gpt-6.3-astra` (runs Codex) or `claude-opus-5-5` / `claude-opus-5-6` (runs Claude Code)
- **Approval gate (`approval=True`)**: optional human-in-the-loop review before each experiment executes.

State explicitly in the summary before starting that Autofit's inner agent runs as a separate headless process that executes Python experiment scripts in the session workspace without interactive prompts.

## 3. Monitor, Steer, and Review

- Call `start_session` with absolute file paths, then share the `live` HTML dashboard path (or launch `autofit-studio` for interactive multi-session comparison, unified diffs, and post-training REST serving).
- Follow progress within the turn using `wait_for_session(session_id=..., timeout_s=120)`.
- Pass domain insights mid-run with `steer_session(session_id=..., message="...")`. On Antigravity (`agy`), steers are delivered cleanly after the in-flight `run.py` experiment or on the next turn.
- If `approval=True` pauses an experiment, show its unified diff (`experiment_diff`) and call `decide_experiment(action="approve" | "edit" | "skip")`.

## 4. Report & Serve

- Call `session_results` when `state == "fitted"` and report exact numbers (`baseline`, `best`, `ensemble`, and `report` HTML path) without qualitative spin.
- Use `predict` / `score_session` for batch CSV scoring, or launch `autofit-studio` to promote the session (or a Cross-LLM Council Super-Ensemble) to live `/predict`, `/decision`, and `/alerts` endpoints.

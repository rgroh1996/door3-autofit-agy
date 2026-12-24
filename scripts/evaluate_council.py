"""Comprehensive evaluation of the Cross-LLM Council of Grandmasters on Olist SLA.

Scores every Autofit session (`Antigravity Gemini`, `OpenAI Codex`, `Claude Code`,
`Antigravity Domain-Steered`), single-vendor 3x pools, classical
HistGradientBoosting baselines, and Cross-LLM Super-Ensembles (`linear`, `logit`,
`rank` OOF greedy pooling) on:
  1. Locked 4-fold cross-validation (`train.csv`, 2,000 orders, Jan 1-Feb 15, 2018)
  2. Strict out-of-time embargoed holdout test (`test_features.csv`, 1,500 orders,
     March 2018 Correios congestion shock: 6.25% -> 19.87% breach rate, 3.18x shift)
  3. Post-training Mondrian conformal alerting & net BRL logistics cost savings.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OrdinalEncoder

from autofit import agents
from autofit.core.models import UsageLimitReached
from autofit.session import control, scoring, sessions
from autofit_agy.council.conformal import ConformalSLAPolicy
from autofit_agy.council.ensemble_lab import (
    BlendSpace,
    from_blend_space,
    greedy_select_in_space,
    oof_diversity_matrix,
    to_blend_space,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "olist_sla"
SESSION_ROOT = ROOT / ".autofit_sessions"
REPORTS_DIR = ROOT / "reports"
OUT_DIR = ROOT / "outputs"


def _metrics(y_true: np.ndarray, probas: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probas, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=int)
    # Operational recall at 15% carrier intervention budget
    k = max(1, int(round(0.15 * len(y))))
    top_idx = np.argsort(p)[::-1][:k]
    recall_at_15pct = float(y[top_idx].sum() / max(1, y.sum()))
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "log_loss": round(float(log_loss(y, p)), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "recall_top15pct": round(recall_at_15pct, 4),
    }


def _extract_pos_oof(stack: np.ndarray) -> np.ndarray:
    arr = np.asarray(stack, dtype=float)
    if arr.ndim == 3:
        m = arr.mean(axis=0)
        return m[:, 1] if m.shape[1] >= 2 else m[:, 0]
    if arr.ndim == 2:
        return arr[:, 1] if (arr.shape[1] == 2 and arr.shape[0] > 10) else arr.mean(axis=0)
    return arr.ravel()


def _find_exp_root(sdir: Path) -> Path | None:
    cands = sorted((sdir / "work").glob("experiments*"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def _classical_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Evaluate single-table and multi-table DFS HistGradientBoosting baselines."""
    folds = train_df["fold"].to_numpy()

    def parse_order_dates(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        pur = pd.to_datetime(df["order_purchase_timestamp"])
        app = pd.to_datetime(df["order_approved_at"])
        est = pd.to_datetime(df["order_estimated_delivery_date"])
        out["approval_lag_hr"] = (app - pur).dt.total_seconds() / 3600.0
        out["promised_days"] = (est - app).dt.total_seconds() / 86400.0
        out["app_dow"] = app.dt.dayofweek
        out["app_hour"] = app.dt.hour
        out["zip_num"] = pd.to_numeric(df["customer_zip_code_prefix"], errors="coerce")
        out["customer_state"] = df["customer_state"].astype(str)
        out["customer_city"] = df["customer_city"].astype(str)
        return out

    X_tr_single = parse_order_dates(train_df)
    X_te_single = parse_order_dates(test_df)

    items = pd.read_csv(DATA_DIR / "items.csv")
    payments = pd.read_csv(DATA_DIR / "payments.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    items_prod = items.merge(products, on="product_id", how="left")
    item_agg = (
        items_prod.groupby("order_id", as_index=False)
        .agg(
            n_items=("order_item_id", "count"),
            n_sellers=("seller_id", "nunique"),
            price_sum=("price", "sum"),
            freight_sum=("freight_value", "sum"),
            weight_max=("product_weight_g", "max"),
            weight_sum=("product_weight_g", "sum"),
        )
    )
    pay_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            n_payments=("payment_sequential", "count"),
            max_installments=("payment_installments", "max"),
            pay_total=("payment_value", "sum"),
        )
    )

    def add_dfs(base_x: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
        m = raw_df[["order_id"]].merge(item_agg, on="order_id", how="left").merge(
            pay_agg, on="order_id", how="left"
        ).drop(columns=["order_id"])
        return pd.concat([base_x.reset_index(drop=True), m.reset_index(drop=True)], axis=1)

    X_tr_dfs = add_dfs(X_tr_single, train_df)
    X_te_dfs = add_dfs(X_te_single, test_df)

    results: dict[str, dict[str, Any]] = {}
    for label, Xtr, Xte in (
        ("HistGBDT (Single-Table)", X_tr_single, X_te_single),
        ("HistGBDT (Basic Multi-Table DFS)", X_tr_dfs, X_te_dfs),
    ):
        cat_cols = ["customer_state", "customer_city"]
        num_cols = [c for c in Xtr.columns if c not in cat_cols]
        oof = np.zeros(len(Xtr), dtype=float)
        te_preds = []
        for f in sorted(np.unique(folds)):
            tr_mask = folds != f
            va_mask = folds == f
            pre = ColumnTransformer(
                [
                    (
                        "cat",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value", unknown_value=-1
                        ),
                        cat_cols,
                    ),
                    ("num", "passthrough", num_cols),
                ]
            )
            Xtr_f = pre.fit_transform(Xtr.iloc[tr_mask])
            Xva_f = pre.transform(Xtr.iloc[va_mask])
            Xte_f = pre.transform(Xte)
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                categorical_features=[0],
                random_state=42 + int(f),
            )
            clf.fit(Xtr_f, y_train[tr_mask])
            oof[va_mask] = clf.predict_proba(Xva_f)[:, 1]
            te_preds.append(clf.predict_proba(Xte_f)[:, 1])
        te_avg = np.mean(te_preds, axis=0)
        results[label] = {
            "oof_metrics": _metrics(y_train, oof),
            "test_metrics": _metrics(y_test, te_avg),
        }
    return results


def _predict_session_on_test(
    sdir: Path,
    tables: dict[str, str],
    *,
    experiment: str | None = None,
) -> np.ndarray:
    """Use Autofit's `scoring.predict_csv` to score `test_features.csv` cleanly."""
    with tempfile.TemporaryDirectory(prefix="autofit-eval-") as tmp:
        out_csv = Path(tmp) / "preds.csv"
        scoring.predict_csv(
            sdir,
            DATA_DIR / "test_features.csv",
            out_csv,
            tables=tables,
            experiment=experiment,
        )
        pred_df = pd.read_csv(out_csv)
        prob_cols = [c for c in pred_df.columns if c.startswith("proba_")]
        return pred_df[prob_cols[-1]].to_numpy(dtype=float)


def evaluate_all() -> dict[str, Any]:
    manifest_path = OUT_DIR / "council_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run scripts/run_council.py first.")
    manifest = json.loads(manifest_path.read_text())

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test_features.csv")
    test_labels_df = pd.read_csv(DATA_DIR / "test_labels.csv")
    y_train = train_df["sla_breach"].to_numpy(dtype=int)
    y_test = test_labels_df["sla_breach"].to_numpy(dtype=int)

    tables_str = {
        name: str((DATA_DIR / f"{name}.csv").resolve())
        for name in ("items", "payments", "products", "sellers", "zip_geo")
    }

    print("[Eval] Computing classical HistGBDT baselines...", flush=True)
    baselines = _classical_baselines(train_df, test_df, y_train, y_test)

    session_summaries: dict[str, Any] = {}
    session_final_oofs: dict[str, np.ndarray] = {}
    session_final_tests: dict[str, np.ndarray] = {}
    within_agy_oofs: dict[str, np.ndarray] = {}
    baseline_tabpfn_scored = False

    test_cache_dir = OUT_DIR / "test_preds"
    test_cache_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    first_sdir: Path | None = None

    # Score our 5 already-fitted session models FIRST (reusing server-fitted model.pkl!)
    ordered_tags = [
        t
        for t in (
            "agy_unsteered",
            "codex_unsteered",
            "claude_unsteered",
            "agy_steered_physics",
            "agy_steered",
        )
        if t in manifest["sessions"]
    ] + [
        t
        for t in manifest["sessions"]
        if t
        not in (
            "agy_unsteered",
            "codex_unsteered",
            "claude_unsteered",
            "agy_steered_physics",
            "agy_steered",
        )
    ]

    for tag in ordered_tags:
        rec = manifest["sessions"][tag]
        sid = rec["session_id"]
        sdir = SESSION_ROOT / sid
        if not sdir.exists():
            continue
        if first_sdir is None:
            first_sdir = sdir
        print(f"[Eval] Scoring session {tag} ({sid})...", flush=True)
        st = control.status(sid, all_experiments=True, session_root=SESSION_ROOT)
        exp_root = _find_exp_root(sdir)
        assert exp_root is not None

        # Copy self-contained HTML report to reports/autofit-report-<tag>.html
        for rep_cand in (
            REPORTS_DIR / f"autofit-report-{sid}.html",
            sdir / "report.html",
            exp_root / "report.html",
        ):
            if rep_cand.exists():
                dest_rep = REPORTS_DIR / f"autofit-report-{tag}.html"
                if rep_cand.resolve() != dest_rep.resolve():
                    shutil.copyfile(rep_cand, dest_rep)
                break

        # Collect per-experiment OOF trajectory + diffs
        exp_records = []
        best_exp_oof: np.ndarray | None = None
        best_exp_score = -1.0
        for sub in sorted(exp_root.iterdir()):
            if not sub.is_dir() or not (sub / "result.json").exists():
                continue
            rjson = json.loads((sub / "result.json").read_text())
            sc = (rjson.get("metrics") or {}).get("score")
            oof_p = None
            if (sub / "oof_probas.npy").exists() and rjson.get("status") == "success":
                oof_p = _extract_pos_oof(np.load(sub / "oof_probas.npy"))
                if sc is not None and float(sc) > best_exp_score:
                    best_exp_score = float(sc)
                    best_exp_oof = oof_p
                if tag == "agy_unsteered" and sub.name != "001_baseline":
                    within_agy_oofs[f"agy:{sub.name}"] = oof_p
            diff_text = None
            if sub.name != "001_baseline":
                try:
                    chg = control.diff(
                        sid, experiment=sub.name, session_root=SESSION_ROOT
                    ).get("changes")
                    diff_text = chg.get("diff") if isinstance(chg, dict) else chg
                except Exception:
                    diff_text = None
            exp_records.append(
                {
                    "name": sub.name,
                    "status": rjson.get("status"),
                    "cv_roc_auc": round(float(sc), 5) if sc is not None else None,
                    "cv_pr_auc": (
                        round(float(average_precision_score(y_train, oof_p)), 5)
                        if oof_p is not None
                        else None
                    ),
                    "elapsed_s": rjson.get("elapsed_seconds"),
                    "description": rjson.get("description", ""),
                    "error": rjson.get("error"),
                    "diff_lines": len((diff_text or "").splitlines()),
                    "diff_excerpt": "\n".join((diff_text or "").splitlines()[:45]),
                }
            )

        # Session final OOF (ensemble if present, else best single) & held-out test
        ens_oof_file = exp_root / "best_ensemble_oof_probas.npy"
        if ens_oof_file.exists():
            final_oof = _extract_pos_oof(np.load(ens_oof_file))
        else:
            assert best_exp_oof is not None
            final_oof = best_exp_oof

        cached_test_file = test_cache_dir / f"{tag}.npy"
        final_test: np.ndarray | None = None
        test_note: str | None = None
        if cached_test_file.exists():
            final_test = np.load(cached_test_file)
        else:
            try:
                final_test = _predict_session_on_test(sdir, tables_str, experiment=None)
                np.save(cached_test_file, final_test)
            except UsageLimitReached as exc:
                print(f"[Eval] TabPFN daily token limit reached before OOT test on {tag}: {exc}", flush=True)
                test_note = (
                    "4-fold TabPFN-4 CV complete; OOT inference skipped after hitting "
                    "Prior Labs 5M daily token cap (resets 00:00 UTC)"
                )

        session_final_oofs[tag] = final_oof
        if final_test is not None:
            session_final_tests[tag] = final_test

        stats_file = sdir / "work" / "agent_stats.json"
        agent_stats = json.loads(stats_file.read_text()) if stats_file.exists() else {}
        meta = sessions.read_meta(sdir)
        cost_val = agent_stats.get("cost") or meta.get("llm_cost_usd") or 0.0
        tok_val = (
            (agent_stats.get("tokens") or {}).get("total")
            or meta.get("llm_tokens")
            or 0
        )
        model_name = rec["model"]

        session_summaries[tag] = {
            "session_id": sid,
            "vendor": agents.vendor(model_name),
            "model": model_name,
            "steered": rec.get("steered", False),
            "wall_seconds": rec.get("wall_seconds"),
            "cost_usd": round(float(cost_val), 4),
            "tokens": int(tok_val),
            "experiments_total": len(exp_records),
            "experiments_succeeded": sum(
                1 for e in exp_records if e["status"] == "success"
            ),
            "baseline_cv": st.get("baseline_score"),
            "best_single_cv": round(best_exp_score, 5),
            "final_oof_metrics": _metrics(y_train, final_oof),
            "final_test_metrics": (
                _metrics(y_test, final_test) if final_test is not None else None
            ),
            **({"test_note": test_note} if test_note else {}),
            "experiments": exp_records,
        }

    # Score TabPFN-4 001_baseline LAST (preferring any session that already holds 001_baseline fitted)
    base_sdir = first_sdir
    for tag in ordered_tags:
        cand_sdir = SESSION_ROOT / manifest["sessions"][tag]["session_id"]
        if cand_sdir.exists() and (cand_sdir / "model.pkl").exists():
            try:
                m_obj = scoring.load_model(cand_sdir)
                if "001_baseline" in getattr(m_obj, "fitted_pipelines_", {}):
                    base_sdir = cand_sdir
                    break
            except Exception:
                pass
    if base_sdir is not None:
        first_exp = _find_exp_root(base_sdir)
        if first_exp is not None and (first_exp / "001_baseline" / "oof_probas.npy").exists():
            base_oof = _extract_pos_oof(np.load(first_exp / "001_baseline" / "oof_probas.npy"))
            base_cache = test_cache_dir / "001_baseline.npy"
            base_test_metrics = None
            try:
                if base_cache.exists():
                    base_test = np.load(base_cache)
                    base_test_metrics = _metrics(y_test, base_test)
                elif len(session_final_tests) == len(session_final_oofs):
                    base_test = _predict_session_on_test(
                        base_sdir, tables_str, experiment="001_baseline"
                    )
                    np.save(base_cache, base_test)
                    base_test_metrics = _metrics(y_test, base_test)
            except Exception as exc:
                print(f"[Eval] Note on 001_baseline test refit: {exc}", flush=True)
            baselines["TabPFN-4 (001_baseline, Primary Table Only)"] = {
                "oof_metrics": _metrics(y_train, base_oof),
                "test_metrics": base_test_metrics,
            }

    # Cross-LLM Council Super-Ensembles vs Single-Vendor 3x Gemini Pool:
    council_groups = {
        "single_vendor_gemini_3x_pool": [
            t
            for t in ("agy_unsteered", "agy_steered", "agy_steered_physics")
            if t in session_final_oofs
        ],
        "unsteered_3vendor_council": [
            t
            for t in ("agy_unsteered", "codex_unsteered", "claude_unsteered")
            if t in session_final_oofs
        ],
        "steered_full_council": [
            t
            for t in (
                "agy_steered_physics",
                "agy_steered",
                "agy_unsteered",
                "codex_unsteered",
                "claude_unsteered",
            )
            if t in session_final_oofs
        ],
    }

    super_ensembles: dict[str, Any] = {}
    best_council_oof: np.ndarray | None = None
    best_council_test: np.ndarray | None = None

    for gname, tags in council_groups.items():
        if len(tags) < 2:
            continue
        cand_oofs = {t: session_final_oofs[t] for t in tags}
        have_all_tests = all(t in session_final_tests for t in tags)
        by_space: dict[str, Any] = {}
        for sp in ("linear", "logit", "rank"):
            space_t: BlendSpace = sp  # type: ignore[assignment]
            res = greedy_select_in_space(
                cand_oofs, y_train, roc_auc_score, space=space_t, max_size=20
            )
            tot_w = sum(res.weights.values())
            oof_eval_vec = res.oof_blend
            if space_t == "rank":
                # Strictly monotone empirical-quantile calibration back to OOF probability scale
                # (preserves exact ROC-AUC, PR-AUC, Top-K recall, and Mondrian conformal sets
                # while restoring base-rate probability calibration for LogLoss/Brier/BRL cost)
                ref_prob_mix = sum(w * cand_oofs[mtag] for mtag, w in res.weights.items()) / tot_w
                q_grid = np.linspace(
                    1.0 / (len(ref_prob_mix) + 1.0),
                    len(ref_prob_mix) / (len(ref_prob_mix) + 1.0),
                    len(ref_prob_mix),
                )
                ref_prob_sorted = np.sort(ref_prob_mix)
                oof_ranks = np.argsort(np.argsort(res.oof_blend)) / (len(res.oof_blend) + 1.0)
                oof_eval_vec = np.clip(np.interp(oof_ranks, q_grid, ref_prob_sorted), 1e-6, 1.0 - 1e-6)

            te_metrics = None
            te_blend: np.ndarray | None = None
            if have_all_tests and all(mtag in session_final_tests for mtag in res.weights):
                if space_t == "rank":
                    raw_te_rank = np.zeros(len(y_test), dtype=float)
                    for mtag, w in res.weights.items():
                        ref_s = np.sort(cand_oofs[mtag])
                        raw_te_rank += w * (
                            np.searchsorted(ref_s, session_final_tests[mtag], side="right")
                            / (len(ref_s) + 1.0)
                        )
                    raw_te_rank /= tot_w
                    te_blend = np.clip(
                        np.interp(raw_te_rank, q_grid, ref_prob_sorted), 1e-6, 1.0 - 1e-6
                    )
                else:
                    acc = None
                    for mtag, w in res.weights.items():
                        tr = to_blend_space(session_final_tests[mtag], space_t) * w
                        acc = tr if acc is None else acc + tr
                    assert acc is not None
                    te_blend = from_blend_space(acc / tot_w, space_t)
                te_metrics = _metrics(y_test, te_blend)

            by_space[sp] = {
                "weights": res.weights,
                "oof_metrics": _metrics(y_train, oof_eval_vec),
                "test_metrics": te_metrics,
            }
            if gname == "unsteered_3vendor_council" and sp == "rank" and te_blend is not None:
                best_council_oof = oof_eval_vec
                best_council_test = te_blend
        super_ensembles[gname] = by_space

    # Pairwise orthogonality comparison: cross-vendor (Gemini, Codex, Claude) vs single-vendor (3x Gemini)
    cross_tags = [
        t
        for t in (
            "agy_unsteered",
            "codex_unsteered",
            "claude_unsteered",
        )
        if t in session_final_oofs
    ]
    single_vendor_tags = [
        t
        for t in (
            "agy_unsteered",
            "agy_steered",
            "agy_steered_physics",
        )
        if t in session_final_oofs
    ]
    cross_div = (
        oof_diversity_matrix({t: session_final_oofs[t] for t in cross_tags}, y_train)
        if len(cross_tags) >= 2
        else {}
    )
    single_vendor_div = (
        oof_diversity_matrix({t: session_final_oofs[t] for t in single_vendor_tags}, y_train)
        if len(single_vendor_tags) >= 2
        else {}
    )
    within_div = (
        oof_diversity_matrix(within_agy_oofs, y_train)
        if len(within_agy_oofs) >= 2
        else {}
    )

    # Post-training Mondrian conformal decision & carrier cost evaluation on March 2018 crisis test
    conformal_eval: dict[str, Any] = {}
    if best_council_oof is not None and best_council_test is not None:
        policy = ConformalSLAPolicy(alpha=0.10).fit(best_council_oof, y_train)
        decs = policy.decide(test_df["order_id"].astype(str).tolist(), best_council_test)
        covered = [
            int(y_test[i]) in decs[i].conformal_prediction_set
            for i in range(len(y_test))
        ]
        pos_covered = [
            1 in decs[i].conformal_prediction_set
            for i in range(len(y_test))
            if y_test[i] == 1
        ]
        # Net logistics cost simulation on 1,500 March 2018 crisis orders
        unmitigated_brl = float(y_test.sum() * policy.breach_penalty_brl)
        mitigated_brl = 0.0
        counts_by_action: dict[str, int] = {}
        breaches_caught = 0
        for d, yt in zip(decs, y_test):
            counts_by_action[d.action] = counts_by_action.get(d.action, 0) + 1
            if d.action == "UPGRADE_EXPRESS_CARRIER":
                mitigated_brl += policy.express_upgrade_cost_brl + (
                    0.35 * yt * policy.breach_penalty_brl
                )
                if yt == 1:
                    breaches_caught += 1
            elif d.action == "EXTEND_SLA_WINDOW_ALERT":
                mitigated_brl += policy.sla_buffer_extension_cost_brl + (
                    0.60 * yt * policy.breach_penalty_brl
                )
                if yt == 1:
                    breaches_caught += 1
            else:
                mitigated_brl += yt * policy.breach_penalty_brl

        conformal_eval = {
            "alpha": 0.10,
            "buffer_threshold": round(policy.buffer_threshold_, 4),
            "express_threshold": round(policy.express_threshold_, 4),
            "overall_coverage": round(float(np.mean(covered)), 4),
            "breach_class_coverage": round(float(np.mean(pos_covered)), 4),
            "action_counts": counts_by_action,
            "breaches_total": int(y_test.sum()),
            "breaches_alerted": int(breaches_caught),
            "breach_alert_recall": round(
                float(breaches_caught / max(1, int(y_test.sum()))), 4
            ),
            "unmitigated_penalty_brl": round(unmitigated_brl, 2),
            "policy_total_cost_brl": round(mitigated_brl, 2),
            "net_savings_brl": round(unmitigated_brl - mitigated_brl, 2),
        }

    payload = {
        "dataset": json.loads((DATA_DIR / "dataset_summary.json").read_text()),
        "baselines": baselines,
        "sessions": session_summaries,
        "super_ensembles": super_ensembles,
        "diversity": {
            "cross_vendor": cross_div,
            "single_vendor_3x_gemini": single_vendor_div,
            "within_agy_experiments": within_div,
        },
        "conformal_post_training": conformal_eval,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "council_results.json").write_text(json.dumps(payload, indent=2))
    print(f"[Eval] Saved full benchmark to {OUT_DIR / 'council_results.json'}")
    return payload


if __name__ == "__main__":
    evaluate_all()

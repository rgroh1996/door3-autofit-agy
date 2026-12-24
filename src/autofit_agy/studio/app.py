"""FastAPI server for Autofit Studio: multi-agent control, Council lab & live serving."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import cloudpickle
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from autofit import agents
from autofit.records import FINAL_MODEL_FILE
from autofit.session import control, scoring, sessions
from autofit.session.sessions import MAIN_TABLE
from autofit_agy.council.conformal import ConformalSLAPolicy
from autofit_agy.council.ensemble_lab import (
    BlendSpace,
    from_blend_space,
    greedy_select_in_space,
    oof_diversity_matrix,
    to_blend_space,
)

DEFAULT_SESSION_ROOT = (
    Path(__file__).resolve().parents[3] / ".autofit_sessions"
)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartSessionRequest(BaseModel):
    data_path: str
    target: str
    agent_model: str = "gemini-4-carbon"
    effort: str = "high"
    max_iterations: int = Field(default=6, ge=1, le=50)
    metric: str | None = "roc_auc"
    task: Literal["classification", "regression"] | None = "classification"
    context: str | None = None
    approval: bool = False
    max_cost_usd: float | None = None
    cv_folds: int = Field(default=5, ge=2, le=20)
    tables: dict[str, str] | None = None
    table_keys: dict[str, str] | None = None


class SteerRequest(BaseModel):
    message: str


class DecideRequest(BaseModel):
    action: Literal["approve", "edit", "skip"]
    note: str | None = None


class DeployRequest(BaseModel):
    mode: Literal["session", "council"] = "session"
    session_id: str | None = None
    session_ids: list[str] | None = None
    space: BlendSpace = "rank"
    alpha: float = Field(default=0.10, gt=0.0, lt=0.5)


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]]
    tables: dict[str, list[dict[str, Any]]] | None = None
    id_column: str = "order_id"


def _find_work_experiments_dir(session_dir: Path) -> Path | None:
    work = session_dir / "work"
    if not work.exists():
        return None
    cands = sorted(
        [d for d in work.glob("experiments*") if d.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    return cands[-1] if cands else None


def _extract_positive_oof(stack: np.ndarray) -> np.ndarray:
    """Collapse repeat axis `(n_repeats, n_rows, ...)` to 1D positive-class probas."""
    arr = np.asarray(stack, dtype=float)
    if arr.ndim == 3:
        mean_arr = arr.mean(axis=0)
        return mean_arr[:, 1] if mean_arr.shape[1] >= 2 else mean_arr[:, 0]
    if arr.ndim == 2:
        if arr.shape[1] == 2 and arr.shape[0] > 10:
            return arr[:, 1]
        return arr.mean(axis=0)
    return arr.ravel()


def _session_best_oof_and_target(
    session_dir: Path,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Load `(oof_pos_probas, y_true, label)` from a session workspace."""
    exp_root = _find_work_experiments_dir(session_dir)
    if exp_root is None:
        return None
    meta = sessions.read_meta(session_dir)
    target_col = (
        meta.get("target")
        or (meta.get("data") or {}).get("target")
        or "target"
    )
    y_true: np.ndarray | None = None
    orig_csv = (meta.get("data") or {}).get("csv")
    for csv_cand in (
        Path(orig_csv) if orig_csv else None,
        session_dir / "work" / "train.csv",
    ):
        if csv_cand is not None and csv_cand.exists():
            df_tr = pd.read_csv(csv_cand)
            if target_col in df_tr.columns:
                y_true = df_tr[target_col].to_numpy()
                break
    if y_true is None and (session_dir / "train.pkl").exists():
        with (session_dir / "train.pkl").open("rb") as f:
            _, y_ser = cloudpickle.load(f)
        y_true = np.asarray(y_ser)
    if y_true is None:
        return None

    ens_oof = exp_root / "best_ensemble_oof_probas.npy"
    if ens_oof.exists():
        probs = _extract_positive_oof(np.load(ens_oof))
        if len(probs) == len(y_true):
            return probs, y_true, "ensemble"

    best_score = -float("inf")
    best_probs: np.ndarray | None = None
    best_name = ""
    for sub in sorted(exp_root.iterdir()):
        if not sub.is_dir():
            continue
        res_file = sub / "result.json"
        oof_file = sub / "oof_probas.npy"
        if not res_file.exists() or not oof_file.exists():
            continue
        res = json.loads(res_file.read_text())
        if res.get("status") != "success":
            continue
        sc = float((res.get("metrics") or {}).get("score", -1e9))
        probs = _extract_positive_oof(np.load(oof_file))
        if len(probs) == len(y_true) and sc > best_score:
            best_score = sc
            best_probs = probs
            best_name = sub.name
    if best_probs is None:
        return None
    return best_probs, y_true, best_name


class DeployedService:
    """Holds the active promoted model or Cross-LLM Super-Ensemble for live serving."""

    def __init__(self, alerts_path: Path) -> None:
        self.alerts_path = alerts_path
        self.deployment_info: dict[str, Any] | None = None
        self.policy: ConformalSLAPolicy | None = None
        self._predict_fn: Callable[[pd.DataFrame, dict[str, pd.DataFrame]], np.ndarray] | None = None
        self._default_tables: dict[str, pd.DataFrame] = {}
        self.alerts: list[dict[str, Any]] = []
        if self.alerts_path.exists():
            for line in self.alerts_path.read_text().splitlines():
                if line.strip():
                    self.alerts.append(json.loads(line))

    def deploy_custom(
        self,
        *,
        name: str,
        predict_fn: Callable[[pd.DataFrame, dict[str, pd.DataFrame]], np.ndarray],
        oof_probas: np.ndarray,
        y_true: np.ndarray,
        alpha: float = 0.10,
        metadata: dict[str, Any] | None = None,
        default_tables: dict[str, pd.DataFrame] | None = None,
    ) -> dict[str, Any]:
        """Deploy a callable predictor and calibrate Mondrian conformal thresholds."""
        policy = ConformalSLAPolicy(alpha=alpha).fit(oof_probas, y_true)
        self.policy = policy
        self._predict_fn = predict_fn
        self._default_tables = dict(default_tables or {})
        self.deployment_info = {
            "name": name,
            "deployed_at": datetime.now(timezone.utc).isoformat(),
            "alpha": alpha,
            "buffer_threshold": round(policy.buffer_threshold_, 4),
            "express_threshold": round(policy.express_threshold_, 4),
            "oof_roc_auc": round(float(roc_auc_score(y_true, oof_probas)), 5),
            "oof_pr_auc": round(float(average_precision_score(y_true, oof_probas)), 5),
            **(metadata or {}),
        }
        return self.deployment_info

    def deploy_session(
        self, session_root: Path, session_id: str, *, alpha: float = 0.10
    ) -> dict[str, Any]:
        """Load a fitted Autofit session's `final_model.pkl` and OOF calibration."""
        sdir = session_root / session_id
        if not sdir.exists():
            raise LookupError(f"Session {session_id!r} not found in {session_root}")
        oof_pack = _session_best_oof_and_target(sdir)
        if oof_pack is None:
            raise ValueError(f"Session {session_id!r} has no OOF probabilities yet")
        oof_probas, y_true, source_label = oof_pack

        exp_root = _find_work_experiments_dir(sdir)
        if (sdir / "model.pkl").exists():
            estimator = scoring.load_model(sdir)
        else:
            model_path = (exp_root / FINAL_MODEL_FILE) if exp_root else None
            if model_path is None or not model_path.exists():
                model_path = sdir / FINAL_MODEL_FILE
            if not model_path.exists():
                raise ValueError(f"Session {session_id!r} has no saved model.pkl")
            with model_path.open("rb") as f:
                estimator = cloudpickle.load(f)

        default_tables: dict[str, pd.DataFrame] = {}
        data_dir = sdir / "work" / "data"
        if data_dir.exists():
            for csv_file in sorted(data_dir.glob("*.csv")):
                default_tables[csv_file.stem] = pd.read_csv(csv_file)

        def _pred(
            df: pd.DataFrame, override_tables: dict[str, pd.DataFrame]
        ) -> np.ndarray:
            merged_tables = {**default_tables, **override_tables}
            inp: Any = (
                {MAIN_TABLE: df, **merged_tables} if merged_tables else df
            )
            proba = estimator.predict_proba(inp)
            return np.asarray(proba, dtype=float)[:, 1]

        meta = sessions.read_meta(sdir)
        model_name = (meta.get("config") or {}).get("model") or "default"
        return self.deploy_custom(
            name=f"session:{session_id} ({agents.vendor(model_name)} · {model_name})",
            predict_fn=_pred,
            oof_probas=oof_probas,
            y_true=y_true,
            alpha=alpha,
            default_tables=default_tables,
            metadata={
                "mode": "session",
                "session_id": session_id,
                "agent_vendor": agents.vendor(model_name),
                "agent_model": model_name,
                "oof_source": source_label,
            },
        )

    def deploy_council(
        self,
        session_root: Path,
        session_ids: list[str],
        *,
        space: BlendSpace = "rank",
        alpha: float = 0.10,
    ) -> dict[str, Any]:
        """Deploy a Cross-LLM Council Super-Ensemble across multiple fitted sessions."""
        if len(session_ids) < 2:
            raise ValueError("Council deployment requires at least 2 sessions")
        oofs: dict[str, np.ndarray] = {}
        estimators: dict[str, Any] = {}
        default_tables: dict[str, pd.DataFrame] = {}
        y_ref: np.ndarray | None = None

        for sid in session_ids:
            sdir = session_root / sid
            pack = _session_best_oof_and_target(sdir)
            if pack is None:
                continue
            probs, y_true, _ = pack
            if y_ref is None:
                y_ref = y_true
            elif not np.array_equal(y_true, y_ref):
                continue
            exp_root = _find_work_experiments_dir(sdir)
            if (sdir / "model.pkl").exists():
                estimators[sid] = scoring.load_model(sdir)
            else:
                mpath = (exp_root / FINAL_MODEL_FILE) if exp_root else (sdir / FINAL_MODEL_FILE)
                if not mpath.exists():
                    continue
                with mpath.open("rb") as f:
                    estimators[sid] = cloudpickle.load(f)
            oofs[sid] = probs
            if not default_tables:
                data_dir = sdir / "work" / "data"
                if data_dir.exists():
                    for csv_file in sorted(data_dir.glob("*.csv")):
                        default_tables[csv_file.stem] = pd.read_csv(csv_file)

        if len(estimators) < 2 or y_ref is None:
            raise ValueError("Need at least 2 fitted sessions with matching targets")

        blend_res = greedy_select_in_space(
            oofs, y_ref, roc_auc_score, space=space, max_size=20
        )
        total_w = sum(blend_res.weights.values())
        ref_prob_mix = (
            sum(w * oofs[sid] for sid, w in blend_res.weights.items()) / total_w
        )
        q_grid = np.linspace(
            1.0 / (len(ref_prob_mix) + 1.0),
            len(ref_prob_mix) / (len(ref_prob_mix) + 1.0),
            len(ref_prob_mix),
        )
        ref_prob_sorted = np.sort(ref_prob_mix)
        cal_oof_probas = blend_res.oof_blend
        if space == "rank":
            oof_ranks = rankdata(blend_res.oof_blend, method="average") / (
                len(blend_res.oof_blend) + 1.0
            )
            cal_oof_probas = np.clip(
                np.interp(oof_ranks, q_grid, ref_prob_sorted), 1e-6, 1.0 - 1e-6
            )

        def _pred(
            df: pd.DataFrame, override_tables: dict[str, pd.DataFrame]
        ) -> np.ndarray:
            merged_tables = {**default_tables, **override_tables}
            inp: Any = (
                {MAIN_TABLE: df, **merged_tables} if merged_tables else df
            )
            member_out: dict[str, np.ndarray] = {}
            for sid in blend_res.weights:
                p = estimators[sid].predict_proba(inp)
                member_out[sid] = np.asarray(p, dtype=float)[:, 1]
            # Anchor ranks against each session's OOF CDF, then map back onto
            # the empirical OOF probability mixture scale so conformal & cost
            # thresholds stay base-rate calibrated even on 1-row requests.
            if space == "rank":
                acc = np.zeros(len(df), dtype=float)
                for sid, w in blend_res.weights.items():
                    ref_sorted = np.sort(oofs[sid])
                    cdfs = (
                        np.searchsorted(ref_sorted, member_out[sid], side="right")
                        / (len(ref_sorted) + 1.0)
                    )
                    acc += w * cdfs
                raw_rank = acc / total_w
                return np.clip(
                    np.interp(raw_rank, q_grid, ref_prob_sorted),
                    1e-6,
                    1.0 - 1e-6,
                )
            acc_s: np.ndarray | None = None
            for sid, w in blend_res.weights.items():
                tr = to_blend_space(member_out[sid], space) * w
                acc_s = tr if acc_s is None else acc_s + tr
            assert acc_s is not None
            return from_blend_space(acc_s / total_w, space)

        return self.deploy_custom(
            name=f"Council Super-Ensemble ({space}, {len(blend_res.weights)} members)",
            predict_fn=_pred,
            oof_probas=cal_oof_probas,
            y_true=y_ref,
            alpha=alpha,
            default_tables=default_tables,
            metadata={
                "mode": "council",
                "space": space,
                "weights": blend_res.weights,
                "member_sessions": list(blend_res.weights.keys()),
            },
        )

    def score_rows(
        self,
        rows: list[dict[str, Any]],
        tables: dict[str, list[dict[str, Any]]] | None = None,
        *,
        id_column: str = "order_id",
        record_alerts: bool = False,
    ) -> dict[str, Any]:
        """Run prediction and optional Mondrian conformal alerting on incoming rows."""
        if self._predict_fn is None or self.policy is None or self.deployment_info is None:
            raise RuntimeError("No model is currently deployed. Call /api/deploy first.")
        if not rows:
            raise ValueError("rows must be a non-empty list")
        df = pd.DataFrame(rows)
        override = {
            name: pd.DataFrame(trows) for name, trows in (tables or {}).items()
        }
        t0 = time.perf_counter()
        probas = np.asarray(self._predict_fn(df, override), dtype=float)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ids = (
            [str(v) for v in df[id_column].tolist()]
            if id_column in df.columns
            else [f"row_{i}" for i in range(len(df))]
        )
        decisions = [d.to_dict() for d in self.policy.decide(ids, probas)]

        raised = [d for d in decisions if d["alert_raised"]]
        if record_alerts and raised:
            now_iso = datetime.now(timezone.utc).isoformat()
            self.alerts_path.parent.mkdir(parents=True, exist_ok=True)
            with self.alerts_path.open("a") as f:
                for item in raised:
                    alert_entry = {
                        "timestamp": now_iso,
                        "deployment": self.deployment_info["name"],
                        **item,
                    }
                    self.alerts.append(alert_entry)
                    f.write(json.dumps(alert_entry) + "\n")

        return {
            "deployment": self.deployment_info["name"],
            "latency_ms": elapsed_ms,
            "count": len(decisions),
            "alerts_triggered": len(raised),
            "decisions": decisions,
        }


def create_app(
    session_root: str | Path | None = None,
    outputs_dir: str | Path | None = None,
) -> FastAPI:
    """Create the FastAPI Autofit Studio & Post-Training Serving application."""
    root = Path(
        session_root
        or os.environ.get("AUTOFIT_SESSION_ROOT")
        or DEFAULT_SESSION_ROOT
    ).resolve()
    root.mkdir(parents=True, exist_ok=True)
    out_dir = Path(
        outputs_dir or (Path(__file__).resolve().parents[3] / "outputs")
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="Autofit Studio & Council Serving API",
        version="0.1.0",
        description=(
            "Standalone control plane, Cross-LLM Council lab, and post-training "
            "conformal serving server for Prior Labs Autofit."
        ),
    )
    service = DeployedService(out_dir / "live_alerts.jsonl")
    app.state.session_root = root
    app.state.outputs_dir = out_dir
    app.state.service = service

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return "<h1>Autofit Studio</h1>"
        return html_path.read_text()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "session_root": str(root),
            "agents_registered": [a.name for a in agents.AGENTS],
            "models_available": list(agents.MODELS),
            "deployed": service.deployment_info,
            "alerts_count": len(service.alerts),
        }

    @app.get("/api/doctor")
    def doctor() -> dict[str, Any]:
        return control.check_setup(root)

    @app.get("/api/sessions")
    def list_all_sessions() -> dict[str, Any]:
        listed = control.list_sessions(session_root=root, archived=False)
        raw_items = listed.get("sessions", []) if isinstance(listed, dict) else listed
        enriched = []
        for item in raw_items:
            sid = item["session_id"]
            sdir = root / sid
            meta = sessions.read_meta(sdir)
            cfg = meta.get("config") or {}
            model = cfg.get("model") or item.get("model")
            stats_path = sdir / "work" / "agent_stats.json"
            stats = (
                json.loads(stats_path.read_text()) if stats_path.exists() else {}
            )
            cost_val = stats.get("cost")
            if cost_val is None:
                cost_val = meta.get("llm_cost_usd")
            tok_val = (stats.get("tokens") or {}).get("total") or meta.get("llm_tokens")
            enriched.append(
                {
                    **item,
                    "experiments_done": item.get("experiments_done")
                    or item.get("n_experiments")
                    or meta.get("n_experiments")
                    or 0,
                    "agent_vendor": agents.vendor(model),
                    "agent_model": model,
                    "cost_usd": cost_val,
                    "tokens": tok_val,
                }
            )
        if not enriched and (out_dir / "council_results.json").exists():
            saved = json.loads((out_dir / "council_results.json").read_text())
            for tag, s in (saved.get("sessions") or {}).items():
                enriched.append(
                    {
                        "session_id": s["session_id"],
                        "name": tag,
                        "state": "fitted",
                        "experiments_done": s["experiments_total"],
                        "best_score": s["final_oof_metrics"]["roc_auc"],
                        "agent_vendor": s["vendor"],
                        "agent_model": s["model"],
                        "cost_usd": s["cost_usd"],
                        "tokens": s["tokens"],
                    }
                )
        enriched.sort(
            key=lambda s: float(s.get("best_score") or -1.0), reverse=True
        )
        return {"session_root": str(root), "sessions": enriched}

    @app.get("/api/sessions/{session_id}")
    def get_session_detail(session_id: str) -> dict[str, Any]:
        try:
            st = control.status(
                session_id, all_experiments=True, session_root=root
            )
            res: dict[str, Any] | None = None
            if st.get("state") in ("fitted", "stopped"):
                try:
                    res = control.results(session_id, session_root=root)
                except Exception:
                    res = None
            return {"status": st, "results": res}
        except Exception as e:
            if (out_dir / "council_results.json").exists():
                saved = json.loads((out_dir / "council_results.json").read_text())
                for tag, s in (saved.get("sessions") or {}).items():
                    if s["session_id"] == session_id or tag == session_id:
                        exps = [
                            {
                                "number": i + 1,
                                "name": ex["name"],
                                "experiment": ex["name"],
                                "status": ex["status"],
                                "score": ex["cv_roc_auc"],
                                "description": ex["description"],
                                "new_best": ex["cv_roc_auc"] == s["best_single_cv"],
                            }
                            for i, ex in enumerate(s["experiments"])
                        ]
                        return {
                            "status": {
                                "session_id": s["session_id"],
                                "name": tag,
                                "state": "fitted",
                                "metric": "roc_auc",
                                "baseline_score": s["baseline_cv"],
                                "best": {"name": tag, "score": s["best_single_cv"]},
                                "ensemble_score": s["final_oof_metrics"]["roc_auc"],
                                "experiments_done": s["experiments_total"],
                                "setup": {"model": s["model"], "metric": "roc_auc"},
                                "experiments": exps,
                            },
                            "results": None,
                        }
            raise HTTPException(status_code=404, detail=str(e)) from e

    @app.get("/api/sessions/{session_id}/diff/{experiment}")
    def get_experiment_diff(session_id: str, experiment: str) -> dict[str, Any]:
        try:
            return control.diff(
                session_id, experiment=experiment, session_root=root
            )
        except Exception as e:
            if (out_dir / "council_results.json").exists():
                saved = json.loads((out_dir / "council_results.json").read_text())
                for tag, s in (saved.get("sessions") or {}).items():
                    if s["session_id"] == session_id or tag == session_id:
                        for ex in s["experiments"]:
                            if ex["name"] == experiment:
                                return {
                                    "session_id": session_id,
                                    "experiment": experiment,
                                    "changes": {"diff": ex.get("diff_excerpt") or ""},
                                }
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/api/sessions/{session_id}/report")
    def get_session_report(session_id: str) -> FileResponse:
        if "/" in session_id or "\\" in session_id or ".." in session_id:
            raise HTTPException(status_code=400, detail="Invalid session_id")
        sdir = (root / session_id).resolve()
        if not sdir.is_relative_to(root):
            raise HTTPException(status_code=400, detail="Invalid session_id")
        meta = sessions.read_meta(sdir) if sdir.exists() else {}
        rep_meta = Path(meta["report"]) if meta.get("report") else None
        tag_report = None
        if (out_dir / "council_results.json").exists():
            saved = json.loads((out_dir / "council_results.json").read_text())
            for tag, s in (saved.get("sessions") or {}).items():
                if s["session_id"] == session_id or tag == session_id:
                    tag_report = out_dir.parent / "reports" / f"autofit-report-{tag}.html"
                    break
        candidates = [
            *([rep_meta] if rep_meta is not None else []),
            *([tag_report] if tag_report is not None else []),
            out_dir.parent / "reports" / f"autofit-report-{session_id}.html",
            sdir / "report.html",
            *(
                sorted((sdir / "work").glob("experiments*/report.html"))
                if (sdir / "work").exists()
                else []
            ),
        ]
        for candidate in candidates:
            if candidate.exists():
                return FileResponse(candidate, media_type="text/html")
        raise HTTPException(status_code=404, detail="Report HTML not yet available")

    @app.post("/api/sessions/start")
    def start_new_session(req: StartSessionRequest) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "model": req.agent_model,
            "effort": req.effort,
            "max_iterations": req.max_iterations,
            "n_splits": req.cv_folds,
        }
        if req.metric:
            cfg["metric"] = req.metric
        if req.task:
            cfg["task"] = req.task
        try:
            return control.start(
                req.data_path,
                target=req.target,
                context=req.context,
                approval=req.approval,
                config=cfg,
                max_cost_usd=req.max_cost_usd,
                tables=req.tables,
                table_keys=req.table_keys,
                session_root=root,
                report_dir=out_dir.parent / "reports",
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/sessions/{session_id}/steer")
    def steer_running_session(session_id: str, req: SteerRequest) -> dict[str, Any]:
        try:
            return control.steer(session_id, req.message, session_root=root)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/sessions/{session_id}/decide")
    def decide_waiting_experiment(
        session_id: str, req: DecideRequest
    ) -> dict[str, Any]:
        try:
            return control.decide(
                session_id,
                req.action,
                req.note,
                session_root=root,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/sessions/{session_id}/stop")
    def stop_running_session(session_id: str) -> dict[str, Any]:
        try:
            return control.stop(session_id, session_root=root)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/api/council")
    def council_overview() -> dict[str, Any]:
        benchmark_file = out_dir / "council_results.json"
        saved_benchmark = (
            json.loads(benchmark_file.read_text())
            if benchmark_file.exists()
            else None
        )
        oofs: dict[str, np.ndarray] = {}
        labels: dict[str, str] = {}
        y_ref: np.ndarray | None = None
        for sdir in sorted(root.iterdir()):
            if not sdir.is_dir():
                continue
            pack = _session_best_oof_and_target(sdir)
            if pack is None:
                continue
            probs, y_true, src = pack
            if y_ref is None:
                y_ref = y_true
            elif not np.array_equal(y_true, y_ref):
                continue
            meta = sessions.read_meta(sdir)
            model = (meta.get("config") or {}).get("model") or "unknown"
            lbl_path = sdir / "label.json"
            lbl_name = None
            if lbl_path.exists():
                try:
                    lbl_name = json.loads(lbl_path.read_text()).get("name")
                except Exception:
                    lbl_name = None
            tag = f"{lbl_name or sdir.name[:8]} ({agents.vendor(model)})"
            oofs[tag] = probs
            labels[tag] = f"{model} [{src}]"

        live_analysis: dict[str, Any] | None = None
        if len(oofs) >= 2 and y_ref is not None:
            pools = {}
            for sp in ("linear", "logit", "rank"):
                res = greedy_select_in_space(oofs, y_ref, roc_auc_score, space=sp)
                eval_blend = res.oof_blend
                if sp == "rank":
                    tw = sum(res.weights.values())
                    ref_mix = sum(w * oofs[k] for k, w in res.weights.items()) / tw
                    qg = np.linspace(
                        1.0 / (len(ref_mix) + 1.0),
                        len(ref_mix) / (len(ref_mix) + 1.0),
                        len(ref_mix),
                    )
                    rk = rankdata(res.oof_blend, method="average") / (
                        len(res.oof_blend) + 1.0
                    )
                    eval_blend = np.interp(rk, qg, np.sort(ref_mix))
                pools[sp] = {
                    "oof_roc_auc": round(res.oof_score, 5),
                    "oof_pr_auc": round(
                        float(average_precision_score(y_ref, eval_blend)), 5
                    ),
                    "oof_log_loss": round(
                        float(log_loss(y_ref, np.clip(eval_blend, 1e-6, 1 - 1e-6))),
                        5,
                    ),
                    "weights": res.weights,
                }
            live_analysis = {
                "members": {
                    k: {
                        "detail": labels[k],
                        "oof_roc_auc": round(float(roc_auc_score(y_ref, v)), 5),
                        "oof_pr_auc": round(
                            float(average_precision_score(y_ref, v)), 5
                        ),
                    }
                    for k, v in oofs.items()
                },
                "diversity": oof_diversity_matrix(oofs, y_ref),
                "super_ensembles": pools,
            }
        return {
            "live_council": live_analysis,
            "benchmark": saved_benchmark,
        }

    @app.post("/api/deploy")
    def deploy_endpoint(req: DeployRequest) -> dict[str, Any]:
        try:
            if req.mode == "session":
                if not req.session_id:
                    raise ValueError("session_id is required when mode='session'")
                return service.deploy_session(
                    root, req.session_id, alpha=req.alpha
                )
            sids = req.session_ids or [
                d.name for d in sorted(root.iterdir()) if d.is_dir()
            ]
            return service.deploy_council(
                root, sids, space=req.space, alpha=req.alpha
            )
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/predict")
    def predict_rows(req: PredictRequest) -> dict[str, Any]:
        try:
            res = service.score_rows(
                req.rows,
                req.tables,
                id_column=req.id_column,
                record_alerts=False,
            )
            return {
                "deployment": res["deployment"],
                "latency_ms": res["latency_ms"],
                "predictions": [
                    {
                        "id": d["order_id"],
                        "breach_probability": d["breach_probability"],
                        "predicted_breach": int(d["breach_probability"] >= 0.5),
                    }
                    for d in res["decisions"]
                ],
            }
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/decision")
    def decision_and_alert(req: PredictRequest) -> dict[str, Any]:
        try:
            return service.score_rows(
                req.rows,
                req.tables,
                id_column=req.id_column,
                record_alerts=True,
            )
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/alerts")
    def list_alerts(limit: int = 50) -> dict[str, Any]:
        return {
            "total_alerts": len(service.alerts),
            "deployment": service.deployment_info,
            "alerts": list(reversed(service.alerts[-limit:])),
        }

    return app


def main() -> None:
    """CLI entrypoint for `autofit-studio`."""
    parser = argparse.ArgumentParser(
        description="Launch Autofit Studio & Post-Training Serving API"
    )
    parser.add_argument(
        "--session-root",
        default=str(DEFAULT_SESSION_ROOT),
        help="Isolated Autofit sessions directory",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    os.environ["AUTOFIT_SESSION_ROOT"] = str(Path(args.session_root).resolve())
    app = create_app(session_root=args.session_root)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

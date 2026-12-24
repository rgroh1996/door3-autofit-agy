"""Offline unit tests for Autofit Studio FastAPI endpoints & Antigravity plugin bundle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from autofit_agy.studio.app import create_app

ALLOWED_PLUGIN_FIELDS = {
    "name",
    "description",
    "logo",
    "suggestedPrompts",
    "displayName",
    "version",
    "author",
    "homepage",
    "repository",
    "disabled",
}


def test__studio_app__health_predict_decision_and_alerts_offline(
    tmp_path: Path,
) -> None:
    sroot = tmp_path / "isolated_sessions"
    out_dir = tmp_path / "outputs"
    app = create_app(session_root=sroot, outputs_dir=out_dir)
    client = TestClient(app)

    # UI + health check
    ui = client.get("/")
    assert ui.status_code == 200 and "Autofit Studio" in ui.text

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert "antigravity" in health["agents_registered"]
    assert "gemini-4-carbon" in health["models_available"]
    assert health["deployed"] is None

    sessions_resp = client.get("/api/sessions")
    assert sessions_resp.status_code == 200
    assert sessions_resp.json()["sessions"] == []

    # Before deployment, /predict returns 503
    pre = client.post("/predict", json={"rows": [{"order_id": "o1", "x": 1.0}]})
    assert pre.status_code == 503

    # Deploy an offline calibrated predictor directly into app.state.service
    rng = np.random.RandomState(11)
    y_oof = (rng.uniform(size=300) < 0.14).astype(int)
    oof_probs = np.clip(
        0.06 + 0.65 * y_oof + rng.normal(0, 0.08, size=300), 0.01, 0.99
    )

    def fake_predict(
        df: pd.DataFrame, tables: dict[str, pd.DataFrame]
    ) -> np.ndarray:
        return np.asarray(df["risk_input"], dtype=float)

    dep = app.state.service.deploy_custom(
        name="Council Super-Ensemble (rank, Gemini+Codex+Claude)",
        predict_fn=fake_predict,
        oof_probas=oof_probs,
        y_true=y_oof,
        alpha=0.10,
    )
    assert dep["oof_roc_auc"] > 0.90

    rows = [
        {"order_id": "ord_safe", "risk_input": 0.03},
        {"order_id": "ord_warn", "risk_input": 0.22},
        {"order_id": "ord_crit", "risk_input": 0.72},
    ]
    pred_resp = client.post("/predict", json={"rows": rows})
    assert pred_resp.status_code == 200
    preds = pred_resp.json()["predictions"]
    assert [p["id"] for p in preds] == ["ord_safe", "ord_warn", "ord_crit"]
    assert preds[2]["predicted_breach"] == 1

    # /decision triggers operational alerts and persists them to live_alerts.jsonl
    dec_resp = client.post("/decision", json={"rows": rows})
    assert dec_resp.status_code == 200
    body = dec_resp.json()
    assert body["alerts_triggered"] == 2
    actions = [d["action"] for d in body["decisions"]]
    assert actions == [
        "APPROVE_STANDARD_SLA",
        "EXTEND_SLA_WINDOW_ALERT",
        "UPGRADE_EXPRESS_CARRIER",
    ]

    alerts = client.get("/alerts").json()
    assert alerts["total_alerts"] == 2
    assert (out_dir / "live_alerts.jsonl").is_file()


def test__deploy_council_rank_mode__calibrates_probabilities_to_base_rate(
    tmp_path: Path,
) -> None:
    import cloudpickle
    from sklearn.linear_model import LogisticRegression

    sroot = tmp_path / "sessions"
    out_dir = tmp_path / "outputs"
    rng = np.random.RandomState(7)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logits = -2.8 + 1.1 * x1 + 0.9 * x2
    y = (rng.uniform(size=n) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "sla_breach": y}).to_csv(
        train_csv, index=False
    )

    for idx, (sid, feat_scale) in enumerate([("s_agy", 1.0), ("s_codex", 1.8)]):
        sdir = sroot / sid
        exp_dir = sdir / "work" / "experiments_01" / "002_feat"
        exp_dir.mkdir(parents=True)
        clf = LogisticRegression().fit(
            np.column_stack([x1 * feat_scale, x2]), y
        )
        oof_p = np.clip(
            clf.predict_proba(np.column_stack([x1 * feat_scale, x2]))[:, 1]
            + rng.normal(0, 0.01, size=n),
            1e-4,
            1 - 1e-4,
        )
        np.save(exp_dir / "oof_probas.npy", np.column_stack([1 - oof_p, oof_p]))
        (exp_dir / "result.json").write_text(
            json.dumps({"status": "success", "metrics": {"score": 0.75 + 0.01 * idx}})
        )
        (sdir / "session.json").write_text(
            json.dumps(
                {
                    "target": "sla_breach",
                    "data": {"csv": str(train_csv), "target": "sla_breach"},
                    "config": {"model": "gemini-4-carbon" if idx == 0 else "gpt-6-luna"},
                }
            )
        )

        class _DummyEstimator:
            def __init__(self, inner: LogisticRegression, scale: float) -> None:
                self.inner = inner
                self.scale = scale

            def predict_proba(self, inp: object) -> np.ndarray:
                df = inp["__main__"] if isinstance(inp, dict) else inp
                arr = np.column_stack([df["x1"] * self.scale, df["x2"]])
                return self.inner.predict_proba(arr)

        from autofit.records import FINAL_MODEL_FILE

        with ((sdir / "work" / "experiments_01" / FINAL_MODEL_FILE)).open("wb") as f:
            cloudpickle.dump(_DummyEstimator(clf, feat_scale), f)

    app = create_app(session_root=sroot, outputs_dir=out_dir)
    client = TestClient(app)
    dep = client.post(
        "/api/deploy",
        json={"mode": "council", "space": "rank", "alpha": 0.10},
    )
    assert dep.status_code == 200, dep.text
    # Score 1 normal low-risk row and 1 high-risk row: calibrated rank probabilities
    # must reflect the ~7% base rate on normal rows (NOT uniform ~0.50!)
    dec = client.post(
        "/decision",
        json={
            "rows": [
                {"order_id": "low_risk", "x1": -1.0, "x2": -1.0},
                {"order_id": "high_risk", "x1": 2.6, "x2": 2.4},
            ]
        },
    )
    assert dec.status_code == 200
    decs = dec.json()["decisions"]
    assert decs[0]["breach_probability"] < 0.10
    assert decs[0]["action"] == "APPROVE_STANDARD_SLA"
    assert decs[1]["breach_probability"] > 0.38
    assert decs[1]["action"] == "UPGRADE_EXPRESS_CARRIER"


def test__antigravity_plugin_bundle__valid_manifest_mcp_and_skill() -> None:
    plugin_dir = (
        Path(__file__).resolve().parents[1] / "plugins" / "autofit-antigravity"
    )
    manifest_path = plugin_dir / "plugin.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text())

    # Strictly adheres to Antigravity plugin.json schema (no unknown top-level keys)
    assert set(manifest.keys()) <= ALLOWED_PLUGIN_FIELDS
    assert manifest["name"] == "autofit-antigravity"
    assert len(manifest["suggestedPrompts"]) == 3
    assert (plugin_dir / manifest["logo"]).is_file()

    mcp_cfg = json.loads((plugin_dir / "mcp_config.json").read_text())
    assert "autofit-antigravity" in mcp_cfg["mcpServers"]
    srv = mcp_cfg["mcpServers"]["autofit-antigravity"]
    assert srv["command"] == "autofit-mcp"

    skill_md = plugin_dir / "skills" / "autofit" / "SKILL.md"
    assert skill_md.is_file()
    text = skill_md.read_text()
    assert "name: autofit" in text and "gemini-4-carbon" in text
    assert (plugin_dir / "rules" / "AGENTS.md").is_file()

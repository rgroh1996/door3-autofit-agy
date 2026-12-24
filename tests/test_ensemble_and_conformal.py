"""Offline unit tests for Cross-LLM ensemble pooling spaces and conformal alerting."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from autofit_agy.council.conformal import ConformalSLAPolicy
from autofit_agy.council.ensemble_lab import (
    from_blend_space,
    greedy_select_in_space,
    oof_diversity_matrix,
    to_blend_space,
)


def test__blend_space_roundtrip_and_monotonicity() -> None:
    p = np.array([0.02, 0.15, 0.50, 0.85, 0.99])
    for space in ("linear", "logit"):
        rt = from_blend_space(to_blend_space(p, space), space)
        assert np.allclose(rt, p, atol=1e-5)
    ranks = from_blend_space(to_blend_space(p, "rank"), "rank")
    assert np.all(np.diff(ranks) > 0)


def test__rank_and_logit_pooling__beat_linear_under_miscalibrated_sharp_member() -> None:
    rng = np.random.RandomState(7)
    n = 600
    latent_geo = rng.normal(0, 1.1, size=n)
    latent_vol = rng.normal(0, 0.95, size=n)
    y = (latent_geo + latent_vol + rng.normal(0, 0.55, size=n) > 0.5).astype(int)

    # Agent A (e.g. Gemini): discovers geodesic feature, compressed scale 0.02..0.09
    agent_a = 0.02 + 0.07 * (1.0 / (1.0 + np.exp(-1.8 * latent_geo)))
    # Agent B (e.g. Codex): discovers volumetric feature, overconfident scale 0.005..0.995
    agent_b = 1.0 / (1.0 + np.exp(-4.5 * latent_vol))

    cands = {"gemini_agy": agent_a, "codex_gpt": agent_b}
    lin = greedy_select_in_space(cands, y, roc_auc_score, space="linear", max_size=10)
    rnk = greedy_select_in_space(cands, y, roc_auc_score, space="rank", max_size=10)
    lgt = greedy_select_in_space(cands, y, roc_auc_score, space="logit", max_size=10)

    # Regime 1 (arbitrary monotone compression): Rank pooling is invariant to ANY
    # monotone distortion and strictly beats both single models, linear, and raw logit.
    best_single = max(roc_auc_score(y, agent_a), roc_auc_score(y, agent_b))
    assert rnk.oof_score > best_single
    assert rnk.oof_score > lin.oof_score
    assert rnk.oof_score >= lgt.oof_score

    # Regime 2 (logistic shift without affine floor): Logit pooling recovers exact
    # linear log-odds and beats best single model.
    cands_logit = {
        "a": 1.0 / (1.0 + np.exp(-1.5 * latent_geo - 2.2)),
        "b": 1.0 / (1.0 + np.exp(-1.8 * latent_vol + 1.8)),
    }
    lgt2 = greedy_select_in_space(
        cands_logit, y, roc_auc_score, space="logit", max_size=10
    )
    assert lgt2.oof_score > max(
        roc_auc_score(y, cands_logit["a"]), roc_auc_score(y, cands_logit["b"])
    )

    # Log-loss optimization works cleanly with lower_is_better=True
    ll_res = greedy_select_in_space(
        cands, y, log_loss, space="logit", lower_is_better=True, max_size=10
    )
    assert ll_res.oof_score <= min(log_loss(y, agent_a), log_loss(y, agent_b)) + 1e-9

    # Held-out test blending preserves shape and probability bounds
    test_blend = rnk.blend_predictions(
        {"gemini_agy": agent_a[:50], "codex_gpt": agent_b[:50]}
    )
    assert test_blend.shape == (50,)
    assert np.all((test_blend > 0.0) & (test_blend < 1.0))


def test__oof_diversity_matrix__captures_orthogonal_vs_collinear_agents() -> None:
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    a1 = np.array([0.10, 0.80, 0.15, 0.75, 0.82, 0.12, 0.20, 0.85])
    a2 = np.array([0.11, 0.79, 0.16, 0.74, 0.81, 0.13, 0.21, 0.84])
    b1 = np.array([0.35, 0.65, 0.10, 0.92, 0.55, 0.28, 0.08, 0.72])
    mat = oof_diversity_matrix({"agy_1": a1, "agy_2": a2, "codex_1": b1}, y)
    assert mat["names"] == ["agy_1", "agy_2", "codex_1"]
    # Same-vendor near-duplicate correlation > cross-vendor correlation
    assert mat["logit_pearson"][0][1] > mat["logit_pearson"][0][2]


def test__conformal_sla_policy__mondrian_coverage_and_tiered_alerts() -> None:
    rng = np.random.RandomState(42)
    y_oof = (rng.uniform(size=800) < 0.15).astype(int)
    probs_oof = np.clip(
        0.08 + 0.55 * y_oof + rng.normal(0, 0.12, size=800), 0.005, 0.99
    )
    policy = ConformalSLAPolicy(alpha=0.10).fit(probs_oof, y_oof)

    # Check empirical Mondrian coverage on exchangeable calibration-like draw
    y_te = (rng.uniform(size=400) < 0.15).astype(int)
    probs_te = np.clip(0.08 + 0.55 * y_te + rng.normal(0, 0.12, size=400), 0.005, 0.99)
    decs = policy.decide([f"ord_{i}" for i in range(len(y_te))], probs_te)
    covered = [y_te[i] in decs[i].conformal_prediction_set for i in range(len(y_te))]
    assert float(np.mean(covered)) >= 0.85

    # Verify the three operational routing tiers
    sample = policy.decide(["low", "mid", "high"], np.array([0.03, 0.22, 0.65]))
    assert sample[0].action == "APPROVE_STANDARD_SLA" and not sample[0].alert_raised
    assert sample[1].action == "EXTEND_SLA_WINDOW_ALERT" and sample[1].alert_raised
    assert (
        sample[2].action == "UPGRADE_EXPRESS_CARRIER"
        and sample[2].alert_severity == "CRITICAL"
    )


def test__conformal_sla_policy__unfitted_raises() -> None:
    with pytest.raises(RuntimeError, match="fit on OOF"):
        ConformalSLAPolicy().decide(["ord_1"], np.array([0.5]))

"""Split-conformal SLA risk calibration and post-training carrier decision policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class SLADecision:
    """Post-training operational decision and alert for one incoming order."""

    order_id: str
    breach_probability: float
    conformal_p_value_breach: float
    conformal_prediction_set: list[int]
    risk_percentile: float
    expected_unmitigated_cost_brl: float
    action: str
    alert_raised: bool
    alert_severity: str
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


class ConformalSLAPolicy:
    """Mondrian / class-conditional conformal calibrator + cost-sensitive router.

    Calibrated directly on Autofit's locked out-of-fold probability estimates so
    new incoming orders at `/decision` receive finite-sample valid conformal
    prediction sets and cost-optimal carrier alerts without refitting TabPFN.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        breach_penalty_brl: float = 85.0,
        express_upgrade_cost_brl: float = 14.0,
        sla_buffer_extension_cost_brl: float = 6.0,
    ) -> None:
        self.alpha = alpha
        self.breach_penalty_brl = breach_penalty_brl
        self.express_upgrade_cost_brl = express_upgrade_cost_brl
        self.sla_buffer_extension_cost_brl = sla_buffer_extension_cost_brl
        self.sorted_oof_probs_: np.ndarray | None = None
        self.pos_nonconformity_: np.ndarray | None = None
        self.neg_nonconformity_: np.ndarray | None = None
        self.express_threshold_: float = 0.30
        self.buffer_threshold_: float = 0.16

    def fit(self, oof_probas: np.ndarray, y_true: np.ndarray) -> ConformalSLAPolicy:
        """Fit Mondrian conformal nonconformity distributions and cost thresholds."""
        probs = np.asarray(oof_probas, dtype=float)
        y = np.asarray(y_true, dtype=int)
        self.sorted_oof_probs_ = np.sort(probs)
        # Nonconformity score s(x, y) = 1 - P(Y = y | X = x)
        self.pos_nonconformity_ = np.sort(1.0 - probs[y == 1])
        self.neg_nonconformity_ = np.sort(probs[y == 0])

        # Expected cost under 3 actions assuming express carrier cuts breach risk
        # by 65% and proactive SLA window extension cuts customer escalation cost
        # by 40%.
        # Standard: p * C_breach
        # Buffer alert: C_buf + 0.60 * p * C_breach  => beats standard when 0.40*p*C_b > C_buf
        # Express alert: C_exp + 0.35 * p * C_breach => beats buffer when 0.25*p*C_b > (C_exp - C_buf)
        self.buffer_threshold_ = float(
            self.sla_buffer_extension_cost_brl / (0.40 * self.breach_penalty_brl)
        )
        self.express_threshold_ = float(
            (self.express_upgrade_cost_brl - self.sla_buffer_extension_cost_brl)
            / (0.25 * self.breach_penalty_brl)
        )
        return self

    def decide(self, order_ids: list[str], probas: np.ndarray) -> list[SLADecision]:
        """Score incoming orders and emit structured operational alerts."""
        if (
            self.sorted_oof_probs_ is None
            or self.pos_nonconformity_ is None
            or self.neg_nonconformity_ is None
        ):
            raise RuntimeError("ConformalSLAPolicy must be fit on OOF predictions first")

        decisions: list[SLADecision] = []
        n_pos = len(self.pos_nonconformity_)
        n_neg = len(self.neg_nonconformity_)
        n_all = len(self.sorted_oof_probs_)

        for oid, p_raw in zip(order_ids, np.asarray(probas, dtype=float)):
            p = float(np.clip(p_raw, 0.0, 1.0))
            s_pos = 1.0 - p
            s_neg = p
            # Finite-sample Mondrian conformal p-values:
            # p_val(y) = (1 + #{i : s_i >= s(x, y)}) / (n_y + 1)
            ge_pos = n_pos - int(
                np.searchsorted(self.pos_nonconformity_, s_pos, side="left")
            )
            ge_neg = n_neg - int(
                np.searchsorted(self.neg_nonconformity_, s_neg, side="left")
            )
            pval_pos = (1.0 + ge_pos) / (n_pos + 1.0)
            pval_neg = (1.0 + ge_neg) / (n_neg + 1.0)

            pred_set: list[int] = []
            if pval_neg > self.alpha:
                pred_set.append(0)
            if pval_pos > self.alpha:
                pred_set.append(1)

            pct = (
                100.0
                * float(np.searchsorted(self.sorted_oof_probs_, p, side="right"))
                / max(n_all, 1)
            )
            exp_cost = round(p * self.breach_penalty_brl, 2)

            if p >= self.express_threshold_:
                action = "UPGRADE_EXPRESS_CARRIER"
                alert = True
                severity = "CRITICAL"
                rationale = (
                    f"SLA breach risk {p:.1%} (P{pct:.0f}) exceeds express-reroute "
                    f"threshold ({self.express_threshold_:.1%}); expected penalty "
                    f"R${exp_cost:.2f} > R${self.express_upgrade_cost_brl:.2f} upgrade."
                )
            elif p >= self.buffer_threshold_ or (1 in pred_set and 0 not in pred_set):
                action = "EXTEND_SLA_WINDOW_ALERT"
                alert = True
                severity = "WARNING"
                rationale = (
                    f"Elevated transit risk {p:.1%} (P{pct:.0f}, conformal p1={pval_pos:.2f}); "
                    f"pad customer delivery estimate & notify seller dispatch."
                )
            else:
                action = "APPROVE_STANDARD_SLA"
                alert = False
                severity = "NONE"
                rationale = (
                    f"Nominal risk {p:.1%} (P{pct:.0f}); standard carrier SLA holds."
                )

            decisions.append(
                SLADecision(
                    order_id=str(oid),
                    breach_probability=round(p, 4),
                    conformal_p_value_breach=round(float(pval_pos), 4),
                    conformal_prediction_set=pred_set,
                    risk_percentile=round(pct, 1),
                    expected_unmitigated_cost_brl=exp_cost,
                    action=action,
                    alert_raised=alert,
                    alert_severity=severity,
                    rationale=rationale,
                )
            )
        return decisions

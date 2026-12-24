"""Clean scientific benchmark figures from `outputs/council_results.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

CHARCOAL = "#1f2937"
SLATE = "#64748b"
MUTED_GRAY = "#94a3b8"
GEMINI_GREEN = "#2e7d32"
CODEX_BLUE = "#2b5c8f"
CLAUDE_RED = "#b84a39"
TEAL_PHYS = "#3d7a74"
COUNCIL_DARK = "#1e293b"
BROWN_TE = "#8c564b"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.8,
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "axes.grid": True,
            "grid.alpha": 0.45,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "xtick.color": "#334155",
            "ytick.color": "#1e293b",
        }
    )


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def render_council_overview(results: dict[str, Any], out_path: Path) -> Path:
    """Render 3-panel scientific figure: OOT generalization, OOF rank corr, pooling."""
    _apply_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(15.6, 4.7), gridspec_kw={"width_ratios": [1.45, 0.95, 0.92]}
    )

    # --- (a) Locked 4-Fold CV vs Out-of-Time March 2018 Holdout ---
    ax = axes[0]
    _despine(ax)
    rows: list[tuple[str, float, float, str]] = []

    baselines = results.get("baselines") or {}
    if "TabPFN-4 (001_baseline, Primary Table Only)" in baselines:
        b = baselines["TabPFN-4 (001_baseline, Primary Table Only)"]
        if b.get("test_metrics"):
            rows.append(
                (
                    "TabPFN-4 (1 table, no agent)",
                    b["oof_metrics"]["roc_auc"],
                    b["test_metrics"]["roc_auc"],
                    MUTED_GRAY,
                )
            )
    if "HistGBDT (Basic Multi-Table DFS)" in baselines:
        b = baselines["HistGBDT (Basic Multi-Table DFS)"]
        rows.append(
            (
                "HistGBDT (multi-table DFS)",
                b["oof_metrics"]["roc_auc"],
                b["test_metrics"]["roc_auc"],
                SLATE,
            )
        )

    sess = results.get("sessions") or {}
    sup = results.get("super_ensembles") or {}

    if "claude_unsteered" in sess and sess["claude_unsteered"].get("final_test_metrics"):
        s = sess["claude_unsteered"]
        rows.append(
            (
                "Claude Opus 5.5 (Claude Code)",
                s["final_oof_metrics"]["roc_auc"],
                s["final_test_metrics"]["roc_auc"],
                CLAUDE_RED,
            )
        )
    if "agy_unsteered" in sess and sess["agy_unsteered"].get("final_test_metrics"):
        s = sess["agy_unsteered"]
        rows.append(
            (
                "Gemini 4 Carbon (Antigravity)",
                s["final_oof_metrics"]["roc_auc"],
                s["final_test_metrics"]["roc_auc"],
                GEMINI_GREEN,
            )
        )
    if "agy_steered_physics" in sess and sess["agy_steered_physics"].get("final_test_metrics"):
        s = sess["agy_steered_physics"]
        rows.append(
            (
                "Gemini 4 + physics steer",
                s["final_oof_metrics"]["roc_auc"],
                s["final_test_metrics"]["roc_auc"],
                TEAL_PHYS,
            )
        )
    if "single_vendor_gemini_3x_pool" in sup:
        g3 = sup["single_vendor_gemini_3x_pool"]["linear"]
        if g3.get("test_metrics"):
            rows.append(
                (
                    "3x Gemini pool (linear)",
                    g3["oof_metrics"]["roc_auc"],
                    g3["test_metrics"]["roc_auc"],
                    "#559e54",
                )
            )
    if "codex_unsteered" in sess and sess["codex_unsteered"].get("final_test_metrics"):
        s = sess["codex_unsteered"]
        rows.append(
            (
                "GPT-6-Luna (OpenAI Codex)",
                s["final_oof_metrics"]["roc_auc"],
                s["final_test_metrics"]["roc_auc"],
                CODEX_BLUE,
            )
        )
    if "unsteered_3vendor_council" in sup and sup["unsteered_3vendor_council"]["rank"].get("test_metrics"):
        u_rk = sup["unsteered_3vendor_council"]["rank"]
        rows.append(
            (
                "3-LLM Council (1x each, rank)",
                u_rk["oof_metrics"]["roc_auc"],
                u_rk["test_metrics"]["roc_auc"],
                "#334155",
            )
        )
    if "steered_full_council" in sup and sup["steered_full_council"]["rank"].get("test_metrics"):
        f_rk = sup["steered_full_council"]["rank"]
        rows.append(
            (
                "Full Council (5 runs, rank)",
                f_rk["oof_metrics"]["roc_auc"],
                f_rk["test_metrics"]["roc_auc"],
                COUNCIL_DARK,
            )
        )

    y_pos = np.arange(len(rows))
    cv_vals = [r[1] for r in rows]
    te_vals = [r[2] for r in rows]
    colors = [r[3] for r in rows]

    h = 0.35
    ax.barh(
        y_pos - h / 2,
        cv_vals,
        height=h,
        color="#cbd5e1",
        edgecolor="#64748b",
        linewidth=0.7,
        label="4-fold CV (Jan-Feb)",
    )
    bars_te = ax.barh(
        y_pos + h / 2,
        te_vals,
        height=h,
        color=colors,
        alpha=0.92,
        label="March holdout (3.18x shift)",
    )

    ax.axvline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=0)
    ax.set_xlim(0.46, 0.76)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlabel("ROC-AUC", fontsize=9.8)
    ax.set_title("(a) CV vs. out-of-time crisis holdout", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, edgecolor="#cbd5e1")
    for bar, val in zip(bars_te, te_vals):
        x_txt = max(val + 0.003, 0.5035) if val < 0.50 else val + 0.003
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.2,
            color=CHARCOAL,
        )

    # --- (b) Pairwise OOF Spearman Rank Correlation ---
    ax2 = axes[1]
    ax2.grid(False)
    div = (results.get("diversity") or {}).get("cross_vendor") or {}
    names = div.get("names") or []
    mat = np.asarray(div.get("rank_spearman") or [[1.0]])
    short_names = [
        n.replace("agy_unsteered", "Gemini 4\n(agy)")
        .replace("codex_unsteered", "GPT-6-Luna\n(codex)")
        .replace("claude_unsteered", "Claude Opus\n(claude)")
        for n in names
    ]
    im = ax2.imshow(mat, cmap="Blues", vmin=0.72, vmax=1.0)
    ax2.set_xticks(range(len(short_names)))
    ax2.set_yticks(range(len(short_names)))
    ax2.set_xticklabels(short_names, fontsize=8.7)
    ax2.set_yticklabels(short_names, fontsize=8.7)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "#ffffff" if val > 0.89 else CHARCOAL
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_c, fontsize=9.3)
    sv = (results.get("diversity") or {}).get("single_vendor_3x_gemini") or {}
    w_mat = np.asarray(sv.get("rank_spearman") or [])
    subtitle = ""
    if w_mat.ndim == 2 and w_mat.shape[0] >= 2:
        off_w = w_mat[~np.eye(w_mat.shape[0], dtype=bool)].mean()
        off_c = mat[~np.eye(mat.shape[0], dtype=bool)].mean() if mat.shape[0] >= 2 else off_w
        subtitle = f"\n(3 vendors: {off_c:.3f} vs. 3x Gemini: {off_w:.3f})"
    ax2.set_title(f"(b) OOF Spearman rank corr.{subtitle}", fontsize=10.5, fontweight="bold", pad=8)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # --- (c) Greedy OOF Pooling Space ---
    ax3 = axes[2]
    _despine(ax3)
    pool_group = (
        sup.get("unsteered_3vendor_council")
        if (sup.get("unsteered_3vendor_council") or {}).get("rank", {}).get("test_metrics")
        else (sup.get("steered_full_council") or {})
    )
    spaces = [s for s in ("linear", "logit", "rank") if s in pool_group and pool_group[s].get("test_metrics")]
    if spaces:
        x = np.arange(len(spaces))
        oof_s = [pool_group[s]["oof_metrics"]["roc_auc"] for s in spaces]
        te_s = [pool_group[s]["test_metrics"]["roc_auc"] for s in spaces]
        w = 0.36
        b1 = ax3.bar(x - w / 2, oof_s, width=w, color="#cbd5e1", edgecolor="#64748b", linewidth=0.7, label="4-fold OOF")
        b2 = ax3.bar(x + w / 2, te_s, width=w, color=CODEX_BLUE, alpha=0.92, label="March holdout")
        ax3.set_ylim(0.680, 0.720)
        ax3.set_xticks(x)
        ax3.set_xticklabels(spaces, fontsize=9.5)
        for bar in (*b1, *b2):
            v = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8)
        ax3.legend(loc="upper left", ncol=2, fontsize=7.9, frameon=True, edgecolor="#cbd5e1")
    ax3.set_ylabel("ROC-AUC", fontsize=9.8)
    ax3.set_title("(c) 3-LLM Council pooling space", fontsize=10.5, fontweight="bold", pad=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_steering_and_serving(results: dict[str, Any], out_path: Path) -> Path:
    """Render 2-panel scientific figure: steering trajectory + conformal serving cost."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.4))
    _despine(ax1)
    _despine(ax2)

    sess = results.get("sessions") or {}
    max_len = 1
    for key, label, col, marker in (
        ("agy_unsteered", "Gemini 4 (unsteered -> 0.7050)", GEMINI_GREEN, "o"),
        ("agy_steered_physics", "Gemini 4 (physics steer -> 0.7022 ens)", TEAL_PHYS, "s"),
        ("codex_unsteered", "GPT-6-Luna (unsteered -> 0.6939)", CODEX_BLUE, "^"),
        ("agy_steered", "Gemini 4 (target-enc steer -> 0.6213 drop)", BROWN_TE, "x"),
        ("claude_unsteered", "Claude Opus 5.5 (unsteered -> 0.6871)", CLAUDE_RED, "D"),
    ):
        if key not in sess:
            continue
        exps = [e for e in sess[key]["experiments"] if e.get("cv_roc_auc") is not None]
        if not exps:
            continue
        xs = np.arange(1, len(exps) + 1)
        max_len = max(max_len, len(exps))
        scores = [float(e["cv_roc_auc"]) for e in exps]
        running_best = np.maximum.accumulate(scores)
        if key == "agy_steered_physics":
            running_best[-1] = max(running_best[-1], float(sess[key]["final_oof_metrics"]["roc_auc"]))
        ax1.plot(xs, running_best, marker=marker, linewidth=1.8, markersize=5.5, color=col, label=label)
        ax1.plot(xs, scores, linestyle=":", linewidth=1.0, color=col, alpha=0.55)

        if key == "agy_steered":
            for idx, e in enumerate(exps, start=1):
                if "user_" in e["name"]:
                    ax1.annotate(
                        "Target-encoding steer\n(0.6869 -> 0.6213)",
                        xy=(idx, scores[idx - 1]),
                        xytext=(1.62, 0.603),
                        arrowprops={"arrowstyle": "->", "color": BROWN_TE, "lw": 1.0},
                        fontsize=8.2,
                        color=BROWN_TE,
                    )
                    break

    ax1.set_xticks(list(range(1, max_len + 1)))
    ax1.set_xlabel("Succeeded experiment index (1 = primary-table baseline)", fontsize=9.6)
    ax1.set_ylabel("4-fold CV ROC-AUC (solid = best, dotted = trial)", fontsize=9.6)
    ax1.set_title("(a) CV progression and domain steering ablation", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, edgecolor="#cbd5e1")

    conf = results.get("conformal_post_training") or {}
    if conf:
        cats = ["Unmitigated\nSLA penalties", "Conformal /decision\ntotal cost", "Net carrier\nsavings"]
        vals = [
            conf["unmitigated_penalty_brl"],
            conf["policy_total_cost_brl"],
            conf["net_savings_brl"],
        ]
        cols = [CLAUDE_RED, CODEX_BLUE, GEMINI_GREEN]
        bars = ax2.bar(cats, vals, color=cols, width=0.46, alpha=0.9)
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + max(vals) * 0.018,
                f"R$ {v:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
            )
        ax2.set_ylim(0, max(vals) * 1.16)
        bcov = conf["breach_class_coverage"] * 100
        rec = conf["breach_alert_recall"] * 100
        ax2.set_title(
            f"(b) Post-training /decision cost on 1,500 crisis orders\n"
            f"(Mondrian breach coverage {bcov:.1f}% vs. 90% target; {rec:.1f}% delays flagged)",
            fontsize=10.3,
            fontweight="bold",
            pad=8,
        )
        ax2.set_ylabel("Cost in BRL (R$)", fontsize=9.6)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    res_path = root / "outputs" / "council_results.json"
    results = json.loads(res_path.read_text())
    p1 = render_council_overview(results, root / "outputs" / "council_overview.png")
    p2 = render_steering_and_serving(results, root / "outputs" / "steering_and_serving.png")
    print(f"Rendered {p1} and {p2}")


if __name__ == "__main__":
    main()

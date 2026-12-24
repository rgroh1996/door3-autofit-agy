"""Build and execute a concise, visual `demo.ipynb`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> Path:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        new_markdown_cell(
            "# `Autofit` on Antigravity/Gemini & Cross-LLM Ensembling\n\n"
            "**Advent of TabPFN-4 · Door 03 (`Impress the Grandmaster` — Track B)** — "
            "porting `Autofit`'s inner coding loop to `Antigravity` (`agy` / Gemini 4), comparing 3 coding LLMs on identical folds with frozen `TabPFN-4`, and serving conformal alerts without Claude Code."
        ),
        new_code_cell(
            "from IPython.display import Image, display\n"
            "display(Image(filename='docs/architecture.png', width=940))"
        ),
        new_markdown_cell(
            "## 1. `autofit.agents.antigravity` Registration\n\n"
            "Stdlib-only `Antigravity` backend registered alongside `ClaudeCode` and `Codex` (`live_cost=True`)."
        ),
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from autofit import agents\n\n"
            "display(pd.DataFrame([\n"
            "    {'agent': a.name, 'cli': a.program, 'vendor': a.vendor, 'live_cost': a.live_cost, 'models': ', '.join(a.models)}\n"
            "    for a in agents.AGENTS\n"
            "]))"
        ),
        new_markdown_cell(
            "## 2. 6-Table Olist Carrier Delays: 4-Fold CV vs. Out-of-Time Test (`3.18x` Shift)\n\n"
            "`2,000` Jan–Feb 2018 orders (`6.25%` late) across 4 locked folds + 5 lookup tables → 14-day embargo → `1,500` March orders (`19.87%` late)."
        ),
        new_code_cell(
            "res = json.loads(Path('outputs/council_results.json').read_text())\n"
            "rows = []\n"
            "for key, label in [\n"
            "    ('TabPFN-4 (001_baseline, Primary Table Only)', 'TabPFN-4 (1 table, no agent)'),\n"
            "    ('HistGBDT (Basic Multi-Table DFS)', 'HistGBDT (multi-table DFS)'),\n"
            "]:\n"
            "    b = res['baselines'][key]\n"
            "    rows.append({'System': label, 'Exps': '0', 'CV AUC': round(b['oof_metrics']['roc_auc'], 4), 'Test AUC': round(b['test_metrics']['roc_auc'], 4), 'Test PR-AUC': round(b['test_metrics']['pr_auc'], 4), 'Cost ($)': 0.0})\n"
            "for tag, label in [\n"
            "    ('claude_unsteered', 'Claude Code (claude-opus-5-5)'),\n"
            "    ('codex_unsteered', 'OpenAI Codex (gpt-6-luna)'),\n"
            "    ('agy_unsteered', 'Antigravity (gemini-4-carbon)'),\n"
            "    ('agy_steered', 'Antigravity + target-enc steer'),\n"
            "    ('agy_steered_physics', 'Antigravity + domain-structure steer'),\n"
            "]:\n"
            "    s = res['sessions'][tag]\n"
            "    n_ag = max(0, s['experiments_total'] - 1)\n"
            "    rows.append({'System': label, 'Exps': f'1+{n_ag}', 'CV AUC': round(s['final_oof_metrics']['roc_auc'], 4), 'Test AUC': round(s['final_test_metrics']['roc_auc'], 4), 'Test PR-AUC': round(s['final_test_metrics']['pr_auc'], 4), 'Cost ($)': round(s['cost_usd'], 2)})\n"
            "for gname, sp, mtags, label in [\n"
            "    ('single_vendor_gemini_3x_pool', 'linear', ['agy_unsteered', 'agy_steered', 'agy_steered_physics'], '3x Gemini pool (linear)'),\n"
            "    ('unsteered_3vendor_council', 'linear', ['agy_unsteered', 'codex_unsteered', 'claude_unsteered'], '3-LLM Council (linear)'),\n"
            "    ('unsteered_3vendor_council', 'rank', ['agy_unsteered', 'codex_unsteered', 'claude_unsteered'], '3-LLM Council (rank)'),\n"
            "    ('steered_full_council', 'rank', ['agy_unsteered', 'agy_steered', 'agy_steered_physics', 'codex_unsteered', 'claude_unsteered'], 'Full Council (5 runs, rank)'),\n"
            "]:\n"
            "    d = res['super_ensembles'][gname][sp]\n"
            "    tot_ag = sum(max(0, res['sessions'][t]['experiments_total'] - 1) for t in mtags)\n"
            "    rows.append({'System': label, 'Exps': f'{len(mtags)} runs ({tot_ag} exps)', 'CV AUC': round(d['oof_metrics']['roc_auc'], 4), 'Test AUC': round(d['test_metrics']['roc_auc'], 4), 'Test PR-AUC': round(d['test_metrics']['pr_auc'], 4), 'Cost ($)': round(sum(res['sessions'][t]['cost_usd'] for t in mtags), 2)})\n"
            "display(pd.DataFrame(rows))"
        ),
        new_code_cell(
            "display(Image(filename='outputs/council_overview.png', width=940))\n"
            "display(Image(filename='outputs/steering_and_serving.png', width=900))"
        ),
        new_markdown_cell(
            "## 3. Cross-Vendor vs. Same-Vendor OOF Spearman Correlation\n\n"
            "Three `Gemini 4` runs average `0.961` rank correlation, whereas `Gemini x Codex` drops to `0.780` (`3-vendor mean = 0.846`)."
        ),
        new_code_cell(
            "cross, same = res['diversity']['cross_vendor'], res['diversity']['single_vendor_3x_gemini']\n"
            "display(pd.DataFrame(cross['rank_spearman'], index=cross['names'], columns=cross['names']).round(3))\n"
            "display(pd.DataFrame(same['rank_spearman'], index=same['names'], columns=same['names']).round(3))"
        ),
        new_markdown_cell(
            "## 4. Post-Training `/decision` Conformal Serving (`autofit-studio`)\n\n"
            "Class-conditional Mondrian conformal calibration (`alpha = 0.10`) preserves `99.7%` positive-class coverage under the `3.18x` shift (overall coverage is `79.7%` because risky non-breaches expand to `{0, 1}` prediction sets)."
        ),
        new_code_cell(
            "from fastapi.testclient import TestClient\n"
            "from autofit_agy.studio.app import create_app\n\n"
            "display(pd.DataFrame([res['conformal_post_training']]))\n"
            "app = create_app(session_root='.autofit_sessions', outputs_dir='outputs')\n"
            "client = TestClient(app)\n"
            "y_tr = pd.read_csv('data/olist_sla/train.csv')['sla_breach'].to_numpy(int)\n"
            "rng = np.random.RandomState(0)\n"
            "oof_demo = np.clip(0.05 + 0.35 * y_tr + rng.normal(0, 0.04, len(y_tr)), 0.01, 0.95)\n"
            "app.state.service.deploy_custom(\n"
            "    name='3-LLM Council (rank)',\n"
            "    predict_fn=lambda df, _: np.asarray(df['demo_risk'], dtype=float),\n"
            "    oof_probas=oof_demo,\n"
            "    y_true=y_tr,\n"
            "    alpha=0.10,\n"
            ")\n"
            "dec = client.post('/decision', json={'rows': [\n"
            "    {'order_id': 'ord_sp_ok', 'demo_risk': 0.05},\n"
            "    {'order_id': 'ord_ba_pad', 'demo_risk': 0.24},\n"
            "    {'order_id': 'ord_rj_exp', 'demo_risk': 0.46},\n"
            "]}).json()\n"
            "print('Sessions in autofit-studio:', len(client.get('/api/sessions').json()['sessions']))\n"
            "display(pd.DataFrame(dec['decisions'])[['order_id', 'breach_probability', 'conformal_prediction_set', 'action', 'alert_severity']])"
        ),
    ]
    nb.cells = cells
    out_nb = ROOT / "demo.ipynb"
    nbformat.write(nb, out_nb)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=120",
            str(out_nb),
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"Built and executed {out_nb}")
    return out_nb


if __name__ == "__main__":
    build_notebook()

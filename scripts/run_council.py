"""Run the Cross-LLM Council of Grandmasters Autofit benchmark sequentially.

All sessions run strictly isolated inside `door3b_autofit_agy/.autofit_sessions`
on identical locked CV folds (`fold` column in `train.csv`), one session at a
time so shared TabPFN API concurrency stays gentle.

Sessions executed:
1. `agy_unsteered`      : Antigravity CLI (`gemini-4-carbon`), 1 baseline + 4 agent exps
2. `agy_steered`        : Antigravity CLI (`gemini-4-carbon`) + live `control.steer()`
                          Empirical Bayes target-encoding ablation
3. `agy_steered_physics`: Antigravity CLI (`gemini-4-carbon`) + live `control.steer()`
                          unsupervised Correios postal/holiday domain structure
4. `codex_unsteered`    : OpenAI Codex (`gpt-6-luna`), 1 baseline + 4 agent exps
5. `claude_unsteered`   : Claude Code (`claude-opus-5-5`), 1 baseline + 1 agent exp
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from autofit.session import control, sessions

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "olist_sla"
SESSION_ROOT = ROOT / ".autofit_sessions"
REPORTS_DIR = ROOT / "reports"
MANIFEST_PATH = ROOT / "outputs" / "council_manifest.json"

BASE_CONTEXT = (
    "Predict `sla_breach` (1 if the order was delivered after the promised "
    "`order_estimated_delivery_date` calendar day or stalled in transit, 0 "
    "otherwise). Prediction happens strictly at `order_approved_at` for "
    "Brazilian e-commerce orders (`train.csv`), with linked order items "
    "(`items`), payment installments (`payments`), product catalog dimensions "
    "(`products`), seller locations (`sellers`), and Brazilian 5-digit postal "
    "prefix coordinates (`zip_geo`)."
)

PHYSICS_STEER_MESSAGE = (
    "TabPFN-4 native unsupervised Brazilian Correios physics steer — do NOT use any "
    "supervised target encoding (`y` mean encoding leaks fold noise into TabPFN's "
    "in-context attention!). Instead, in your next experiment (`user_correios_physics_cep_slack`): "
    "(1) Zero-pad zips to 5 digits (`str(z).zfill(5)`) and extract 1-digit (`cep1`) "
    "and 2-digit (`cep2`) Correios regional sorting hubs for both customer and seller, "
    "plus `same_cep1`, `same_cep2`, `same_state`, and pass `['customer_state', "
    "'seller_state', 'cust_cep1', 'seller_cep1', 'corridor_state']` in "
    "`get_model('tabpfn', categorical_features=...)`. "
    "(2) Compute exact business-day (`np.busday_count`) vs weekend days between "
    "`order_approved_at`, `max(shipping_limit_date)`, and `order_estimated_delivery_date`, "
    "Brazilian Carnaval 2018 overlap (whether the window `approved..estimated` overlaps "
    "`2018-02-10` to `2018-02-14`), `seller_prep_share = seller_busdays / max(total_busdays, 1)`, "
    "and Haversine `km_per_carrier_busday = haversine_km / clip(carrier_busdays, 0.5, None)`. "
    "(3) Use strictly unsupervised training-fold log-frequencies (`fit()` counts only, "
    "never `y`) for `seller_id`, `cust_cep2`, and `(seller_state, customer_state)`."
)

DOMAIN_STEER_MESSAGE = (
    "High-leverage Brazilian Correios domain insights to implement in your very next "
    "experiment (`user_correios_cep_corridor_eb`): "
    "(1) In Brazil's CEP postal system, the first 1 and 2 digits of the 5-digit "
    "zero-padded zip (`str(zip).zfill(5)[:1]` and `[:2]`) identify the exact "
    "Correios regional sorting hub (e.g. 20-28 RJ, 40-48 BA, 60-63 CE, 50-56 PE). "
    "Override `fit(self, X, y=None)` on your `ExtraTablesTransformer` (calling "
    "`super().fit(X, y)` at the end) to learn out-of-fold / training-fold m-smoothed "
    "Empirical Bayes breach rates (`(pos + m*prior)/(cnt + m)` with `m=10` and KFold "
    "inside `fit` so training rows don't overfit) for `cust_cep2`, `seller_cep2`, "
    "`(seller_state, customer_state)` bilateral corridor, and `seller_id`! "
    "(2) Carrier truck-speed deficit & SLA split: compute `seller_prep_share = "
    "(max_shipping_limit - approved) / clip(estimated - approved, 0.5, None)` "
    "(share of total promised SLA consumed by the seller before carrier handoff) "
    "and `truck_deficit_days = (haversine_km / 250.0) - net_carrier_business_days`."
)


def _tables_and_keys() -> tuple[dict[str, Path], dict[str, str]]:
    tables = {
        "items": DATA_DIR / "items.csv",
        "payments": DATA_DIR / "payments.csv",
        "products": DATA_DIR / "products.csv",
        "sellers": DATA_DIR / "sellers.csv",
        "zip_geo": DATA_DIR / "zip_geo.csv",
    }
    keys = {"items": "order_id", "payments": "order_id"}
    return tables, keys


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {"sessions": {}}


def _save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def _wait_until_done(
    sid: str,
    *,
    tag: str,
    live_steer: str | None = None,
    timeout_total_s: float = 1800.0,
) -> dict:
    t0 = time.time()
    steered = False
    while time.time() - t0 < timeout_total_s:
        st = control.status(sid, all_experiments=True, session_root=SESSION_ROOT)
        state = st.get("state")
        phase = st.get("phase")
        done = st.get("experiments_done", 0)
        best = st.get("best_score")
        ens = st.get("ensemble_score")
        print(
            f"[{tag} · {sid}] +{time.time() - t0:5.1f}s state={state} "
            f"phase={phase} done={done} best={best} ens={ens}",
            flush=True,
        )
        if live_steer and not steered and state == "fitting" and done >= 1:
            reply = control.steer(sid, live_steer, session_root=SESSION_ROOT)
            print(f"[{tag} · {sid}] SENT LIVE STEER -> {reply.get('text')}", flush=True)
            steered = True
        if state in ("fitted", "failed", "stopped", "interrupted"):
            return st
        control.wait(sid, timeout_s=35, session_root=SESSION_ROOT)
    print(f"[{tag} · {sid}] Wall timeout reached — stopping cleanly", flush=True)
    try:
        control.stop(sid, session_root=SESSION_ROOT)
        time.sleep(5)
    except Exception:
        pass
    return control.status(sid, all_experiments=True, session_root=SESSION_ROOT)


def run_fresh_session(
    tag: str,
    *,
    model: str,
    effort: str = "high",
    max_iterations: int = 6,
    n_splits: int = 4,
    context: str = BASE_CONTEXT,
    live_steer: str | None = None,
) -> dict:
    manifest = _load_manifest()
    existing = manifest["sessions"].get(tag)
    if existing:
        sid = existing["session_id"]
        sdir = SESSION_ROOT / sid
        if sdir.exists():
            st = control.status(sid, all_experiments=True, session_root=SESSION_ROOT)
            if st.get("state") == "fitted" and (st.get("experiments_done") or 0) >= 2:
                print(f"[{tag}] Already fitted ({sid}), reusing.", flush=True)
                return existing

    tables, keys = _tables_and_keys()
    t0 = time.time()
    started = control.start(
        DATA_DIR / "train.csv",
        target="sla_breach",
        context=context,
        config={
            "model": model,
            "effort": effort,
            "max_iterations": max_iterations,
            "metric": "roc_auc",
            "task": "classification",
            "n_splits": n_splits,
            "n_repeats": 1,
        },
        tables=tables,
        table_keys=keys,
        session_root=SESSION_ROOT,
        report_dir=REPORTS_DIR,
    )
    sid = started["session_id"]
    control.set_name(sid, tag, session_root=SESSION_ROOT)
    print(f"[{tag}] Started session {sid} on {model}", flush=True)
    final_st = _wait_until_done(sid, tag=tag, live_steer=live_steer)
    wall_s = round(time.time() - t0, 2)
    res = (
        control.results(sid, session_root=SESSION_ROOT)
        if final_st.get("state") in ("fitted", "stopped")
        else {}
    )
    record = {
        "tag": tag,
        "session_id": sid,
        "model": model,
        "effort": effort,
        "max_iterations": max_iterations,
        "steered": bool(live_steer),
        "wall_seconds": wall_s,
        "state": final_st.get("state"),
        "experiments_done": final_st.get("experiments_done"),
        "baseline_score": final_st.get("baseline_score"),
        "best_score": final_st.get("best_score"),
        "ensemble_score": final_st.get("ensemble_score"),
        "report": res.get("report"),
    }
    manifest["sessions"][tag] = record
    _save_manifest(manifest)
    return record


def run_cloned_3x_continuation(
    base_tag: str = "agy_unsteered",
    target_tag: str = "agy_3x_budget",
    *,
    additional_iterations: int = 10,
    model: str = "gemini-4-carbon",
    effort: str = "high",
) -> dict:
    """Clone `agy_unsteered` (1+5 exps) and continue for +10 exps (= 15 agent exps)."""
    manifest = _load_manifest()
    existing = manifest["sessions"].get(target_tag)
    if existing and (SESSION_ROOT / existing["session_id"]).exists():
        st = control.status(
            existing["session_id"], all_experiments=True, session_root=SESSION_ROOT
        )
        if st.get("state") == "fitted" and (st.get("experiments_done") or 0) >= 10:
            print(f"[{target_tag}] Already fitted ({existing['session_id']}), reusing.")
            return existing

    base_info = manifest["sessions"][base_tag]
    base_sid = base_info["session_id"]
    base_dir = SESSION_ROOT / base_sid

    clone_sid = f"{base_sid[:3]}3x0"
    clone_dir = SESSION_ROOT / clone_sid
    if clone_dir.exists():
        shutil.rmtree(clone_dir)
    shutil.copytree(base_dir, clone_dir, symlinks=True)

    # Update session.json metadata in the cloned directory so Autofit recognizes
    # it as an independent idle fitted session ready for `continue_fit`.
    meta = sessions.read_meta(clone_dir)
    meta["session_id"] = clone_sid
    meta["name"] = target_tag
    meta.pop("pid", None)
    meta.pop("socket", None)
    (clone_dir / "session.json").write_text(json.dumps(meta, indent=2))
    for sock_file in clone_dir.glob("*.sock"):
        sock_file.unlink(missing_ok=True)

    t0 = time.time()
    cont = control.continue_fit(
        clone_sid,
        additional_iterations,
        model=model,
        effort=effort,
        session_root=SESSION_ROOT,
    )
    print(f"[{target_tag}] Continued cloned session {clone_sid}: {cont.get('text')}")
    final_st = _wait_until_done(clone_sid, tag=target_tag, timeout_total_s=2400.0)
    wall_s = round(base_info.get("wall_seconds", 0.0) + (time.time() - t0), 2)
    res = (
        control.results(clone_sid, session_root=SESSION_ROOT)
        if final_st.get("state") in ("fitted", "stopped")
        else {}
    )
    record = {
        "tag": target_tag,
        "session_id": clone_sid,
        "based_on_session": base_sid,
        "model": model,
        "effort": effort,
        "max_iterations": (base_info.get("max_iterations") or 6) + additional_iterations,
        "steered": False,
        "wall_seconds": wall_s,
        "state": final_st.get("state"),
        "experiments_done": final_st.get("experiments_done"),
        "baseline_score": final_st.get("baseline_score"),
        "best_score": final_st.get("best_score"),
        "ensemble_score": final_st.get("ensemble_score"),
        "report": res.get("report"),
    }
    manifest["sessions"][target_tag] = record
    _save_manifest(manifest)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of tags to run",
    )
    parser.add_argument("--n-splits", type=int, default=4)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--extra-3x", type=int, default=8)
    args = parser.parse_args()

    SESSION_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["AUTOFIT_SESSION_ROOT"] = str(SESSION_ROOT)
    os.environ["CLAUDE_PROJECT_DIR"] = str(REPORTS_DIR)

    plan = [
        ("agy_unsteered", "gemini-4-carbon", "low", None),
        ("agy_steered", "gemini-4-carbon", "low", DOMAIN_STEER_MESSAGE),
        ("agy_steered_physics", "gemini-4-carbon", "low", PHYSICS_STEER_MESSAGE),
        ("codex_unsteered", "gpt-6-luna", "medium", None),
        ("claude_unsteered", "claude-opus-5-5", "medium", None),
    ]
    for tag, model, eff, steer_msg in plan:
        if args.only and tag not in args.only:
            continue
        try:
            run_fresh_session(
                tag,
                model=model,
                effort=eff,
                max_iterations=args.budget,
                n_splits=args.n_splits,
                live_steer=steer_msg,
            )
        except Exception as exc:
            print(f"[{tag}] ERROR: {exc!r}", flush=True)

    if not args.only or "agy_3x_budget" in args.only:
        try:
            run_cloned_3x_continuation(
                "agy_unsteered",
                "agy_3x_budget",
                additional_iterations=args.extra_3x,
                model="gemini-4-carbon",
                effort="low",
            )
        except Exception as exc:
            print(f"[agy_3x_budget] ERROR: {exc!r}", flush=True)


if __name__ == "__main__":
    main()

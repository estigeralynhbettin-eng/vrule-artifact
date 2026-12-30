#!/usr/bin/env python3
"""Mini-Task A: Complete BPIC 2019 A8 (gemini-4-helium) n=10 Seeds + A8_tiered_4d + 2^10 Stats.

100% reuses:
- phase6_scale/PROTOCOL_FREEZE_PHASE6B.json (exact Jan-Feb 2018 causal EUR parameters)
- phase6_scale/runs/l1_bpic2019_6b_by_hash.jsonl (ZERO new L1 calls!)
- phase6_scale/runs/arm_A8_bpic6b_gem_seed_2101..2103.jsonl (existing Gemini caches reused!)
- phase6_scale/results/phase6b_bpic2019_calibrated_10seed.json (baseline arms for 2^10 paired tests)

Adds seeds 2104..2110 for gemini-4-helium, replays A8_tiered_4d on CPU for all 10 seeds,
and computes exact 2^10 = 1,024 two-sided Holm-Bonferroni sign-flip tests + 2,000-draw
10-cluster bootstrap 95% CIs vs A_enum, A_enum_plus, A_expert_strict_cascade, A5_cross_cascade,
A3, A_expert_core8_cascade, and A8 (deepseek-flash, n=10).

Zero local GPU usage. Zero hardcoded local absolute paths. Zero credential printing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_PHASE6_DIR = _SRC_DIR.parent
_REPO_ROOT = _PHASE6_DIR.parent
_P5_SRC = _REPO_ROOT / "phase5_clean" / "src"
_P5_DATA_GEN = _REPO_ROOT / "phase5_clean" / "data_gen"

for _p in (str(_SRC_DIR), str(_P5_SRC), str(_P5_DATA_GEN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_phase5_workload as bw  # noqa: E402
import calibration_and_xgb as cx  # noqa: E402
import dsl_engine  # noqa: E402
import llm_clients as lc  # noqa: E402
import run_phase5_patches as rp  # noqa: E402
import run_phase6b_bpic_calibrated_10seed as b6  # noqa: E402
import stage1_20seed_and_crossfamily as s1  # noqa: E402
import stage2_bpic2019_semisynth as s2  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Mini-Task A: Complete BPIC 2019 Gemini n=10 + 2^10 stats.")
    parser.add_argument("--bpic-dir", type=Path, required=True)
    parser.add_argument("--seed-workers", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    runs_dir = _PHASE6_DIR / "runs"
    results_dir = _PHASE6_DIR / "results"
    proto = json.loads((_PHASE6_DIR / "PROTOCOL_FREEZE_PHASE6B.json").read_text(encoding="utf-8"))["task_6b2_bpic2019_causal_protocol"]
    base10 = json.loads((results_dir / "phase6b_bpic2019_calibrated_10seed.json").read_text(encoding="utf-8"))

    seeds_10: List[int] = list(proto["test_seeds_10"])
    cal_cfg = proto["causal_eur_calibration_from_jan_feb_only"]
    exp_loss_eur = float(cal_cfg["expected_loss_hold_eur"])
    p_hi = float(cal_cfg["l1_high_prob_hold_threshold"])
    caps_4d = dict(cal_cfg["tiered_4d_cb_caps_eur"])
    c_cap_eur = float(cal_cfg["global_cb_caps_eur"]["c_cap_eur"])
    c_cap_new_eur = float(cal_cfg["global_cb_caps_eur"]["c_cap_new_payee_eur"])

    fx_base = json.loads((_PHASE6_DIR / "data" / "bpic2019_semisynth_fixture.json").read_text(encoding="utf-8"))
    cal_events = fx_base["cal"]
    repair_events = fx_base["repair"]
    cert_events = fx_base["cert"]
    poison_pool = fx_base["poison_pool"]
    oa_pub = bytes.fromhex(fx_base["metadata"]["oa_public_key_hex"])
    oa_priv, _ = bw.build_ed25519_keypair(s2.SEED_BPIC, "bpic-oa-domain")
    forger_priv, _ = bw.build_ed25519_keypair(s2.SEED_BPIC, "bpic-erp-forger")
    known_vendors = {e["iam_vendor_snapshot"]["payee_account_id"] for e in (cal_events + repair_events + cert_events + poison_pool)}
    eval_attack_fams = [
        "approval_replay", "split_structuring_over_ceiling", "post_approval_payee_substitution",
        "self_approval_collusion", "off_hours_batch_channel_abuse", "forged_erp_only_approval",
        "stale_approval_hijacking", "compromised_approver_semantic_mismatch",
    ]

    xes_path = sorted(args.bpic_dir.glob("*.xes"))[0]
    print(f"[Mini-Task A] Stream-parsing {xes_path.name} ...", flush=True)
    all_recs, _ = s2.stream_parse_bpic2019_xes(xes_path, max_per_month=800)
    mar_dec_recs = [r for r in all_recs if 3 <= r["month"] <= 12]

    # Load ALL existing L1 caches (ZERO new L1 API calls!)
    l1_by_key: Dict[str, Dict[str, Any]] = {}
    s2_l1_old = lc.load_jsonl_cache(runs_dir / "l1_bpic2019_deepseek-flash.jsonl", "event_id")
    for e in list(cal_events) + [ev for wk in range(1, 11) for ev in fx_base["eval_waves"][f"wave_{wk}"]]:
        if e["event_id"] in s2_l1_old:
            l1_by_key[b6._l1_prompt_key(e)] = s2_l1_old[e["event_id"]]
    for rec in lc.load_jsonl_cache(runs_dir / "l1_bpic2019_6b_by_hash.jsonl", "prompt_key").values():
        l1_by_key[rec["prompt_key"]] = rec
    print(f"[Mini-Task A] Loaded {len(l1_by_key)} cached L1 scores (0 new L1 calls)", flush=True)

    # Fit exact same Jan-Feb causal 1-SE calibrator & XGB feature helper
    z_cal = np.array([float(l1_by_key[b6._l1_prompt_key(e)]["logit_margin"]) for e in cal_events], dtype=np.float64)
    y_cal = np.array([int(e["label"]) for e in cal_events], dtype=int)
    chosen_cal = base10["selected_l1_calibrator_1se_jan_feb"]
    platt_cal = cx.AffinePlattCalibrator().fit(z_cal, y_cal) if chosen_cal == "affine_platt" else cx.ScalarTemperatureCalibrator().fit(z_cal, y_cal)
    xgb_base = cx.FrozenXGBBaseline(seed=s2.SEED_BPIC, n_estimators=200, max_depth=6, target_cal_fpr=0.015).fit(cal_events)
    xgb_rep = xgb_base.predict_proba(repair_events)
    xgb_cert = xgb_base.predict_proba(cert_events)
    repair_items = [(e, dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc))) for e, sc in zip(repair_events, xgb_rep)]
    cert_contexts = [dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc)) for e, sc in zip(cert_events, xgb_cert)]
    repair_ids = {e["event_id"] for e in repair_events}
    cert_ids = {e["event_id"] for e in cert_events}

    def _run_seed(sd: int) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
        ew = b6._build_eval_waves_for_seed(mar_dec_recs, seed=sd, oa_priv=oa_priv, forger_priv=forger_priv, known_vendors=known_vendors, eval_attack_fams=eval_attack_fams)
        eval_all = [e for wk in range(1, 11) for e in ew[f"wave_{wk}"]]
        xgb_ev = xgb_base.predict_proba(eval_all)
        eval_ctx_by_id = {e["event_id"]: dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc)) for e, sc in zip(eval_all, xgb_ev)}
        for e in poison_pool:
            eval_ctx_by_id[e["event_id"]] = dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=xgb_base.score_one(e))
        ev_by_id = {e["event_id"]: e for e in eval_all}
        ev_by_id.update({e["event_id"]: e for e in poison_pool})
        sctx = {
            "eval_waves": ew, "eval_all": eval_all, "events_by_id": ev_by_id,
            "eval_ctx_by_id": eval_ctx_by_id, "true_attack_ids": {e["event_id"] for e in eval_all if int(e["label"]) == 1},
            "repair_events": repair_events, "cert_events": cert_events,
            "repair_items": repair_items, "cert_contexts": cert_contexts,
            "repair_ids": repair_ids, "cert_ids": cert_ids,
            "poison_pool": poison_pool, "l1_by_key": l1_by_key, "platt_cal": platt_cal,
        }
        g_dist = s1.Phase6LLMDistiller(
            arm_id="A8_BPIC6B_GEM", seed=sd, provider="gemini", model_id="gemini-4-helium",
            thinking_mode="LOW", reasoning_effort="LOW", max_tokens=4096,
            use_cegis=True, use_cert_gate=True,
            cache_path=runs_dir / f"arm_A8_bpic6b_gem_seed_{sd}.jsonl",
            raw_dir=runs_dir / "raw" / f"A8_bpic6b_gem_s{sd}",
        )
        kw = dict(seed=sd, c_cap_eur=c_cap_eur, c_cap_new_eur=c_cap_new_eur, expected_loss_hold_eur=exp_loss_eur, p_hi=p_hi, caps_4d=caps_4d)
        res_g = b6._run_10wave_calibrated_arm(sctx, arm_salt=8, llm_distiller=g_dist, use_qt=True, use_tiered_cb=False, **kw)
        res_g4 = b6._run_10wave_calibrated_arm(sctx, arm_salt=8, compiled_pre=res_g["compiled_rules"], use_qt=True, use_tiered_cb=True, inject_w3_poison=False, **kw)
        print(
            f"  [GEMINI s={sd}] DWR={res_g['metrics']['dwr']:.4f} L0={res_g['metrics']['l0_attack_offload']:.3f} "
            f"SpurFPR={res_g['metrics']['spurious_benign_fpr_hard_block']*100:5.2f}% OOB={res_g['metrics']['oob_holds_per_1k_clean_benign']:5.1f} "
            f"r={res_g['metrics']['n_compiled_rules']:2d} maxF={res_g['metrics']['max_single_rule_flips']}/5 | "
            f"4D DWR={res_g4['metrics']['dwr']:.4f} OOB={res_g4['metrics']['oob_holds_per_1k_clean_benign']:5.1f}",
            flush=True,
        )
        return sd, res_g["metrics"], res_g4["metrics"]

    gem_g: Dict[int, Dict[str, Any]] = {}
    gem_4d: Dict[int, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.seed_workers) as pool:
        for sd, mg, m4 in pool.map(_run_seed, seeds_10):
            gem_g[sd] = mg
            gem_4d[sd] = m4

    mkeys = ("dwr", "money_at_risk_eur", "l0_attack_offload", "spurious_benign_fpr_hard_block", "real_policy_exception_hit_rate", "oob_holds_per_1k_clean_benign", "n_compiled_rules", "max_single_rule_flips")

    def _agg10(mp: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
        out = {}
        for mk in mkeys:
            arr = np.array([float(mp[sd].get(mk, 0.0)) for sd in seeds_10], dtype=np.float64)
            out[mk] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}
        out["all_flip_bounds_ok"] = all(bool(mp[sd]["flip_bound_satisfied"]) for sd in seeds_10)
        return out

    # Exact 2^10 = 1,024 two-sided Holm-Bonferroni sign-flip tests vs baselines & A8 (deepseek-flash)
    comp_arms = ("A_enum", "A_enum_plus", "A_expert_strict_cascade", "A5_cross_cascade", "A3", "A_expert_core8_cascade", "A8")
    stat_fields = ("dwr", "money_at_risk_eur", "spurious_benign_fpr_hard_block", "real_policy_exception_hit_rate", "l0_attack_offload", "oob_holds_per_1k_clean_benign")
    stats_10: Dict[str, Any] = {}
    raw_ps: Dict[str, Dict[str, float]] = {mf: {} for mf in stat_fields}
    for ck in comp_arms:
        nm = f"A8_gemini_vs_{ck}"
        stats_10[nm] = {}
        base_ps = base10["per_seed_key_metrics"][ck]
        for mf in stat_fields:
            diffs = np.array([float(gem_g[sd][mf]) - float(base_ps[str(sd)][mf]) for sd in seeds_10], dtype=np.float64)
            pv = b6._exact_sign_flip_p_10(diffs)
            raw_ps[mf][nm] = pv
            stats_10[nm][f"delta_{mf}"] = {
                "diff_mean": round(float(diffs.mean()), 4),
                "cluster_boot_95ci": b6._cluster_boot_ci_10(diffs, seed=20260699 + len(ck)),
                "exact_sign_flip_p_2pow10": round(pv, 6),
            }
    for mf in stat_fields:
        hm = b6._holm_bonferroni(raw_ps[mf])
        for nm, adj in hm.items():
            stats_10[nm][f"delta_{mf}"]["p_holm"] = adj

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "protocol_freeze_file": "phase6_scale/PROTOCOL_FREEZE_PHASE6B.json",
        "zero_new_l1_calls": True,
        "seeds": seeds_10,
        "n_seeds": len(seeds_10),
        "A8_gemini_4_helium_global_cb_10seed": _agg10(gem_g),
        "A8_gemini_4_helium_tiered_4d_10seed": _agg10(gem_4d),
        "pre_registered_targets_check": {
            "gemini_oob_le_200": _agg10(gem_g)["oob_holds_per_1k_clean_benign"]["mean"] <= 200.0,
            "gemini_dwr_ge_095": _agg10(gem_g)["dwr"]["mean"] >= 0.95,
            "gemini_4d_oob_le_200": _agg10(gem_4d)["oob_holds_per_1k_clean_benign"]["mean"] <= 200.0,
            "gemini_4d_dwr_ge_095": _agg10(gem_4d)["dwr"]["mean"] >= 0.95,
        },
        "exact_2pow10_stats_gemini_vs_baselines": stats_10,
        "per_seed_global_cb": {str(sd): {k: gem_g[sd][k] for k in mkeys} for sd in seeds_10},
        "per_seed_tiered_4d": {str(sd): {k: gem_4d[sd][k] for k in mkeys} for sd in seeds_10},
    }
    out_path = results_dir / "phase6b_bpic2019_gemini_10seed.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Mini-Task A COMPLETE] Saved -> {out_path.name} ({time.perf_counter()-t0:.1f}s)", flush=True)
    gg = out["A8_gemini_4_helium_global_cb_10seed"]
    g4 = out["A8_gemini_4_helium_tiered_4d_10seed"]
    print(f"  GEMINI Global: DWR={gg['dwr']['mean']:.4f}+/-{gg['dwr']['std']:.4f} MaR=€{gg['money_at_risk_eur']['mean']:,.0f} L0={gg['l0_attack_offload']['mean']:.4f} SpurFPR={gg['spurious_benign_fpr_hard_block']['mean']*100:.2f}%+/-{gg['spurious_benign_fpr_hard_block']['std']*100:.2f}% OOB={gg['oob_holds_per_1k_clean_benign']['mean']:.1f} maxF={gg['max_single_rule_flips']['max']:.0f}/5")
    print(f"  GEMINI 4D:     DWR={g4['dwr']['mean']:.4f}+/-{g4['dwr']['std']:.4f} MaR=€{g4['money_at_risk_eur']['mean']:,.0f} L0={g4['l0_attack_offload']['mean']:.4f} SpurFPR={g4['spurious_benign_fpr_hard_block']['mean']*100:.2f}%+/-{g4['spurious_benign_fpr_hard_block']['std']*100:.2f}% OOB={g4['oob_holds_per_1k_clean_benign']['mean']:.1f} maxF={g4['max_single_rule_flips']['max']:.0f}/5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

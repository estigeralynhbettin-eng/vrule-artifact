#!/usr/bin/env python3
"""Mini-Task B: Unconstrained Affine-Platt (slope + intercept) Calibration Check on Blind De-Templated TF-IDF.

Zero external API calls. Zero local GPU usage. Zero hardcoded local absolute paths.
Reuses runs/stage3b_blind_gemini_rewrites.jsonl and runs/stage3b_blind_l1_deepseek-flash.jsonl.
Places unconstrained affine_platt side-by-side with the existing 1-SE selector result from
phase6b_stage3_blind_detemplate.json to test whether omitting an intercept disadvantaged TF-IDF.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_PHASE6_DIR = _SRC_DIR.parent
_REPO_ROOT = _PHASE6_DIR.parent
_P5_DIR = _REPO_ROOT / "phase5_clean"
_P5_SRC = _P5_DIR / "src"

for _p in (str(_SRC_DIR), str(_P5_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibration_and_xgb as cx  # noqa: E402
import llm_clients as lc  # noqa: E402
import run_phase5_review_addons as ra  # noqa: E402
import run_phase6b_blind_detemplate as bd  # noqa: E402


def _eval_with_calibrator(
    events: Sequence[Dict[str, Any]],
    z_scores: np.ndarray,
    z_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    calibrator_name: str,
    focus_families: Sequence[str],
) -> Dict[str, Any]:
    ye = np.array([int(e["label"]) for e in events], dtype=int)
    if calibrator_name == "affine_platt":
        cal_obj = cx.AffinePlattCalibrator().fit(z_cal, y_cal)
    else:
        cal_obj = cx.ScalarTemperatureCalibrator().fit(z_cal, y_cal)
    probs = cal_obj.predict_proba(z_scores)
    preds = (probs >= 0.5).astype(int)
    tp = int(np.sum((preds == 1) & (ye == 1)))
    fp = int(np.sum((preds == 1) & (ye == 0)))
    fn = int(np.sum((preds == 0) & (ye == 1)))
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Mondrian conformal OOB-hold cascade volume (same expected-loss floor $5,000)
    l1_pol = ra._fresh_l1_policy(z_cal, y_cal)
    ben_n = ben_oob = atk_n = atk_oob = 0
    for e, zv in zip(events, z_scores):
        cp = l1_pol.conformal.predict_one(float(zv))
        ph = float(cal_obj.predict_one(float(zv)))
        held = bool(cp.abstain or cp.decision == "ATTACK" or ph * float(e["payment"]["amount"]) >= 5000.0)
        if int(e["label"]) == 0:
            ben_n += 1
            if held:
                ben_oob += 1
        else:
            atk_n += 1
            if held:
                atk_oob += 1

    fidx = [i for i, e in enumerate(events) if int(e["label"]) == 1 and e.get("attack_family") in focus_families]
    nidx = [i for i, e in enumerate(events) if int(e["label"]) == 0]
    return {
        "n": len(events),
        "calibrator": calibrator_name,
        "auroc": round(float(cx.compute_auroc(ye, z_scores)), 4),
        "f1_at_05": round(f1, 4),
        "recall_at_05": round(rec, 4),
        "fpr_at_05": round(fp / max(1, int(np.sum(ye == 0))), 4),
        "nll": round(float(cx.compute_nll(ye, probs)), 4),
        "ece": round(float(cx.compute_ece(ye, probs)), 4),
        "focus_n": len(fidx),
        "focus_recall_at_05": round(float(np.mean(preds[fidx])), 4) if fidx else None,
        "focus_vs_benign_auroc": round(
            float(cx.compute_auroc(np.concatenate([np.ones(len(fidx), dtype=int), np.zeros(len(nidx), dtype=int)]), np.concatenate([z_scores[fidx], z_scores[nidx]]))),
            4,
        ) if (fidx and nidx) else None,
        "cascade_oob_holds_per_1k_benign": round(ben_oob / max(1, ben_n) * 1000.0, 2),
        "cascade_attack_hold_recall": round(atk_oob / max(1, atk_n), 4),
    }


def main() -> int:
    runs_dir = _PHASE6_DIR / "runs"
    results_dir = _PHASE6_DIR / "results"
    prior = json.loads((results_dir / "phase6b_stage3_blind_detemplate.json").read_text(encoding="utf-8"))

    s_data: Dict[int, Dict[str, Any]] = {}
    for sd in (101, 202):
        fx = json.loads((_P5_DIR / "data" / f"phase5_erp_bank_seed_{sd}.json").read_text(encoding="utf-8"))
        ws = json.loads((_P5_DIR / "runs" / f"wstress_events_seed_{sd}.json").read_text(encoding="utf-8"))
        l1_ev = lc.load_jsonl_cache(_P5_DIR / "runs" / f"l1_sys1_deepseek-flash_seed_{sd}.jsonl", "event_id")
        l1_ws = lc.load_jsonl_cache(_P5_DIR / "runs" / f"l1_wstress_deepseek-flash_seed_{sd}.jsonl", "event_id")
        s_data[sd] = {"fx": fx, "ws": ws, "l1": {**l1_ev, **l1_ws}}

    slice_evs = bd._select_same_600_slice(s_data)
    rw_cache = lc.load_jsonl_cache(runs_dir / "stage3b_blind_gemini_rewrites.jsonl", "event_id")
    l1_dt_cache = lc.load_jsonl_cache(runs_dir / "stage3b_blind_l1_deepseek-flash.jsonl", "event_id")

    orig_paired: List[Dict[str, Any]] = []
    blind_rewritten: List[Dict[str, Any]] = []
    for e in slice_evs:
        eid = e["event_id"]
        if eid not in rw_cache or eid not in l1_dt_cache:
            continue
        orig_paired.append(e)
        ec = copy.deepcopy(e)
        ec["business_context"]["transfer_purpose"] = rw_cache[eid]["transfer_purpose"]
        ec["business_context"]["approval_memo"] = rw_cache[eid]["approval_memo"]
        blind_rewritten.append(ec)

    fx101 = s_data[101]["fx"]
    y_cal_101 = np.array([int(e["label"]) for e in fx101["cal"]], dtype=int)
    z_cal_ds = np.array([float(s_data[101]["l1"][e["event_id"]]["logit_margin"]) for e in fx101["cal"]], dtype=np.float64)
    fit_memo = ra._fit_tfidf_lr(fx101["cal"], include_meta=False, seed=101)
    fit_meta = ra._fit_tfidf_lr(fx101["cal"], include_meta=True, seed=101)

    z_orig_ds = np.array([float(s_data[int(e["seed"])]["l1"][e["event_id"]]["logit_margin"]) for e in orig_paired], dtype=np.float64)
    z_dt_ds = np.array([float(l1_dt_cache[e["event_id"]]["logit_margin"]) for e in blind_rewritten], dtype=np.float64)
    z_orig_memo = np.asarray(fit_memo["model"].decision_function(fit_memo["transform"](orig_paired)), dtype=np.float64)
    z_dt_memo = np.asarray(fit_memo["model"].decision_function(fit_memo["transform"](blind_rewritten)), dtype=np.float64)
    z_orig_meta = np.asarray(fit_meta["model"].decision_function(fit_meta["transform"](orig_paired)), dtype=np.float64)
    z_dt_meta = np.asarray(fit_meta["model"].decision_function(fit_meta["transform"](blind_rewritten)), dtype=np.float64)
    focus_fams = ("compromised_approver_semantic_mismatch", "shared_sso_compromised_approver")

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "external_paid_api_calls": 0,
        "n_paired_events": len(blind_rewritten),
        "comparison": {
            "deepseek-flash_1se_ref": prior["models"]["deepseek-flash"],
            "L1_tfidf_memo_only": {
                "1se_selector_ref": prior["models"]["L1_tfidf_memo_only_1se_calibrated"],
                "free_affine_platt": {
                    "before": _eval_with_calibrator(orig_paired, z_orig_memo, fit_memo["cal_oof_logits"], y_cal_101, calibrator_name="affine_platt", focus_families=focus_fams),
                    "after_blind_detemplated": _eval_with_calibrator(blind_rewritten, z_dt_memo, fit_memo["cal_oof_logits"], y_cal_101, calibrator_name="affine_platt", focus_families=focus_fams),
                },
                "scalar_temperature": {
                    "before": _eval_with_calibrator(orig_paired, z_orig_memo, fit_memo["cal_oof_logits"], y_cal_101, calibrator_name="scalar_temperature", focus_families=focus_fams),
                    "after_blind_detemplated": _eval_with_calibrator(blind_rewritten, z_dt_memo, fit_memo["cal_oof_logits"], y_cal_101, calibrator_name="scalar_temperature", focus_families=focus_fams),
                },
            },
            "L1_tfidf_plus_meta": {
                "1se_selector_ref": prior["models"]["L1_tfidf_plus_meta_1se_calibrated"],
                "free_affine_platt": {
                    "before": _eval_with_calibrator(orig_paired, z_orig_meta, fit_meta["cal_oof_logits"], y_cal_101, calibrator_name="affine_platt", focus_families=focus_fams),
                    "after_blind_detemplated": _eval_with_calibrator(blind_rewritten, z_dt_meta, fit_meta["cal_oof_logits"], y_cal_101, calibrator_name="affine_platt", focus_families=focus_fams),
                },
                "scalar_temperature": {
                    "before": _eval_with_calibrator(orig_paired, z_orig_meta, fit_meta["cal_oof_logits"], y_cal_101, calibrator_name="scalar_temperature", focus_families=focus_fams),
                    "after_blind_detemplated": _eval_with_calibrator(blind_rewritten, z_dt_meta, fit_meta["cal_oof_logits"], y_cal_101, calibrator_name="scalar_temperature", focus_families=focus_fams),
                },
            },
        },
    }
    out_path = results_dir / "phase6b_tfidf_freeplatt_check.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Mini-Task B COMPLETE] Saved -> {out_path.name}")
    for mname in ("L1_tfidf_memo_only", "L1_tfidf_plus_meta"):
        for cname in ("free_affine_platt", "scalar_temperature"):
            b = out["comparison"][mname][cname]["before"]
            a = out["comparison"][mname][cname]["after_blind_detemplated"]
            print(
                f"  [{mname:20s} {cname:18s}] AUROC {b['auroc']:.4f}->{a['auroc']:.4f} | "
                f"F1 {b['f1_at_05']:.4f}->{a['f1_at_05']:.4f} | Rec {b['recall_at_05']:.4f}->{a['recall_at_05']:.4f} | "
                f"FPR {b['fpr_at_05']:.4f}->{a['fpr_at_05']:.4f} | NLL {b['nll']:.4f}->{a['nll']:.4f} | "
                f"focusRec {b['focus_recall_at_05']}->{a['focus_recall_at_05']} | "
                f"OOB/1kB {b['cascade_oob_holds_per_1k_benign']:.1f}->{a['cascade_oob_holds_per_1k_benign']:.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

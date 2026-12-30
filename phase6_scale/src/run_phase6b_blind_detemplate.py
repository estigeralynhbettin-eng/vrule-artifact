#!/usr/bin/env python3
"""Task 6B-3: Strictly Label-Blind Cross-Family De-Templating & 1-SE Calibrated TF-IDF Comparison.

Fixes the label-leak bug in Phase 6A Stage 3A (which passed a "kind" label field to the rewriter).
Here the rewriter (gemini-4-helium) receives ONLY {id, transfer_purpose, approval_memo} with a
completely label-blind neutral copy-editing instruction.

Also applies the IDENTICAL 1-SE Platt/Temperature calibration protocol and Mondrian conformal
OOB-hold policy to L1_tfidf_memo_only, L1_tfidf_plus_meta, and deepseek-flash.

Zero local GPU usage. Zero hardcoded local absolute paths. Zero credential printing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
import dsl_engine  # noqa: E402
import llm_clients as lc  # noqa: E402
import run_phase5_experiments as r5  # noqa: E402
import run_phase5_patches as rp  # noqa: E402
import run_phase5_review_addons as ra  # noqa: E402

# STRICTLY LABEL-BLIND SYSTEM PROMPT: zero mention of label, benign, attack, fraud, mismatch, or cue lists.
BLIND_REWRITE_SYSTEM_PROMPT = (
    "You are an enterprise accounting copy editor creating diverse paraphrases of payment descriptions. "
    "Rewrite each record's transfer_purpose and approval_memo into fresh, natural corporate accounting prose "
    "while faithfully preserving every factual detail, commercial circumstance, approval claim, or absence thereof "
    "already stated in the input text. Do not add new facts, disclaimers, or judgments, and do not drop existing facts. "
    "Avoid copying boilerplate sentence phrasing verbatim from the original record. "
    'Return ONLY valid JSON: {"rewrites": [{"id": "...", "transfer_purpose": "...", "approval_memo": "..."}]}.'
)


def _eval_calibrated_and_oob(
    events: Sequence[Dict[str, Any]],
    z_scores: np.ndarray,
    z_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    seed: int = 101,
    focus_families: Sequence[str] = (),
) -> Dict[str, Any]:
    ye = np.array([int(e["label"]) for e in events], dtype=int)
    sel = rp.evaluate_cal_nll_auto_selector(z_cal, y_cal, z_scores, ye, seed=seed)
    chosen = sel["selected_by_cal_1se_paired"]
    cal_obj = cx.AffinePlattCalibrator().fit(z_cal, y_cal) if chosen == "affine_platt" else cx.ScalarTemperatureCalibrator().fit(z_cal, y_cal)
    probs = cal_obj.predict_proba(z_scores)
    preds = (probs >= 0.5).astype(int)
    tp = int(np.sum((preds == 1) & (ye == 1)))
    fp = int(np.sum((preds == 1) & (ye == 0)))
    fn = int(np.sum((preds == 0) & (ye == 1)))
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Mondrian conformal OOB-hold cascade volume on the exact same slice
    l1_pol = ra._fresh_l1_policy(z_cal, y_cal)
    ben_n = ben_oob = atk_n = atk_oob = 0
    for e, zv in zip(events, z_scores):
        cp = l1_pol.conformal.predict_one(float(zv))
        ph = l1_pol.platt.predict_one(float(zv))
        held = bool(cp.abstain or cp.decision == "ATTACK" or ph * float(e["payment"]["amount"]) >= 5000.0)
        if int(e["label"]) == 0:
            ben_n += 1
            if held:
                ben_oob += 1
        else:
            atk_n += 1
            if held:
                atk_oob += 1

    out: Dict[str, Any] = {
        "n": len(events),
        "selected_calibrator_1se": chosen,
        "auroc": round(float(cx.compute_auroc(ye, z_scores)), 4),
        "f1_at_05": round(f1, 4),
        "recall_at_05": round(rec, 4),
        "fpr_at_05": round(fp / max(1, int(np.sum(ye == 0))), 4),
        "nll": round(float(cx.compute_nll(ye, probs)), 4),
        "ece": round(float(cx.compute_ece(ye, probs)), 4),
        "cascade_oob_holds_per_1k_benign": round(ben_oob / max(1, ben_n) * 1000.0, 2),
        "cascade_attack_hold_recall": round(atk_oob / max(1, atk_n), 4),
    }
    if focus_families:
        fidx = [i for i, e in enumerate(events) if int(e["label"]) == 1 and e.get("attack_family") in focus_families]
        nidx = [i for i, e in enumerate(events) if int(e["label"]) == 0]
        if fidx and nidx:
            out["focus_n"] = len(fidx)
            out["focus_recall_at_05"] = round(float(np.mean(preds[fidx])), 4)
            out["focus_vs_benign_auroc"] = round(
                float(cx.compute_auroc(np.concatenate([np.ones(len(fidx), dtype=int), np.zeros(len(nidx), dtype=int)]), np.concatenate([z_scores[fidx], z_scores[nidx]]))),
                4,
            )
    return out


def _select_same_600_slice(s_data: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reproduce the EXACT same stratified 600-event slice as Phase 6A Stage 3A."""
    rng = np.random.default_rng(20261227)
    slice_evs: List[Dict[str, Any]] = []
    for sd in (101, 202):
        ev_all = [e for wk in range(1, 9) for e in s_data[sd]["fx"]["eval_waves"][f"wave_{wk}"]]
        ws_all = s_data[sd]["ws"]
        by_vc: Dict[str, List[Dict[str, Any]]] = {}
        for e in ev_all:
            if int(e["label"]) == 0:
                by_vc.setdefault(str(e["business_context"]["vendor_category"]), []).append(e)
        for _, lst in sorted(by_vc.items()):
            take = min(len(lst), 25)
            for idx in rng.choice(len(lst), size=take, replace=False):
                slice_evs.append(copy.deepcopy(lst[int(idx)]))
        comp = [e for e in ev_all if int(e["label"]) == 1 and e.get("attack_family") == "compromised_approver_semantic_mismatch"]
        ws_atks = [e for e in ws_all if int(e["label"]) == 1]
        other = [e for e in ev_all if int(e["label"]) == 1 and e.get("attack_family") != "compromised_approver_semantic_mismatch"]
        picked = list(comp) + list(ws_atks)
        need = max(0, 150 - len(picked))
        if need > 0:
            for idx in rng.choice(len(other), size=min(need, len(other)), replace=False):
                picked.append(other[int(idx)])
        for e in picked[:150]:
            slice_evs.append(copy.deepcopy(e))
    n_ben = sum(1 for e in slice_evs if int(e["label"]) == 0)
    if n_ben < 300:
        pool_b = [e for e in s_data[101]["fx"]["eval_waves"]["wave_2"] if int(e["label"]) == 0 and e["event_id"] not in {x["event_id"] for x in slice_evs}]
        for e in pool_b[: (300 - n_ben)]:
            slice_evs.append(copy.deepcopy(e))
    return slice_evs


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 6B-3: Strictly label-blind de-templating.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    runs_dir = _PHASE6_DIR / "runs"
    raw_dir = runs_dir / "raw" / "stage6b_blind_dt"
    results_dir = _PHASE6_DIR / "results"
    raw_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    s_data: Dict[int, Dict[str, Any]] = {}
    for sd in (101, 202):
        fx = json.loads((_P5_DIR / "data" / f"phase5_erp_bank_seed_{sd}.json").read_text(encoding="utf-8"))
        ws = json.loads((_P5_DIR / "runs" / f"wstress_events_seed_{sd}.json").read_text(encoding="utf-8"))
        l1_ev = lc.load_jsonl_cache(_P5_DIR / "runs" / f"l1_sys1_deepseek-flash_seed_{sd}.jsonl", "event_id")
        l1_ws = lc.load_jsonl_cache(_P5_DIR / "runs" / f"l1_wstress_deepseek-flash_seed_{sd}.jsonl", "event_id")
        s_data[sd] = {"fx": fx, "ws": ws, "l1": {**l1_ev, **l1_ws}}

    slice_evs = _select_same_600_slice(s_data)
    print(f"[6B-3] Selected {len(slice_evs)} events (ben={sum(1 for e in slice_evs if int(e['label'])==0)}, atk={sum(1 for e in slice_evs if int(e['label'])==1)})", flush=True)

    # Audit check: verify zero label keys leak into rewriter payloads
    forbidden_tokens = ("kind", "label", "attack", "benign", "fraud", "mismatch", "unauthorized", "vendor_category")
    sys_low = BLIND_REWRITE_SYSTEM_PROMPT.lower()
    for ft in forbidden_tokens:
        assert ft not in sys_low, f"Leak check failed: '{ft}' found in BLIND_REWRITE_SYSTEM_PROMPT"

    rw_cache_path = runs_dir / "stage3b_blind_gemini_rewrites.jsonl"
    rw_cache = lc.load_jsonl_cache(rw_cache_path, "event_id")
    missing_rw = [e for e in slice_evs if e["event_id"] not in rw_cache]
    print(f"[6B-3] Blind Gemini rewrites: cached={len(rw_cache)}, missing={len(missing_rw)}", flush=True)

    if missing_rw:
        batches = [missing_rw[i : i + 10] for i in range(0, len(missing_rw), 10)]

        def _rw_batch(bi_batch: Tuple[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
            bi, batch = bi_batch
            # STRICTLY id, transfer_purpose, approval_memo ONLY!
            items = [
                {
                    "id": e["event_id"],
                    "transfer_purpose": e["business_context"]["transfer_purpose"],
                    "approval_memo": e["business_context"]["approval_memo"],
                }
                for e in batch
            ]
            assert all(set(x.keys()) == {"id", "transfer_purpose", "approval_memo"} for x in items)
            prompt = "Paraphrase each item below faithfully.\nItems:\n" + json.dumps(items, indent=1, ensure_ascii=False)
            for attempt in range(2):
                try:
                    resp = lc.call_json_llm(
                        "gemini", "gemini-4-helium", prompt, raw_dir / f"blind_rw_{bi:03d}.raw.json",
                        thinking_mode="LOW", max_tokens=8192, system_prompt=BLIND_REWRITE_SYSTEM_PROMPT,
                    )
                    obj = lc.safe_parse_json_obj(resp["content"])
                    out_rows = []
                    rmap = {str(x.get("id")): x for x in obj.get("rewrites", []) if isinstance(x, dict)}
                    for e in batch:
                        eid = e["event_id"]
                        rw = rmap.get(eid)
                        if rw and rw.get("transfer_purpose") and rw.get("approval_memo"):
                            out_rows.append({"event_id": eid, "transfer_purpose": str(rw["transfer_purpose"]).strip(), "approval_memo": str(rw["approval_memo"]).strip(), "raw_sha256": resp["raw_sha256"]})
                    return out_rows
                except Exception as exc:
                    print(f"  [6B-3 Gemini WARN] batch {bi} attempt {attempt + 1}/2: {str(exc)[:180]}", flush=True)
                    if attempt == 0:
                        time.sleep(2.0)
            return []

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for bi, rows in enumerate(pool.map(_rw_batch, enumerate(batches)), 1):
                for r in rows:
                    lc.append_jsonl_cache(rw_cache_path, r)
                    rw_cache[r["event_id"]] = r
                if bi % 10 == 0 or bi == len(batches):
                    print(f"  [6B-3 Blind rewrite] batch {bi}/{len(batches)} (cached={len(rw_cache)})", flush=True)

    orig_paired: List[Dict[str, Any]] = []
    blind_rewritten: List[Dict[str, Any]] = []
    for e in slice_evs:
        eid = e["event_id"]
        if eid not in rw_cache:
            continue
        orig_paired.append(e)
        ec = copy.deepcopy(e)
        ec["business_context"]["transfer_purpose"] = rw_cache[eid]["transfer_purpose"]
        ec["business_context"]["approval_memo"] = rw_cache[eid]["approval_memo"]
        blind_rewritten.append(ec)

    l1_dt_path = runs_dir / "stage3b_blind_l1_deepseek-flash.jsonl"
    raw_dt_path = raw_dir / "stage3b_blind_l1.raw.jsonl"
    l1_dt_cache = lc.load_jsonl_cache(l1_dt_path, "event_id")
    miss_dt = [e for e in blind_rewritten if e["event_id"] not in l1_dt_cache]
    if miss_dt:
        def _score_dt(ev: Dict[str, Any]) -> Dict[str, Any]:
            pr = dsl_engine.FROZEN_PROMPTS["L1_SYSTEM_ONE_TRIAGE"].replace("{event_json}", r5.build_l1_event_json(ev))
            return lc.call_deepseek_l1_logprobs(ev["event_id"], pr, raw_dt_path)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for rec in pool.map(_score_dt, miss_dt):
                lc.append_jsonl_cache(l1_dt_path, rec)
                l1_dt_cache[rec["event_id"]] = rec
    print(f"[6B-3] Scored {len(blind_rewritten)} blind-rewritten events with deepseek-flash", flush=True)

    # Fair 1-SE calibrated comparison on seed-101 cal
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
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "blindness_audit": {
            "rewriter_model": "gemini-4-helium",
            "rewriter_input_keys": ["id", "transfer_purpose", "approval_memo"],
            "zero_label_or_kind_passed": True,
            "zero_forbidden_cue_list_passed": True,
            "calibration_protocol": "Identical 1-SE Platt/Temperature selector + Mondrian conformal OOB policy on seed-101 cal",
        },
        "n_paired_events": len(blind_rewritten),
        "n_focus_semantic_attacks": sum(1 for e in orig_paired if int(e["label"]) == 1 and e.get("attack_family") in focus_fams),
        "models": {
            "deepseek-flash": {
                "before": _eval_calibrated_and_oob(orig_paired, z_orig_ds, z_cal_ds, y_cal_101, focus_families=focus_fams),
                "after_blind_detemplated": _eval_calibrated_and_oob(blind_rewritten, z_dt_ds, z_cal_ds, y_cal_101, focus_families=focus_fams),
            },
            "L1_tfidf_memo_only_1se_calibrated": {
                "before": _eval_calibrated_and_oob(orig_paired, z_orig_memo, fit_memo["cal_oof_logits"], y_cal_101, focus_families=focus_fams),
                "after_blind_detemplated": _eval_calibrated_and_oob(blind_rewritten, z_dt_memo, fit_memo["cal_oof_logits"], y_cal_101, focus_families=focus_fams),
            },
            "L1_tfidf_plus_meta_1se_calibrated": {
                "before": _eval_calibrated_and_oob(orig_paired, z_orig_meta, fit_meta["cal_oof_logits"], y_cal_101, focus_families=focus_fams),
                "after_blind_detemplated": _eval_calibrated_and_oob(blind_rewritten, z_dt_meta, fit_meta["cal_oof_logits"], y_cal_101, focus_families=focus_fams),
            },
        },
    }
    out_path = results_dir / "phase6b_stage3_blind_detemplate.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[6B-3 COMPLETE] Saved -> {out_path.name} (n={len(blind_rewritten)})", flush=True)
    for mname, md in out["models"].items():
        b, a = md["before"], md["after_blind_detemplated"]
        print(
            f"  [{mname:34s}] AUROC {b['auroc']:.4f}->{a['auroc']:.4f} | "
            f"F1 {b['f1_at_05']:.4f}->{a['f1_at_05']:.4f} | "
            f"NLL {b['nll']:.4f}->{a['nll']:.4f} | "
            f"focus_rec {b.get('focus_recall_at_05')}->{a.get('focus_recall_at_05')} | "
            f"OOB/1kB {b['cascade_oob_holds_per_1k_benign']:.1f}->{a['cascade_oob_holds_per_1k_benign']:.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

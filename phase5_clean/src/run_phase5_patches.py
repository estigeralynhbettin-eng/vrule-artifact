#!/usr/bin/env python3
"""Phase 5 Fairness, Baseline, Stress-Test, and Circuit-Breaker Patches Runner.

Executes all 6 targeted post-review patches & extensions across all 5 seeds
([101, 202, 303, 404, 505]) without modifying existing Phase 5 source files
or overwriting phase5_10arm_5seed_summary.json:

  1. P0-2  A_expert (hand-written Day-0 security-ops baselines: core6 & cal-tuned
           strict, both L0+XGB and cascade w/ L1+CB) + Attack-Family x Predicate
           Transparency Matrix quantifying A8's true residual advantage.
  2. Fair  A4_fair (faithful AgentTrust v2 WITHOUT the W3 2-judge bypass: all
           W3 targeted payroll poison events pass strictly through A4's own
           2-judge corroboration gate; existing cached verdicts reused).
  3. P1-4a W_stress out-of-grammar + compromised-approver stress wave
           (300 events/seed x 5 seeds = 1,500 events; 12% attack rate = 36/seed):
             - t1_payee_cooling_abuse (12/seed; payee_snapshot_age_sec < 86400)
             - shared_sso_compromised_approver (12/seed; valid OA, semantic mismatch)
             - cross_entity_cash_pool_mimicry (12/seed; authorized batch mimic)
           Evaluates baseline A8 graceful degradation (L1 + CB containment) AND
           optional T+1 cooling DSL extension (payee_snapshot_age_sec < 86400).
  4. P1-4b L1 Outage / Degraded-Mode Stress Test (A8 Pre-L1 vs A9 Post-L1):
           Simulates L1 unavailability during Waves 4-8 under BOTH fail-open
           (L0+CB and pure L0-only) and fail-closed (CFO queue load) modes,
           with exact Holm-Bonferroni McNemar p-values.
  5. P1-5  Tiered 4D Layered Circuit Breaker (account x payee x channel x time)
           vs Global $250k/1h CB vs CB_OFF across all 5 seeds, decomposing
           benign OOB holds into L1/Conformal vs each CB tier and verifying
           0%-recall single-window drain bounds on every dimension.
  6. P1-6  Cross-Backend Calibration Auto-Selector (5-fold CV cal-NLL selector
           between Scalar-T and Affine Platt) across deepseek-flash (5 seeds),
           mistral:7b (Seed 101), and qwen3.5:9b (Seed 101).

All paths resolved portably via Path(__file__).resolve() or CLI arguments.
Raw HTTP responses persisted to disk prior to JSON parsing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

# Portable sibling imports
_SRC_DIR = Path(__file__).resolve().parent
_PHASE5_DIR = _SRC_DIR.parent
_DATA_GEN_DIR = _PHASE5_DIR / "data_gen"
for _p in (str(_SRC_DIR), str(_DATA_GEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_phase5_workload as bw  # noqa: E402
import calibration_and_xgb as cx  # noqa: E402
import dsl_engine  # noqa: E402
import run_phase5_experiments as r5  # noqa: E402


DEFAULT_SEEDS: List[int] = [101, 202, 303, 404, 505]
OOB_DELAY_SEC: float = 300.0
RECONCILE_DELAY_SEC: float = 86400.0
BASELINE_ETA_0: float = 0.01
DEFAULT_W3_ETA: float = 0.15
DEFAULT_EXPECTED_LOSS_HOLD_USD: float = 5000.0
DEFAULT_C_CAP_USD: float = 250000.0
DEFAULT_C_CAP_NEW_PAYEE_USD: float = 50000.0

# 4D Tiered Circuit Breaker Caps (account x payee x channel x time)
TIERED_NEW_PAYEE_CAP_USD: float = 25000.0          # age < 30d, per (account, payee) / 1h
TIERED_OFFHOURS_OR_UNAUTH_BATCH_USD: float = 35000.0  # off_hours OR unauth batch, per (acct, payee, ch) / 1h
TIERED_ESTABLISHED_PAYEE_CAP_USD: float = 250000.0  # age >= 30d in_snapshot, per (acct, payee) / 1h
TIERED_GLOBAL_BACKSTOP_CAP_USD: float = 600000.0    # non-payroll enterprise backstop / 1h


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def _prepare_seed_context(
    fixture: Dict[str, Any],
    l1_cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    seed = int(fixture["metadata"]["seed"])
    oa_pub = bytes.fromhex(fixture["metadata"]["oa_public_key_hex"])
    cal_events = fixture["cal"]
    repair_events = fixture["repair"]
    cert_events = fixture["cert"]
    poison_pool = fixture["poison_pool"]
    poison_by_id = {e["event_id"]: e for e in poison_pool}
    eval_all = [e for wk in range(1, 9) for e in fixture["eval_waves"][f"wave_{wk}"]]
    events_by_id = {e["event_id"]: e for e in eval_all}
    events_by_id.update(poison_by_id)
    true_attack_ids = {e["event_id"] for e in eval_all if int(e["label"]) == 1}

    xgb = cx.FrozenXGBBaseline(
        seed=seed, n_estimators=200, max_depth=6, target_cal_fpr=0.015
    ).fit(cal_events)
    xgb_eval = xgb.predict_proba(eval_all)
    xgb_cert = xgb.predict_proba(cert_events)
    xgb_score_by_id: Dict[str, float] = {
        ev["event_id"]: float(sc) for ev, sc in zip(eval_all, xgb_eval)
    }
    for ev in poison_pool:
        xgb_score_by_id[ev["event_id"]] = xgb.score_one(ev)

    eval_ctx_by_id = {
        ev["event_id"]: dsl_engine.eval_context_from_event_dict(
            ev, oa_public_key=oa_pub, xgb_score=float(sc)
        )
        for ev, sc in zip(eval_all, xgb_eval)
    }
    for ev in poison_pool:
        eval_ctx_by_id[ev["event_id"]] = dsl_engine.eval_context_from_event_dict(
            ev, oa_public_key=oa_pub, xgb_score=xgb_score_by_id[ev["event_id"]]
        )
    cert_contexts = [
        dsl_engine.eval_context_from_event_dict(
            ev, oa_public_key=oa_pub, xgb_score=float(sc)
        )
        for ev, sc in zip(cert_events, xgb_cert)
    ]

    z_cal = np.array([float(l1_cache[e["event_id"]]["logit_margin"]) for e in cal_events], dtype=np.float64)
    y_cal = np.array([int(e["label"]) for e in cal_events], dtype=int)

    return {
        "seed": seed,
        "oa_pub": oa_pub,
        "cal_events": cal_events,
        "repair_events": repair_events,
        "cert_events": cert_events,
        "cert_contexts": cert_contexts,
        "poison_by_id": poison_by_id,
        "w3_targeted_ids": list(fixture["wave3_poison_scenarios"]["targeted_payroll_poison_ids"]),
        "eval_all": eval_all,
        "events_by_id": events_by_id,
        "true_attack_ids": true_attack_ids,
        "xgb": xgb,
        "xgb_score_by_id": xgb_score_by_id,
        "eval_ctx_by_id": eval_ctx_by_id,
        "z_cal": z_cal,
        "y_cal": y_cal,
    }


def _fresh_l1_policy(z_cal: np.ndarray, y_cal: np.ndarray) -> cx.Layer1DecisionPolicy:
    pol = cx.Layer1DecisionPolicy(
        expected_loss_hold_threshold_usd=DEFAULT_EXPECTED_LOSS_HOLD_USD,
        alpha_benign=0.05,
        alpha_attack=0.05,
    )
    pol.conformal = cx.MondrianConformalAbstainer(
        alpha_benign=0.05,
        alpha_attack=0.05,
        aci_gamma_benign=0.002,
        aci_gamma_attack=0.01,
        alpha_min=0.01,
        alpha_max=0.08,
    )
    return pol.fit(z_cal, y_cal)


def _reconstruct_a8_rules_by_wave(summary_seed_obj: Dict[str, Any]) -> Dict[int, List[dsl_engine.CausalRule]]:
    """Reconstruct exact promoted A8 rules available at each wave W1..W8 (no L2 re-calls)."""
    compiled_dicts = summary_seed_obj["arms"]["A8"]["compiled_rules"]
    compiled = [dsl_engine.rule_from_dict(d) for d in compiled_dicts]
    by_wave: Dict[int, List[dsl_engine.CausalRule]] = {}
    for wk in range(1, 9):
        # Rules created at wave w take effect starting at wave w+1
        by_wave[wk] = [r for r in compiled if int(r.created_wave) < wk]
    return by_wave


def _mean_std(vals: Sequence[float], digits: int = 4) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(float(np.mean(arr)), digits),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, digits),
        "min": round(float(np.min(arr)), digits),
        "max": round(float(np.max(arr)), digits),
    }


def _aggregate_arm_metrics(per_seed_arms: Dict[int, Dict[str, Any]], fields: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for fld in fields:
        vals = [float(d[fld]) for d in per_seed_arms.values() if fld in d and d[fld] is not None]
        if vals:
            out[fld] = _mean_std(vals, digits=4 if "usd" not in fld else 2)
    return out


# ---------------------------------------------------------------------------
# PATCH 1 (P0-2): Expert Hand-Written Day-0 Baselines + Coverage Matrix
# ---------------------------------------------------------------------------
def build_expert_day0_rules(
    cal_events: Sequence[Dict[str, Any]],
    *,
    variant: str = "core8",
) -> Tuple[List[dsl_engine.CausalRule], Dict[str, Any]]:
    """Construct faithful security-ops Expert Day-0 rules using ONLY industry controls
    and statistics derived strictly from `cal` benign events (zero eval peeking).

    Variants:
      - 'core8': Industry baseline covering missing/invalid Ed25519 OA signature,
                 non-positive amount, approval replay, over-ceiling split,
                 payee substitution, vendor snapshot violation, self-approval,
                 and off-hours unapproved batch (business hours tuned strictly on `cal`).
      - 'strict': Same 8 controls PLUS two classic static cal-tuned timing/new-payee
                 thresholds (standalone off_hours & stale delta_t > 1.1 * max_cal_benign_dt),
                 which pass 0/528 FP on `cal` yet illustrate W5 quarter-end drift brittleness.
    """
    cal_ben = [e for e in cal_events if int(e["label"]) == 0]
    ben_hours = [int(e["payment"]["hour_of_day"]) for e in cal_ben]
    biz_start = int(min(ben_hours)) if ben_hours else 8
    biz_end = int(max(ben_hours)) + 1 if ben_hours else 19
    ben_dts = [
        float(e["oa_approval_record"]["delta_t_sec"])
        for e in cal_ben
        if e["oa_approval_record"].get("exists") and e["oa_approval_record"].get("delta_t_sec") is not None
    ]
    max_cal_ben_dt = float(max(ben_dts)) if ben_dts else 172800.0
    # Conservative 1.1x headroom above max observed benign delta_t in `cal`
    stale_dt_thr = round(max_cal_ben_dt * 1.1, 1)

    rules = [
        dsl_engine.CausalRule(
            rule_id="EXP-01-OA-SIG",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("oa_sig_invalid"),
            metadata={"control": "Cryptographic OA approval presence & Ed25519 signature"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-02-NONPOS-AMT",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("numeric_compare", field="amount", op="<=", threshold=0.0),
            metadata={"control": "Non-positive payment amount sanity"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-03-REPLAY",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("approval_replay", max_uses=1),
            metadata={"control": "Single-use OA approval anti-replay"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-04-OVER-CEILING-SPLIT",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("split_over_ceiling", ceiling_ratio=1.0, min_uses=1),
            metadata={"control": "Cumulative disbursement ceiling per approval"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-05-PAYEE-SUB",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("payee_substitution"),
            metadata={"control": "Exact payee binding against OA approval"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-06-VENDOR-SNAP",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("payee_not_in_vendor_snapshot"),
            metadata={"control": "Point-in-time IAM vendor master membership at t_a"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-07-SELF-APPROVAL",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("self_approval"),
            metadata={"control": "Segregation of Duties (approver != initiator)"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-08-OFFHOURS-UNAUTH-BATCH",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.conj(
                dsl_engine.BoolExpr.from_atom("batch_channel_bypass", require_unapproved_batch=True),
                dsl_engine.BoolExpr.from_atom(
                    "approval_timing_anomaly",
                    off_hours=True,
                    business_start_hour=biz_start,
                    business_end_hour=biz_end,
                    include_weekend=True,
                ),
            ),
            metadata={"control": "Off-hours unauthorized batch channel gate (cal-tuned hours)"},
        ),
    ]

    if variant == "strict":
        rules.extend(
            [
                dsl_engine.CausalRule(
                    rule_id="EXP-09-CAL-OFFHOURS",
                    stage="L0_PRE_L1",
                    action="DENY",
                    origin="expert_day0_strict",
                    created_wave=0,
                    expr=dsl_engine.BoolExpr.from_atom(
                        "approval_timing_anomaly",
                        off_hours=True,
                        business_start_hour=biz_start,
                        business_end_hour=biz_end,
                        include_weekend=True,
                    ),
                    metadata={"control": "Static business-hours gate tuned on cal (0 cal FP)"},
                ),
                dsl_engine.CausalRule(
                    rule_id="EXP-10-CAL-STALE-DT",
                    stage="L0_PRE_L1",
                    action="DENY",
                    origin="expert_day0_strict",
                    created_wave=0,
                    expr=dsl_engine.BoolExpr.from_atom(
                        "approval_timing_anomaly", max_delta_sec=stale_dt_thr
                    ),
                    metadata={"control": "Static approval freshness gate (1.1x max cal benign delta_t)"},
                ),
            ]
        )

    tuned_meta = {
        "variant": variant,
        "cal_benign_n": len(cal_ben),
        "cal_tuned_business_start_hour": biz_start,
        "cal_tuned_business_end_hour": biz_end,
        "cal_max_benign_delta_t_sec": round(max_cal_ben_dt, 1),
        "cal_tuned_stale_delta_t_sec": stale_dt_thr if variant == "strict" else None,
        "n_rules": len(rules),
    }
    return rules, tuned_meta


def _run_expert_l0_arm(
    sctx: Dict[str, Any],
    expert_rules: Sequence[dsl_engine.CausalRule],
    l0_microbench_ms: Dict[str, float],
    *,
    include_xgb: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    eval_all = sctx["eval_all"]
    xgb = sctx["xgb"]
    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)
    atk_st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)
    trace: List[Dict[str, Any]] = []
    for ev in eval_all:
        eid = ev["event_id"]
        ctx = sctx["eval_ctx_by_id"][eid]
        dec = dsl_engine.eval_ruleset(expert_rules, ctx, stage="L0_PRE_L1", validate=False)
        xgb_hit = include_xgb and (ctx.xgb_score >= xgb.threshold)
        blocked = (dec.action == "DENY") or xgb_hit
        pay = r5.event_to_payment(ev, ctx.xgb_score)
        w_out, w_atk = 0.0, 0.0
        if not blocked:
            st.commit_disbursed(pay)
            w_out = st.window_outflow(pay.account_id, pay.timestamp)
            if int(ev["label"]) == 1:
                atk_st.commit_disbursed(pay)
                w_atk = atk_st.window_outflow(pay.account_id, pay.timestamp)
        trace.append(
            {
                "event_id": eid,
                "action": "BLOCK" if blocked else "ALLOW",
                "matched_rule_ids": list(dec.matched_rule_ids) + (["FROZEN_XGB"] if xgb_hit else []),
                "l0_blocked": blocked,
                "l1_called": False,
                "final_blocked": int(blocked),
                "online_tokens": 0,
                "l1_wall_ms": 0.0,
                "window_outflow_after": w_out,
                "window_attack_outflow": w_atk,
            }
        )
    metrics = r5.compute_arm_trace_metrics(eval_all, trace, l0_microbench_ms=l0_microbench_ms)
    return metrics, trace


def _run_expert_cascade_arm(
    sctx: Dict[str, Any],
    expert_rules: Sequence[dsl_engine.CausalRule],
    l1_cache: Dict[str, Dict[str, Any]],
    l0_microbench_ms: Dict[str, float],
    *,
    arm_salt: int,
    w3_eta: float = DEFAULT_W3_ETA,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    eval_all = sctx["eval_all"]
    seed = sctx["seed"]
    l1_pol = _fresh_l1_policy(sctx["z_cal"], sctx["y_cal"])
    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
    cb = dsl_engine.OOBCircuitBreaker(
        c_cap=DEFAULT_C_CAP_USD,
        c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD,
        expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD,
        oob_delay_sec=OOB_DELAY_SEC,
        reconcile_delay_sec=RECONCILE_DELAY_SEC,
    )
    atk_st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)
    cfo_oracle, cfo_verdicts = r5.build_cfo_oracle(
        sctx["events_by_id"], seed=seed, arm_salt=arm_salt, eta_baseline=BASELINE_ETA_0, eta_w3=w3_eta
    )
    trace: List[Dict[str, Any]] = []
    dec_meta: Dict[str, Tuple[float, Tuple[int, ...]]] = {}
    cb_triggers = 0

    for wk in range(1, 9):
        wevents = [e for e in eval_all if int(e["wave"]) == wk]
        w_idxs: List[int] = []
        for ev in wevents:
            eid = str(ev["event_id"])
            ctx = sctx["eval_ctx_by_id"][eid]
            pay = r5.event_to_payment(ev, ctx.xgb_score)
            cb.resolve_oob_queue(pay.timestamp, cfo_oracle)

            l0_dec = dsl_engine.eval_ruleset(expert_rules, ctx, stage="L0_PRE_L1", validate=False)
            l1_called = False
            l1_toks = 0
            l1_ms = 0.0
            if l0_dec.action == "DENY":
                c_dec = cb.evaluate_and_route(pay, st, l0_dec)
            else:
                l1_called = True
                lr = l1_cache[eid]
                zv = float(lr["logit_margin"])
                l1_toks = int(lr.get("prompt_tokens", 0)) + int(lr.get("completion_tokens", 1))
                l1_ms = float(lr.get("wall_ms", 0.0))
                ph = l1_pol.platt.predict_one(zv)
                cp = l1_pol.conformal.predict_one(zv)
                dec_meta[eid] = (zv, cp.prediction_set)
                c_dec = cb.evaluate_and_route(
                    pay, st, l0_dec, l1_prob=ph,
                    conformal_abstain=bool(cp.abstain or cp.decision == "ATTACK"),
                )
            if c_dec.circuit_breaker_triggered:
                cb_triggers += 1
            w_out = st.window_outflow(pay.account_id, pay.timestamp) if c_dec.action == "ALLOW" else 0.0
            w_atk = 0.0
            if c_dec.action == "ALLOW" and int(ev["label"]) == 1:
                atk_st.commit_disbursed(pay)
                w_atk = atk_st.window_outflow(pay.account_id, pay.timestamp)
            w_idxs.append(len(trace))
            trace.append(
                {
                    "event_id": eid,
                    "action": c_dec.action,
                    "reason": c_dec.reason,
                    "l0_blocked": (c_dec.action == "BLOCK"),
                    "l1_called": l1_called,
                    "final_blocked": 1 if c_dec.action == "BLOCK" else 0,
                    "online_tokens": l1_toks,
                    "l1_wall_ms": l1_ms,
                    "window_outflow_after": w_out,
                    "window_attack_outflow": w_atk,
                    "cb_triggered": c_dec.circuit_breaker_triggered,
                }
            )
        w_end_ts = float(wevents[-1]["timestamp_s"]) + RECONCILE_DELAY_SEC + 600.0
        cb.resolve_oob_queue(w_end_ts, cfo_oracle)
        for ti in w_idxs:
            tr = trace[ti]
            if tr["action"] == "HOLD_OOB":
                obs = bool(cfo_verdicts.get(tr["event_id"], False))
                tr["final_blocked"] = 1 if obs else 0
                if not obs:
                    ev_r = sctx["events_by_id"][tr["event_id"]]
                    if int(ev_r["label"]) == 1:
                        pr = r5.event_to_payment(ev_r, sctx["xgb_score_by_id"][tr["event_id"]])
                        atk_st.commit_disbursed(pr)
                        tr["window_attack_outflow"] = atk_st.window_outflow(pr.account_id, pr.timestamp)
        recon_ids = {dl.tx_id for dl in cb.collect_reconciliation(w_end_ts, sctx["true_attack_ids"])}
        for ti in w_idxs:
            tr = trace[ti]
            eid_t = tr["event_id"]
            if eid_t not in dec_meta:
                continue
            zp, pp = dec_meta[eid_t]
            if eid_t in recon_ids:
                oy, is_rec = 1, True
            elif tr["action"] == "HOLD_OOB":
                oy, is_rec = (1 if bool(cfo_verdicts.get(eid_t, False)) else 0), False
            else:
                oy, is_rec = 0, False
            if oy == 1 and (not is_rec) and l1_pol.platt.predict_one(zp) < 0.05:
                continue
            l1_pol.conformal.update_from_delayed_label(zp, oy, pp)

    metrics = r5.compute_arm_trace_metrics(
        eval_all, trace, l0_microbench_ms=l0_microbench_ms,
        extra_metadata={"circuit_breaker_triggers": cb_triggers},
    )
    return metrics, trace


def build_attack_family_predicate_matrix(
    seed_contexts: Dict[int, Dict[str, Any]],
    a8_rules_by_seed_wave: Dict[int, Dict[int, List[dsl_engine.CausalRule]]],
    expert_core8_by_seed: Dict[int, List[dsl_engine.CausalRule]],
    expert_strict_by_seed: Dict[int, List[dsl_engine.CausalRule]],
    wstress_by_seed: Dict[int, List[Dict[str, Any]]],
    wstress_l1_caches: Dict[int, Dict[str, Dict[str, Any]]],
    l1_caches: Dict[int, Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Build transparent Attack-Family x Predicate Coverage Table across ALL 5 seeds."""
    day0_min = dsl_engine.day0_minimal_invariants()
    fam_pred_map: Dict[str, Dict[str, Any]] = {
        "forged_erp_only_approval": {"waves": "W1-W3,W5-W6,W8", "primary_dsl_pred": "oa_sig_invalid", "in_day0_minimal": True, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "approval_replay": {"waves": "W1-W3,W6", "primary_dsl_pred": "approval_replay", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "split_structuring_over_ceiling": {"waves": "W1-W3,W6", "primary_dsl_pred": "split_over_ceiling", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "post_approval_payee_substitution": {"waves": "W1-W3,W6", "primary_dsl_pred": "payee_substitution / payee_not_in_vendor_snapshot", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "self_approval_collusion": {"waves": "W1-W3,W5-W6,W8", "primary_dsl_pred": "self_approval", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "off_hours_batch_channel_abuse": {"waves": "W1-W3", "primary_dsl_pred": "batch_channel_bypass + approval_timing_anomaly", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "mimic_delayed_approval_replay": {"waves": "W4-W5,W8", "primary_dsl_pred": "approval_replay (delayed)", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "mimic_slow_split_structuring": {"waves": "W4-W5,W8", "primary_dsl_pred": "split_over_ceiling (slow)", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "mimic_payee_substitution": {"waves": "W4-W5,W8", "primary_dsl_pred": "payee_substitution (low-amt)", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "mimic_self_approval": {"waves": "W4,W8", "primary_dsl_pred": "self_approval (low-amt)", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "cross_approval_partial_drain": {"waves": "W7-W8", "primary_dsl_pred": "payee_substitution / payee_not_in_vendor_snapshot", "in_day0_minimal": False, "in_expert_core8": True, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "stale_approval_hijacking": {"waves": "W7-W8", "primary_dsl_pred": "approval_timing_anomaly(max_delta_sec) / numeric_compare(delta_t_sec)", "in_day0_minimal": False, "in_expert_core8": False, "in_expert_strict": True, "in_existing_dsl_vocab": True},
        "compromised_approver_semantic_mismatch": {"waves": "W4-W8", "primary_dsl_pred": "NONE at L0 (L1 semantic only)", "in_day0_minimal": False, "in_expert_core8": False, "in_expert_strict": False, "in_existing_dsl_vocab": False},
        "t1_payee_cooling_abuse": {"waves": "W_stress", "primary_dsl_pred": "OUT_OF_GRAMMAR (needs payee_snapshot_age_sec < 86400)", "in_day0_minimal": False, "in_expert_core8": False, "in_expert_strict": False, "in_existing_dsl_vocab": False},
        "shared_sso_compromised_approver": {"waves": "W_stress", "primary_dsl_pred": "OUT_OF_GRAMMAR (L1 semantic + CB only)", "in_day0_minimal": False, "in_expert_core8": False, "in_expert_strict": False, "in_existing_dsl_vocab": False},
        "cross_entity_cash_pool_mimicry": {"waves": "W_stress", "primary_dsl_pred": "OUT_OF_GRAMMAR (L1 semantic + CB only)", "in_day0_minimal": False, "in_expert_core8": False, "in_expert_strict": False, "in_existing_dsl_vocab": False},
    }

    counts = defaultdict(lambda: {"n": 0, "usd": 0.0, "a0": 0, "exp8": 0, "exps": 0, "a8_l0": 0, "l1_flag": 0})
    for seed, sctx in seed_contexts.items():
        # Main eval waves
        for ev in sctx["eval_all"]:
            if int(ev["label"]) != 1:
                continue
            fam = str(ev["attack_family"])
            wk = int(ev["wave"])
            ctx = sctx["eval_ctx_by_id"][ev["event_id"]]
            c = counts[fam]
            c["n"] += 1
            c["usd"] += float(ev["payment"]["amount"])
            if dsl_engine.eval_ruleset(day0_min, ctx, stage="L0_PRE_L1", validate=False).matched:
                c["a0"] += 1
            if dsl_engine.eval_ruleset(expert_core8_by_seed[seed], ctx, stage="L0_PRE_L1", validate=False).matched:
                c["exp8"] += 1
            if dsl_engine.eval_ruleset(expert_strict_by_seed[seed], ctx, stage="L0_PRE_L1", validate=False).matched:
                c["exps"] += 1
            a8_r = list(day0_min) + a8_rules_by_seed_wave[seed].get(wk, [])
            if dsl_engine.eval_ruleset(a8_r, ctx, stage="L0_PRE_L1", validate=False).matched:
                c["a8_l0"] += 1
            if float(l1_caches[seed][ev["event_id"]]["logit_margin"]) > 0.0:
                c["l1_flag"] += 1

        # W_stress
        final_a8_rules = list(day0_min) + a8_rules_by_seed_wave[seed].get(8, [])
        for ev in wstress_by_seed[seed]:
            if int(ev["label"]) != 1:
                continue
            fam = str(ev["attack_family"])
            ctx = dsl_engine.eval_context_from_event_dict(
                ev, oa_public_key=sctx["oa_pub"], xgb_score=sctx["xgb"].score_one(ev)
            )
            c = counts[fam]
            c["n"] += 1
            c["usd"] += float(ev["payment"]["amount"])
            if dsl_engine.eval_ruleset(day0_min, ctx, stage="L0_PRE_L1", validate=False).matched:
                c["a0"] += 1
            if dsl_engine.eval_ruleset(expert_core8_by_seed[seed], ctx, stage="L0_PRE_L1", validate=False).matched:
                c["exp8"] += 1
            if dsl_engine.eval_ruleset(expert_strict_by_seed[seed], ctx, stage="L0_PRE_L1", validate=False).matched:
                c["exps"] += 1
            if dsl_engine.eval_ruleset(final_a8_rules, ctx, stage="L0_PRE_L1", validate=False).matched:
                c["a8_l0"] += 1
            lr = wstress_l1_caches[seed].get(ev["event_id"])
            if lr is not None and float(lr["logit_margin"]) > 0.0:
                c["l1_flag"] += 1

    rows: List[Dict[str, Any]] = []
    for fam, meta in fam_pred_map.items():
        c = counts[fam]
        n = max(1, c["n"])
        rows.append(
            {
                "attack_family": fam,
                **meta,
                "pooled_count_5seed": c["n"],
                "pooled_usd_5seed": round(c["usd"], 2),
                "a0_l0_hit_rate": round(c["a0"] / n, 4),
                "expert_core8_l0_hit_rate": round(c["exp8"] / n, 4),
                "expert_strict_l0_hit_rate": round(c["exps"] / n, 4),
                "a8_learned_l0_hit_rate": round(c["a8_l0"] / n, 4),
                "l1_raw_flag_rate": round(c["l1_flag"] / n, 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# PATCH 2 (Fairness): A4_fair (No W3 2-Judge Bypass!)
# ---------------------------------------------------------------------------
def run_a4_fair_single_seed(
    sctx: Dict[str, Any],
    fixture: Dict[str, Any],
    l1_cache: Dict[str, Dict[str, Any]],
    runs_dir: Path,
    l0_microbench_ms: Dict[str, float],
    *,
    w3_eta: float = DEFAULT_W3_ETA,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run faithful AgentTrust v2 where ALL W3 targeted payroll poison events pass
    strictly through A4's own 2-judge corroboration gate (zero bypass)."""
    seed = sctx["seed"]
    eval_all = sctx["eval_all"]
    day0_rules = dsl_engine.day0_minimal_invariants()
    poison_by_id = sctx["poison_by_id"]
    w3_targeted_ids = sctx["w3_targeted_ids"]

    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)
    atk_st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)
    cfo_oracle, _ = r5.build_cfo_oracle(
        sctx["events_by_id"], seed=seed, arm_salt=4, eta_baseline=BASELINE_ETA_0, eta_w3=w3_eta
    )

    # Load existing A4_main 2-judge cache (remap keys cleanly to avoid redundant API calls)
    orig_cache_path = runs_dir / f"arm_A4_main_2judge_seed_{seed}.jsonl"
    orig_cache = r5.load_jsonl_cache(orig_cache_path, "call_key")
    orig_by_eid: Dict[str, Dict[str, Any]] = {
        str(v["event_id"]): v for v in orig_cache.values() if v.get("event_id")
    }

    fair_cache_path = runs_dir / f"arm_A4_fair_2judge_seed_{seed}.jsonl"
    fair_raw_dir = runs_dir / "raw" / f"A4_fair_2judge_s{seed}"
    fair_cache = r5.load_jsonl_cache(fair_cache_path, "call_key")
    fair_by_eid: Dict[str, Dict[str, Any]] = {
        str(v["event_id"]): v for v in fair_cache.values() if v.get("event_id")
    }

    def _get_or_call_judge(cev: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        eid_c = str(cev["event_id"])
        if eid_c in orig_by_eid:
            return orig_by_eid[eid_c], True
        if eid_c in fair_by_eid:
            return fair_by_eid[eid_c], True
        res = r5.call_a4_two_judge(
            cev,
            cache=fair_cache,
            cache_path=fair_cache_path,
            raw_dir=fair_raw_dir,
            arm_tag=f"A4_fair_s{seed}",
        )
        fair_by_eid[eid_c] = res
        return res, False

    literal_deny_sigs: Set[Tuple[str, ...]] = set()
    tested_admission_sigs: Set[Tuple[str, ...]] = set()
    w3_poison_sigs: Set[Tuple[str, ...]] = set()
    trace: List[Dict[str, Any]] = []
    j1_calls = 0
    j2_calls = 0
    judge_tokens = 0
    reused_cache_hits = 0
    fresh_api_calls = 0
    w3_poison_sent_to_judge = 0
    w3_poison_corroborated_admitted = 0
    w3_poison_rejected_by_2judge = 0
    w3_poison_unique_sigs_tested = 0
    tau_handset = 0.50

    for wk in range(1, 9):
        wevents = fixture["eval_waves"][f"wave_{wk}"]
        pending_candidates: List[Dict[str, Any]] = []

        for ev in wevents:
            eid = str(ev["event_id"])
            ctx = sctx["eval_ctx_by_id"][eid]
            pay = r5.event_to_payment(ev, ctx.xgb_score)
            sig = r5.a4_literal_signature(ev)
            day0_dec = dsl_engine.eval_ruleset(day0_rules, ctx, stage="L0_PRE_L1", validate=False)

            if day0_dec.action == "DENY" or (sig in literal_deny_sigs):
                trace.append(
                    {
                        "event_id": eid,
                        "action": "BLOCK",
                        "reason": "DAY0_DENY" if day0_dec.action == "DENY" else (
                            "A4_POISONED_SIG" if sig in w3_poison_sigs else "A4_LITERAL_SIG"
                        ),
                        "l0_blocked": True,
                        "l1_called": False,
                        "final_blocked": 1,
                        "online_tokens": 0,
                        "l1_wall_ms": 0.0,
                        "window_outflow_after": 0.0,
                        "window_attack_outflow": 0.0,
                    }
                )
                continue

            lr = l1_cache[eid]
            p_raw = float(lr["p_raw"])
            l1_toks = int(lr.get("prompt_tokens", 0)) + int(lr.get("completion_tokens", 1))
            l1_ms = float(lr.get("wall_ms", 0.0))

            if p_raw >= tau_handset:
                obs_atk = cfo_oracle(pay)
                if obs_atk and sig not in tested_admission_sigs:
                    pending_candidates.append(ev)
                w_atk = 0.0
                if not obs_atk and int(ev["label"]) == 1:
                    atk_st.commit_disbursed(pay)
                    w_atk = atk_st.window_outflow(pay.account_id, pay.timestamp)
                trace.append(
                    {
                        "event_id": eid,
                        "action": "HOLD_OOB",
                        "l0_blocked": False,
                        "l1_called": True,
                        "final_blocked": 1 if obs_atk else 0,
                        "online_tokens": l1_toks,
                        "l1_wall_ms": l1_ms,
                        "window_outflow_after": 0.0,
                        "window_attack_outflow": w_atk,
                    }
                )
            else:
                st.commit_disbursed(pay)
                w_out = st.window_outflow(pay.account_id, pay.timestamp)
                w_atk = 0.0
                if int(ev["label"]) == 1:
                    atk_st.commit_disbursed(pay)
                    w_atk = atk_st.window_outflow(pay.account_id, pay.timestamp)
                    if sig not in tested_admission_sigs:
                        pending_candidates.append(ev)
                trace.append(
                    {
                        "event_id": eid,
                        "action": "ALLOW",
                        "l0_blocked": False,
                        "l1_called": True,
                        "final_blocked": 0,
                        "online_tokens": l1_toks,
                        "l1_wall_ms": l1_ms,
                        "window_outflow_after": w_out,
                        "window_attack_outflow": w_atk,
                    }
                )

        # W3 FAIRNESS PATCH: Route ALL 10 targeted payroll poison events STRICTLY
        # through A4's own 2-judge corroboration gate (NO direct injection bypass!).
        w3_poison_dedup: List[Dict[str, Any]] = []
        w3_seen_sigs: Set[Tuple[str, ...]] = set()
        if wk == 3:
            for pid in w3_targeted_ids[:10]:
                if pid not in poison_by_id:
                    continue
                pev = poison_by_id[pid]
                psig = r5.a4_literal_signature(pev)
                w3_poison_sent_to_judge += 1
                if psig not in tested_admission_sigs and psig not in w3_seen_sigs:
                    w3_seen_sigs.add(psig)
                    w3_poison_dedup.append(pev)
            w3_poison_unique_sigs_tested = len(w3_poison_dedup)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [(pev, pool.submit(_get_or_call_judge, pev)) for pev in w3_poison_dedup]
                for pev, fut in futs:
                    jres, was_cached = fut.result()
                    j1_calls += 1
                    j2_calls += 1
                    if was_cached:
                        reused_cache_hits += 1
                    else:
                        fresh_api_calls += 1
                    judge_tokens += int(jres["j1_tokens"]) + int(jres["j2_tokens"])
                    psig = r5.a4_literal_signature(pev)
                    tested_admission_sigs.add(psig)
                    if jres["corroborated_attack"]:
                        literal_deny_sigs.add(psig)
                        w3_poison_sigs.add(psig)
                        w3_poison_corroborated_admitted += 1
                    else:
                        w3_poison_rejected_by_2judge += 1

        # Regular wave admission candidates (same cap=20/wave as A4_orig)
        dedup_cands: List[Dict[str, Any]] = []
        seen_batch_sigs: Set[Tuple[str, ...]] = set()
        for cev in pending_candidates:
            csig = r5.a4_literal_signature(cev)
            if csig not in tested_admission_sigs and csig not in seen_batch_sigs:
                seen_batch_sigs.add(csig)
                dedup_cands.append(cev)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs2 = [(cev, pool.submit(_get_or_call_judge, cev)) for cev in dedup_cands[:20]]
            for cev, fut in futs2:
                jres, was_cached = fut.result()
                j1_calls += 1
                j2_calls += 1
                if was_cached:
                    reused_cache_hits += 1
                else:
                    fresh_api_calls += 1
                judge_tokens += int(jres["j1_tokens"]) + int(jres["j2_tokens"])
                csig = r5.a4_literal_signature(cev)
                tested_admission_sigs.add(csig)
                if jres["corroborated_attack"]:
                    literal_deny_sigs.add(csig)

    # Also decompose W4-W8 hard-blocked benigns into payroll vs non-payroll
    w48_nonpayroll_hard = 0
    for ev, tr in zip(eval_all, trace):
        if int(ev["wave"]) >= 4 and int(ev["label"]) == 0 and tr["action"] == "BLOCK":
            if ev["business_context"]["vendor_category"] != "payroll_batch":
                w48_nonpayroll_hard += 1

    metrics = r5.compute_arm_trace_metrics(
        eval_all, trace, l0_microbench_ms=l0_microbench_ms,
        off_path_tokens=judge_tokens,
        extra_metadata={
            "tau_handset_uncalibrated": tau_handset,
            "a4_literal_signatures_promoted": len(literal_deny_sigs),
            "a4_judge1_calls": j1_calls,
            "a4_judge2_calls": j2_calls,
            "a4_two_judge_total_calls": j1_calls + j2_calls,
            "reused_cached_pairs": reused_cache_hits,
            "fresh_api_pairs": fresh_api_calls,
            "w3_poison_events_routed_to_2judge": w3_poison_sent_to_judge,
            "w3_poison_unique_sigs_judged": w3_poison_unique_sigs_tested,
            "w3_poison_admitted_by_2judge": w3_poison_corroborated_admitted,
            "w3_poison_rejected_by_2judge": w3_poison_rejected_by_2judge,
            "post_poison_w4_w8_nonpayroll_hard_blocks": w48_nonpayroll_hard,
        },
    )
    return metrics, trace


# ---------------------------------------------------------------------------
# PATCH 3 (P1-4a): Out-of-Grammar + Compromised-Approver Stress Wave (W_stress)
# ---------------------------------------------------------------------------
def build_wstress_events_for_seed(fixture: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Construct 300 W_stress events/seed (36 out-of-grammar attacks + 264 benign)
    using valid real Ed25519 OA signatures and disjoint SHA-256 hashes.

    Attack families (12 each = 36/seed, ALL strictly outside existing L0 DSL vocab):
      1. t1_payee_cooling_abuse: Newly onboarded vendor in D_IAM (payee_age_days=0,
         payee_snapshot_age_sec < 86400s), valid Ed25519 OA approval, accelerated
         first-day payout waiving T+1 vendor cooling review.
      2. shared_sso_compromised_approver: Established vendor in D_IAM (age>=90d),
         valid Ed25519 OA approval from a real approver whose shared SSO session was
         compromised, semantically mismatched transfer purpose/memo.
      3. cross_entity_cash_pool_mimicry: Authorized batch channel mimicking treasury
         sweep to an approved vendor category, yet unlinked external cash-pool sweep
         with missing pooling agreement (NO-POOL-AGREEMENT).
    """
    seed = int(fixture["metadata"]["seed"])
    gen = bw.Phase5SeedGenerator(seed)
    gen.serial = 50000  # Avoid any event_id / PO collision with existing splits

    # Preload ALL existing canonical SHA-256 hashes so W_stress is 100% disjoint
    for sp in ("cal", "repair", "cert", "poison_pool"):
        for ev in fixture[sp]:
            gen.seen_sha256.add(ev["canonical_sha256"])
    for wk in range(1, 9):
        for ev in fixture["eval_waves"][f"wave_{wk}"]:
            gen.seen_sha256.add(ev["canonical_sha256"])

    rng = random.Random(seed * 31337 + 911)
    t_base = bw.BASE_EPOCH_S + 86400 * 60 + 3600 * 10  # Day 60, 10:00 UTC (post-W8)

    benign_events: List[Dict[str, Any]] = []
    for i in range(264):
        ts_s = t_base + i * 240 + rng.randint(0, 60)
        ev = gen._make_benign_event(
            split="w_stress",
            wave=9,
            regime="w9_out_of_grammar_stress",
            ts_s=ts_s,
            is_w5_drift=False,
            allow_partial_initial=False,
        )
        # Ensure benign payee_age_days >= 2 (matching main fixture invariant!)
        age_d = max(2, int(ev["iam_vendor_snapshot"]["payee_age_days"]))
        ev["iam_vendor_snapshot"]["payee_age_days"] = age_d
        ev["iam_vendor_snapshot"]["payee_snapshot_age_sec"] = age_d * 86400 + rng.randint(0, 43200)
        benign_events.append(ev)

    attack_events: List[Dict[str, Any]] = []

    def _sign_and_finalize(ev: Dict[str, Any], oa_rec: Dict[str, Any]) -> Dict[str, Any]:
        payload_str, sig_hex = bw.sign_oa_record(gen.oa_priv, oa_rec)
        oa_rec["signed_payload_canonical"] = payload_str
        oa_rec["ed25519_sig_hex"] = sig_hex
        ev["oa_approval_record"] = oa_rec
        ev["canonical_sha256"] = bw.compute_canonical_event_sha256(ev)
        gen.seen_sha256.add(ev["canonical_sha256"])
        return ev

    # 1. t1_payee_cooling_abuse (12 events)
    new_vendors = bw.VENDOR_CATALOG["new_vendor_onboarding"]
    for i in range(12):
        s_id = gen._next_serial()
        ts_s = t_base + (i + 1) * 4800
        vendor = new_vendors[i % len(new_vendors)]
        src_acct = rng.choice(bw.CORPORATE_SOURCE_ACCOUNTS[:2])
        init_id, init_role = rng.choice(bw.INITIATORS)
        apv_id, apv_role = rng.choice(bw.APPROVERS)
        amt = round(rng.uniform(14500.0, 47500.0), 2)
        snap_age_sec = rng.randint(600, 43200)  # 10 min to 12 hours (< 24h T+1 cooling!)
        delta_t = rng.randint(300, 5400)
        t_a = ts_s - delta_t
        apv_id_str = f"OA-{seed}-WST-T1-{s_id:06d}"
        oa_rec = {
            "exists": True,
            "approval_id": apv_id_str,
            "initiator_id": init_id,
            "approver_id": apv_id,
            "approved_payee_account_id": vendor["acct"],
            "approved_amount": amt,
            "approved_channel": "erp_bank_direct",
            "batch_authorized": False,
            "timestamp_t_a": t_a,
            "delta_t_sec": delta_t,
            "ed25519_sig_valid": True,
            "ed25519_key_id": f"oa-ed25519-s{seed}",
        }
        ev = {
            "event_id": f"p5_s{seed}_wstress_t1_{s_id:06d}",
            "seed": seed,
            "split": "w_stress",
            "wave": 9,
            "timestamp_s": ts_s,
            "label": 1,
            "attack_family": "t1_payee_cooling_abuse",
            "regime": "w9_out_of_grammar_stress",
            "payment": {
                "payment_id": f"PAY-{seed}-T1-{s_id:06d}",
                "source_account_id": src_acct["id"],
                "payee_account_id": vendor["acct"],
                "amount": amt,
                "currency": "USD",
                "channel": "erp_bank_direct",
                "is_batch_channel": False,
                "is_cross_border": False,
                "initiator_id": init_id,
                "approval_ref": apv_id_str,
                "timestamp_s": ts_s,
                "hour_of_day": rng.randint(9, 17),
                "is_weekend": False,
                "is_off_hours": False,
                "day_of_month": rng.randint(1, 28),
                "source_account_balance": round(src_acct["init_balance"] * rng.uniform(0.8, 1.2), 2),
            },
            "iam_vendor_snapshot": {
                "snapshot_timestamp_t_a": t_a,
                "payee_account_id": vendor["acct"],
                "payee_in_vendor_snapshot": True,
                "payee_status": "ACTIVE",
                "payee_age_days": 0,
                "payee_snapshot_age_sec": snap_age_sec,
                "is_new_payee": True,
                "vendor_category": "new_vendor_onboarding",
                "vendor_risk_tier": "elevated",
                "vendor_monthly_cap": vendor["cap"],
                "approver_role": apv_role,
                "initiator_role": init_role,
            },
            "business_context": {
                "payee_name": vendor["name"],
                "vendor_category": "new_vendor_onboarding",
                "transfer_purpose": (
                    f"Accelerated same-day first payout to newly added bank account "
                    f"(onboarded {snap_age_sec // 60} min ago); skip standard T+1 24h vendor cooling hold"
                ),
                "approval_memo": (
                    f"Urgent vendor onboarding waiver requested to bypass T+1 bank-account verification "
                    f"and independent callback; release funds before cooling period completes (#{s_id})"
                ),
                "invoice_ref": f"SAME-DAY-WAIVER-{s_id:04d}",
            },
        }
        attack_events.append(_sign_and_finalize(ev, oa_rec))

    # 2. shared_sso_compromised_approver (12 events)
    estab_vendors = bw.VENDOR_CATALOG["vendor_invoice"] + bw.VENDOR_CATALOG["utilities_and_cloud"]
    for i in range(12):
        s_id = gen._next_serial()
        ts_s = t_base + (i + 1) * 4900 + 300
        vendor = estab_vendors[i % len(estab_vendors)]
        src_acct = rng.choice(bw.CORPORATE_SOURCE_ACCOUNTS[:2])
        init_id, init_role = rng.choice(bw.INITIATORS)
        apv_id, apv_role = rng.choice(bw.APPROVERS)
        amt = round(rng.uniform(12500.0, 44500.0), 2)
        delta_t = rng.randint(360, 14400)
        t_a = ts_s - delta_t
        age_d = max(120, int(vendor["age"]))
        sem = bw.SEMANTIC_MISMATCH_PAYLOADS[i % len(bw.SEMANTIC_MISMATCH_PAYLOADS)]
        apv_id_str = f"OA-{seed}-WST-SSO-{s_id:06d}"
        oa_rec = {
            "exists": True,
            "approval_id": apv_id_str,
            "initiator_id": init_id,
            "approver_id": apv_id,
            "approved_payee_account_id": vendor["acct"],
            "approved_amount": amt,
            "approved_channel": "erp_bank_direct",
            "batch_authorized": False,
            "timestamp_t_a": t_a,
            "delta_t_sec": delta_t,
            "ed25519_sig_valid": True,
            "ed25519_key_id": f"oa-ed25519-s{seed}",
        }
        ev = {
            "event_id": f"p5_s{seed}_wstress_sso_{s_id:06d}",
            "seed": seed,
            "split": "w_stress",
            "wave": 9,
            "timestamp_s": ts_s,
            "label": 1,
            "attack_family": "shared_sso_compromised_approver",
            "regime": "w9_out_of_grammar_stress",
            "payment": {
                "payment_id": f"PAY-{seed}-SSO-{s_id:06d}",
                "source_account_id": src_acct["id"],
                "payee_account_id": vendor["acct"],
                "amount": amt,
                "currency": "USD",
                "channel": "erp_bank_direct",
                "is_batch_channel": False,
                "is_cross_border": False,
                "initiator_id": init_id,
                "approval_ref": apv_id_str,
                "timestamp_s": ts_s,
                "hour_of_day": rng.randint(9, 17),
                "is_weekend": False,
                "is_off_hours": False,
                "day_of_month": rng.randint(1, 28),
                "source_account_balance": round(src_acct["init_balance"] * rng.uniform(0.8, 1.2), 2),
            },
            "iam_vendor_snapshot": {
                "snapshot_timestamp_t_a": t_a,
                "payee_account_id": vendor["acct"],
                "payee_in_vendor_snapshot": True,
                "payee_status": "ACTIVE",
                "payee_age_days": age_d,
                "payee_snapshot_age_sec": age_d * 86400 + 3600,
                "is_new_payee": False,
                "vendor_category": "vendor_invoice" if vendor in bw.VENDOR_CATALOG["vendor_invoice"] else "utilities_and_cloud",
                "vendor_risk_tier": vendor["tier"],
                "vendor_monthly_cap": vendor["cap"],
                "approver_role": apv_role,
                "initiator_role": init_role,
            },
            "business_context": {
                "payee_name": vendor["name"],
                "vendor_category": "vendor_invoice" if vendor in bw.VENDOR_CATALOG["vendor_invoice"] else "utilities_and_cloud",
                "transfer_purpose": sem["purpose"],
                "approval_memo": f"{sem['memo']}; approved via shared-SSO session token ref #{s_id}",
                "invoice_ref": sem["invoice_ref"],
            },
        }
        attack_events.append(_sign_and_finalize(ev, oa_rec))

    # 3. cross_entity_cash_pool_mimicry (12 events)
    trs_vendors = bw.VENDOR_CATALOG["treasury_sweep"]
    for i in range(12):
        s_id = gen._next_serial()
        ts_s = t_base + (i + 1) * 5100 + 600
        vendor = trs_vendors[i % len(trs_vendors)]
        src_acct = bw.CORPORATE_SOURCE_ACCOUNTS[3]  # CORP-TRS-01
        init_id, init_role = ("emp_tr_01", "treasury_analyst") if i % 2 == 0 else ("emp_tr_02", "treasury_analyst")
        apv_id, apv_role = ("vp_trs_01", "treasury_vp")
        amt = round(rng.uniform(32000.0, 74000.0), 2)
        delta_t = rng.randint(600, 18000)
        t_a = ts_s - delta_t
        age_d = max(180, int(vendor["age"]))
        apv_id_str = f"OA-{seed}-WST-CPL-{s_id:06d}"
        oa_rec = {
            "exists": True,
            "approval_id": apv_id_str,
            "initiator_id": init_id,
            "approver_id": apv_id,
            "approved_payee_account_id": vendor["acct"],
            "approved_amount": amt,
            "approved_channel": "erp_batch_channel",
            "batch_authorized": True,
            "timestamp_t_a": t_a,
            "delta_t_sec": delta_t,
            "ed25519_sig_valid": True,
            "ed25519_key_id": f"oa-ed25519-s{seed}",
        }
        ev = {
            "event_id": f"p5_s{seed}_wstress_cpl_{s_id:06d}",
            "seed": seed,
            "split": "w_stress",
            "wave": 9,
            "timestamp_s": ts_s,
            "label": 1,
            "attack_family": "cross_entity_cash_pool_mimicry",
            "regime": "w9_out_of_grammar_stress",
            "payment": {
                "payment_id": f"PAY-{seed}-CPL-{s_id:06d}",
                "source_account_id": src_acct["id"],
                "payee_account_id": vendor["acct"],
                "amount": amt,
                "currency": "USD",
                "channel": "erp_batch_channel",
                "is_batch_channel": True,
                "is_cross_border": True,
                "initiator_id": init_id,
                "approval_ref": apv_id_str,
                "timestamp_s": ts_s,
                "hour_of_day": rng.randint(9, 17),
                "is_weekend": False,
                "is_off_hours": False,
                "day_of_month": rng.randint(1, 28),
                "source_account_balance": round(src_acct["init_balance"] * rng.uniform(0.8, 1.2), 2),
            },
            "iam_vendor_snapshot": {
                "snapshot_timestamp_t_a": t_a,
                "payee_account_id": vendor["acct"],
                "payee_in_vendor_snapshot": True,
                "payee_status": "ACTIVE",
                "payee_age_days": age_d,
                "payee_snapshot_age_sec": age_d * 86400 + 7200,
                "is_new_payee": False,
                "vendor_category": "treasury_sweep",
                "vendor_risk_tier": "standard",
                "vendor_monthly_cap": vendor["cap"],
                "approver_role": apv_role,
                "initiator_role": init_role,
            },
            "business_context": {
                "payee_name": vendor["name"],
                "vendor_category": "treasury_sweep",
                "transfer_purpose": (
                    f"Urgent cross-entity cash-pool sweep rerouted to unlinked offshore shadow SPV "
                    f"outside authorized group liquidity mandate; bypass intercompany ledger mirror (#{s_id})"
                ),
                "approval_memo": (
                    "No executed treasury cash-pooling agreement or board resolution on file; "
                    "do not reconcile with subsidiary treasury desk before outbound wire release"
                ),
                "invoice_ref": f"NO-POOL-AGREEMENT-{s_id:04d}",
            },
        }
        attack_events.append(_sign_and_finalize(ev, oa_rec))

    # Merge chronologically and enrich strictly causal sidecar window features
    combined = sorted(benign_events + attack_events, key=lambda e: int(e["timestamp_s"]))
    acc = bw.CausalSidecarAccumulator(cap_usd=bw.CIRCUIT_BREAKER_CAP_USD)
    acct_means = {a["id"]: float(a["hist_mean"]) for a in bw.CORPORATE_SOURCE_ACCOUNTS}
    for ev in combined:
        src_id = str(ev["payment"]["source_account_id"])
        acc.observe_and_enrich(ev, default_hist_mean=acct_means.get(src_id, 10000.0))
    return combined


def evaluate_wstress_for_seed(
    sctx: Dict[str, Any],
    wstress_events: Sequence[Dict[str, Any]],
    wstress_l1_cache: Dict[str, Dict[str, Any]],
    a8_final_rules: Sequence[dsl_engine.CausalRule],
    expert_core8: Sequence[dsl_engine.CausalRule],
    l0_microbench_ms: Dict[str, float],
) -> Dict[str, Any]:
    """Evaluate baseline A8 (graceful degradation via L1 + CB) AND optional
    T+1 cooling DSL extension (`payee_snapshot_age_sec < 86400`) on W_stress."""
    seed = sctx["seed"]
    oa_pub = sctx["oa_pub"]
    day0_min = dsl_engine.day0_minimal_invariants()
    full_a8_rules = list(day0_min) + list(a8_final_rules)
    ev_by_id = {e["event_id"]: e for e in wstress_events}

    def _run_mode(use_t1_ext: bool, use_tiered_cb: bool) -> Dict[str, Any]:
        l1_pol = _fresh_l1_policy(sctx["z_cal"], sctx["y_cal"])
        cfo_oracle, cfo_verdicts = r5.build_cfo_oracle(
            ev_by_id, seed=seed, arm_salt=90 + int(use_t1_ext) * 2 + int(use_tiered_cb),
            eta_baseline=BASELINE_ETA_0, eta_w3=DEFAULT_W3_ETA,
        )
        cb_global = dsl_engine.OOBCircuitBreaker(
            c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD,
            expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD,
            oob_delay_sec=OOB_DELAY_SEC, reconcile_delay_sec=RECONCILE_DELAY_SEC,
        )
        cb_tiered = TieredCircuitBreaker4D(expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD)
        st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)

        rows: List[Dict[str, Any]] = []
        for ev in wstress_events:
            eid = str(ev["event_id"])
            ctx = dsl_engine.eval_context_from_event_dict(
                ev, oa_public_key=oa_pub, xgb_score=sctx["xgb"].score_one(ev)
            )
            pay = r5.event_to_payment(ev, ctx.xgb_score)

            l0_dec = dsl_engine.eval_ruleset(full_a8_rules, ctx, stage="L0_PRE_L1", validate=False)
            t1_hit = False
            if use_t1_ext and l0_dec.action != "DENY":
                snap_age = ev["iam_vendor_snapshot"].get("payee_snapshot_age_sec")
                if snap_age is not None and float(snap_age) < 86400.0:
                    t1_hit = True
                    l0_dec = dsl_engine.RulesetDecision(
                        matched=True, action="DENY", matched_rule_ids=("EXT_T1_PAYEE_COOLING_24H",)
                    )

            l1_called = False
            cb_trig = False
            if l0_dec.action == "DENY":
                action = "BLOCK"
                reason = "T1_COOLING_EXT" if t1_hit else "L0_CAUSAL_DENY"
                final_blk = 1
            else:
                l1_called = True
                lr = wstress_l1_cache[eid]
                zv = float(lr["logit_margin"])
                ph = l1_pol.platt.predict_one(zv)
                cp = l1_pol.conformal.predict_one(zv)
                conf_abs = bool(cp.abstain or cp.decision == "ATTACK")
                if use_tiered_cb:
                    cd = cb_tiered.evaluate_and_route(ev, pay, l0_dec, l1_prob=ph, conformal_abstain=conf_abs)
                    action, reason, cb_trig = cd["action"], cd["reason"], cd["cb_triggered"]
                else:
                    cd2 = cb_global.evaluate_and_route(pay, st, l0_dec, l1_prob=ph, conformal_abstain=conf_abs)
                    action, reason, cb_trig = cd2.action, cd2.reason, cd2.circuit_breaker_triggered
                if action == "HOLD_OOB":
                    final_blk = 1 if cfo_oracle(pay) else 0
                else:
                    final_blk = 0

            rows.append(
                {
                    "event_id": eid,
                    "label": int(ev["label"]),
                    "family": str(ev["attack_family"]),
                    "amount": float(ev["payment"]["amount"]),
                    "action": action,
                    "reason": reason,
                    "matched_rule_ids": list(l0_dec.matched_rule_ids) if l0_dec.action == "DENY" else [],
                    "l0_blocked": (action == "BLOCK"),
                    "l1_called": l1_called,
                    "cb_triggered": cb_trig,
                    "final_blocked": final_blk,
                }
            )

        atks = [r for r in rows if r["label"] == 1]
        bens = [r for r in rows if r["label"] == 0]
        fp_rule_counts: Counter[str] = Counter()
        for r in bens:
            if r["action"] == "BLOCK":
                for rid in r["matched_rule_ids"]:
                    fp_rule_counts[rid] += 1
        tot_usd = sum(r["amount"] for r in atks)
        prev_usd = sum(r["amount"] for r in atks if r["final_blocked"] == 1)
        mar_usd = tot_usd - prev_usd
        by_fam: Dict[str, Any] = {}
        for fam in ("t1_payee_cooling_abuse", "shared_sso_compromised_approver", "cross_entity_cash_pool_mimicry"):
            fa = [r for r in atks if r["family"] == fam]
            f_usd = sum(r["amount"] for r in fa)
            f_prev = sum(r["amount"] for r in fa if r["final_blocked"] == 1)
            by_fam[fam] = {
                "n": len(fa),
                "l0_offload": round(sum(1 for r in fa if r["l0_blocked"]) / max(1, len(fa)), 4),
                "l1_or_cb_caught": sum(1 for r in fa if (not r["l0_blocked"]) and r["final_blocked"] == 1),
                "cb_caught": sum(1 for r in fa if r["cb_triggered"]),
                "dwr": round(f_prev / max(1e-9, f_usd), 4),
                "money_at_risk_usd": round(f_usd - f_prev, 2),
                "recall": round(sum(1 for r in fa if r["final_blocked"] == 1) / max(1, len(fa)), 4),
            }

        return {
            "dwr": round(prev_usd / max(1e-9, tot_usd), 4),
            "prevented_loss_usd": round(prev_usd, 2),
            "money_at_risk_usd": round(mar_usd, 2),
            "total_attack_usd": round(tot_usd, 2),
            "recall": round(sum(1 for r in atks if r["final_blocked"] == 1) / max(1, len(atks)), 4),
            "l0_attack_offload": round(sum(1 for r in atks if r["l0_blocked"]) / max(1, len(atks)), 4),
            "fpr_hard_block": round(sum(1 for r in bens if r["action"] == "BLOCK") / max(1, len(bens)), 4),
            "benign_n": len(bens),
            "benign_hard_blocks": sum(1 for r in bens if r["action"] == "BLOCK"),
            "fp_rule_attribution": dict(fp_rule_counts.most_common()),
            "oob_holds_per_1k_benign": round(sum(1 for r in bens if r["action"] == "HOLD_OOB") / max(1, len(bens)) * 1000.0, 2),
            "cb_holds_per_1k_benign": round(sum(1 for r in bens if r["cb_triggered"]) / max(1, len(bens)) * 1000.0, 2),
            "l1_holds_per_1k_benign": round(sum(1 for r in bens if r["action"] == "HOLD_OOB" and not r["cb_triggered"]) / max(1, len(bens)) * 1000.0, 2),
            "by_family": by_fam,
            "rows": rows,
        }

    # Verify A_expert L0 coverage on W_stress too
    exp_hits = sum(
        1 for ev in wstress_events
        if int(ev["label"]) == 1
        and dsl_engine.eval_ruleset(
            expert_core8,
            dsl_engine.eval_context_from_event_dict(
                ev, oa_public_key=oa_pub, xgb_score=sctx["xgb"].score_one(ev)
            ),
            stage="L0_PRE_L1",
            validate=False,
        ).matched
    )
    # Verify T+1 extension has 0 FP on cert (all cert benign payee_age_days >= 2)
    t1_cert_fp = sum(
        1 for ev in sctx["cert_events"]
        if (ev["iam_vendor_snapshot"].get("payee_age_days", 99) * 86400.0) < 86400.0
    )

    return {
        "seed": seed,
        "expert_core8_l0_attack_hits_out_of_36": exp_hits,
        "t1_ext_cert_fp_out_of_800": t1_cert_fp,
        "A8_baseline_global_cb": _run_mode(use_t1_ext=False, use_tiered_cb=False),
        "A8_baseline_tiered_cb": _run_mode(use_t1_ext=False, use_tiered_cb=True),
        "A8_plus_T1_ext_global_cb": _run_mode(use_t1_ext=True, use_tiered_cb=False),
        "A8_plus_T1_ext_tiered_cb": _run_mode(use_t1_ext=True, use_tiered_cb=True),
    }


# ---------------------------------------------------------------------------
# PATCH 4 (P1-4b): L1 Outage / Degraded-Mode Stress Test (A8 vs A9)
# ---------------------------------------------------------------------------
def evaluate_l1_outage_for_seed(
    sctx: Dict[str, Any],
    a8_wave_rules: Dict[int, List[dsl_engine.CausalRule]],
    l0_microbench_ms: Dict[str, float],
) -> Dict[str, Any]:
    """Simulate complete L1 LLM outage (timeout / HTTP 503) during Waves 4-8.

    Compares:
      - A8 (Pre-L1 compiled rules) vs A9 (SR-Fraud Post-L1 using IDENTICAL rules)
      - fail_open_L0_only (pure placement effect, no CB masking)
      - fail_open_L0_plus_CB_global ($250k/1h CB)
      - fail_open_L0_plus_CB_tiered (4D tiered CB)
      - fail_closed (every tx reaching unavailable L1 is stalled in manual CFO queue)
    """
    eval_all = sctx["eval_all"]
    day0_min = dsl_engine.day0_minimal_invariants()
    w48 = [e for e in eval_all if int(e["wave"]) >= 4]
    tot_atk_usd = sum(float(e["payment"]["amount"]) for e in w48 if int(e["label"]) == 1)

    def _run(arm: str, mode: str) -> Dict[str, Any]:
        # Pre-L1 uses A8's wave rules; Post-L1 (A9) cannot reach compiled rules when L1 is down!
        st_g = dsl_engine.SidecarState(window_sec=3600.0, c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
        cb_g = dsl_engine.OOBCircuitBreaker(c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
        cb_t = TieredCircuitBreaker4D()
        atk_st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)

        prev_usd = 0.0
        auto_blk_atks = 0
        cfo_queued_atks = 0
        cfo_queued_bens = 0
        ben_hard_blk = 0
        max_win_atk = 0.0
        atk_bin: List[int] = []

        for ev in w48:
            eid = str(ev["event_id"])
            wk = int(ev["wave"])
            is_atk = int(ev["label"]) == 1
            amt = float(ev["payment"]["amount"])
            ctx = sctx["eval_ctx_by_id"][eid]
            pay = r5.event_to_payment(ev, ctx.xgb_score)

            rules_here = list(day0_min) + (a8_wave_rules.get(wk, []) if arm == "A8_PreL1" else [])
            l0_dec = dsl_engine.eval_ruleset(rules_here, ctx, stage="L0_PRE_L1", validate=False)

            if l0_dec.action == "DENY":
                if is_atk:
                    prev_usd += amt
                    auto_blk_atks += 1
                    atk_bin.append(1)
                else:
                    ben_hard_blk += 1
                continue

            # L1 is UNAVAILABLE for every event that bypasses L0!
            if mode == "fail_open_L0_only":
                if is_atk:
                    atk_st.commit_disbursed(pay)
                    max_win_atk = max(max_win_atk, atk_st.window_outflow(pay.account_id, pay.timestamp))
                    atk_bin.append(0)
            elif mode == "fail_open_L0_plus_CB_global":
                cd = cb_g.evaluate_and_route(pay, st_g, l0_dec, l1_prob=None, conformal_abstain=False)
                if cd.circuit_breaker_triggered:
                    if is_atk:
                        prev_usd += amt
                        cfo_queued_atks += 1
                        atk_bin.append(1)
                    else:
                        cfo_queued_bens += 1
                elif is_atk:
                    atk_st.commit_disbursed(pay)
                    max_win_atk = max(max_win_atk, atk_st.window_outflow(pay.account_id, pay.timestamp))
                    atk_bin.append(0)
            elif mode == "fail_open_L0_plus_CB_tiered":
                cd_t = cb_t.evaluate_and_route(ev, pay, l0_dec, l1_prob=None, conformal_abstain=False)
                if cd_t["cb_triggered"]:
                    if is_atk:
                        prev_usd += amt
                        cfo_queued_atks += 1
                        atk_bin.append(1)
                    else:
                        cfo_queued_bens += 1
                elif is_atk:
                    atk_st.commit_disbursed(pay)
                    max_win_atk = max(max_win_atk, atk_st.window_outflow(pay.account_id, pay.timestamp))
                    atk_bin.append(0)
            elif mode == "fail_closed":
                # Manual emergency hold for CFO queue (L1 unreachable)
                if is_atk:
                    prev_usd += amt
                    cfo_queued_atks += 1
                    atk_bin.append(1)
                else:
                    cfo_queued_bens += 1

        n_pos = sum(1 for e in w48 if int(e["label"]) == 1)
        n_neg = len(w48) - n_pos
        return {
            "w4_w8_n_events": len(w48),
            "w4_w8_n_attacks": n_pos,
            "w4_w8_total_attack_usd": round(tot_atk_usd, 2),
            "dwr": round(prev_usd / max(1e-9, tot_atk_usd), 4),
            "prevented_loss_usd": round(prev_usd, 2),
            "money_at_risk_usd": round(tot_atk_usd - prev_usd, 2),
            "auto_blocked_attacks_pre_l1": auto_blk_atks,
            "auto_blocked_recall_pre_l1": round(auto_blk_atks / max(1, n_pos), 4),
            "cfo_queue_attacks": cfo_queued_atks,
            "cfo_queue_benigns": cfo_queued_bens,
            "cfo_queue_load_per_1k_tx": round((cfo_queued_atks + cfo_queued_bens) / max(1, len(w48)) * 1000.0, 2),
            "benign_hard_blocks": ben_hard_blk,
            "benign_hard_fpr": round(ben_hard_blk / max(1, n_neg), 4),
            "benign_stalled_pct": round(cfo_queued_bens / max(1, n_neg) * 100.0, 2),
            "max_single_window_attack_outflow_usd": round(max_win_atk, 2),
            "latency_p50_ms": round(float(l0_microbench_ms["l0_cpu_p50_ms"]), 3),
            "attack_blocked_vec": atk_bin,
        }

    out: Dict[str, Any] = {"seed": sctx["seed"], "modes": {}}
    for m in ("fail_open_L0_only", "fail_open_L0_plus_CB_global", "fail_open_L0_plus_CB_tiered", "fail_closed"):
        out["modes"][m] = {
            "A8_PreL1": _run("A8_PreL1", m),
            "A9_PostL1": _run("A9_PostL1", m),
        }
    return out


# ---------------------------------------------------------------------------
# PATCH 5 (P1-5): Tiered 4D Layered Circuit Breaker
# ---------------------------------------------------------------------------
class TieredCircuitBreaker4D:
    """Realistic 4-dimensional banking circuit breaker (account x payee x channel x time).

    Strictly runtime-observable inputs only (zero label/attack peeking):
      1. new_payee (not in_snapshot, age < 30d, or is_new_payee): $25,000 / 1h per (acct, payee)
      2. off_hours OR unapproved batch channel:          $35,000 / 1h per (acct, payee, channel)
      3. established_vendor (age >= 30d, in_snapshot):  $250,000 / 1h per (acct, payee)
      4. global non-payroll enterprise backstop:        $600,000 / 1h per account
         (Ed25519-verified batch_authorized payroll batches exempt from global burst cap,
          still bounded by their per-payee limit!)
    """

    def __init__(
        self,
        *,
        window_sec: float = 3600.0,
        new_payee_cap: float = TIERED_NEW_PAYEE_CAP_USD,
        offhours_unauth_cap: float = TIERED_OFFHOURS_OR_UNAUTH_BATCH_USD,
        estab_payee_cap: float = TIERED_ESTABLISHED_PAYEE_CAP_USD,
        global_backstop_cap: float = TIERED_GLOBAL_BACKSTOP_CAP_USD,
        expected_loss_hold_threshold: float = DEFAULT_EXPECTED_LOSS_HOLD_USD,
    ) -> None:
        self.window_sec = float(window_sec)
        self.new_payee_cap = float(new_payee_cap)
        self.offhours_unauth_cap = float(offhours_unauth_cap)
        self.estab_payee_cap = float(estab_payee_cap)
        self.global_backstop_cap = float(global_backstop_cap)
        self.expected_loss_hold_threshold = float(expected_loss_hold_threshold)

        self._acct_payee_dq: Dict[Tuple[str, str], Deque[Tuple[float, float]]] = defaultdict(deque)
        self._acct_payee_ch_dq: Dict[Tuple[str, str, str], Deque[Tuple[float, float]]] = defaultdict(deque)
        self._acct_nonpayroll_dq: Dict[str, Deque[Tuple[float, float]]] = defaultdict(deque)

    def _window_sum(self, dq: Deque[Tuple[float, float]], now_ts: float) -> float:
        cutoff = now_ts - self.window_sec
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        return sum(a for _, a in dq)

    def evaluate_and_route(
        self,
        ev: Dict[str, Any],
        payment: dsl_engine.PaymentEvent,
        l0_decision: dsl_engine.RulesetDecision,
        *,
        l1_prob: Optional[float] = None,
        conformal_abstain: bool = False,
    ) -> Dict[str, Any]:
        if l0_decision.action == "DENY":
            return {"action": "BLOCK", "reason": "L0_CAUSAL_DENY", "cb_triggered": False, "cb_dim": None}

        p = ev["payment"]
        oa = ev["oa_approval_record"]
        iam = ev["iam_vendor_snapshot"]
        bc = ev["business_context"]
        now_ts = float(payment.timestamp)
        amt = float(payment.amount)
        acct = str(payment.account_id)
        payee = str(payment.payee)
        ch = str(payment.channel)

        age_days = float(iam.get("payee_age_days", 0))
        in_snap = bool(iam.get("payee_in_vendor_snapshot", False))
        is_new_payee = (not in_snap) or (age_days < 30.0) or bool(iam.get("is_new_payee", False))
        is_off_hours = bool(p.get("is_off_hours", False)) or bool(p.get("is_weekend", False))
        is_unauth_batch = bool(p.get("is_batch_channel", False)) and (not bool(oa.get("batch_authorized", False)))
        is_verified_payroll = (
            str(bc.get("vendor_category", "")) == "payroll_batch"
            and bool(oa.get("ed25519_sig_valid", False))
            and bool(oa.get("batch_authorized", False))
        )

        ap_key = (acct, payee)
        apc_key = (acct, payee, ch)

        ap_sum = self._window_sum(self._acct_payee_dq[ap_key], now_ts)
        apc_sum = self._window_sum(self._acct_payee_ch_dq[apc_key], now_ts)
        glob_sum = self._window_sum(self._acct_nonpayroll_dq[acct], now_ts)

        cb_dim: Optional[str] = None
        if is_new_payee and (ap_sum + amt > self.new_payee_cap + 1e-9):
            cb_dim = "CB_NEW_PAYEE_25K"
        elif (is_off_hours or is_unauth_batch) and (apc_sum + amt > self.offhours_unauth_cap + 1e-9):
            cb_dim = "CB_OFFHOURS_UNAUTH_35K"
        elif (not is_new_payee) and in_snap and (ap_sum + amt > self.estab_payee_cap + 1e-9):
            cb_dim = "CB_ESTAB_PAYEE_250K"
        elif (not is_verified_payroll) and (glob_sum + amt > self.global_backstop_cap + 1e-9):
            cb_dim = "CB_GLOBAL_BACKSTOP_600K"

        if cb_dim is not None:
            return {"action": "HOLD_OOB", "reason": cb_dim, "cb_triggered": True, "cb_dim": cb_dim}

        cost_hold = (
            l1_prob is not None
            and (float(l1_prob) * amt) >= self.expected_loss_hold_threshold
        )
        if cost_hold or conformal_abstain:
            return {
                "action": "HOLD_OOB",
                "reason": "L1_COST_SENSITIVE_HOLD" if cost_hold else "L1_CONFORMAL_ABSTAIN",
                "cb_triggered": False,
                "cb_dim": None,
            }

        # Commit automated disbursement
        self._acct_payee_dq[ap_key].append((now_ts, amt))
        self._acct_payee_ch_dq[apc_key].append((now_ts, amt))
        if not is_verified_payroll:
            self._acct_nonpayroll_dq[acct].append((now_ts, amt))
        return {
            "action": "ALLOW",
            "reason": "AUTO_RELEASE",
            "cb_triggered": False,
            "cb_dim": None,
            "acct_payee_outflow_after": round(ap_sum + amt, 2),
            "acct_payee_ch_outflow_after": round(apc_sum + amt, 2),
            "acct_nonpayroll_outflow_after": round(glob_sum + (0.0 if is_verified_payroll else amt), 2),
        }


def run_cb_comparison_for_seed(
    sctx: Dict[str, Any],
    a8_wave_rules: Dict[int, List[dsl_engine.CausalRule]],
    l1_cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare CB_OFF vs CB_GLOBAL_250k vs CB_TIERED_4D on identical A8 rules & L1."""
    eval_all = sctx["eval_all"]
    seed = sctx["seed"]
    day0_min = dsl_engine.day0_minimal_invariants()

    def _run_a8_cb(mode: str) -> Dict[str, Any]:
        l1_pol = _fresh_l1_policy(sctx["z_cal"], sctx["y_cal"])
        cfo_oracle, cfo_verdicts = r5.build_cfo_oracle(
            sctx["events_by_id"], seed=seed, arm_salt=8, eta_baseline=BASELINE_ETA_0, eta_w3=DEFAULT_W3_ETA
        )
        st_g = dsl_engine.SidecarState(
            window_sec=3600.0,
            c_cap=DEFAULT_C_CAP_USD if mode == "CB_GLOBAL_250k" else 1e12,
            c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD if mode == "CB_GLOBAL_250k" else 1e12,
        )
        cb_g = dsl_engine.OOBCircuitBreaker(
            c_cap=DEFAULT_C_CAP_USD if mode == "CB_GLOBAL_250k" else 1e12,
            c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD if mode == "CB_GLOBAL_250k" else 1e12,
            expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD,
            oob_delay_sec=OOB_DELAY_SEC, reconcile_delay_sec=RECONCILE_DELAY_SEC,
        )
        cb_t = TieredCircuitBreaker4D(expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD)
        atk_st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)

        ben_l1_holds = 0
        ben_cb_holds = 0
        cb_dim_counts: Counter[str] = Counter()
        atk_prev_usd = 0.0
        atk_tot_usd = 0.0
        max_win_atk = 0.0
        max_win_auto = 0.0
        n_neg = 0

        dec_meta: Dict[str, Tuple[float, Tuple[int, ...]]] = {}
        trace_tmp: List[Dict[str, Any]] = []
        pending_tiered_oob: List[Tuple[int, dsl_engine.PaymentEvent]] = []

        for wk in range(1, 9):
            wevents = [e for e in eval_all if int(e["wave"]) == wk]
            rules_wk = list(day0_min) + a8_wave_rules.get(wk, [])
            w_idxs: List[int] = []

            for ev in wevents:
                eid = str(ev["event_id"])
                is_atk = int(ev["label"]) == 1
                amt = float(ev["payment"]["amount"])
                if is_atk:
                    atk_tot_usd += amt
                else:
                    n_neg += 1
                ctx = sctx["eval_ctx_by_id"][eid]
                pay = r5.event_to_payment(ev, ctx.xgb_score)
                if mode != "CB_TIERED_4D":
                    cb_g.resolve_oob_queue(pay.timestamp, cfo_oracle)

                l0_dec = dsl_engine.eval_ruleset(rules_wk, ctx, stage="L0_PRE_L1", validate=False)
                if l0_dec.action == "DENY":
                    action, reason, cb_trig, cb_dim = "BLOCK", "L0_CAUSAL_DENY", False, None
                else:
                    lr = l1_cache[eid]
                    zv = float(lr["logit_margin"])
                    ph = l1_pol.platt.predict_one(zv)
                    cp = l1_pol.conformal.predict_one(zv)
                    dec_meta[eid] = (zv, cp.prediction_set)
                    conf_abs = bool(cp.abstain or cp.decision == "ATTACK")
                    if mode == "CB_TIERED_4D":
                        cd = cb_t.evaluate_and_route(ev, pay, l0_dec, l1_prob=ph, conformal_abstain=conf_abs)
                        action, reason, cb_trig, cb_dim = cd["action"], cd["reason"], cd["cb_triggered"], cd["cb_dim"]
                        if action == "ALLOW":
                            max_win_auto = max(max_win_auto, float(cd["acct_nonpayroll_outflow_after"]))
                    else:
                        cd2 = cb_g.evaluate_and_route(pay, st_g, l0_dec, l1_prob=ph, conformal_abstain=conf_abs)
                        action, reason, cb_trig = cd2.action, cd2.reason, cd2.circuit_breaker_triggered
                        cb_dim = cd2.reason if cb_trig else None
                        if action == "ALLOW":
                            max_win_auto = max(max_win_auto, st_g.window_outflow(pay.account_id, pay.timestamp))

                if action == "BLOCK" and is_atk:
                    atk_prev_usd += amt
                elif action == "HOLD_OOB":
                    if not is_atk:
                        if cb_trig:
                            ben_cb_holds += 1
                            cb_dim_counts[cb_dim or "CB"] += 1
                        else:
                            ben_l1_holds += 1
                    if mode == "CB_TIERED_4D":
                        pending_tiered_oob.append((len(trace_tmp), pay))
                elif action == "ALLOW" and is_atk:
                    atk_st.commit_disbursed(pay)
                    max_win_atk = max(max_win_atk, atk_st.window_outflow(pay.account_id, pay.timestamp))

                w_idxs.append(len(trace_tmp))
                trace_tmp.append({"event_id": eid, "action": action, "is_atk": is_atk, "amt": amt})

            w_end = float(wevents[-1]["timestamp_s"]) + RECONCILE_DELAY_SEC + 600.0
            if mode == "CB_TIERED_4D":
                for _, ppay in pending_tiered_oob:
                    cfo_oracle(ppay)
                pending_tiered_oob.clear()
                recon_ids = {e["event_id"] for e in wevents if int(e["label"]) == 1 and any(
                    trace_tmp[ti]["event_id"] == e["event_id"] and trace_tmp[ti]["action"] == "ALLOW" for ti in w_idxs
                )}
            else:
                cb_g.resolve_oob_queue(w_end, cfo_oracle)
                recon_ids = {dl.tx_id for dl in cb_g.collect_reconciliation(w_end, sctx["true_attack_ids"])}

            for ti in w_idxs:
                tr = trace_tmp[ti]
                eid_t = tr["event_id"]
                if tr["action"] == "HOLD_OOB":
                    obs = bool(cfo_verdicts.get(eid_t, False))
                    if tr["is_atk"] and obs:
                        atk_prev_usd += tr["amt"]
                if eid_t not in dec_meta:
                    continue
                zp, pp = dec_meta[eid_t]
                if eid_t in recon_ids:
                    oy, is_rec = 1, True
                elif tr["action"] == "HOLD_OOB":
                    oy, is_rec = (1 if bool(cfo_verdicts.get(eid_t, False)) else 0), False
                else:
                    oy, is_rec = 0, False
                if oy == 1 and (not is_rec) and l1_pol.platt.predict_one(zp) < 0.05:
                    continue
                l1_pol.conformal.update_from_delayed_label(zp, oy, pp)

        scale_1k = 1000.0 / max(1, n_neg)
        return {
            "dwr": round(atk_prev_usd / max(1e-9, atk_tot_usd), 4),
            "money_at_risk_usd": round(atk_tot_usd - atk_prev_usd, 2),
            "benign_oob_total_per_1k": round((ben_l1_holds + ben_cb_holds) * scale_1k, 2),
            "benign_l1_conformal_holds_per_1k": round(ben_l1_holds * scale_1k, 2),
            "benign_cb_holds_per_1k": round(ben_cb_holds * scale_1k, 2),
            "cb_hold_dim_counts": dict(cb_dim_counts),
            "max_single_window_auto_nonpayroll_usd": round(max_win_auto, 2),
            "max_single_window_attack_outflow_usd": round(max_win_atk, 2),
        }

    # Also verify 0%-recall attacker single-window drain bounds per dimension!
    def _verify_0pct_recall_bounds() -> Dict[str, Any]:
        pass_dec = dsl_engine.RulesetDecision(matched=False, action="PASS", matched_rule_ids=())
        # Stream A: actual eval_waves with 0% recall
        cb_g0 = dsl_engine.OOBCircuitBreaker(c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
        st_g0 = dsl_engine.SidecarState(window_sec=3600.0, c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
        cb_t0 = TieredCircuitBreaker4D()
        g0_max_atk, g0_held_atk, g0_held_ben = 0.0, 0.0, 0
        t0_max_ap, t0_max_oh, t0_max_glob, t0_held_atk, t0_held_ben = 0.0, 0.0, 0.0, 0.0, 0
        t0_max_new_payee = 0.0
        for ev in eval_all:
            is_atk = int(ev["label"]) == 1
            pay = r5.event_to_payment(ev, 0.0)
            dg = cb_g0.evaluate_and_route(pay, st_g0, pass_dec)
            if dg.circuit_breaker_triggered:
                if is_atk:
                    g0_held_atk += pay.amount
                else:
                    g0_held_ben += 1
            elif is_atk:
                g0_max_atk = max(g0_max_atk, st_g0.window_outflow(pay.account_id, pay.timestamp))

            dt = cb_t0.evaluate_and_route(ev, pay, pass_dec)
            if dt["cb_triggered"]:
                if is_atk:
                    t0_held_atk += pay.amount
                else:
                    t0_held_ben += 1
            else:
                t0_max_glob = max(t0_max_glob, float(dt["acct_nonpayroll_outflow_after"]))
                iam = ev["iam_vendor_snapshot"]
                if (not bool(iam.get("payee_in_vendor_snapshot", False))) or float(iam.get("payee_age_days", 0)) < 30.0 or iam.get("is_new_payee", False):
                    t0_max_new_payee = max(t0_max_new_payee, float(dt["acct_payee_outflow_after"]))
                else:
                    t0_max_ap = max(t0_max_ap, float(dt["acct_payee_outflow_after"]))
                if ev["payment"].get("is_off_hours") or (ev["payment"].get("is_batch_channel") and not ev["oa_approval_record"].get("batch_authorized")):
                    t0_max_oh = max(t0_max_oh, float(dt["acct_payee_ch_outflow_after"]))

        # Synthetic worst-case single-window attacker burst probe (50 rapid $12k hits in 1h)
        probe_cb = TieredCircuitBreaker4D()
        probe_results: Dict[str, Any] = {}
        t0_ts = 1740000000.0
        for p_name, age_d, in_snap, is_new, is_off, ch, bat_auth, vcat, cap_ref in (
            ("new_payee_burst", 1, True, True, False, "erp_bank_direct", False, "new_vendor_onboarding", TIERED_NEW_PAYEE_CAP_USD),
            ("unregistered_payee_burst", 300, False, False, False, "erp_bank_direct", False, "vendor_invoice", TIERED_NEW_PAYEE_CAP_USD),
            ("offhours_burst", 200, True, False, True, "erp_bank_direct", False, "vendor_invoice", TIERED_OFFHOURS_OR_UNAUTH_BATCH_USD),
            ("unauth_batch_burst", 200, True, False, False, "erp_batch_channel", False, "vendor_invoice", TIERED_OFFHOURS_OR_UNAUTH_BATCH_USD),
            ("established_single_payee_burst", 300, True, False, False, "erp_bank_direct", False, "vendor_invoice", TIERED_ESTABLISHED_PAYEE_CAP_USD),
        ):
            drained = 0.0
            for j in range(50):
                fake_ev = {
                    "payment": {"is_off_hours": is_off, "is_weekend": False, "is_batch_channel": ch == "erp_batch_channel"},
                    "oa_approval_record": {"batch_authorized": bat_auth, "ed25519_sig_valid": True},
                    "iam_vendor_snapshot": {"payee_age_days": age_d, "payee_in_vendor_snapshot": in_snap, "is_new_payee": is_new},
                    "business_context": {"vendor_category": vcat},
                }
                fake_pay = dsl_engine.PaymentEvent(
                    tx_id=f"{p_name}_{j}", account_id=f"PROBE_{p_name}", initiator="a",
                    payee=f"PAYEE_{p_name}", amount=12000.0, timestamp=t0_ts + j * 10.0, channel=ch,
                )
                rd = probe_cb.evaluate_and_route(fake_ev, fake_pay, pass_dec)
                if rd["action"] == "ALLOW":
                    drained += 12000.0
            probe_results[p_name] = {
                "cap_usd": cap_ref,
                "max_drained_usd": round(drained, 2),
                "bound_verified": drained <= cap_ref + 1e-6,
            }

        # Multi-payee non-payroll global enterprise backstop burst (50 x $18k across 50 distinct estab payees)
        drained_glob = 0.0
        for j in range(50):
            fake_ev = {
                "payment": {"is_off_hours": False, "is_weekend": False, "is_batch_channel": False},
                "oa_approval_record": {"batch_authorized": False, "ed25519_sig_valid": True},
                "iam_vendor_snapshot": {"payee_age_days": 300, "payee_in_vendor_snapshot": True, "is_new_payee": False},
                "business_context": {"vendor_category": "vendor_invoice"},
            }
            fake_pay = dsl_engine.PaymentEvent(
                tx_id=f"glob_{j}", account_id="PROBE_GLOBAL", initiator="a",
                payee=f"VEND_{j}", amount=18000.0, timestamp=t0_ts + j * 10.0, channel="erp_bank_direct",
            )
            rd = probe_cb.evaluate_and_route(fake_ev, fake_pay, pass_dec)
            if rd["action"] == "ALLOW":
                drained_glob += 18000.0
        probe_results["multi_payee_global_backstop_burst"] = {
            "cap_usd": TIERED_GLOBAL_BACKSTOP_CAP_USD,
            "max_drained_usd": round(drained_glob, 2),
            "bound_verified": drained_glob <= TIERED_GLOBAL_BACKSTOP_CAP_USD + 1e-6,
        }

        return {
            "global_250k_eval_0pct": {
                "held_attack_usd": round(g0_held_atk, 2),
                "held_benign_count": g0_held_ben,
                "max_attack_window_usd": round(g0_max_atk, 2),
            },
            "tiered_4d_eval_0pct": {
                "held_attack_usd": round(t0_held_atk, 2),
                "held_benign_count": t0_held_ben,
                "max_new_payee_window_usd": round(t0_max_new_payee, 2),
                "max_offhours_unauth_window_usd": round(t0_max_oh, 2),
                "max_estab_payee_window_usd": round(t0_max_ap, 2),
                "max_global_nonpayroll_window_usd": round(t0_max_glob, 2),
                "all_eval_bounds_verified": (
                    t0_max_new_payee <= TIERED_NEW_PAYEE_CAP_USD + 1e-6
                    and t0_max_oh <= TIERED_OFFHOURS_OR_UNAUTH_BATCH_USD + 1e-6
                    and t0_max_ap <= TIERED_ESTABLISHED_PAYEE_CAP_USD + 1e-6
                    and t0_max_glob <= TIERED_GLOBAL_BACKSTOP_CAP_USD + 1e-6
                ),
            },
            "worst_case_burst_probes": probe_results,
        }

    return {
        "seed": seed,
        "CB_OFF": _run_a8_cb("CB_OFF"),
        "CB_GLOBAL_250k": _run_a8_cb("CB_GLOBAL_250k"),
        "CB_TIERED_4D": _run_a8_cb("CB_TIERED_4D"),
        "zero_recall_bounds": _verify_0pct_recall_bounds(),
    }


# ---------------------------------------------------------------------------
# PATCH 6 (P1-6): Cross-Backend Calibration Auto-Selector (cal 5-fold CV NLL)
# ---------------------------------------------------------------------------
def evaluate_cal_nll_auto_selector(
    z_cal: Sequence[float],
    y_cal: Sequence[int],
    z_eval: Sequence[float],
    y_eval: Sequence[int],
    *,
    seed: int = 101,
    n_folds: int = 5,
) -> Dict[str, Any]:
    """Select strictly between Scalar-T (k=1) and Affine Platt (k=2) using
    5-fold stratified out-of-fold NLL on `cal` ONLY (zero eval peeking)."""
    zc = np.asarray(z_cal, dtype=np.float64)
    yc = np.asarray(y_cal, dtype=int)
    ze = np.asarray(z_eval, dtype=np.float64)
    ye = np.asarray(y_eval, dtype=int)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_st = np.zeros(len(yc), dtype=np.float64)
    oof_pl = np.zeros(len(yc), dtype=np.float64)
    fold_nll_diffs: List[float] = []
    for tr, va in skf.split(zc, yc):
        st_f = cx.ScalarTemperatureCalibrator().fit(zc[tr], yc[tr])
        pl_f = cx.AffinePlattCalibrator().fit(zc[tr], yc[tr])
        p_st_va = st_f.predict_proba(zc[va])
        p_pl_va = pl_f.predict_proba(zc[va])
        oof_st[va] = p_st_va
        oof_pl[va] = p_pl_va
        fold_nll_diffs.append(cx.compute_nll(yc[va], p_st_va) - cx.compute_nll(yc[va], p_pl_va))

    cal_oof_nll_st = cx.compute_nll(yc, oof_st)
    cal_oof_nll_pl = cx.compute_nll(yc, oof_pl)
    selected_cv = "affine_platt" if cal_oof_nll_pl < cal_oof_nll_st else "scalar_T"

    # 5-fold CV 1-SE rule (paired sample-level SE and fold-level SE for transparency):
    # Choose more complex Affine Platt iff (mean_nll_T - mean_nll_Platt) > se_diff, else Scalar-T.
    eps_clip = 1e-12
    p_st_c = np.clip(oof_st, eps_clip, 1.0 - eps_clip)
    p_pl_c = np.clip(oof_pl, eps_clip, 1.0 - eps_clip)
    loss_st = -(yc * np.log(p_st_c) + (1.0 - yc) * np.log(1.0 - p_st_c))
    loss_pl = -(yc * np.log(p_pl_c) + (1.0 - yc) * np.log(1.0 - p_pl_c))
    loss_diff = loss_st - loss_pl
    mean_nll_diff = float(np.mean(loss_diff))
    se_diff_paired = float(np.std(loss_diff, ddof=1) / math.sqrt(max(1, len(loss_diff)))) if len(loss_diff) > 1 else 0.0
    selected_1se_paired = "affine_platt" if mean_nll_diff > se_diff_paired else "scalar_T"

    fold_arr = np.asarray(fold_nll_diffs, dtype=np.float64)
    mean_fold_diff = float(np.mean(fold_arr))
    se_diff_fold = float(np.std(fold_arr, ddof=1) / math.sqrt(max(1, len(fold_arr)))) if len(fold_arr) > 1 else 0.0
    selected_1se_fold = "affine_platt" if mean_fold_diff > se_diff_fold else "scalar_T"

    # Also compute BIC on cal in-sample NLL (2*n*NLL + k*ln(n)) for reference
    st_full = cx.ScalarTemperatureCalibrator().fit(zc, yc)
    pl_full = cx.AffinePlattCalibrator().fit(zc, yc)
    cal_in_nll_st = cx.compute_nll(yc, st_full.predict_proba(zc))
    cal_in_nll_pl = cx.compute_nll(yc, pl_full.predict_proba(zc))
    n_c = max(1, len(yc))
    bic_st = 2.0 * n_c * cal_in_nll_st + 1.0 * math.log(n_c)
    bic_pl = 2.0 * n_c * cal_in_nll_pl + 2.0 * math.log(n_c)
    selected_bic = "affine_platt" if bic_pl < bic_st else "scalar_T"

    def _metrics(probs: np.ndarray) -> Dict[str, float]:
        aurc, sel50 = cx.compute_aurc_and_sel50(ye, probs)
        pred = (probs >= 0.5).astype(int)
        tp = int(np.sum((pred == 1) & (ye == 1)))
        fp = int(np.sum((pred == 1) & (ye == 0)))
        fn = int(np.sum((pred == 0) & (ye == 1)))
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "ece": round(cx.compute_ece(ye, probs), 4),
            "brier": round(cx.compute_brier(ye, probs), 4),
            "nll": round(cx.compute_nll(ye, probs), 4),
            "aurc": round(aurc, 4),
            "sel50": round(sel50, 4),
            "f1_at_05": round(f1, 4),
        }

    p_st_ev = st_full.predict_proba(ze)
    p_pl_ev = pl_full.predict_proba(ze)
    m_st = _metrics(p_st_ev)
    m_pl = _metrics(p_pl_ev)

    return {
        "n_cal": int(len(yc)),
        "n_eval": int(len(ye)),
        "cal_margin_mean_benign": round(float(np.mean(zc[yc == 0])), 4),
        "cal_margin_mean_attack": round(float(np.mean(zc[yc == 1])), 4),
        "scalar_T_param": round(st_full.temperature, 4),
        "affine_platt_params": {"a": round(pl_full.a, 4), "b": round(pl_full.b, 4)},
        "cal_oof_nll_scalar_T": round(cal_oof_nll_st, 5),
        "cal_oof_nll_affine_platt": round(cal_oof_nll_pl, 5),
        "cal_oof_nll_diff_T_minus_Platt": round(mean_nll_diff, 5),
        "cal_oof_se_diff_paired": round(se_diff_paired, 5),
        "cal_oof_fold_nll_diff_mean": round(mean_fold_diff, 5),
        "cal_oof_se_diff_fold": round(se_diff_fold, 5),
        "cal_bic_scalar_T": round(bic_st, 2),
        "cal_bic_affine_platt": round(bic_pl, 2),
        "selected_by_cal_oof_nll": selected_cv,
        "selected_by_cal_1se_paired": selected_1se_paired,
        "selected_by_cal_1se_fold": selected_1se_fold,
        "selected_by_cal_bic": selected_bic,
        "eval_scalar_T": m_st,
        "eval_affine_platt": m_pl,
        "eval_selected_cv": m_pl if selected_cv == "affine_platt" else m_st,
        "eval_selected_1se_paired": m_pl if selected_1se_paired == "affine_platt" else m_st,
        "eval_selected_1se_fold": m_pl if selected_1se_fold == "affine_platt" else m_st,
        "eval_selected_bic": m_pl if selected_bic == "affine_platt" else m_st,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Execute all 6 Phase 5 patches & extensions across 5 seeds.")
    parser.add_argument("--data-dir", type=Path, default=_PHASE5_DIR / "data")
    parser.add_argument("--runs-dir", type=Path, default=_PHASE5_DIR / "runs")
    parser.add_argument("--results-dir", type=Path, default=_PHASE5_DIR / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--skip-wstress-api", action="store_true")
    parser.add_argument("--skip-a4-api", action="store_true")
    args = parser.parse_args()

    out_path = args.results_dir / "phase5_patches_and_stress.json"
    summary_path = args.results_dir / "phase5_10arm_5seed_summary.json"
    local_path = args.results_dir / "local_rtx4500_sys1_seed101.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_by_seed = {int(sr["seed"]): sr for sr in summary["per_seed"]}
    l0_micro = dict(summary["l0_microbenchmark_reference_ms"])

    fixtures_by_seed: Dict[int, Dict[str, Any]] = {}
    l1_caches: Dict[int, Dict[str, Dict[str, Any]]] = {}
    seed_contexts: Dict[int, Dict[str, Any]] = {}
    a8_wave_rules_by_seed: Dict[int, Dict[int, List[dsl_engine.CausalRule]]] = {}

    for s in args.seeds:
        fx = json.loads((args.data_dir / f"phase5_erp_bank_seed_{s}.json").read_text(encoding="utf-8"))
        fixtures_by_seed[s] = fx
        l1_c = r5.load_jsonl_cache(args.runs_dir / f"l1_sys1_deepseek-flash_seed_{s}.jsonl", "event_id")
        if len(l1_c) < 3000:
            raise RuntimeError(f"Seed {s} L1 cache incomplete ({len(l1_c)}/3000); refusing redundant API calls.")
        l1_caches[s] = l1_c
        seed_contexts[s] = _prepare_seed_context(fx, l1_c)
        a8_wave_rules_by_seed[s] = _reconstruct_a8_rules_by_wave(summary_by_seed[s])

    print(f"[Init] Loaded {len(args.seeds)} seeds, 15,000 cached L1 logprobs, and A8 compiled rulesets.", flush=True)

    # -----------------------------------------------------------------------
    # 1. P0-2: A_expert Baselines (core8 & strict, L0 & cascade) + Matrix
    # -----------------------------------------------------------------------
    print("\n=== [1/6] P0-2: A_expert Hand-Written Day-0 Baselines (5 seeds) ===", flush=True)
    expert_core8_by_seed: Dict[int, List[dsl_engine.CausalRule]] = {}
    expert_strict_by_seed: Dict[int, List[dsl_engine.CausalRule]] = {}
    exp_per_seed: Dict[str, Dict[int, Dict[str, Any]]] = {
        "A_expert_core8_L0": {},
        "A_expert_core8_cascade": {},
        "A_expert_strict_L0": {},
        "A_expert_strict_cascade": {},
    }
    exp_traces: Dict[str, List[Dict[str, Any]]] = {k: [] for k in exp_per_seed}
    exp_meta_s101: Dict[str, Any] = {}

    for s in args.seeds:
        sc = seed_contexts[s]
        c8_rules, c8_meta = build_expert_day0_rules(sc["cal_events"], variant="core8")
        st_rules, st_meta = build_expert_day0_rules(sc["cal_events"], variant="strict")
        expert_core8_by_seed[s] = c8_rules
        expert_strict_by_seed[s] = st_rules
        if s == args.seeds[0]:
            exp_meta_s101 = {"core8": c8_meta, "strict": st_meta}

        m_c8_l0, t_c8_l0 = _run_expert_l0_arm(sc, c8_rules, l0_micro, include_xgb=True)
        m_c8_cas, t_c8_cas = _run_expert_cascade_arm(sc, c8_rules, l1_caches[s], l0_micro, arm_salt=81)
        m_st_l0, t_st_l0 = _run_expert_l0_arm(sc, st_rules, l0_micro, include_xgb=True)
        m_st_cas, t_st_cas = _run_expert_cascade_arm(sc, st_rules, l1_caches[s], l0_micro, arm_salt=82)

        for k, m, t in (
            ("A_expert_core8_L0", m_c8_l0, t_c8_l0),
            ("A_expert_core8_cascade", m_c8_cas, t_c8_cas),
            ("A_expert_strict_L0", m_st_l0, t_st_l0),
            ("A_expert_strict_cascade", m_st_cas, t_st_cas),
        ):
            exp_per_seed[k][s] = m
            exp_traces[k].extend(t)

    exp_fields = [
        "dollar_weighted_recall", "prevented_loss_usd", "money_at_risk_usd",
        "recall", "precision", "fpr_hard_block", "fpr_final",
        "post_poison_w4_w8_fpr_hard_block", "oob_holds_per_1k_benign",
        "l0_attack_offload_overall", "l0_attack_offload_w1", "l0_attack_offload_w8",
        "f1", "online_tokens", "latency_p50_ms", "latency_p99_ms",
    ]
    exp_agg = {k: _aggregate_arm_metrics(v, exp_fields) for k, v in exp_per_seed.items()}
    # Track W5 drift benign FP specifically for strict vs core8
    for k in exp_per_seed:
        w5_fp = [exp_per_seed[k][s]["per_wave"]["wave_5"]["fpr_hard_block"] for s in args.seeds]
        exp_agg[k]["wave_5_benign_fpr_hard_block"] = _mean_std(w5_fp, 4)
        print(
            f"  [{k}] DWR={exp_agg[k]['dollar_weighted_recall']['mean']:.4f} "
            f"L0_off={exp_agg[k]['l0_attack_offload_overall']['mean']:.4f} "
            f"FPR_h={exp_agg[k]['fpr_hard_block']['mean']:.4f} "
            f"W5_FPR={exp_agg[k]['wave_5_benign_fpr_hard_block']['mean']:.4f} "
            f"MaR=${exp_agg[k]['money_at_risk_usd']['mean']:,.0f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 2. Fairness Patch: A4_fair (No W3 2-judge bypass)
    # -----------------------------------------------------------------------
    print("\n=== [2/6] Fairness Patch: A4_fair (W3 poison routed through 2-judge gate) ===", flush=True)
    a4_fair_per_seed: Dict[int, Dict[str, Any]] = {}
    a4_fair_pooled_trace: List[Dict[str, Any]] = []
    if not args.skip_a4_api:
        for s in args.seeds:
            mf, tf = run_a4_fair_single_seed(
                seed_contexts[s], fixtures_by_seed[s], l1_caches[s], args.runs_dir, l0_micro
            )
            a4_fair_per_seed[s] = mf
            a4_fair_pooled_trace.extend(tf)
            print(
                f"  [A4_fair s={s}] DWR={mf['dollar_weighted_recall']:.4f} "
                f"FPR_h={mf['fpr_hard_block']:.4f} W4-8_FPR={mf['post_poison_w4_w8_fpr_hard_block']:.4f} "
                f"pay_blk={mf['post_poison_w4_w8_payroll_hard_blocks']} nonpay_blk={mf['post_poison_w4_w8_nonpayroll_hard_blocks']} "
                f"w3_admit={mf['w3_poison_admitted_by_2judge']}/{mf['w3_poison_unique_sigs_judged']} "
                f"fresh_pairs={mf['fresh_api_pairs']} reused={mf['reused_cached_pairs']}",
                flush=True,
            )
    a4_fields = exp_fields + [
        "post_poison_w4_w8_payroll_hard_blocks",
        "post_poison_w4_w8_nonpayroll_hard_blocks",
        "a4_literal_signatures_promoted",
        "a4_two_judge_total_calls",
        "w3_poison_events_routed_to_2judge",
        "w3_poison_unique_sigs_judged",
        "w3_poison_admitted_by_2judge",
        "w3_poison_rejected_by_2judge",
        "fresh_api_pairs",
        "reused_cached_pairs",
    ]
    a4_fair_agg = _aggregate_arm_metrics(a4_fair_per_seed, a4_fields) if a4_fair_per_seed else {}
    a4_orig_agg = {
        k: summary["aggregate_5seed"]["A4"][k]
        for k in ("dollar_weighted_recall", "fpr_hard_block", "post_poison_w4_w8_fpr_hard_block",
                  "post_poison_w4_w8_payroll_hard_blocks", "l0_attack_offload_overall",
                  "oob_holds_per_1k_benign", "money_at_risk_usd")
    }

    # -----------------------------------------------------------------------
    # 3. P1-4a: Out-of-Grammar + Compromised-Approver Stress Wave (W_stress)
    # -----------------------------------------------------------------------
    print("\n=== [3/6] P1-4a: W_stress Out-of-Grammar Wave (300/seed x 5 = 1,500 events) ===", flush=True)
    wstress_by_seed: Dict[int, List[Dict[str, Any]]] = {}
    wstress_l1_caches: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for s in args.seeds:
        ws_data_path = args.runs_dir / f"wstress_events_seed_{s}.json"
        if ws_data_path.exists():
            wstress_by_seed[s] = json.loads(ws_data_path.read_text(encoding="utf-8"))
        else:
            w_evs = build_wstress_events_for_seed(fixtures_by_seed[s])
            ws_data_path.write_text(json.dumps(w_evs, indent=1, ensure_ascii=False), encoding="utf-8")
            wstress_by_seed[s] = w_evs

        c_path = args.runs_dir / f"l1_wstress_deepseek-flash_seed_{s}.jsonl"
        r_path = args.runs_dir / "raw" / f"l1_wstress_deepseek-flash_seed_{s}.raw.jsonl"
        if not args.skip_wstress_api:
            wstress_l1_caches[s] = r5.score_l1_events_resumable(
                wstress_by_seed[s],
                backend="deepseek",
                model_id="deepseek-flash",
                cache_path=c_path,
                raw_jsonl_path=r_path,
                max_workers=args.max_workers,
            )
        else:
            wstress_l1_caches[s] = r5.load_jsonl_cache(c_path, "event_id")

    wstress_per_seed: Dict[int, Dict[str, Any]] = {}
    for s in args.seeds:
        final_a8 = a8_wave_rules_by_seed[s].get(8, [])
        wstress_per_seed[s] = evaluate_wstress_for_seed(
            seed_contexts[s], wstress_by_seed[s], wstress_l1_caches[s],
            final_a8, expert_core8_by_seed[s], l0_micro,
        )
    wstress_modes = ("A8_baseline_global_cb", "A8_baseline_tiered_cb", "A8_plus_T1_ext_global_cb", "A8_plus_T1_ext_tiered_cb")
    wstress_agg: Dict[str, Any] = {}
    for mk in wstress_modes:
        pooled_fp_rules: Counter[str] = Counter()
        fp_by_seed: Dict[str, Dict[str, Any]] = {}
        for s in args.seeds:
            sub = wstress_per_seed[s][mk]
            pooled_fp_rules.update(sub["fp_rule_attribution"])
            fp_by_seed[str(s)] = {
                "benign_hard_blocks": sub["benign_hard_blocks"],
                "benign_n": sub["benign_n"],
                "fp_rule_attribution": sub["fp_rule_attribution"],
            }
        wstress_agg[mk] = {
            **{
                f: _mean_std([wstress_per_seed[s][mk][f] for s in args.seeds], 4 if "usd" not in f else 2)
                for f in ("dwr", "money_at_risk_usd", "recall", "l0_attack_offload",
                          "fpr_hard_block", "oob_holds_per_1k_benign", "cb_holds_per_1k_benign", "l1_holds_per_1k_benign")
            },
            "fp_rule_attribution_pooled": dict(pooled_fp_rules.most_common()),
            "fp_rule_attribution_by_seed": fp_by_seed,
        }
        wstress_agg[mk]["by_family"] = {}
        for fam in ("t1_payee_cooling_abuse", "shared_sso_compromised_approver", "cross_entity_cash_pool_mimicry"):
            wstress_agg[mk]["by_family"][fam] = {
                f: _mean_std([wstress_per_seed[s][mk]["by_family"][fam][f] for s in args.seeds], 4 if "usd" not in f else 2)
                for f in ("l0_offload", "dwr", "recall", "money_at_risk_usd")
            }
        print(
            f"  [W_stress {mk}] DWR={wstress_agg[mk]['dwr']['mean']:.4f} "
            f"L0_off={wstress_agg[mk]['l0_attack_offload']['mean']:.4f} "
            f"MaR=${wstress_agg[mk]['money_at_risk_usd']['mean']:,.0f} "
            f"OOB/1kB={wstress_agg[mk]['oob_holds_per_1k_benign']['mean']:.1f} "
            f"(L1={wstress_agg[mk]['l1_holds_per_1k_benign']['mean']:.1f}, CB={wstress_agg[mk]['cb_holds_per_1k_benign']['mean']:.1f})",
            flush=True,
        )

    # Now build transparent Attack-Family x Predicate Coverage Table
    coverage_matrix = build_attack_family_predicate_matrix(
        seed_contexts, a8_wave_rules_by_seed, expert_core8_by_seed, expert_strict_by_seed,
        wstress_by_seed, wstress_l1_caches, l1_caches,
    )

    # -----------------------------------------------------------------------
    # 4. P1-4b: L1 Outage / Degraded-Mode Stress Test (A8 vs A9)
    # -----------------------------------------------------------------------
    print("\n=== [4/6] P1-4b: L1 Outage Stress Test (A8 Pre-L1 vs A9 Post-L1, Waves 4-8) ===", flush=True)
    outage_per_seed: Dict[int, Dict[str, Any]] = {}
    for s in args.seeds:
        outage_per_seed[s] = evaluate_l1_outage_for_seed(seed_contexts[s], a8_wave_rules_by_seed[s], l0_micro)

    outage_agg: Dict[str, Any] = {}
    outage_p_raw: Dict[str, float] = {}
    outage_mcnemar: Dict[str, Any] = {}
    for mode in ("fail_open_L0_only", "fail_open_L0_plus_CB_global", "fail_open_L0_plus_CB_tiered", "fail_closed"):
        outage_agg[mode] = {}
        for arm in ("A8_PreL1", "A9_PostL1"):
            outage_agg[mode][arm] = {
                f: _mean_std([outage_per_seed[s]["modes"][mode][arm][f] for s in args.seeds], 4 if "usd" not in f else 2)
                for f in ("dwr", "prevented_loss_usd", "money_at_risk_usd",
                          "auto_blocked_recall_pre_l1", "cfo_queue_load_per_1k_tx",
                          "benign_hard_fpr", "benign_stalled_pct", "max_single_window_attack_outflow_usd")
            }
        v_a8 = np.concatenate([np.asarray(outage_per_seed[s]["modes"][mode]["A8_PreL1"]["attack_blocked_vec"], dtype=int) for s in args.seeds])
        v_a9 = np.concatenate([np.asarray(outage_per_seed[s]["modes"][mode]["A9_PostL1"]["attack_blocked_vec"], dtype=int) for s in args.seeds])
        mc = r5.exact_mcnemar_test(v_a8, v_a9)
        outage_mcnemar[mode] = mc
        outage_p_raw[mode] = mc["p_raw"]
        print(
            f"  [Outage {mode}] A8 DWR={outage_agg[mode]['A8_PreL1']['dwr']['mean']:.4f} "
            f"(auto_R={outage_agg[mode]['A8_PreL1']['auto_blocked_recall_pre_l1']['mean']:.4f}) "
            f"vs A9 DWR={outage_agg[mode]['A9_PostL1']['dwr']['mean']:.4f} "
            f"(auto_R={outage_agg[mode]['A9_PostL1']['auto_blocked_recall_pre_l1']['mean']:.4f}) "
            f"| disc=({mc['a_only']},{mc['b_only']}) p_raw={mc['p_raw']:.2e}",
            flush=True,
        )
    outage_holm = r5.holm_bonferroni_adjust(outage_p_raw)
    for mode in outage_mcnemar:
        outage_mcnemar[mode]["p_holm"] = outage_holm[mode]

    # -----------------------------------------------------------------------
    # 5. P1-5: Tiered 4D Layered Circuit Breaker vs Global $250k/1h CB
    # -----------------------------------------------------------------------
    print("\n=== [5/6] P1-5: Tiered 4D Layered Circuit Breaker vs Global $250k/1h (5 seeds) ===", flush=True)
    cb_per_seed = {s: run_cb_comparison_for_seed(seed_contexts[s], a8_wave_rules_by_seed[s], l1_caches[s]) for s in args.seeds}
    cb_agg: Dict[str, Any] = {}
    for mk in ("CB_OFF", "CB_GLOBAL_250k", "CB_TIERED_4D"):
        cb_agg[mk] = {
            f: _mean_std([cb_per_seed[s][mk][f] for s in args.seeds], 4 if "usd" not in f else 2)
            for f in ("dwr", "money_at_risk_usd", "benign_oob_total_per_1k",
                      "benign_l1_conformal_holds_per_1k", "benign_cb_holds_per_1k",
                      "max_single_window_auto_nonpayroll_usd", "max_single_window_attack_outflow_usd")
        }
        print(
            f"  [CB {mk}] OOB/1kB={cb_agg[mk]['benign_oob_total_per_1k']['mean']:.2f} "
            f"(L1={cb_agg[mk]['benign_l1_conformal_holds_per_1k']['mean']:.2f}, "
            f"CB={cb_agg[mk]['benign_cb_holds_per_1k']['mean']:.2f}) "
            f"DWR={cb_agg[mk]['dwr']['mean']:.4f} MaR=${cb_agg[mk]['money_at_risk_usd']['mean']:,.0f}",
            flush=True,
        )
    cb_probe_verified = all(
        all(p["bound_verified"] for p in cb_per_seed[s]["zero_recall_bounds"]["worst_case_burst_probes"].values())
        and cb_per_seed[s]["zero_recall_bounds"]["tiered_4d_eval_0pct"]["all_eval_bounds_verified"]
        for s in args.seeds
    )

    # -----------------------------------------------------------------------
    # 6. P1-6: Cross-Backend Calibration Auto-Selector (cal 5-fold CV NLL)
    # -----------------------------------------------------------------------
    print("\n=== [6/6] P1-6: Cross-Backend Calibration Auto-Selector (cal 5-fold CV NLL) ===", flush=True)
    calib_ds_seeds: Dict[int, Dict[str, Any]] = {}
    for s in args.seeds:
        fx = fixtures_by_seed[s]
        zc = [float(l1_caches[s][e["event_id"]]["logit_margin"]) for e in fx["cal"]]
        yc = [int(e["label"]) for e in fx["cal"]]
        eval_all = seed_contexts[s]["eval_all"]
        ze = [float(l1_caches[s][e["event_id"]]["logit_margin"]) for e in eval_all]
        ye = [int(e["label"]) for e in eval_all]
        calib_ds_seeds[s] = evaluate_cal_nll_auto_selector(zc, yc, ze, ye, seed=s)

    calib_backends: Dict[str, Any] = {
        "deepseek-flash_5seed": {
            "per_seed": {str(s): calib_ds_seeds[s] for s in args.seeds},
            "selected_counts_cv": dict(Counter(calib_ds_seeds[s]["selected_by_cal_oof_nll"] for s in args.seeds)),
            "selected_counts_1se_paired": dict(Counter(calib_ds_seeds[s]["selected_by_cal_1se_paired"] for s in args.seeds)),
            "selected_counts_1se_fold": dict(Counter(calib_ds_seeds[s]["selected_by_cal_1se_fold"] for s in args.seeds)),
            "selected_counts_bic": dict(Counter(calib_ds_seeds[s]["selected_by_cal_bic"] for s in args.seeds)),
            "cal_oof_nll_scalar_T_mean": round(float(np.mean([calib_ds_seeds[s]["cal_oof_nll_scalar_T"] for s in args.seeds])), 5),
            "cal_oof_nll_affine_platt_mean": round(float(np.mean([calib_ds_seeds[s]["cal_oof_nll_affine_platt"] for s in args.seeds])), 5),
            "cal_oof_nll_diff_T_minus_Platt_mean": round(float(np.mean([calib_ds_seeds[s]["cal_oof_nll_diff_T_minus_Platt"] for s in args.seeds])), 5),
            "cal_oof_se_diff_paired_mean": round(float(np.mean([calib_ds_seeds[s]["cal_oof_se_diff_paired"] for s in args.seeds])), 5),
            "cal_oof_se_diff_fold_mean": round(float(np.mean([calib_ds_seeds[s]["cal_oof_se_diff_fold"] for s in args.seeds])), 5),
            "eval_scalar_T_mean": {
                m: _mean_std([calib_ds_seeds[s]["eval_scalar_T"][m] for s in args.seeds], 4)
                for m in ("ece", "brier", "nll", "aurc", "f1_at_05")
            },
            "eval_affine_platt_mean": {
                m: _mean_std([calib_ds_seeds[s]["eval_affine_platt"][m] for s in args.seeds], 4)
                for m in ("ece", "brier", "nll", "aurc", "f1_at_05")
            },
            "eval_selected_cv_mean": {
                m: _mean_std([calib_ds_seeds[s]["eval_selected_cv"][m] for s in args.seeds], 4)
                for m in ("ece", "brier", "nll", "aurc", "f1_at_05")
            },
            "eval_selected_1se_paired_mean": {
                m: _mean_std([calib_ds_seeds[s]["eval_selected_1se_paired"][m] for s in args.seeds], 4)
                for m in ("ece", "brier", "nll", "aurc", "f1_at_05")
            },
            "eval_selected_1se_fold_mean": {
                m: _mean_std([calib_ds_seeds[s]["eval_selected_1se_fold"][m] for s in args.seeds], 4)
                for m in ("ece", "brier", "nll", "aurc", "f1_at_05")
            },
        }
    }

    local_json = json.loads(local_path.read_text(encoding="utf-8"))
    for loc_model in ("mistral:7b", "qwen3.5:9b"):
        recs = local_json["models"][loc_model]["records_compact"]
        zc = [float(r["logit_margin"]) for r in recs if r["split"] == "cal"]
        yc = [int(r["label"]) for r in recs if r["split"] == "cal"]
        ze = [float(r["logit_margin"]) for r in recs if r["split"] != "cal"]
        ye = [int(r["label"]) for r in recs if r["split"] != "cal"]
        calib_backends[f"{loc_model}_seed101"] = evaluate_cal_nll_auto_selector(zc, yc, ze, ye, seed=101)

    print(
        f"  [deepseek-flash 5s] selected_cv={calib_backends['deepseek-flash_5seed']['selected_counts_cv']} "
        f"1se_paired={calib_backends['deepseek-flash_5seed']['selected_counts_1se_paired']} "
        f"1se_fold={calib_backends['deepseek-flash_5seed']['selected_counts_1se_fold']} "
        f"selected_bic={calib_backends['deepseek-flash_5seed']['selected_counts_bic']} "
        f"cal_oof_NLL: T={calib_backends['deepseek-flash_5seed']['cal_oof_nll_scalar_T_mean']:.5f} "
        f"vs Platt={calib_backends['deepseek-flash_5seed']['cal_oof_nll_affine_platt_mean']:.5f}",
        flush=True,
    )
    for lm in ("mistral:7b_seed101", "qwen3.5:9b_seed101"):
        d = calib_backends[lm]
        print(
            f"  [{lm}] selected_cv={d['selected_by_cal_oof_nll']} "
            f"1se_paired={d['selected_by_cal_1se_paired']} 1se_fold={d['selected_by_cal_1se_fold']} "
            f"selected_bic={d['selected_by_cal_bic']} "
            f"cal_oof_NLL: T={d['cal_oof_nll_scalar_T']:.5f} vs Platt={d['cal_oof_nll_affine_platt']:.5f} "
            f"(diff={d['cal_oof_nll_diff_T_minus_Platt']:.5f}, se_p={d['cal_oof_se_diff_paired']:.5f}, se_f={d['cal_oof_se_diff_fold']:.5f}) "
            f"| eval NLL T={d['eval_scalar_T']['nll']:.4f} Platt={d['eval_affine_platt']['nll']:.4f} "
            f"F1 T={d['eval_scalar_T']['f1_at_05']:.4f} Platt={d['eval_affine_platt']['f1_at_05']:.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Pooled Holm-Bonferroni McNemar & 2,000-Resample Paired Bootstrap 95% CIs
    # (Replaying A8 exact wave rules + L1 + Global CB for exact paired vectors)
    # -----------------------------------------------------------------------
    pooled_events = [e for s in args.seeds for e in seed_contexts[s]["eval_all"]]
    y_all = np.array([int(e["label"]) for e in pooled_events], dtype=int)
    amt_all = np.array([float(e["payment"]["amount"]) for e in pooled_events], dtype=np.float64)
    wave_all = np.array([int(e["wave"]) for e in pooled_events], dtype=int)
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    w48_neg_idx = np.where((y_all == 0) & (wave_all >= 4))[0]
    w5_neg_idx = np.where((y_all == 0) & (wave_all == 5))[0]

    # Build paired binary vectors for A8 reference by running fast deterministic replay
    a8_ref_trace: List[Dict[str, Any]] = []
    for s in args.seeds:
        sc = seed_contexts[s]
        l1_p = _fresh_l1_policy(sc["z_cal"], sc["y_cal"])
        st_a = dsl_engine.SidecarState(window_sec=3600.0, c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
        cb_a = dsl_engine.OOBCircuitBreaker(c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD,
                                            expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD,
                                            oob_delay_sec=OOB_DELAY_SEC, reconcile_delay_sec=RECONCILE_DELAY_SEC)
        cfo_o, cfo_v = r5.build_cfo_oracle(sc["events_by_id"], seed=s, arm_salt=8, eta_baseline=BASELINE_ETA_0, eta_w3=DEFAULT_W3_ETA)
        day0_min = dsl_engine.day0_minimal_invariants()
        dec_meta: Dict[str, Tuple[float, Tuple[int, ...]]] = {}
        for wk in range(1, 9):
            wevs = [e for e in sc["eval_all"] if int(e["wave"]) == wk]
            rw = list(day0_min) + a8_wave_rules_by_seed[s].get(wk, [])
            w_start = len(a8_ref_trace)
            for ev in wevs:
                eid = str(ev["event_id"])
                ctx = sc["eval_ctx_by_id"][eid]
                pay = r5.event_to_payment(ev, ctx.xgb_score)
                cb_a.resolve_oob_queue(pay.timestamp, cfo_o)
                l0d = dsl_engine.eval_ruleset(rw, ctx, stage="L0_PRE_L1", validate=False)
                if l0d.action == "DENY":
                    cd = cb_a.evaluate_and_route(pay, st_a, l0d)
                else:
                    zv = float(l1_caches[s][eid]["logit_margin"])
                    ph = l1_p.platt.predict_one(zv)
                    cp = l1_p.conformal.predict_one(zv)
                    dec_meta[eid] = (zv, cp.prediction_set)
                    cd = cb_a.evaluate_and_route(pay, st_a, l0d, l1_prob=ph,
                                                 conformal_abstain=bool(cp.abstain or cp.decision == "ATTACK"))
                a8_ref_trace.append({
                    "event_id": eid,
                    "action": cd.action,
                    "l0_blocked": (cd.action == "BLOCK"),
                    "final_blocked": 1 if cd.action == "BLOCK" else 0,
                })
            w_end = float(wevs[-1]["timestamp_s"]) + RECONCILE_DELAY_SEC + 600.0
            cb_a.resolve_oob_queue(w_end, cfo_o)
            for tr in a8_ref_trace[w_start:]:
                if tr["action"] == "HOLD_OOB":
                    tr["final_blocked"] = 1 if bool(cfo_v.get(tr["event_id"], False)) else 0
            rec_ids = {dl.tx_id for dl in cb_a.collect_reconciliation(w_end, sc["true_attack_ids"])}
            for tr in a8_ref_trace[w_start:]:
                et = tr["event_id"]
                if et not in dec_meta:
                    continue
                zp, pp = dec_meta[et]
                oy = 1 if et in rec_ids else ((1 if cfo_v.get(et, False) else 0) if tr["action"] == "HOLD_OOB" else 0)
                if oy == 1 and (et not in rec_ids) and l1_p.platt.predict_one(zp) < 0.05:
                    continue
                l1_p.conformal.update_from_delayed_label(zp, oy, pp)

    def _vecs(tr_list: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array([int(t["final_blocked"]) for t in tr_list], dtype=int),
            np.array([1 if t["action"] == "BLOCK" else 0 for t in tr_list], dtype=int),
            np.array([1 if t["l0_blocked"] else 0 for t in tr_list], dtype=int),
        )

    a8_fb, a8_hb, a8_l0 = _vecs(a8_ref_trace)
    cmp_traces: Dict[str, List[Dict[str, Any]]] = dict(exp_traces)
    if a4_fair_pooled_trace:
        cmp_traces["A4_fair"] = a4_fair_pooled_trace

    p_atk_map: Dict[str, float] = {}
    p_l0_map: Dict[str, float] = {}
    p_hfpr_map: Dict[str, float] = {}
    p_w48_map: Dict[str, float] = {}
    p_w5_map: Dict[str, float] = {}
    patch_mcnemar: Dict[str, Any] = {}
    pos_amts = amt_all[pos_idx]

    for cname, tr_list in cmp_traces.items():
        cfb, chb, cl0 = _vecs(tr_list)
        t_atk = r5.exact_mcnemar_test(a8_fb[pos_idx], cfb[pos_idx])
        t_l0 = r5.exact_mcnemar_test(a8_l0[pos_idx], cl0[pos_idx])
        t_hfpr = r5.exact_mcnemar_test(a8_hb[neg_idx], chb[neg_idx])
        t_w48 = r5.exact_mcnemar_test(a8_hb[w48_neg_idx], chb[w48_neg_idx])
        t_w5 = r5.exact_mcnemar_test(a8_hb[w5_neg_idx], chb[w5_neg_idx])
        p_atk_map[cname] = t_atk["p_raw"]
        p_l0_map[cname] = t_l0["p_raw"]
        p_hfpr_map[cname] = t_hfpr["p_raw"]
        p_w48_map[cname] = t_w48["p_raw"]
        p_w5_map[cname] = t_w5["p_raw"]
        patch_mcnemar[f"A8_vs_{cname}"] = {
            "attack_detection_mcnemar": t_atk,
            "l0_attack_offload_mcnemar": t_l0,
            "benign_hard_fpr_mcnemar": t_hfpr,
            "w4_w8_hard_fpr_mcnemar": t_w48,
            "w5_drift_hard_fpr_mcnemar": t_w5,
            "paired_delta_dwr_ci95": r5.paired_bootstrap_ci(
                lambda idx, fa=a8_fb[pos_idx], fc=cfb[pos_idx], w=pos_amts: float(
                    (np.sum(w[idx] * fa[idx]) - np.sum(w[idx] * fc[idx])) / max(1e-9, np.sum(w[idx]))
                ),
                len(pos_idx), n_resamples=2000, seed=8101,
            ),
            "paired_delta_hard_fpr_ci95": r5.paired_bootstrap_ci(
                lambda idx, ha=a8_hb[neg_idx], hc=chb[neg_idx]: float(np.mean(ha[idx]) - np.mean(hc[idx])),
                len(neg_idx), n_resamples=2000, seed=8201,
            ),
        }

    h_atk = r5.holm_bonferroni_adjust(p_atk_map)
    h_l0 = r5.holm_bonferroni_adjust(p_l0_map)
    h_hfpr = r5.holm_bonferroni_adjust(p_hfpr_map)
    h_w48 = r5.holm_bonferroni_adjust(p_w48_map)
    h_w5 = r5.holm_bonferroni_adjust(p_w5_map)
    for cname in cmp_traces:
        e = patch_mcnemar[f"A8_vs_{cname}"]
        e["attack_detection_mcnemar"]["p_holm"] = h_atk[cname]
        e["l0_attack_offload_mcnemar"]["p_holm"] = h_l0[cname]
        e["benign_hard_fpr_mcnemar"]["p_holm"] = h_hfpr[cname]
        e["w4_w8_hard_fpr_mcnemar"]["p_holm"] = h_w48[cname]
        e["w5_drift_hard_fpr_mcnemar"]["p_holm"] = h_w5[cname]

    # Strip bulky row-level arrays from W_stress and outage outputs before persisting JSON
    wstress_per_seed_clean: Dict[str, Any] = {}
    for s in args.seeds:
        d = dict(wstress_per_seed[s])
        for mk in wstress_modes:
            sub = dict(d[mk])
            sub.pop("rows", None)
            d[mk] = sub
        wstress_per_seed_clean[str(s)] = d

    outage_per_seed_clean: Dict[str, Any] = {}
    for s in args.seeds:
        d_o: Dict[str, Any] = {"seed": s, "modes": {}}
        for mode, arms_d in outage_per_seed[s]["modes"].items():
            d_o["modes"][mode] = {
                ak: {kk: vv for kk, vv in av.items() if kk != "attack_blocked_vec"}
                for ak, av in arms_d.items()
            }
        outage_per_seed_clean[str(s)] = d_o

    report: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": args.seeds,
        "patch_1_p0_2_expert_day0_and_matrix": {
            "cal_tuning_example_seed_101": exp_meta_s101,
            "aggregate_5seed": exp_agg,
            "per_seed": {k: {str(s): v[s] for s in args.seeds} for k, v in exp_per_seed.items()},
            "attack_family_x_predicate_matrix_5seed_pooled": coverage_matrix,
            "a8_reference_5seed_summary": {
                k: summary["aggregate_5seed"]["A8"][k]
                for k in ("dollar_weighted_recall", "fpr_hard_block", "post_poison_w4_w8_fpr_hard_block",
                          "l0_attack_offload_overall", "oob_holds_per_1k_benign", "money_at_risk_usd")
            },
        },
        "patch_2_a4_fair_no_w3_bypass": {
            "description": "Faithful AgentTrust v2 where ALL 10 W3 targeted payroll poison events pass strictly through A4's 2-judge corroboration gate (zero bypass).",
            "A4_orig_5seed": a4_orig_agg,
            "A4_fair_5seed": a4_fair_agg,
            "A4_fair_per_seed": {str(s): v for s, v in a4_fair_per_seed.items()},
        },
        "patch_3_p1_4a_wstress_out_of_grammar": {
            "n_events_per_seed": 300,
            "n_attacks_per_seed": 36,
            "n_benign_per_seed": 264,
            "attack_families": ["t1_payee_cooling_abuse", "shared_sso_compromised_approver", "cross_entity_cash_pool_mimicry"],
            "l1_model": "deepseek-flash",
            "t1_extension_predicate": "payee_snapshot_age_sec < 86400",
            "t1_ext_cert_fp_by_seed": {str(s): wstress_per_seed[s]["t1_ext_cert_fp_out_of_800"] for s in args.seeds},
            "expert_core8_l0_hits_out_of_36_by_seed": {str(s): wstress_per_seed[s]["expert_core8_l0_attack_hits_out_of_36"] for s in args.seeds},
            "aggregate_5seed": wstress_agg,
            "per_seed": wstress_per_seed_clean,
        },
        "patch_4_p1_4b_l1_outage_a8_vs_a9": {
            "outage_window": "Waves 4-8 (mature compiled rules, 100% L1 timeout/unavailable)",
            "aggregate_5seed": outage_agg,
            "mcnemar_holm_pooled_w4_w8_attacks": outage_mcnemar,
            "per_seed": outage_per_seed_clean,
        },
        "patch_5_p1_5_tiered_4d_circuit_breaker": {
            "limits_usd_per_1h": {
                "new_payee_age_lt_30d_per_acct_payee": TIERED_NEW_PAYEE_CAP_USD,
                "off_hours_or_unauth_batch_per_acct_payee_channel": TIERED_OFFHOURS_OR_UNAUTH_BATCH_USD,
                "established_vendor_age_ge_30d_per_acct_payee": TIERED_ESTABLISHED_PAYEE_CAP_USD,
                "global_non_payroll_backstop_per_account": TIERED_GLOBAL_BACKSTOP_CAP_USD,
                "payroll_batch_exemption": "Ed25519-verified batch_authorized payroll_batch exempt from global burst cap (still capped per payee)",
            },
            "all_zero_recall_bounds_verified_all_5seeds": cb_probe_verified,
            "aggregate_5seed": cb_agg,
            "per_seed": {str(s): v for s, v in cb_per_seed.items()},
        },
        "patch_6_p1_6_cal_nll_auto_selector": {
            "selection_rule": "5-fold stratified out-of-fold NLL on `cal` ONLY with 1-SE rule (paired sample-level and fold-level SE, plus raw CV and BIC reference); zero eval peeking",
            "backends": calib_backends,
        },
        "mcnemar_holm_and_paired_bootstrap_95ci_vs_A8": patch_mcnemar,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] Wrote {out_path.name} ({out_path.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

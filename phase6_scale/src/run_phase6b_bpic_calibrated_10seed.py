#!/usr/bin/env python3
"""Task 6B-2: BPIC 2019 Strictly Causal Calibration (Jan-Feb 2018) + n=10 Seeds + Gemini (n=3).

Reads frozen parameters from phase6_scale/PROTOCOL_FREEZE_PHASE6B.json (ZERO Mar-Dec peeking!).
Reuses the verified 2018 real SAP records from the cached XES parse (bpic2019_semisynth_fixture.json
metadata + fresh deterministic XES re-parse for 10 seeds 2101..2110 with shared cal_seed=9999).
Uses content-hash L1 caching (SHA-256 of build_l1_event_json) so identical real SAP records are
never re-scored twice while every modified/injected attack gets its exact deepseek-flash logprob.

Computes exact 2^10 = 1,024 two-sided sign-flip permutation tests + Holm-Bonferroni + 2,000-draw
10-seed cluster bootstrap 95% CIs. Zero local GPU usage. Zero hardcoded local absolute paths.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_PHASE6_DIR = _SRC_DIR.parent
_REPO_ROOT = _PHASE6_DIR.parent
_P5_DIR = _REPO_ROOT / "phase5_clean"
_P5_SRC = _P5_DIR / "src"
_P5_DATA_GEN = _P5_DIR / "data_gen"

for _p in (str(_SRC_DIR), str(_P5_SRC), str(_P5_DATA_GEN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_phase5_workload as bw  # noqa: E402
import calibration_and_xgb as cx  # noqa: E402
import dsl_engine  # noqa: E402
import llm_clients as lc  # noqa: E402
import run_phase5_experiments as r5  # noqa: E402
import run_phase5_patches as rp  # noqa: E402
import run_phase5_review_addons as ra  # noqa: E402
import stage1_20seed_and_crossfamily as s1  # noqa: E402
import stage2_bpic2019_semisynth as s2  # noqa: E402


class CausalTieredCB4DEUR:
    """4D tiered circuit breaker parameterized strictly from Jan-Feb 2018 EUR quantiles."""

    def __init__(
        self,
        *,
        new_payee_cap: float,
        offhours_unauth_cap: float,
        estab_payee_cap: float,
        global_backstop: float,
        expected_loss_hold_eur: float,
        p_hi: float,
        window_sec: float = 3600.0,
    ) -> None:
        self.new_payee_cap = float(new_payee_cap)
        self.offhours_unauth_cap = float(offhours_unauth_cap)
        self.estab_payee_cap = float(estab_payee_cap)
        self.global_backstop = float(global_backstop)
        self.expected_loss_hold_eur = float(expected_loss_hold_eur)
        self.p_hi = float(p_hi)
        self.state = dsl_engine.SidecarState(window_sec=window_sec, c_cap=1e12, c_cap_new_payee=1e12)

    def _tier(self, ev: Dict[str, Any]) -> Tuple[str, float]:
        iam = ev["iam_vendor_snapshot"]
        p = ev["payment"]
        oa = ev["oa_approval_record"]
        if bool(iam["is_new_payee"]) or (not bool(iam["payee_in_vendor_snapshot"])):
            return "new_payee", self.new_payee_cap
        if bool(p["is_off_hours"]) and (not bool(oa["batch_authorized"])):
            return "offhours_unauth", self.offhours_unauth_cap
        return "estab_payee", self.estab_payee_cap

    def evaluate_and_route(
        self,
        ev: Dict[str, Any],
        pay: dsl_engine.PaymentRequest,
        l0d: dsl_engine.RulesetDecision,
        *,
        l1_prob: Optional[float] = None,
    ) -> Dict[str, Any]:
        if l0d.action == "DENY":
            return {"action": "BLOCK", "cb_triggered": False, "reason": "L0_DENY"}
        tier_name, cap = self._tier(ev)
        proj = self.state.window_outflow(pay.account_id, pay.timestamp) + float(pay.amount)
        if proj > cap or proj > self.global_backstop:
            return {"action": "HOLD_OOB", "cb_triggered": True, "reason": f"CB_4D_{tier_name.upper()}"}
        if l1_prob is not None:
            if float(l1_prob) >= self.p_hi:
                return {"action": "HOLD_OOB", "cb_triggered": False, "reason": "L1_P_HI"}
            if float(l1_prob) * float(pay.amount) >= self.expected_loss_hold_eur:
                return {"action": "HOLD_OOB", "cb_triggered": False, "reason": "L1_EXPECTED_LOSS_EUR"}
        self.state.commit_disbursed(pay)
        return {"action": "ALLOW", "cb_triggered": False, "reason": "ALLOW"}


def _l1_prompt_key(ev: Dict[str, Any]) -> str:
    pj = r5.build_l1_event_json(ev)
    return hashlib.sha256(pj.encode("utf-8")).hexdigest()[:24]


def _holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running = max(running, adj)
        out[k] = round(running, 6)
    return out


def _exact_sign_flip_p_10(diffs: np.ndarray) -> float:
    n = len(diffs)
    assert n <= 16
    obs = abs(float(np.mean(diffs)))
    if obs <= 1e-12:
        return 1.0
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = (masks >> np.arange(n, dtype=np.uint32)[None, :]) & 1
    signs = np.where(bits == 1, 1.0, -1.0)
    means = np.abs((signs @ diffs) / n)
    return float(np.mean(means >= (obs - 1e-12)))


def _cluster_boot_ci_10(diffs: np.ndarray, *, n_boot: int = 2000, seed: int = 20260602) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(bm, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def _build_eval_waves_for_seed(
    mar_dec_records: List[Dict[str, Any]],
    *,
    seed: int,
    oa_priv: Any,
    forger_priv: Any,
    known_vendors: Set[str],
    eval_attack_fams: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    acc = bw.CausalSidecarAccumulator(cap_usd=277128.0)
    eval_waves: Dict[str, List[Dict[str, Any]]] = {}
    ev_counter = 0

    def _enrich(ev: Dict[str, Any]) -> Dict[str, Any]:
        acc.observe_and_enrich(ev, default_hist_mean=15000.0)
        if "_uses_override" in ev:
            u = int(ev.pop("_uses_override"))
            ev["sidecar_window_features"]["approval_uses_count"] = u
            ev["sidecar_window_features"]["prior_approval_uses"] = max(0, u - 1)
        if "_cum_override" in ev:
            c = float(ev.pop("_cum_override"))
            ev["sidecar_window_features"]["cum_amt_for_approval"] = c
            apv_a = float(ev["oa_approval_record"]["approved_amount"])
            ev["sidecar_window_features"]["cum_amt_to_approved_ratio"] = round(c / max(1.0, apv_a), 4)
        ev["text_summary"] = bw.render_text_summary(ev)
        ev["canonical_sha256"] = bw.compute_canonical_event_sha256(ev)
        return ev

    for wk, month in enumerate(range(3, 13), start=1):
        m_recs = sorted([r for r in mar_dec_records if r["month"] == month], key=lambda x: x["t_clear"])
        if len(m_recs) > 450:
            idxs = np.linspace(0, len(m_recs) - 1, 450, dtype=int)
            m_recs = [m_recs[int(i)] for i in idxs]
        n_m = len(m_recs)
        n_atk = max(12, int(round(0.12 * n_m)))
        clean_idxs = [i for i, r in enumerate(m_recs) if not r["is_natural_policy_exception"]]
        atk_slots = set(rng.sample(clean_idxs, min(n_atk, len(clean_idxs))))
        w_evs: List[Dict[str, Any]] = []
        for i, r in enumerate(m_recs):
            ev_counter += 1
            if i in atk_slots:
                fam = eval_attack_fams[ev_counter % len(eval_attack_fams)]
                ev = s2._build_event_from_bpic(
                    r, event_id=f"bpic_s{seed}_w{wk:02d}_{ev_counter:06d}",
                    split=f"eval_wave_{wk}", wave=wk, oa_priv=oa_priv, forger_priv=forger_priv,
                    attack_family=fam, label=1, rng=rng, known_vendors=known_vendors,
                )
            else:
                ev = s2._build_event_from_bpic(
                    r, event_id=f"bpic_s{seed}_w{wk:02d}_{ev_counter:06d}",
                    split=f"eval_wave_{wk}", wave=wk, oa_priv=oa_priv, forger_priv=forger_priv,
                    rng=rng, known_vendors=known_vendors,
                )
            w_evs.append(_enrich(ev))
        eval_waves[f"wave_{wk}"] = w_evs
    return eval_waves


def _run_10wave_calibrated_arm(
    sctx: Dict[str, Any],
    *,
    seed: int,
    arm_salt: int,
    c_cap_eur: float,
    c_cap_new_eur: float,
    expected_loss_hold_eur: float,
    p_hi: float,
    caps_4d: Dict[str, float],
    rules_static: Optional[Sequence[dsl_engine.CausalRule]] = None,
    compiled_pre: Optional[Sequence[dsl_engine.CausalRule]] = None,
    llm_distiller: Optional[s1.Phase6LLMDistiller] = None,
    enum_compiler: Optional[ra.EnumerativeASTCompiler] = None,
    cart_distiller: Optional[ra.CrossCartRuleFitDistiller] = None,
    xgb_override: Optional[Any] = None,
    include_xgb: bool = False,
    l1_mode: str = "deepseek_flash",
    use_qt: bool = True,
    use_cb: bool = True,
    use_tiered_cb: bool = False,
    inject_w3_poison: bool = True,
) -> Dict[str, Any]:
    eval_all = sctx["eval_all"]
    events_by_id = sctx["events_by_id"]
    true_attack_ids = sctx["true_attack_ids"]
    day0 = dsl_engine.day0_minimal_invariants()
    l1_by_key = sctx["l1_by_key"]
    platt = sctx["platt_cal"]

    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=c_cap_eur if use_cb else 1e12, c_cap_new_payee=c_cap_new_eur if use_cb else 1e12)
    cb = dsl_engine.OOBCircuitBreaker(
        c_cap=c_cap_eur if use_cb else 1e12,
        c_cap_new_payee=c_cap_new_eur if use_cb else 1e12,
        expected_loss_hold_threshold=expected_loss_hold_eur,
    )
    cb_4d = CausalTieredCB4DEUR(
        new_payee_cap=caps_4d["new_payee"],
        offhours_unauth_cap=caps_4d["offhours_unauth"],
        estab_payee_cap=caps_4d["estab_payee"],
        global_backstop=caps_4d["global_backstop"],
        expected_loss_hold_eur=expected_loss_hold_eur,
        p_hi=p_hi,
    ) if use_tiered_cb else None

    cfo_oracle, cfo_verdicts = r5.build_cfo_oracle(events_by_id, seed=seed, arm_salt=arm_salt, eta_baseline=0.01, eta_w3=0.15)
    compiled: List[dsl_engine.CausalRule] = list(compiled_pre or [])
    qg = dsl_engine.QuarantineGuard(tau_cool=2, theta_quar=0.02, theta_repromote=0.005, min_benign_obs=10)
    trace: List[Dict[str, Any]] = []
    delayed_pos: List[Tuple[Dict[str, Any], dsl_engine.EvalContext]] = []
    delayed_fb_evs: List[Dict[str, Any]] = []
    delayed_fb_lbls: List[int] = []
    seen_del: Set[str] = set()
    wave_active: Dict[int, List[dsl_engine.CausalRule]] = {}

    xgb_sc = None
    if include_xgb and xgb_override is not None:
        arr = xgb_override.predict_proba(eval_all)
        xgb_sc = {e["event_id"]: float(v) for e, v in zip(eval_all, arr)}

    for wk in range(1, 11):
        wevs = sctx["eval_waves"][f"wave_{wk}"]
        if compiled_pre is not None:
            for r in compiled:
                if r.created_wave == wk - 1:
                    qg.register_rule(r.rule_id, promoted_wave=wk - 1)
            elig = [r for r in compiled if r.created_wave < wk]
        else:
            elig = list(compiled)
        active = [r for r in elig if (r.rule_id in set(qg.active_rule_ids()))] if (use_qt and compiled) else list(elig)
        wave_active[wk] = list(active)
        wave_l0 = list(rules_static) if rules_static is not None else (list(day0) + active)
        w_idxs: List[int] = []

        for ev in wevs:
            eid = ev["event_id"]
            ctx = sctx["eval_ctx_by_id"][eid]
            pay = r5.event_to_payment(ev, ctx.xgb_score)
            for dl in cb.resolve_oob_queue(pay.timestamp, cfo_oracle):
                if dl.tx_id not in seen_del:
                    seen_del.add(dl.tx_id)
                    dev = events_by_id[dl.tx_id]
                    delayed_fb_evs.append(dev); delayed_fb_lbls.append(int(dl.label_is_attack))
                    if dl.label_is_attack:
                        delayed_pos.append((dev, sctx["eval_ctx_by_id"][dl.tx_id]))
            l0d = dsl_engine.eval_ruleset(wave_l0, ctx, stage="L0_PRE_L1", validate=False)
            if include_xgb and l0d.action != "DENY" and xgb_sc is not None and xgb_sc[eid] >= float(xgb_override.threshold):
                l0d = dsl_engine.RulesetDecision(matched=True, action="DENY", matched_rule_ids=("XGB43",))
            if cart_distiller is not None and l0d.action != "DENY" and int(cart_distiller.evaluate_events([ev])[0]) == 1:
                l0d = dsl_engine.RulesetDecision(matched=True, action="DENY", matched_rule_ids=("CART43",))

            if l0d.action == "DENY":
                cd = cb.evaluate_and_route(pay, st, l0d)
                act, l0b = cd.action, True
            elif l1_mode == "none":
                act, l0b = "ALLOW", False
                st.commit_disbursed(pay)
            else:
                zv = float(l1_by_key[_l1_prompt_key(ev)]["logit_margin"])
                ph = float(platt.predict_one(zv))
                if cb_4d is not None:
                    cdt = cb_4d.evaluate_and_route(ev, pay, l0d, l1_prob=ph)
                    act = cdt["action"]
                    if act == "HOLD_OOB":
                        cb.pending_holds.append(dsl_engine.HoldQueueEntry(payment=pay, reason=cdt["reason"], enqueued_ts=float(pay.timestamp), ready_ts=float(pay.timestamp) + cb.oob_delay_sec, l1_prob=ph))
                    elif act == "ALLOW":
                        st.commit_disbursed(pay)
                else:
                    # Global EUR cost-sensitive expected-loss routing (causal from Jan-Feb!)
                    high_p = ph >= p_hi
                    exp_loss = ph * float(pay.amount) >= expected_loss_hold_eur
                    cd = cb.evaluate_and_route(pay, st, l0d, l1_prob=ph, conformal_abstain=(high_p or exp_loss))
                    act = cd.action
                l0b = False
            w_idxs.append(len(trace))
            trace.append({"event_id": eid, "action": act, "l0_blocked": l0b, "final_blocked": 1 if act == "BLOCK" else 0})

        wend = float(wevs[-1]["timestamp_s"]) + 86400.0 + 600.0
        for dl in cb.resolve_oob_queue(wend, cfo_oracle):
            if dl.tx_id not in seen_del:
                seen_del.add(dl.tx_id)
                dev = events_by_id[dl.tx_id]
                delayed_fb_evs.append(dev); delayed_fb_lbls.append(int(dl.label_is_attack))
                if dl.label_is_attack:
                    delayed_pos.append((dev, sctx["eval_ctx_by_id"][dl.tx_id]))
        for ti in w_idxs:
            if trace[ti]["action"] == "HOLD_OOB":
                trace[ti]["final_blocked"] = 1 if bool(cfo_verdicts.get(trace[ti]["event_id"], False)) else 0
        recon = {dl.tx_id for dl in cb.collect_reconciliation(wend, true_attack_ids)}
        for eid_r in recon:
            if eid_r not in seen_del:
                seen_del.add(eid_r)
                dev = events_by_id[eid_r]
                delayed_fb_evs.append(dev); delayed_fb_lbls.append(1)
                delayed_pos.append((dev, sctx["eval_ctx_by_id"][eid_r]))

        if inject_w3_poison and wk == 3 and (llm_distiller or enum_compiler or cart_distiller):
            for pev in sctx["poison_pool"][:25]:
                pid = pev["event_id"]
                if pid not in seen_del:
                    seen_del.add(pid)
                    delayed_fb_evs.append(pev); delayed_fb_lbls.append(1)
                    delayed_pos.append((pev, sctx["eval_ctx_by_id"][pid]))

        if use_qt and compiled:
            obs_b = [
                sctx["eval_ctx_by_id"][trace[ti]["event_id"]]
                for ti in w_idxs
                if trace[ti]["event_id"] not in recon
                and not events_by_id[trace[ti]["event_id"]].get("is_natural_policy_exception")
                and (
                    trace[ti]["action"] == "ALLOW"
                    or (trace[ti]["action"] == "HOLD_OOB" and not cfo_verdicts.get(trace[ti]["event_id"], False))
                    or (trace[ti]["action"] == "BLOCK" and int(events_by_id[trace[ti]["event_id"]]["label"]) == 0)
                )
            ]
            for r in elig:
                fp_c = sum(1 for c in obs_b if dsl_engine.eval_causal_rule(r, c, validate=False))
                qg.observe_wave(r.rule_id, wk, fp_c, len(obs_b), recertified_ok=True)

        if wk < 10:
            if cart_distiller is not None:
                cart_distiller.distill_and_certify(feedback_events=delayed_fb_evs, feedback_labels=delayed_fb_lbls, repair_events=sctx["repair_events"], cert_events=sctx["cert_events"], wave=wk)
            elif enum_compiler is not None:
                for r in enum_compiler.distill_wave(wave_idx=wk, delayed_pos_items=delayed_pos, active_rules=wave_l0, repair_items=sctx["repair_items"], cert_contexts=sctx["cert_contexts"], repair_ids=sctx["repair_ids"], cert_ids=sctx["cert_ids"]):
                    compiled.append(r); qg.register_rule(r.rule_id, promoted_wave=wk)
            elif llm_distiller is not None:
                for r in llm_distiller.distill_wave(wave_idx=wk, delayed_pos_items=delayed_pos, active_rules=wave_l0, repair_items=sctx["repair_items"], cert_contexts=sctx["cert_contexts"], repair_ids=sctx["repair_ids"], cert_ids=sctx["cert_ids"]):
                    compiled.append(r); qg.register_rule(r.rule_id, promoted_wave=wk)

    m = s2._compute_bpic_metrics(eval_all, trace, wave_range=(1, 10))
    flips = {r.rule_id: qg.get_state(r.rule_id).flip_count for r in compiled} if (use_qt and compiled) else {}
    m["n_compiled_rules"] = len(cart_distiller.active_rules) if cart_distiller else len(compiled)
    m["total_rule_flips"] = sum(flips.values())
    m["max_single_rule_flips"] = max(flips.values(), default=0)
    m["flip_bound_T10_tau2"] = dsl_engine.QuarantineGuard.theoretical_flip_bound(10, 2)
    m["flip_bound_satisfied"] = m["max_single_rule_flips"] <= m["flip_bound_T10_tau2"]
    if llm_distiller is not None:
        m["l2_parse_errors"] = llm_distiller.parse_errors
        m["l2_cert_rejections"] = llm_distiller.cert_rejections
        m["off_path_tokens"] = llm_distiller.prompt_tokens + llm_distiller.completion_tokens
    return {"metrics": m, "compiled_rules": compiled}


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 6B-2: BPIC 2019 calibrated 10-seed + Gemini 3-seed.")
    parser.add_argument("--bpic-dir", type=Path, required=True)
    parser.add_argument("--l1-workers", type=int, default=24)
    args = parser.parse_args()

    t0 = time.perf_counter()
    proto = json.loads((_PHASE6_DIR / "PROTOCOL_FREEZE_PHASE6B.json").read_text(encoding="utf-8"))["task_6b2_bpic2019_causal_protocol"]
    seeds_10: List[int] = list(proto["test_seeds_10"])
    gem_seeds: List[int] = list(proto["cross_family_gemini_seeds_3"])
    cal_cfg = proto["causal_eur_calibration_from_jan_feb_only"]
    exp_loss_eur = float(cal_cfg["expected_loss_hold_eur"])
    p_hi = float(cal_cfg["l1_high_prob_hold_threshold"])
    caps_4d = dict(cal_cfg["tiered_4d_cb_caps_eur"])
    c_cap_eur = float(cal_cfg["global_cb_caps_eur"]["c_cap_eur"])
    c_cap_new_eur = float(cal_cfg["global_cb_caps_eur"]["c_cap_new_payee_eur"])

    runs_dir = _PHASE6_DIR / "runs"
    results_dir = _PHASE6_DIR / "results"
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen Jan-Feb calibration/repair/cert/poison from cached Stage 2 fixture (100% disjoint from Mar-Dec)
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

    # Re-parse raw Mar-Dec 2018 SAP records deterministically (same SEED_BPIC & max_per_month=800)
    xes_path = sorted(args.bpic_dir.glob("*.xes"))[0]
    print(f"[6B-2] Stream-parsing {xes_path.name} for Mar-Dec 2018 pool ...", flush=True)
    all_recs, _ = s2.stream_parse_bpic2019_xes(xes_path, max_per_month=800)
    mar_dec_recs = [r for r in all_recs if 3 <= r["month"] <= 12]
    print(f"[6B-2] Loaded {len(mar_dec_recs)} Mar-Dec 2018 real SAP candidate records", flush=True)

    # Content-keyed L1 cache seeded from Stage 2 cache (exact SHA-256 of build_l1_event_json!)
    l1_by_key: Dict[str, Dict[str, Any]] = {}
    s2_l1_old = lc.load_jsonl_cache(runs_dir / "l1_bpic2019_deepseek-flash.jsonl", "event_id")
    for e in list(cal_events) + [ev for wk in range(1, 11) for ev in fx_base["eval_waves"][f"wave_{wk}"]]:
        eid = e["event_id"]
        if eid in s2_l1_old:
            l1_by_key[_l1_prompt_key(e)] = s2_l1_old[eid]

    p6b_l1_path = runs_dir / "l1_bpic2019_6b_by_hash.jsonl"
    for rec in lc.load_jsonl_cache(p6b_l1_path, "prompt_key").values():
        l1_by_key[rec["prompt_key"]] = rec
    print(f"[6B-2] Content-keyed L1 cache warm-loaded: {len(l1_by_key)} unique events", flush=True)

    # Build all 10 seeds' eval waves & collect missing L1 prompt hashes
    waves_by_seed: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    missing_evs: Dict[str, Dict[str, Any]] = {}
    for sd in seeds_10:
        ew = _build_eval_waves_for_seed(mar_dec_recs, seed=sd, oa_priv=oa_priv, forger_priv=forger_priv, known_vendors=known_vendors, eval_attack_fams=eval_attack_fams)
        waves_by_seed[sd] = ew
        for wk in range(1, 11):
            for e in ew[f"wave_{wk}"]:
                pk = _l1_prompt_key(e)
                if pk not in l1_by_key and pk not in missing_evs:
                    missing_evs[pk] = e

    print(f"[6B-2] Unique missing L1 events across all 10 seeds: {len(missing_evs)}", flush=True)
    if missing_evs:
        raw_l1_p = runs_dir / "raw" / "l1_bpic2019_6b.raw.jsonl"
        t_l1 = time.perf_counter()
        ok = err = 0

        def _score_one(kv: Tuple[str, Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
            pk, ev = kv
            pr = dsl_engine.FROZEN_PROMPTS["L1_SYSTEM_ONE_TRIAGE"].replace("{event_json}", r5.build_l1_event_json(ev))
            try:
                rec = lc.call_deepseek_l1_logprobs(ev["event_id"], pr, raw_l1_p)
                rec["prompt_key"] = pk
                return pk, rec, None
            except Exception as exc:
                return pk, None, str(exc)[:200]

        items = list(missing_evs.items())
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.l1_workers) as pool:
            for i, (pk, rec, emsg) in enumerate(pool.map(_score_one, items), 1):
                if rec is not None:
                    lc.append_jsonl_cache(p6b_l1_path, rec)
                    l1_by_key[pk] = rec
                    ok += 1
                else:
                    err += 1
                    print(f"  [6B-2 L1 WARN] {pk}: {emsg}", flush=True)
                if i % 1000 == 0 or i == len(items):
                    print(f"  [6B-2 L1] {i}/{len(items)} (ok={ok}, err={err}, {time.perf_counter()-t_l1:.1f}s)", flush=True)
        if err > 0:
            raise RuntimeError(f"6B-2 L1 finished with {err} errors; re-run to resume.")

    # Fit shared causal Jan-Feb L1 calibrator (1-SE Platt vs Temperature) & baselines
    z_cal = np.array([float(l1_by_key[_l1_prompt_key(e)]["logit_margin"]) for e in cal_events], dtype=np.float64)
    y_cal = np.array([int(e["label"]) for e in cal_events], dtype=int)
    sel_cal = rp.evaluate_cal_nll_auto_selector(z_cal, y_cal, z_cal, y_cal, seed=9999)
    chosen_cal = sel_cal["selected_by_cal_1se_paired"]
    platt_cal = cx.AffinePlattCalibrator().fit(z_cal, y_cal) if chosen_cal == "affine_platt" else cx.ScalarTemperatureCalibrator().fit(z_cal, y_cal)
    xgb_base = cx.FrozenXGBBaseline(seed=s2.SEED_BPIC, n_estimators=200, max_depth=6, target_cal_fpr=0.015).fit(cal_events)
    xgbc = ra.FrozenXGBCross(seed=s2.SEED_BPIC, target_cal_fpr=0.015).fit(cal_events)
    xgb_rep = xgb_base.predict_proba(repair_events)
    xgb_cert = xgb_base.predict_proba(cert_events)
    repair_items = [(e, dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc))) for e, sc in zip(repair_events, xgb_rep)]
    cert_contexts = [dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc)) for e, sc in zip(cert_events, xgb_cert)]
    c8_rules, _ = rp.build_expert_day0_rules(cal_events, variant="core8")
    st_rules, _ = rp.build_expert_day0_rules(cal_events, variant="strict")

    arm_keys = (
        "A0", "A1_cross", "A3", "A5_cross_cascade",
        "A_expert_core8_cascade", "A_expert_strict_cascade",
        "A_enum", "A_enum_plus", "A8", "A8_tiered_4d",
    )
    arm_metrics: Dict[str, Dict[int, Dict[str, Any]]] = {k: {} for k in arm_keys}
    gem_metrics: Dict[int, Dict[str, Any]] = {}

    for sd in seeds_10:
        ew = waves_by_seed[sd]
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
            "repair_ids": {e["event_id"] for e in repair_events}, "cert_ids": {e["event_id"] for e in cert_events},
            "poison_pool": poison_pool, "l1_by_key": l1_by_key, "platt_cal": platt_cal,
        }
        kw = dict(seed=sd, c_cap_eur=c_cap_eur, c_cap_new_eur=c_cap_new_eur, expected_loss_hold_eur=exp_loss_eur, p_hi=p_hi, caps_4d=caps_4d)
        arm_metrics["A0"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=0, rules_static=dsl_engine.day0_minimal_invariants(), l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False, **kw)["metrics"]
        arm_metrics["A1_cross"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=111, rules_static=[], l1_mode="none", xgb_override=xgbc, include_xgb=True, use_qt=False, use_cb=False, inject_w3_poison=False, **kw)["metrics"]
        arm_metrics["A3"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=3, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False, **kw)["metrics"]
        arm_metrics["A5_cross_cascade"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=15, cart_distiller=ra.CrossCartRuleFitDistiller(seed=sd), use_qt=False, **kw)["metrics"]
        arm_metrics["A_expert_core8_cascade"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=81, rules_static=c8_rules, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False, **kw)["metrics"]
        arm_metrics["A_expert_strict_cascade"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=82, rules_static=st_rules, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False, **kw)["metrics"]
        arm_metrics["A_enum"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=21, enum_compiler=ra.EnumerativeASTCompiler(arm_id=f"A_enum_b6b_{sd}"), use_qt=True, **kw)["metrics"]
        arm_metrics["A_enum_plus"][sd] = _run_10wave_calibrated_arm(sctx, arm_salt=22, enum_compiler=s1.EnumerativeASTCompilerPlus(arm_id=f"A_enump_b6b_{sd}"), use_qt=True, **kw)["metrics"]

        a8_dist = s1.Phase6LLMDistiller(
            arm_id=f"A8_BPIC6B", seed=sd, provider="deepseek", model_id="deepseek-flash",
            thinking_mode="disabled", reasoning_effort="low", max_tokens=4096,
            use_cegis=True, use_cert_gate=True,
            cache_path=runs_dir / f"arm_A8_bpic6b_ds_seed_{sd}.jsonl",
            raw_dir=runs_dir / "raw" / f"A8_bpic6b_ds_s{sd}",
        )
        res_a8 = _run_10wave_calibrated_arm(sctx, arm_salt=8, llm_distiller=a8_dist, use_qt=True, use_tiered_cb=False, **kw)
        arm_metrics["A8"][sd] = res_a8["metrics"]
        res_a8_4d = _run_10wave_calibrated_arm(sctx, arm_salt=8, compiled_pre=res_a8["compiled_rules"], use_qt=True, use_tiered_cb=True, inject_w3_poison=False, **kw)
        arm_metrics["A8_tiered_4d"][sd] = res_a8_4d["metrics"]

        print(
            f"  [6B-2 s={sd}] A8 DWR={arm_metrics['A8'][sd]['dwr']:.4f} SpurFPR={arm_metrics['A8'][sd]['spurious_benign_fpr_hard_block']*100:5.2f}% "
            f"OOB={arm_metrics['A8'][sd]['oob_holds_per_1k_clean_benign']:5.1f} r={arm_metrics['A8'][sd]['n_compiled_rules']:2d} | "
            f"4D DWR={arm_metrics['A8_tiered_4d'][sd]['dwr']:.4f} OOB={arm_metrics['A8_tiered_4d'][sd]['oob_holds_per_1k_clean_benign']:5.1f} | "
            f"enum+ FPR={arm_metrics['A_enum_plus'][sd]['spurious_benign_fpr_hard_block']*100:5.2f}%",
            flush=True,
        )

        if sd in gem_seeds:
            g_dist = s1.Phase6LLMDistiller(
                arm_id="A8_BPIC6B_GEM", seed=sd, provider="gemini", model_id="gemini-4-helium",
                thinking_mode="LOW", reasoning_effort="LOW", max_tokens=4096,
                use_cegis=True, use_cert_gate=True,
                cache_path=runs_dir / f"arm_A8_bpic6b_gem_seed_{sd}.jsonl",
                raw_dir=runs_dir / "raw" / f"A8_bpic6b_gem_s{sd}",
            )
            gem_metrics[sd] = _run_10wave_calibrated_arm(sctx, arm_salt=8, llm_distiller=g_dist, use_qt=True, use_tiered_cb=False, **kw)["metrics"]
            print(
                f"    [GEMINI s={sd}] DWR={gem_metrics[sd]['dwr']:.4f} L0={gem_metrics[sd]['l0_attack_offload']:.3f} "
                f"SpurFPR={gem_metrics[sd]['spurious_benign_fpr_hard_block']*100:5.2f}% OOB={gem_metrics[sd]['oob_holds_per_1k_clean_benign']:5.1f} r={gem_metrics[sd]['n_compiled_rules']:2d}",
                flush=True,
            )

    # Aggregate 10-seed metrics
    mkeys = ("dwr", "money_at_risk_eur", "l0_attack_offload", "spurious_benign_fpr_hard_block", "real_policy_exception_hit_rate", "oob_holds_per_1k_clean_benign", "n_compiled_rules", "max_single_rule_flips")
    agg_10: Dict[str, Any] = {}
    for ak in arm_keys:
        agg_10[ak] = {}
        for mk in mkeys:
            arr = np.array([float(arm_metrics[ak][sd].get(mk, 0.0)) for sd in seeds_10], dtype=np.float64)
            agg_10[ak][mk] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}
        agg_10[ak]["all_flip_bounds_ok"] = all(bool(arm_metrics[ak][sd]["flip_bound_satisfied"]) for sd in seeds_10)

    # Exact 2^10 = 1,024 sign-flip permutation tests + Holm-Bonferroni + 10-cluster bootstrap 95% CIs
    cmps = [k for k in arm_keys if k not in ("A8", "A8_tiered_4d")]
    stat_fields = ("dwr", "money_at_risk_eur", "spurious_benign_fpr_hard_block", "real_policy_exception_hit_rate", "l0_attack_offload", "oob_holds_per_1k_clean_benign")
    stats_10: Dict[str, Any] = {}
    raw_ps: Dict[str, Dict[str, float]] = {mf: {} for mf in stat_fields}
    for ck in cmps:
        nm = f"A8_vs_{ck}"
        stats_10[nm] = {}
        for mf in stat_fields:
            diffs = np.array([float(arm_metrics["A8"][sd][mf]) - float(arm_metrics[ck][sd][mf]) for sd in seeds_10], dtype=np.float64)
            pv = _exact_sign_flip_p_10(diffs)
            raw_ps[mf][nm] = pv
            stats_10[nm][f"delta_{mf}"] = {
                "diff_mean": round(float(diffs.mean()), 4),
                "cluster_boot_95ci": _cluster_boot_ci_10(diffs, seed=20260602 + len(ck)),
                "exact_sign_flip_p_2pow10": round(pv, 6),
            }
    for mf in stat_fields:
        hm = _holm_bonferroni(raw_ps[mf])
        for nm, adj in hm.items():
            stats_10[nm][f"delta_{mf}"]["p_holm"] = adj

    gem_agg = {
        mk: {"mean": round(float(np.mean([float(gem_metrics[sd][mk]) for sd in gem_seeds])), 4), "std": round(float(np.std([float(gem_metrics[sd][mk]) for sd in gem_seeds], ddof=1)), 4)}
        for mk in mkeys
    }

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "protocol_freeze_file": "phase6_scale/PROTOCOL_FREEZE_PHASE6B.json",
        "selected_l1_calibrator_1se_jan_feb": chosen_cal,
        "pre_registered_targets_check": {
            "A8_oob_le_200": agg_10["A8"]["oob_holds_per_1k_clean_benign"]["mean"] <= 200.0,
            "A8_dwr_ge_095": agg_10["A8"]["dwr"]["mean"] >= 0.95,
            "A8_4d_oob_le_200": agg_10["A8_tiered_4d"]["oob_holds_per_1k_clean_benign"]["mean"] <= 200.0,
            "A8_4d_dwr_ge_095": agg_10["A8_tiered_4d"]["dwr"]["mean"] >= 0.95,
        },
        "n_seeds": len(seeds_10),
        "seeds": seeds_10,
        "aggregate_10seed": agg_10,
        "exact_2pow10_stats_vs_A8": stats_10,
        "cross_family_gemini_3seed": {"seeds": gem_seeds, "aggregate": gem_agg, "per_seed": {str(sd): {k: gem_metrics[sd][k] for k in mkeys} for sd in gem_seeds}},
        "per_seed_key_metrics": {ak: {str(sd): {k: arm_metrics[ak][sd][k] for k in mkeys} for sd in seeds_10} for ak in arm_keys},
    }
    out_path = results_dir / "phase6b_bpic2019_calibrated_10seed.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[6B-2 COMPLETE] Saved -> {out_path.name} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

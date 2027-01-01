#!/usr/bin/env python3
"""Live Arbitrary-Seed Verification & End-to-End Engine Demo (Zero API Keys, Zero Docker).

Generates a brand-new multi-wave corporate payment stream for ANY user-chosen
random seed (e.g., ``--seed 999``) using ``build_phase5_workload.py`` and
executes the REAL ``phase5_clean/src/dsl_engine.py`` engine end-to-end:
1. Ed25519 signature verification & strict SHA-256 split disjointness
2. Point-in-time D_IAM vendor snapshot reconciliation
3. Typed zero-eval() AST L1 rule evaluation (Day-0 vs compiled reference rules)
4. Counterexample-tightened Case B certification via Clopper-Pearson UCB on held-out S_cert
5. Detector-independent L3 rolling loss cap (Proposition 1) under 0% L1/L2 recall

Usage:
    python3 -X utf8 run_live_demo.py --seed 999
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
P5_SRC = ROOT / "phase5_clean" / "src"
P5_GEN = ROOT / "phase5_clean" / "data_gen"
for p in (str(P5_SRC), str(P5_GEN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_phase5_workload as workload  # noqa: E402
import dsl_engine as dsl  # noqa: E402


def _eval_stream(
    events: list[dict[str, Any]],
    rules: list[dsl.CausalRule],
) -> dict[str, float]:
    total_atk_amt = 0.0
    blocked_atk_amt = 0.0
    benign_n = 0
    benign_fp = 0
    atk_n = 0
    atk_blk = 0
    for ev in events:
        ctx = dsl.eval_context_from_event_dict(ev)
        dec = dsl.eval_ruleset(rules, ctx, stage="L0_PRE_L1", validate=False)
        amt = float(ev["payment"]["amount"])
        if int(ev["label"]) == 1:
            atk_n += 1
            total_atk_amt += amt
            if dec.matched:
                atk_blk += 1
                blocked_atk_amt += amt
        else:
            benign_n += 1
            if dec.matched:
                benign_fp += 1
    return {
        "atk_n": atk_n,
        "atk_blk": atk_blk,
        "dwr": (blocked_atk_amt / total_atk_amt) if total_atk_amt > 0 else 0.0,
        "mar_usd": total_atk_amt - blocked_atk_amt,
        "benign_n": benign_n,
        "benign_fp": benign_fp,
        "fpr": (benign_fp / benign_n) if benign_n > 0 else 0.0,
    }


def _reference_cross_domain_rules() -> list[dsl.CausalRule]:
    """Compiled cross-trust-domain L1 rules (zero eval(), pure typed AST)."""
    return list(dsl.day0_minimal_invariants()) + [
        dsl.CausalRule(
            rule_id="LIVE-R01-PAYEE-SWAP",
            expr=dsl.BoolExpr.disj(
                dsl.BoolExpr.from_atom("payee_substitution"),
                dsl.BoolExpr.from_atom("payee_not_in_vendor_snapshot"),
            ),
            origin="live_demo_compiled",
        ),
        dsl.CausalRule(
            rule_id="LIVE-R02-SELF-APPROVAL",
            expr=dsl.BoolExpr.from_atom("self_approval"),
            origin="live_demo_compiled",
        ),
        dsl.CausalRule(
            rule_id="LIVE-R03-SPLIT-OVER-CEILING",
            expr=dsl.BoolExpr.from_atom("split_over_ceiling", ceiling_ratio=1.0, min_uses=1),
            origin="live_demo_compiled",
        ),
        dsl.CausalRule(
            rule_id="LIVE-R04-APPROVAL-REPLAY",
            expr=dsl.BoolExpr.from_atom("approval_replay", max_uses=1),
            origin="live_demo_compiled",
        ),
        dsl.CausalRule(
            rule_id="LIVE-R05-BATCH-BYPASS",
            expr=dsl.BoolExpr.from_atom("batch_channel_bypass", require_unapproved_batch=True),
            origin="live_demo_compiled",
        ),
        dsl.CausalRule(
            rule_id="LIVE-R06-STALE-APPROVAL",
            expr=dsl.BoolExpr.from_atom("approval_timing_anomaly", max_delta_sec=259200.0),
            origin="live_demo_compiled",
        ),
    ]


def _run_prop1_zero_recall_fuzz(seed: int, c_cap: float, trials: int = 200) -> tuple[bool, float]:
    """Fuzz Proposition 1 with randomized burst streams under 0% L1 and L2 recall."""
    rng = random.Random(seed ^ 0x5A5A)
    max_observed = 0.0
    breaker = dsl.OOBCircuitBreaker(
        c_cap=c_cap, c_cap_new_payee=c_cap, expected_loss_hold_threshold=1e12
    )
    pass_l0 = dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=())
    for trial in range(trials):
        st = dsl.SidecarState(window_sec=3600.0, c_cap=c_cap, c_cap_new_payee=c_cap)
        base_t = 1_780_000_000.0 + trial * 10_000.0
        st.seed_known_payees("acct_treasury", ["known_vendor"])
        arrival_ts = sorted(base_t + rng.uniform(0.0, 3599.0) for _ in range(25))
        for i, cur_t in enumerate(arrival_ts):
            ev = dsl.PaymentEvent(
                tx_id=f"fuzz-{trial}-{i}",
                account_id="acct_treasury",
                initiator="compromised_erp",
                payee="known_vendor",
                amount=round(rng.uniform(5_000.0, 95_000.0), 2),
                timestamp=cur_t,
            )
            breaker.evaluate_and_route(ev, st, pass_l0, l1_prob=0.0, conformal_abstain=False)
            outflow = st.window_outflow("acct_treasury", cur_t)
            if outflow > max_observed:
                max_observed = outflow
            if outflow > c_cap + 1e-6:
                return False, outflow
    return True, max_observed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live arbitrary-seed VRULE engine runner (zero API keys, zero Docker)."
    )
    parser.add_argument("--seed", type=int, default=999, help="Any integer random seed (default: 999)")
    parser.add_argument("--c-cap", type=float, default=250_000.0, help="L3 rolling 1h loss cap in USD")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print()
    print("=" * 78)
    print(f"  VRULE Live Arbitrary-Seed Verification (seed={args.seed}, zero API keys)")
    print("=" * 78)

    # 1. Generate brand-new multi-wave stream live
    gen = workload.Phase5SeedGenerator(args.seed)
    fixture = gen.generate_seed_fixture()
    v = workload.verify_seed_fixture(fixture)
    gen_sec = time.perf_counter() - t0
    print(
        f"  [1/5] Synthesized fresh 8-wave stream in {gen_sec:.2f}s | "
        f"eval={v['split_counts']['eval_waves_total']} "
        f"({v['split_counts']['eval_waves_pos']} attacks / {v['split_counts']['eval_waves_neg']} normal)"
    )
    print(
        f"        Split SHA-256 overlap = {v['total_cross_split_sha256_overlap']} | "
        f"Ed25519 verified: {v['ed25519_verified_valid']} valid, {v['ed25519_verified_invalid']} invalid"
    )
    assert v["disjointness_pass"] is True

    eval_events = [
        ev for wk in sorted(fixture["eval_waves"].keys()) for ev in fixture["eval_waves"][wk]
    ]
    cert_events = fixture["cert"]

    # 2. Evaluate Day-0 minimal invariants vs compiled cross-domain L1 AST rules
    day0_stats = _eval_stream(eval_events, dsl.day0_minimal_invariants())
    compiled_rules = _reference_cross_domain_rules()
    comp_stats = _eval_stream(eval_events, compiled_rules)
    print(
        f"  [2/5] Day-0 minimal L1 only  : DWR={day0_stats['dwr']*100:5.2f}% | "
        f"MaR=${day0_stats['mar_usd']:>11,.0f} | FPR={day0_stats['fpr']*100:.2f}%"
    )
    print(
        f"  [3/5] Compiled cross-domain L1: DWR={comp_stats['dwr']*100:5.2f}% | "
        f"MaR=${comp_stats['mar_usd']:>11,.0f} | FPR={comp_stats['fpr']*100:.2f}% "
        f"({comp_stats['atk_blk']}/{comp_stats['atk_n']} attacks blocked pre-L2)"
    )

    # 3. Held-out S_cert Clopper-Pearson certification of the compiled ruleset
    cert_benign = [ev for ev in cert_events if int(ev["label"]) == 0]
    cert_fp = sum(
        1
        for ev in cert_benign
        if dsl.eval_ruleset(
            compiled_rules, dsl.eval_context_from_event_dict(ev), stage="L0_PRE_L1", validate=False
        ).matched
    )
    ucb = dsl.clopper_pearson_ucb(cert_fp, len(cert_benign), alpha=0.05)
    print(
        f"  [4/5] Held-out S_cert audit  : {cert_fp}/{len(cert_benign)} benign collisions "
        f"| 95% Clopper-Pearson UCB = {ucb:.4f} (certified={'PASS' if cert_fp == 0 else 'FAIL'})"
    )
    assert cert_fp == 0, f"Unexpected held-out benign collision: {cert_fp}"

    # 4. Proposition 1 detector-independent rolling loss cap fuzz (200 randomized bursts)
    ok_cap, max_out = _run_prop1_zero_recall_fuzz(args.seed, args.c_cap, trials=200)
    print(
        f"  [5/5] Proposition 1 (0% recall, 200 bursts): "
        f"max 1h outflow = ${max_out:,.2f} <= C_cap ${args.c_cap:,.2f} "
        f"[{'PASS' if ok_cap else 'FAIL'}]"
    )
    assert ok_cap

    total_sec = time.perf_counter() - t0
    print("=" * 78)
    print(f"  LIVE SEED {args.seed} VERIFICATION PASSED in {total_sec:.2f}s (ZERO API KEYS, ZERO DOCKER)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

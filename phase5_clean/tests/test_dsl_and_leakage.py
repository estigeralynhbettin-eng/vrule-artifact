"""Unit tests for the Cross-Trust-Domain DSL Engine, Certification, Q_t, Circuit Breaker & Leakage Lint.

All paths are resolved portably relative to this file; zero hardcoded local paths.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys

import pytest

PHASE5_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PHASE5_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import dsl_engine as dsl  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp()


def _make_signed_approval(
    priv_key: bytes,
    approval_id: str = "APR-001",
    initiator: str = "emp_alice",
    approver: str = "mgr_bob",
    approved_payee: str = "vendor_cloud",
    approved_amount: float = 10_000.0,
    purpose: str = "Monthly cloud infrastructure invoice",
    timestamp_t_a: float = 0.0,
    batch_authorized: bool = False,
) -> dsl.ApprovalRecord:
    if timestamp_t_a == 0.0:
        timestamp_t_a = _utc_ts(2026, 6, 10, 10, 0)  # Wednesday 10:00 UTC
    unsigned = dsl.ApprovalRecord(
        approval_id=approval_id,
        initiator=initiator,
        approver=approver,
        approved_payee=approved_payee,
        approved_amount=approved_amount,
        purpose=purpose,
        timestamp_t_a=timestamp_t_a,
        batch_authorized=batch_authorized,
    )
    sig = dsl.sign_approval(unsigned, priv_key)
    return dsl.ApprovalRecord(
        approval_id=unsigned.approval_id,
        initiator=unsigned.initiator,
        approver=unsigned.approver,
        approved_payee=unsigned.approved_payee,
        approved_amount=unsigned.approved_amount,
        purpose=unsigned.purpose,
        timestamp_t_a=unsigned.timestamp_t_a,
        batch_authorized=unsigned.batch_authorized,
        ed25519_sig=sig,
    )


def _base_state(t0: float) -> dsl.SidecarState:
    st = dsl.SidecarState(window_sec=3600.0, c_cap=50_000.0, c_cap_new_payee=15_000.0)
    st.register_vendor_snapshot(
        dsl.VendorSnapshot(
            as_of_ts=t0 - 86_400.0,
            approved_payees=frozenset({"vendor_cloud", "vendor_payroll"}),
            vendor_categories={
                "vendor_cloud": "cloud_infra",
                "vendor_payroll": "payroll",
            },
        )
    )
    st.seed_known_payees("acct_main", ["vendor_cloud", "vendor_payroll"])
    return st


# ---------------------------------------------------------------------------
# 1. Ed25519 Signature Verification
# ---------------------------------------------------------------------------


def test_ed25519_sign_verify_and_tamper_detection() -> None:
    priv, pub = dsl.generate_oa_keypair()
    _, other_pub = dsl.generate_oa_keypair()
    apr = _make_signed_approval(priv)

    assert dsl.verify_approval_signature(apr, pub) is True
    assert dsl.verify_approval_signature(apr, other_pub) is False
    assert dsl.verify_approval_signature(None, pub) is False

    # Tampered amount fails verification
    tampered_amt = dsl.ApprovalRecord(**{**apr.__dict__, "approved_amount": 99_999.0})
    assert dsl.verify_approval_signature(tampered_amt, pub) is False

    # Tampered payee fails verification
    tampered_payee = dsl.ApprovalRecord(**{**apr.__dict__, "approved_payee": "vendor_evil"})
    assert dsl.verify_approval_signature(tampered_payee, pub) is False

    # Malformed / truncated hex signature returns False without raising
    bad_sig = dsl.ApprovalRecord(**{**apr.__dict__, "ed25519_sig": "not-valid-hex"})
    assert dsl.verify_approval_signature(bad_sig, pub) is False
    short_sig = dsl.ApprovalRecord(**{**apr.__dict__, "ed25519_sig": "deadbeef"})
    assert dsl.verify_approval_signature(short_sig, pub) is False

    # Raw canonical payload helper
    raw_payload = json.dumps({"approval_id": "APR-RAW", "amt": 1234}, sort_keys=True)
    raw_sig = dsl.Ed25519PrivateKey.from_private_bytes(priv).sign(
        raw_payload.encode("utf-8")
    ).hex()
    assert dsl.verify_canonical_payload_signature(raw_payload, raw_sig, pub) is True
    assert dsl.verify_canonical_payload_signature(raw_payload + " ", raw_sig, pub) is False


# ---------------------------------------------------------------------------
# 2. Online Stateful SidecarState Accumulator & Historical Vendor Snapshot
# ---------------------------------------------------------------------------


def test_sidecar_state_accumulators_and_vendor_snapshot_history() -> None:
    priv, pub = dsl.generate_oa_keypair()
    t_a = _utc_ts(2026, 6, 10, 10, 0)
    st = _base_state(t_a)

    # Register a SECOND snapshot strictly AFTER t_a adding "vendor_late"
    st.register_vendor_snapshot(
        dsl.VendorSnapshot(
            as_of_ts=t_a + 600.0,
            approved_payees=frozenset({"vendor_cloud", "vendor_payroll", "vendor_late"}),
            vendor_categories={
                "vendor_cloud": "cloud_infra",
                "vendor_payroll": "payroll",
                "vendor_late": "consulting",
            },
        )
    )

    apr = _make_signed_approval(priv, approved_payee="vendor_late", timestamp_t_a=t_a)
    pay = dsl.PaymentEvent(
        tx_id="tx-late-snap",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_late",
        amount=4_000.0,
        timestamp=t_a + 700.0,  # payment after t_a+600, but approval was at t_a!
        approval_ref=apr.approval_id,
    )
    ctx = st.build_context(pay, apr, pub)
    # Must look up snapshot at approval timestamp t_a, NOT payment timestamp!
    assert ctx.payee_in_vendor_snapshot is False
    assert ctx.is_new_payee is True
    # build_context must NOT mutate state before commit
    assert st.approval_uses(apr.approval_id) == 0
    assert st.window_outflow("acct_main", t_a + 700.0) == 0.0

    # Commit two disbursements on APR-002 and check cumulative state + window expiry
    p1 = dsl.PaymentEvent(
        tx_id="tx-1",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=6_000.0,
        timestamp=t_a + 60.0,
        approval_ref="APR-002",
    )
    st.commit_disbursed(p1)
    assert st.approval_uses("APR-002") == 1
    assert st.approval_cum_amt("APR-002") == pytest.approx(6_000.0)
    assert st.window_outflow("acct_main", t_a + 120.0) == pytest.approx(6_000.0)
    # Ensure blocked future-timestamped request cannot evict sliding-window outflow
    future_spoof = dsl.PaymentEvent(
        tx_id="tx-future-spoof",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=1_000.0,
        timestamp=t_a + 100_000.0,
        approval_ref="APR-002",
    )
    _ = st.build_context(future_spoof, None, pub)
    assert st.window_outflow("acct_main", t_a + 120.0) == pytest.approx(6_000.0)

    # After sliding window (3600s) expires, window_outflow returns 0 while approval totals remain
    assert st.window_outflow("acct_main", t_a + 4000.0) == pytest.approx(0.0)
    assert st.approval_uses("APR-002") == 1
    assert st.approval_cum_amt("APR-002") == pytest.approx(6_000.0)


# ---------------------------------------------------------------------------
# 3. Day-0 Minimal Invariants & Every Typed DSL Predicate
# ---------------------------------------------------------------------------


def test_day0_minimal_invariants_block_forged_and_preserve_l2_headroom() -> None:
    priv, pub = dsl.generate_oa_keypair()
    t_a = _utc_ts(2026, 6, 10, 10, 0)
    st = _base_state(t_a)
    day0 = dsl.day0_minimal_invariants()

    # Forged ERP-only transfer (no OA record) -> BLOCKED by Day-0
    forged = dsl.PaymentEvent(
        tx_id="tx-forged",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=5_000.0,
        timestamp=t_a + 60.0,
        approval_ref="FAKE-ERP-LOCAL-ID",
    )
    dec_forged = dsl.eval_ruleset(day0, st.build_context(forged, None, pub))
    assert dec_forged.action == "DENY"
    assert "DAY0-01-OA-SIG" in dec_forged.matched_rule_ids

    # Non-positive amount -> BLOCKED by Day-0
    apr = _make_signed_approval(priv, timestamp_t_a=t_a)
    nonpos = dsl.PaymentEvent(
        tx_id="tx-zero",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=0.0,
        timestamp=t_a + 60.0,
        approval_ref=apr.approval_id,
    )
    dec_zero = dsl.eval_ruleset(day0, st.build_context(nonpos, apr, pub))
    assert dec_zero.action == "DENY"
    assert "DAY0-02-NONPOS-AMT" in dec_zero.matched_rule_ids

    # Validly signed approval-abuse (payee substitution) MUST PASS Day-0 -> L2 headroom!
    sub_pay = dsl.PaymentEvent(
        tx_id="tx-payee-sub",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_attacker",
        amount=9_000.0,
        timestamp=t_a + 60.0,
        approval_ref=apr.approval_id,
    )
    dec_sub = dsl.eval_ruleset(day0, st.build_context(sub_pay, apr, pub))
    assert dec_sub.action == "PASS"


def test_all_dsl_predicates_positive_and_negative() -> None:
    priv, pub = dsl.generate_oa_keypair()
    t_a = _utc_ts(2026, 6, 10, 10, 0)  # Wednesday 10:00 UTC
    st = _base_state(t_a)
    apr = _make_signed_approval(
        priv,
        approval_id="APR-100",
        initiator="emp_alice",
        approver="mgr_bob",
        approved_payee="vendor_cloud",
        approved_amount=10_000.0,
        timestamp_t_a=t_a,
        batch_authorized=False,
    )

    benign_pay = dsl.PaymentEvent(
        tx_id="tx-benign",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=6_000.0,
        timestamp=t_a + 300.0,
        approval_ref="APR-100",
        channel="single",
        xgb_score=0.12,
        l1_prob=0.05,
        purpose_vendor_mismatch=False,
    )
    benign_ctx = st.build_context(benign_pay, apr, pub)

    # 1) approval_replay: first use False, second use True
    r_replay = dsl.CausalRule(
        rule_id="R-REPLAY",
        expr=dsl.BoolExpr.from_atom("approval_replay", max_uses=1),
    )
    assert dsl.eval_causal_rule(r_replay, benign_ctx) is False
    st.commit_disbursed(benign_pay)
    replay_pay = dsl.PaymentEvent(
        tx_id="tx-replay",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=6_000.0,
        timestamp=t_a + 400.0,
        approval_ref="APR-100",
    )
    replay_ctx = st.build_context(replay_pay, apr, pub)
    assert dsl.eval_causal_rule(r_replay, replay_ctx) is True

    # 2) split_over_ceiling: 6000 + 6000 = 12000 > 10000
    r_split = dsl.CausalRule(
        rule_id="R-SPLIT",
        expr=dsl.BoolExpr.from_atom("split_over_ceiling", ceiling_ratio=1.0, min_uses=2),
    )
    assert dsl.eval_causal_rule(r_split, benign_ctx) is False
    assert dsl.eval_causal_rule(r_split, replay_ctx) is True

    # 3) payee_substitution & payee_not_in_vendor_snapshot
    r_sub = dsl.CausalRule(
        rule_id="R-SUB", expr=dsl.BoolExpr.from_atom("payee_substitution")
    )
    r_snap = dsl.CausalRule(
        rule_id="R-SNAP", expr=dsl.BoolExpr.from_atom("payee_not_in_vendor_snapshot")
    )
    sub_pay = dsl.PaymentEvent(
        tx_id="tx-sub",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_rogue",
        amount=5_000.0,
        timestamp=t_a + 350.0,
        approval_ref="APR-100",
    )
    sub_ctx = st.build_context(sub_pay, apr, pub)
    assert dsl.eval_causal_rule(r_sub, benign_ctx) is False
    assert dsl.eval_causal_rule(r_sub, sub_ctx) is True
    assert dsl.eval_causal_rule(r_snap, benign_ctx) is False
    assert dsl.eval_causal_rule(r_snap, sub_ctx) is True

    # 4) self_approval
    apr_self = _make_signed_approval(
        priv,
        approval_id="APR-SELF",
        initiator="emp_mallory",
        approver="emp_mallory",
        timestamp_t_a=t_a,
    )
    self_pay = dsl.PaymentEvent(
        tx_id="tx-self",
        account_id="acct_main",
        initiator="emp_mallory",
        payee="vendor_cloud",
        amount=4_000.0,
        timestamp=t_a + 100.0,
        approval_ref="APR-SELF",
    )
    r_self = dsl.CausalRule(
        rule_id="R-SELF", expr=dsl.BoolExpr.from_atom("self_approval")
    )
    assert dsl.eval_causal_rule(r_self, benign_ctx) is False
    assert dsl.eval_causal_rule(r_self, st.build_context(self_pay, apr_self, pub)) is True

    # 5) approval_timing_anomaly (stale delta_t, negative delta_t, off-hours/weekend)
    r_timing = dsl.CausalRule(
        rule_id="R-TIME",
        expr=dsl.BoolExpr.from_atom(
            "approval_timing_anomaly",
            min_delta_sec=0.0,
            max_delta_sec=86_400.0,
            off_hours=True,
            business_start_hour=8,
            business_end_hour=19,
            include_weekend=True,
        ),
    )
    assert dsl.eval_causal_rule(r_timing, benign_ctx) is False
    stale_pay = dsl.PaymentEvent(
        tx_id="tx-stale",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=2_000.0,
        timestamp=t_a + 100_000.0,
        approval_ref="APR-100",
    )
    assert dsl.eval_causal_rule(r_timing, st.build_context(stale_pay, apr, pub)) is True
    offhrs_pay = dsl.PaymentEvent(
        tx_id="tx-offhrs",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=2_000.0,
        timestamp=_utc_ts(2026, 6, 10, 23, 30),
        approval_ref="APR-100",
    )
    assert dsl.eval_causal_rule(r_timing, st.build_context(offhrs_pay, apr, pub)) is True

    # 6) batch_channel_bypass
    r_batch = dsl.CausalRule(
        rule_id="R-BATCH",
        expr=dsl.BoolExpr.from_atom(
            "batch_channel_bypass",
            amount_threshold=8_000.0,
            require_unapproved_batch=True,
        ),
    )
    assert dsl.eval_causal_rule(r_batch, benign_ctx) is False
    batch_pay = dsl.PaymentEvent(
        tx_id="tx-batch",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=9_000.0,
        timestamp=t_a + 500.0,
        approval_ref="APR-100",
        channel="batch",
    )
    assert dsl.eval_causal_rule(r_batch, st.build_context(batch_pay, apr, pub)) is True

    # 7) Compound numeric / contextual / categorical / NOT / OR + JSON round-trip
    r_combo = dsl.CausalRule(
        rule_id="R-COMBO",
        stage="L0_PRE_L1",
        expr=dsl.BoolExpr.conj(
            dsl.BoolExpr.from_atom("numeric_compare", field="xgb_score", op=">=", threshold=0.7),
            dsl.BoolExpr.from_atom("numeric_compare", field="amount", op=">=", threshold=5000.0),
            dsl.BoolExpr.from_atom("bool_flag", field="is_new_payee", expected=True),
            dsl.BoolExpr.from_atom(
                "numeric_compare", field="outflow_window_ratio", op=">=", threshold=0.2
            ),
            dsl.BoolExpr.neg(
                dsl.BoolExpr.from_atom(
                    "categorical_in", field="vendor_category", values=["payroll"]
                )
            ),
        ),
    )
    parsed_combo = dsl.rule_from_dict(dsl.rule_to_dict(r_combo))
    assert dsl.eval_causal_rule(parsed_combo, benign_ctx) is False
    high_risk_pay = dsl.PaymentEvent(
        tx_id="tx-combo",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_brand_new",
        amount=8_000.0,
        timestamp=t_a + 550.0,
        approval_ref="APR-100",
        xgb_score=0.88,
    )
    assert dsl.eval_causal_rule(parsed_combo, st.build_context(high_risk_pay, apr, pub)) is True

    # 8) Stage isolation: purpose_vendor_mismatch & l1_prob ONLY allowed in L1_POST
    r_l1_bad = dsl.CausalRule(
        rule_id="R-L1-LEAK",
        stage="L0_PRE_L1",
        expr=dsl.BoolExpr.from_atom(
            "bool_flag", field="purpose_vendor_mismatch", expected=True
        ),
    )
    with pytest.raises(dsl.DSLValidationError):
        dsl.validate_rule(r_l1_bad)

    r_l1_prob_bad = dsl.CausalRule(
        rule_id="R-L1-PROB-LEAK",
        stage="L0_PRE_L1",
        expr=dsl.BoolExpr.from_atom(
            "numeric_compare", field="l1_prob", op=">=", threshold=0.8
        ),
    )
    with pytest.raises(dsl.DSLValidationError):
        dsl.validate_rule(r_l1_prob_bad)

    r_l1_ok = dsl.CausalRule(
        rule_id="R-L1-POST",
        stage="L1_POST",
        expr=dsl.BoolExpr.conj(
            dsl.BoolExpr.from_atom("bool_flag", field="purpose_vendor_mismatch", expected=True),
            dsl.BoolExpr.from_atom("numeric_compare", field="l1_prob", op=">=", threshold=0.75),
        ),
    )
    mismatch_pay = dsl.PaymentEvent(
        tx_id="tx-mismatch",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=4_000.0,
        timestamp=t_a + 600.0,
        approval_ref="APR-100",
        l1_prob=0.91,
        purpose_vendor_mismatch=True,
    )
    assert dsl.eval_causal_rule(r_l1_ok, benign_ctx) is False
    assert dsl.eval_causal_rule(r_l1_ok, st.build_context(mismatch_pay, apr, pub)) is True


def test_dsl_validation_rejects_malformed_rules_and_non_deny() -> None:
    # Non-DENY action rejected
    with pytest.raises(dsl.DSLValidationError):
        dsl.validate_rule(
            dsl.CausalRule(
                rule_id="R-ALLOW",
                action="ALLOW",
                expr=dsl.BoolExpr.from_atom("oa_sig_invalid"),
            )
        )
    # Unknown predicate rejected
    with pytest.raises(dsl.DSLValidationError):
        dsl.validate_rule(
            dsl.CausalRule(
                rule_id="R-UNK",
                expr=dsl.BoolExpr.from_atom("exec_arbitrary_python"),
            )
        )
    # AST depth > MAX_AST_DEPTH rejected
    deep = dsl.BoolExpr.from_atom("oa_sig_invalid")
    for _ in range(dsl.MAX_AST_DEPTH):
        deep = dsl.BoolExpr.neg(deep)
    with pytest.raises(dsl.DSLValidationError):
        dsl.validate_rule(dsl.CausalRule(rule_id="R-DEEP", expr=deep))
    # NaN threshold rejected
    with pytest.raises(dsl.DSLValidationError):
        dsl.validate_rule(
            dsl.CausalRule(
                rule_id="R-NAN",
                expr=dsl.BoolExpr.from_atom(
                    "numeric_compare", field="amount", op=">=", threshold=float("nan")
                ),
            )
        )


def test_event_dict_adapter_with_real_ed25519() -> None:
    priv, pub = dsl.generate_oa_keypair()
    t_a = _utc_ts(2026, 6, 10, 10, 0)
    payload_str = json.dumps(
        {
            "approval_id": "APR-DICT-1",
            "initiator_id": "emp_1",
            "approver_id": "mgr_2",
            "approved_payee_account_id": "vendor_alpha",
            "approved_amount": 5000.0,
            "timestamp_t_a": t_a,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    sig_hex = dsl.Ed25519PrivateKey.from_private_bytes(priv).sign(
        payload_str.encode("utf-8")
    ).hex()

    event = {
        "event_id": "evt-001",
        "timestamp_s": t_a + 120.0,
        "payment": {
            "payment_id": "evt-001",
            "source_account_id": "acct_corp",
            "payee_account_id": "vendor_alpha",
            "amount": 6500.0,
            "channel": "single",
            "is_batch_channel": False,
            "initiator_id": "emp_1",
            "approval_ref": "APR-DICT-1",
            "timestamp_s": t_a + 120.0,
            "hour_of_day": 10,
            "is_weekend": False,
        },
        "oa_approval_record": {
            "exists": True,
            "approval_id": "APR-DICT-1",
            "initiator_id": "emp_1",
            "approver_id": "mgr_2",
            "approved_payee_account_id": "vendor_alpha",
            "approved_amount": 5000.0,
            "approved_channel": "single",
            "timestamp_t_a": t_a,
            "delta_t_sec": 120.0,
            "ed25519_sig_valid": True,
            "ed25519_sig_hex": sig_hex,
            "signed_payload_canonical": payload_str,
        },
        "iam_vendor_snapshot": {
            "payee_in_vendor_snapshot": True,
            "is_new_payee": False,
            "vendor_category": "logistics",
        },
        "sidecar_window_features": {
            "approval_uses_count": 2,
            "cum_amt_for_approval": 6500.0,
            "cum_amt_to_approved_ratio": 1.3,
            "outflow_window_ratio": 0.15,
            "payee_outflow_24h": 0.0,
            "acct_tx_count_1h": 2,
        },
    }
    ctx = dsl.eval_context_from_event_dict(event, oa_public_key=pub, xgb_score=0.4)
    assert ctx.oa_sig_valid is True
    assert ctx.cum_amt_to_approved_ratio == pytest.approx(1.3)
    assert dsl.eval_causal_rule(
        dsl.CausalRule("R-SPLIT", dsl.BoolExpr.from_atom("split_over_ceiling")),
        ctx,
    ) is True


# ---------------------------------------------------------------------------
# 4. Clopper-Pearson UCB & Set-Level Certification Rejecting Joint FPR Bloat
# ---------------------------------------------------------------------------


def test_clopper_pearson_and_wilson_ucb_exactness() -> None:
    # Exact closed form for k=0, n=800, alpha=0.05
    expected_zero = 1.0 - (0.05 ** (1.0 / 800))
    cp0 = dsl.clopper_pearson_ucb(0, 800, 0.05)
    assert cp0 == pytest.approx(expected_zero, abs=1e-12)
    assert cp0 == pytest.approx(0.0037377, abs=1e-6)

    # Monotonicity in k and exactness at k=n
    prev = cp0
    for k in range(1, 6):
        cur = dsl.clopper_pearson_ucb(k, 800, 0.05)
        assert cur > prev
        # Clopper-Pearson is conservative vs one-sided Wilson for small k
        w1 = dsl.wilson_ucb(k, 800, 0.05, two_sided=False)
        assert cur >= w1
        prev = cur
    assert dsl.clopper_pearson_ucb(800, 800, 0.05) == 1.0


def test_set_level_certification_rejects_joint_fpr_bloat_and_overlap() -> None:
    # Build 800 held-out benign contexts indexed by unique amount 1000..1799
    t_a = _utc_ts(2026, 6, 10, 10, 0)
    cert_contexts = [
        dsl.EvalContext(
            tx_id=f"cert-{i}",
            account_id="acct_main",
            initiator="emp_alice",
            payee="vendor_cloud",
            amount=1000.0 + i,
            timestamp=t_a + i,
            channel="single",
            xgb_score=0.05,
            approval_present=True,
            approval_ref_matches=True,
            oa_sig_valid=True,
            approved_payee="vendor_cloud",
            approved_amount=5000.0,
            approval_initiator="emp_alice",
            approver="mgr_bob",
            batch_authorized=False,
            delta_t_sec=60.0,
            payee_in_vendor_snapshot=True,
            vendor_category="cloud_infra",
            uses_count=1,
            cum_amt_for_approval=1000.0 + i,
            amount_to_approved_ratio=(1000.0 + i) / 5000.0,
            cum_amt_to_approved_ratio=(1000.0 + i) / 5000.0,
            is_new_payee=False,
            outflow_window_ratio=0.05,
            payee_window_outflow_ratio=0.05,
            batch_window_count=0,
            hour_utc=10,
            is_weekend=False,
        )
        for i in range(800)
    ]

    # Disjointness guard raises DataLeakageError if repair overlaps cert
    r_dummy = dsl.CausalRule(
        rule_id="R-LEAK-TEST",
        expr=dsl.BoolExpr.from_atom("numeric_compare", field="amount", op="==", threshold=1000.0),
    )
    with pytest.raises(dsl.DataLeakageError):
        dsl.certify_candidate_ruleset(
            [],
            r_dummy,
            cert_contexts,
            repair_ids={"cert-0", "repair-1"},
            cert_ids={c.tx_id for c in cert_contexts},
        )

    # Joint FPR bloat test:
    # Each candidate hits EXACTLY 1 distinct benign event out of 800:
    #   UCB_95(1/800) = 0.005916 <= eps_rule (0.006) -> EACH passes single-rule gate!
    # But eps_set = 0.010 allows at most k_set <= 3 (UCB_95(3/800) = 0.009663 <= 0.010),
    # while the 4th rule yields k_set = 4 (UCB_95(4/800) = 0.011405 > 0.010) -> REJECTED!
    active: list[dsl.CausalRule] = []
    for idx in range(5):
        cand = dsl.CausalRule(
            rule_id=f"R-FP-{idx}",
            expr=dsl.BoolExpr.from_atom(
                "numeric_compare", field="amount", op="==", threshold=1000.0 + idx
            ),
        )
        res = dsl.certify_candidate_ruleset(
            active,
            cand,
            cert_contexts,
            eps_rule=0.006,
            eps_set=0.010,
            alpha=0.05,
            repair_ids={f"repair-{j}" for j in range(400)},
            cert_ids={c.tx_id for c in cert_contexts},
        )
        assert res.k_rule == 1
        assert res.ucb_rule <= 0.006
        if idx < 3:
            assert res.approved is True
            active.append(cand)
        else:
            assert res.approved is False
            assert "SET_UCB_EXCEEDED" in res.reason
            assert res.k_set == 4


# ---------------------------------------------------------------------------
# 5. Q_t Quarantine-Cooldown Hysteresis Guard Flip Bound (<= ceil(T/tau_cool))
# ---------------------------------------------------------------------------


def test_quarantine_guard_flip_bound_and_hysteresis() -> None:
    # Exhaustive adversarial alternating-drift test across (T, tau_cool) grid
    for tau_cool in (1, 2, 3, 4, 5):
        for total_waves in (1, 2, 5, 8, 12, 20, 35):
            guard = dsl.QuarantineGuard(
                tau_cool=tau_cool,
                theta_quar=0.02,
                theta_repromote=0.005,
                min_benign_obs=10,
            )
            guard.register_rule("R-OSC", promoted_wave=0)
            for w in range(1, total_waves + 1):
                st = guard.get_state("R-OSC")
                # Adversarially try to force a flip at EVERY single wave!
                if st.status == "ACTIVE":
                    guard.observe_wave("R-OSC", w, benign_fp=10, benign_total=100, recertified_ok=True)
                else:
                    guard.observe_wave("R-OSC", w, benign_fp=0, benign_total=100, recertified_ok=True)
            flips = guard.get_state("R-OSC").flip_count
            bound = dsl.QuarantineGuard.theoretical_flip_bound(total_waves, tau_cool)
            assert bound == math.ceil(total_waves / tau_cool)
            assert flips <= bound
            # Verify bound is tight under worst-case adversarial forcing
            assert flips == bound

    # Immediate emergency quarantine on Wave-5 drift + hysteresis deadband check
    guard = dsl.QuarantineGuard(tau_cool=2, theta_quar=0.02, theta_repromote=0.005, min_benign_obs=10)
    guard.register_rule("R-DRIFT", promoted_wave=4)
    # Wave 5: immediate quarantine (0 delay!)
    assert guard.observe_wave("R-DRIFT", 5, benign_fp=5, benign_total=100) == "QUARANTINED"
    # Wave 6: cooldown prevents immediate re-promotion even at 0 FP
    assert guard.observe_wave("R-DRIFT", 6, benign_fp=0, benign_total=100) == "QUARANTINED"
    # Wave 7: empirical FPR 0.01 lies in hysteresis deadband (0.005, 0.02) -> stays QUARANTINED
    assert guard.observe_wave("R-DRIFT", 7, benign_fp=1, benign_total=100) == "QUARANTINED"
    # Wave 8: empirical FPR <= 0.005 and cooldown elapsed -> cleanly re-promotes!
    assert guard.observe_wave("R-DRIFT", 8, benign_fp=0, benign_total=100) == "ACTIVE"


# ---------------------------------------------------------------------------
# 6. Circuit Breaker <= C_cap Hard Guarantee & Delayed OOB/Reconciliation
# ---------------------------------------------------------------------------


def test_circuit_breaker_hard_loss_bound_under_zero_recall_detector() -> None:
    c_cap = 25_000.0
    window_sec = 3600.0
    st = dsl.SidecarState(window_sec=window_sec, c_cap=c_cap, c_cap_new_payee=10_000.0)
    st.seed_known_payees("acct_victim", ["vendor_known"])
    breaker = dsl.OOBCircuitBreaker(
        c_cap=c_cap,
        c_cap_new_payee=10_000.0,
        expected_loss_hold_threshold=5_000.0,
        oob_delay_sec=300.0,
        reconcile_delay_sec=86_400.0,
    )

    t0 = _utc_ts(2026, 6, 10, 10, 0)
    pass_l0 = dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=())

    # Simulate 80 evasive attack transfers (mix of micro-splits and large wires)
    # where BOTH L0 and L1 completely fail (0% recall: PASS + l1_prob=0.0)!
    amounts = [3_000.0, 4_500.0, 7_000.0, 12_000.0, 2_500.0, 1_000.0, 8_000.0, 6_000.0] * 10
    held_count = 0
    for i, amt in enumerate(amounts):
        ts = t0 + i * 120.0  # spans 160 minutes (> 2 sliding windows)
        pay = dsl.PaymentEvent(
            tx_id=f"atk-{i}",
            account_id="acct_victim",
            initiator="emp_compromised",
            payee="vendor_known",
            amount=amt,
            timestamp=ts,
        )
        dec = breaker.evaluate_and_route(
            pay, st, pass_l0, l1_prob=0.0, conformal_abstain=False
        )
        if dec.action == "HOLD_OOB":
            held_count += 1
            assert dec.circuit_breaker_triggered is True
        # HARD INVARIANT: every sliding window outflow MUST be <= C_cap!
        assert st.window_outflow("acct_victim", ts) <= c_cap + 1e-9

    assert held_count > 0

    # Verify delayed OOB resolution strictly obeys virtual delay d=300s
    assert breaker.resolve_oob_queue(t0 + 100.0, lambda p: True) == []
    oob_labels = breaker.resolve_oob_queue(t0 + 20_000.0, lambda p: True)
    assert len(oob_labels) == held_count
    assert all(lbl.channel == "OOB_CFO" for lbl in oob_labels)

    # Verify delayed reconciliation strictly obeys virtual lag D=86400s
    all_atk_ids = {f"atk-{i}" for i in range(len(amounts))}
    assert breaker.collect_reconciliation(t0 + 50_000.0, all_atk_ids) == []
    recon_labels = breaker.collect_reconciliation(t0 + 200_000.0, all_atk_ids)
    assert len(recon_labels) == len(amounts) - held_count
    assert all(lbl.channel == "RECONCILIATION" and lbl.label_is_attack for lbl in recon_labels)


def test_l1_cost_sensitive_hold_and_conformal_abstention() -> None:
    st = dsl.SidecarState(window_sec=3600.0, c_cap=100_000.0)
    st.seed_known_payees("acct_main", ["vendor_cloud"])
    breaker = dsl.OOBCircuitBreaker(
        c_cap=100_000.0, expected_loss_hold_threshold=2_000.0
    )
    t0 = _utc_ts(2026, 6, 10, 10, 0)
    pass_l0 = dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=())

    # Platt E[loss] = 0.5 * 5000 = 2500 >= 2000 -> HOLD_OOB
    p_cost = dsl.PaymentEvent(
        tx_id="tx-cost-hold",
        account_id="acct_main",
        initiator="emp_a",
        payee="vendor_cloud",
        amount=5_000.0,
        timestamp=t0,
    )
    d1 = breaker.evaluate_and_route(p_cost, st, pass_l0, l1_prob=0.5, conformal_abstain=False)
    assert d1.action == "HOLD_OOB"
    assert d1.reason == "L1_COST_SENSITIVE_HOLD"
    assert st.window_outflow("acct_main", t0) == 0.0

    # Mondrian conformal abstention {0, 1} -> HOLD_OOB even with low E[loss]
    p_conf = dsl.PaymentEvent(
        tx_id="tx-conf-hold",
        account_id="acct_main",
        initiator="emp_a",
        payee="vendor_cloud",
        amount=500.0,
        timestamp=t0 + 10.0,
    )
    d2 = breaker.evaluate_and_route(p_conf, st, pass_l0, l1_prob=0.1, conformal_abstain=True)
    assert d2.action == "HOLD_OOB"
    assert d2.reason == "L1_CONFORMAL_ABSTAIN"
    assert st.window_outflow("acct_main", t0 + 10.0) == 0.0


# ---------------------------------------------------------------------------
# 7. Frozen Prompt SHA-256 Registry, Automated leakage_lint & Code Hygiene
# ---------------------------------------------------------------------------


def test_frozen_prompts_leakage_lint_and_spec_hash_sync() -> None:
    forbidden_test_literals = [
        "AcmeShellCorp",
        "INV-998877",
        "wave4_mimicry",
        "wave3_poison",
        "build_phase5_workload.py",
        "49250",
        "98765.43",
        "seed_101",
        "paysim",
        "banksim",
        "fineract",
    ]
    report = dsl.leakage_lint(dsl.FROZEN_PROMPTS, forbidden_test_literals)
    assert report.passed is True
    assert report.violations == ()
    assert report.prompt_hashes == dsl.FROZEN_PROMPT_HASHES

    # Verify leakage_lint catches injected test literals (string & numeric)
    leaked_prompts = {
        "LEAKY_STR": dsl.FROZEN_PROMPTS["L1_SYSTEM_ONE_TRIAGE"] + " Watch for AcmeShellCorp.",
        "LEAKY_NUM": dsl.FROZEN_PROMPTS["L2_RULE_DISTILLATION"] + " Threshold 49250.",
    }
    bad_report = dsl.leakage_lint(leaked_prompts, forbidden_test_literals)
    assert bad_report.passed is False
    found = {(v.prompt_name, v.literal) for v in bad_report.violations}
    assert ("LEAKY_STR", "AcmeShellCorp") in found
    assert ("LEAKY_NUM", "49250") in found

    # Verify THREAT_MODEL_AND_DSL_SPEC.md records the exact frozen prompt SHA-256 hashes
    spec_path = PHASE5_ROOT / "THREAT_MODEL_AND_DSL_SPEC.md"
    spec_text = spec_path.read_text(encoding="utf-8")
    for name, digest in dsl.FROZEN_PROMPT_HASHES.items():
        assert digest in spec_text, f"Spec missing frozen hash for {name}: {digest}"


def test_zero_eval_and_zero_hardcoded_local_paths_in_engine() -> None:
    engine_path = SRC_DIR / "dsl_engine.py"
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_calls = {"eval", "exec", "compile"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls, f"Forbidden call: {node.func.id}"

    # Ensure zero machine-local absolute paths in source
    assert re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?!n|t|r|\")", source) is None
    assert re.search(r"/mnt/[a-z]/", source) is None
    assert re.search(r"/home/[a-zA-Z0-9_]+/", source) is None


# ---------------------------------------------------------------------------
# 8. Manuscript Walkthrough Cases A/B/C & Proposition 1 1,000-Burst Fuzzing
# ---------------------------------------------------------------------------


def test_manuscript_cases_a_b_c_on_real_engine() -> None:
    priv, pub = dsl.generate_oa_keypair()
    t0 = _utc_ts(2026, 6, 10, 10, 0)
    st = _base_state(t0)

    # Case A: compromised ERP substitutes payee -> blocked at L1 pre-L2
    apr_a = _make_signed_approval(priv, approval_id="OA-CASE-A", approved_payee="vendor_cloud", approved_amount=12_000.0, timestamp_t_a=t0 - 120.0)
    pay_a = dsl.PaymentEvent(
        tx_id="tx-case-a",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_evil",
        amount=12_000.0,
        timestamp=t0,
        approval_ref="OA-CASE-A",
        xgb_score=0.002,
    )
    ctx_a = st.build_context(pay_a, apr_a, pub)
    rule_a = dsl.CausalRule(
        rule_id="CASE-A",
        expr=dsl.BoolExpr.conj(
            dsl.BoolExpr.from_atom("payee_substitution"),
            dsl.BoolExpr.from_atom("payee_not_in_vendor_snapshot"),
        ),
    )
    assert dsl.eval_ruleset([rule_a], ctx_a, stage="L0_PRE_L1").action == "DENY"

    # Case B: draft rule blocks benign cloud batch; counterexample-tightened rule clears it
    apr_b = _make_signed_approval(priv, approval_id="OA-CASE-B", approved_payee="vendor_cloud", approved_amount=15_000.0, timestamp_t_a=t0 - 120.0, batch_authorized=False)
    pay_b = dsl.PaymentEvent(
        tx_id="tx-case-b",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=15_000.0,
        timestamp=t0 + 10.0,
        approval_ref="OA-CASE-B",
        channel="batch",
        xgb_score=0.001,
    )
    ctx_b = st.build_context(pay_b, apr_b, pub)
    rule_b_draft = dsl.CausalRule(
        rule_id="CASE-B-DRAFT",
        expr=dsl.BoolExpr.conj(
            dsl.BoolExpr.from_atom("categorical_in", field="vendor_category", values=["cloud_infra"], negate=False),
            dsl.BoolExpr.from_atom("batch_channel_bypass", amount_threshold=10_000.0, require_unapproved_batch=True),
        ),
    )
    rule_b_tight = dsl.CausalRule(
        rule_id="CASE-B-TIGHT",
        expr=dsl.BoolExpr.conj(
            rule_b_draft.expr,
            dsl.BoolExpr.from_atom("numeric_compare", field="xgb_score", op=">=", threshold=0.008),
        ),
    )
    assert dsl.eval_ruleset([rule_b_draft], ctx_b, stage="L0_PRE_L1").action == "DENY"
    assert dsl.eval_ruleset([rule_b_tight], ctx_b, stage="L0_PRE_L1").action == "PASS"

    # Case C: valid signature & whitelisted payee, held out-of-band by L2 expected loss
    breaker = dsl.OOBCircuitBreaker(c_cap=50_000.0, expected_loss_hold_threshold=5_000.0)
    pay_c = dsl.PaymentEvent(
        tx_id="tx-case-c",
        account_id="acct_main",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=30_000.0,
        timestamp=t0 + 20.0,
        approval_ref="OA-CASE-C",
    )
    dec_c = breaker.evaluate_and_route(
        pay_c, st, dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=()), l1_prob=0.85
    )
    assert dec_c.action == "HOLD_OOB"
    assert dec_c.reason == "L1_COST_SENSITIVE_HOLD"


def test_proposition_1_zero_recall_1000_randomized_bursts() -> None:
    """Fuzz Proposition 1 across 1,000 randomized bursts with 0% L1/L2 recall."""
    import random

    rng = random.Random(20270101)
    cap = 250_000.0
    pass_l0 = dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=())
    for trial in range(1_000):
        st = dsl.SidecarState(window_sec=3600.0, c_cap=cap, c_cap_new_payee=cap)
        st.seed_known_payees("acct_fuzz", ["vendor_cloud"])
        breaker = dsl.OOBCircuitBreaker(c_cap=cap, c_cap_new_payee=cap, expected_loss_hold_threshold=1e12)
        base_t = 1_780_000_000.0 + trial * 10_000.0
        arrival_ts = sorted(base_t + rng.uniform(0.0, 3599.0) for _ in range(15))
        for i, cur_t in enumerate(arrival_ts):
            ev = dsl.PaymentEvent(
                tx_id=f"fuzz-{trial}-{i}",
                account_id="acct_fuzz",
                initiator="compromised_erp",
                payee="vendor_cloud",
                amount=round(rng.uniform(1_000.0, 120_000.0), 2),
                timestamp=cur_t,
            )
            breaker.evaluate_and_route(ev, st, pass_l0, l1_prob=0.0, conformal_abstain=False)
            assert st.window_outflow("acct_fuzz", cur_t) <= cap + 1e-6

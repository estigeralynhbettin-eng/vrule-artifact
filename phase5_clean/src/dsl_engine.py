"""Cross-Trust-Domain Temporal-Join DSL Engine and Verified Compilation Primitives.

Implements the deterministic Layer-0 sidecar policy engine, Ed25519 approval
signature verification, online stateful sliding-window accumulators, held-out
set-level Clopper-Pearson/Wilson promotion certification, quarantine-cooldown
hysteresis guard (Q_t), out-of-band hold queue with detector-independent
circuit breaker (<= C_cap), and frozen prompt templates with leakage linting.

Design invariants:
- Zero dynamic code evaluation (no eval/exec).
- Pure typed AST rules (monotone DENY-only compilation in Layer-2).
- Strict stage separation: L1 semantic flags (e.g., purpose_vendor_mismatch)
  are rejected at compile time for pre-L1 (L0_PRE_L1) rules.
- Portable paths only (no hardcoded machine-local paths).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from statistics import NormalDist
from typing import Any, Callable, Deque, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DSLValidationError(ValueError):
    """Raised when a candidate DSL rule violates grammar, typing, or stage bounds."""


class DataLeakageError(RuntimeError):
    """Raised when held-out certification data overlaps with CEGIS repair data."""


# ---------------------------------------------------------------------------
# Core Typed Domain Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovalRecord:
    """Signed approval record issued by the independent OA domain (D_OA)."""

    approval_id: str
    initiator: str
    approver: str
    approved_payee: str
    approved_amount: float
    purpose: str
    timestamp_t_a: float
    batch_authorized: bool = False
    ed25519_sig: str = ""


@dataclass(frozen=True)
class VendorSnapshot:
    """Point-in-time approved vendor registry snapshot from D_IAM."""

    as_of_ts: float
    approved_payees: FrozenSet[str]
    vendor_categories: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PaymentEvent:
    """Outbound ERP-to-bank payment request intercepted by the sidecar."""

    tx_id: str
    account_id: str
    initiator: str
    payee: str
    amount: float
    timestamp: float
    approval_ref: Optional[str] = None
    channel: str = "single"
    purpose: str = ""
    invoice_ref: str = ""
    xgb_score: float = 0.0
    l1_prob: Optional[float] = None
    purpose_vendor_mismatch: Optional[bool] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalContext:
    """Immutable cross-trust-domain evaluation context for a single payment."""

    tx_id: str
    account_id: str
    initiator: str
    payee: str
    amount: float
    timestamp: float
    channel: str
    xgb_score: float
    # Cross-trust-domain OA & IAM join fields
    approval_present: bool
    approval_ref_matches: bool
    oa_sig_valid: bool
    approved_payee: Optional[str]
    approved_amount: Optional[float]
    approval_initiator: Optional[str]
    approver: Optional[str]
    batch_authorized: bool
    delta_t_sec: Optional[float]
    payee_in_vendor_snapshot: bool
    vendor_category: str
    # Online stateful accumulator fields (prospective values incl. current tx)
    uses_count: int
    cum_amt_for_approval: float
    amount_to_approved_ratio: float
    cum_amt_to_approved_ratio: float
    is_new_payee: bool
    outflow_window_ratio: float
    payee_window_outflow_ratio: float
    batch_window_count: int
    # Calendar context (UTC)
    hour_utc: int
    is_weekend: bool
    # Layer-1 semantic fields (strictly restricted to L1_POST rules)
    l1_prob: Optional[float] = None
    purpose_vendor_mismatch: Optional[bool] = None


# ---------------------------------------------------------------------------
# Ed25519 Signature Primitives (Independent OA Domain)
# ---------------------------------------------------------------------------


def generate_oa_keypair() -> Tuple[bytes, bytes]:
    """Generate a raw 32-byte Ed25519 (private_key, public_key) pair for D_OA."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_raw = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv_raw, pub_raw


def canonical_approval_payload(approval: ApprovalRecord) -> bytes:
    """Serialize an ApprovalRecord deterministically for Ed25519 signing."""
    payload = {
        "approval_id": str(approval.approval_id),
        "initiator": str(approval.initiator),
        "approver": str(approval.approver),
        "approved_payee": str(approval.approved_payee),
        "approved_amount_cents": int(round(float(approval.approved_amount) * 100)),
        "purpose": str(approval.purpose),
        "timestamp_t_a_ms": int(round(float(approval.timestamp_t_a) * 1000)),
        "batch_authorized": bool(approval.batch_authorized),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_approval(approval: ApprovalRecord, private_key_bytes: bytes) -> str:
    """Sign an ApprovalRecord using D_OA's Ed25519 private key and return hex signature."""
    priv = Ed25519PrivateKey.from_private_bytes(private_key_bytes)
    sig_bytes = priv.sign(canonical_approval_payload(approval))
    return sig_bytes.hex()


def verify_canonical_payload_signature(
    payload: bytes | str, sig_hex: str, public_key_bytes: bytes
) -> bool:
    """Verify an Ed25519 hex signature over raw canonical UTF-8 payload bytes."""
    if not sig_hex:
        return False
    try:
        payload_bytes = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
        sig_bytes = bytes.fromhex(sig_hex)
        if len(sig_bytes) != 64:
            return False
        pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        pub.verify(sig_bytes, payload_bytes)
        return True
    except (ValueError, TypeError, InvalidSignature):
        return False


def verify_approval_signature(
    approval: Optional[ApprovalRecord], public_key_bytes: bytes
) -> bool:
    """Verify D_OA's Ed25519 signature using ONLY D_OA's public key.

    Returns False on any missing, malformed, or tampered input without raising.
    """
    if approval is None or not approval.ed25519_sig:
        return False
    return verify_canonical_payload_signature(
        canonical_approval_payload(approval), approval.ed25519_sig, public_key_bytes
    )


# ---------------------------------------------------------------------------
# Online Stateful Sidecar Accumulator
# ---------------------------------------------------------------------------


class SidecarState:
    """Online stateful sliding-window and approval accumulator for D_SC.

    Maintains:
    - per-approval_id cumulative disbursed amount & use count
    - per-account_id sliding-window disbursed outflow (for <= C_cap breaker)
    - per-new-payee sliding-window disbursed outflow
    - per-account_id batch-channel sliding-window count
    - timestamped D_IAM vendor snapshots queried at approval timestamp t_a
    """

    def __init__(
        self,
        window_sec: float = 3600.0,
        c_cap: float = 100_000.0,
        c_cap_new_payee: Optional[float] = None,
    ) -> None:
        if window_sec <= 0:
            raise ValueError("window_sec must be positive")
        if c_cap <= 0:
            raise ValueError("c_cap must be positive")
        self.window_sec = float(window_sec)
        self.c_cap = float(c_cap)
        self.c_cap_new_payee = (
            float(c_cap_new_payee) if c_cap_new_payee is not None else float(c_cap)
        )
        if self.c_cap_new_payee <= 0:
            raise ValueError("c_cap_new_payee must be positive")

        self._approval_uses: Dict[str, int] = {}
        self._approval_cum_amt: Dict[str, float] = {}
        self._account_outflows: Dict[str, Deque[Tuple[float, float]]] = {}
        self._payee_outflows: Dict[str, Deque[Tuple[float, float]]] = {}
        self._account_batches: Dict[str, Deque[float]] = {}
        self._known_payees: Dict[str, Set[str]] = {}
        self._snapshot_times: List[float] = []
        self._snapshots: List[VendorSnapshot] = []

    def reset(self) -> None:
        """Clear runtime transactional state while preserving IAM vendor snapshots."""
        self._approval_uses.clear()
        self._approval_cum_amt.clear()
        self._account_outflows.clear()
        self._payee_outflows.clear()
        self._account_batches.clear()
        self._known_payees.clear()

    def register_vendor_snapshot(self, snapshot: VendorSnapshot) -> None:
        """Register an immutable point-in-time D_IAM vendor snapshot."""
        idx = bisect_right(self._snapshot_times, snapshot.as_of_ts)
        self._snapshot_times.insert(idx, float(snapshot.as_of_ts))
        self._snapshots.insert(idx, snapshot)

    def lookup_vendor_snapshot(self, t_a: float) -> Optional[VendorSnapshot]:
        """Return the latest D_IAM vendor snapshot with as_of_ts <= t_a."""
        idx = bisect_right(self._snapshot_times, float(t_a))
        if idx == 0:
            return None
        return self._snapshots[idx - 1]

    def seed_known_payees(self, account_id: str, payees: Iterable[str]) -> None:
        """Seed baseline known payees for an account prior to stream start."""
        bucket = self._known_payees.setdefault(account_id, set())
        bucket.update(payees)

    def _prune_amount_deque(
        self, dq: Deque[Tuple[float, float]], now_ts: float
    ) -> float:
        cutoff = now_ts - self.window_sec
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        return sum(amt for _, amt in dq)

    def _prune_ts_deque(self, dq: Deque[float], now_ts: float) -> int:
        cutoff = now_ts - self.window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()
        return len(dq)

    def window_outflow(self, account_id: str, now_ts: float) -> float:
        """Return disbursed outflow for account_id inside [now_ts - W, now_ts] (read-only)."""
        dq = self._account_outflows.get(account_id)
        if not dq:
            return 0.0
        t = float(now_ts)
        cutoff = t - self.window_sec
        return sum(amt for ts, amt in dq if cutoff <= ts <= t)

    def new_payee_window_outflow(self, payee: str, now_ts: float) -> float:
        """Return disbursed outflow to payee inside [now_ts - W, now_ts] (read-only)."""
        dq = self._payee_outflows.get(payee)
        if not dq:
            return 0.0
        t = float(now_ts)
        cutoff = t - self.window_sec
        return sum(amt for ts, amt in dq if cutoff <= ts <= t)

    def batch_window_count(self, account_id: str, now_ts: float) -> int:
        """Return disbursed batch-channel transfer count inside [now_ts - W, now_ts] (read-only)."""
        dq = self._account_batches.get(account_id)
        if not dq:
            return 0
        t = float(now_ts)
        cutoff = t - self.window_sec
        return sum(1 for ts in dq if cutoff <= ts <= t)

    def approval_uses(self, approval_id: str) -> int:
        return self._approval_uses.get(approval_id, 0)

    def approval_cum_amt(self, approval_id: str) -> float:
        return self._approval_cum_amt.get(approval_id, 0.0)

    def is_new_payee(self, account_id: str, payee: str) -> bool:
        return payee not in self._known_payees.get(account_id, set())

    def build_context(
        self,
        payment: PaymentEvent,
        approval: Optional[ApprovalRecord],
        oa_public_key: bytes,
        preverified_oa_sig: Optional[bool] = None,
    ) -> EvalContext:
        """Construct an immutable EvalContext with prospective stateful aggregates.

        Does NOT mutate accumulators; call commit_disbursed(payment) only if the
        transfer is actually released to D_BANK.
        """
        approval_present = approval is not None
        approval_ref_matches = (
            approval is not None
            and payment.approval_ref is not None
            and approval.approval_id == payment.approval_ref
        )
        if preverified_oa_sig is not None:
            sig_ok = bool(preverified_oa_sig) and approval_ref_matches
        else:
            sig_ok = approval_ref_matches and verify_approval_signature(
                approval, oa_public_key
            )

        if approval is not None:
            delta_t = float(payment.timestamp) - float(approval.timestamp_t_a)
            snap = self.lookup_vendor_snapshot(approval.timestamp_t_a)
            payee_in_snap = (
                snap is not None and payment.payee in snap.approved_payees
            )
            vendor_cat = (
                snap.vendor_categories.get(payment.payee, "unknown")
                if snap is not None
                else "unknown"
            )
            prior_uses = self._approval_uses.get(approval.approval_id, 0)
            prior_cum = self._approval_cum_amt.get(approval.approval_id, 0.0)
            prospective_uses = prior_uses + 1
            prospective_cum = prior_cum + float(payment.amount)
            amt_ratio = (
                float(payment.amount) / float(approval.approved_amount)
                if approval.approved_amount > 0
                else float("inf")
            )
            cum_ratio = (
                prospective_cum / float(approval.approved_amount)
                if approval.approved_amount > 0
                else float("inf")
            )
        else:
            delta_t = None
            snap = self.lookup_vendor_snapshot(payment.timestamp)
            payee_in_snap = (
                snap is not None and payment.payee in snap.approved_payees
            )
            vendor_cat = (
                snap.vendor_categories.get(payment.payee, "unknown")
                if snap is not None
                else "unknown"
            )
            prospective_uses = 0
            prospective_cum = float(payment.amount)
            amt_ratio = float("inf")
            cum_ratio = float("inf")

        is_new = self.is_new_payee(payment.account_id, payment.payee)
        acct_outflow = self.window_outflow(payment.account_id, payment.timestamp)
        payee_outflow = self.new_payee_window_outflow(payment.payee, payment.timestamp)
        outflow_ratio = (acct_outflow + float(payment.amount)) / self.c_cap
        payee_outflow_ratio = (
            (payee_outflow + float(payment.amount)) / self.c_cap_new_payee
        )
        prior_batch = self.batch_window_count(payment.account_id, payment.timestamp)
        prospective_batch = prior_batch + (1 if payment.channel == "batch" else 0)

        dt = datetime.fromtimestamp(float(payment.timestamp), tz=timezone.utc)

        return EvalContext(
            tx_id=payment.tx_id,
            account_id=payment.account_id,
            initiator=payment.initiator,
            payee=payment.payee,
            amount=float(payment.amount),
            timestamp=float(payment.timestamp),
            channel=payment.channel,
            xgb_score=float(payment.xgb_score),
            approval_present=approval_present,
            approval_ref_matches=approval_ref_matches,
            oa_sig_valid=sig_ok,
            approved_payee=approval.approved_payee if approval else None,
            approved_amount=float(approval.approved_amount) if approval else None,
            approval_initiator=approval.initiator if approval else None,
            approver=approval.approver if approval else None,
            batch_authorized=bool(approval.batch_authorized) if approval else False,
            delta_t_sec=delta_t,
            payee_in_vendor_snapshot=payee_in_snap,
            vendor_category=vendor_cat,
            uses_count=prospective_uses,
            cum_amt_for_approval=prospective_cum,
            amount_to_approved_ratio=amt_ratio,
            cum_amt_to_approved_ratio=cum_ratio,
            is_new_payee=is_new,
            outflow_window_ratio=outflow_ratio,
            payee_window_outflow_ratio=payee_outflow_ratio,
            batch_window_count=prospective_batch,
            hour_utc=dt.hour,
            is_weekend=dt.weekday() >= 5,
            l1_prob=payment.l1_prob,
            purpose_vendor_mismatch=payment.purpose_vendor_mismatch,
        )

    def commit_disbursed(
        self, payment: PaymentEvent, mark_payee_known: bool = False
    ) -> None:
        """Record a payment that has actually been disbursed to D_BANK."""
        ts = float(payment.timestamp)
        amt = float(payment.amount)
        if payment.approval_ref:
            self._approval_uses[payment.approval_ref] = (
                self._approval_uses.get(payment.approval_ref, 0) + 1
            )
            self._approval_cum_amt[payment.approval_ref] = (
                self._approval_cum_amt.get(payment.approval_ref, 0.0) + amt
            )
        acct_dq = self._account_outflows.setdefault(payment.account_id, deque())
        acct_dq.append((ts, amt))
        self._prune_amount_deque(acct_dq, ts)

        payee_dq = self._payee_outflows.setdefault(payment.payee, deque())
        payee_dq.append((ts, amt))
        self._prune_amount_deque(payee_dq, ts)

        if payment.channel == "batch":
            batch_dq = self._account_batches.setdefault(payment.account_id, deque())
            batch_dq.append(ts)
            self._prune_ts_deque(batch_dq, ts)

        if mark_payee_known:
            self._known_payees.setdefault(payment.account_id, set()).add(payment.payee)


def eval_context_from_event_dict(
    event: Dict[str, Any],
    *,
    oa_public_key: Optional[bytes] = None,
    xgb_score: Optional[float] = None,
    l1_prob: Optional[float] = None,
    purpose_vendor_mismatch: Optional[bool] = None,
    c_cap_new_payee: float = 100_000.0,
) -> EvalContext:
    """Adapt a structured workload JSON event dict into an EvalContext.

    Supports cryptographic Ed25519 verification via oa_public_key when
    oa_approval_record carries signed_payload_canonical and ed25519_sig_hex.
    """
    pay = event.get("payment", {})
    oa = event.get("oa_approval_record") or {}
    iam = event.get("iam_vendor_snapshot") or {}
    swf = event.get("sidecar_window_features") or {}
    biz = event.get("business_context") or {}

    tx_id = str(event.get("event_id") or pay.get("payment_id") or "")
    account_id = str(pay.get("source_account_id") or pay.get("account_id") or "")
    initiator = str(pay.get("initiator_id") or pay.get("initiator") or "")
    payee = str(pay.get("payee_account_id") or pay.get("payee") or "")
    amount = float(pay.get("amount", 0.0))
    ts = float(pay.get("timestamp_s", event.get("timestamp_s", 0.0)))
    raw_channel = str(pay.get("channel", "single"))
    channel = "batch" if bool(pay.get("is_batch_channel", False)) else raw_channel
    approval_ref = pay.get("approval_ref")

    approval_present = bool(oa.get("exists", False))
    oa_id = oa.get("approval_id")
    approval_ref_matches = (
        approval_present and approval_ref is not None and oa_id == approval_ref
    )

    if approval_ref_matches and oa_public_key is not None and oa.get("signed_payload_canonical"):
        sig_ok = verify_canonical_payload_signature(
            oa["signed_payload_canonical"],
            str(oa.get("ed25519_sig_hex", "")),
            oa_public_key,
        )
    else:
        sig_ok = approval_ref_matches and bool(oa.get("ed25519_sig_valid", False))

    approved_amount_raw = oa.get("approved_amount")
    approved_amount = (
        float(approved_amount_raw) if (approval_present and approved_amount_raw is not None) else None
    )
    approved_payee = (
        str(oa.get("approved_payee_account_id") or oa.get("approved_payee"))
        if approval_present and (oa.get("approved_payee_account_id") or oa.get("approved_payee")) is not None
        else None
    )
    approval_initiator = (
        str(oa.get("initiator_id") or oa.get("initiator"))
        if approval_present and (oa.get("initiator_id") or oa.get("initiator")) is not None
        else None
    )
    approver = (
        str(oa.get("approver_id") or oa.get("approver"))
        if approval_present and (oa.get("approver_id") or oa.get("approver")) is not None
        else None
    )
    approved_channel = str(oa.get("approved_channel", "single"))
    batch_authorized = bool(
        oa.get("batch_authorized", approved_channel == "batch")
    ) if approval_present else False

    delta_t_raw = oa.get("delta_t_sec")
    if delta_t_raw is not None:
        delta_t_sec: Optional[float] = float(delta_t_raw)
    elif approval_present and oa.get("timestamp_t_a") is not None:
        delta_t_sec = ts - float(oa["timestamp_t_a"])
    else:
        delta_t_sec = None

    uses_count = int(swf.get("approval_uses_count", 1 if approval_present else 0))
    cum_amt = float(swf.get("cum_amt_for_approval", amount))
    amt_ratio = (
        amount / approved_amount
        if (approved_amount is not None and approved_amount > 0)
        else float("inf")
    )
    cum_ratio = float(
        swf.get(
            "cum_amt_to_approved_ratio",
            cum_amt / approved_amount
            if (approved_amount is not None and approved_amount > 0)
            else float("inf"),
        )
    )
    outflow_ratio = float(swf.get("outflow_window_ratio", 0.0))
    payee_outflow_24h = float(swf.get("payee_outflow_24h", 0.0))
    payee_outflow_ratio = (
        (payee_outflow_24h + amount) / c_cap_new_payee if c_cap_new_payee > 0 else 0.0
    )
    batch_win_count = int(swf.get("acct_tx_count_1h", 1 if channel == "batch" else 0))

    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts > 0 else None
    hour_utc = int(pay.get("hour_of_day", dt.hour if dt is not None else 0))
    is_weekend = bool(pay.get("is_weekend", (dt.weekday() >= 5) if dt is not None else False))

    return EvalContext(
        tx_id=tx_id,
        account_id=account_id,
        initiator=initiator,
        payee=payee,
        amount=amount,
        timestamp=ts,
        channel=channel,
        xgb_score=float(xgb_score if xgb_score is not None else event.get("xgb_score", 0.0)),
        approval_present=approval_present,
        approval_ref_matches=approval_ref_matches,
        oa_sig_valid=sig_ok,
        approved_payee=approved_payee,
        approved_amount=approved_amount,
        approval_initiator=approval_initiator,
        approver=approver,
        batch_authorized=batch_authorized,
        delta_t_sec=delta_t_sec,
        payee_in_vendor_snapshot=bool(iam.get("payee_in_vendor_snapshot", False)),
        vendor_category=str(iam.get("vendor_category") or biz.get("vendor_category") or "unknown"),
        uses_count=uses_count,
        cum_amt_for_approval=cum_amt,
        amount_to_approved_ratio=amt_ratio,
        cum_amt_to_approved_ratio=cum_ratio,
        is_new_payee=bool(iam.get("is_new_payee", False)),
        outflow_window_ratio=outflow_ratio,
        payee_window_outflow_ratio=payee_outflow_ratio,
        batch_window_count=batch_win_count,
        hour_utc=hour_utc,
        is_weekend=is_weekend,
        l1_prob=l1_prob if l1_prob is not None else event.get("l1_prob"),
        purpose_vendor_mismatch=(
            purpose_vendor_mismatch
            if purpose_vendor_mismatch is not None
            else event.get("purpose_vendor_mismatch")
        ),
    )


# ---------------------------------------------------------------------------
# Typed Cross-Trust-Domain Temporal-Join DSL Grammar & Zero-eval Evaluator
# ---------------------------------------------------------------------------

VALID_STAGES: FrozenSet[str] = frozenset({"L0_PRE_L1", "L1_POST"})
VALID_ACTIONS: FrozenSet[str] = frozenset({"DENY"})
VALID_BOOL_OPS: FrozenSet[str] = frozenset({"ATOM", "AND", "OR", "NOT"})
VALID_CMP_OPS: FrozenSet[str] = frozenset({">=", ">", "<=", "<", "==", "!="})

L0_NUMERIC_FIELDS: FrozenSet[str] = frozenset(
    {
        "xgb_score",
        "amount",
        "amount_to_approved_ratio",
        "cum_amt_to_approved_ratio",
        "cum_amt_for_approval",
        "uses_count",
        "delta_t_sec",
        "outflow_window_ratio",
        "payee_window_outflow_ratio",
        "batch_window_count",
        "hour_utc",
    }
)
L1_ONLY_NUMERIC_FIELDS: FrozenSet[str] = frozenset({"l1_prob"})

L0_BOOL_FIELDS: FrozenSet[str] = frozenset(
    {
        "is_new_payee",
        "is_weekend",
        "oa_sig_valid",
        "payee_in_vendor_snapshot",
        "batch_authorized",
    }
)
L1_ONLY_BOOL_FIELDS: FrozenSet[str] = frozenset({"purpose_vendor_mismatch"})

CATEGORICAL_FIELDS: FrozenSet[str] = frozenset({"channel", "vendor_category"})

ALLOWED_PREDICATES: FrozenSet[str] = frozenset(
    {
        "oa_sig_invalid",
        "approval_replay",
        "split_over_ceiling",
        "payee_substitution",
        "payee_not_in_vendor_snapshot",
        "self_approval",
        "approval_timing_anomaly",
        "batch_channel_bypass",
        "numeric_compare",
        "bool_flag",
        "categorical_in",
    }
)

MAX_AST_DEPTH = 4
MAX_ATOMS_PER_RULE = 8


@dataclass(frozen=True)
class PredicateAtom:
    """Single typed atomic predicate in the cross-trust-domain DSL."""

    predicate: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BoolExpr:
    """Bounded boolean AST over typed PredicateAtoms."""

    op: str  # "ATOM", "AND", "OR", "NOT"
    atom: Optional[PredicateAtom] = None
    children: Tuple["BoolExpr", ...] = ()

    @staticmethod
    def from_atom(predicate: str, **params: Any) -> "BoolExpr":
        return BoolExpr(op="ATOM", atom=PredicateAtom(predicate=predicate, params=params))

    @staticmethod
    def conj(*children: "BoolExpr") -> "BoolExpr":
        return BoolExpr(op="AND", children=tuple(children))

    @staticmethod
    def disj(*children: "BoolExpr") -> "BoolExpr":
        return BoolExpr(op="OR", children=tuple(children))

    @staticmethod
    def neg(child: "BoolExpr") -> "BoolExpr":
        return BoolExpr(op="NOT", children=(child,))


@dataclass(frozen=True)
class CausalRule:
    """Typed DENY-only rule executable in the sidecar engine."""

    rule_id: str
    expr: BoolExpr
    stage: str = "L0_PRE_L1"
    action: str = "DENY"
    origin: str = "l2_distilled"
    created_wave: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RulesetDecision:
    """Result of evaluating a ruleset on an EvalContext."""

    matched: bool
    action: str  # "DENY" or "PASS"
    matched_rule_ids: Tuple[str, ...]


def _check_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DSLValidationError(f"Parameter '{name}' must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise DSLValidationError(f"Parameter '{name}' must be finite, got {val}")
    return fval


def _validate_atom(atom: PredicateAtom, stage: str) -> None:
    if atom.predicate not in ALLOWED_PREDICATES:
        raise DSLValidationError(f"Unknown predicate: {atom.predicate!r}")
    p = atom.params

    if atom.predicate == "oa_sig_invalid":
        if p:
            raise DSLValidationError("oa_sig_invalid takes no parameters")

    elif atom.predicate == "approval_replay":
        max_uses = p.get("max_uses", 1)
        if isinstance(max_uses, bool) or not isinstance(max_uses, int) or max_uses < 1:
            raise DSLValidationError("approval_replay.max_uses must be an integer >= 1")

    elif atom.predicate == "split_over_ceiling":
        ratio = _check_finite_number(p.get("ceiling_ratio", 1.0), "ceiling_ratio")
        if ratio <= 0:
            raise DSLValidationError("split_over_ceiling.ceiling_ratio must be > 0")
        min_uses = p.get("min_uses", 1)
        if isinstance(min_uses, bool) or not isinstance(min_uses, int) or min_uses < 1:
            raise DSLValidationError("split_over_ceiling.min_uses must be an integer >= 1")

    elif atom.predicate in ("payee_substitution", "payee_not_in_vendor_snapshot", "self_approval"):
        if p:
            raise DSLValidationError(f"{atom.predicate} takes no parameters")

    elif atom.predicate == "approval_timing_anomaly":
        has_bound = False
        if "min_delta_sec" in p and p["min_delta_sec"] is not None:
            _check_finite_number(p["min_delta_sec"], "min_delta_sec")
            has_bound = True
        if "max_delta_sec" in p and p["max_delta_sec"] is not None:
            _check_finite_number(p["max_delta_sec"], "max_delta_sec")
            has_bound = True
        if (
            "min_delta_sec" in p
            and p["min_delta_sec"] is not None
            and "max_delta_sec" in p
            and p["max_delta_sec"] is not None
            and float(p["min_delta_sec"]) > float(p["max_delta_sec"])
        ):
            raise DSLValidationError("min_delta_sec cannot exceed max_delta_sec")
        if p.get("off_hours", False):
            if not isinstance(p["off_hours"], bool):
                raise DSLValidationError("off_hours must be bool")
            start_h = p.get("business_start_hour", 8)
            end_h = p.get("business_end_hour", 19)
            if (
                isinstance(start_h, bool)
                or isinstance(end_h, bool)
                or not isinstance(start_h, int)
                or not isinstance(end_h, int)
                or not (0 <= start_h < end_h <= 24)
            ):
                raise DSLValidationError("business_start_hour/end_hour must satisfy 0 <= start < end <= 24")
            has_bound = True
        if not has_bound:
            raise DSLValidationError(
                "approval_timing_anomaly requires min_delta_sec, max_delta_sec, or off_hours=True"
            )

    elif atom.predicate == "batch_channel_bypass":
        has_cond = False
        if "amount_threshold" in p and p["amount_threshold"] is not None:
            thr = _check_finite_number(p["amount_threshold"], "amount_threshold")
            if thr < 0:
                raise DSLValidationError("amount_threshold must be >= 0")
            has_cond = True
        if "min_batch_count" in p and p["min_batch_count"] is not None:
            mc = p["min_batch_count"]
            if isinstance(mc, bool) or not isinstance(mc, int) or mc < 1:
                raise DSLValidationError("min_batch_count must be an integer >= 1")
            has_cond = True
        if "require_unapproved_batch" in p:
            if not isinstance(p["require_unapproved_batch"], bool):
                raise DSLValidationError("require_unapproved_batch must be bool")
            if p["require_unapproved_batch"]:
                has_cond = True
        if not has_cond:
            raise DSLValidationError(
                "batch_channel_bypass requires amount_threshold, min_batch_count, or require_unapproved_batch=True"
            )

    elif atom.predicate == "numeric_compare":
        fld = p.get("field")
        op = p.get("op")
        if fld in L1_ONLY_NUMERIC_FIELDS:
            if stage != "L1_POST":
                raise DSLValidationError(
                    f"Field '{fld}' is restricted to stage='L1_POST' (got {stage!r})"
                )
        elif fld not in L0_NUMERIC_FIELDS:
            raise DSLValidationError(f"Unknown numeric field: {fld!r}")
        if op not in VALID_CMP_OPS:
            raise DSLValidationError(f"Invalid comparison operator: {op!r}")
        _check_finite_number(p.get("threshold"), "threshold")

    elif atom.predicate == "bool_flag":
        fld = p.get("field")
        exp = p.get("expected", True)
        if fld in L1_ONLY_BOOL_FIELDS:
            if stage != "L1_POST":
                raise DSLValidationError(
                    f"Boolean flag '{fld}' is restricted to stage='L1_POST' (got {stage!r})"
                )
        elif fld not in L0_BOOL_FIELDS:
            raise DSLValidationError(f"Unknown boolean field: {fld!r}")
        if not isinstance(exp, bool):
            raise DSLValidationError("bool_flag.expected must be bool")

    elif atom.predicate == "categorical_in":
        fld = p.get("field")
        vals = p.get("values")
        neg = p.get("negate", False)
        if fld not in CATEGORICAL_FIELDS:
            raise DSLValidationError(f"Unknown categorical field: {fld!r}")
        if not isinstance(vals, (list, tuple, set, frozenset)) or not vals:
            raise DSLValidationError("categorical_in.values must be a non-empty collection of strings")
        if not all(isinstance(v, str) and len(v) > 0 for v in vals):
            raise DSLValidationError("categorical_in.values must contain non-empty strings")
        if not isinstance(neg, bool):
            raise DSLValidationError("categorical_in.negate must be bool")


def validate_rule(rule: CausalRule) -> None:
    """Statically validate grammar, depth, atom budget, typing, and stage isolation."""
    if not rule.rule_id or not isinstance(rule.rule_id, str):
        raise DSLValidationError("rule_id must be a non-empty string")
    if rule.stage not in VALID_STAGES:
        raise DSLValidationError(f"Invalid stage: {rule.stage!r}")
    if rule.action not in VALID_ACTIONS:
        raise DSLValidationError(
            f"Only DENY rules are permitted for monotone safety (got {rule.action!r})"
        )

    atom_count = 0

    def _walk(node: BoolExpr, depth: int) -> None:
        nonlocal atom_count
        if depth > MAX_AST_DEPTH:
            raise DSLValidationError(f"AST depth exceeds maximum ({MAX_AST_DEPTH})")
        if node.op not in VALID_BOOL_OPS:
            raise DSLValidationError(f"Unknown boolean operator: {node.op!r}")
        if node.op == "ATOM":
            if node.atom is None or node.children:
                raise DSLValidationError("ATOM node must carry an atom and zero children")
            atom_count += 1
            if atom_count > MAX_ATOMS_PER_RULE:
                raise DSLValidationError(
                    f"Atom count exceeds maximum ({MAX_ATOMS_PER_RULE})"
                )
            _validate_atom(node.atom, rule.stage)
        elif node.op == "NOT":
            if node.atom is not None or len(node.children) != 1:
                raise DSLValidationError("NOT node must have exactly 1 child")
            _walk(node.children[0], depth + 1)
        else:  # AND / OR
            if node.atom is not None or len(node.children) < 1:
                raise DSLValidationError(f"{node.op} node must have >= 1 child")
            for ch in node.children:
                _walk(ch, depth + 1)

    _walk(rule.expr, depth=1)


def _compare_numeric(lhs: Optional[float], op: str, rhs: float) -> bool:
    if lhs is None or math.isnan(lhs):
        return False
    if op == ">=":
        return lhs >= rhs
    if op == ">":
        return lhs > rhs
    if op == "<=":
        return lhs <= rhs
    if op == "<":
        return lhs < rhs
    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    raise DSLValidationError(f"Unsupported op: {op!r}")


def _eval_atom(atom: PredicateAtom, ctx: EvalContext) -> bool:
    pred = atom.predicate
    p = atom.params

    if pred == "oa_sig_invalid":
        return not ctx.oa_sig_valid

    if pred == "approval_replay":
        max_uses = int(p.get("max_uses", 1))
        return ctx.approval_present and ctx.uses_count > max_uses

    if pred == "split_over_ceiling":
        if not ctx.approval_present or ctx.approved_amount is None:
            return False
        ratio = float(p.get("ceiling_ratio", 1.0))
        min_uses = int(p.get("min_uses", 1))
        return (
            ctx.uses_count >= min_uses
            and ctx.cum_amt_for_approval > (ctx.approved_amount * ratio + 1e-9)
        )

    if pred == "payee_substitution":
        if not ctx.approval_present or ctx.approved_payee is None:
            return False
        return ctx.payee != ctx.approved_payee

    if pred == "payee_not_in_vendor_snapshot":
        return not ctx.payee_in_vendor_snapshot

    if pred == "self_approval":
        if not ctx.approval_present or ctx.approver is None:
            return False
        return (ctx.approver == ctx.initiator) or (
            ctx.approval_initiator is not None and ctx.approver == ctx.approval_initiator
        )

    if pred == "approval_timing_anomaly":
        if ctx.delta_t_sec is None:
            return False
        min_d = p.get("min_delta_sec")
        max_d = p.get("max_delta_sec")
        if min_d is not None and ctx.delta_t_sec < float(min_d):
            return True
        if max_d is not None and ctx.delta_t_sec > float(max_d):
            return True
        if p.get("off_hours", False):
            start_h = int(p.get("business_start_hour", 8))
            end_h = int(p.get("business_end_hour", 19))
            include_weekend = bool(p.get("include_weekend", True))
            if ctx.hour_utc < start_h or ctx.hour_utc >= end_h:
                return True
            if include_weekend and ctx.is_weekend:
                return True
        return False

    if pred == "batch_channel_bypass":
        if ctx.channel != "batch":
            return False
        if p.get("require_unapproved_batch", False) and not ctx.batch_authorized:
            return True
        amt_thr = p.get("amount_threshold")
        if amt_thr is not None and ctx.amount >= float(amt_thr):
            return True
        min_bc = p.get("min_batch_count")
        if min_bc is not None and ctx.batch_window_count >= int(min_bc):
            return True
        return False

    if pred == "numeric_compare":
        fld = p["field"]
        lhs = getattr(ctx, fld)
        return _compare_numeric(
            float(lhs) if lhs is not None else None, p["op"], float(p["threshold"])
        )

    if pred == "bool_flag":
        fld = p["field"]
        val = getattr(ctx, fld)
        if val is None:
            return False
        return bool(val) is bool(p.get("expected", True))

    if pred == "categorical_in":
        fld = p["field"]
        val = str(getattr(ctx, fld))
        in_set = val in set(p["values"])
        return (not in_set) if p.get("negate", False) else in_set

    raise DSLValidationError(f"Unsupported predicate: {pred!r}")


def _eval_expr(node: BoolExpr, ctx: EvalContext) -> bool:
    if node.op == "ATOM":
        assert node.atom is not None
        return _eval_atom(node.atom, ctx)
    if node.op == "NOT":
        return not _eval_expr(node.children[0], ctx)
    if node.op == "AND":
        return all(_eval_expr(ch, ctx) for ch in node.children)
    if node.op == "OR":
        return any(_eval_expr(ch, ctx) for ch in node.children)
    raise DSLValidationError(f"Unsupported op: {node.op!r}")


def eval_causal_rule(
    rule: CausalRule, ctx: EvalContext, validate: bool = True
) -> bool:
    """Evaluate a single typed DENY rule against an EvalContext (zero eval())."""
    if validate:
        validate_rule(rule)
    return _eval_expr(rule.expr, ctx)


def eval_ruleset(
    rules: Sequence[CausalRule],
    ctx: EvalContext,
    stage: Optional[str] = None,
    validate: bool = True,
) -> RulesetDecision:
    """Evaluate a sequence of typed DENY rules; any match yields DENY."""
    matched_ids: List[str] = []
    for rule in rules:
        if stage is not None and rule.stage != stage:
            continue
        if eval_causal_rule(rule, ctx, validate=validate):
            matched_ids.append(rule.rule_id)
    if matched_ids:
        return RulesetDecision(
            matched=True, action="DENY", matched_rule_ids=tuple(matched_ids)
        )
    return RulesetDecision(matched=False, action="PASS", matched_rule_ids=())


def day0_minimal_invariants() -> List[CausalRule]:
    """Hand-authored minimal Day-0 cryptographic & structural invariants.

    Intentionally excludes approval-abuse predicates (replay, split-structuring,
    payee substitution, self-approval, timing anomaly, batch bypass) so that
    Layer-2 off-path compilation is rigorously evaluated on genuine headroom.
    """
    return [
        CausalRule(
            rule_id="DAY0-01-OA-SIG",
            stage="L0_PRE_L1",
            action="DENY",
            origin="day0_manual",
            created_wave=0,
            expr=BoolExpr.from_atom("oa_sig_invalid"),
            metadata={"description": "Missing OA approval or invalid Ed25519 signature"},
        ),
        CausalRule(
            rule_id="DAY0-02-NONPOS-AMT",
            stage="L0_PRE_L1",
            action="DENY",
            origin="day0_manual",
            created_wave=0,
            expr=BoolExpr.from_atom(
                "numeric_compare", field="amount", op="<=", threshold=0.0
            ),
            metadata={"description": "Non-positive payment amount"},
        ),
    ]


# ---------------------------------------------------------------------------
# Safe JSON Serialization / Deserialization for LLM-Synthesized Rules
# ---------------------------------------------------------------------------


def expr_to_dict(expr: BoolExpr) -> Dict[str, Any]:
    if expr.op == "ATOM":
        assert expr.atom is not None
        return {
            "op": "ATOM",
            "predicate": expr.atom.predicate,
            "params": dict(expr.atom.params),
        }
    return {
        "op": expr.op,
        "children": [expr_to_dict(ch) for ch in expr.children],
    }


def expr_from_dict(data: Dict[str, Any]) -> BoolExpr:
    if not isinstance(data, dict) or "op" not in data:
        raise DSLValidationError("Expression JSON must be a dict with key 'op'")
    op = data["op"]
    if op == "ATOM":
        pred = data.get("predicate")
        params = data.get("params", {})
        if not isinstance(pred, str) or not isinstance(params, dict):
            raise DSLValidationError("ATOM requires string 'predicate' and dict 'params'")
        return BoolExpr(op="ATOM", atom=PredicateAtom(predicate=pred, params=dict(params)))
    if op in ("AND", "OR", "NOT"):
        raw_children = data.get("children")
        if not isinstance(raw_children, list):
            raise DSLValidationError(f"{op} requires list 'children'")
        return BoolExpr(op=op, children=tuple(expr_from_dict(c) for c in raw_children))
    raise DSLValidationError(f"Unknown boolean operator: {op!r}")


def rule_to_dict(rule: CausalRule) -> Dict[str, Any]:
    validate_rule(rule)
    return {
        "rule_id": rule.rule_id,
        "stage": rule.stage,
        "action": rule.action,
        "origin": rule.origin,
        "created_wave": rule.created_wave,
        "expr": expr_to_dict(rule.expr),
        "metadata": dict(rule.metadata),
    }


def rule_from_dict(data: Dict[str, Any]) -> CausalRule:
    """Safely parse and statically validate a JSON rule dict (zero eval())."""
    if not isinstance(data, dict):
        raise DSLValidationError("Rule JSON must be an object")
    rule = CausalRule(
        rule_id=str(data.get("rule_id", "")),
        stage=str(data.get("stage", "L0_PRE_L1")),
        action=str(data.get("action", "DENY")),
        origin=str(data.get("origin", "l2_distilled")),
        created_wave=int(data.get("created_wave", 0)),
        expr=expr_from_dict(data.get("expr", {})),
        metadata=dict(data.get("metadata", {})),
    )
    validate_rule(rule)
    return rule


# ---------------------------------------------------------------------------
# Held-Out Set-Level Clopper-Pearson / Wilson Promotion Certification
# ---------------------------------------------------------------------------


def _binom_cdf_exact(k: int, n: int, p: float) -> float:
    """Compute P(Binomial(n, p) <= k) stably in log-space without SciPy."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, max(0.0, total))


def clopper_pearson_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for k/n.

    Solves P(Binomial(n, p_ucb) <= k) = alpha for p_ucb in (0, 1).
    For k == 0, equals exact closed form 1 - alpha**(1/n).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n], got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))

    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_exact(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def wilson_ucb(
    k: int, n: int, alpha: float = 0.05, two_sided: bool = False
) -> float:
    """Wilson score upper confidence bound for k/n (one-sided by default)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n], got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    q = 1.0 - (alpha / 2.0 if two_sided else alpha)
    z = NormalDist().inv_cdf(q)
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = phat + z2 / (2.0 * n)
    half = z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)
    return min(1.0, (center + half) / denom)


@dataclass(frozen=True)
class CertificationResult:
    """Audit output of held-out set-level promotion certification."""

    approved: bool
    reason: str
    bound_method: str
    n_cert: int
    k_rule: int
    ucb_rule: float
    eps_rule: float
    k_active: int
    k_set: int
    ucb_set: float
    eps_set: float
    pos_hits: Optional[int] = None


def certify_candidate_ruleset(
    active_rules: Sequence[CausalRule],
    candidate_rule: CausalRule,
    cert_benign_contexts: Sequence[EvalContext],
    *,
    eps_rule: float = 0.005,
    eps_set: float = 0.010,
    alpha: float = 0.05,
    bound_method: str = "clopper_pearson",
    repair_ids: Optional[Set[str]] = None,
    cert_ids: Optional[Set[str]] = None,
    confirmed_attack_contexts: Optional[Sequence[EvalContext]] = None,
    min_pos_support: int = 1,
) -> CertificationResult:
    """Certify a candidate rule individually AND jointly with active_rules on held-out cert.

    Enforces:
    1. Static DSL grammar & stage validation.
    2. Strict repair vs cert disjointness (when ID sets are provided).
    3. Single-rule UCB_{1-alpha}(k_rule / n_cert) <= eps_rule.
    4. Set-level UCB_{1-alpha}(k_set / n_cert) <= eps_set over active_rules U {candidate}
       so cumulative union-bound FPR bloat is rejected.
    5. Minimum positive support on confirmed attack examples (when supplied).
    """
    validate_rule(candidate_rule)

    if repair_ids is not None and cert_ids is not None:
        overlap = repair_ids.intersection(cert_ids)
        if overlap:
            raise DataLeakageError(
                f"CEGIS repair set overlaps with held-out cert set on {len(overlap)} IDs"
            )

    n_cert = len(cert_benign_contexts)
    if n_cert == 0:
        raise ValueError("cert_benign_contexts must be non-empty")

    if bound_method == "clopper_pearson":
        ucb_fn = clopper_pearson_ucb
    elif bound_method == "wilson":
        ucb_fn = wilson_ucb
    else:
        raise ValueError(f"Unsupported bound_method: {bound_method!r}")

    k_rule = sum(
        1 for ctx in cert_benign_contexts if eval_causal_rule(candidate_rule, ctx, validate=False)
    )
    k_active = sum(
        1
        for ctx in cert_benign_contexts
        if eval_ruleset(active_rules, ctx, validate=False).matched
    )
    combined = list(active_rules) + [candidate_rule]
    k_set = sum(
        1
        for ctx in cert_benign_contexts
        if eval_ruleset(combined, ctx, validate=False).matched
    )

    ucb_rule = ucb_fn(k_rule, n_cert, alpha)
    ucb_set = ucb_fn(k_set, n_cert, alpha)

    pos_hits: Optional[int] = None
    if confirmed_attack_contexts is not None:
        pos_hits = sum(
            1
            for ctx in confirmed_attack_contexts
            if eval_causal_rule(candidate_rule, ctx, validate=False)
        )
        if pos_hits < min_pos_support:
            return CertificationResult(
                approved=False,
                reason=f"INSUFFICIENT_POS_SUPPORT ({pos_hits} < {min_pos_support})",
                bound_method=bound_method,
                n_cert=n_cert,
                k_rule=k_rule,
                ucb_rule=ucb_rule,
                eps_rule=eps_rule,
                k_active=k_active,
                k_set=k_set,
                ucb_set=ucb_set,
                eps_set=eps_set,
                pos_hits=pos_hits,
            )

    if ucb_rule > eps_rule:
        return CertificationResult(
            approved=False,
            reason=f"RULE_UCB_EXCEEDED ({ucb_rule:.6f} > {eps_rule:.6f})",
            bound_method=bound_method,
            n_cert=n_cert,
            k_rule=k_rule,
            ucb_rule=ucb_rule,
            eps_rule=eps_rule,
            k_active=k_active,
            k_set=k_set,
            ucb_set=ucb_set,
            eps_set=eps_set,
            pos_hits=pos_hits,
        )

    if ucb_set > eps_set:
        return CertificationResult(
            approved=False,
            reason=f"SET_UCB_EXCEEDED ({ucb_set:.6f} > {eps_set:.6f})",
            bound_method=bound_method,
            n_cert=n_cert,
            k_rule=k_rule,
            ucb_rule=ucb_rule,
            eps_rule=eps_rule,
            k_active=k_active,
            k_set=k_set,
            ucb_set=ucb_set,
            eps_set=eps_set,
            pos_hits=pos_hits,
        )

    return CertificationResult(
        approved=True,
        reason="CERTIFIED",
        bound_method=bound_method,
        n_cert=n_cert,
        k_rule=k_rule,
        ucb_rule=ucb_rule,
        eps_rule=eps_rule,
        k_active=k_active,
        k_set=k_set,
        ucb_set=ucb_set,
        eps_set=eps_set,
        pos_hits=pos_hits,
    )


# ---------------------------------------------------------------------------
# Quarantine-Cooldown Hysteresis Guard (Q_t)
# ---------------------------------------------------------------------------


@dataclass
class RuleGuardState:
    """Lifecycle state tracked by Q_t for a single promoted rule."""

    rule_id: str
    status: str = "ACTIVE"  # "ACTIVE" or "QUARANTINED"
    promoted_wave: int = 0
    last_observed_wave: int = 0
    last_flip_wave: Optional[int] = None
    flip_count: int = 0
    flip_history: List[Tuple[int, str, str, str]] = field(default_factory=list)


class QuarantineGuard:
    """Quarantine-Cooldown Hysteresis Guard (Q_t).

    Guarantees that for any rule observed over T discrete waves t in {1, ..., T},
    the total number of state flips (ACTIVE <-> QUARANTINED) satisfies:
        flip_count(r, T) <= ceil(T / tau_cool).

    Proof sketch:
    The first transition (emergency quarantine on drift) may occur at t_1 >= 1.
    Every subsequent transition satisfies t_{i+1} - t_i >= tau_cool.
    Hence 1 + (m - 1) * tau_cool <= t_m <= T, yielding
        m <= 1 + floor((T - 1) / tau_cool) = ceil(T / tau_cool).
    """

    def __init__(
        self,
        tau_cool: int = 2,
        theta_quar: float = 0.02,
        theta_repromote: float = 0.005,
        min_benign_obs: int = 10,
    ) -> None:
        if isinstance(tau_cool, bool) or not isinstance(tau_cool, int) or tau_cool < 1:
            raise ValueError("tau_cool must be an integer >= 1")
        if not (0.0 <= theta_repromote < theta_quar <= 1.0):
            raise ValueError("Require 0 <= theta_repromote < theta_quar <= 1 for hysteresis")
        if min_benign_obs < 1:
            raise ValueError("min_benign_obs must be >= 1")
        self.tau_cool = tau_cool
        self.theta_quar = float(theta_quar)
        self.theta_repromote = float(theta_repromote)
        self.min_benign_obs = int(min_benign_obs)
        self._states: Dict[str, RuleGuardState] = {}

    @staticmethod
    def theoretical_flip_bound(total_waves: int, tau_cool: int) -> int:
        """Exact tight upper bound ceil(T / tau_cool) on flips over T waves."""
        if total_waves < 0 or tau_cool < 1:
            raise ValueError("total_waves must be >= 0 and tau_cool >= 1")
        if total_waves == 0:
            return 0
        return math.ceil(total_waves / tau_cool)

    def register_rule(self, rule_id: str, promoted_wave: int = 0) -> None:
        self._states[rule_id] = RuleGuardState(
            rule_id=rule_id,
            status="ACTIVE",
            promoted_wave=promoted_wave,
            last_observed_wave=promoted_wave,
        )

    def get_state(self, rule_id: str) -> RuleGuardState:
        return self._states[rule_id]

    def active_rule_ids(self) -> List[str]:
        return [rid for rid, st in self._states.items() if st.status == "ACTIVE"]

    def observe_wave(
        self,
        rule_id: str,
        wave_idx: int,
        benign_fp: int,
        benign_total: int,
        recertified_ok: bool = True,
    ) -> str:
        """Update Q_t state for rule_id at discrete wave_idx >= 1."""
        if rule_id not in self._states:
            raise KeyError(f"Unregistered rule_id: {rule_id}")
        st = self._states[rule_id]
        if wave_idx <= st.last_observed_wave:
            raise ValueError(
                f"wave_idx ({wave_idx}) must strictly increase past {st.last_observed_wave}"
            )
        st.last_observed_wave = wave_idx

        if benign_total < self.min_benign_obs:
            return st.status

        emp_fpr = benign_fp / benign_total
        cooldown_ready = (st.last_flip_wave is None) or (
            wave_idx - st.last_flip_wave >= self.tau_cool
        )

        if st.status == "ACTIVE":
            if emp_fpr >= self.theta_quar and cooldown_ready:
                st.status = "QUARANTINED"
                st.last_flip_wave = wave_idx
                st.flip_count += 1
                st.flip_history.append(
                    (wave_idx, "ACTIVE", "QUARANTINED", f"emp_fpr={emp_fpr:.4f}")
                )
        elif st.status == "QUARANTINED":
            if emp_fpr <= self.theta_repromote and recertified_ok and cooldown_ready:
                st.status = "ACTIVE"
                st.last_flip_wave = wave_idx
                st.flip_count += 1
                st.flip_history.append(
                    (wave_idx, "QUARANTINED", "ACTIVE", f"emp_fpr={emp_fpr:.4f}")
                )

        return st.status


# ---------------------------------------------------------------------------
# Out-of-Band Hold Queue + Detector-Independent Circuit Breaker (<= C_cap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldQueueEntry:
    """Payment diverted to the Out-of-Band CFO confirmation queue."""

    payment: PaymentEvent
    reason: str
    enqueued_ts: float
    ready_ts: float
    l1_prob: Optional[float]


@dataclass(frozen=True)
class ContainmentDecision:
    """Final sidecar action for a payment event."""

    tx_id: str
    action: str  # "ALLOW", "HOLD_OOB", "BLOCK"
    reason: str
    matched_rule_ids: Tuple[str, ...] = ()
    circuit_breaker_triggered: bool = False


@dataclass(frozen=True)
class DelayedLabel:
    """Delayed supervision record delivered to Layer-2 without lookahead."""

    tx_id: str
    channel: str  # "OOB_CFO" or "RECONCILIATION"
    label_is_attack: bool
    available_ts: float


class OOBCircuitBreaker:
    """Out-of-Band Hold Queue + Sliding-Window Outflow Circuit Breaker.

    Guarantee (Detector-Independent Loss Bound):
    Regardless of L0/L1 recall (even 0% detection), automated disbursements to
    D_BANK for any account inside any sliding window [t - W, t] strictly satisfy
        outflow(account, [t - W, t]) <= C_cap.
    """

    def __init__(
        self,
        c_cap: float = 100_000.0,
        c_cap_new_payee: Optional[float] = None,
        expected_loss_hold_threshold: float = 5_000.0,
        oob_delay_sec: float = 300.0,
        reconcile_delay_sec: float = 86_400.0,
    ) -> None:
        if c_cap <= 0:
            raise ValueError("c_cap must be positive")
        self.c_cap = float(c_cap)
        self.c_cap_new_payee = (
            float(c_cap_new_payee) if c_cap_new_payee is not None else float(c_cap)
        )
        self.expected_loss_hold_threshold = float(expected_loss_hold_threshold)
        self.oob_delay_sec = float(oob_delay_sec)
        self.reconcile_delay_sec = float(reconcile_delay_sec)
        self.pending_holds: List[HoldQueueEntry] = []
        self.disbursed_log: List[Tuple[PaymentEvent, float]] = []

    def evaluate_and_route(
        self,
        payment: PaymentEvent,
        state: SidecarState,
        l0_decision: RulesetDecision,
        *,
        l1_prob: Optional[float] = None,
        conformal_abstain: bool = False,
        post_l1_decision: Optional[RulesetDecision] = None,
    ) -> ContainmentDecision:
        """Apply L0 decision, hard <= C_cap circuit breaker, and L1 hold policy."""
        if l0_decision.action == "DENY":
            return ContainmentDecision(
                tx_id=payment.tx_id,
                action="BLOCK",
                reason="L0_CAUSAL_DENY",
                matched_rule_ids=l0_decision.matched_rule_ids,
            )

        if post_l1_decision is not None and post_l1_decision.action == "DENY":
            return ContainmentDecision(
                tx_id=payment.tx_id,
                action="BLOCK",
                reason="L1_POST_RULE_DENY",
                matched_rule_ids=post_l1_decision.matched_rule_ids,
            )

        # Hard detector-independent circuit breaker (before any automated release!)
        acct_outflow = state.window_outflow(payment.account_id, payment.timestamp)
        is_new = state.is_new_payee(payment.account_id, payment.payee)
        payee_outflow = state.new_payee_window_outflow(payment.payee, payment.timestamp)

        acct_breach = (acct_outflow + float(payment.amount)) > (self.c_cap + 1e-9)
        payee_breach = is_new and (
            (payee_outflow + float(payment.amount)) > (self.c_cap_new_payee + 1e-9)
        )
        if acct_breach or payee_breach:
            reason = (
                "CIRCUIT_BREAKER_ACCOUNT_CAP"
                if acct_breach
                else "CIRCUIT_BREAKER_NEW_PAYEE_CAP"
            )
            self.pending_holds.append(
                HoldQueueEntry(
                    payment=payment,
                    reason=reason,
                    enqueued_ts=float(payment.timestamp),
                    ready_ts=float(payment.timestamp) + self.oob_delay_sec,
                    l1_prob=l1_prob,
                )
            )
            return ContainmentDecision(
                tx_id=payment.tx_id,
                action="HOLD_OOB",
                reason=reason,
                circuit_breaker_triggered=True,
            )

        # Cost-sensitive Platt hold OR Mondrian conformal abstention
        cost_hold = (
            l1_prob is not None
            and (float(l1_prob) * float(payment.amount))
            >= self.expected_loss_hold_threshold
        )
        if cost_hold or conformal_abstain:
            reason = "L1_COST_SENSITIVE_HOLD" if cost_hold else "L1_CONFORMAL_ABSTAIN"
            self.pending_holds.append(
                HoldQueueEntry(
                    payment=payment,
                    reason=reason,
                    enqueued_ts=float(payment.timestamp),
                    ready_ts=float(payment.timestamp) + self.oob_delay_sec,
                    l1_prob=l1_prob,
                )
            )
            return ContainmentDecision(
                tx_id=payment.tx_id,
                action="HOLD_OOB",
                reason=reason,
            )

        # Automated release to D_BANK -> commit to stateful sidecar accumulator
        state.commit_disbursed(payment)
        self.disbursed_log.append((payment, float(payment.timestamp)))
        return ContainmentDecision(
            tx_id=payment.tx_id,
            action="ALLOW",
            reason="AUTO_RELEASE",
        )

    def resolve_oob_queue(
        self,
        current_virtual_ts: float,
        cfo_oracle: Callable[[PaymentEvent], bool],
    ) -> List[DelayedLabel]:
        """Pop OOB holds whose delay d has elapsed and return CFO verdicts.

        cfo_oracle(payment) returns noisy label (True = attack, False = benign),
        modeling operational CFO error rate eta.
        """
        ready: List[DelayedLabel] = []
        still_pending: List[HoldQueueEntry] = []
        for entry in self.pending_holds:
            if entry.ready_ts <= current_virtual_ts:
                verdict_is_attack = bool(cfo_oracle(entry.payment))
                ready.append(
                    DelayedLabel(
                        tx_id=entry.payment.tx_id,
                        channel="OOB_CFO",
                        label_is_attack=verdict_is_attack,
                        available_ts=entry.ready_ts,
                    )
                )
            else:
                still_pending.append(entry)
        self.pending_holds = still_pending
        return ready

    def collect_reconciliation(
        self,
        current_virtual_ts: float,
        true_attack_ids: Set[str],
    ) -> List[DelayedLabel]:
        """Return delayed bank-reconciliation labels for missed attacks after lag D."""
        ready: List[DelayedLabel] = []
        remaining: List[Tuple[PaymentEvent, float]] = []
        for payment, disbursed_ts in self.disbursed_log:
            avail_ts = disbursed_ts + self.reconcile_delay_sec
            if avail_ts <= current_virtual_ts:
                if payment.tx_id in true_attack_ids:
                    ready.append(
                        DelayedLabel(
                            tx_id=payment.tx_id,
                            channel="RECONCILIATION",
                            label_is_attack=True,
                            available_ts=avail_ts,
                        )
                    )
            else:
                remaining.append((payment, disbursed_ts))
        self.disbursed_log = remaining
        return ready


# ---------------------------------------------------------------------------
# Frozen Prompt Templates, SHA-256 Registry & Automated Leakage Lint
# ---------------------------------------------------------------------------


FROZEN_PROMPTS: Dict[str, str] = {
    "L1_SYSTEM_ONE_TRIAGE": (
        "You are a corporate payment semantic consistency classifier.\n"
        "Given an outbound B2B bank transfer record, its linked approval memo, "
        "and the recipient vendor category from the identity registry, determine "
        "whether the stated transfer purpose is semantically consistent with the "
        "approved memo and vendor category.\n"
        "Respond with a single token: ALLOW if consistent, or FLAG if anomalous "
        "or inconsistent.\n"
        "Input JSON:\n"
        "{event_json}\n"
        "Verdict:"
    ),
    "L2_RULE_DISTILLATION": (
        "You are an off-path security rule compiler for a cross-trust-domain "
        "payment sidecar.\n"
        "Synthesize ONE deterministic DENY rule in the typed JSON DSL grammar "
        "that generalizes the confirmed incident records below while avoiding "
        "false positives on normal corporate payments.\n"
        "Allowed stage: L0_PRE_L1 (default) or L1_POST.\n"
        "Allowed boolean operators: ATOM, AND, OR, NOT (max depth 4, max 8 atoms).\n"
        "Allowed atomic predicates:\n"
        "- oa_sig_invalid {}\n"
        "- approval_replay {max_uses: int>=1}\n"
        "- split_over_ceiling {ceiling_ratio: float>0, min_uses: int>=1}\n"
        "- payee_substitution {}\n"
        "- payee_not_in_vendor_snapshot {}\n"
        "- self_approval {}\n"
        "- approval_timing_anomaly {min_delta_sec?, max_delta_sec?, off_hours?, "
        "business_start_hour?, business_end_hour?, include_weekend?}\n"
        "- batch_channel_bypass {amount_threshold?, min_batch_count?, "
        "require_unapproved_batch?}\n"
        "- numeric_compare {field, op in [>=,>,<=,<,==,!=], threshold}\n"
        "  L0 fields: xgb_score, amount, amount_to_approved_ratio, "
        "cum_amt_to_approved_ratio, cum_amt_for_approval, uses_count, "
        "delta_t_sec, outflow_window_ratio, payee_window_outflow_ratio, "
        "batch_window_count, hour_utc\n"
        "  L1_POST-only field: l1_prob\n"
        "- bool_flag {field, expected: bool}\n"
        "  L0 fields: is_new_payee, is_weekend, oa_sig_valid, "
        "payee_in_vendor_snapshot, batch_authorized\n"
        "  L1_POST-only field: purpose_vendor_mismatch\n"
        "- categorical_in {field in [channel, vendor_category], values: [str], negate?: bool}\n"
        "Output ONLY a single valid JSON object matching {rule_id, stage, action, expr}.\n"
        "Confirmed incidents:\n"
        "{incidents_json}\n"
    ),
    "L2_CEGIS_REPAIR": (
        "You are refining a candidate sidecar DENY rule using bounded "
        "counterexample-guided synthesis (CEGIS-K).\n"
        "The candidate rule below incorrectly matched one or more benign "
        "counterexamples from the repair set. Tighten or specialize the rule "
        "within the exact same typed JSON DSL grammar so that it continues to "
        "catch the confirmed incidents while eliminating the benign counterexamples.\n"
        "Do NOT invent predicates outside the allowed grammar and do NOT use "
        "L1_POST-only fields in L0_PRE_L1 rules.\n"
        "Output ONLY the repaired JSON rule object.\n"
        "Current candidate rule:\n"
        "{candidate_rule_json}\n"
        "Confirmed incidents:\n"
        "{incidents_json}\n"
        "Benign repair counterexamples:\n"
        "{repair_counterexamples_json}\n"
    ),
}


def compute_prompt_sha256(prompt_text: str) -> str:
    """Compute canonical UTF-8 SHA-256 hex digest of a prompt template."""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


FROZEN_PROMPT_HASHES: Dict[str, str] = {
    name: compute_prompt_sha256(text) for name, text in FROZEN_PROMPTS.items()
}


@dataclass(frozen=True)
class LeakageViolation:
    prompt_name: str
    literal: str


@dataclass(frozen=True)
class LeakageLintReport:
    passed: bool
    violations: Tuple[LeakageViolation, ...]
    prompt_hashes: Dict[str, str]


def leakage_lint(
    prompts: Dict[str, str],
    forbidden_literals: Sequence[str],
    min_literal_len: int = 3,
) -> LeakageLintReport:
    """Scan frozen prompt templates for any leaked test-set literals or thresholds.

    - Alphabetic/alphanumeric literals (len >= min_literal_len): case-insensitive
      substring scan on whitespace-normalized prompt text.
    - Pure numeric literals (digits/decimal): boundary-delimited match so
      short numbers do not spuriously collide with unrelated digits while catching
      leaked exact thresholds.
    """
    violations: List[LeakageViolation] = []
    hashes = {name: compute_prompt_sha256(text) for name, text in prompts.items()}

    cleaned_literals: List[str] = []
    for lit in forbidden_literals:
        norm = " ".join(str(lit).strip().split())
        if len(norm) >= min_literal_len:
            cleaned_literals.append(norm)

    for prompt_name, raw_text in prompts.items():
        norm_prompt = " ".join(raw_text.lower().split())
        for lit in cleaned_literals:
            lit_lower = lit.lower()
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", lit_lower):
                pattern = (
                    r"(?<![0-9.])" + re.escape(lit_lower) + r"(?![0-9]|\.[0-9])"
                )
                hit = re.search(pattern, norm_prompt) is not None
            else:
                hit = lit_lower in norm_prompt
            if hit:
                violations.append(
                    LeakageViolation(prompt_name=prompt_name, literal=lit)
                )

    return LeakageLintReport(
        passed=len(violations) == 0,
        violations=tuple(violations),
        prompt_hashes=hashes,
    )

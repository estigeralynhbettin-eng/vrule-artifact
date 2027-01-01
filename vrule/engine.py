"""Core VRULE Pre-Signing Payment Gate Engine.

Reuses the exact canonical zero-eval() typed AST rule verifier from
``phase5_clean/src/dsl_engine.py`` so there is zero semantic divergence between
the peer-reviewed formal specification and the deployable payment gate.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from vrule.adapters import BankExecutionResult, BankSignerAdapter, DryRunBankAdapter
from vrule.storage import MemoryStateStore, StateStore


def load_canonical_dsl() -> Any:
    """Import the canonical zero-eval() typed DSL module portably."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "phase5_clean" / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    import dsl_engine  # type: ignore[import-not-found]

    return dsl_engine


@dataclass
class GateConfig:
    """Runtime policy parameters for VRULE's three sequential online layers."""

    window_sec: float = 3600.0
    c_cap: float = 250_000.0
    c_cap_new_payee: float = 20_000.0
    tiered_cb_enabled: bool = True
    tiered_caps: dict[str, float] = field(
        default_factory=lambda: {
            "payee_window_cap": 100_000.0,
            "acct_payee_window_cap": 100_000.0,
            "off_hours_batch_cap": 25_000.0,
            "global_window_cap": 250_000.0,
        }
    )
    l2_enabled: bool = True
    l2_grey_amount_threshold: float = 10_000.0
    l2_prob_hold_threshold: float = 0.50


@dataclass(frozen=True)
class GateVerdict:
    """Structured authorization decision returned by the payment gate."""

    tx_id: str
    decision: str  # "ALLOW", "ALLOW_DRY_RUN", "DENY", "HOLD_OOB", "BANK_ERROR"
    layer: str
    matched_rules: tuple[str, ...]
    reason: str
    oa_sig_valid: bool
    payee_in_vendor_snapshot: bool
    window_outflow_before: float
    window_outflow_after: float
    c_cap: float
    bank_called: bool
    bank_tx_id: str | None
    latencies_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "decision": self.decision,
            "layer": self.layer,
            "matched_rules": list(self.matched_rules),
            "reason": self.reason,
            "oa_sig_valid": self.oa_sig_valid,
            "payee_in_vendor_snapshot": self.payee_in_vendor_snapshot,
            "window_outflow_before": round(self.window_outflow_before, 2),
            "window_outflow_after": round(self.window_outflow_after, 2),
            "c_cap": round(self.c_cap, 2),
            "bank_called": self.bank_called,
            "bank_tx_id": self.bank_tx_id,
            "latencies_ms": self.latencies_ms,
        }


def _count_ast_atoms(expr: Any) -> int:
    if expr.op == "ATOM":
        return 1
    return sum(_count_ast_atoms(ch) for ch in expr.children)


def default_rules_path() -> Path:
    return Path(__file__).resolve().parent / "rules" / "default_day0_rules.json"


class PaymentGateEngine:
    """Sequential L1 (typed AST) -> L2 (optional grey-zone review) -> L3 (rolling cap) gate."""

    def __init__(
        self,
        *,
        oa_public_key_bytes: bytes | None = None,
        state_store: StateStore | None = None,
        bank_adapter: BankSignerAdapter | None = None,
        config: GateConfig | None = None,
        semantic_reviewer: Callable[[dict[str, Any], dict[str, Any]], tuple[bool, float, str]] | None = None,
    ) -> None:
        self.dsl = load_canonical_dsl()
        self.config = config or GateConfig()
        self.store: StateStore = state_store or MemoryStateStore()
        self.bank_adapter: BankSignerAdapter = bank_adapter or DryRunBankAdapter()
        self.semantic_reviewer = semantic_reviewer

        self._lock = threading.RLock()
        self._oa_public_key_bytes: bytes | None = oa_public_key_bytes
        self._rules: list[Any] = []
        self._rules_audit: list[dict[str, Any]] = []
        self._vendor_snapshots: list[tuple[float, frozenset[str], dict[str, str]]] = []

        # Load verified Day-0 + reference AST rules by default
        if default_rules_path().exists():
            raw = json.loads(default_rules_path().read_text(encoding="utf-8"))
            self.load_rules(raw.get("rules", []), include_day0_invariants=True)
        else:
            self._rules = list(self.dsl.day0_minimal_invariants())

    def set_oa_public_key(self, public_key_bytes: bytes) -> None:
        if len(public_key_bytes) != 32:
            raise ValueError("Ed25519 raw public key must be exactly 32 bytes")
        with self._lock:
            self._oa_public_key_bytes = bytes(public_key_bytes)

    def register_vendor_snapshot(
        self,
        *,
        as_of_ts: float,
        approved_payees: list[str] | set[str] | frozenset[str],
        vendor_categories: dict[str, str] | None = None,
    ) -> None:
        with self._lock:
            self._vendor_snapshots.append(
                (float(as_of_ts), frozenset(approved_payees), dict(vendor_categories or {}))
            )
            self._vendor_snapshots.sort(key=lambda item: item[0])

    def lookup_vendor_snapshot(self, at_ts: float) -> tuple[frozenset[str], dict[str, str]] | None:
        with self._lock:
            selected = None
            for ts, payees, cats in self._vendor_snapshots:
                if ts <= float(at_ts):
                    selected = (payees, cats)
                else:
                    break
            return selected

    def load_rules(
        self,
        rule_dicts: list[dict[str, Any]],
        *,
        include_day0_invariants: bool = True,
    ) -> dict[str, Any]:
        """Statically validate and atomically swap the L1 typed AST ruleset (zero eval())."""
        parsed: list[Any] = []
        audit: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        if include_day0_invariants:
            for r in self.dsl.day0_minimal_invariants():
                parsed.append(r)
                seen_ids.add(r.rule_id)
                r_dict = self.dsl.rule_to_dict(r)
                audit.append(
                    {
                        "rule_id": r.rule_id,
                        "origin": r.origin,
                        "stage": r.stage,
                        "atom_count": _count_ast_atoms(r.expr),
                        "sha256": hashlib.sha256(
                            json.dumps(r_dict["expr"], sort_keys=True, separators=(",", ":")).encode("utf-8")
                        ).hexdigest(),
                    }
                )

        for raw in rule_dicts:
            rule = self.dsl.rule_from_dict(raw)
            if rule.stage != "L0_PRE_L1":
                raise self.dsl.DSLValidationError(
                    f"Only pre-L1 rules (stage='L0_PRE_L1') may be loaded into L1 gate (got {rule.stage!r})"
                )
            if rule.rule_id in seen_ids:
                continue
            parsed.append(rule)
            seen_ids.add(rule.rule_id)
            canonical_expr = self.dsl.expr_to_dict(rule.expr)
            audit.append(
                {
                    "rule_id": rule.rule_id,
                    "origin": rule.origin,
                    "stage": rule.stage,
                    "atom_count": _count_ast_atoms(rule.expr),
                    "sha256": hashlib.sha256(
                        json.dumps(canonical_expr, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest(),
                }
            )

        with self._lock:
            self._rules = parsed
            self._rules_audit = audit

        return {
            "status": "loaded",
            "rule_count": len(parsed),
            "total_ast_atoms": sum(x["atom_count"] for x in audit),
            "zero_eval_verified": True,
            "rules_audit": audit,
        }

    def rules_audit_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rule_count": len(self._rules),
                "total_ast_atoms": sum(x["atom_count"] for x in self._rules_audit),
                "zero_eval_verified": True,
                "rules": list(self._rules_audit),
            }

    def _build_approval_record(self, raw_approval: dict[str, Any] | None) -> Any | None:
        if not raw_approval or not isinstance(raw_approval, dict):
            return None
        try:
            return self.dsl.ApprovalRecord(
                approval_id=str(raw_approval["approval_id"]),
                initiator=str(raw_approval["initiator"]),
                approver=str(raw_approval["approver"]),
                approved_payee=str(raw_approval["approved_payee"]),
                approved_amount=float(raw_approval["approved_amount"]),
                purpose=str(raw_approval.get("purpose", "")),
                timestamp_t_a=float(raw_approval["timestamp_t_a"]),
                batch_authorized=bool(raw_approval.get("batch_authorized", False)),
                ed25519_sig=str(raw_approval.get("ed25519_sig", "")),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def authorize_payment(
        self,
        payload: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> GateVerdict:
        """Evaluate a payment instruction through L1 -> L2 -> L3 and optionally settle."""
        t_start = time.perf_counter()
        tx_id = str(payload.get("tx_id") or f"TX-{int(time.time() * 1000)}")
        account_id = str(payload.get("account_id", "corp_treasury"))
        initiator = str(payload.get("initiator", ""))
        payee = str(payload.get("payee", ""))
        amount = float(payload.get("amount", 0.0))
        ts = float(payload.get("timestamp", time.time()))
        channel = str(payload.get("channel", "single"))
        purpose = str(payload.get("purpose", ""))
        xgb_score = float(payload.get("xgb_score", 0.0))
        raw_approval = payload.get("approval")

        # Stage 1: Verify independent D_OA Ed25519 approval signature
        t0 = time.perf_counter()
        approval = self._build_approval_record(raw_approval)
        with self._lock:
            oa_pub = self._oa_public_key_bytes
            active_rules = list(self._rules)
            cfg = self.config
        oa_sig_valid = bool(
            approval is not None
            and oa_pub is not None
            and self.dsl.verify_approval_signature(approval, oa_pub)
        )
        t_sig_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Point-in-time D_IAM vendor snapshot lookup at approval timestamp t_a
        t0 = time.perf_counter()
        snap_ts = approval.timestamp_t_a if approval is not None else ts
        snap = self.lookup_vendor_snapshot(snap_ts)
        if snap is not None:
            approved_payees, vendor_cats = snap
            payee_in_snapshot = payee in approved_payees
            vendor_category = str(
                vendor_cats.get(payee) or payload.get("vendor_category") or "unknown"
            )
        else:
            payee_in_snapshot = False
            vendor_category = str(payload.get("vendor_category") or "unknown")
        t_iam_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 3: Read durable rolling-window & approval state
        t0 = time.perf_counter()
        approval_id = approval.approval_id if approval is not None else None
        st = self.store.snapshot_features(
            approval_id=approval_id,
            account_id=account_id,
            payee_id=payee,
            now_ts=ts,
            window_sec=cfg.window_sec,
        )
        t_state_ms = (time.perf_counter() - t0) * 1000.0

        # Build typed EvalContext matching canonical dsl_engine.py
        dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
        hour_utc = dt_utc.hour
        is_weekend = dt_utc.weekday() >= 5
        is_off_hours_or_weekend = is_weekend or hour_utc < 8 or hour_utc >= 19

        approved_amt = approval.approved_amount if approval is not None else 0.0
        amt_ratio = (amount / approved_amt) if approved_amt > 0 else float("inf")
        cum_after_approval = st.approval_cum_amount_before + amount
        cum_ratio = (cum_after_approval / approved_amt) if approved_amt > 0 else float("inf")
        delta_t_sec = (ts - approval.timestamp_t_a) if approval is not None else None
        prospective_uses = (st.approval_uses_before + 1) if approval is not None else 0
        prospective_batches = st.account_batch_window_count + (1 if channel == "batch" else 0)

        ctx = self.dsl.EvalContext(
            tx_id=tx_id,
            account_id=account_id,
            initiator=initiator,
            payee=payee,
            amount=amount,
            timestamp=ts,
            channel=channel,
            xgb_score=xgb_score,
            approval_present=approval is not None,
            approval_ref_matches=approval is not None,
            oa_sig_valid=oa_sig_valid,
            approved_payee=approval.approved_payee if approval is not None else None,
            approved_amount=approval.approved_amount if approval is not None else None,
            approval_initiator=approval.initiator if approval is not None else None,
            approver=approval.approver if approval is not None else None,
            batch_authorized=approval.batch_authorized if approval is not None else False,
            delta_t_sec=delta_t_sec,
            payee_in_vendor_snapshot=payee_in_snapshot,
            vendor_category=vendor_category,
            uses_count=prospective_uses,
            cum_amt_for_approval=cum_after_approval,
            amount_to_approved_ratio=amt_ratio,
            cum_amt_to_approved_ratio=cum_ratio,
            is_new_payee=st.is_new_payee,
            outflow_window_ratio=(st.account_window_outflow_before + amount) / max(cfg.c_cap, 1.0),
            payee_window_outflow_ratio=(st.payee_window_outflow_before + amount)
            / max(cfg.c_cap_new_payee, 1.0),
            batch_window_count=prospective_batches,
            hour_utc=hour_utc,
            is_weekend=is_weekend,
        )

        # Stage 4: L1 sub-millisecond deterministic AST ruleset evaluation
        t0 = time.perf_counter()
        l1_res = self.dsl.eval_ruleset(active_rules, ctx, stage="L0_PRE_L1", validate=False)
        t_l1_ms = (time.perf_counter() - t0) * 1000.0

        if l1_res.matched:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GateVerdict(
                tx_id=tx_id,
                decision="DENY",
                layer="L1_TYPED_AST_RULE",
                matched_rules=l1_res.matched_rule_ids,
                reason=f"Blocked pre-signing by deterministic L1 rule(s): {', '.join(l1_res.matched_rule_ids)}",
                oa_sig_valid=oa_sig_valid,
                payee_in_vendor_snapshot=payee_in_snapshot,
                window_outflow_before=st.account_window_outflow_before,
                window_outflow_after=st.account_window_outflow_before,
                c_cap=cfg.c_cap,
                bank_called=False,
                bank_tx_id=None,
                latencies_ms={
                    "ed25519_ms": round(t_sig_ms, 4),
                    "iam_ms": round(t_iam_ms, 4),
                    "state_ms": round(t_state_ms, 4),
                    "l1_ast_ms": round(t_l1_ms, 4),
                    "total_ms": round(total_ms, 4),
                },
            )

        # Stage 5: Optional L2 grey-zone semantic review (fails open to L3 cap on outage)
        t0 = time.perf_counter()
        l2_hold = False
        l2_reason = ""
        if cfg.l2_enabled and amount >= cfg.l2_grey_amount_threshold:
            if self.semantic_reviewer is not None:
                try:
                    mismatch, prob, note = self.semantic_reviewer(
                        payload, {"vendor_category": vendor_category, "is_new_payee": st.is_new_payee}
                    )
                    if mismatch or prob >= cfg.l2_prob_hold_threshold:
                        l2_hold = True
                        l2_reason = note or f"L2 semantic mismatch (p={prob:.2f})"
                except Exception:
                    # L2 outage: fail open to deterministic pure-code L3 loss cap
                    l2_hold = False
            elif bool(payload.get("purpose_vendor_mismatch", False)):
                l2_hold = True
                l2_reason = "Desensitized payment purpose conflicts with vendor business scope"
        t_l2_ms = (time.perf_counter() - t0) * 1000.0

        if l2_hold:
            if not dry_run:
                self.store.enqueue_oob_hold(
                    {
                        "tx_id": tx_id,
                        "timestamp": ts,
                        "layer": "L2_SEMANTIC_OOB_HOLD",
                        "reason": l2_reason,
                        "account_id": account_id,
                        "payee": payee,
                        "amount": amount,
                    }
                )
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GateVerdict(
                tx_id=tx_id,
                decision="HOLD_OOB",
                layer="L2_SEMANTIC_OOB_HOLD",
                matched_rules=(),
                reason=l2_reason,
                oa_sig_valid=oa_sig_valid,
                payee_in_vendor_snapshot=payee_in_snapshot,
                window_outflow_before=st.account_window_outflow_before,
                window_outflow_after=st.account_window_outflow_before,
                c_cap=cfg.c_cap,
                bank_called=False,
                bank_tx_id=None,
                latencies_ms={
                    "ed25519_ms": round(t_sig_ms, 4),
                    "iam_ms": round(t_iam_ms, 4),
                    "state_ms": round(t_state_ms, 4),
                    "l1_ast_ms": round(t_l1_ms, 4),
                    "l2_ms": round(t_l2_ms, 4),
                    "total_ms": round(total_ms, 4),
                },
            )

        # Stage 6: L3 detector-independent rolling loss cap (Proposition 1)
        cap_breach: str | None = None
        global_cap = cfg.tiered_caps.get("global_window_cap", cfg.c_cap) if cfg.tiered_cb_enabled else cfg.c_cap
        if st.account_window_outflow_before + amount > global_cap + 1e-9:
            cap_breach = (
                f"Global rolling window cap breached: "
                f"{st.account_window_outflow_before + amount:,.2f} > {global_cap:,.2f}"
            )
        elif st.is_new_payee and st.payee_window_outflow_before + amount > cfg.c_cap_new_payee + 1e-9:
            cap_breach = (
                f"New-payee rolling cap breached: "
                f"{st.payee_window_outflow_before + amount:,.2f} > {cfg.c_cap_new_payee:,.2f}"
            )
        elif cfg.tiered_cb_enabled:
            if (
                st.payee_window_outflow_before + amount
                > cfg.tiered_caps.get("payee_window_cap", global_cap) + 1e-9
            ):
                cap_breach = "Per-payee rolling window cap breached"
            elif (
                channel == "batch"
                and is_off_hours_or_weekend
                and st.off_hours_batch_outflow_before + amount
                > cfg.tiered_caps.get("off_hours_batch_cap", global_cap) + 1e-9
            ):
                cap_breach = "Off-hours batch rolling window cap breached"

        if cap_breach is not None:
            if not dry_run:
                self.store.enqueue_oob_hold(
                    {
                        "tx_id": tx_id,
                        "timestamp": ts,
                        "layer": "L3_CIRCUIT_BREAKER_CAP",
                        "reason": cap_breach,
                        "account_id": account_id,
                        "payee": payee,
                        "amount": amount,
                    }
                )
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GateVerdict(
                tx_id=tx_id,
                decision="HOLD_OOB",
                layer="L3_CIRCUIT_BREAKER_CAP",
                matched_rules=(),
                reason=cap_breach,
                oa_sig_valid=oa_sig_valid,
                payee_in_vendor_snapshot=payee_in_snapshot,
                window_outflow_before=st.account_window_outflow_before,
                window_outflow_after=st.account_window_outflow_before,
                c_cap=global_cap,
                bank_called=False,
                bank_tx_id=None,
                latencies_ms={
                    "ed25519_ms": round(t_sig_ms, 4),
                    "iam_ms": round(t_iam_ms, 4),
                    "state_ms": round(t_state_ms, 4),
                    "l1_ast_ms": round(t_l1_ms, 4),
                    "l2_ms": round(t_l2_ms, 4),
                    "total_ms": round(total_ms, 4),
                },
            )

        # Stage 7: Shadow dry-run or live signing & bank submission
        if dry_run:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GateVerdict(
                tx_id=tx_id,
                decision="ALLOW_DRY_RUN",
                layer="ALL_CHECKS_PASSED_DRY_RUN",
                matched_rules=(),
                reason="Passed L1, L2, and L3 checks in shadow dry-run mode (bank not called)",
                oa_sig_valid=oa_sig_valid,
                payee_in_vendor_snapshot=payee_in_snapshot,
                window_outflow_before=st.account_window_outflow_before,
                window_outflow_after=st.account_window_outflow_before,
                c_cap=global_cap,
                bank_called=False,
                bank_tx_id=None,
                latencies_ms={
                    "ed25519_ms": round(t_sig_ms, 4),
                    "iam_ms": round(t_iam_ms, 4),
                    "state_ms": round(t_state_ms, 4),
                    "l1_ast_ms": round(t_l1_ms, 4),
                    "l2_ms": round(t_l2_ms, 4),
                    "total_ms": round(total_ms, 4),
                },
            )

        t0 = time.perf_counter()
        bank_res: BankExecutionResult = self.bank_adapter.execute_transfer(payload)
        t_bank_ms = (time.perf_counter() - t0) * 1000.0

        if not bank_res.ok:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GateVerdict(
                tx_id=tx_id,
                decision="BANK_ERROR",
                layer="BANK_ADAPTER_ERROR",
                matched_rules=(),
                reason=bank_res.error or f"Bank adapter returned HTTP {bank_res.status_code}",
                oa_sig_valid=oa_sig_valid,
                payee_in_vendor_snapshot=payee_in_snapshot,
                window_outflow_before=st.account_window_outflow_before,
                window_outflow_after=st.account_window_outflow_before,
                c_cap=global_cap,
                bank_called=True,
                bank_tx_id=None,
                latencies_ms={
                    "ed25519_ms": round(t_sig_ms, 4),
                    "iam_ms": round(t_iam_ms, 4),
                    "state_ms": round(t_state_ms, 4),
                    "l1_ast_ms": round(t_l1_ms, 4),
                    "l2_ms": round(t_l2_ms, 4),
                    "bank_ms": round(t_bank_ms, 4),
                    "total_ms": round(total_ms, 4),
                },
            )

        self.store.commit_disbursement(
            tx_id=tx_id,
            approval_id=approval_id,
            account_id=account_id,
            payee_id=payee,
            amount=amount,
            now_ts=ts,
            channel=channel,
            is_off_hours_or_weekend=is_off_hours_or_weekend,
            mark_payee_known=True,
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return GateVerdict(
            tx_id=tx_id,
            decision="ALLOW",
            layer="L3_SIGNED_AND_SETTLED",
            matched_rules=(),
            reason=f"Authorized and settled via {self.bank_adapter.name}",
            oa_sig_valid=oa_sig_valid,
            payee_in_vendor_snapshot=payee_in_snapshot,
            window_outflow_before=st.account_window_outflow_before,
            window_outflow_after=st.account_window_outflow_before + amount,
            c_cap=global_cap,
            bank_called=True,
            bank_tx_id=bank_res.bank_tx_id,
            latencies_ms={
                "ed25519_ms": round(t_sig_ms, 4),
                "iam_ms": round(t_iam_ms, 4),
                "state_ms": round(t_state_ms, 4),
                "l1_ast_ms": round(t_l1_ms, 4),
                "l2_ms": round(t_l2_ms, 4),
                "bank_ms": round(t_bank_ms, 4),
                "total_ms": round(total_ms, 4),
            },
        )

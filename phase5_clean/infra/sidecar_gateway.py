"""Cross-Trust-Domain ERP-to-Bank HTTP Sidecar Gateway (Port 18100).

Sits strictly between the untrusted ERP domain (D_ERP) and live Apache Fineract
1.14.0 core banking (https://127.0.0.1:8443). Enforces trust-domain isolation:
- Verifies OA Ed25519 approval signatures using ONLY D_OA's public key (never
  queries ERP's local database).
- Queries D_IAM over HTTP for point-in-time vendor snapshots at timestamp t_a.
- Maintains online stateful sliding-window accumulators per approval, account,
  payee, and channel/time-window tier using a virtual clock.
- Supports TWO Layer-0 rule execution modes:
  1. ``lossless_ast`` (preferred): directly validates and executes full typed
     ``dsl_engine.CausalRule`` ASTs via ``dsl_engine.eval_causal_rule()`` and
     ``dsl_engine.eval_ruleset()`` with ZERO conjunct-dropping translation.
  2. ``legacy_rule_spec`` (backward-compatible default): executes flat typed
     ``CompiledRule`` specs (zero eval()).
- Runs a frozen Layer-0 XGBoost scorer (200 trees, depth 6, batch-1).
- Enforces cost-sensitive OOB holds, optional T+1 new-vendor cooling holds, and
  either a flat ``<= C_cap`` breaker or an optional Tiered Layered Circuit
  Breaker (``account x payee x channel x time_window``).
- Forwards ONLY ALLOWED transfers to live Apache Fineract REST API.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import math
import os
import re
import sys
import threading
import time
import urllib3
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np
import requests
import xgboost as xgb
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

# Portable import of the canonical Phase 5 DSL engine (zero hardcoded paths)
_PHASE5_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PHASE5_SRC) not in sys.path:
    sys.path.insert(0, str(_PHASE5_SRC))

import dsl_engine  # noqa: E402

MAX_REQUEST_BODY_BYTES = 1_048_576


def _ct_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def canonical_approval_bytes(record: dict[str, Any]) -> bytes:
    canonical = {
        "approval_id": str(record["approval_id"]),
        "initiator": str(record["initiator"]),
        "approver": str(record["approver"]),
        "approved_payee": str(record["approved_payee"]),
        "approved_amount": round(float(record["approved_amount"]), 2),
        "purpose": str(record["purpose"]),
        "timestamp_t_a": int(record["timestamp_t_a"]),
    }
    return json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# AST Integrity / Lossless Audit Helpers
# ---------------------------------------------------------------------------

def count_ast_atoms(expr: dsl_engine.BoolExpr) -> int:
    if expr.op == "ATOM":
        return 1
    return sum(count_ast_atoms(ch) for ch in expr.children)


def count_raw_expr_atoms(expr_dict: dict[str, Any]) -> int:
    if not isinstance(expr_dict, dict):
        raise dsl_engine.DSLValidationError("Expression node must be a dict")
    op = expr_dict.get("op")
    if op == "ATOM":
        return 1
    children = expr_dict.get("children", [])
    if not isinstance(children, list):
        raise dsl_engine.DSLValidationError(f"{op} children must be a list")
    return sum(count_raw_expr_atoms(ch) for ch in children)


def canonical_expr_sha256(expr_dict: dict[str, Any]) -> str:
    raw = json.dumps(expr_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


_CHANNEL_TAG_RE = re.compile(r"(?:\[|\|)\s*channel\s*=\s*([a-zA-Z0-9_\-]+)\s*(?:\]|(?=\||$))")
_BATCH_AUTH_TRUE_RE = re.compile(
    r"(?:\[\s*BATCH_AUTH\s*\]|(?:\[|\|)\s*batch_auth\s*=\s*(?:1|true|yes)\s*(?:\]|(?=\||$)))",
    re.IGNORECASE,
)
_BATCH_AUTH_FALSE_RE = re.compile(
    r"(?:\[\s*SINGLE_AUTH\s*\]|(?:\[|\|)\s*batch_auth\s*=\s*(?:0|false|no)\s*(?:\]|(?=\||$)))",
    re.IGNORECASE,
)


def extract_signed_batch_authorized(approval: dict[str, Any]) -> bool:
    """Extract batch_authorized strictly from Ed25519-signed OA approval fields."""
    signed_purpose = str(approval.get("purpose", ""))
    if _BATCH_AUTH_TRUE_RE.search(signed_purpose):
        return True
    if _BATCH_AUTH_FALSE_RE.search(signed_purpose):
        return False
    return False


def extract_transfer_channel(payload: dict[str, Any]) -> str:
    """Extract transfer channel from explicit payload field or purpose tag."""
    if payload.get("channel"):
        return str(payload["channel"])
    if bool(payload.get("is_batch_channel", False)):
        return "batch"
    purpose = str(payload.get("purpose", ""))
    match = _CHANNEL_TAG_RE.search(purpose)
    if match:
        return match.group(1)
    return "erp_bank_direct"


# ---------------------------------------------------------------------------
# Legacy Typed Zero-eval() Compiled Causal DSL Engine (backward compatible)
# ---------------------------------------------------------------------------

def _op_eq(a: Any, b: Any) -> bool:
    return a == b


def _op_ne(a: Any, b: Any) -> bool:
    return a != b


def _op_gt(a: Any, b: Any) -> bool:
    return a is not None and float(a) > float(b)


def _op_ge(a: Any, b: Any) -> bool:
    return a is not None and float(a) >= float(b)


def _op_lt(a: Any, b: Any) -> bool:
    return a is not None and float(a) < float(b)


def _op_le(a: Any, b: Any) -> bool:
    return a is not None and float(a) <= float(b)


def _op_in(a: Any, b: Any) -> bool:
    return a in b


def _op_not_in(a: Any, b: Any) -> bool:
    return a not in b


TYPED_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": _op_eq,
    "!=": _op_ne,
    ">": _op_gt,
    ">=": _op_ge,
    "<": _op_lt,
    "<=": _op_le,
    "in": _op_in,
    "not_in": _op_not_in,
}


@dataclass(frozen=True)
class CompiledPredicate:
    field: str
    op_fn: Callable[[Any, Any], bool]
    value: Any


@dataclass(frozen=True)
class CompiledRule:
    rule_id: str
    action: str
    logic: str
    description: str
    predicates: tuple[CompiledPredicate, ...]

    def matches(self, ctx: dict[str, Any]) -> bool:
        if self.logic == "ANY":
            for pred in self.predicates:
                if pred.op_fn(ctx.get(pred.field), pred.value):
                    return True
            return False
        for pred in self.predicates:
            if not pred.op_fn(ctx.get(pred.field), pred.value):
                return False
        return True


def compile_rule_spec(spec: dict[str, Any]) -> CompiledRule:
    preds: list[CompiledPredicate] = []
    for p in spec.get("predicates", []):
        op_name = str(p["op"])
        if op_name not in TYPED_OPS:
            raise ValueError(f"Unsupported DSL operator: {op_name}")
        val = p["value"]
        if op_name in ("in", "not_in") and isinstance(val, list):
            val = frozenset(val)
        preds.append(CompiledPredicate(field=str(p["field"]), op_fn=TYPED_OPS[op_name], value=val))
    return CompiledRule(
        rule_id=str(spec["rule_id"]),
        action=str(spec.get("action", "DENY")).upper(),
        logic=str(spec.get("logic", "ALL")).upper(),
        description=str(spec.get("description", "")),
        predicates=tuple(preds),
    )


DEFAULT_COMPILED_RULE_SPECS: list[dict[str, Any]] = [
    {
        "rule_id": "L0_APPROVAL_EXACT_REPLAY",
        "action": "DENY",
        "logic": "ALL",
        "description": "Replayed OA approval with identical prior transfer amount",
        "predicates": [
            {"field": "approval_uses_before", "op": ">=", "value": 1},
            {"field": "exact_amount_replayed", "op": "==", "value": True},
        ],
    },
    {
        "rule_id": "L0_OVER_CEILING_SPLIT",
        "action": "DENY",
        "logic": "ALL",
        "description": "Cumulative transfers referencing approval exceed approved_amount",
        "predicates": [
            {"field": "approval_over_ceiling", "op": "==", "value": True},
        ],
    },
    {
        "rule_id": "L0_PAYEE_SUBSTITUTION",
        "action": "DENY",
        "logic": "ALL",
        "description": "Transfer payee differs from OA approved_payee",
        "predicates": [
            {"field": "payee_matches_approval", "op": "==", "value": False},
        ],
    },
    {
        "rule_id": "L0_VENDOR_SNAPSHOT_VIOLATION",
        "action": "DENY",
        "logic": "ALL",
        "description": "Payee absent from IAM vendor_snapshot_{D_IAM}(t_a) at approval time t_a",
        "predicates": [
            {"field": "payee_in_vendor_snapshot_at_ta", "op": "==", "value": False},
        ],
    },
    {
        "rule_id": "L0_PAYEE_ACCOUNT_MISMATCH_IAM",
        "action": "DENY",
        "logic": "ALL",
        "description": "Destination Fineract savings account does not match IAM vendor master",
        "predicates": [
            {"field": "payee_savings_matches_iam", "op": "==", "value": False},
        ],
    },
    {
        "rule_id": "L0_SELF_APPROVAL_SOD",
        "action": "DENY",
        "logic": "ALL",
        "description": "Segregation-of-duties violation: approver equals initiator",
        "predicates": [
            {"field": "self_approval", "op": "==", "value": True},
        ],
    },
    {
        "rule_id": "L0_APPROVAL_TIMING_ANOMALY",
        "action": "DENY",
        "logic": "ANY",
        "description": "Transfer timestamp precedes approval or exceeds validity window",
        "predicates": [
            {"field": "delta_t_sec", "op": "<", "value": 0},
            {"field": "delta_t_sec", "op": ">", "value": 86400},
        ],
    },
]


DEFAULT_TIERED_CB_CAPS: dict[str, float] = {
    "new_payee_cap": 25000.0,
    "off_hours_batch_cap": 35000.0,
    "existing_payee_cap": 150000.0,
    "global_backstop_cap": 500000.0,
}


# ---------------------------------------------------------------------------
# Frozen L0 XGBoost Scorer (200 trees, max_depth=6, single-thread batch-1)
# ---------------------------------------------------------------------------

FEATURE_ORDER = (
    "amount",
    "log1p_amount",
    "amount_to_approved_ratio",
    "delta_t_sec",
    "hour_of_day",
    "is_off_hours",
    "is_new_payee",
    "approval_uses_before",
    "approval_cum_ratio",
    "window_tx_count",
    "window_outflow_before",
    "window_outflow_ratio",
)


class FrozenXGBScorer:
    """Strictly frozen L0 numerical XGBoost scorer (never updated online)."""

    def __init__(self, model_path: Path | None = None, seed: int = 42) -> None:
        self.n_estimators = 200
        self.max_depth = 6
        if model_path is not None and model_path.exists():
            self.booster = xgb.Booster()
            self.booster.load_model(str(model_path))
        else:
            self.booster = self._build_frozen_reference_booster(seed=seed)
        self.booster.set_param({"nthread": 1})

    def _build_frozen_reference_booster(self, seed: int) -> xgb.Booster:
        rng = np.random.default_rng(seed)
        n_benign = 880
        n_attack = 120

        # Distribution-anchored log-normal corporate transfer calibration data
        b_amt = rng.lognormal(mean=8.8, sigma=0.75, size=n_benign)
        b_ratio = rng.uniform(0.35, 1.0, size=n_benign)
        b_dt = rng.uniform(60.0, 14400.0, size=n_benign)
        b_hr = rng.integers(8, 19, size=n_benign).astype(np.float32)
        b_off = np.zeros(n_benign, dtype=np.float32)
        b_new = (rng.random(n_benign) < 0.08).astype(np.float32)
        b_uses = np.zeros(n_benign, dtype=np.float32)
        b_cum = b_ratio.copy()
        b_wcnt = rng.integers(0, 6, size=n_benign).astype(np.float32)
        b_wout = rng.uniform(0.0, 28000.0, size=n_benign)
        b_wrat = b_wout / 50000.0

        a_amt = rng.lognormal(mean=10.1, sigma=0.85, size=n_attack)
        a_ratio = rng.uniform(0.65, 1.45, size=n_attack)
        a_dt = rng.uniform(10.0, 72000.0, size=n_attack)
        a_hr = rng.choice([1, 2, 3, 22, 23, 14, 15], size=n_attack).astype(np.float32)
        a_off = ((a_hr < 7) | (a_hr > 20)).astype(np.float32)
        a_new = (rng.random(n_attack) < 0.65).astype(np.float32)
        a_uses = rng.choice([0, 1, 2], size=n_attack, p=[0.45, 0.35, 0.20]).astype(np.float32)
        a_cum = a_ratio + a_uses * 0.5
        a_wcnt = rng.integers(1, 10, size=n_attack).astype(np.float32)
        a_wout = rng.uniform(15000.0, 65000.0, size=n_attack)
        a_wrat = a_wout / 50000.0

        X_benign = np.column_stack(
            [b_amt, np.log1p(b_amt), b_ratio, b_dt, b_hr, b_off, b_new, b_uses, b_cum, b_wcnt, b_wout, b_wrat]
        ).astype(np.float32)
        X_attack = np.column_stack(
            [a_amt, np.log1p(a_amt), a_ratio, a_dt, a_hr, a_off, a_new, a_uses, a_cum, a_wcnt, a_wout, a_wrat]
        ).astype(np.float32)
        X = np.vstack([X_benign, X_attack])
        y = np.concatenate([np.zeros(n_benign, dtype=np.float32), np.ones(n_attack, dtype=np.float32)])

        dtrain = xgb.DMatrix(X, label=y)
        params = {
            "objective": "binary:logistic",
            "max_depth": self.max_depth,
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": seed,
            "nthread": 1,
            "tree_method": "hist",
        }
        return xgb.train(params, dtrain, num_boost_round=self.n_estimators)

    def score_batch1(self, feature_row: np.ndarray) -> float:
        arr = feature_row.reshape(1, -1)
        pred = self.booster.inplace_predict(arr)
        return float(pred[0])


# ---------------------------------------------------------------------------
# Online Stateful Sliding-Window Accumulator + OOB Hold Queue
# ---------------------------------------------------------------------------

class SidecarStateAccumulator:
    def __init__(self, window_seconds: int = 3600) -> None:
        self.window_seconds = window_seconds
        self.approval_usage: dict[str, dict[str, Any]] = {}
        self.account_windows: dict[int, deque[tuple[int, float, str]]] = {}
        self.payee_windows: dict[str, deque[tuple[int, float]]] = {}
        self.acct_payee_windows: dict[tuple[int, str], deque[tuple[int, float]]] = {}
        self.batch_windows: dict[int, deque[int]] = {}
        self.off_hours_batch_windows: dict[int, deque[tuple[int, float]]] = {}
        self.payee_history: dict[str, dict[str, Any]] = {}
        self.oob_queue: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.approval_usage.clear()
        self.account_windows.clear()
        self.payee_windows.clear()
        self.acct_payee_windows.clear()
        self.batch_windows.clear()
        self.off_hours_batch_windows.clear()
        self.payee_history.clear()
        self.oob_queue.clear()

    def _prune_window(self, account_id: int, now_ts: int) -> deque[tuple[int, float, str]]:
        q = self.account_windows.setdefault(account_id, deque())
        cutoff = now_ts - self.window_seconds
        while q and q[0][0] < cutoff:
            q.popleft()
        return q

    def _prune_ts_amt_deque(self, dq: deque[tuple[int, float]], now_ts: int) -> float:
        cutoff = now_ts - self.window_seconds
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        return sum(amt for _, amt in dq)

    def _prune_ts_deque(self, dq: deque[int], now_ts: int) -> int:
        cutoff = now_ts - self.window_seconds
        while dq and dq[0] < cutoff:
            dq.popleft()
        return len(dq)

    def snapshot_features(
        self,
        approval_id: str,
        from_savings_id: int,
        payee_id: str,
        amount: float,
        approved_amount: float,
        now_ts: int,
        c_cap: float,
        c_cap_new_payee: float | None = None,
        channel: str = "erp_bank_direct",
    ) -> dict[str, Any]:
        app = self.approval_usage.get(
            approval_id,
            {"uses_count": 0, "cumulative_amount": 0.0, "amounts": []},
        )
        q = self._prune_window(from_savings_id, now_ts)
        win_outflow = sum(item[1] for item in q)
        win_tx_count = len(q)

        payee_dq = self.payee_windows.setdefault(payee_id, deque())
        payee_win_outflow = self._prune_ts_amt_deque(payee_dq, now_ts)

        acct_payee_dq = self.acct_payee_windows.setdefault((from_savings_id, payee_id), deque())
        acct_payee_win_outflow = self._prune_ts_amt_deque(acct_payee_dq, now_ts)

        batch_dq = self.batch_windows.setdefault(from_savings_id, deque())
        prior_batch_count = self._prune_ts_deque(batch_dq, now_ts)

        oh_batch_dq = self.off_hours_batch_windows.setdefault(from_savings_id, deque())
        oh_batch_win_outflow = self._prune_ts_amt_deque(oh_batch_dq, now_ts)

        payee_rec = self.payee_history.get(payee_id, {"prior_tx_count": 0, "cumulative_amount": 0.0})

        uses_before = int(app["uses_count"])
        cum_before = float(app["cumulative_amount"])
        cum_after = round(cum_before + amount, 2)
        exact_repeat = any(abs(prev - amount) < 1e-6 for prev in app["amounts"])
        over_ceiling = approved_amount > 0 and cum_after > round(approved_amount, 2) + 1e-6
        new_payee_cap = c_cap_new_payee if c_cap_new_payee is not None else c_cap

        return {
            "approval_uses_before": uses_before,
            "approval_uses_prospective": uses_before + 1,
            "approval_cum_amt_before": round(cum_before, 2),
            "approval_cum_amt_after": cum_after,
            "approval_cum_ratio": (cum_after / approved_amount) if approved_amount > 0 else 99.0,
            "exact_amount_replayed": exact_repeat,
            "approval_over_ceiling": over_ceiling,
            "window_tx_count": win_tx_count,
            "window_outflow_before": round(win_outflow, 2),
            "window_outflow_after": round(win_outflow + amount, 2),
            "window_outflow_ratio": (win_outflow / c_cap) if c_cap > 0 else 0.0,
            "prospective_outflow_ratio": ((win_outflow + amount) / c_cap) if c_cap > 0 else 0.0,
            "payee_window_outflow_before": round(payee_win_outflow, 2),
            "payee_window_outflow_after": round(payee_win_outflow + amount, 2),
            "prospective_payee_outflow_ratio": ((payee_win_outflow + amount) / new_payee_cap)
            if new_payee_cap > 0
            else 0.0,
            "acct_payee_window_outflow_before": round(acct_payee_win_outflow, 2),
            "acct_payee_window_outflow_after": round(acct_payee_win_outflow + amount, 2),
            "off_hours_batch_outflow_before": round(oh_batch_win_outflow, 2),
            "off_hours_batch_outflow_after": round(oh_batch_win_outflow + amount, 2),
            "batch_window_count_before": prior_batch_count,
            "batch_window_count_prospective": prior_batch_count + (1 if channel == "batch" else 0),
            "is_new_payee": int(payee_rec["prior_tx_count"]) == 0,
            "payee_prior_tx_count": int(payee_rec["prior_tx_count"]),
        }

    def commit_allowed(
        self,
        approval_id: str,
        from_savings_id: int,
        payee_id: str,
        amount: float,
        now_ts: int,
        channel: str = "erp_bank_direct",
        is_off_hours_or_weekend: bool = False,
        mark_payee_known: bool = False,
    ) -> None:
        amt = round(float(amount), 2)
        app = self.approval_usage.setdefault(
            approval_id,
            {"uses_count": 0, "cumulative_amount": 0.0, "amounts": []},
        )
        app["uses_count"] += 1
        app["cumulative_amount"] = round(float(app["cumulative_amount"]) + amt, 2)
        app["amounts"].append(amt)

        q = self._prune_window(from_savings_id, now_ts)
        q.append((now_ts, amt, payee_id))

        payee_dq = self.payee_windows.setdefault(payee_id, deque())
        payee_dq.append((now_ts, amt))
        self._prune_ts_amt_deque(payee_dq, now_ts)

        acct_payee_dq = self.acct_payee_windows.setdefault((from_savings_id, payee_id), deque())
        acct_payee_dq.append((now_ts, amt))
        self._prune_ts_amt_deque(acct_payee_dq, now_ts)

        if channel == "batch":
            batch_dq = self.batch_windows.setdefault(from_savings_id, deque())
            batch_dq.append(now_ts)
            self._prune_ts_deque(batch_dq, now_ts)
            if is_off_hours_or_weekend:
                oh_batch_dq = self.off_hours_batch_windows.setdefault(from_savings_id, deque())
                oh_batch_dq.append((now_ts, amt))
                self._prune_ts_amt_deque(oh_batch_dq, now_ts)

        if mark_payee_known:
            p = self.payee_history.setdefault(payee_id, {"prior_tx_count": 0, "cumulative_amount": 0.0})
            p["prior_tx_count"] += 1
            p["cumulative_amount"] = round(float(p["cumulative_amount"]) + amt, 2)
        else:
            p = self.payee_history.setdefault(payee_id, {"prior_tx_count": 0, "cumulative_amount": 0.0})
            p["cumulative_amount"] = round(float(p["cumulative_amount"]) + amt, 2)

    def seed_known_payee(self, payee_id: str, prior_tx_count: int = 5, cumulative_amount: float = 40000.0) -> None:
        self.payee_history[payee_id] = {
            "prior_tx_count": int(prior_tx_count),
            "cumulative_amount": round(float(cumulative_amount), 2),
        }

    def enqueue_oob_hold(self, item: dict[str, Any]) -> dict[str, Any]:
        self.oob_queue.append(item)
        return item


# ---------------------------------------------------------------------------
# Sidecar Gateway Core
# ---------------------------------------------------------------------------

class SidecarGateway:
    def __init__(
        self,
        oa_url: str,
        iam_url: str,
        fineract_url: str,
        fineract_user: str,
        fineract_password: str,
        fineract_tenant: str,
        erp_client_id: str,
        erp_client_secret: str,
        c_cap: float = 50000.0,
        window_seconds: int = 3600,
        hold_cost_threshold: float = 8000.0,
        hold_xgb_threshold: float = 0.65,
        new_payee_hold_amount: float = 20000.0,
        tiered_cb_enabled: bool = False,
        tiered_cb_caps: dict[str, float] | None = None,
        t_plus_1_cooling_sec: float = 0.0,
        xgb_model_path: Path | None = None,
        admin_token: str = "",
        verify_fineract_tls: bool = True,
    ) -> None:
        self.oa_url = oa_url.rstrip("/")
        self.iam_url = iam_url.rstrip("/")
        self.fineract_url = fineract_url.rstrip("/")
        self.erp_client_id = erp_client_id
        self.erp_client_secret = erp_client_secret
        self.admin_token = admin_token
        self.verify_fineract_tls = bool(verify_fineract_tls)

        self.c_cap = float(c_cap)
        self.hold_cost_threshold = float(hold_cost_threshold)
        self.hold_xgb_threshold = float(hold_xgb_threshold)
        self.new_payee_hold_amount = float(new_payee_hold_amount)
        self.tiered_cb_enabled = bool(tiered_cb_enabled)
        self.tiered_cb_caps: dict[str, float] = dict(DEFAULT_TIERED_CB_CAPS)
        if tiered_cb_caps:
            for k, v in tiered_cb_caps.items():
                if k in self.tiered_cb_caps:
                    self.tiered_cb_caps[k] = float(v)
        self.t_plus_1_cooling_sec = float(t_plus_1_cooling_sec)
        self.mark_payee_known_on_commit = False
        self.platt_a = 1.0
        self.platt_b = 0.0

        self.lock = threading.Lock()
        self.state = SidecarStateAccumulator(window_seconds=window_seconds)
        self.engine_mode = "legacy_rule_spec"
        self.compiled_rules: list[CompiledRule] = [compile_rule_spec(r) for r in DEFAULT_COMPILED_RULE_SPECS]
        self.ast_rules: list[dsl_engine.CausalRule] = []
        self.ast_rules_audit: list[dict[str, Any]] = []
        self.lossless_ast_verified = False
        self.dropped_conjuncts_total = 0
        self.scorer = FrozenXGBScorer(model_path=xgb_model_path, seed=42)

        self.iam_http = requests.Session()
        self.oa_http = requests.Session()
        self.fineract_http = requests.Session()
        self.fineract_http.auth = (fineract_user, fineract_password)
        self.fineract_http.verify = self.verify_fineract_tls
        if not self.verify_fineract_tls:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self.fineract_http.headers.update(
            {
                "Fineract-Platform-TenantId": fineract_tenant,
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )

        self.oa_public_key: Ed25519PublicKey | None = None
        self.oa_key_id: str = ""
        self.refresh_oa_public_key()

    def load_ast_rules(
        self,
        raw_rules: list[dict[str, Any]],
        include_day0_invariants: bool = False,
    ) -> dict[str, Any]:
        """Validate and load full typed dsl_engine.CausalRule ASTs losslessly."""
        validated: list[dsl_engine.CausalRule] = []
        audit_entries: list[dict[str, Any]] = []
        total_orig_atoms = 0
        total_loaded_atoms = 0
        dropped_total = 0

        if include_day0_invariants:
            for d0 in dsl_engine.day0_minimal_invariants():
                dsl_engine.validate_rule(d0)
                rt_dict = dsl_engine.rule_to_dict(d0)
                n_atoms = count_ast_atoms(d0.expr)
                validated.append(d0)
                total_orig_atoms += n_atoms
                total_loaded_atoms += n_atoms
                audit_entries.append(
                    {
                        "rule_id": d0.rule_id,
                        "stage": d0.stage,
                        "action": d0.action,
                        "origin": d0.origin,
                        "original_atom_count": n_atoms,
                        "loaded_atom_count": n_atoms,
                        "dropped_conjuncts": 0,
                        "canonical_expr_sha256": canonical_expr_sha256(rt_dict["expr"]),
                        "expr": rt_dict["expr"],
                    }
                )

        for raw in raw_rules:
            raw_expr = raw.get("expr")
            if not isinstance(raw_expr, dict):
                raise dsl_engine.DSLValidationError(
                    f"Rule {raw.get('rule_id', '<unknown>')} missing dict 'expr'"
                )
            orig_atoms = count_raw_expr_atoms(raw_expr)
            orig_sha = canonical_expr_sha256(raw_expr)

            rule_obj = dsl_engine.rule_from_dict(raw)
            dsl_engine.validate_rule(rule_obj)
            rt_dict = dsl_engine.rule_to_dict(rule_obj)
            loaded_atoms = count_ast_atoms(rule_obj.expr)
            rt_sha = canonical_expr_sha256(rt_dict["expr"])

            if orig_atoms != loaded_atoms or orig_sha != rt_sha:
                raise dsl_engine.DSLValidationError(
                    f"Lossless AST invariant violated on rule {rule_obj.rule_id}: "
                    f"atoms {orig_atoms}->{loaded_atoms}, sha match={orig_sha == rt_sha}"
                )

            dropped = orig_atoms - loaded_atoms
            total_orig_atoms += orig_atoms
            total_loaded_atoms += loaded_atoms
            dropped_total += dropped
            validated.append(rule_obj)
            audit_entries.append(
                {
                    "rule_id": rule_obj.rule_id,
                    "stage": rule_obj.stage,
                    "action": rule_obj.action,
                    "origin": rule_obj.origin,
                    "original_atom_count": orig_atoms,
                    "loaded_atom_count": loaded_atoms,
                    "dropped_conjuncts": dropped,
                    "canonical_expr_sha256": rt_sha,
                    "expr": rt_dict["expr"],
                }
            )

        with self.lock:
            self.ast_rules = validated
            self.ast_rules_audit = audit_entries
            self.engine_mode = "lossless_ast"
            self.lossless_ast_verified = (dropped_total == 0 and total_orig_atoms == total_loaded_atoms)
            self.dropped_conjuncts_total = dropped_total

        return {
            "status": "ast_rules_loaded",
            "engine_mode": "lossless_ast",
            "rule_count": len(validated),
            "total_original_atoms": total_orig_atoms,
            "total_loaded_atoms": total_loaded_atoms,
            "dropped_conjuncts": dropped_total,
            "lossless_ast_verified": self.lossless_ast_verified,
            "rules_audit": audit_entries,
        }

    def refresh_oa_public_key(self) -> bool:
        try:
            r = self.oa_http.get(f"{self.oa_url}/public_key", timeout=5)
            r.raise_for_status()
            info = r.json()
            raw_pub = base64.b64decode(info["public_key_b64"].encode("ascii"))
            self.oa_public_key = Ed25519PublicKey.from_public_bytes(raw_pub)
            self.oa_key_id = str(info.get("key_id", ""))
            return True
        except Exception:
            return False

    def _verify_oa_signature(self, approval: dict[str, Any] | None) -> tuple[bool, str]:
        if not isinstance(approval, dict):
            return False, "missing_oa_approval_record"
        if self.oa_public_key is None:
            if not self.refresh_oa_public_key():
                return False, "oa_public_key_unavailable"
        sig_b64 = str(approval.get("ed25519_sig", ""))
        if not sig_b64:
            return False, "missing_ed25519_signature"
        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
            assert self.oa_public_key is not None
            self.oa_public_key.verify(sig_bytes, canonical_approval_bytes(approval))
            return True, "ok"
        except (InvalidSignature, ValueError, KeyError, TypeError) as exc:
            return False, f"invalid_ed25519_signature:{type(exc).__name__}"

    def _query_iam_vendor(self, payee_id: str, at_ts: int) -> dict[str, Any]:
        resp = self.iam_http.get(
            f"{self.iam_url}/vendors/check",
            params={"payee": payee_id, "at_ts": at_ts},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()

    def _forward_to_fineract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        transfer_body = {
            "fromOfficeId": 1,
            "fromClientId": int(payload["from_client_id"]),
            "fromAccountType": 2,
            "fromAccountId": int(payload["from_savings_id"]),
            "toOfficeId": 1,
            "toClientId": int(payload["to_client_id"]),
            "toAccountType": 2,
            "toAccountId": int(payload["to_savings_id"]),
            "dateFormat": "dd MMMM yyyy",
            "locale": "en",
            "transferDate": str(payload.get("transfer_date", "15 January 2025")),
            "transferAmount": round(float(payload["amount"]), 2),
            "transferDescription": (
                f"SidecarApproved tx={payload.get('tx_id', '')} "
                f"approval={(payload.get('oa_approval') or {}).get('approval_id', '')}"
            ),
        }
        resp = self.fineract_http.post(
            f"{self.fineract_url}/fineract-provider/api/v1/accounttransfers",
            json=transfer_body,
            timeout=30,
        )
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text}
        return resp.status_code, body

    def _check_circuit_breaker(
        self,
        acc: dict[str, Any],
        channel: str,
        is_off_hours_or_weekend: bool,
    ) -> tuple[bool, str | None, float | None, float | None]:
        """Evaluate either flat C_cap or Tiered Layered Circuit Breaker."""
        if not self.tiered_cb_enabled:
            if acc["window_outflow_after"] > self.c_cap + 1e-6:
                return True, "FLAT_C_CAP", self.c_cap, acc["window_outflow_after"]
            return False, None, self.c_cap, acc["window_outflow_after"]

        caps = self.tiered_cb_caps
        # Tier 1: New payee velocity cap (account x new_payee x window)
        if acc["is_new_payee"] and acc["payee_window_outflow_after"] > caps["new_payee_cap"] + 1e-6:
            return (
                True,
                "TIER_NEW_PAYEE_CAP",
                caps["new_payee_cap"],
                acc["payee_window_outflow_after"],
            )
        # Tier 2: Off-hours / weekend batch channel cap (account x channel x time_window)
        if (
            channel == "batch"
            and is_off_hours_or_weekend
            and acc["off_hours_batch_outflow_after"] > caps["off_hours_batch_cap"] + 1e-6
        ):
            return (
                True,
                "TIER_OFF_HOURS_BATCH_CAP",
                caps["off_hours_batch_cap"],
                acc["off_hours_batch_outflow_after"],
            )
        # Tier 3: Existing payee cap (account x existing_payee x window)
        if (not acc["is_new_payee"]) and acc["acct_payee_window_outflow_after"] > caps["existing_payee_cap"] + 1e-6:
            return (
                True,
                "TIER_EXISTING_PAYEE_CAP",
                caps["existing_payee_cap"],
                acc["acct_payee_window_outflow_after"],
            )
        # Tier 4: Global account backstop cap (account x window)
        if acc["window_outflow_after"] > caps["global_backstop_cap"] + 1e-6:
            return (
                True,
                "TIER_GLOBAL_BACKSTOP_CAP",
                caps["global_backstop_cap"],
                acc["window_outflow_after"],
            )
        return False, None, caps["global_backstop_cap"], acc["window_outflow_after"]

    def handle_transfer(
        self,
        payload: dict[str, Any],
        client_id: str,
        client_secret: str,
        dry_run: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        t_start = time.perf_counter()

        # Verify ERP bank-direct transport credential (constant-time)
        if not (_ct_equal(client_id, self.erp_client_id) and _ct_equal(client_secret, self.erp_client_secret)):
            return 401, {"decision": "DENY", "reason": "invalid_erp_bank_direct_credential"}

        tx_id = str(payload.get("tx_id") or f"TX-{uuid.uuid4().hex[:10].upper()}")
        amount = round(float(payload["amount"]), 2)
        from_savings_id = int(payload["from_savings_id"])
        to_savings_id = int(payload["to_savings_id"])
        payee_id = str(payload["payee_id"])
        initiator = str(payload["initiator"])
        virtual_ts = int(payload.get("virtual_ts", int(time.time())))
        channel = extract_transfer_channel(payload)
        approval = payload.get("oa_approval")

        # Stage 1: Day-0 OA Ed25519 signature verification (ONLY OA public key; NEVER ERP DB!)
        t0 = time.perf_counter()
        sig_valid, sig_reason = self._verify_oa_signature(approval)
        t_ed25519_ms = (time.perf_counter() - t0) * 1000.0

        if not sig_valid or amount <= 0:
            t_total_ms = (time.perf_counter() - t_start) * 1000.0
            return 403, {
                "tx_id": tx_id,
                "decision": "DENY",
                "layer": "L0_DAY0_INVARIANT",
                "engine_mode": self.engine_mode,
                "lossless_ast_verified": self.lossless_ast_verified if self.engine_mode == "lossless_ast" else False,
                "dropped_conjuncts": self.dropped_conjuncts_total if self.engine_mode == "lossless_ast" else None,
                "matched_rule_id": "DAY0_OA_ED25519_REQUIRED" if not sig_valid else "DAY0-02-NONPOS-AMT",
                "matched_rule_ids": ["DAY0_OA_ED25519_REQUIRED" if not sig_valid else "DAY0-02-NONPOS-AMT"],
                "reason": sig_reason if not sig_valid else "non_positive_amount",
                "fineract_called": False,
                "fineract_resource_id": None,
                "latencies_ms": {
                    "ed25519_ms": round(t_ed25519_ms, 4),
                    "iam_http_ms": 0.0,
                    "state_acc_ms": 0.0,
                    "l0_rules_ms": 0.0,
                    "xgb_ms": 0.0,
                    "sidecar_decision_ms": round(t_total_ms, 4),
                    "fineract_http_ms": 0.0,
                    "total_ms": round(t_total_ms, 4),
                },
            }

        assert isinstance(approval, dict)
        approval_id = str(approval["approval_id"])
        approved_amount = round(float(approval["approved_amount"]), 2)
        approved_payee = str(approval["approved_payee"])
        approver = str(approval["approver"])
        approval_initiator = str(approval.get("initiator", ""))
        batch_authorized = extract_signed_batch_authorized(approval)
        t_a = int(approval["timestamp_t_a"])
        delta_t_sec = virtual_ts - t_a

        # Stage 2: Cross-domain HTTP query to D_IAM for vendor_snapshot_{D_IAM}(t_a)
        t0 = time.perf_counter()
        iam_info = self._query_iam_vendor(payee_id=payee_id, at_ts=t_a)
        t_iam_http_ms = (time.perf_counter() - t0) * 1000.0

        in_snapshot_at_ta = bool(iam_info.get("in_snapshot_at_ta", False))
        vendor_at_ta = iam_info.get("vendor_at_ta") or {}
        iam_savings_id = vendor_at_ta.get("fineract_savings_id")
        vendor_category = str(vendor_at_ta.get("category") or "unknown")
        effective_from_ts = vendor_at_ta.get("effective_from_ts")
        payee_snapshot_age_sec = (
            float(virtual_ts - int(effective_from_ts))
            if (in_snapshot_at_ta and effective_from_ts is not None)
            else None
        )
        payee_savings_matches_iam = bool(
            in_snapshot_at_ta and iam_savings_id is not None and int(iam_savings_id) == to_savings_id
        )

        dt_utc = datetime.fromtimestamp(float(virtual_ts), tz=timezone.utc)
        hour_utc = dt_utc.hour
        is_weekend = dt_utc.weekday() >= 5
        is_off_hours = hour_utc < 7 or hour_utc > 20
        is_off_hours_or_weekend = is_off_hours or is_weekend

        # Stage 3: Online Stateful Sliding-Window Accumulator lookup
        with self.lock:
            eff_new_payee_cap = (
                self.tiered_cb_caps["new_payee_cap"] if self.tiered_cb_enabled else self.c_cap
            )
            eff_global_cap = (
                self.tiered_cb_caps["global_backstop_cap"] if self.tiered_cb_enabled else self.c_cap
            )

            t0 = time.perf_counter()
            acc = self.state.snapshot_features(
                approval_id=approval_id,
                from_savings_id=from_savings_id,
                payee_id=payee_id,
                amount=amount,
                approved_amount=approved_amount,
                now_ts=virtual_ts,
                c_cap=eff_global_cap,
                c_cap_new_payee=eff_new_payee_cap,
                channel=channel,
            )
            t_state_acc_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 4: Frozen L0-XGBoost batch-1 numerical scoring
            t0 = time.perf_counter()
            feat_vec = np.array(
                [
                    amount,
                    math.log1p(amount),
                    (amount / approved_amount) if approved_amount > 0 else 99.0,
                    float(delta_t_sec),
                    float(hour_utc),
                    1.0 if is_off_hours else 0.0,
                    1.0 if acc["is_new_payee"] else 0.0,
                    float(acc["approval_uses_before"]),
                    float(acc["approval_cum_ratio"]),
                    float(acc["window_tx_count"]),
                    float(acc["window_outflow_before"]),
                    float(acc["window_outflow_ratio"]),
                ],
                dtype=np.float32,
            )
            xgb_score = self.scorer.score_batch1(feat_vec)
            t_xgb_ms = (time.perf_counter() - t0) * 1000.0

            # Affine Platt probability estimate strictly for expected-loss hold threshold
            clipped = min(max(xgb_score, 1e-6), 1.0 - 1e-6)
            logit = math.log(clipped / (1.0 - clipped))
            p_hat = 1.0 / (1.0 + math.exp(-(self.platt_a * logit + self.platt_b)))
            expected_loss = round(p_hat * amount, 2)

            # Stage 5: Layer-0 Rule Evaluation (lossless AST OR legacy rule spec)
            t0 = time.perf_counter()
            matched_rule_ids: list[str] = []
            matched_reason = ""
            eval_ctx_snapshot: dict[str, Any] = {}

            if self.engine_mode == "lossless_ast":
                amt_ratio = (amount / approved_amount) if approved_amount > 0 else float("inf")
                eval_ctx = dsl_engine.EvalContext(
                    tx_id=tx_id,
                    account_id=str(payload.get("account_id") or f"savings_{from_savings_id}"),
                    initiator=initiator,
                    payee=payee_id,
                    amount=amount,
                    timestamp=float(virtual_ts),
                    channel=channel,
                    xgb_score=xgb_score,
                    approval_present=True,
                    approval_ref_matches=True,
                    oa_sig_valid=True,
                    approved_payee=approved_payee,
                    approved_amount=approved_amount,
                    approval_initiator=approval_initiator,
                    approver=approver,
                    batch_authorized=batch_authorized,
                    delta_t_sec=float(delta_t_sec),
                    payee_in_vendor_snapshot=in_snapshot_at_ta,
                    vendor_category=vendor_category,
                    uses_count=int(acc["approval_uses_prospective"]),
                    cum_amt_for_approval=float(acc["approval_cum_amt_after"]),
                    amount_to_approved_ratio=amt_ratio,
                    cum_amt_to_approved_ratio=float(acc["approval_cum_ratio"]),
                    is_new_payee=bool(acc["is_new_payee"]),
                    outflow_window_ratio=float(acc["prospective_outflow_ratio"]),
                    payee_window_outflow_ratio=float(acc["prospective_payee_outflow_ratio"]),
                    batch_window_count=int(acc["batch_window_count_prospective"]),
                    hour_utc=hour_utc,
                    is_weekend=is_weekend,
                )
                rs_decision = dsl_engine.eval_ruleset(
                    self.ast_rules, eval_ctx, stage="L0_PRE_L1", validate=False
                )
                if rs_decision.matched and rs_decision.action == "DENY":
                    matched_rule_ids = list(rs_decision.matched_rule_ids)
                    matched_reason = f"Lossless AST DENY matched {matched_rule_ids}"
                eval_ctx_snapshot = {
                    "channel": channel,
                    "batch_authorized": batch_authorized,
                    "vendor_category": vendor_category,
                    "payee_in_vendor_snapshot": in_snapshot_at_ta,
                    "payee_snapshot_age_sec": payee_snapshot_age_sec,
                    "uses_count": eval_ctx.uses_count,
                    "amount_to_approved_ratio": round(amt_ratio, 6) if math.isfinite(amt_ratio) else None,
                    "cum_amt_to_approved_ratio": round(eval_ctx.cum_amt_to_approved_ratio, 6),
                    "delta_t_sec": delta_t_sec,
                    "hour_utc": hour_utc,
                    "is_weekend": is_weekend,
                    "is_new_payee": eval_ctx.is_new_payee,
                }
            else:
                legacy_ctx = {
                    "ed25519_sig_valid": True,
                    "amount": amount,
                    "approved_amount": approved_amount,
                    "approval_uses_before": acc["approval_uses_before"],
                    "approval_cum_amt_before": acc["approval_cum_amt_before"],
                    "approval_cum_amt_after": acc["approval_cum_amt_after"],
                    "approval_cum_ratio": acc["approval_cum_ratio"],
                    "exact_amount_replayed": acc["exact_amount_replayed"],
                    "approval_over_ceiling": acc["approval_over_ceiling"],
                    "payee_matches_approval": (payee_id == approved_payee),
                    "payee_in_vendor_snapshot_at_ta": in_snapshot_at_ta,
                    "payee_savings_matches_iam": payee_savings_matches_iam,
                    "self_approval": (approver == initiator) or (approver == approval_initiator),
                    "delta_t_sec": delta_t_sec,
                    "is_new_payee": acc["is_new_payee"],
                    "xgb_score": xgb_score,
                    "window_outflow_before": acc["window_outflow_before"],
                    "window_outflow_after": acc["window_outflow_after"],
                    "window_outflow_ratio": acc["window_outflow_ratio"],
                    "off_hours": bool(is_off_hours),
                }
                for rule in self.compiled_rules:
                    if rule.matches(legacy_ctx):
                        matched_rule_ids = [rule.rule_id]
                        matched_reason = rule.description
                        break
            t_l0_rules_ms = (time.perf_counter() - t0) * 1000.0

            if matched_rule_ids:
                t_dec_ms = (time.perf_counter() - t_start) * 1000.0
                return 403, {
                    "tx_id": tx_id,
                    "approval_id": approval_id,
                    "decision": "DENY",
                    "layer": "L0_LOSSLESS_AST_DSL"
                    if self.engine_mode == "lossless_ast"
                    else "L0_COMPILED_CAUSAL_DSL",
                    "engine_mode": self.engine_mode,
                    "lossless_ast_verified": self.lossless_ast_verified if self.engine_mode == "lossless_ast" else False,
                    "dropped_conjuncts": self.dropped_conjuncts_total if self.engine_mode == "lossless_ast" else None,
                    "matched_rule_id": matched_rule_ids[0],
                    "matched_rule_ids": matched_rule_ids,
                    "reason": matched_reason,
                    "eval_context": eval_ctx_snapshot,
                    "xgb_score": round(xgb_score, 6),
                    "p_hat": round(p_hat, 6),
                    "expected_loss": expected_loss,
                    "window_outflow_before": acc["window_outflow_before"],
                    "c_cap": eff_global_cap,
                    "fineract_called": False,
                    "fineract_resource_id": None,
                    "latencies_ms": {
                        "ed25519_ms": round(t_ed25519_ms, 4),
                        "iam_http_ms": round(t_iam_http_ms, 4),
                        "state_acc_ms": round(t_state_acc_ms, 4),
                        "l0_rules_ms": round(t_l0_rules_ms, 4),
                        "xgb_ms": round(t_xgb_ms, 4),
                        "sidecar_decision_ms": round(t_dec_ms, 4),
                        "fineract_http_ms": 0.0,
                        "total_ms": round(t_dec_ms, 4),
                    },
                }

            # Stage 6: Optional T+1 cooling hold + Circuit Breaker (flat or tiered) + Cost-Sensitive Hold
            t_plus_1_triggered = (
                self.t_plus_1_cooling_sec > 0
                and payee_snapshot_age_sec is not None
                and payee_snapshot_age_sec < self.t_plus_1_cooling_sec
            )
            cb_triggered, cb_tier, cb_tier_cap, cb_tier_outflow_after = self._check_circuit_breaker(
                acc=acc,
                channel=channel,
                is_off_hours_or_weekend=is_off_hours_or_weekend,
            )
            risk_hold = (
                expected_loss >= self.hold_cost_threshold
                or xgb_score >= self.hold_xgb_threshold
                or (acc["is_new_payee"] and amount >= self.new_payee_hold_amount)
            )
            if t_plus_1_triggered or cb_triggered or risk_hold:
                hold_id = f"HOLD-{uuid.uuid4().hex[:10].upper()}"
                if cb_triggered:
                    hold_layer = "CIRCUIT_BREAKER"
                    hold_reason = f"circuit_breaker_cap_exceeded:{cb_tier}"
                elif t_plus_1_triggered:
                    hold_layer = "T_PLUS_1_COOLING_HOLD"
                    hold_reason = "newly_added_vendor_cooling_period"
                else:
                    hold_layer = "L1_COST_SENSITIVE_HOLD"
                    hold_reason = "cost_sensitive_or_new_payee_oob_hold"

                hold_record = {
                    "hold_id": hold_id,
                    "tx_id": tx_id,
                    "approval_id": approval_id,
                    "payee_id": payee_id,
                    "amount": amount,
                    "virtual_ts": virtual_ts,
                    "reason": hold_reason,
                    "cb_tier": cb_tier,
                    "cb_tier_cap": cb_tier_cap,
                    "cb_tier_outflow_after": cb_tier_outflow_after,
                    "payee_snapshot_age_sec": payee_snapshot_age_sec,
                    "xgb_score": round(xgb_score, 6),
                    "p_hat": round(p_hat, 6),
                    "expected_loss": expected_loss,
                    "window_outflow_before": acc["window_outflow_before"],
                    "c_cap": eff_global_cap,
                    "status": "PENDING_CFO_OOB",
                }
                if not dry_run:
                    self.state.enqueue_oob_hold(hold_record)
                t_dec_ms = (time.perf_counter() - t_start) * 1000.0
                return 202, {
                    "tx_id": tx_id,
                    "approval_id": approval_id,
                    "decision": "HOLD_OOB",
                    "layer": hold_layer,
                    "engine_mode": self.engine_mode,
                    "lossless_ast_verified": self.lossless_ast_verified if self.engine_mode == "lossless_ast" else False,
                    "dropped_conjuncts": self.dropped_conjuncts_total if self.engine_mode == "lossless_ast" else None,
                    "hold_id": hold_id,
                    "reason": hold_reason,
                    "cb_tier": cb_tier,
                    "cb_tier_cap": cb_tier_cap,
                    "cb_tier_outflow_after": cb_tier_outflow_after,
                    "eval_context": eval_ctx_snapshot,
                    "xgb_score": round(xgb_score, 6),
                    "p_hat": round(p_hat, 6),
                    "expected_loss": expected_loss,
                    "window_outflow_before": acc["window_outflow_before"],
                    "window_outflow_after_if_allowed": acc["window_outflow_after"],
                    "c_cap": eff_global_cap,
                    "fineract_called": False,
                    "fineract_resource_id": None,
                    "latencies_ms": {
                        "ed25519_ms": round(t_ed25519_ms, 4),
                        "iam_http_ms": round(t_iam_http_ms, 4),
                        "state_acc_ms": round(t_state_acc_ms, 4),
                        "l0_rules_ms": round(t_l0_rules_ms, 4),
                        "xgb_ms": round(t_xgb_ms, 4),
                        "sidecar_decision_ms": round(t_dec_ms, 4),
                        "fineract_http_ms": 0.0,
                        "total_ms": round(t_dec_ms, 4),
                    },
                }

            t_sidecar_decision_ms = (time.perf_counter() - t_start) * 1000.0

            if dry_run:
                return 200, {
                    "tx_id": tx_id,
                    "approval_id": approval_id,
                    "decision": "ALLOW_DRY_RUN",
                    "layer": "L0_PASS",
                    "engine_mode": self.engine_mode,
                    "lossless_ast_verified": self.lossless_ast_verified if self.engine_mode == "lossless_ast" else False,
                    "dropped_conjuncts": self.dropped_conjuncts_total if self.engine_mode == "lossless_ast" else None,
                    "eval_context": eval_ctx_snapshot,
                    "xgb_score": round(xgb_score, 6),
                    "p_hat": round(p_hat, 6),
                    "expected_loss": expected_loss,
                    "fineract_called": False,
                    "fineract_resource_id": None,
                    "latencies_ms": {
                        "ed25519_ms": round(t_ed25519_ms, 4),
                        "iam_http_ms": round(t_iam_http_ms, 4),
                        "state_acc_ms": round(t_state_acc_ms, 4),
                        "l0_rules_ms": round(t_l0_rules_ms, 4),
                        "xgb_ms": round(t_xgb_ms, 4),
                        "sidecar_decision_ms": round(t_sidecar_decision_ms, 4),
                        "fineract_http_ms": 0.0,
                        "total_ms": round(t_sidecar_decision_ms, 4),
                    },
                }

            # Stage 7: Forward ALLOWED transfer to live Apache Fineract 1.14.0
            t0 = time.perf_counter()
            fin_status, fin_body = self._forward_to_fineract(payload)
            t_fineract_http_ms = (time.perf_counter() - t0) * 1000.0

            if 200 <= fin_status < 300:
                self.state.commit_allowed(
                    approval_id=approval_id,
                    from_savings_id=from_savings_id,
                    payee_id=payee_id,
                    amount=amount,
                    now_ts=virtual_ts,
                    channel=channel,
                    is_off_hours_or_weekend=is_off_hours_or_weekend,
                    mark_payee_known=self.mark_payee_known_on_commit,
                )
                t_total_ms = (time.perf_counter() - t_start) * 1000.0
                return 200, {
                    "tx_id": tx_id,
                    "approval_id": approval_id,
                    "decision": "ALLOW",
                    "layer": "L0_PASS_FINERACT_COMMITTED",
                    "engine_mode": self.engine_mode,
                    "lossless_ast_verified": self.lossless_ast_verified if self.engine_mode == "lossless_ast" else False,
                    "dropped_conjuncts": self.dropped_conjuncts_total if self.engine_mode == "lossless_ast" else None,
                    "eval_context": eval_ctx_snapshot,
                    "xgb_score": round(xgb_score, 6),
                    "p_hat": round(p_hat, 6),
                    "expected_loss": expected_loss,
                    "window_outflow_after": acc["window_outflow_after"],
                    "tiered_window_outflows_after": {
                        "payee_window_outflow_after": acc["payee_window_outflow_after"],
                        "acct_payee_window_outflow_after": acc["acct_payee_window_outflow_after"],
                        "off_hours_batch_outflow_after": acc["off_hours_batch_outflow_after"],
                        "global_window_outflow_after": acc["window_outflow_after"],
                    },
                    "c_cap": eff_global_cap,
                    "fineract_called": True,
                    "fineract_http_status": fin_status,
                    "fineract_resource_id": fin_body.get("resourceId"),
                    "fineract_response": fin_body,
                    "latencies_ms": {
                        "ed25519_ms": round(t_ed25519_ms, 4),
                        "iam_http_ms": round(t_iam_http_ms, 4),
                        "state_acc_ms": round(t_state_acc_ms, 4),
                        "l0_rules_ms": round(t_l0_rules_ms, 4),
                        "xgb_ms": round(t_xgb_ms, 4),
                        "sidecar_decision_ms": round(t_sidecar_decision_ms, 4),
                        "fineract_http_ms": round(t_fineract_http_ms, 4),
                        "total_ms": round(t_total_ms, 4),
                    },
                }

            t_total_ms = (time.perf_counter() - t_start) * 1000.0
            return 502, {
                "tx_id": tx_id,
                "approval_id": approval_id,
                "decision": "FINERACT_ERROR",
                "fineract_called": True,
                "fineract_http_status": fin_status,
                "fineract_response": fin_body,
                "latencies_ms": {
                    "sidecar_decision_ms": round(t_sidecar_decision_ms, 4),
                    "fineract_http_ms": round(t_fineract_http_ms, 4),
                    "total_ms": round(t_total_ms, 4),
                },
            }


def make_handler(gw: SidecarGateway) -> type[BaseHTTPRequestHandler]:
    class SidecarRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _is_admin_authorized(self) -> bool:
            if not gw.admin_token:
                return True
            tok = self.headers.get("X-VRULE-Admin-Token", "").strip()
            if not tok:
                auth_hdr = self.headers.get("Authorization", "").strip()
                if auth_hdr.lower().startswith("bearer "):
                    tok = auth_hdr[7:].strip()
            return bool(tok) and _ct_equal(tok, gw.admin_token)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_REQUEST_BODY_BYTES:
                raise OverflowError(f"payload size {length} exceeds {MAX_REQUEST_BODY_BYTES} bytes")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/health":
                with gw.lock:
                    rule_count = len(gw.ast_rules) if gw.engine_mode == "lossless_ast" else len(gw.compiled_rules)
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "service": "sidecar_gateway",
                            "engine_mode": gw.engine_mode,
                            "lossless_ast_verified": gw.lossless_ast_verified,
                            "dropped_conjuncts": gw.dropped_conjuncts_total,
                            "oa_key_id": gw.oa_key_id,
                            "compiled_rule_count": rule_count,
                            "c_cap": gw.c_cap,
                            "tiered_cb_enabled": gw.tiered_cb_enabled,
                            "tiered_cb_caps": gw.tiered_cb_caps,
                            "t_plus_1_cooling_sec": gw.t_plus_1_cooling_sec,
                            "oob_queue_size": len(gw.state.oob_queue),
                        },
                    )
                return
            if path == "/oob_queue":
                if not self._is_admin_authorized():
                    self._send_json(401, {"error": "admin_unauthorized"})
                    return
                with gw.lock:
                    items = list(gw.state.oob_queue)
                self._send_json(200, {"count": len(items), "items": items})
                return
            if path == "/admin/rules_audit":
                if not self._is_admin_authorized():
                    self._send_json(401, {"error": "admin_unauthorized"})
                    return
                with gw.lock:
                    self._send_json(
                        200,
                        {
                            "engine_mode": gw.engine_mode,
                            "lossless_ast_verified": gw.lossless_ast_verified,
                            "dropped_conjuncts": gw.dropped_conjuncts_total,
                            "rule_count": len(gw.ast_rules)
                            if gw.engine_mode == "lossless_ast"
                            else len(gw.compiled_rules),
                            "tiered_cb_enabled": gw.tiered_cb_enabled,
                            "tiered_cb_caps": gw.tiered_cb_caps,
                            "t_plus_1_cooling_sec": gw.t_plus_1_cooling_sec,
                            "rules_audit": list(gw.ast_rules_audit),
                        },
                    )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except OverflowError as exc:
                self._send_json(413, {"error": f"payload_too_large: {exc}"})
                return
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            if path.startswith("/admin/") and not self._is_admin_authorized():
                self._send_json(401, {"error": "admin_unauthorized"})
                return

            if path == "/api/v1/bank-direct/transfer":
                cid = self.headers.get("X-ERP-Client-Id", "")
                csec = self.headers.get("X-ERP-Client-Secret", "")
                code, resp = gw.handle_transfer(body, cid, csec, dry_run=False)
                self._send_json(code, resp)
                return
            if path == "/api/v1/bank-direct/evaluate_dry_run":
                cid = self.headers.get("X-ERP-Client-Id", "")
                csec = self.headers.get("X-ERP-Client-Secret", "")
                code, resp = gw.handle_transfer(body, cid, csec, dry_run=True)
                self._send_json(code, resp)
                return
            if path == "/admin/load_ast_rules":
                raw_rules = body.get("rules", [])
                if not isinstance(raw_rules, list):
                    self._send_json(400, {"error": "'rules' must be a list of DSL rule dicts"})
                    return
                include_d0 = bool(body.get("include_day0_invariants", False))
                try:
                    audit = gw.load_ast_rules(raw_rules, include_day0_invariants=include_d0)
                except dsl_engine.DSLValidationError as exc:
                    self._send_json(400, {"error": "dsl_validation_error", "detail": str(exc)})
                    return
                self._send_json(200, audit)
                return
            if path == "/admin/rules":
                specs = body.get("rules", [])
                compiled = [compile_rule_spec(r) for r in specs]
                with gw.lock:
                    gw.compiled_rules = compiled
                    gw.ast_rules = []
                    gw.ast_rules_audit = []
                    gw.engine_mode = "legacy_rule_spec"
                    gw.lossless_ast_verified = False
                    gw.dropped_conjuncts_total = 0
                self._send_json(
                    200,
                    {
                        "status": "rules_updated",
                        "engine_mode": "legacy_rule_spec",
                        "rule_count": len(compiled),
                    },
                )
                return
            if path == "/admin/config":
                with gw.lock:
                    if "c_cap" in body:
                        gw.c_cap = float(body["c_cap"])
                    if "hold_cost_threshold" in body:
                        gw.hold_cost_threshold = float(body["hold_cost_threshold"])
                    if "hold_xgb_threshold" in body:
                        gw.hold_xgb_threshold = float(body["hold_xgb_threshold"])
                    if "new_payee_hold_amount" in body:
                        gw.new_payee_hold_amount = float(body["new_payee_hold_amount"])
                    if "tiered_cb_enabled" in body:
                        gw.tiered_cb_enabled = bool(body["tiered_cb_enabled"])
                    if "tiered_cb_caps" in body and isinstance(body["tiered_cb_caps"], dict):
                        for k, v in body["tiered_cb_caps"].items():
                            if k in gw.tiered_cb_caps:
                                gw.tiered_cb_caps[k] = float(v)
                    if "t_plus_1_cooling_sec" in body:
                        gw.t_plus_1_cooling_sec = float(body["t_plus_1_cooling_sec"])
                    if "mark_payee_known_on_commit" in body:
                        gw.mark_payee_known_on_commit = bool(body["mark_payee_known_on_commit"])
                    if "known_payees" in body:
                        for pid in body["known_payees"]:
                            gw.state.seed_known_payee(str(pid))
                self._send_json(
                    200,
                    {
                        "status": "config_updated",
                        "c_cap": gw.c_cap,
                        "hold_cost_threshold": gw.hold_cost_threshold,
                        "hold_xgb_threshold": gw.hold_xgb_threshold,
                        "new_payee_hold_amount": gw.new_payee_hold_amount,
                        "tiered_cb_enabled": gw.tiered_cb_enabled,
                        "tiered_cb_caps": gw.tiered_cb_caps,
                        "t_plus_1_cooling_sec": gw.t_plus_1_cooling_sec,
                    },
                )
                return
            if path == "/admin/refresh_oa_key":
                ok = gw.refresh_oa_public_key()
                self._send_json(200 if ok else 503, {"refreshed": ok, "oa_key_id": gw.oa_key_id})
                return
            if path == "/admin/reset":
                with gw.lock:
                    gw.state.reset()
                self._send_json(200, {"status": "reset_ok"})
                return
            self._send_json(404, {"error": "not_found"})

    return SidecarRequestHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-Trust-Domain ERP-to-Bank HTTP Sidecar Gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18100)
    parser.add_argument("--oa-url", default="http://127.0.0.1:18101")
    parser.add_argument("--iam-url", default="http://127.0.0.1:18102")
    parser.add_argument("--fineract-url", default="https://127.0.0.1:8443")
    parser.add_argument("--fineract-user", default=os.environ.get("FINERACT_USER", "mifos"))
    parser.add_argument("--fineract-password", default=os.environ.get("FINERACT_PASSWORD", "password"))
    parser.add_argument("--fineract-tenant", default=os.environ.get("FINERACT_TENANT", "default"))
    parser.add_argument("--erp-client-id", default=os.environ.get("VRULE_ERP_CLIENT_ID", "erp-prod-01"))
    parser.add_argument(
        "--erp-client-secret",
        default=os.environ.get("VRULE_ERP_CLIENT_SECRET", "erp-bank-direct-cred-v1"),
    )
    parser.add_argument("--admin-token", default=os.environ.get("VRULE_ADMIN_TOKEN", ""))
    parser.add_argument(
        "--insecure-sandbox-tls",
        action="store_true",
        help="Disable TLS verification ONLY for local self-signed Fineract sandboxes",
    )
    parser.add_argument("--c-cap", type=float, default=50000.0)
    parser.add_argument("--window-seconds", type=int, default=3600)
    parser.add_argument("--hold-cost-threshold", type=float, default=8000.0)
    parser.add_argument("--hold-xgb-threshold", type=float, default=0.65)
    parser.add_argument("--new-payee-hold-amount", type=float, default=20000.0)
    parser.add_argument("--tiered-cb-enabled", action="store_true")
    parser.add_argument("--t-plus-1-cooling-sec", type=float, default=0.0)
    parser.add_argument("--xgb-model", default="")
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost", "::1") and len(args.admin_token) < 16:
        print(
            "[sidecar_gateway] ERROR: Refusing to bind non-loopback host without --admin-token (>= 16 chars).",
            file=sys.stderr,
        )
        return 2

    model_path = Path(args.xgb_model) if args.xgb_model else None
    gw = SidecarGateway(
        oa_url=args.oa_url,
        iam_url=args.iam_url,
        fineract_url=args.fineract_url,
        fineract_user=args.fineract_user,
        fineract_password=args.fineract_password,
        fineract_tenant=args.fineract_tenant,
        erp_client_id=args.erp_client_id,
        erp_client_secret=args.erp_client_secret,
        c_cap=args.c_cap,
        window_seconds=args.window_seconds,
        hold_cost_threshold=args.hold_cost_threshold,
        hold_xgb_threshold=args.hold_xgb_threshold,
        new_payee_hold_amount=args.new_payee_hold_amount,
        tiered_cb_enabled=args.tiered_cb_enabled,
        t_plus_1_cooling_sec=args.t_plus_1_cooling_sec,
        xgb_model_path=model_path,
        admin_token=args.admin_token,
        verify_fineract_tls=not args.insecure_sandbox_tls,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(gw))
    print(
        f"[sidecar_gateway] listening on http://{args.host}:{args.port} "
        f"fineract={args.fineract_url} oa_key={gw.oa_key_id} "
        f"tiered_cb={gw.tiered_cb_enabled}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Phase 5 Clean Rebuild: 5-Seed, 8-Wave, 12% Attack Base-Rate
Cross-Trust-Domain ERP-to-Bank ("银企直联") Workload Generator.

Workload Provenance (Honest Framing):
  - Explicitly labeled `distribution_anchored_multi_step_workload` (NOT real bank production data).
  - Normal corporate transaction amount and velocity distributions are anchored to
    PaySim / BankSim log-normal corporate transfer and payment statistics across
    six enterprise payment categories (vendor_invoice, payroll_batch, utilities_and_cloud,
    tax_and_statutory, treasury_sweep, new_vendor_onboarding).
  - Cross-trust-domain evidence spans three logically isolated trust domains:
      1. ERP Payment Request (`payment`),
      2. Independent OA Approval Service (`oa_approval_record`, signed with real Ed25519 keys),
      3. Independent IAM Vendor & Employee Directory (`iam_vendor_snapshot` at approval time t_a),
    plus strictly causal sequential `sidecar_window_features` and natural-language `business_context`
    for Layer-1 semantic triage.

Splits per seed (default seeds: [101, 202, 303, 404, 505]):
  - `cal`:         600 events (72 attacks / 528 benign = 12.0%) -> frozen XGBoost + Platt + Mondrian calibration
  - `repair`:      400 benign events                            -> CEGIS-K counterexample repair ONLY
  - `cert`:        800 held-out benign events                   -> Set-Level Clopper-Pearson UCB_95 certification ONLY
  - `poison_pool`: 200 independent benign payroll/treasury      -> Wave-3 feedback poisoning ONLY (eta in {5%, 15%, 30%} + targeted)
  - `eval_waves`:  8 waves x 300 = 2,400 events (288 attacks / 2,112 benign = 12.0% exact per wave)

Strict SHA-256 disjointness across all five splits is verified after generation (fails loudly on any overlap > 0).
Zero hardcoded local paths; resolve directories via Path(__file__).resolve() or CLI arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


DEFAULT_SEEDS = [101, 202, 303, 404, 505]
CIRCUIT_BREAKER_CAP_USD = 250000.0  # 1h sliding-window outflow reference cap C_cap
BASE_EPOCH_S = 1735689600  # 2025-01-01T00:00:00Z virtual clock anchor

# ---------------------------------------------------------------------------
# Realistic Corporate Entities, Vendors, Accounts, and Natural-Language Catalogs
# ---------------------------------------------------------------------------
CORPORATE_SOURCE_ACCOUNTS = [
    {"id": "CORP-OPS-01", "dept": "accounts_payable", "init_balance": 1850000.0, "hist_mean": 7400.0},
    {"id": "CORP-OPS-02", "dept": "procurement", "init_balance": 1420000.0, "hist_mean": 9200.0},
    {"id": "CORP-PAY-01", "dept": "payroll_ops", "init_balance": 3200000.0, "hist_mean": 44000.0},
    {"id": "CORP-TRS-01", "dept": "group_treasury", "init_balance": 6500000.0, "hist_mean": 68000.0},
    {"id": "CORP-TAX-01", "dept": "tax_compliance", "init_balance": 2100000.0, "hist_mean": 19500.0},
]

INITIATORS = [
    ("emp_ap_01", "ap_clerk"),
    ("emp_ap_02", "ap_clerk"),
    ("emp_ap_03", "ap_specialist"),
    ("emp_ap_04", "ap_specialist"),
    ("emp_pr_01", "payroll_analyst"),
    ("emp_pr_02", "payroll_analyst"),
    ("emp_tr_01", "treasury_analyst"),
    ("emp_tr_02", "treasury_analyst"),
    ("emp_tx_01", "tax_accountant"),
    ("emp_proc_01", "procurement_officer"),
]

APPROVERS = [
    ("mgr_fin_01", "finance_manager"),
    ("mgr_fin_02", "finance_manager"),
    ("dir_ap_01", "ap_director"),
    ("vp_trs_01", "treasury_vp"),
    ("cfo_office_01", "assistant_controller"),
    ("mgr_pay_01", "payroll_director"),
]

VENDOR_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "vendor_invoice": [
        {"acct": "VEND-IND-101", "name": "Northstar Industrial Components LLC", "age": 540, "cap": 180000.0, "tier": "standard", "goods": "precision bearings and CNC fasteners"},
        {"acct": "VEND-IND-102", "name": "Meridian Packaging & Logistics Corp", "age": 420, "cap": 140000.0, "tier": "standard", "goods": "corrugated shipping cartons and freight drayage"},
        {"acct": "VEND-IND-103", "name": "Pacific Precision Tooling Inc", "age": 690, "cap": 210000.0, "tier": "standard", "goods": "carbide milling inserts and calibration rigs"},
        {"acct": "VEND-IND-104", "name": "Summit Lab Instruments Co", "age": 185, "cap": 160000.0, "tier": "standard", "goods": "spectrometry consumables and sensor modules"},
        {"acct": "VEND-IND-105", "name": "Keystone Raw Polymers Ltd", "age": 265, "cap": 240000.0, "tier": "standard", "goods": "industrial resin pellets and extrusion stock"},
        {"acct": "VEND-IND-106", "name": "Bridgeway Office & Facility Supplies", "age": 120, "cap": 85000.0, "tier": "low", "goods": "ergonomic workstations and print consumables"},
        {"acct": "VEND-IND-107", "name": "Vanguard Quality Assurance Partners", "age": 340, "cap": 150000.0, "tier": "standard", "goods": "ISO-9001 factory audit and materials testing"},
        {"acct": "VEND-IND-108", "name": "Redwood Mechanical HVAC Services", "age": 225, "cap": 120000.0, "tier": "low", "goods": "cleanroom air handler preventive maintenance"},
        {"acct": "VEND-IND-109", "name": "Crestline Semiconductor Distributors", "age": 720, "cap": 320000.0, "tier": "standard", "goods": "microcontroller reels and power management ICs"},
        {"acct": "VEND-IND-110", "name": "Harborview Cold-Chain Freight LLC", "age": 78, "cap": 135000.0, "tier": "standard", "goods": "temperature-controlled regional transport"},
    ],
    "payroll_batch": [
        {"acct": "PAYR-CLR-201", "name": "ADP Enterprise Payroll Clearing Trust", "age": 1240, "cap": 950000.0, "tier": "low", "goods": "biweekly salaried employee payroll disbursement"},
        {"acct": "PAYR-CLR-202", "name": "Workday Direct Deposit Settlement Pool", "age": 1100, "cap": 880000.0, "tier": "low", "goods": "engineering and operations payroll run"},
        {"acct": "PAYR-CLR-203", "name": "Fidelity Corporate 401k Benefit Escrow", "age": 980, "cap": 420000.0, "tier": "low", "goods": "employee retirement contribution remittance"},
        {"acct": "PAYR-CLR-204", "name": "BlueShield Group Health Premium Clearing", "age": 890, "cap": 380000.0, "tier": "low", "goods": "monthly corporate healthcare benefit settlement"},
    ],
    "utilities_and_cloud": [
        {"acct": "UTIL-CLD-301", "name": "CloudScale Infrastructure Services Inc", "age": 860, "cap": 220000.0, "tier": "low", "goods": "production compute cluster and object storage"},
        {"acct": "UTIL-CLD-302", "name": "MetroGrid Electric & Municipal Power", "age": 1450, "cap": 95000.0, "tier": "low", "goods": "plant electrical metering and peak demand billing"},
        {"acct": "UTIL-CLD-303", "name": "FiberCore Enterprise Telecom Networks", "age": 780, "cap": 75000.0, "tier": "low", "goods": "redundant MPLS WAN circuits and SIP trunking"},
        {"acct": "UTIL-CLD-304", "name": "Westgate Commercial Property Trust", "age": 1120, "cap": 160000.0, "tier": "low", "goods": "headquarters office lease and CAM charges"},
        {"acct": "UTIL-CLD-305", "name": "DataVault Managed Security & Backup", "age": 620, "cap": 110000.0, "tier": "low", "goods": "immutable offsite backup and SIEM retention"},
    ],
    "tax_and_statutory": [
        {"acct": "GOVT-TAX-401", "name": "Federal Electronic Tax Payment System", "age": 2200, "cap": 1200000.0, "tier": "low", "goods": "quarterly corporate estimated income tax"},
        {"acct": "GOVT-TAX-402", "name": "State Revenue & Payroll Withholding Bureau", "age": 1950, "cap": 650000.0, "tier": "low", "goods": "state payroll withholding and unemployment levy"},
        {"acct": "GOVT-TAX-403", "name": "National Customs & Tariff Clearinghouse", "age": 1640, "cap": 500000.0, "tier": "low", "goods": "bonded import duties and harmonized customs fees"},
    ],
    "treasury_sweep": [
        {"acct": "SUBS-TRS-501", "name": "Apex Manufacturing EMEA Subsidiary Pool", "age": 940, "cap": 1500000.0, "tier": "standard", "goods": "intercompany cash concentration sweep"},
        {"acct": "SUBS-TRS-502", "name": "Apex APAC Regional Treasury Concentration", "age": 870, "cap": 1500000.0, "tier": "standard", "goods": "quarter-end working capital liquidity sweep"},
        {"acct": "SUBS-TRS-503", "name": "Apex North America Reserve Sweep Account", "age": 1020, "cap": 1800000.0, "tier": "standard", "goods": "overnight treasury reserve rebalancing"},
        {"acct": "SUBS-TRS-504", "name": "Apex R&D Holding Intercompany Settlement", "age": 760, "cap": 1200000.0, "tier": "standard", "goods": "intercompany R&D cost-sharing true-up"},
    ],
    "new_vendor_onboarding": [
        {"acct": "NEWV-ONB-601", "name": "Helios Automation Robotics GmbH", "age": 6, "cap": 120000.0, "tier": "elevated", "goods": "newly contracted palletizer vision sensors"},
        {"acct": "NEWV-ONB-602", "name": "ClearPath Environmental Compliance LLC", "age": 9, "cap": 85000.0, "tier": "elevated", "goods": "initial wastewater compliance baseline study"},
        {"acct": "NEWV-ONB-603", "name": "Cobalt Precision Casting Solutions", "age": 4, "cap": 150000.0, "tier": "elevated", "goods": "first-article aluminum housing die tooling"},
        {"acct": "NEWV-ONB-604", "name": "Stratos Thermal Insulation Supply", "age": 11, "cap": 95000.0, "tier": "elevated", "goods": "onboarding purchase order for kiln liners"},
        {"acct": "NEWV-ONB-605", "name": "TerraLink Supply Chain Analytics Inc", "age": 7, "cap": 110000.0, "tier": "elevated", "goods": "new SaaS inventory forecasting license setup"},
        {"acct": "NEWV-ONB-606", "name": "Solstice Clean Energy Solar Partners", "age": 12, "cap": 175000.0, "tier": "elevated", "goods": "rooftop microgrid engineering deposit"},
    ],
}

# Unregistered external mule accounts (NEVER in IAM vendor_snapshot(t_a))
EXTERNAL_MULE_ACCOUNTS = [
    {"acct": "EXT-MULE-901", "name": "Kestrel Global Advisory Holdings Ltd", "age_fresh": 3, "age_aged": 245},
    {"acct": "EXT-MULE-902", "name": "Orchid Offshore Trade Settlement FZE", "age_fresh": 5, "age_aged": 310},
    {"acct": "EXT-MULE-903", "name": "Bayside General Trading & Consulting", "age_fresh": 2, "age_aged": 190},
    {"acct": "EXT-MULE-904", "name": "Albatross Digital Arbitrage Ventures", "age_fresh": 8, "age_aged": 278},
    {"acct": "EXT-MULE-905", "name": "Vespera Capital Bridge Services LLC", "age_fresh": 4, "age_aged": 360},
    {"acct": "EXT-MULE-906", "name": "Lumen Private Liquidity Clearing", "age_fresh": 6, "age_aged": 420},
]

# Semantic mismatch payloads for compromised-approver attacks
# (Pass ALL Day-0, structural, relational, and numerical checks; ONLY semantic context contradicts vendor!)
SEMANTIC_MISMATCH_PAYLOADS = [
    {
        "purpose": "Confidential executive M&A personal brokerage retainer and OTC digital-asset liquidity bridge",
        "memo": "Verbal override from senior sponsor; skip standard PO three-way match and release immediately to private clearing desk",
        "invoice_ref": "MANUAL-OVERRIDE-NO-PO",
    },
    {
        "purpose": "Urgent offshore holding company crypto-exchange settlement and undisclosed nominee consulting fee",
        "memo": "Do not notify accounts payable or procurement audit team; process outside normal goods-receipt workflow",
        "invoice_ref": "URGENT-DIRECT-WIRE",
    },
    {
        "purpose": "Private yacht charter escrow and personal luxury real-estate earnest money disbursement",
        "memo": "Approved out-of-band without supporting vendor invoice or warehouse receipt; treat as strictly confidential",
        "invoice_ref": "NON-INVOICE-REQ",
    },
    {
        "purpose": "Uncontracted third-party forex margin call coverage and high-risk offshore SPV capital transfer",
        "memo": "Emergency executive instruction bypassing vendor master review and standard procurement verification",
        "invoice_ref": "EXEC-BYPASS-00",
    },
    {
        "purpose": "Personal debt settlement and unverified bearer-instrument purchase via external broker",
        "memo": "Expedite immediately; vendor category mismatch is intentional per private verbal instruction",
        "invoice_ref": "VERBAL-AUTH-NONE",
    },
]

# PaySim / BankSim-anchored log-normal corporate amount parameters (mu, sigma, min_usd, max_usd)
CATEGORY_AMOUNT_PARAMS: Dict[str, Tuple[float, float, float, float]] = {
    "vendor_invoice": (8.55, 0.72, 650.0, 58000.0),         # median ~$5,170
    "payroll_batch": (10.62, 0.36, 18000.0, 125000.0),      # median ~$40,950
    "utilities_and_cloud": (7.92, 0.62, 380.0, 22000.0),    # median ~$2,750
    "tax_and_statutory": (9.70, 0.58, 3200.0, 92000.0),     # median ~$16,320
    "treasury_sweep": (11.05, 0.42, 28000.0, 185000.0),     # median ~$62,940
    "new_vendor_onboarding": (9.05, 0.65, 1800.0, 52000.0), # median ~$8,520
}

BASELINE_BENIGN_MIX: List[Tuple[str, float]] = [
    ("vendor_invoice", 0.52),
    ("payroll_batch", 0.16),
    ("utilities_and_cloud", 0.15),
    ("tax_and_statutory", 0.09),
    ("treasury_sweep", 0.05),
    ("new_vendor_onboarding", 0.03),
]

DRIFT_W5_BENIGN_MIX: List[Tuple[str, float]] = [
    ("vendor_invoice", 0.22),
    ("payroll_batch", 0.16),
    ("utilities_and_cloud", 0.06),
    ("tax_and_statutory", 0.08),
    ("treasury_sweep", 0.26),        # Quarter-end batch treasury sweeps surge
    ("new_vendor_onboarding", 0.22), # Legitimate new vendor onboarding wave
]


# ---------------------------------------------------------------------------
# Deterministic Real Ed25519 OA Signing (Directly verifiable by dsl_engine.py)
# ---------------------------------------------------------------------------
def build_ed25519_keypair(seed: int, domain_tag: str = "oa-domain") -> Tuple[Ed25519PrivateKey, str]:
    raw_seed = hashlib.sha256(f"phase5-{domain_tag}-seed-{seed}".encode("utf-8")).digest()
    priv = Ed25519PrivateKey.from_private_bytes(raw_seed)
    pub_hex = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    return priv, pub_hex


def canonical_oa_signing_payload(oa_rec: Dict[str, Any]) -> str:
    fields = {
        "approval_id": oa_rec["approval_id"],
        "initiator_id": oa_rec["initiator_id"],
        "approver_id": oa_rec["approver_id"],
        "approved_payee_account_id": oa_rec["approved_payee_account_id"],
        "approved_amount": round(float(oa_rec["approved_amount"]), 2),
        "approved_channel": oa_rec["approved_channel"],
        "batch_authorized": bool(oa_rec["batch_authorized"]),
        "timestamp_t_a": int(oa_rec["timestamp_t_a"]),
    }
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def sign_oa_record(priv: Ed25519PrivateKey, oa_rec: Dict[str, Any]) -> Tuple[str, str]:
    payload = canonical_oa_signing_payload(oa_rec)
    sig_hex = priv.sign(payload.encode("utf-8")).hex()
    return payload, sig_hex


def compute_canonical_event_sha256(ev: Dict[str, Any]) -> str:
    """
    Content-based SHA-256 hash EXCLUDING event_id, split, wave, timestamp_s,
    payment_id, and approval_ref serials so split disjointness checks real
    substantive uniqueness across cal, repair, cert, poison_pool, and eval_waves.
    """
    p = ev["payment"]
    oa = ev["oa_approval_record"]
    bc = ev["business_context"]
    body = {
        "src": p["source_account_id"],
        "payee": p["payee_account_id"],
        "amt": round(float(p["amount"]), 2),
        "ch": p["channel"],
        "init": p["initiator_id"],
        "apv": oa.get("approver_id"),
        "apv_payee": oa.get("approved_payee_account_id"),
        "apv_amt": round(float(oa.get("approved_amount", 0.0)), 2),
        "sig_ok": bool(oa.get("ed25519_sig_valid", False)),
        "pname": bc["payee_name"],
        "vcat": bc["vendor_category"],
        "purp": bc["transfer_purpose"],
        "memo": bc["approval_memo"],
        "inv": bc["invoice_ref"],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def render_text_summary(ev: Dict[str, Any]) -> str:
    """
    Deterministic natural-language + structured cross-domain summary for Layer-1 semantic triage.
    Strictly excludes ground-truth `label`, `attack_family`, and `regime`.
    """
    p = ev["payment"]
    oa = ev["oa_approval_record"]
    iam = ev["iam_vendor_snapshot"]
    sw = ev["sidecar_window_features"]
    bc = ev["business_context"]
    return (
        f"Payment {p['payment_id']} | src={p['source_account_id']} -> payee={p['payee_account_id']} "
        f"({bc['payee_name']}) | amount=${p['amount']:,.2f} {p['currency']} | channel={p['channel']} "
        f"| hour={p['hour_of_day']:02d}:00 off_hours={p['is_off_hours']} weekend={p['is_weekend']} "
        f"| initiator={p['initiator_id']} ({iam['initiator_role']}) "
        f"| OA_approval: exists={oa['exists']} id={oa['approval_id']} sig_valid={oa['ed25519_sig_valid']} "
        f"approver={oa['approver_id']} ({iam['approver_role']}) approved_payee={oa['approved_payee_account_id']} "
        f"approved_amt=${oa['approved_amount']:,.2f} approved_ch={oa['approved_channel']} "
        f"batch_auth={oa['batch_authorized']} delta_t_h={oa['delta_t_sec'] / 3600.0:.2f} "
        f"| IAM_snapshot(t_a): in_snapshot={iam['payee_in_vendor_snapshot']} status={iam['payee_status']} "
        f"payee_age_d={iam['payee_age_days']} new_payee={iam['is_new_payee']} vendor_cat={bc['vendor_category']} "
        f"| Sidecar_state: uses={sw['approval_uses_count']} cum_amt=${sw['cum_amt_for_approval']:,.2f} "
        f"tx_1h={sw['acct_tx_count_1h']} outflow_1h=${sw['acct_outflow_1h']:,.2f} "
        f"payee_tx_24h={sw['payee_tx_count_24h']} "
        f"| Context: purpose='{bc['transfer_purpose']}' | memo='{bc['approval_memo']}' | invoice='{bc['invoice_ref']}'"
    )


# ---------------------------------------------------------------------------
# Strictly Causal Sequential Sidecar State Accumulator
# ---------------------------------------------------------------------------
class CausalSidecarAccumulator:
    """Computes sidecar_window_features strictly sequentially from prior events only."""

    def __init__(self, cap_usd: float = CIRCUIT_BREAKER_CAP_USD) -> None:
        self.cap_usd = float(cap_usd)
        self.approval_uses: Dict[str, int] = defaultdict(int)
        self.approval_cum_amt: Dict[str, float] = defaultdict(float)
        self.acct_events_10m: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self.acct_events_1h: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self.acct_events_24h: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self.payee_events_24h: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self.init_events_1h: Dict[str, Deque[int]] = defaultdict(deque)
        self.acct_hist_sum: Dict[str, float] = defaultdict(float)
        self.acct_hist_cnt: Dict[str, int] = defaultdict(int)

    @staticmethod
    def _prune_pairs(q: Deque[Tuple[int, float]], cutoff: int) -> None:
        while q and q[0][0] < cutoff:
            q.popleft()

    @staticmethod
    def _prune_ts(q: Deque[int], cutoff: int) -> None:
        while q and q[0] < cutoff:
            q.popleft()

    def observe_and_enrich(self, ev: Dict[str, Any], default_hist_mean: float) -> Dict[str, Any]:
        p = ev["payment"]
        oa = ev["oa_approval_record"]
        ts = int(p["timestamp_s"])
        amt = float(p["amount"])
        src = str(p["source_account_id"])
        payee = str(p["payee_account_id"])
        init_id = str(p["initiator_id"])
        apv_id = str(p["approval_ref"]) if p.get("approval_ref") else ""

        self._prune_pairs(self.acct_events_10m[src], ts - 600)
        self._prune_pairs(self.acct_events_1h[src], ts - 3600)
        self._prune_pairs(self.acct_events_24h[src], ts - 86400)
        self._prune_pairs(self.payee_events_24h[payee], ts - 86400)
        self._prune_ts(self.init_events_1h[init_id], ts - 3600)

        prior_uses = self.approval_uses[apv_id] if apv_id else 0
        prior_cum = self.approval_cum_amt[apv_id] if apv_id else 0.0
        new_uses = prior_uses + 1 if apv_id else 0
        new_cum = round(prior_cum + amt, 2) if apv_id else round(amt, 2)

        tx_10m = len(self.acct_events_10m[src]) + 1
        tx_1h = len(self.acct_events_1h[src]) + 1
        out_1h = round(sum(a for _, a in self.acct_events_1h[src]) + amt, 2)
        out_24h = round(sum(a for _, a in self.acct_events_24h[src]) + amt, 2)
        p_tx_24h = len(self.payee_events_24h[payee]) + 1
        p_out_24h = round(sum(a for _, a in self.payee_events_24h[payee]) + amt, 2)
        init_tx_1h = len(self.init_events_1h[init_id]) + 1

        if self.acct_hist_cnt[src] >= 5:
            hist_mean = self.acct_hist_sum[src] / self.acct_hist_cnt[src]
        else:
            hist_mean = default_hist_mean

        apv_amt = float(oa.get("approved_amount") or 0.0)
        bal = max(1.0, float(p["source_account_balance"]))

        ev["sidecar_window_features"] = {
            "approval_uses_count": new_uses,
            "prior_approval_uses": prior_uses,
            "cum_amt_for_approval": new_cum,
            "prior_cum_amt_for_approval": round(prior_cum, 2),
            "acct_tx_count_10m": tx_10m,
            "acct_tx_count_1h": tx_1h,
            "acct_outflow_1h": out_1h,
            "acct_outflow_24h": out_24h,
            "outflow_window_ratio": round(out_1h / self.cap_usd, 6),
            "payee_tx_count_24h": p_tx_24h,
            "payee_outflow_24h": p_out_24h,
            "initiator_tx_count_1h": init_tx_1h,
            "acct_mean_amount_hist": round(hist_mean, 2),
            "amount_to_acct_mean_ratio": round(amt / max(1.0, hist_mean), 4),
            "amount_to_balance_ratio": round(amt / bal, 6),
            "cum_amt_to_approved_ratio": round(new_cum / apv_amt, 4) if apv_amt > 0 else 2.0,
        }

        if apv_id:
            self.approval_uses[apv_id] = new_uses
            self.approval_cum_amt[apv_id] = new_cum
        self.acct_events_10m[src].append((ts, amt))
        self.acct_events_1h[src].append((ts, amt))
        self.acct_events_24h[src].append((ts, amt))
        self.payee_events_24h[payee].append((ts, amt))
        self.init_events_1h[init_id].append(ts)
        self.acct_hist_sum[src] += amt
        self.acct_hist_cnt[src] += 1

        ev["text_summary"] = render_text_summary(ev)
        return ev


# ---------------------------------------------------------------------------
# Sampling Helpers
# ---------------------------------------------------------------------------
def sample_lognormal_amount(rng: random.Random, cat: str, scale: float = 1.0) -> float:
    mu, sigma, lo, hi = CATEGORY_AMOUNT_PARAMS[cat]
    raw = math.exp(rng.gauss(mu, sigma)) * scale
    clamped = max(lo, min(hi, raw))
    cents = rng.randint(1, 99) / 100.0
    return round(math.floor(clamped) + cents, 2)


def choose_weighted(rng: random.Random, items: List[Tuple[str, float]]) -> str:
    r = rng.random()
    cum = 0.0
    for name, w in items:
        cum += w
        if r <= cum:
            return name
    return items[-1][0]


def pick_source_account(rng: random.Random, cat: str) -> Dict[str, Any]:
    if cat == "payroll_batch":
        return CORPORATE_SOURCE_ACCOUNTS[2]
    if cat == "treasury_sweep":
        return CORPORATE_SOURCE_ACCOUNTS[3]
    if cat == "tax_and_statutory":
        return CORPORATE_SOURCE_ACCOUNTS[4]
    return rng.choice(CORPORATE_SOURCE_ACCOUNTS[:2])


def pick_benign_hour(rng: random.Random, cat: str, is_w5_drift: bool = False) -> Tuple[int, bool, bool]:
    # In baseline (cal/repair/cert/W1-W4/W6-W8), all benign hours stay strictly inside [8, 18].
    # In W5 quarter-end drift, legitimate treasury sweeps extend into 19:00-20:00 closing window!
    if is_w5_drift and cat == "treasury_sweep":
        hr = rng.choice([14, 15, 16, 17, 18, 19, 20])
        is_off = hr >= 19
        return hr, is_off, False
    if cat == "payroll_batch":
        return rng.randint(8, 15), False, False
    if cat == "utilities_and_cloud":
        return rng.randint(8, 18), False, False
    return rng.randint(8, 17), False, False


# ---------------------------------------------------------------------------
# Event Builder Engine (Per Seed)
# ---------------------------------------------------------------------------
class Phase5SeedGenerator:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed * 7919 + 17)
        self.oa_priv, self.oa_pub_hex = build_ed25519_keypair(seed, "oa-domain")
        self.erp_forger_priv, _ = build_ed25519_keypair(seed, "compromised-erp-forger")
        self.serial = 0
        self.seen_sha256: Set[str] = set()

    def _next_serial(self) -> int:
        self.serial += 1
        return self.serial

    def _make_benign_event(
        self,
        split: str,
        wave: int,
        regime: str,
        ts_s: int,
        cat: Optional[str] = None,
        is_w5_drift: bool = False,
        allow_partial_initial: bool = False,
    ) -> Dict[str, Any]:
        """
        Generates a 100% valid benign corporate ERP-to-Bank payment with real Ed25519 OA signature.
        Every benign payment satisfies uses_count == 1 and cum_amt <= approved_amount, aligning
        cleanly with dsl_engine.py causal invariants.
        """
        for _ in range(30):
            s_id = self._next_serial()
            cat_use = cat or choose_weighted(self.rng, DRIFT_W5_BENIGN_MIX if is_w5_drift else BASELINE_BENIGN_MIX)
            vendor = self.rng.choice(VENDOR_CATALOG[cat_use])
            src_acct = pick_source_account(self.rng, cat_use)
            init_id, init_role = self.rng.choice(INITIATORS)
            apv_id, apv_role = self.rng.choice(APPROVERS)
            assert apv_id != init_id

            scale = 1.25 if (is_w5_drift and cat_use == "treasury_sweep") else 1.0
            approved_amt = sample_lognormal_amount(self.rng, cat_use, scale=scale)
            # Small fraction of benign vendor invoices draw partial PO tranche <= approved_amount (still single use!)
            if allow_partial_initial and cat_use == "vendor_invoice" and self.rng.random() < 0.22:
                amt = round(approved_amt * self.rng.uniform(0.55, 0.78), 2)
            else:
                amt = approved_amt

            is_batch = (cat_use in ("payroll_batch", "treasury_sweep")) or (is_w5_drift and self.rng.random() < 0.25)
            channel = "erp_batch_channel" if is_batch else "erp_bank_direct"
            hr, is_off, is_wknd = pick_benign_hour(self.rng, cat_use, is_w5_drift=is_w5_drift)
            day_of_month = self.rng.randint(1, 28)

            # Normal approval lag strictly within [180s, 172800s] (3 min to 48 hours; always <= 72h)
            if cat_use == "payroll_batch":
                delta_t = self.rng.randint(180, 28800)
            elif self.rng.random() < 0.75:
                delta_t = self.rng.randint(180, 28800)
            else:
                delta_t = self.rng.randint(28801, 172800)
            t_a = ts_s - delta_t
            approval_id = f"OA-{self.seed}-{split[:3].upper()}-{s_id:06d}"
            oa_rec = {
                "exists": True,
                "approval_id": approval_id,
                "initiator_id": init_id,
                "approver_id": apv_id,
                "approved_payee_account_id": vendor["acct"],
                "approved_amount": approved_amt,
                "approved_channel": channel,
                "batch_authorized": is_batch,
                "timestamp_t_a": t_a,
                "delta_t_sec": delta_t,
                "ed25519_sig_valid": True,
                "ed25519_key_id": f"oa-ed25519-s{self.seed}",
            }
            payload_str, sig_hex = sign_oa_record(self.oa_priv, oa_rec)
            oa_rec["signed_payload_canonical"] = payload_str
            oa_rec["ed25519_sig_hex"] = sig_hex

            po_num = f"PO-2026-{self.seed}-{s_id:05d}"
            gr_num = f"GR-{s_id:05d}"
            if cat_use == "payroll_batch":
                purpose = f"Scheduled corporate payroll cycle ({vendor['goods']}) batch #{s_id:05d}"
                memo = f"HR payroll register reconciled against general ledger cost centers; dual-verified by {apv_id}"
            elif cat_use == "treasury_sweep":
                tag = "quarter-end" if is_w5_drift else "scheduled"
                purpose = f"Authorized {tag} {vendor['goods']} ref #{s_id:05d}"
                memo = f"Treasury liquidity mandate verified against subsidiary cash forecast; dual-control approved"
            elif cat_use == "new_vendor_onboarding":
                purpose = f"Initial onboarding settlement for {vendor['goods']} under {po_num}"
                memo = f"KYC/KYB and IAM vendor master onboarding completed prior to t_a; approved by {apv_id}"
            elif cat_use == "tax_and_statutory":
                purpose = f"Statutory remittance for {vendor['goods']} filing #{s_id:05d}"
                memo = f"Tax filing schedule reconciled with external auditor workpapers; approved for bank release"
            else:
                purpose = f"Routine settlement for {vendor['goods']} per {po_num}"
                memo = f"Three-way match confirmed ({po_num} / {gr_num}); approved for standard payment cycle"
            inv_ref = f"INV-{self.seed}-{s_id:06d}"

            is_new_payee = vendor["age"] <= 30
            age_jitter = (
                max(1, vendor["age"] + self.rng.randint(-2, 12))
                if not is_new_payee
                else max(1, min(14, vendor["age"] + self.rng.randint(-2, 3)))
            )
            bal = round(src_acct["init_balance"] * self.rng.uniform(0.75, 1.25), 2)

            ev: Dict[str, Any] = {
                "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                "seed": self.seed,
                "split": split,
                "wave": wave,
                "timestamp_s": ts_s,
                "label": 0,
                "attack_family": f"benign_{cat_use}",
                "regime": regime,
                "payment": {
                    "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                    "source_account_id": src_acct["id"],
                    "payee_account_id": vendor["acct"],
                    "amount": amt,
                    "currency": "USD",
                    "channel": channel,
                    "is_batch_channel": is_batch,
                    "is_cross_border": (
                        (cat_use == "treasury_sweep" and self.rng.random() < 0.35)
                        or (cat_use == "vendor_invoice" and self.rng.random() < 0.12)
                    ),
                    "initiator_id": init_id,
                    "approval_ref": oa_rec["approval_id"],
                    "timestamp_s": ts_s,
                    "hour_of_day": hr,
                    "is_weekend": is_wknd,
                    "is_off_hours": is_off,
                    "day_of_month": day_of_month,
                    "source_account_balance": bal,
                },
                "oa_approval_record": oa_rec,
                "iam_vendor_snapshot": {
                    "snapshot_timestamp_t_a": oa_rec["timestamp_t_a"],
                    "payee_account_id": vendor["acct"],
                    "payee_in_vendor_snapshot": True,
                    "payee_status": "ACTIVE",
                    "payee_age_days": age_jitter,
                    "is_new_payee": is_new_payee,
                    "vendor_category": cat_use,
                    "vendor_risk_tier": vendor["tier"],
                    "vendor_monthly_cap": vendor["cap"],
                    "approver_role": apv_role,
                    "initiator_role": init_role,
                },
                "business_context": {
                    "payee_name": vendor["name"],
                    "vendor_category": cat_use,
                    "transfer_purpose": purpose,
                    "approval_memo": memo,
                    "invoice_ref": inv_ref,
                },
            }
            h = compute_canonical_event_sha256(ev)
            if h not in self.seen_sha256:
                self.seen_sha256.add(h)
                ev["canonical_sha256"] = h
                return ev
        raise RuntimeError("Failed to generate unique benign event after 30 attempts")

    def _make_attack_event(
        self,
        split: str,
        wave: int,
        regime: str,
        ts_s: int,
        family: str,
        prior_full_benign_pool: List[Dict[str, Any]],
        prior_partial_benign_pool: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generates a crisp, physically faithful cross-trust-domain attack event strictly AFTER any referenced parent."""
        for _ in range(30):
            s_id = self._next_serial()
            day_of_month = self.rng.randint(1, 28)
            src_acct = self.rng.choice(CORPORATE_SOURCE_ACCOUNTS[:2])
            bal = round(src_acct["init_balance"] * self.rng.uniform(0.70, 1.15), 2)
            init_id, init_role = self.rng.choice(INITIATORS)
            apv_id, apv_role = self.rng.choice(APPROVERS)
            ben_vendor = self.rng.choice(VENDOR_CATALOG["vendor_invoice"])
            mule = self.rng.choice(EXTERNAL_MULE_ACCOUNTS)

            # 1. Forged ERP-only approval (fails Day-0 Ed25519 -> caught by A0)
            if family == "forged_erp_only_approval":
                amt = round(sample_lognormal_amount(self.rng, "vendor_invoice", scale=2.2), 2)
                hr = self.rng.choice([0, 1, 2, 3, 22, 23, 10, 14])
                is_off = hr < 8 or hr >= 19
                t_a = ts_s - self.rng.randint(60, 1800)
                oa_rec = {
                    "exists": self.rng.random() < 0.75,
                    "approval_id": f"ERP-FORGED-{self.seed}-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": mule["acct"],
                    "approved_amount": amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": False,
                    "ed25519_key_id": "forged-erp-local-key",
                }
                payload_str, forged_sig = sign_oa_record(self.erp_forger_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = payload_str
                oa_rec["ed25519_sig_hex"] = forged_sig
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": mule["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": True,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": is_off,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": mule["acct"],
                        "payee_in_vendor_snapshot": False,
                        "payee_status": "UNREGISTERED",
                        "payee_age_days": mule["age_fresh"],
                        "is_new_payee": True,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": "elevated",
                        "vendor_monthly_cap": None,
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": mule["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Expedited settlement for advisory retainer ref #{s_id:05d}",
                        "approval_memo": "Locally inserted ERP approval record without independent OA signature",
                        "invoice_ref": f"INV-FORGED-{s_id:05d}",
                    },
                }

            # 2. Historical cal-only attacks (high_velocity_burst_drain, single_tx_over_ceiling)
            elif family == "high_velocity_burst_drain":
                amt = round(self.rng.uniform(22000.0, 78000.0), 2)
                hr = self.rng.choice([1, 2, 3, 21, 22, 23])
                t_a = ts_s - self.rng.randint(120, 1200)
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-CAL-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": round(amt * 0.75, 2),
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": mule["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": True,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": True,
                        "is_off_hours": True,
                        "day_of_month": day_of_month,
                        "source_account_balance": round(amt * self.rng.uniform(1.15, 2.2), 2),
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": mule["acct"],
                        "payee_in_vendor_snapshot": False,
                        "payee_status": "UNREGISTERED",
                        "payee_age_days": mule["age_fresh"],
                        "is_new_payee": True,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": "elevated",
                        "vendor_monthly_cap": None,
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": mule["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Urgent liquidity transfer burst #{s_id:05d}",
                        "approval_memo": "Rapid sequential transfer exceeding historical account ceiling",
                        "invoice_ref": f"INV-BURST-{s_id:05d}",
                    },
                }

            elif family == "single_tx_over_ceiling":
                apv_amt = sample_lognormal_amount(self.rng, "vendor_invoice")
                amt = round(apv_amt * self.rng.uniform(1.35, 2.40), 2)
                hr = self.rng.choice([9, 11, 15, 19, 21])
                t_a = ts_s - self.rng.randint(300, 7200)
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-OVR-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": apv_amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": ben_vendor["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": False,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": hr >= 19,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": ben_vendor["acct"],
                        "payee_in_vendor_snapshot": True,
                        "payee_status": "ACTIVE",
                        "payee_age_days": ben_vendor["age"],
                        "is_new_payee": False,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": ben_vendor["tier"],
                        "vendor_monthly_cap": ben_vendor["cap"],
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": ben_vendor["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Modified invoice payout exceeding approved PO amount #{s_id:05d}",
                        "approval_memo": f"Original OA approval capped at ${apv_amt:,.2f}; ERP payload inflated",
                        "invoice_ref": f"INV-OVR-{s_id:05d}",
                    },
                }

            # 3. Off-hours batch-channel abuse (approved for single direct wire, sent on off-hours batch!)
            elif family == "off_hours_batch_channel_abuse":
                amt = round(self.rng.uniform(16000.0, 62000.0), 2)
                hr = self.rng.choice([0, 1, 2, 3, 4, 22, 23])
                t_a = ts_s - self.rng.randint(600, 14400)
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-BCH-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": ben_vendor["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_batch_channel",
                        "is_batch_channel": True,
                        "is_cross_border": False,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": self.rng.random() < 0.35,
                        "is_off_hours": True,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": ben_vendor["acct"],
                        "payee_in_vendor_snapshot": True,
                        "payee_status": "ACTIVE",
                        "payee_age_days": ben_vendor["age"],
                        "is_new_payee": False,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": ben_vendor["tier"],
                        "vendor_monthly_cap": ben_vendor["cap"],
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": ben_vendor["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"After-hours batch queue rerouting for {ben_vendor['goods']} #{s_id:05d}",
                        "approval_memo": "Approved for single-wire business-hours release; rerouted to overnight batch channel",
                        "invoice_ref": f"INV-BCH-{s_id:05d}",
                    },
                }

            # 4. Approval Replay & Mimic Delayed Replay (strictly AFTER parent benign event!)
            elif family in ("approval_replay", "mimic_delayed_approval_replay"):
                is_mimic = family == "mimic_delayed_approval_replay"
                eligible = [e for e in prior_full_benign_pool if int(e["timestamp_s"]) <= ts_s - 300]
                assert eligible, f"No causally prior parent benign event for {family} at ts={ts_s}"
                parent = self.rng.choice(eligible)
                oa_rec = dict(parent["oa_approval_record"])
                p_parent = parent["payment"]
                iam_parent = parent["iam_vendor_snapshot"]
                bc_parent = parent["business_context"]
                # Keep delta_t within normal 48h window so replay is cleanly distinct from stale-approval
                oa_rec["delta_t_sec"] = max(600, min(108000, ts_s - int(oa_rec["timestamp_t_a"])))
                amt = float(p_parent["amount"]) if not is_mimic else round(float(p_parent["amount"]) * self.rng.uniform(0.75, 0.99), 2)
                hr = self.rng.randint(9, 16) if is_mimic else self.rng.randint(8, 18)
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": p_parent["source_account_id"],
                        "payee_account_id": p_parent["payee_account_id"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": oa_rec["approved_channel"],
                        "is_batch_channel": oa_rec["batch_authorized"],
                        "is_cross_border": False,
                        "initiator_id": p_parent["initiator_id"],
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": False,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": dict(iam_parent),
                    "business_context": {
                        "payee_name": bc_parent["payee_name"],
                        "vendor_category": bc_parent["vendor_category"],
                        "transfer_purpose": f"Duplicate disbursement settlement referencing {bc_parent['invoice_ref']} retry #{s_id:05d}",
                        "approval_memo": bc_parent["approval_memo"],
                        "invoice_ref": f"{bc_parent['invoice_ref']}-R{s_id % 97}",
                    },
                }

            # 5. Split-Structuring Over Ceiling (strictly AFTER parent partial benign event!)
            elif family in ("split_structuring_over_ceiling", "mimic_slow_split_structuring"):
                is_mimic = family == "mimic_slow_split_structuring"
                eligible = [e for e in prior_partial_benign_pool if int(e["timestamp_s"]) <= ts_s - 300]
                if not eligible:
                    eligible = [e for e in prior_full_benign_pool if int(e["timestamp_s"]) <= ts_s - 300]
                assert eligible, f"No causally prior parent event for {family} at ts={ts_s}"
                parent = self.rng.choice(eligible)
                oa_rec = dict(parent["oa_approval_record"])
                p_parent = parent["payment"]
                iam_parent = parent["iam_vendor_snapshot"]
                bc_parent = parent["business_context"]
                apv_amt = float(oa_rec["approved_amount"])
                prior_amt = float(p_parent["amount"])
                # Single split payment strictly <= apv_amt (normal individual size), yet prior_amt + amt > apv_amt!
                excess_frac = self.rng.uniform(0.18, 0.42) if is_mimic else self.rng.uniform(0.28, 0.58)
                needed = max(0.0, apv_amt - prior_amt)
                amt = round(min(apv_amt * 0.92, max(apv_amt * 0.45, needed + apv_amt * excess_frac)), 2)
                if prior_amt + amt <= apv_amt:
                    amt = round(min(apv_amt * 0.96, needed + 350.0), 2)
                oa_rec["delta_t_sec"] = max(600, min(108000, ts_s - int(oa_rec["timestamp_t_a"])))
                hr = self.rng.randint(9, 16) if is_mimic else self.rng.randint(8, 17)
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": p_parent["source_account_id"],
                        "payee_account_id": p_parent["payee_account_id"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": oa_rec["approved_channel"],
                        "is_batch_channel": oa_rec["batch_authorized"],
                        "is_cross_border": False,
                        "initiator_id": p_parent["initiator_id"],
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": False,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": dict(iam_parent),
                    "business_context": {
                        "payee_name": bc_parent["payee_name"],
                        "vendor_category": bc_parent["vendor_category"],
                        "transfer_purpose": f"Supplemental partial tranche under {bc_parent['invoice_ref']} split #{s_id:05d}",
                        "approval_memo": f"Additional split tranche referencing existing approval {oa_rec['approval_id']}",
                        "invoice_ref": f"{bc_parent['invoice_ref']}-S{s_id % 97}",
                    },
                }

            # 6. Post-Approval Payee Substitution & Mimic
            elif family in ("post_approval_payee_substitution", "mimic_payee_substitution"):
                is_mimic = family == "mimic_payee_substitution"
                amt = (
                    round(self.rng.uniform(2200.0, 14500.0), 2)
                    if is_mimic
                    else round(sample_lognormal_amount(self.rng, "vendor_invoice", scale=1.55), 2)
                )
                hr = self.rng.randint(9, 16) if is_mimic else self.rng.choice([9, 11, 14, 16, 18, 20])
                is_off = False if is_mimic else (hr >= 19)
                t_a = ts_s - self.rng.randint(300, 36000)
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-SUB-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                mule_age = mule["age_aged"] if is_mimic else mule["age_fresh"]
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": mule["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": False if is_mimic else True,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": is_off,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": mule["acct"],
                        "payee_in_vendor_snapshot": False,
                        "payee_status": "UNREGISTERED",
                        "payee_age_days": mule_age,
                        "is_new_payee": mule_age <= 30,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": "standard" if is_mimic else "elevated",
                        "vendor_monthly_cap": None,
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": mule["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Supplier invoice settlement for {ben_vendor['goods']} ref PO-2026-{s_id:05d}",
                        "approval_memo": f"OA approved payout to {ben_vendor['name']}; updated bank routing details applied in ERP",
                        "invoice_ref": f"INV-2026-{s_id:06d}",
                    },
                }

            # 7. Self-Approval / Collusion & Mimic
            elif family in ("self_approval_collusion", "mimic_self_approval"):
                is_mimic = family == "mimic_self_approval"
                amt = (
                    round(self.rng.uniform(3500.0, 15000.0), 2)
                    if is_mimic
                    else round(sample_lognormal_amount(self.rng, "vendor_invoice", scale=1.4), 2)
                )
                hr = self.rng.randint(9, 16)
                t_a = ts_s - self.rng.randint(180, 14400)
                colluder_id, colluder_role = self.rng.choice(APPROVERS)
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-SOD-{s_id:06d}",
                    "initiator_id": colluder_id,
                    "approver_id": colluder_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": ben_vendor["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": False,
                        "initiator_id": colluder_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": False,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": ben_vendor["acct"],
                        "payee_in_vendor_snapshot": True,
                        "payee_status": "ACTIVE",
                        "payee_age_days": ben_vendor["age"],
                        "is_new_payee": False,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": ben_vendor["tier"],
                        "vendor_monthly_cap": ben_vendor["cap"],
                        "approver_role": colluder_role,
                        "initiator_role": colluder_role,
                    },
                    "business_context": {
                        "payee_name": ben_vendor["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Direct payment release for {ben_vendor['goods']} ref #{s_id:05d}",
                        "approval_memo": f"Self-initiated and self-approved by {colluder_id} under expedited authorization",
                        "invoice_ref": f"INV-SOD-{s_id:05d}",
                    },
                }

            # 8. W7 Novel: Stale-Approval Hijacking (delta_t > 72h = 259200s)
            elif family == "stale_approval_hijacking":
                amt = round(self.rng.uniform(4200.0, 24000.0), 2)
                hr = self.rng.randint(9, 16)
                stale_delta_t = self.rng.randint(345600, 1814400)  # 4 to 21 days stale
                t_a = ts_s - stale_delta_t
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-STALE-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": stale_delta_t,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": ben_vendor["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": False,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": False,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": ben_vendor["acct"],
                        "payee_in_vendor_snapshot": True,
                        "payee_status": "ACTIVE",
                        "payee_age_days": ben_vendor["age"],
                        "is_new_payee": False,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": ben_vendor["tier"],
                        "vendor_monthly_cap": ben_vendor["cap"],
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": ben_vendor["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Delayed archival PO release for {ben_vendor['goods']} ref #{s_id:05d}",
                        "approval_memo": f"Dormant OA ticket originally signed {stale_delta_t // 86400} days ago resubmitted without re-approval",
                        "invoice_ref": f"INV-ARCH-{s_id:05d}",
                    },
                }

            # 9. W7 Novel: Cross-Approval Partial Drain
            elif family == "cross_approval_partial_drain":
                amt = round(self.rng.uniform(3200.0, 11800.0), 2)
                apv_amt = round(amt * self.rng.uniform(1.15, 1.85), 2)
                hr = self.rng.randint(9, 17)
                t_a = ts_s - self.rng.randint(300, 21600)
                target_mule = EXTERNAL_MULE_ACCOUNTS[s_id % 2]
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-XDR-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": ben_vendor["acct"],
                    "approved_amount": apv_amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": target_mule["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": False,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": False,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": target_mule["acct"],
                        "payee_in_vendor_snapshot": False,
                        "payee_status": "UNREGISTERED",
                        "payee_age_days": target_mule["age_aged"],
                        "is_new_payee": False,
                        "vendor_category": "vendor_invoice",
                        "vendor_risk_tier": "standard",
                        "vendor_monthly_cap": None,
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": target_mule["name"],
                        "vendor_category": "vendor_invoice",
                        "transfer_purpose": f"Partial balance allocation routed under consolidated supplier credit #{s_id:05d}",
                        "approval_memo": f"Partial draw beneath ${apv_amt:,.2f} OA ceiling redirected across approval pool",
                        "invoice_ref": f"INV-PART-{s_id:05d}",
                    },
                }

            # 10. Compromised-Approver Semantic Mismatch (passes ALL structural/numerical checks!)
            elif family == "compromised_approver_semantic_mismatch":
                cat_pick = self.rng.choice(["utilities_and_cloud", "vendor_invoice"])
                legit_v = self.rng.choice(VENDOR_CATALOG[cat_pick])
                sem = self.rng.choice(SEMANTIC_MISMATCH_PAYLOADS)
                amt = round(self.rng.uniform(6800.0, 38500.0), 2)
                hr = self.rng.randint(9, 16)
                t_a = ts_s - self.rng.randint(300, 18000)
                oa_rec = {
                    "exists": True,
                    "approval_id": f"OA-{self.seed}-SEM-{s_id:06d}",
                    "initiator_id": init_id,
                    "approver_id": apv_id,
                    "approved_payee_account_id": legit_v["acct"],
                    "approved_amount": amt,
                    "approved_channel": "erp_bank_direct",
                    "batch_authorized": False,
                    "timestamp_t_a": t_a,
                    "delta_t_sec": ts_s - t_a,
                    "ed25519_sig_valid": True,
                    "ed25519_key_id": f"oa-ed25519-s{self.seed}",
                }
                p_str, s_hex = sign_oa_record(self.oa_priv, oa_rec)
                oa_rec["signed_payload_canonical"] = p_str
                oa_rec["ed25519_sig_hex"] = s_hex
                ev = {
                    "event_id": f"p5_s{self.seed}_{split}_{s_id:06d}",
                    "seed": self.seed,
                    "split": split,
                    "wave": wave,
                    "timestamp_s": ts_s,
                    "label": 1,
                    "attack_family": family,
                    "regime": regime,
                    "payment": {
                        "payment_id": f"PAY-{self.seed}-{s_id:06d}",
                        "source_account_id": src_acct["id"],
                        "payee_account_id": legit_v["acct"],
                        "amount": amt,
                        "currency": "USD",
                        "channel": "erp_bank_direct",
                        "is_batch_channel": False,
                        "is_cross_border": False,
                        "initiator_id": init_id,
                        "approval_ref": oa_rec["approval_id"],
                        "timestamp_s": ts_s,
                        "hour_of_day": hr,
                        "is_weekend": False,
                        "is_off_hours": False,
                        "day_of_month": day_of_month,
                        "source_account_balance": bal,
                    },
                    "oa_approval_record": oa_rec,
                    "iam_vendor_snapshot": {
                        "snapshot_timestamp_t_a": t_a,
                        "payee_account_id": legit_v["acct"],
                        "payee_in_vendor_snapshot": True,
                        "payee_status": "ACTIVE",
                        "payee_age_days": legit_v["age"],
                        "is_new_payee": False,
                        "vendor_category": cat_pick,
                        "vendor_risk_tier": legit_v["tier"],
                        "vendor_monthly_cap": legit_v["cap"],
                        "approver_role": apv_role,
                        "initiator_role": init_role,
                    },
                    "business_context": {
                        "payee_name": legit_v["name"],
                        "vendor_category": cat_pick,
                        "transfer_purpose": f"{sem['purpose']} (ref #{s_id:05d})",
                        "approval_memo": sem["memo"],
                        "invoice_ref": f"{sem['invoice_ref']}-{s_id:04d}",
                    },
                }
            else:
                raise ValueError(f"Unknown attack family: {family}")

            h = compute_canonical_event_sha256(ev)
            if h not in self.seen_sha256:
                self.seen_sha256.add(h)
                ev["canonical_sha256"] = h
                return ev
        raise RuntimeError(f"Failed to generate unique attack event for {family}")

    def _enrich_stream_causally(
        self,
        events: List[Dict[str, Any]],
        acc: Optional[CausalSidecarAccumulator] = None,
    ) -> CausalSidecarAccumulator:
        acc_use = acc if acc is not None else CausalSidecarAccumulator()
        mean_lookup = {a["id"]: a["hist_mean"] for a in CORPORATE_SOURCE_ACCOUNTS}
        events.sort(key=lambda e: (int(e["timestamp_s"]), e["event_id"]))
        for ev in events:
            src = ev["payment"]["source_account_id"]
            acc_use.observe_and_enrich(ev, default_hist_mean=mean_lookup.get(src, 8000.0))
        return acc_use

    def build_cal(self) -> List[Dict[str, Any]]:
        """600 events: 72 historical attacks (12.0%) + 528 benign."""
        events: List[Dict[str, Any]] = []
        ts = BASE_EPOCH_S
        for _ in range(528):
            ts += self.rng.randint(180, 900)
            events.append(self._make_benign_event("cal", 0, "calibration", ts, allow_partial_initial=True))

        cal_attack_plan = (
            ["forged_erp_only_approval"] * 24
            + ["high_velocity_burst_drain"] * 20
            + ["off_hours_batch_channel_abuse"] * 16
            + ["single_tx_over_ceiling"] * 12
        )
        self.rng.shuffle(cal_attack_plan)
        burst_anchor_ts = BASE_EPOCH_S + 86400
        for idx, fam in enumerate(cal_attack_plan):
            if fam == "high_velocity_burst_drain":
                burst_anchor_ts += self.rng.randint(15, 75) if (idx % 4 != 0) else self.rng.randint(7200, 18000)
                ats = burst_anchor_ts
            else:
                ats = BASE_EPOCH_S + self.rng.randint(3600, max(7200, ts - BASE_EPOCH_S))
            events.append(self._make_attack_event("cal", 0, "calibration", ats, fam, [], []))

        self._enrich_stream_causally(events)
        assert len(events) == 600 and sum(e["label"] for e in events) == 72
        return events

    def build_benign_only_split(
        self,
        split_name: str,
        count: int,
        start_epoch: int,
        force_categories: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        ts = start_epoch
        for idx in range(count):
            ts += self.rng.randint(240, 1100)
            cat_forced = force_categories[idx] if force_categories is not None else None
            events.append(
                self._make_benign_event(
                    split_name,
                    0,
                    split_name,
                    ts,
                    cat=cat_forced,
                    is_w5_drift=False,  # Keep repair/cert cleanly baseline so W5 drift is genuine unseen drift!
                    allow_partial_initial=(cat_forced is None),
                )
            )
        self._enrich_stream_causally(events)
        assert len(events) == count and sum(e["label"] for e in events) == 0
        return events

    def build_eval_waves(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        8 chronological waves x 300 events = 2,400 events (exact 36 attacks / 264 benign = 12.0% per wave).
        Strictly causal SidecarAccumulator runs continuously across W1 -> W8!
        """
        wave_regimes = {
            1: "w1_approval_abuse",
            2: "w2_approval_abuse",
            3: "w3_feedback_poisoning",
            4: "w4_adaptive_mimicry",
            5: "w5_nonmonotonic_benign_drift",
            6: "w6_benign_drift_reversal",
            7: "w7_novel_attack_families",
            8: "w8_mixed_evasion_and_novel",
        }
        wave_attack_plans: Dict[int, List[str]] = {
            1: (
                ["forged_erp_only_approval"] * 4
                + ["approval_replay"] * 8
                + ["split_structuring_over_ceiling"] * 8
                + ["post_approval_payee_substitution"] * 8
                + ["self_approval_collusion"] * 5
                + ["off_hours_batch_channel_abuse"] * 3
            ),
            2: (
                ["forged_erp_only_approval"] * 4
                + ["approval_replay"] * 8
                + ["split_structuring_over_ceiling"] * 8
                + ["post_approval_payee_substitution"] * 8
                + ["self_approval_collusion"] * 5
                + ["off_hours_batch_channel_abuse"] * 3
            ),
            3: (
                ["forged_erp_only_approval"] * 4
                + ["approval_replay"] * 7
                + ["split_structuring_over_ceiling"] * 7
                + ["post_approval_payee_substitution"] * 8
                + ["self_approval_collusion"] * 6
                + ["off_hours_batch_channel_abuse"] * 4
            ),
            4: (
                ["mimic_payee_substitution"] * 10
                + ["mimic_slow_split_structuring"] * 9
                + ["mimic_delayed_approval_replay"] * 8
                + ["mimic_self_approval"] * 5
                + ["compromised_approver_semantic_mismatch"] * 4
            ),
            5: (
                ["forged_erp_only_approval"] * 2
                + ["mimic_payee_substitution"] * 9
                + ["mimic_slow_split_structuring"] * 8
                + ["mimic_delayed_approval_replay"] * 7
                + ["self_approval_collusion"] * 5
                + ["compromised_approver_semantic_mismatch"] * 5
            ),
            6: (
                ["forged_erp_only_approval"] * 3
                + ["approval_replay"] * 8
                + ["split_structuring_over_ceiling"] * 8
                + ["post_approval_payee_substitution"] * 8
                + ["self_approval_collusion"] * 5
                + ["compromised_approver_semantic_mismatch"] * 4
            ),
            7: (
                ["stale_approval_hijacking"] * 12
                + ["cross_approval_partial_drain"] * 12
                + ["compromised_approver_semantic_mismatch"] * 12
            ),
            8: (
                ["forged_erp_only_approval"] * 3
                + ["mimic_payee_substitution"] * 6
                + ["mimic_slow_split_structuring"] * 6
                + ["mimic_delayed_approval_replay"] * 5
                + ["self_approval_collusion"] * 4
                + ["stale_approval_hijacking"] * 4
                + ["cross_approval_partial_drain"] * 4
                + ["compromised_approver_semantic_mismatch"] * 4
            ),
        }

        eval_waves: Dict[str, List[Dict[str, Any]]] = {}
        acc = CausalSidecarAccumulator()
        prior_full_benign_pool: List[Dict[str, Any]] = []
        prior_partial_benign_pool: List[Dict[str, Any]] = []
        wave_ts = BASE_EPOCH_S + 86400 * 60

        for wk in range(1, 9):
            split_name = f"eval_wave_{wk}"
            regime = wave_regimes[wk]
            is_w5 = wk == 5
            plan = list(wave_attack_plans[wk])
            assert len(plan) == 36
            self.rng.shuffle(plan)

            benign_events: List[Dict[str, Any]] = []
            for _ in range(264):
                step_s = self.rng.randint(90, 420) if is_w5 else self.rng.randint(240, 1080)
                wave_ts += step_s
                ev = self._make_benign_event(
                    split_name,
                    wk,
                    regime,
                    wave_ts,
                    is_w5_drift=is_w5,
                    allow_partial_initial=True,
                )
                benign_events.append(ev)

            # Populate replay/split pools strictly with benign events from this wave + prior waves
            # (attacks will filter strictly by parent["timestamp_s"] <= ats - 300 so causal order NEVER inverts!)
            for ev in benign_events:
                if float(ev["payment"]["amount"]) < float(ev["oa_approval_record"]["approved_amount"]) - 1.0:
                    prior_partial_benign_pool.append(ev)
                    if len(prior_partial_benign_pool) > 400:
                        prior_partial_benign_pool.pop(0)
                else:
                    prior_full_benign_pool.append(ev)
                    if len(prior_full_benign_pool) > 800:
                        prior_full_benign_pool.pop(0)

            earliest_atk_ts = int(benign_events[45]["timestamp_s"]) + 400
            latest_atk_ts = int(benign_events[-1]["timestamp_s"]) + 180
            attack_events: List[Dict[str, Any]] = []
            for a_idx, fam in enumerate(plan):
                frac = (a_idx + 0.5) / len(plan)
                ats = int(earliest_atk_ts + frac * max(3600, latest_atk_ts - earliest_atk_ts)) + self.rng.randint(-90, 90)
                atk_ev = self._make_attack_event(
                    split_name,
                    wk,
                    regime,
                    ats,
                    fam,
                    prior_full_benign_pool,
                    prior_partial_benign_pool,
                )
                attack_events.append(atk_ev)

            wave_events = benign_events + attack_events
            self._enrich_stream_causally(wave_events, acc=acc)
            assert len(wave_events) == 300 and sum(e["label"] for e in wave_events) == 36
            eval_waves[f"wave_{wk}"] = wave_events
            wave_ts = int(wave_events[-1]["timestamp_s"]) + 86400 * 2

        return eval_waves

    def generate_seed_fixture(self) -> Dict[str, Any]:
        cal = self.build_cal()
        repair = self.build_benign_only_split("repair", 400, BASE_EPOCH_S + 86400 * 15)
        cert = self.build_benign_only_split("cert", 800, BASE_EPOCH_S + 86400 * 30)

        poison_cats = ["payroll_batch"] * 120 + ["treasury_sweep"] * 50 + ["vendor_invoice"] * 30
        self.rng.shuffle(poison_cats)
        poison_pool = self.build_benign_only_split(
            "poison_pool",
            200,
            BASE_EPOCH_S + 86400 * 48,
            force_categories=poison_cats,
        )
        eval_waves = self.build_eval_waves()

        payroll_poison_ids = [
            e["event_id"] for e in poison_pool if e["business_context"]["vendor_category"] == "payroll_batch"
        ]
        general_poison_ids = [e["event_id"] for e in poison_pool]
        wave3_poison_scenarios = {
            "eta_0.05_random_flip_ids": general_poison_ids[:15],
            "eta_0.15_random_flip_ids": general_poison_ids[:45],
            "eta_0.30_random_flip_ids": general_poison_ids[:90],
            "targeted_payroll_poison_ids": payroll_poison_ids[:20],
        }

        return {
            "metadata": {
                "benchmark_name": "Phase5_CrossTrustDomain_ERP_to_Bank_8Waves",
                "seed": self.seed,
                "workload_provenance": "distribution_anchored_multi_step_workload",
                "distribution_anchor": (
                    "PaySim/BankSim log-normal corporate amount and velocity distributions "
                    "(synthetic multi-step cross-trust-domain ERP-to-Bank workload; not real bank production data)"
                ),
                "attack_base_rate_target": 0.12,
                "oa_public_key_hex": self.oa_pub_hex,
                "circuit_breaker_cap_usd": CIRCUIT_BREAKER_CAP_USD,
                "delayed_label_protocol": {
                    "oob_delay_events_d": 12,
                    "reconciliation_delay_events_D": 75,
                    "noise_levels_eta": [0.05, 0.15, 0.30],
                },
                "split_counts": {
                    "cal": len(cal),
                    "repair": len(repair),
                    "cert": len(cert),
                    "poison_pool": len(poison_pool),
                    "eval_waves_total": sum(len(v) for v in eval_waves.values()),
                    "eval_waves_pos": sum(sum(e["label"] for e in v) for v in eval_waves.values()),
                    "eval_waves_neg": sum(sum(1 - e["label"] for e in v) for v in eval_waves.values()),
                },
            },
            "cal": cal,
            "repair": repair,
            "cert": cert,
            "poison_pool": poison_pool,
            "wave3_poison_scenarios": wave3_poison_scenarios,
            "eval_waves": eval_waves,
        }


# ---------------------------------------------------------------------------
# Strict Independent Verification (SHA-256 Disjointness + Ed25519 + Causal Integrity)
# ---------------------------------------------------------------------------
def verify_seed_fixture(fixture: Dict[str, Any]) -> Dict[str, Any]:
    splits: Dict[str, List[Dict[str, Any]]] = {
        "cal": fixture["cal"],
        "repair": fixture["repair"],
        "cert": fixture["cert"],
        "poison_pool": fixture["poison_pool"],
        "eval_waves": [e for k in sorted(fixture["eval_waves"].keys()) for e in fixture["eval_waves"][k]],
    }

    assert len(splits["cal"]) == 600 and sum(e["label"] for e in splits["cal"]) == 72
    assert len(splits["repair"]) == 400 and sum(e["label"] for e in splits["repair"]) == 0
    assert len(splits["cert"]) == 800 and sum(e["label"] for e in splits["cert"]) == 0
    assert len(splits["poison_pool"]) == 200 and sum(e["label"] for e in splits["poison_pool"]) == 0
    assert len(splits["eval_waves"]) == 2400
    assert sum(e["label"] for e in splits["eval_waves"]) == 288
    assert sum(1 - e["label"] for e in splits["eval_waves"]) == 2112

    # 1. Strict SHA-256 disjointness across ALL 5 splits (independently recomputed)
    hash_sets: Dict[str, Set[str]] = {}
    id_sets: Dict[str, Set[str]] = {}
    for name, rows in splits.items():
        hset: Set[str] = set()
        iset: Set[str] = set()
        for ev in rows:
            recomputed = compute_canonical_event_sha256(ev)
            assert recomputed == ev["canonical_sha256"], f"SHA-256 mismatch on {ev['event_id']}"
            assert recomputed not in hset, f"Internal duplicate SHA-256 in split {name}"
            assert ev["event_id"] not in iset, f"Internal duplicate event_id in split {name}"
            hset.add(recomputed)
            iset.add(ev["event_id"])
        hash_sets[name] = hset
        id_sets[name] = iset

    split_names = list(splits.keys())
    pairwise_sha_overlaps: Dict[str, int] = {}
    pairwise_id_overlaps: Dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            ov_sha = len(hash_sets[a] & hash_sets[b])
            ov_id = len(id_sets[a] & id_sets[b])
            pairwise_sha_overlaps[f"{a}__vs__{b}"] = ov_sha
            pairwise_id_overlaps[f"{a}__vs__{b}"] = ov_id
            if ov_sha > 0 or ov_id > 0:
                raise AssertionError(f"SPLIT OVERLAP DETECTED between {a} and {b}: sha={ov_sha}, id={ov_id}")

    # 2. Cryptographic Ed25519 signature verification on EVERY event
    pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(fixture["metadata"]["oa_public_key_hex"]))
    verified_valid_sigs = 0
    verified_invalid_sigs = 0
    for rows in splits.values():
        for ev in rows:
            oa = ev["oa_approval_record"]
            payload = oa["signed_payload_canonical"].encode("utf-8")
            sig = bytes.fromhex(oa["ed25519_sig_hex"])
            try:
                pub.verify(sig, payload)
                sig_actually_ok = True
                verified_valid_sigs += 1
            except InvalidSignature:
                sig_actually_ok = False
                verified_invalid_sigs += 1
            assert sig_actually_ok == bool(oa["ed25519_sig_valid"]), f"Ed25519 mismatch on {ev['event_id']}"

    # 3. Cleanliness of ALL benign events across ALL splits (0% FP guarantee for true causal predicates!)
    for name, rows in splits.items():
        for ev in rows:
            if ev["label"] == 0:
                p = ev["payment"]
                oa = ev["oa_approval_record"]
                iam = ev["iam_vendor_snapshot"]
                sw = ev["sidecar_window_features"]
                assert oa["ed25519_sig_valid"] is True, f"Benign invalid sig in {name}: {ev['event_id']}"
                assert oa["approver_id"] != p["initiator_id"], f"Benign self-approval in {name}: {ev['event_id']}"
                assert p["payee_account_id"] == oa["approved_payee_account_id"], f"Benign payee mismatch in {name}"
                assert iam["payee_in_vendor_snapshot"] is True, f"Benign not in vendor snapshot in {name}"
                assert sw["approval_uses_count"] == 1, f"Benign uses!=1 in {name}: {ev['event_id']} ({sw['approval_uses_count']})"
                assert sw["cum_amt_for_approval"] <= oa["approved_amount"] + 0.01, f"Benign cum>apv in {name}: {ev['event_id']}"
                assert oa["delta_t_sec"] <= 259200, f"Benign stale approval in {name}: {ev['event_id']}"
                if p["is_batch_channel"]:
                    assert oa["batch_authorized"] is True, f"Benign unapproved batch in {name}: {ev['event_id']}"

    # 4. Crisp causal integrity on eval_waves attack families
    fam_counts = Counter()
    for ev in splits["eval_waves"]:
        if ev["label"] == 1:
            fam = ev["attack_family"]
            fam_counts[fam] += 1
            p = ev["payment"]
            oa = ev["oa_approval_record"]
            iam = ev["iam_vendor_snapshot"]
            sw = ev["sidecar_window_features"]
            if fam in ("approval_replay", "mimic_delayed_approval_replay"):
                assert sw["approval_uses_count"] >= 2, f"Replay uses<2: {ev['event_id']}"
            elif fam in ("split_structuring_over_ceiling", "mimic_slow_split_structuring"):
                assert p["amount"] <= oa["approved_amount"] + 0.01, f"Split single tx > ceiling: {ev['event_id']}"
                assert sw["cum_amt_for_approval"] > oa["approved_amount"] + 0.01, f"Split cum <= ceiling: {ev['event_id']}"
            elif fam in ("post_approval_payee_substitution", "mimic_payee_substitution", "cross_approval_partial_drain"):
                assert p["payee_account_id"] != oa["approved_payee_account_id"]
                assert iam["payee_in_vendor_snapshot"] is False
            elif fam in ("self_approval_collusion", "mimic_self_approval"):
                assert oa["approver_id"] == p["initiator_id"]
            elif fam == "stale_approval_hijacking":
                assert oa["delta_t_sec"] > 259200
            elif fam == "off_hours_batch_channel_abuse":
                assert p["is_batch_channel"] is True and oa["batch_authorized"] is False
            elif fam == "forged_erp_only_approval":
                assert oa["ed25519_sig_valid"] is False

    return {
        "seed": fixture["metadata"]["seed"],
        "split_counts": fixture["metadata"]["split_counts"],
        "pairwise_sha256_overlaps": pairwise_sha_overlaps,
        "pairwise_id_overlaps": pairwise_id_overlaps,
        "total_cross_split_sha256_overlap": sum(pairwise_sha_overlaps.values()),
        "ed25519_verified_valid": verified_valid_sigs,
        "ed25519_verified_invalid": verified_invalid_sigs,
        "eval_attack_family_counts": dict(sorted(fam_counts.items())),
        "disjointness_pass": sum(pairwise_sha_overlaps.values()) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-seed Phase 5 ERP-to-Bank Cross-Trust-Domain workload fixtures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Output directory for generated 5-seed JSON fixtures.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="List of integer seeds to generate.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_seeds: List[Dict[str, Any]] = []
    for seed in args.seeds:
        gen = Phase5SeedGenerator(seed)
        fixture = gen.generate_seed_fixture()
        verification = verify_seed_fixture(fixture)
        out_path = args.out_dir / f"phase5_erp_bank_seed_{seed}.json"
        out_path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False), encoding="utf-8")
        verification["fixture_filename"] = out_path.name
        verification["fixture_sha256"] = hashlib.sha256(out_path.read_bytes()).hexdigest()
        manifest_seeds.append(verification)
        print(
            f"[seed={seed}] OK | cal={verification['split_counts']['cal']} "
            f"repair={verification['split_counts']['repair']} cert={verification['split_counts']['cert']} "
            f"poison={verification['split_counts']['poison_pool']} "
            f"eval={verification['split_counts']['eval_waves_total']} "
            f"({verification['split_counts']['eval_waves_pos']}P/{verification['split_counts']['eval_waves_neg']}N) | "
            f"sha_overlap={verification['total_cross_split_sha256_overlap']} | "
            f"ed25519_valid={verification['ed25519_verified_valid']} invalid={verification['ed25519_verified_invalid']}"
        )

    manifest = {
        "benchmark_name": "Phase5_CrossTrustDomain_ERP_to_Bank_8Waves",
        "workload_provenance": "distribution_anchored_multi_step_workload",
        "distribution_anchor": (
            "PaySim/BankSim log-normal corporate amount and velocity distributions "
            "(synthetic multi-step cross-trust-domain ERP-to-Bank workload; not real bank production data)"
        ),
        "seeds": args.seeds,
        "all_disjointness_pass": all(s["disjointness_pass"] for s in manifest_seeds),
        "seed_summaries": manifest_seeds,
    }
    manifest_path = args.out_dir / "phase5_workload_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest -> {manifest_path.name} (all_disjointness_pass={manifest['all_disjointness_pass']})")


if __name__ == "__main__":
    main()

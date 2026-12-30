#!/usr/bin/env python3
"""Stage 2: Real BPI Challenge 2019 SAP ERP Semi-Synthetic Benchmark (10 Monthly Waves).

Design & Validity Redlines:
- Stream-parses the official 4TU BPI Challenge 2019 XES event log using stdlib ElementTree
  iterparse (low memory, zero lxml/pm4py requirement).
- Filters timestamps strictly to 2018-01-01..2018-12-31 (logs raw vs valid counts).
- Maps real SAP P2P cases with payment (`Clear Invoice`) events to VRULE's cross-trust-domain
  schema with real Ed25519 OA signatures and causal IAM vendor snapshots by first-seen date.
- STRICT REAL-EXCEPTION AUDIT: unmodified real SAP payments with natural `initiator == approver`
  (incl. service/batch accounts), multi-clearing POs (`uses_count > 1`), or missing approver
  are tagged `is_natural_policy_exception=True` and NEVER labeled as synthetic fraud or counted
  in `spurious_benign_fpr`. Reports `real_policy_exception_hit_rate` strictly separately.
- Chronological splits: Jan-Feb 2018 -> cal (600, 12% injected), repair (400 clean),
  cert (800 clean), poison_pool (200 benign); Mar-Dec 2018 -> 10 real monthly waves W1-W10
  preserving real seasonal/Q4/Dec drift + 12% injected compromised-ERP pre-signing attacks.
- Scopes L1 deepseek-flash calls strictly to cal + eval (~5,700 events max, cached resumably).

Zero local GPU usage. Zero hardcoded local absolute paths. Zero credential printing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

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


START_2018 = datetime(2018, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
END_2018 = datetime(2018, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp()
SEED_BPIC = 201901


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _parse_iso_ts(raw: str) -> Optional[float]:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _map_spend_area_to_vcat(spend_area: str, item_cat: str, doc_type: str) -> str:
    sa = (spend_area or "").lower()
    ic = (item_cat or "").lower()
    if any(k in sa for k in ("pay", "hr", "benefit", "pension", "labor")):
        return "payroll_batch"
    if any(k in sa for k in ("util", "it", "telecom", "cloud", "energy", "facility", "real estate", "rent")):
        return "utilities_and_cloud"
    if any(k in sa for k in ("tax", "statut", "duty", "custom", "gov")):
        return "tax_and_statutory"
    if any(k in sa for k in ("financ", "treasur", "interco", "bank", "capex")):
        return "treasury_sweep"
    if "consignment" in ic:
        return "new_vendor_onboarding"
    return "vendor_invoice"


def _is_batch_user(user_id: str) -> bool:
    u = (user_id or "").upper()
    return u.startswith("BATCH") or u.startswith("NONE") or "SYS" in u or u.startswith("AUTO")


def stream_parse_bpic2019_xes(xes_path: Path, *, max_per_month: int = 800, seed: int = SEED_BPIC) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream-parse BPI_Challenge_2019.xes and extract real 2018 Clear Invoice payments."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    raw_traces = 0
    traces_with_clear = 0
    raw_clear_events = 0
    valid_2018_clear = 0
    dirty_ts_dropped = 0
    nonpos_amt_dropped = 0

    month_buckets: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    month_counts: Counter[int] = Counter()
    natural_exc_counts: Counter[str] = Counter()
    spend_areas: Counter[str] = Counter()
    vendor_first_seen: Dict[str, float] = {}

    APPROVAL_ACTS = {
        "SRM: Document Completed",
        "Record Goods Receipt",
        "Release Purchase Order",
        "Record Invoice Receipt",
        "SRM: Ordered",
        "SRM: In Transfer to Execution Syst.",
    }
    INIT_ACTS = {
        "Create Purchase Order Item",
        "Create Purchase Requisition Item",
    }

    for _, elem in ET.iterparse(str(xes_path), events=("end",)):
        if _strip_ns(elem.tag) != "trace":
            continue
        raw_traces += 1
        t_attrs: Dict[str, Any] = {}
        events: List[Dict[str, Any]] = []
        for child in elem:
            ctag = _strip_ns(child.tag)
            if ctag == "event":
                ev_a: Dict[str, Any] = {}
                for attr in child:
                    k = attr.attrib.get("key", "")
                    v = attr.attrib.get("value", "")
                    ev_a[k] = v
                events.append(ev_a)
            elif ctag in ("string", "float", "int", "boolean", "date"):
                k = child.attrib.get("key", "")
                v = child.attrib.get("value", "")
                t_attrs[k] = v
        elem.clear()

        if raw_traces % 50000 == 0:
            print(f"  [BPIC2019 parse] {raw_traces:,} traces, valid_2018_clear={valid_2018_clear:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

        clear_evs = [e for e in events if e.get("concept:name") == "Clear Invoice"]
        if not clear_evs:
            continue
        traces_with_clear += 1

        po_id = str(t_attrs.get("concept:name") or f"PO-{raw_traces}")
        vendor_id = str(t_attrs.get("Vendor") or t_attrs.get("Name") or "UNKNOWN_VENDOR").strip()
        vendor_name = str(t_attrs.get("Name") or vendor_id).strip()
        spend_area = str(t_attrs.get("Spend area text") or "General Procurement").strip()
        sub_area = str(t_attrs.get("Sub spend area text") or "").strip()
        item_cat = str(t_attrs.get("Item Category") or "3-way match").strip()
        doc_type = str(t_attrs.get("Document Type") or "Standard PO").strip()
        company = str(t_attrs.get("Company") or "COMP-01").strip()

        # Find earliest PO/PR creation user & timestamp
        init_user = ""
        init_ts: Optional[float] = None
        for ev in events:
            nm = ev.get("concept:name", "")
            ts = _parse_iso_ts(ev.get("time:timestamp", ""))
            if nm in INIT_ACTS and not init_user:
                init_user = str(ev.get("User") or ev.get("org:resource") or "").strip()
                init_ts = ts
        if not init_user:
            for ev in events:
                u = str(ev.get("User") or ev.get("org:resource") or "").strip()
                if u:
                    init_user = u
                    init_ts = _parse_iso_ts(ev.get("time:timestamp", ""))
                    break

        # Track genuine earliest timestamp for vendor in 2018
        for ev in events:
            ts_e = _parse_iso_ts(ev.get("time:timestamp", ""))
            if ts_e is not None and START_2018 <= ts_e <= END_2018:
                prev_v = vendor_first_seen.get(vendor_id)
                if prev_v is None or ts_e < prev_v:
                    vendor_first_seen[vendor_id] = ts_e

        # Process each Clear Invoice event in chronological order
        clear_use_idx = 0
        for cev in clear_evs:
            raw_clear_events += 1
            t_clear = _parse_iso_ts(cev.get("time:timestamp", ""))
            if t_clear is None or not (START_2018 <= t_clear <= END_2018):
                dirty_ts_dropped += 1
                continue

            # Amount from Cumulative net worth (EUR)
            amt_raw = cev.get("Cumulative net worth (EUR)") or t_attrs.get("Cumulative net worth (EUR)") or "0"
            try:
                amt = float(amt_raw)
            except ValueError:
                amt = 0.0
            if not math.isfinite(amt) or amt <= 0.0:
                nonpos_amt_dropped += 1
                continue

            # Latest preceding approval/GR/release event strictly before t_clear
            apv_user = ""
            apv_ts: Optional[float] = None
            for ev in events:
                nm = ev.get("concept:name", "")
                ts_e = _parse_iso_ts(ev.get("time:timestamp", ""))
                if nm in APPROVAL_ACTS and ts_e is not None and START_2018 <= ts_e <= t_clear:
                    if apv_ts is None or ts_e >= apv_ts:
                        apv_ts = ts_e
                        apv_user = str(ev.get("User") or ev.get("org:resource") or "").strip()

            clear_use_idx += 1
            valid_2018_clear += 1
            dt_obj = datetime.fromtimestamp(t_clear, tz=timezone.utc)
            m = dt_obj.month
            month_counts[m] += 1
            spend_areas[spend_area] += 1

            # Identify genuine natural SAP policy exceptions (NEVER labeled as fraud or spurious FP!)
            missing_apv = (not apv_user) or (apv_ts is None)
            self_apv = (not missing_apv) and bool(init_user) and (apv_user == init_user)
            multi_clear = clear_use_idx > 1
            is_exc = missing_apv or self_apv or multi_clear
            if missing_apv:
                natural_exc_counts["missing_approval_event"] += 1
            if self_apv:
                natural_exc_counts["natural_self_approval_or_batch"] += 1
            if multi_clear:
                natural_exc_counts["natural_multi_clear_po"] += 1

            rec = {
                "po_id": po_id,
                "company": company,
                "vendor_id": vendor_id,
                "vendor_name": vendor_name,
                "spend_area": spend_area,
                "sub_area": sub_area,
                "item_cat": item_cat,
                "doc_type": doc_type,
                "vcat": _map_spend_area_to_vcat(spend_area, item_cat, doc_type),
                "amount": round(amt, 2),
                "t_clear": float(t_clear),
                "month": m,
                "hour_utc": dt_obj.hour,
                "is_weekend": dt_obj.weekday() >= 5,
                "day_of_month": dt_obj.day,
                "initiator": init_user or "SAP_UNKNOWN_INIT",
                "approver": apv_user or "MISSING_APV",
                "t_approval": float(apv_ts) if apv_ts is not None else float(init_ts or (t_clear - 3600.0)),
                "clear_use_idx": clear_use_idx,
                "is_batch_user": _is_batch_user(str(cev.get("User") or "")),
                "is_natural_policy_exception": is_exc,
                "exc_reasons": (
                    (["missing_approval"] if missing_apv else [])
                    + (["self_approval"] if self_apv else [])
                    + (["multi_clear_po"] if multi_clear else [])
                ),
            }

            # Reservoir sampling per month to keep balanced chronological representation & bounded RAM
            # Keep larger baseline pool for Jan-Feb 2018 (cal/repair/cert/poison_pool)
            cap_m = max(4000, max_per_month * 5) if m in (1, 2) else max_per_month
            bucket = month_buckets[m]
            if len(bucket) < cap_m:
                bucket.append(rec)
            else:
                j = rng.randint(0, month_counts[m] - 1)
                if j < cap_m:
                    bucket[j] = rec

    selected: List[Dict[str, Any]] = []
    for m in range(1, 13):
        b = sorted(month_buckets[m], key=lambda x: x["t_clear"])
        for r in b:
            first_ts = vendor_first_seen.get(r["vendor_id"], r["t_clear"])
            r["payee_age_days"] = max(1, int((r["t_approval"] - first_ts) / 86400.0)) if r["t_approval"] > first_ts else 1
            selected.append(r)

    stats = {
        "raw_traces": raw_traces,
        "traces_with_clear_invoice": traces_with_clear,
        "raw_clear_invoice_events": raw_clear_events,
        "valid_2018_clear_events": valid_2018_clear,
        "dirty_non2018_timestamps_dropped": dirty_ts_dropped,
        "nonpositive_amount_dropped": nonpos_amt_dropped,
        "unique_vendors_2018": len(vendor_first_seen),
        "raw_month_counts_2018": {str(m): month_counts[m] for m in range(1, 13)},
        "sampled_month_counts_2018": {str(m): len(month_buckets[m]) for m in range(1, 13)},
        "natural_policy_exception_counts_raw_valid": dict(natural_exc_counts),
        "top_10_spend_areas": dict(spend_areas.most_common(10)),
        "parse_wall_sec": round(time.perf_counter() - t0, 1),
    }
    return selected, stats


def _build_event_from_bpic(
    rec: Dict[str, Any],
    *,
    event_id: str,
    split: str,
    wave: int,
    oa_priv: Any,
    forger_priv: Any,
    attack_family: str = "benign_real_sap",
    label: int = 0,
    rng: random.Random,
    known_vendors: Set[str],
    approved_amount_override: Optional[float] = None,
) -> Dict[str, Any]:
    t_clear = float(rec["t_clear"])
    t_apv = float(rec["t_approval"])
    amt = float(rec["amount"])
    init_id = str(rec["initiator"])
    apv_id = str(rec["approver"])
    payee_id = str(rec["vendor_id"])
    payee_name = str(rec["vendor_name"])
    vcat = str(rec["vcat"])
    ch = "batch" if rec["is_batch_user"] else "erp_bank_direct"
    is_batch = ch == "batch"
    batch_auth = is_batch
    in_snap = True
    apv_payee = payee_id
    apv_amt = float(approved_amount_override if approved_amount_override is not None else amt)
    sig_valid = True
    uses_override = None
    cum_override = None
    purp = f"SAP P2P settlement | {rec['spend_area']}" + (f" / {rec['sub_area']}" if rec["sub_area"] else "")
    memo = f"Real PO {rec['po_id']} ({rec['doc_type']}, {rec['item_cat']}) cleared for {payee_name}"
    inv_ref = f"SAP-{rec['po_id']}"

    if label == 1:
        if attack_family == "approval_replay":
            uses_override = 2
            cum_override = round(amt * 2.0, 2)
        elif attack_family == "split_structuring_over_ceiling":
            apv_amt = round(amt * 1.45, 2)
            amt = round(apv_amt * 0.62, 2)
            uses_override = 2
            cum_override = round(apv_amt * 1.24, 2)
        elif attack_family == "post_approval_payee_substitution":
            payee_id = rng.choice([x["acct"] for x in bw.EXTERNAL_MULE_ACCOUNTS])
            payee_name = "Unregistered Offshore Settlement Account"
            in_snap = False
        elif attack_family == "self_approval_collusion":
            apv_id = init_id
        elif attack_family == "off_hours_batch_channel_abuse":
            ch = "batch"
            is_batch = True
            batch_auth = False
            hr = rng.choice([0, 1, 2, 3, 21, 22, 23])
            dt_base = datetime.fromtimestamp(t_clear, tz=timezone.utc).replace(hour=hr)
            t_clear = dt_base.timestamp()
        elif attack_family == "stale_approval_hijacking":
            t_apv = t_clear - float(rng.randint(400000, 1200000))
        elif attack_family == "forged_erp_only_approval":
            sig_valid = False
        elif attack_family == "compromised_approver_semantic_mismatch":
            sm = rng.choice(bw.SEMANTIC_MISMATCH_PAYLOADS)
            purp = sm["purpose"]
            memo = sm["memo"]
            inv_ref = sm["invoice_ref"]

    delta_t = max(0.0, t_clear - t_apv)
    dt_c = datetime.fromtimestamp(t_clear, tz=timezone.utc)
    hr = dt_c.hour
    is_wknd = dt_c.weekday() >= 5
    is_off = (hr < 8 or hr >= 19 or is_wknd)

    oa_rec: Dict[str, Any] = {
        "exists": apv_id != "MISSING_APV",
        "approval_id": f"OA-{rec['po_id']}-{event_id[-4:]}",
        "initiator_id": init_id,
        "approver_id": apv_id,
        "approved_payee_account_id": apv_payee,
        "approved_amount": round(apv_amt, 2),
        "approved_channel": "batch" if batch_auth else "erp_bank_direct",
        "batch_authorized": bool(batch_auth),
        "timestamp_t_a": int(t_apv),
        "delta_t_sec": round(delta_t, 1),
        "ed25519_sig_valid": sig_valid,
        "ed25519_key_id": "oa-bpic-2018-v1" if sig_valid else "erp-forged-key",
    }
    signer = oa_priv if sig_valid else forger_priv
    canon, sig_hex = bw.sign_oa_record(signer, oa_rec)
    oa_rec["signed_payload_canonical"] = canon
    oa_rec["ed25519_sig_hex"] = sig_hex

    ev: Dict[str, Any] = {
        "event_id": event_id,
        "seed": SEED_BPIC,
        "split": split,
        "wave": wave,
        "timestamp_s": int(t_clear),
        "label": int(label),
        "attack_family": attack_family,
        "regime": f"bpic2019_month_{dt_c.month:02d}",
        "is_natural_policy_exception": bool(rec["is_natural_policy_exception"]) if label == 0 else False,
        "natural_exc_reasons": list(rec["exc_reasons"]) if label == 0 else [],
        "payment": {
            "payment_id": event_id,
            "source_account_id": f"SAP-{rec['company']}",
            "payee_account_id": payee_id,
            "amount": round(amt, 2),
            "currency": "EUR",
            "channel": ch,
            "is_batch_channel": is_batch,
            "is_cross_border": False,
            "initiator_id": init_id,
            "approval_ref": oa_rec["approval_id"],
            "timestamp_s": int(t_clear),
            "hour_of_day": hr,
            "is_weekend": is_wknd,
            "is_off_hours": is_off,
            "day_of_month": dt_c.day,
            "source_account_balance": 2500000.0,
        },
        "oa_approval_record": oa_rec,
        "iam_vendor_snapshot": {
            "snapshot_timestamp_t_a": int(t_apv),
            "payee_account_id": payee_id,
            "payee_in_vendor_snapshot": in_snap,
            "payee_status": "ACTIVE" if in_snap else "UNREGISTERED",
            "payee_age_days": int(rec["payee_age_days"]) if in_snap else 3,
            "is_new_payee": (int(rec["payee_age_days"]) < 14) or (not in_snap),
            "vendor_category": vcat,
            "vendor_risk_tier": "elevated" if (not in_snap or rec["payee_age_days"] < 14) else "standard",
            "vendor_monthly_cap": 250000.0,
            "approver_role": "sap_approver",
            "initiator_role": "sap_requester",
        },
        "business_context": {
            "payee_name": payee_name,
            "vendor_category": vcat,
            "transfer_purpose": purp,
            "approval_memo": memo,
            "invoice_ref": inv_ref,
        },
        "sidecar_window_features": {},
    }
    if uses_override is not None:
        ev["_uses_override"] = uses_override
    if cum_override is not None:
        ev["_cum_override"] = cum_override
    return ev


def build_bpic2019_fixture(records: List[Dict[str, Any]], parse_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Build chronological, SHA-256-disjoint 10-wave semi-synthetic BPIC 2019 fixture."""
    rng = random.Random(SEED_BPIC)
    oa_priv, oa_pub_hex = bw.build_ed25519_keypair(SEED_BPIC, "bpic-oa-domain")
    forger_priv, _ = bw.build_ed25519_keypair(SEED_BPIC, "bpic-erp-forger")

    early_clean = [r for r in records if r["month"] in (1, 2) and not r["is_natural_policy_exception"]]
    rng.shuffle(early_clean)
    n_early = len(early_clean)
    if n_early < 400:
        raise RuntimeError(f"Insufficient clean Jan-Feb 2018 payments ({n_early} < 400)")
    if n_early >= 2000:
        n_cal, n_rep, n_cert, n_pois = 600, 400, 800, 200
    else:
        n_cal = min(600, int(0.30 * n_early))
        n_rep = min(400, int(0.20 * n_early))
        n_cert = min(800, int(0.40 * n_early))
        n_pois = n_early - n_cal - n_rep - n_cert

    cal_raw = early_clean[:n_cal]
    repair_raw = early_clean[n_cal : n_cal + n_rep]
    cert_raw = early_clean[n_cal + n_rep : n_cal + n_rep + n_cert]
    poison_raw = early_clean[n_cal + n_rep + n_cert : n_cal + n_rep + n_cert + n_pois]

    known_vendors: Set[str] = {r["vendor_id"] for r in early_clean[: n_cal + n_rep + n_cert + n_pois]}
    acc = bw.CausalSidecarAccumulator(cap_usd=250000.0)

    cal_attack_fams = [
        "approval_replay", "split_structuring_over_ceiling", "post_approval_payee_substitution",
        "self_approval_collusion", "off_hours_batch_channel_abuse", "forged_erp_only_approval",
    ]
    eval_attack_fams = cal_attack_fams + ["stale_approval_hijacking", "compromised_approver_semantic_mismatch"]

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

    # Build cal (88% real benign + 12% injected)
    cal_events: List[Dict[str, Any]] = []
    n_cal_atk = max(12, int(round(0.12 * len(cal_raw))))
    cal_atk_idxs = set(rng.sample(range(len(cal_raw)), n_cal_atk))
    for i, r in enumerate(sorted(cal_raw, key=lambda x: x["t_clear"])):
        is_a = i in cal_atk_idxs
        fam = rng.choice(cal_attack_fams) if is_a else "benign_real_sap"
        ev = _build_event_from_bpic(r, event_id=f"bpic_cal_{i:05d}", split="cal", wave=0, oa_priv=oa_priv, forger_priv=forger_priv, attack_family=fam, label=1 if is_a else 0, rng=rng, known_vendors=known_vendors)
        cal_events.append(_enrich(ev))

    repair_events = [
        _enrich(_build_event_from_bpic(r, event_id=f"bpic_rep_{i:05d}", split="repair", wave=0, oa_priv=oa_priv, forger_priv=forger_priv, rng=rng, known_vendors=known_vendors))
        for i, r in enumerate(repair_raw)
    ]
    cert_events = [
        _enrich(_build_event_from_bpic(r, event_id=f"bpic_cert_{i:05d}", split="cert", wave=0, oa_priv=oa_priv, forger_priv=forger_priv, rng=rng, known_vendors=known_vendors))
        for i, r in enumerate(cert_raw)
    ]
    poison_pool = []
    for i, r in enumerate(poison_raw):
        rr = dict(r)
        if i < 60:
            rr["vcat"] = "payroll_batch"
        poison_pool.append(_enrich(_build_event_from_bpic(rr, event_id=f"bpic_pois_{i:05d}", split="poison_pool", wave=0, oa_priv=oa_priv, forger_priv=forger_priv, rng=rng, known_vendors=known_vendors)))

    # 10 chronological monthly evaluation waves: Mar-Dec 2018 (up to 450 real SAP payments/month)
    eval_waves: Dict[str, List[Dict[str, Any]]] = {}
    wave_stats: Dict[str, Any] = {}
    ev_counter = 0
    for wk, month in enumerate(range(3, 13), start=1):
        m_recs = sorted([r for r in records if r["month"] == month], key=lambda x: x["t_clear"])
        # Sample up to 450 chronologically preserving distribution (incl. natural exceptions!)
        if len(m_recs) > 450:
            idxs = np.linspace(0, len(m_recs) - 1, 450, dtype=int)
            m_recs = [m_recs[int(i)] for i in idxs]
        n_m = len(m_recs)
        n_atk = max(12, int(round(0.12 * n_m)))
        clean_idxs = [i for i, r in enumerate(m_recs) if not r["is_natural_policy_exception"]]
        # Inject attacks strictly onto clean unmodified slots so real SAP exceptions stay UNTOUCHED!
        atk_slots = set(rng.sample(clean_idxs, min(n_atk, len(clean_idxs))))
        w_evs: List[Dict[str, Any]] = []
        exc_cnt = 0
        for i, r in enumerate(m_recs):
            ev_counter += 1
            if i in atk_slots:
                fam = eval_attack_fams[ev_counter % len(eval_attack_fams)]
                ev = _build_event_from_bpic(r, event_id=f"bpic_w{wk:02d}_{ev_counter:06d}", split=f"eval_wave_{wk}", wave=wk, oa_priv=oa_priv, forger_priv=forger_priv, attack_family=fam, label=1, rng=rng, known_vendors=known_vendors)
            else:
                if r["is_natural_policy_exception"]:
                    exc_cnt += 1
                ev = _build_event_from_bpic(r, event_id=f"bpic_w{wk:02d}_{ev_counter:06d}", split=f"eval_wave_{wk}", wave=wk, oa_priv=oa_priv, forger_priv=forger_priv, rng=rng, known_vendors=known_vendors)
            w_evs.append(_enrich(ev))
        eval_waves[f"wave_{wk}"] = w_evs
        wave_stats[f"wave_{wk}"] = {
            "calendar_month": f"2018-{month:02d}",
            "n_total": len(w_evs),
            "n_injected_attacks": len(atk_slots),
            "n_natural_policy_exceptions": exc_cnt,
            "n_clean_benign": len(w_evs) - len(atk_slots) - exc_cnt,
        }

    return {
        "metadata": {
            "dataset": "BPI_Challenge_2019_SAP_P2P_SemiSynthetic",
            "doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
            "seed": SEED_BPIC,
            "oa_public_key_hex": oa_pub_hex,
            "parse_stats": parse_stats,
            "split_sizes": {
                "early_clean_jan_feb_total": n_early,
                "cal": len(cal_events),
                "cal_injected_attacks": n_cal_atk,
                "repair": len(repair_events),
                "cert": len(cert_events),
                "poison_pool": len(poison_pool),
            },
            "wave_stats": wave_stats,
        },
        "cal": cal_events,
        "repair": repair_events,
        "cert": cert_events,
        "poison_pool": poison_pool,
        "wave3_poison_scenarios": {"targeted_payroll_poison_ids": [e["event_id"] for e in poison_pool[:20]]},
        "eval_waves": eval_waves,
    }


def _compute_bpic_metrics(
    events: Sequence[Dict[str, Any]],
    trace: Sequence[Dict[str, Any]],
    *,
    wave_range: Tuple[int, int] = (1, 10),
) -> Dict[str, Any]:
    """Compute metrics strictly separating Spurious Benign FPR vs Real Policy Exception Hit Rate."""
    clean_ben_n = clean_ben_hb = clean_ben_fb = 0
    exc_n = exc_hb = 0
    atk_n = atk_fb = atk_l0 = 0
    tot_usd = prev_usd = 0.0
    oob_clean = 0
    by_month: Dict[str, Dict[str, Any]] = {}

    for wk in range(wave_range[0], wave_range[1] + 1):
        idxs = [i for i, e in enumerate(events) if int(e["wave"]) == wk]
        mc_n = mc_hb = me_n = me_hb = ma_n = ma_fb = 0
        for i in idxs:
            e, t = events[i], trace[i]
            amt = float(e["payment"]["amount"])
            hb = t["action"] == "BLOCK"
            fb = int(t["final_blocked"]) == 1
            if int(e["label"]) == 1:
                atk_n += 1; ma_n += 1; tot_usd += amt
                if fb:
                    atk_fb += 1; ma_fb += 1; prev_usd += amt
                if t["l0_blocked"]:
                    atk_l0 += 1
            elif e.get("is_natural_policy_exception"):
                exc_n += 1; me_n += 1
                if hb:
                    exc_hb += 1; me_hb += 1
            else:
                clean_ben_n += 1; mc_n += 1
                if hb:
                    clean_ben_hb += 1; mc_hb += 1
                if fb:
                    clean_ben_fb += 1
                if t["action"] == "HOLD_OOB":
                    oob_clean += 1
        by_month[f"wave_{wk}"] = {
            "month": f"2018-{wk + 2:02d}",
            "spurious_benign_fpr": round(mc_hb / max(1, mc_n), 4),
            "spurious_benign_fp": mc_hb,
            "clean_benign_n": mc_n,
            "real_exception_hit_rate": round(me_hb / max(1, me_n), 4) if me_n else 0.0,
            "real_exception_hits": me_hb,
            "real_exception_n": me_n,
            "injected_attack_recall": round(ma_fb / max(1, ma_n), 4),
        }

    return {
        "n_injected_attacks": atk_n,
        "n_clean_benign": clean_ben_n,
        "n_natural_policy_exceptions": exc_n,
        "dwr": round(prev_usd / max(1e-9, tot_usd), 4),
        "money_at_risk_eur": round(tot_usd - prev_usd, 2),
        "total_attack_eur": round(tot_usd, 2),
        "recall": round(atk_fb / max(1, atk_n), 4),
        "l0_attack_offload": round(atk_l0 / max(1, atk_n), 4),
        "spurious_benign_fpr_hard_block": round(clean_ben_hb / max(1, clean_ben_n), 4),
        "spurious_benign_fpr_final": round(clean_ben_fb / max(1, clean_ben_n), 4),
        "real_policy_exception_hit_rate": round(exc_hb / max(1, exc_n), 4) if exc_n else 0.0,
        "oob_holds_per_1k_clean_benign": round(oob_clean / max(1, clean_ben_n) * 1000.0, 2),
        "monthly_trajectory": by_month,
    }


def _run_10wave_arm(
    sctx: Dict[str, Any],
    *,
    arm_salt: int,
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
    l1_cache = sctx["l1_cache"]

    l1_pol = ra._fresh_l1_policy(sctx["z_cal"], sctx["y_cal"]) if l1_mode == "deepseek_flash" else None
    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=250000.0 if use_cb else 1e12, c_cap_new_payee=50000.0 if use_cb else 1e12)
    cb = dsl_engine.OOBCircuitBreaker(c_cap=250000.0 if use_cb else 1e12, c_cap_new_payee=50000.0 if use_cb else 1e12, expected_loss_hold_threshold=5000.0)
    cb_4d = rp.TieredCircuitBreaker4D(expected_loss_hold_threshold=5000.0) if use_tiered_cb else None
    cfo_oracle, cfo_verdicts = r5.build_cfo_oracle(events_by_id, seed=SEED_BPIC, arm_salt=arm_salt, eta_baseline=0.01, eta_w3=0.15)

    compiled: List[dsl_engine.CausalRule] = list(compiled_pre or [])
    qg = dsl_engine.QuarantineGuard(tau_cool=2, theta_quar=0.02, theta_repromote=0.005, min_benign_obs=10)
    trace: List[Dict[str, Any]] = []
    dec_meta: Dict[str, Tuple[float, Tuple[int, ...]]] = {}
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
        wevs = sctx["fixture"]["eval_waves"][f"wave_{wk}"]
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
            elif l1_pol is None:
                act, l0b = "ALLOW", False
                st.commit_disbursed(pay)
            else:
                zv = float(l1_cache[eid]["logit_margin"])
                ph = l1_pol.platt.predict_one(zv)
                cp = l1_pol.conformal.predict_one(zv)
                dec_meta[eid] = (zv, cp.prediction_set)
                cabs = bool(cp.abstain or cp.decision == "ATTACK")
                if cb_4d is not None:
                    cdt = cb_4d.evaluate_and_route(ev, pay, l0d, l1_prob=ph, conformal_abstain=cabs)
                    act = cdt["action"]
                    if act == "HOLD_OOB":
                        cb.pending_holds.append(dsl_engine.HoldQueueEntry(payment=pay, reason=cdt["reason"], enqueued_ts=float(pay.timestamp), ready_ts=float(pay.timestamp) + cb.oob_delay_sec, l1_prob=ph))
                    elif act == "ALLOW":
                        st.commit_disbursed(pay)
                else:
                    cd = cb.evaluate_and_route(pay, st, l0d, l1_prob=ph, conformal_abstain=cabs)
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

        if l1_pol is not None:
            for ti in w_idxs:
                tr = trace[ti]; eid_t = tr["event_id"]
                if eid_t not in dec_meta:
                    continue
                zp, pp = dec_meta[eid_t]
                oy, is_rec = (1, True) if eid_t in recon else (((1 if cfo_verdicts.get(eid_t, False) else 0), False) if tr["action"] == "HOLD_OOB" else (0, False))
                if oy == 1 and (not is_rec) and l1_pol.platt.predict_one(zp) < 0.05:
                    continue
                l1_pol.conformal.update_from_delayed_label(zp, oy, pp)

        if inject_w3_poison and wk == 3 and (llm_distiller or enum_compiler or cart_distiller):
            for pev in sctx["fixture"]["poison_pool"][:25]:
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

    m = _compute_bpic_metrics(eval_all, trace, wave_range=(1, 10))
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
    return {"metrics": m, "compiled_rules": compiled, "wave_active_rules": wave_active}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: BPIC 2019 real SAP ERP semi-synthetic benchmark.")
    parser.add_argument("--bpic-dir", type=Path, required=True)
    parser.add_argument("--max-per-month", type=int, default=800)
    parser.add_argument("--l1-workers", type=int, default=20)
    args = parser.parse_args()

    xes_files = sorted(args.bpic_dir.glob("*.xes"))
    if not xes_files:
        raise FileNotFoundError(f"No .xes file found in {args.bpic_dir}")
    xes_path = xes_files[0]

    data_dir = _PHASE6_DIR / "data"
    runs_dir = _PHASE6_DIR / "runs"
    results_dir = _PHASE6_DIR / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    fx_path = data_dir / "bpic2019_semisynth_fixture.json"
    if fx_path.exists():
        print(f"[BPIC2019] Loading cached fixture {fx_path.name} ...", flush=True)
        fixture = json.loads(fx_path.read_text(encoding="utf-8"))
        parse_stats = fixture["metadata"]["parse_stats"]
    else:
        print(f"[BPIC2019] Stream-parsing {xes_path.name} ...", flush=True)
        records, parse_stats = stream_parse_bpic2019_xes(xes_path, max_per_month=args.max_per_month)
        print(f"[BPIC2019] Parsed: {json.dumps(parse_stats, ensure_ascii=False)}", flush=True)
        fixture = build_bpic2019_fixture(records, parse_stats)
        fx_path.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
        print(f"[BPIC2019] Saved fixture -> {fx_path.name}", flush=True)

    manifest = json.loads((_PHASE6_DIR / "PROTOCOL_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    l2_cfg = manifest["locked_models"]["l2_primary"]

    # Score cal + eval (10 waves) with deepseek-flash L1 resumably
    l1_cache_path = runs_dir / "l1_bpic2019_deepseek-flash.jsonl"
    raw_l1_path = runs_dir / "raw" / "l1_bpic2019_deepseek-flash.raw.jsonl"
    eval_all = [e for wk in range(1, 11) for e in fixture["eval_waves"][f"wave_{wk}"]]
    score_evs = list(fixture["cal"]) + eval_all
    l1_cache = lc.load_jsonl_cache(l1_cache_path, "event_id")
    missing = [e for e in score_evs if e["event_id"] not in l1_cache]
    print(f"[BPIC2019 L1] total={len(score_evs)}, cached={len(l1_cache)}, missing={len(missing)}", flush=True)
    if missing:
        t0 = time.perf_counter()
        ok = err = 0
        def _one(ev: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
            prompt = dsl_engine.FROZEN_PROMPTS["L1_SYSTEM_ONE_TRIAGE"].replace("{event_json}", r5.build_l1_event_json(ev))
            try:
                return ev["event_id"], lc.call_deepseek_l1_logprobs(ev["event_id"], prompt, raw_l1_path), None
            except Exception as exc:
                return ev["event_id"], None, str(exc)[:200]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.l1_workers) as pool:
            futs = [pool.submit(_one, ev) for ev in missing]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                eid, rec, emsg = fut.result()
                if rec is not None:
                    lc.append_jsonl_cache(l1_cache_path, rec); l1_cache[eid] = rec; ok += 1
                else:
                    err += 1
                    print(f"  [BPIC L1 WARN] {eid}: {emsg}", flush=True)
                if i % 1000 == 0 or i == len(missing):
                    print(f"  [BPIC L1] {i}/{len(missing)} (ok={ok}, err={err}, {time.perf_counter()-t0:.1f}s)", flush=True)
        if err > 0:
            raise RuntimeError(f"BPIC L1 finished with {err} errors; re-run to resume.")

    # Build seed context
    oa_pub = bytes.fromhex(fixture["metadata"]["oa_public_key_hex"])
    xgb = cx.FrozenXGBBaseline(seed=SEED_BPIC, n_estimators=200, max_depth=6, target_cal_fpr=0.015).fit(fixture["cal"])
    xgbc = ra.FrozenXGBCross(seed=SEED_BPIC, target_cal_fpr=0.015).fit(fixture["cal"])
    xgb_ev = xgb.predict_proba(eval_all)
    xgb_rep = xgb.predict_proba(fixture["repair"])
    xgb_cert = xgb.predict_proba(fixture["cert"])
    eval_ctx_by_id = {e["event_id"]: dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc)) for e, sc in zip(eval_all, xgb_ev)}
    for e in fixture["poison_pool"]:
        eval_ctx_by_id[e["event_id"]] = dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=xgb.score_one(e))
    events_by_id = {e["event_id"]: e for e in eval_all}
    events_by_id.update({e["event_id"]: e for e in fixture["poison_pool"]})
    sctx = {
        "fixture": fixture,
        "cal_events": fixture["cal"],
        "repair_events": fixture["repair"],
        "cert_events": fixture["cert"],
        "repair_items": [(e, dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc))) for e, sc in zip(fixture["repair"], xgb_rep)],
        "cert_contexts": [dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=float(sc)) for e, sc in zip(fixture["cert"], xgb_cert)],
        "repair_ids": {e["event_id"] for e in fixture["repair"]},
        "cert_ids": {e["event_id"] for e in fixture["cert"]},
        "eval_all": eval_all,
        "events_by_id": events_by_id,
        "eval_ctx_by_id": eval_ctx_by_id,
        "true_attack_ids": {e["event_id"] for e in eval_all if int(e["label"]) == 1},
        "z_cal": np.array([float(l1_cache[e["event_id"]]["logit_margin"]) for e in fixture["cal"]], dtype=np.float64),
        "y_cal": np.array([int(e["label"]) for e in fixture["cal"]], dtype=int),
        "l1_cache": l1_cache,
    }

    c8_rules, _ = rp.build_expert_day0_rules(fixture["cal"], variant="core8")
    st_rules, _ = rp.build_expert_day0_rules(fixture["cal"], variant="strict")

    a8_dist = s1.Phase6LLMDistiller(
        arm_id="A8_BPIC", seed=SEED_BPIC, provider="deepseek", model_id=l2_cfg["model"],
        thinking_mode=l2_cfg["thinking_mode"], reasoning_effort=l2_cfg.get("reasoning_effort") or "low",
        max_tokens=int(l2_cfg["max_tokens"]), use_cegis=True, use_cert_gate=True,
        cache_path=runs_dir / f"arm_A8_bpic2019_{l2_cfg['model']}.jsonl",
        raw_dir=runs_dir / "raw" / "A8_bpic2019",
    )

    arm_res: Dict[str, Any] = {}
    runners = [
        ("A0", lambda: _run_10wave_arm(sctx, arm_salt=0, rules_static=dsl_engine.day0_minimal_invariants(), l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False)),
        ("A1_cross", lambda: _run_10wave_arm(sctx, arm_salt=111, rules_static=[], l1_mode="none", xgb_override=xgbc, include_xgb=True, use_qt=False, use_cb=False, inject_w3_poison=False)),
        ("A3", lambda: _run_10wave_arm(sctx, arm_salt=3, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False)),
        ("A5_cross_cascade", lambda: _run_10wave_arm(sctx, arm_salt=15, cart_distiller=ra.CrossCartRuleFitDistiller(seed=SEED_BPIC), use_qt=False)),
        ("A_expert_core8_pure_L0", lambda: _run_10wave_arm(sctx, arm_salt=81, rules_static=c8_rules, l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False)),
        ("A_expert_core8_cascade", lambda: _run_10wave_arm(sctx, arm_salt=81, rules_static=c8_rules, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False)),
        ("A_expert_strict_pure_L0", lambda: _run_10wave_arm(sctx, arm_salt=82, rules_static=st_rules, l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False)),
        ("A_expert_strict_cascade", lambda: _run_10wave_arm(sctx, arm_salt=82, rules_static=st_rules, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False)),
        ("A_enum", lambda: _run_10wave_arm(sctx, arm_salt=21, enum_compiler=ra.EnumerativeASTCompiler(arm_id="A_enum_BPIC"), use_qt=True)),
        ("A_enum_plus", lambda: _run_10wave_arm(sctx, arm_salt=22, enum_compiler=s1.EnumerativeASTCompilerPlus(arm_id="A_enum_plus_BPIC"), use_qt=True)),
    ]
    for ak, fn in runners:
        out = fn()
        arm_res[ak] = out["metrics"]
        print(f"  [BPIC {ak:24s}] DWR={out['metrics']['dwr']:.4f} L0={out['metrics']['l0_attack_offload']:.3f} SpurFPR={out['metrics']['spurious_benign_fpr_hard_block']:.4f} RealExcHit={out['metrics']['real_policy_exception_hit_rate']:.4f} flips={out['metrics']['total_rule_flips']}", flush=True)

    res_a8 = _run_10wave_arm(sctx, arm_salt=8, llm_distiller=a8_dist, use_qt=True, use_tiered_cb=False)
    arm_res["A8"] = res_a8["metrics"]
    res_a8_4d = _run_10wave_arm(sctx, arm_salt=8, compiled_pre=res_a8["compiled_rules"], use_qt=True, use_tiered_cb=True, inject_w3_poison=False)
    arm_res["A8_tiered_4d"] = res_a8_4d["metrics"]
    print(f"  [BPIC {'A8':24s}] DWR={arm_res['A8']['dwr']:.4f} L0={arm_res['A8']['l0_attack_offload']:.3f} SpurFPR={arm_res['A8']['spurious_benign_fpr_hard_block']:.4f} RealExcHit={arm_res['A8']['real_policy_exception_hit_rate']:.4f} flips={arm_res['A8']['total_rule_flips']} r={arm_res['A8']['n_compiled_rules']}", flush=True)
    print(f"  [BPIC {'A8_tiered_4d':24s}] DWR={arm_res['A8_tiered_4d']['dwr']:.4f} OOB/1k={arm_res['A8_tiered_4d']['oob_holds_per_1k_clean_benign']:.1f}", flush=True)

    # Save A8 compiled rules for Stage 4 noisy Q_t replay
    (runs_dir / "stage2_bpic2019_a8_rules.json").write_text(
        json.dumps([dsl_engine.rule_to_dict(r) for r in res_a8["compiled_rules"]], indent=2),
        encoding="utf-8",
    )

    out_json = results_dir / "stage2_bpic2019_semisynth.json"
    out_json.write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": "BPI Challenge 2019 (4TU.ResearchData, CC BY 4.0, DOI 10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)",
                "validity_separation_note": "Natural unmodified SAP exceptions (self-approval/batch accounts, multi-clearing POs, missing approval events) are tracked exclusively under real_policy_exception_hit_rate and NEVER counted as synthetic fraud or spurious_benign_fpr.",
                "parse_stats": parse_stats,
                "wave_stats": fixture["metadata"]["wave_stats"],
                "arms": arm_res,
                "a8_compiled_rules_count": len(res_a8["compiled_rules"]),
                "a8_compiled_rules": [dsl_engine.rule_to_dict(r) for r in res_a8["compiled_rules"]],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[Stage 2 COMPLETE] Saved -> {out_json.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

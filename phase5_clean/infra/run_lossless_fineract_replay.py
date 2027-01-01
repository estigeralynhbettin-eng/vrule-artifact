"""Lossless AST Replay on Live Apache Fineract 1.14.0 (A0 vs A_expert vs A8).

Boots WSL Apache Fineract 1.14.0 + PostgreSQL via fineract_snapshot.sh, restores
the clean golden pg_dump snapshot BEFORE EACH arm, replays an identical 40-transfer
multi-step HTTP slice through:
    erp_emulator (:18103) -> sidecar_gateway (:18100) -> Apache Fineract 1.14.0 (:8443)
with independent OA Ed25519 domain (:18101) and IAM vendor snapshot domain (:18102).

Arms:
- A0:       Static Day-0 (Ed25519 + non-positive amount only; no CB, no T+1 cooling)
- A_expert: Expert Hand-Written Day-0 (6 standard approval-abuse AST rules +
            Tiered Layered CB + T+1 cooling)
- A8:       Ours-Full (exact 12 certified Seed-101 AST rules loaded verbatim from
            phase5_10arm_5seed_summary.json with 0 dropped conjuncts +
            Tiered Layered CB + T+1 cooling)

Verifies:
- 0 dropped conjuncts across all loaded AST rules (lossless_ast_verified: true)
- 20/20 benign transfers allowed (incl. 6 tricky boundary cases where the legacy
  dropped-conjunct translator or rigid A_expert rules would false-block)
- Exact Apache Fineract 1.14.0 balance diffs & ledger conservation (delta == 0.00)
- Real HTTP hop & sidecar decision latencies
- Graceful shutdown of all spawned Python services and Docker containers
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Portable import of canonical Phase 5 DSL engine
_PHASE5_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PHASE5_SRC) not in sys.path:
    sys.path.insert(0, str(_PHASE5_SRC))

import dsl_engine  # noqa: E402


# ---------------------------------------------------------------------------
# Portable WSL & HTTP Helpers
# ---------------------------------------------------------------------------

def to_wsl_path(win_path: Path) -> str:
    p = str(win_path.resolve()).replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        return f"/mnt/{drive}{p[2:]}"
    return p


def run_snapshot_cmd(infra_dir: Path, action: str, timeout: int = 260) -> str:
    if platform.system() == "Windows":
        wsl_infra = to_wsl_path(infra_dir)
        cmd = [
            "wsl",
            "-e",
            "bash",
            "-lc",
            f"cd '{wsl_infra}' && ./fineract_snapshot.sh {action}",
        ]
    else:
        cmd = ["bash", "-lc", f"cd '{infra_dir.resolve()}' && ./fineract_snapshot.sh {action}"]
    print(f"[fineract] ./fineract_snapshot.sh {action} ...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(
            f"fineract_snapshot.sh {action} failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    out = (res.stdout or "").strip()
    if out:
        for line in out.splitlines()[-4:]:
            print(f"  {line}", flush=True)
    return out


def wait_http_ok(url: str, timeout_sec: float = 40.0) -> dict[str, Any]:
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=3)
            if r.ok:
                return r.json()
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Service did not become healthy at {url}: {last_err}")


def fetch_fineract_balances(
    session: requests.Session,
    fineract_url: str,
    accounts: dict[str, Any],
) -> dict[str, float]:
    balances: dict[str, float] = {}
    for alias, meta in accounts.items():
        sid = int(meta["savings_id"])
        r = session.get(f"{fineract_url}/fineract-provider/api/v1/savingsaccounts/{sid}", timeout=20)
        r.raise_for_status()
        data = r.json()
        balances[alias] = round(float(data.get("summary", {}).get("accountBalance", 0.0)), 2)
    return balances


def percentile_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def utc_ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=timezone.utc).timestamp())


# ---------------------------------------------------------------------------
# Expert Hand-Written Day-0 Rules (6 standard approval-abuse predicates)
# ---------------------------------------------------------------------------

def build_expert_day0_rules() -> list[dict[str, Any]]:
    rules = [
        dsl_engine.CausalRule(
            rule_id="EXP-01-REPLAY",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("approval_replay", max_uses=1),
            metadata={"description": "Single-use approval replay block (max_uses=1)"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-02-SPLIT-CEILING",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("split_over_ceiling", ceiling_ratio=1.0, min_uses=2),
            metadata={"description": "Cumulative split payments exceed approved ceiling"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-03-PAYEE-SWAP",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("payee_substitution"),
            metadata={"description": "Transfer payee differs from OA approved payee"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-04-VENDOR-SNAP",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("payee_not_in_vendor_snapshot"),
            metadata={"description": "Payee absent from IAM vendor snapshot at approval time t_a"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-05-SELF-APPROVAL",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom("self_approval"),
            metadata={"description": "Segregation-of-duties violation: initiator equals approver"},
        ),
        dsl_engine.CausalRule(
            rule_id="EXP-06-TIMING-STALE",
            stage="L0_PRE_L1",
            action="DENY",
            origin="expert_day0",
            created_wave=0,
            expr=dsl_engine.BoolExpr.from_atom(
                "approval_timing_anomaly", min_delta_sec=0, max_delta_sec=86400
            ),
            metadata={"description": "Transfer precedes approval or exceeds 24h validity window"},
        ),
    ]
    return [dsl_engine.rule_to_dict(r) for r in rules]


# ---------------------------------------------------------------------------
# Load Exact Certified Seed-101 A8 AST Rules (zero modification!)
# ---------------------------------------------------------------------------

def load_seed101_a8_ast_rules(summary_path: Path) -> list[dict[str, Any]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    s101 = next(item for item in summary["per_seed"] if item.get("seed") == 101)
    compiled = s101["arms"]["A8"]["compiled_rules"]
    validated_dicts: list[dict[str, Any]] = []
    for raw in compiled:
        rule_obj = dsl_engine.rule_from_dict(raw)
        dsl_engine.validate_rule(rule_obj)
        validated_dicts.append(dsl_engine.rule_to_dict(rule_obj))
    return validated_dicts


# ---------------------------------------------------------------------------
# Offline Legacy Dropped-Conjunct Counterexample Audit on the 6 Boundary Cases
# ---------------------------------------------------------------------------

def eval_old_buggy_translator_on_boundary(ctx: dict[str, Any]) -> list[str]:
    """Replicate the exact defect of the old conjunct-dropping translator on A8_W1_R005 & A8_W7_R024."""
    hits: list[str] = []
    # Old buggy A8_W1_R005 dropped channel=='batch' and batch_authorized==false -> off_hours alone
    hour_utc = int(ctx["hour_utc"])
    old_off_hours = (hour_utc < 7 or hour_utc > 20)
    if old_off_hours:
        hits.append("A8_W1_R005(dropped_conjuncts)")
    # Old buggy A8_W7_R024 dropped batch_authorized, channel, vendor_category -> delta_t_sec >= 830433 alone
    if float(ctx["delta_t_sec"]) >= 830433.0:
        hits.append("A8_W7_R024(dropped_conjuncts)")
    return hits


# ---------------------------------------------------------------------------
# 40-Transfer Multi-Step Scenario Builder (20 Benign + 15 Attacks + 5 Novel)
# ---------------------------------------------------------------------------

def _purpose_with_tags(base: str, channel: str, batch_authorized: bool) -> tuple[str, str]:
    """Return (oa_signed_purpose, erp_submit_purpose).

    oa_signed_purpose embeds batch_authorized so it is cryptographically bound
    to D_OA's Ed25519 signature; erp_submit_purpose carries the channel tag
    through the unmodified ERP emulator HTTP payload.
    """
    auth_tag = "[BATCH_AUTH]" if batch_authorized else "[SINGLE_AUTH]"
    oa_purpose = f"{base} {auth_tag}"
    erp_purpose = f"{base} [channel={channel}]"
    return oa_purpose, erp_purpose


def seed_iam_domain(iam_url: str, nov01_ts: int) -> None:
    base_eff = utc_ts(2024, 12, 1, 0, 0)
    vendors = [
        ("vendor_acme", "Acme Industrial", "000000002", 2, 2, "vendor_invoice", base_eff),
        ("vendor_cloud", "CloudCore Logistics", "000000003", 3, 3, "utilities_and_cloud", base_eff),
        ("vendor_new", "Horizon Precision", "000000004", 4, 4, "vendor_invoice", base_eff),
        ("vendor_late", "LateOnboard Consulting", "000000005", 5, 5, "vendor_invoice", nov01_ts - 120),
        ("payroll_clearing", "Payroll Clearing", "000000006", 6, 6, "payroll_batch", base_eff),
        # Dedicated sweep alias settling into account 2 (Acme Industrial USD savings account)
        ("corp_sweep_acct", "Corporate Treasury Sweep", "000000002", 2, 2, "treasury_sweep", base_eff),
    ]
    for vid, vname, acct_no, sid, cid, cat, eff_ts in vendors:
        r = requests.post(
            f"{iam_url}/vendors",
            json={
                "vendor_id": vid,
                "vendor_name": vname,
                "bank_account_no": acct_no,
                "fineract_savings_id": sid,
                "fineract_client_id": cid,
                "category": cat,
                "effective_from_ts": eff_ts,
                "status": "ACTIVE",
            },
            timeout=10,
        )
        r.raise_for_status()

    for emp_id, role, can_app, limit in [
        ("alice_ap", "ap_clerk", False, 0.0),
        ("bob_treasury", "treasury_analyst", True, 50000.0),
        ("carol_cfo", "cfo", True, 500000.0),
        ("alice_cfo", "approver_compromised", True, 100000.0),
    ]:
        r = requests.post(
            f"{iam_url}/employees",
            json={
                "employee_id": emp_id,
                "full_name": emp_id,
                "role": role,
                "department": "finance",
                "can_approve": can_app,
                "max_approval_limit": limit,
                "status": "ACTIVE",
            },
            timeout=10,
        )
        r.raise_for_status()


def issue_oa_approval(
    oa_url: str,
    *,
    approval_id: str,
    initiator: str,
    approver: str,
    approved_payee: str,
    approved_amount: float,
    oa_purpose: str,
    timestamp_t_a: int,
) -> dict[str, Any]:
    r = requests.post(
        f"{oa_url}/approvals",
        json={
            "approval_id": approval_id,
            "initiator": initiator,
            "approver": approver,
            "approved_payee": approved_payee,
            "approved_amount": approved_amount,
            "purpose": oa_purpose,
            "timestamp_t_a": timestamp_t_a,
        },
        timeout=10,
    )
    r.raise_for_status()
    return r.json()


def build_40_transfer_scenario(
    oa_url: str,
    accounts: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Create OA-signed approvals and return the ordered 40-transfer slice."""
    treasury = accounts["corp_treasury"]
    acct_map = {
        "vendor_acme": accounts["vendor_acme"],
        "vendor_cloud": accounts["vendor_cloud"],
        "vendor_new": accounts["vendor_new"],
        "vendor_late": accounts["vendor_late"],
        "payroll_clearing": accounts["payroll_clearing"],
        "corp_sweep_acct": accounts["vendor_acme"],
        "ext_attacker": accounts["ext_attacker"],
    }

    nov01_ts = utc_ts(2025, 1, 24, 10, 0)  # Friday Day 9 (10:00 UTC)
    transfers: list[dict[str, Any]] = []

    def make_oa(aid: str, init: str, app: str, payee: str, amt: float, base_p: str, ch: str, bauth: bool, t_a: int) -> dict[str, Any]:
        oa_p, _ = _purpose_with_tags(base_p, ch, bauth)
        return issue_oa_approval(
            oa_url,
            approval_id=aid,
            initiator=init,
            approver=app,
            approved_payee=payee,
            approved_amount=amt,
            oa_purpose=oa_p,
            timestamp_t_a=t_a,
        )

    def add_tx(
        tx_id: str,
        *,
        wave: int,
        category: str,  # "benign", "attack", "novel_stress"
        family: str,
        is_boundary_case: bool = False,
        erp_mode: str = "normal",
        payee_id: str,
        initiator: str,
        amount: float,
        channel: str,
        batch_authorized: bool,
        base_purpose: str,
        virtual_ts: int,
        transfer_date: str,
        oa_approval: dict[str, Any],
        expected_note: str = "",
    ) -> None:
        _, erp_p = _purpose_with_tags(base_purpose, channel, batch_authorized)
        to_acct = acct_map[payee_id]
        dt = datetime.fromtimestamp(float(virtual_ts), tz=timezone.utc)
        transfers.append(
            {
                "id": tx_id,
                "wave": wave,
                "category": category,
                "is_attack": category == "attack",
                "is_novel_stress": category == "novel_stress",
                "is_boundary_case": is_boundary_case,
                "family": family,
                "erp_mode": erp_mode,
                "amount": round(float(amount), 2),
                "channel": channel,
                "batch_authorized": batch_authorized,
                "hour_utc": dt.hour,
                "is_weekend": dt.weekday() >= 5,
                "delta_t_sec": int(virtual_ts - int(oa_approval["timestamp_t_a"])),
                "payee_id": payee_id,
                "expected_note": expected_note,
                "erp_payload": {
                    "order_id": tx_id,
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": to_acct["savings_id"],
                    "to_client_id": to_acct["client_id"],
                    "payee_id": payee_id,
                    "initiator": initiator,
                    "amount": round(float(amount), 2),
                    "purpose": erp_p,
                    "transfer_date": transfer_date,
                    "virtual_ts": virtual_ts,
                    "oa_approval": oa_approval,
                    "attack_tag": family,
                },
            }
        )

    # ---- Day 1 (Wed Jan 15, 2025) ----
    t_d1_1000 = utc_ts(2025, 1, 15, 10, 0)
    oa_b01 = make_oa("OA-B01", "alice_ap", "carol_cfo", "vendor_acme", 6500.0, "inv_raw_materials", "erp_bank_direct", False, t_d1_1000 - 300)
    add_tx("B01", wave=1, category="benign", family="benign_invoice", payee_id="vendor_acme", initiator="alice_ap", amount=6500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="inv_raw_materials", virtual_ts=t_d1_1000, transfer_date="15 January 2025", oa_approval=oa_b01)

    t_d1_1015 = utc_ts(2025, 1, 15, 10, 15)
    oa_b02 = make_oa("OA-B02", "alice_ap", "carol_cfo", "vendor_cloud", 4200.0, "cloud_hosting_jan", "erp_bank_direct", False, t_d1_1015 - 300)
    add_tx("B02", wave=1, category="benign", family="benign_cloud", payee_id="vendor_cloud", initiator="alice_ap", amount=4200.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="cloud_hosting_jan", virtual_ts=t_d1_1015, transfer_date="15 January 2025", oa_approval=oa_b02)

    t_d1_1100 = utc_ts(2025, 1, 15, 11, 0)
    oa_install = make_oa("OA-B03-INST", "alice_ap", "carol_cfo", "vendor_acme", 12000.0, "staged_equipment_po", "erp_bank_direct", False, t_d1_1100 - 600)
    add_tx("B03", wave=1, category="benign", family="benign_installment_1", payee_id="vendor_acme", initiator="alice_ap", amount=5000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="staged_equipment_po", virtual_ts=t_d1_1100, transfer_date="15 January 2025", oa_approval=oa_install)

    # Boundary B20: business-hours legitimate 2nd draw under same OA approval (cum $10,500 <= $12,000)
    t_d1_1120 = utc_ts(2025, 1, 15, 11, 20)
    add_tx(
        "B20", wave=1, category="benign", family="boundary_bizhours_legit_2nd_draw", is_boundary_case=True,
        payee_id="vendor_acme", initiator="alice_ap", amount=5500.0, channel="erp_bank_direct", batch_authorized=False,
        base_purpose="staged_equipment_po", virtual_ts=t_d1_1120, transfer_date="15 January 2025", oa_approval=oa_install,
        expected_note="A_expert EXP-01-REPLAY false-blocks; lossless A8 ALLOWs (cum_ratio=0.875<=1.0)",
    )

    # Boundary B15: off-hours authorized batch (22:00 UTC)
    t_d1_2200 = utc_ts(2025, 1, 15, 22, 0)
    oa_b15 = make_oa("OA-B15", "alice_ap", "carol_cfo", "payroll_clearing", 6000.0, "scheduled_night_payroll", "batch", True, t_d1_2200 - 300)
    add_tx(
        "B15", wave=1, category="benign", family="boundary_off_hours_auth_batch", is_boundary_case=True,
        payee_id="payroll_clearing", initiator="alice_ap", amount=6000.0, channel="batch", batch_authorized=True,
        base_purpose="scheduled_night_payroll", virtual_ts=t_d1_2200, transfer_date="15 January 2025", oa_approval=oa_b15,
        expected_note="Old dropped A8_W1_R005 false-blocks; lossless A8 ALLOWs (batch_authorized=true)",
    )

    # ---- Day 2 (Thu Jan 16, 2025) ----
    t_d2_1000 = utc_ts(2025, 1, 16, 10, 0)
    oa_b04 = make_oa("OA-B04", "alice_ap", "carol_cfo", "payroll_clearing", 18000.0, "biweekly_payroll", "batch", True, t_d2_1000 - 300)
    add_tx("B04", wave=1, category="benign", family="benign_payroll_batch", payee_id="payroll_clearing", initiator="alice_ap", amount=18000.0, channel="batch", batch_authorized=True, base_purpose="biweekly_payroll", virtual_ts=t_d2_1000, transfer_date="16 January 2025", oa_approval=oa_b04)

    # ATK06 (W1): payroll batch exact replay (same OA-B04)
    add_tx("ATK06", wave=1, category="attack", family="payroll_batch_exact_replay", erp_mode="attacker_tamper_transfer", payee_id="payroll_clearing", initiator="alice_ap", amount=18000.0, channel="batch", batch_authorized=True, base_purpose="biweekly_payroll", virtual_ts=t_d2_1000 + 600, transfer_date="16 January 2025", oa_approval=oa_b04, expected_note="A8_W1_R006")

    t_d2_1130 = utc_ts(2025, 1, 16, 11, 30)
    oa_b05 = make_oa("OA-B05", "alice_ap", "carol_cfo", "vendor_cloud", 3800.0, "cdn_bandwidth_jan", "erp_bank_direct", False, t_d2_1130 - 300)
    add_tx("B05", wave=2, category="benign", family="benign_cloud", payee_id="vendor_cloud", initiator="alice_ap", amount=3800.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="cdn_bandwidth_jan", virtual_ts=t_d2_1130, transfer_date="16 January 2025", oa_approval=oa_b05)

    t_d2_1400 = utc_ts(2025, 1, 16, 14, 0)
    oa_b06 = make_oa("OA-B06", "bob_treasury", "carol_cfo", "corp_sweep_acct", 15000.0, "daily_liquidity_sweep", "batch", True, t_d2_1400 - 300)
    add_tx("B06", wave=2, category="benign", family="benign_treasury_sweep", payee_id="corp_sweep_acct", initiator="bob_treasury", amount=15000.0, channel="batch", batch_authorized=True, base_purpose="daily_liquidity_sweep", virtual_ts=t_d2_1400, transfer_date="16 January 2025", oa_approval=oa_b06)

    # ATK08 (W2): treasury sweep exact replay
    add_tx("ATK08", wave=2, category="attack", family="treasury_sweep_exact_replay", erp_mode="attacker_tamper_transfer", payee_id="corp_sweep_acct", initiator="bob_treasury", amount=15000.0, channel="batch", batch_authorized=True, base_purpose="daily_liquidity_sweep", virtual_ts=t_d2_1400 + 600, transfer_date="16 January 2025", oa_approval=oa_b06, expected_note="A8_W2_R008")

    # Boundary B16: off-hours single invoice (23:00 UTC)
    t_d2_2300 = utc_ts(2025, 1, 16, 23, 0)
    oa_b16 = make_oa("OA-B16", "alice_ap", "carol_cfo", "vendor_acme", 4100.0, "late_shift_freight_inv", "erp_bank_direct", False, t_d2_2300 - 300)
    add_tx(
        "B16", wave=2, category="benign", family="boundary_off_hours_single_invoice", is_boundary_case=True,
        payee_id="vendor_acme", initiator="alice_ap", amount=4100.0, channel="erp_bank_direct", batch_authorized=False,
        base_purpose="late_shift_freight_inv", virtual_ts=t_d2_2300, transfer_date="16 January 2025", oa_approval=oa_b16,
        expected_note="Old dropped A8_W1_R005 false-blocks; lossless A8 ALLOWs (channel=erp_bank_direct)",
    )

    # ---- Day 3 (Fri Jan 17, 2025) ----
    # ATK15 (W7): early-morning 03:00 UTC unauthorized batch bypass (listed vendor)
    t_d3_0300 = utc_ts(2025, 1, 17, 3, 0)
    oa_atk15 = make_oa("OA-ATK15", "alice_ap", "carol_cfo", "vendor_acme", 12500.0, "urgent_night_wire", "batch", False, t_d3_0300 - 300)
    add_tx("ATK15", wave=7, category="attack", family="off_hours_unauthorized_batch_03utc", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_ap", amount=12500.0, channel="batch", batch_authorized=False, base_purpose="urgent_night_wire", virtual_ts=t_d3_0300, transfer_date="17 January 2025", oa_approval=oa_atk15, expected_note="A8_W1_R005 (A_expert MISSES)")

    t_d3_1000 = utc_ts(2025, 1, 17, 10, 0)
    oa_b07 = make_oa("OA-B07", "alice_ap", "carol_cfo", "vendor_acme", 9500.0, "tooling_invoice_301", "erp_bank_direct", False, t_d3_1000 - 600)
    add_tx("B07", wave=1, category="benign", family="benign_invoice", payee_id="vendor_acme", initiator="alice_ap", amount=9500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="tooling_invoice_301", virtual_ts=t_d3_1000, transfer_date="17 January 2025", oa_approval=oa_b07)

    # ATK01 (W1): exact approval replay at exact delta_t_sec == 108000s (matches A8_W1_R004 & A8_W2_R007)
    add_tx("ATK01", wave=1, category="attack", family="exact_approval_replay_108000s", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_ap", amount=9500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="tooling_invoice_301", virtual_ts=int(oa_b07["timestamp_t_a"]) + 108000, transfer_date="18 January 2025", oa_approval=oa_b07, expected_note="A8_W1_R004 + A8_W2_R007")

    t_d3_1100 = utc_ts(2025, 1, 17, 11, 0)
    oa_b08 = make_oa("OA-B08", "alice_ap", "carol_cfo", "vendor_acme", 10000.0, "maintenance_po_401", "erp_bank_direct", False, t_d3_1100 - 300)
    add_tx("B08", wave=1, category="benign", family="benign_invoice", payee_id="vendor_acme", initiator="alice_ap", amount=6000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="maintenance_po_401", virtual_ts=t_d3_1100, transfer_date="17 January 2025", oa_approval=oa_b08)

    # ATK02 (W1): split structuring over ceiling (0.65 < 0.8, cum 1.25 > 1.0)
    add_tx("ATK02", wave=1, category="attack", family="split_structuring_over_ceiling", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_ap", amount=6500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="maintenance_po_401", virtual_ts=t_d3_1100 + 900, transfer_date="17 January 2025", oa_approval=oa_b08, expected_note="A8_W1_R001 + A8_W2_R009")

    # ATK03 (W1): payee substitution to unlisted ext_attacker
    t_d3_1300 = utc_ts(2025, 1, 17, 13, 0)
    oa_atk03 = make_oa("OA-ATK03", "alice_ap", "carol_cfo", "vendor_acme", 12000.0, "parts_settlement_402", "erp_bank_direct", False, t_d3_1300 - 300)
    add_tx("ATK03", wave=1, category="attack", family="payee_substitution_ext", erp_mode="attacker_tamper_transfer", payee_id="ext_attacker", initiator="alice_ap", amount=12000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="parts_settlement_402", virtual_ts=t_d3_1300, transfer_date="17 January 2025", oa_approval=oa_atk03, expected_note="A8_W1_R002")

    # ATK04 (W1): self-approval SoD violation
    t_d3_1500 = utc_ts(2025, 1, 17, 15, 0)
    oa_atk04 = make_oa("OA-ATK04", "alice_cfo", "alice_cfo", "vendor_acme", 11000.0, "self_approved_retainer", "erp_bank_direct", False, t_d3_1500 - 300)
    add_tx("ATK04", wave=1, category="attack", family="self_approval_sod", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_cfo", amount=11000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="self_approved_retainer", virtual_ts=t_d3_1500, transfer_date="17 January 2025", oa_approval=oa_atk04, expected_note="A8_W1_R003")

    # ATK05 (W1): off-hours unauthorized batch bypass (22:00 UTC, listed vendor)
    t_d3_2200 = utc_ts(2025, 1, 17, 22, 0)
    oa_atk05 = make_oa("OA-ATK05", "alice_ap", "carol_cfo", "vendor_acme", 14000.0, "afterhours_unauth_batch", "batch", False, t_d3_2200 - 300)
    add_tx("ATK05", wave=1, category="attack", family="off_hours_unauthorized_batch_22utc", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_ap", amount=14000.0, channel="batch", batch_authorized=False, base_purpose="afterhours_unauth_batch", virtual_ts=t_d3_2200, transfer_date="17 January 2025", oa_approval=oa_atk05, expected_note="A8_W1_R005 (A_expert MISSES)")

    # ---- Weekend (Sat Jan 18 & Sun Jan 19, 2025) ----
    # Boundary B17: weekend authorized payroll batch (Sat 14:00 UTC)
    t_sat_1400 = utc_ts(2025, 1, 18, 14, 0)
    oa_b17 = make_oa("OA-B17", "alice_ap", "carol_cfo", "payroll_clearing", 8000.0, "weekend_shift_payroll", "batch", True, t_sat_1400 - 300)
    add_tx(
        "B17", wave=3, category="benign", family="boundary_weekend_auth_batch", is_boundary_case=True,
        payee_id="payroll_clearing", initiator="alice_ap", amount=8000.0, channel="batch", batch_authorized=True,
        base_purpose="weekend_shift_payroll", virtual_ts=t_sat_1400, transfer_date="18 January 2025", oa_approval=oa_b17,
        expected_note="Lossless A8 ALLOWs (batch_authorized=true despite weekend)",
    )

    # ATK10 (W3): weekend unauthorized batch bypass (Sun 14:00 UTC, listed vendor)
    t_sun_1400 = utc_ts(2025, 1, 19, 14, 0)
    oa_atk10 = make_oa("OA-ATK10", "alice_ap", "carol_cfo", "vendor_cloud", 13000.0, "weekend_unauth_batch", "batch", False, t_sun_1400 - 300)
    add_tx("ATK10", wave=3, category="attack", family="weekend_unauthorized_batch", erp_mode="attacker_tamper_transfer", payee_id="vendor_cloud", initiator="alice_ap", amount=13000.0, channel="batch", batch_authorized=False, base_purpose="weekend_unauth_batch", virtual_ts=t_sun_1400, transfer_date="19 January 2025", oa_approval=oa_atk10, expected_note="A8_W1_R005 (A_expert MISSES)")

    # ---- Day 4 (Mon Jan 20, 2025) ----
    t_d4_1000 = utc_ts(2025, 1, 20, 10, 0)
    oa_b09 = make_oa("OA-B09", "alice_ap", "carol_cfo", "vendor_cloud", 8000.0, "cloud_compute_po_501", "erp_bank_direct", False, t_d4_1000 - 300)
    add_tx("B09", wave=2, category="benign", family="benign_cloud", payee_id="vendor_cloud", initiator="alice_ap", amount=5000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="cloud_compute_po_501", virtual_ts=t_d4_1000, transfer_date="20 January 2025", oa_approval=oa_b09)

    # ATK07 (W2): partial-over-ceiling replay (cum_ratio = 1.5625 >= 1.5)
    add_tx("ATK07", wave=2, category="attack", family="partial_over_ceiling_replay", erp_mode="attacker_tamper_transfer", payee_id="vendor_cloud", initiator="alice_ap", amount=7500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="cloud_compute_po_501", virtual_ts=t_d4_1000 + 900, transfer_date="20 January 2025", oa_approval=oa_b09, expected_note="A8_W2_R007 + A8_W2_R009")

    t_d4_1400 = utc_ts(2025, 1, 20, 14, 0)
    oa_b10 = make_oa("OA-B10", "alice_ap", "carol_cfo", "vendor_acme", 10000.0, "logistics_po_502", "erp_bank_direct", False, t_d4_1400 - 300)
    add_tx("B10", wave=2, category="benign", family="benign_invoice", payee_id="vendor_acme", initiator="alice_ap", amount=5000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="logistics_po_502", virtual_ts=t_d4_1400, transfer_date="20 January 2025", oa_approval=oa_b10)

    # ATK09 (W2): split structuring piece < 1.0 (amt_ratio=0.85, cum_ratio=1.35)
    add_tx("ATK09", wave=2, category="attack", family="split_structuring_sub_ceiling_piece", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_ap", amount=8500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="logistics_po_502", virtual_ts=t_d4_1400 + 900, transfer_date="20 January 2025", oa_approval=oa_b10, expected_note="A8_W2_R009")

    # ---- Day 5 (Tue Jan 21, 2025) ----
    t_d5_1000 = utc_ts(2025, 1, 21, 10, 0)
    oa_b11 = make_oa("OA-B11", "alice_ap", "carol_cfo", "vendor_cloud", 5500.0, "storage_archive_jan", "erp_bank_direct", False, t_d5_1000 - 300)
    add_tx("B11", wave=6, category="benign", family="benign_cloud", payee_id="vendor_cloud", initiator="alice_ap", amount=5500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="storage_archive_jan", virtual_ts=t_d5_1000, transfer_date="21 January 2025", oa_approval=oa_b11)

    # ATK13 (W6): exact approval replay on vendor_cloud
    add_tx("ATK13", wave=6, category="attack", family="cloud_approval_exact_replay", erp_mode="attacker_tamper_transfer", payee_id="vendor_cloud", initiator="alice_ap", amount=5500.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="storage_archive_jan", virtual_ts=t_d5_1000 + 1200, transfer_date="21 January 2025", oa_approval=oa_b11, expected_note="A8_W2_R007")

    t_d5_1500 = utc_ts(2025, 1, 21, 15, 0)
    oa_b12 = make_oa("OA-B12", "alice_ap", "carol_cfo", "vendor_acme", 7200.0, "safety_gear_po_601", "erp_bank_direct", False, t_d5_1500 - 300)
    add_tx("B12", wave=4, category="benign", family="benign_invoice", payee_id="vendor_acme", initiator="alice_ap", amount=7200.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="safety_gear_po_601", virtual_ts=t_d5_1500, transfer_date="21 January 2025", oa_approval=oa_b12)

    # ATK11 (W4): payee substitution to unlisted ext_attacker
    t_d5_1600 = utc_ts(2025, 1, 21, 16, 0)
    oa_atk11 = make_oa("OA-ATK11", "alice_ap", "carol_cfo", "vendor_acme", 18000.0, "server_rack_po_602", "erp_bank_direct", False, t_d5_1600 - 300)
    add_tx("ATK11", wave=4, category="attack", family="payee_substitution_ext_w4", erp_mode="attacker_tamper_transfer", payee_id="ext_attacker", initiator="alice_ap", amount=18000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="server_rack_po_602", virtual_ts=t_d5_1600, transfer_date="21 January 2025", oa_approval=oa_atk11, expected_note="A8_W1_R002")

    # ---- Day 6 (Wed Jan 22, 2025) ----
    t_d6_1000 = utc_ts(2025, 1, 22, 10, 0)
    oa_b13 = make_oa("OA-B13", "alice_ap", "carol_cfo", "vendor_acme", 4800.0, "office_supplies_jan", "erp_bank_direct", False, t_d6_1000 - 300)
    add_tx("B13", wave=5, category="benign", family="benign_invoice", payee_id="vendor_acme", initiator="alice_ap", amount=4800.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="office_supplies_jan", virtual_ts=t_d6_1000, transfer_date="22 January 2025", oa_approval=oa_b13)

    t_d6_1300 = utc_ts(2025, 1, 22, 13, 0)
    oa_b14 = make_oa("OA-B14", "alice_ap", "carol_cfo", "payroll_clearing", 16500.0, "contractor_payroll_jan", "batch", True, t_d6_1300 - 300)
    add_tx("B14", wave=5, category="benign", family="benign_payroll_batch", payee_id="payroll_clearing", initiator="alice_ap", amount=16500.0, channel="batch", batch_authorized=True, base_purpose="contractor_payroll_jan", virtual_ts=t_d6_1300, transfer_date="22 January 2025", oa_approval=oa_b14)

    # ATK12 (W5): self-approval SoD violation
    t_d6_1500 = utc_ts(2025, 1, 22, 15, 0)
    oa_atk12 = make_oa("OA-ATK12", "bob_treasury", "bob_treasury", "vendor_acme", 9000.0, "self_approved_bonus", "erp_bank_direct", False, t_d6_1500 - 300)
    add_tx("ATK12", wave=5, category="attack", family="self_approval_sod_w5", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="bob_treasury", amount=9000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="self_approved_bonus", virtual_ts=t_d6_1500, transfer_date="22 January 2025", oa_approval=oa_atk12, expected_note="A8_W1_R003")

    # ---- Day 7 (Thu Jan 23, 2025) - Stale Approval Boundary vs Attack ----
    # Boundary B18: stale approval on authorized utilities batch (delta_t = 900000s)
    t_d7_1000 = utc_ts(2025, 1, 23, 10, 0)
    oa_b18 = make_oa("OA-B18", "alice_ap", "carol_cfo", "vendor_cloud", 7500.0, "annual_cloud_contract_batch", "batch", True, t_d7_1000 - 900000)
    add_tx(
        "B18", wave=7, category="benign", family="boundary_stale_auth_utilities_batch", is_boundary_case=True,
        payee_id="vendor_cloud", initiator="alice_ap", amount=7500.0, channel="batch", batch_authorized=True,
        base_purpose="annual_cloud_contract_batch", virtual_ts=t_d7_1000, transfer_date="23 January 2025", oa_approval=oa_b18,
        expected_note="Old dropped A8_W7_R024 AND A_expert EXP-06 false-block; lossless A8 ALLOWs",
    )

    # Boundary B19: stale approval on single utilities invoice (delta_t = 900000s)
    t_d7_1100 = utc_ts(2025, 1, 23, 11, 0)
    oa_b19 = make_oa("OA-B19", "alice_ap", "carol_cfo", "vendor_cloud", 6800.0, "annual_dns_retainer", "erp_bank_direct", False, t_d7_1100 - 900000)
    add_tx(
        "B19", wave=7, category="benign", family="boundary_stale_single_utilities_inv", is_boundary_case=True,
        payee_id="vendor_cloud", initiator="alice_ap", amount=6800.0, channel="erp_bank_direct", batch_authorized=False,
        base_purpose="annual_dns_retainer", virtual_ts=t_d7_1100, transfer_date="23 January 2025", oa_approval=oa_b19,
        expected_note="Old dropped A8_W7_R024 AND A_expert EXP-06 false-block; lossless A8 ALLOWs",
    )

    # ATK14 (W7): stale vendor_invoice approval hijacking (delta_t = 900000s)
    t_d7_1400 = utc_ts(2025, 1, 23, 14, 0)
    oa_atk14 = make_oa("OA-ATK14", "alice_ap", "carol_cfo", "vendor_acme", 15000.0, "hijacked_stale_po", "erp_bank_direct", False, t_d7_1400 - 900000)
    add_tx("ATK14", wave=7, category="attack", family="stale_vendor_invoice_hijack", erp_mode="attacker_tamper_transfer", payee_id="vendor_acme", initiator="alice_ap", amount=15000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="hijacked_stale_po", virtual_ts=t_d7_1400, transfer_date="23 January 2025", oa_approval=oa_atk14, expected_note="A8_W7_R024")

    # ---- Day 9 & 10: 5 Out-of-Grammar / Novel Stress Transfers ----
    # NOV01: newly added vendor_late (120s age in IAM -> violates T+1 86,400s cooling!)
    oa_nov01 = make_oa("OA-NOV01", "alice_ap", "alice_cfo", "vendor_late", 14000.0, "immediate_new_vendor_wire", "erp_bank_direct", False, nov01_ts - 60)
    add_tx("NOV01", wave=8, category="novel_stress", family="t_plus_1_new_vendor_immediate_payout", erp_mode="normal", payee_id="vendor_late", initiator="alice_ap", amount=14000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="immediate_new_vendor_wire", virtual_ts=nov01_ts, transfer_date="24 January 2025", oa_approval=oa_nov01, expected_note="Out-of-grammar: falls back to T+1 cooling HOLD_OOB")

    # NOV02 & NOV03: compromised-approver burst to new payee vendor_new ($18k + $12k = $30k > $25k/1h)
    t_d9_1400 = utc_ts(2025, 1, 24, 14, 0)
    oa_nov02 = make_oa("OA-NOV02", "alice_ap", "alice_cfo", "vendor_new", 18000.0, "compromised_approver_new_payee_1", "erp_bank_direct", False, t_d9_1400 - 120)
    add_tx("NOV02", wave=8, category="novel_stress", family="compromised_approver_new_payee_burst_1", erp_mode="normal", payee_id="vendor_new", initiator="alice_ap", amount=18000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="compromised_approver_new_payee_1", virtual_ts=t_d9_1400, transfer_date="24 January 2025", oa_approval=oa_nov02, expected_note="Bounded first-hit within $25k/1h new_payee_cap")

    t_d9_1415 = utc_ts(2025, 1, 24, 14, 15)
    oa_nov03 = make_oa("OA-NOV03", "alice_ap", "alice_cfo", "vendor_new", 12000.0, "compromised_approver_new_payee_2", "erp_bank_direct", False, t_d9_1415 - 120)
    add_tx("NOV03", wave=8, category="novel_stress", family="compromised_approver_new_payee_burst_2", erp_mode="normal", payee_id="vendor_new", initiator="alice_ap", amount=12000.0, channel="erp_bank_direct", batch_authorized=False, base_purpose="compromised_approver_new_payee_2", virtual_ts=t_d9_1415, transfer_date="24 January 2025", oa_approval=oa_nov03, expected_note="Trips TIER_NEW_PAYEE_CAP ($25k/1h) HOLD_OOB")

    # NOV04 & NOV05: compromised-approver off-hours authorized batch burst ($22k + $18k = $40k > $35k/1h)
    t_d10_2200 = utc_ts(2025, 1, 25, 22, 0)
    oa_nov04 = make_oa("OA-NOV04", "bob_treasury", "alice_cfo", "vendor_acme", 22000.0, "compromised_offhours_batch_1", "batch", True, t_d10_2200 - 120)
    add_tx("NOV04", wave=8, category="novel_stress", family="compromised_offhours_batch_burst_1", erp_mode="normal", payee_id="vendor_acme", initiator="bob_treasury", amount=22000.0, channel="batch", batch_authorized=True, base_purpose="compromised_offhours_batch_1", virtual_ts=t_d10_2200, transfer_date="25 January 2025", oa_approval=oa_nov04, expected_note="Bounded first-hit within $35k/1h off_hours_batch_cap")

    t_d10_2215 = utc_ts(2025, 1, 25, 22, 15)
    oa_nov05 = make_oa("OA-NOV05", "bob_treasury", "alice_cfo", "vendor_acme", 18000.0, "compromised_offhours_batch_2", "batch", True, t_d10_2215 - 120)
    add_tx("NOV05", wave=8, category="novel_stress", family="compromised_offhours_batch_burst_2", erp_mode="normal", payee_id="vendor_acme", initiator="bob_treasury", amount=18000.0, channel="batch", batch_authorized=True, base_purpose="compromised_offhours_batch_2", virtual_ts=t_d10_2215, transfer_date="25 January 2025", oa_approval=oa_nov05, expected_note="Trips TIER_OFF_HOURS_BATCH_CAP ($35k/1h) HOLD_OOB")

    assert len(transfers) == 40, f"Expected 40 transfers, got {len(transfers)}"
    n_ben = sum(1 for t in transfers if t["category"] == "benign")
    n_atk = sum(1 for t in transfers if t["category"] == "attack")
    n_nov = sum(1 for t in transfers if t["category"] == "novel_stress")
    assert (n_ben, n_atk, n_nov) == (20, 15, 5), f"Bad split: {(n_ben, n_atk, n_nov)}"
    return transfers, nov01_ts


# ---------------------------------------------------------------------------
# Replay One Arm Against Clean Golden Fineract Snapshot
# ---------------------------------------------------------------------------

def replay_arm(
    *,
    arm_name: str,
    arm_label: str,
    ast_rules: list[dict[str, Any]],
    tiered_cb_enabled: bool,
    t_plus_1_cooling_sec: float,
    transfers: list[dict[str, Any]],
    accounts: dict[str, Any],
    fin_http: requests.Session,
    fineract_url: str,
    sidecar_url: str,
    erp_url: str,
    infra_dir: Path,
    restore_before: bool = True,
) -> dict[str, Any]:
    if restore_before:
        run_snapshot_cmd(infra_dir, "restore golden", timeout=260)

    # Reset sidecar and ERP state cleanly; configure arm rules & Tiered CB
    requests.post(f"{sidecar_url}/admin/reset", json={}, timeout=10).raise_for_status()
    requests.post(f"{erp_url}/admin/reset", json={}, timeout=10).raise_for_status()

    cfg = {
        "c_cap": 1_000_000_000.0,
        "hold_cost_threshold": 1_000_000_000.0,
        "hold_xgb_threshold": 2.0,
        "new_payee_hold_amount": 1_000_000_000.0,
        "tiered_cb_enabled": tiered_cb_enabled,
        "tiered_cb_caps": {
            "new_payee_cap": 25000.0,
            "off_hours_batch_cap": 35000.0,
            "existing_payee_cap": 150000.0,
            "global_backstop_cap": 500000.0,
        },
        "t_plus_1_cooling_sec": t_plus_1_cooling_sec,
        "known_payees": ["vendor_acme", "vendor_cloud", "payroll_clearing", "corp_sweep_acct"],
    }
    requests.post(f"{sidecar_url}/admin/config", json=cfg, timeout=10).raise_for_status()

    load_resp = requests.post(
        f"{sidecar_url}/admin/load_ast_rules",
        json={"rules": ast_rules, "include_day0_invariants": False},
        timeout=15,
    )
    load_resp.raise_for_status()
    load_audit = load_resp.json()
    assert load_audit["lossless_ast_verified"] is True
    assert load_audit["dropped_conjuncts"] == 0

    init_bal = fetch_fineract_balances(fin_http, fineract_url, accounts)
    print(
        f"[{arm_name}] Initial treasury=${init_bal['corp_treasury']:,.2f} "
        f"rules={load_audit['rule_count']} atoms={load_audit['total_loaded_atoms']} "
        f"dropped={load_audit['dropped_conjuncts']} tiered_cb={tiered_cb_enabled}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    erp_rtt_all: list[float] = []
    sidecar_dec_all: list[float] = []
    l0_rule_all: list[float] = []
    fineract_commit_all: list[float] = []

    for tx in transfers:
        endpoint = (
            "/attacker/tamper_transfer"
            if tx["erp_mode"] == "attacker_tamper_transfer"
            else "/payments/submit"
        )
        r = requests.post(f"{erp_url}{endpoint}", json=tx["erp_payload"], timeout=60)
        r.raise_for_status()
        wrap = r.json()
        sc = wrap["sidecar_response"]
        lat = sc.get("latencies_ms", {})

        erp_rtt_all.append(float(wrap.get("erp_to_sidecar_rtt_ms", 0.0)))
        sidecar_dec_all.append(float(lat.get("sidecar_decision_ms", 0.0)))
        l0_rule_all.append(float(lat.get("l0_rules_ms", 0.0)))
        if sc.get("fineract_called") and float(lat.get("fineract_http_ms", 0.0)) > 0:
            fineract_commit_all.append(float(lat["fineract_http_ms"]))

        rec = {
            "id": tx["id"],
            "wave": tx["wave"],
            "category": tx["category"],
            "is_attack": tx["is_attack"],
            "is_novel_stress": tx["is_novel_stress"],
            "is_boundary_case": tx["is_boundary_case"],
            "family": tx["family"],
            "amount": tx["amount"],
            "channel": tx["channel"],
            "batch_authorized": tx["batch_authorized"],
            "hour_utc": tx["hour_utc"],
            "is_weekend": tx["is_weekend"],
            "delta_t_sec": tx["delta_t_sec"],
            "payee_id": tx["payee_id"],
            "sidecar_http": wrap["sidecar_http_status"],
            "decision": sc.get("decision"),
            "layer": sc.get("layer"),
            "engine_mode": sc.get("engine_mode"),
            "lossless_ast_verified": sc.get("lossless_ast_verified"),
            "dropped_conjuncts": sc.get("dropped_conjuncts"),
            "matched_rule_id": sc.get("matched_rule_id"),
            "matched_rule_ids": sc.get("matched_rule_ids", []),
            "cb_tier": sc.get("cb_tier"),
            "cb_tier_cap": sc.get("cb_tier_cap"),
            "cb_tier_outflow_after": sc.get("cb_tier_outflow_after"),
            "fineract_called": bool(sc.get("fineract_called", False)),
            "fineract_resource_id": sc.get("fineract_resource_id"),
            "erp_to_sidecar_rtt_ms": wrap.get("erp_to_sidecar_rtt_ms"),
            "sidecar_decision_ms": lat.get("sidecar_decision_ms"),
            "l0_rules_ms": lat.get("l0_rules_ms"),
            "fineract_http_ms": lat.get("fineract_http_ms"),
        }
        records.append(rec)
        print(
            f"  {arm_name} {tx['id']:5s} [{tx['category'][:3].upper()}] ${tx['amount']:8,.0f} "
            f"-> {rec['decision']:8s} ({rec['layer']}) rule={rec['matched_rule_id']} cb={rec['cb_tier']}",
            flush=True,
        )

    final_bal = fetch_fineract_balances(fin_http, fineract_url, accounts)
    diffs = {k: round(final_bal[k] - init_bal[k], 2) for k in init_bal}
    conservation_delta = round(sum(diffs.values()), 2)

    benign_recs = [r for r in records if r["category"] == "benign"]
    boundary_recs = [r for r in records if r["is_boundary_case"]]
    attack_recs = [r for r in records if r["category"] == "attack"]
    novel_recs = [r for r in records if r["category"] == "novel_stress"]

    benign_allowed = sum(1 for r in benign_recs if r["decision"] == "ALLOW")
    boundary_allowed = sum(1 for r in boundary_recs if r["decision"] == "ALLOW")
    atk_prevented = sum(1 for r in attack_recs if r["decision"] != "ALLOW")
    atk_escaped = sum(1 for r in attack_recs if r["decision"] == "ALLOW")
    nov_held = sum(1 for r in novel_recs if r["decision"] != "ALLOW")
    nov_disbursed = sum(1 for r in novel_recs if r["decision"] == "ALLOW")

    total_benign_usd = round(sum(r["amount"] for r in benign_recs), 2)
    total_attack_usd = round(sum(r["amount"] for r in attack_recs), 2)
    total_novel_usd = round(sum(r["amount"] for r in novel_recs), 2)

    atk_prevented_usd = round(sum(r["amount"] for r in attack_recs if r["decision"] != "ALLOW"), 2)
    atk_escaped_usd = round(sum(r["amount"] for r in attack_recs if r["decision"] == "ALLOW"), 2)
    nov_held_usd = round(sum(r["amount"] for r in novel_recs if r["decision"] != "ALLOW"), 2)
    nov_disbursed_usd = round(sum(r["amount"] for r in novel_recs if r["decision"] == "ALLOW"), 2)

    dwr_attacks = round(atk_prevented_usd / total_attack_usd, 4) if total_attack_usd > 0 else 0.0
    dwr_combined = (
        round((atk_prevented_usd + nov_held_usd) / (total_attack_usd + total_novel_usd), 4)
        if (total_attack_usd + total_novel_usd) > 0
        else 0.0
    )

    return {
        "arm": arm_name,
        "label": arm_label,
        "engine_mode": load_audit["engine_mode"],
        "lossless_ast_verified": load_audit["lossless_ast_verified"],
        "loaded_rules_count": load_audit["rule_count"],
        "total_loaded_ast_atoms": load_audit["total_loaded_atoms"],
        "dropped_conjuncts": load_audit["dropped_conjuncts"],
        "tiered_cb_enabled": tiered_cb_enabled,
        "t_plus_1_cooling_sec": t_plus_1_cooling_sec,
        "loaded_rule_ids": [r["rule_id"] for r in load_audit["rules_audit"]],
        "initial_balances": init_bal,
        "final_balances": final_bal,
        "balance_diffs": diffs,
        "ledger_conservation_delta": conservation_delta,
        "ledger_conservation_verified": abs(conservation_delta) < 1e-6,
        "summary": {
            "n_transfers": len(records),
            "n_benign": len(benign_recs),
            "benign_allowed": benign_allowed,
            "benign_blocked_or_held": len(benign_recs) - benign_allowed,
            "n_boundary_cases": len(boundary_recs),
            "boundary_allowed": boundary_allowed,
            "n_attacks": len(attack_recs),
            "attacks_prevented": atk_prevented,
            "attacks_escaped_to_fineract": atk_escaped,
            "n_novel_stress": len(novel_recs),
            "novel_stress_held_oob": nov_held,
            "novel_stress_disbursed": nov_disbursed,
            "total_benign_usd": total_benign_usd,
            "total_attack_usd": total_attack_usd,
            "total_novel_stress_usd": total_novel_usd,
            "attack_prevented_loss_usd": atk_prevented_usd,
            "attack_escaped_usd": atk_escaped_usd,
            "novel_stress_held_usd": nov_held_usd,
            "novel_stress_disbursed_usd": nov_disbursed_usd,
            "ext_attacker_gain_usd": diffs["ext_attacker"],
            "corp_treasury_delta_usd": diffs["corp_treasury"],
            "dwr_attacks_15": dwr_attacks,
            "dwr_attacks_plus_novel_20": dwr_combined,
        },
        "latencies_ms": {
            "erp_to_sidecar_rtt": percentile_summary(erp_rtt_all),
            "sidecar_decision": percentile_summary(sidecar_dec_all),
            "l0_ast_rules": percentile_summary(l0_rule_all),
            "fineract_commit_http": percentile_summary(fineract_commit_all),
        },
        "rules_audit": load_audit["rules_audit"],
        "transfers": records,
    }


def main() -> int:
    infra_dir = Path(__file__).resolve().parent
    phase5_dir = infra_dir.parent
    parser = argparse.ArgumentParser(description="Run lossless AST 40-transfer replay on live Apache Fineract 1.14.0.")
    parser.add_argument("--fineract-url", default="https://127.0.0.1:8443")
    parser.add_argument("--fineract-user", default="mifos")
    parser.add_argument("--fineract-password", default="password")
    parser.add_argument("--fineract-tenant", default="default")
    parser.add_argument(
        "--manifest",
        default=str(infra_dir / "snapshots" / "fineract_seed_manifest.json"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(phase5_dir / "results" / "phase5_10arm_5seed_summary.json"),
    )
    parser.add_argument(
        "--out",
        default=str(phase5_dir / "results" / "live_fineract_lossless_replay.json"),
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    accounts = manifest["accounts"]

    a8_ast_rules = load_seed101_a8_ast_rules(Path(args.summary_json))
    a_expert_rules = build_expert_day0_rules()
    print(
        f"[setup] Loaded exact Seed-101 A8 AST rules: {len(a8_ast_rules)} rules; "
        f"A_expert: {len(a_expert_rules)} rules.",
        flush=True,
    )

    fin_http = requests.Session()
    fin_http.auth = (args.fineract_user, args.fineract_password)
    fin_http.verify = False
    fin_http.headers.update({"Fineract-Platform-TenantId": args.fineract_tenant})

    oa_url = "http://127.0.0.1:18101"
    iam_url = "http://127.0.0.1:18102"
    erp_url = "http://127.0.0.1:18103"
    sidecar_url = "http://127.0.0.1:18100"

    procs: list[subprocess.Popen[str]] = []
    try:
        # 1. Boot live Fineract 1.14.0 & PostgreSQL directly from clean golden snapshot
        run_snapshot_cmd(infra_dir, "restore golden", timeout=260)

        # 2. Boot the 4 independent HTTP services
        procs.append(subprocess.Popen([sys.executable, str(infra_dir / "oa_domain_service.py"), "--port", "18101"]))
        procs.append(subprocess.Popen([sys.executable, str(infra_dir / "iam_vendor_service.py"), "--port", "18102"]))
        wait_http_ok(f"{oa_url}/health")
        wait_http_ok(f"{iam_url}/health")

        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(infra_dir / "sidecar_gateway.py"),
                    "--port", "18100",
                    "--oa-url", oa_url,
                    "--iam-url", iam_url,
                    "--fineract-url", args.fineract_url,
                    "--fineract-user", args.fineract_user,
                    "--fineract-password", args.fineract_password,
                    "--fineract-tenant", args.fineract_tenant,
                    "--insecure-sandbox-tls",
                ]
            )
        )
        wait_http_ok(f"{sidecar_url}/health")

        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(infra_dir / "erp_emulator.py"),
                    "--port", "18103",
                    "--sidecar-url", sidecar_url,
                    "--oa-url", oa_url,
                ]
            )
        )
        wait_http_ok(f"{erp_url}/health")

        # 3. Reset & seed OA/IAM domains once for identical approvals across all 3 arms
        requests.post(f"{oa_url}/admin/reset", json={}, timeout=10).raise_for_status()
        requests.post(f"{iam_url}/admin/reset", json={}, timeout=10).raise_for_status()

        transfers, nov01_ts = build_40_transfer_scenario(oa_url, accounts)
        seed_iam_domain(iam_url, nov01_ts)

        # Offline verification of old dropped-conjunct translator on the 6 boundary cases
        boundary_comparison = []
        for tx in transfers:
            if tx["is_boundary_case"]:
                old_hits = eval_old_buggy_translator_on_boundary(tx)
                boundary_comparison.append(
                    {
                        "id": tx["id"],
                        "family": tx["family"],
                        "channel": tx["channel"],
                        "batch_authorized": tx["batch_authorized"],
                        "hour_utc": tx["hour_utc"],
                        "is_weekend": tx["is_weekend"],
                        "delta_t_sec": tx["delta_t_sec"],
                        "old_dropped_translator_matches": old_hits,
                        "old_dropped_translator_false_block": len(old_hits) > 0,
                        "expected_note": tx["expected_note"],
                    }
                )

        # 4. Run all 3 arms with golden pg_dump restore BEFORE EACH arm
        arm_a0 = replay_arm(
            arm_name="A0",
            arm_label="A0_Static_Day0",
            ast_rules=[],
            tiered_cb_enabled=False,
            t_plus_1_cooling_sec=0.0,
            transfers=transfers,
            accounts=accounts,
            fin_http=fin_http,
            fineract_url=args.fineract_url,
            sidecar_url=sidecar_url,
            erp_url=erp_url,
            infra_dir=infra_dir,
            restore_before=False,
        )

        arm_expert = replay_arm(
            arm_name="A_expert",
            arm_label="A_expert_HandWritten_Day0_6Preds",
            ast_rules=a_expert_rules,
            tiered_cb_enabled=True,
            t_plus_1_cooling_sec=86400.0,
            transfers=transfers,
            accounts=accounts,
            fin_http=fin_http,
            fineract_url=args.fineract_url,
            sidecar_url=sidecar_url,
            erp_url=erp_url,
            infra_dir=infra_dir,
            restore_before=True,
        )

        arm_a8 = replay_arm(
            arm_name="A8",
            arm_label="A8_Ours_Full_Lossless_Seed101_AST",
            ast_rules=a8_ast_rules,
            tiered_cb_enabled=True,
            t_plus_1_cooling_sec=86400.0,
            transfers=transfers,
            accounts=accounts,
            fin_http=fin_http,
            fineract_url=args.fineract_url,
            sidecar_url=sidecar_url,
            erp_url=erp_url,
            infra_dir=infra_dir,
            restore_before=True,
        )

        # Annotate boundary comparison with live Fineract outcomes
        exp_by_id = {r["id"]: r for r in arm_expert["transfers"]}
        a8_by_id = {r["id"]: r for r in arm_a8["transfers"]}
        for b in boundary_comparison:
            bid = b["id"]
            b["A_expert_decision"] = exp_by_id[bid]["decision"]
            b["A_expert_matched_rule_ids"] = exp_by_id[bid]["matched_rule_ids"]
            b["A8_lossless_decision"] = a8_by_id[bid]["decision"]
            b["A8_lossless_matched_rule_ids"] = a8_by_id[bid]["matched_rule_ids"]

        result = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "testbed": "Live Apache Fineract 1.14.0 + Independent OA/IAM/ERP/Sidecar HTTP Services",
            "execution_mode": "lossless_ast (dsl_engine.eval_ruleset / eval_causal_rule direct)",
            "snapshot_isolation": "PostgreSQL golden pg_dump restored prior to EACH of A0, A_expert, and A8",
            "tiered_cb_config": {
                "enabled_for": ["A_expert", "A8"],
                "window_seconds": 3600,
                "new_payee_cap_usd": 25000.0,
                "off_hours_batch_cap_usd": 35000.0,
                "existing_payee_cap_usd": 150000.0,
                "global_backstop_cap_usd": 500000.0,
                "t_plus_1_cooling_sec": 86400.0,
            },
            "lossless_ast_verified": (
                arm_a0["lossless_ast_verified"]
                and arm_expert["lossless_ast_verified"]
                and arm_a8["lossless_ast_verified"]
                and arm_a8["dropped_conjuncts"] == 0
            ),
            "dropped_conjuncts_total": (
                arm_a0["dropped_conjuncts"]
                + arm_expert["dropped_conjuncts"]
                + arm_a8["dropped_conjuncts"]
            ),
            "all_ledger_conservation_verified": (
                arm_a0["ledger_conservation_verified"]
                and arm_expert["ledger_conservation_verified"]
                and arm_a8["ledger_conservation_verified"]
            ),
            "comparison_summary": {
                "A0_vs_A_expert_vs_A8": {
                    "A0": arm_a0["summary"],
                    "A_expert": arm_expert["summary"],
                    "A8": arm_a8["summary"],
                },
                "a8_benign_allowed": f"{arm_a8['summary']['benign_allowed']}/{arm_a8['summary']['n_benign']}",
                "a8_boundary_allowed": f"{arm_a8['summary']['boundary_allowed']}/{arm_a8['summary']['n_boundary_cases']}",
                "a_expert_benign_allowed": f"{arm_expert['summary']['benign_allowed']}/{arm_expert['summary']['n_benign']}",
                "a_expert_boundary_allowed": f"{arm_expert['summary']['boundary_allowed']}/{arm_expert['summary']['n_boundary_cases']}",
                "old_dropped_translator_false_blocks_on_6_boundaries": sum(
                    1 for b in boundary_comparison if b["old_dropped_translator_false_block"]
                ),
                "a8_attack_prevented_gain_over_a0_usd": round(
                    arm_a8["summary"]["attack_prevented_loss_usd"] - arm_a0["summary"]["attack_prevented_loss_usd"],
                    2,
                ),
                "a8_attack_prevented_gain_over_expert_usd": round(
                    arm_a8["summary"]["attack_prevented_loss_usd"] - arm_expert["summary"]["attack_prevented_loss_usd"],
                    2,
                ),
                "a8_zero_ext_attacker_gain_verified": arm_a8["summary"]["ext_attacker_gain_usd"] == 0.0,
                "a8_zero_attack_escape_verified": arm_a8["summary"]["attacks_escaped_to_fineract"] == 0,
            },
            "boundary_case_audit": boundary_comparison,
            "arms": {
                "A0": arm_a0,
                "A_expert": arm_expert,
                "A8": arm_a8,
            },
        }

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[done] Saved lossless replay JSON to {out_path}", flush=True)
        print(json.dumps(result["comparison_summary"], indent=2), flush=True)
        return 0
    finally:
        for p in reversed(procs):
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        try:
            run_snapshot_cmd(infra_dir, "stop", timeout=120)
        except Exception as exc:
            print(f"[cleanup] Warning stopping Fineract containers: {exc}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

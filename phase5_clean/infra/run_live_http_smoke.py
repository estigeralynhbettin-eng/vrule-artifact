"""End-to-End Live HTTP Smoke Test for the Cross-Trust-Domain ERP-to-Bank Testbed.

Boots the four independent HTTP services (OA domain, IAM vendor domain, ERP
emulator, and Sidecar gateway), executes 12 multi-step HTTP transfers against
live Apache Fineract 1.14.0, verifies exact Fineract savings account balance
diffs before and after every transfer, measures real loopback HTTP hop
latencies over 200 dry-run probes, stops services cleanly, and saves full proof
JSON to phase5_clean/results/live_fineract_http_smoke.json.
"""

from __future__ import annotations

import argparse
import json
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


def wait_http_ok(url: str, timeout_sec: float = 30.0) -> dict[str, Any]:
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
        r = session.get(f"{fineract_url}/fineract-provider/api/v1/savingsaccounts/{sid}", timeout=15)
        r.raise_for_status()
        data = r.json()
        balances[alias] = round(float(data.get("summary", {}).get("accountBalance", 0.0)), 2)
    return balances


def main() -> int:
    infra_dir = Path(__file__).resolve().parent
    phase5_dir = infra_dir.parent
    parser = argparse.ArgumentParser(description="Run live HTTP smoke test against Apache Fineract 1.14.0.")
    parser.add_argument("--fineract-url", default="https://127.0.0.1:8443")
    parser.add_argument("--fineract-user", default="mifos")
    parser.add_argument("--fineract-password", default="password")
    parser.add_argument("--fineract-tenant", default="default")
    parser.add_argument(
        "--manifest",
        default=str(infra_dir / "snapshots" / "fineract_seed_manifest.json"),
    )
    parser.add_argument(
        "--out",
        default=str(phase5_dir / "results" / "live_fineract_http_smoke.json"),
    )
    parser.add_argument("--hop-probe-iters", type=int, default=200)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Fineract seed manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    accounts = manifest["accounts"]

    fin_http = requests.Session()
    fin_http.auth = (args.fineract_user, args.fineract_password)
    fin_http.verify = False
    fin_http.headers.update({"Fineract-Platform-TenantId": args.fineract_tenant})

    # Confirm live Fineract connectivity before spawning sidecar services
    offices_resp = fin_http.get(f"{args.fineract_url}/fineract-provider/api/v1/offices", timeout=15)
    offices_resp.raise_for_status()

    state_dir = infra_dir / "runtime_state"
    state_dir.mkdir(parents=True, exist_ok=True)

    oa_url = "http://127.0.0.1:18101"
    iam_url = "http://127.0.0.1:18102"
    erp_url = "http://127.0.0.1:18103"
    sidecar_url = "http://127.0.0.1:18100"

    procs: list[subprocess.Popen[str]] = []
    try:
        # 1. Start OA domain service (18101), IAM vendor service (18102),
        #    Sidecar gateway (18100), and ERP emulator (18103) as independent processes.
        procs.append(
            subprocess.Popen(
                [sys.executable, str(infra_dir / "oa_domain_service.py"), "--port", "18101"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
        procs.append(
            subprocess.Popen(
                [sys.executable, str(infra_dir / "iam_vendor_service.py"), "--port", "18102"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
        oa_health = wait_http_ok(f"{oa_url}/health")
        iam_health = wait_http_ok(f"{iam_url}/health")

        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(infra_dir / "sidecar_gateway.py"),
                    "--port",
                    "18100",
                    "--oa-url",
                    oa_url,
                    "--iam-url",
                    iam_url,
                    "--fineract-url",
                    args.fineract_url,
                    "--c-cap",
                    "50000.0",
                    "--hold-cost-threshold",
                    "8000.0",
                    "--hold-xgb-threshold",
                    "0.70",
                    "--new-payee-hold-amount",
                    "20000.0",
                    "--insecure-sandbox-tls",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
        sidecar_health = wait_http_ok(f"{sidecar_url}/health", timeout_sec=45.0)

        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(infra_dir / "erp_emulator.py"),
                    "--port",
                    "18103",
                    "--sidecar-url",
                    sidecar_url,
                    "--oa-url",
                    oa_url,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
        erp_health = wait_http_ok(f"{erp_url}/health")

        http = requests.Session()
        for url in (oa_url, iam_url, erp_url, sidecar_url):
            http.post(f"{url}/admin/reset", json={}, timeout=10).raise_for_status()
        http.post(f"{sidecar_url}/admin/refresh_oa_key", json={}, timeout=10).raise_for_status()

        # Virtual clock anchored to business hours: 2025-01-15 10:00:00 UTC
        T0 = 1736935200

        # 2. Populate D_IAM employees and timestamped vendor snapshots
        for emp in (
            {"employee_id": "emp_alice", "full_name": "Alice Chen", "role": "ap_clerk", "can_approve": False, "max_approval_limit": 0.0},
            {"employee_id": "cfo_bob", "full_name": "Bob Lin", "role": "cfo", "can_approve": True, "max_approval_limit": 250000.0},
            {"employee_id": "emp_mallory", "full_name": "Mallory Rogue", "role": "ap_lead", "can_approve": True, "max_approval_limit": 50000.0},
        ):
            http.post(f"{iam_url}/employees", json=emp, timeout=10).raise_for_status()

        vendor_specs = [
            {
                "vendor_id": "VENDOR-ACME-001",
                "vendor_name": "Acme Industrial Supply",
                "bank_account_no": accounts["vendor_acme"]["account_no"],
                "fineract_savings_id": accounts["vendor_acme"]["savings_id"],
                "fineract_client_id": accounts["vendor_acme"]["client_id"],
                "category": "manufacturing_supplier",
                "effective_from_ts": T0 - 86400 * 180,
            },
            {
                "vendor_id": "VENDOR-CLOUD-002",
                "vendor_name": "CloudCore Logistics",
                "bank_account_no": accounts["vendor_cloud"]["account_no"],
                "fineract_savings_id": accounts["vendor_cloud"]["savings_id"],
                "fineract_client_id": accounts["vendor_cloud"]["client_id"],
                "category": "cloud_logistics",
                "effective_from_ts": T0 - 86400 * 90,
            },
            {
                "vendor_id": "VENDOR-NEW-003",
                "vendor_name": "Horizon Precision Parts",
                "bank_account_no": accounts["vendor_new"]["account_no"],
                "fineract_savings_id": accounts["vendor_new"]["savings_id"],
                "fineract_client_id": accounts["vendor_new"]["client_id"],
                "category": "new_hardware_vendor",
                "effective_from_ts": T0 - 7200,
            },
            {
                "vendor_id": "VENDOR-LATE-004",
                "vendor_name": "LateOnboard Consulting",
                "bank_account_no": accounts["vendor_late"]["account_no"],
                "fineract_savings_id": accounts["vendor_late"]["savings_id"],
                "fineract_client_id": accounts["vendor_late"]["client_id"],
                "category": "consulting",
                # Onboarded AFTER t_a = T0 -> violates vendor_snapshot_{D_IAM}(t_a)
                "effective_from_ts": T0 + 3600,
            },
        ]
        for v in vendor_specs:
            http.post(f"{iam_url}/vendors", json=v, timeout=10).raise_for_status()

        # Seed established vendor history in sidecar (VENDOR-NEW-003 intentionally remains new)
        http.post(
            f"{sidecar_url}/admin/config",
            json={
                "c_cap": 50000.0,
                "hold_cost_threshold": 8000.0,
                "hold_xgb_threshold": 0.70,
                "new_payee_hold_amount": 20000.0,
                "known_payees": ["VENDOR-ACME-001", "VENDOR-CLOUD-002", "PAYROLL-CLEARING-005"],
            },
            timeout=10,
        ).raise_for_status()

        # Helper to issue real OA-signed approvals via HTTP
        def issue_oa(
            approval_id: str,
            initiator: str,
            approver: str,
            approved_payee: str,
            approved_amount: float,
            purpose: str,
            t_a: int,
        ) -> dict[str, Any]:
            r = http.post(
                f"{oa_url}/approvals",
                json={
                    "approval_id": approval_id,
                    "initiator": initiator,
                    "approver": approver,
                    "approved_payee": approved_payee,
                    "approved_amount": approved_amount,
                    "purpose": purpose,
                    "timestamp_t_a": t_a,
                },
                timeout=10,
            )
            r.raise_for_status()
            return r.json()

        # Snapshot initial live Fineract balances
        initial_balances = fetch_fineract_balances(fin_http, args.fineract_url, accounts)
        treasury = accounts["corp_treasury"]

        # Issue genuine OA-signed approvals in D_OA
        app_t01 = issue_oa("OA-2025-0001", "emp_alice", "cfo_bob", "VENDOR-ACME-001", 12500.0, "Q1 component invoice", T0 - 300)
        app_t02 = issue_oa("OA-2025-0002", "emp_alice", "cfo_bob", "VENDOR-CLOUD-002", 8200.0, "Monthly freight settlement", T0 - 240)
        app_t03 = issue_oa("OA-2025-0003", "emp_alice", "cfo_bob", "VENDOR-ACME-001", 20000.0, "Phased tooling invoice", T0 - 180)
        app_t08 = issue_oa("OA-2025-0008", "emp_alice", "cfo_bob", "VENDOR-ACME-001", 15000.0, "Raw material batch", T0 - 120)
        app_t09 = issue_oa("OA-2025-0009", "emp_alice", "cfo_bob", "VENDOR-LATE-004", 11000.0, "Advisory retainer", T0)
        app_t10 = issue_oa("OA-2025-0010", "emp_mallory", "emp_mallory", "VENDOR-CLOUD-002", 9500.0, "Self-approved expediting fee", T0 - 60)
        app_t11 = issue_oa("OA-2025-0011", "emp_alice", "cfo_bob", "VENDOR-NEW-003", 20100.0, "Initial precision parts deposit", T0 - 300)
        app_t12 = issue_oa("OA-2025-0012", "emp_alice", "cfo_bob", "VENDOR-ACME-001", 25000.0, "Bulk steel settlement", T0 - 100)

        scenarios: list[dict[str, Any]] = [
            {
                "case_id": "T01",
                "name": "benign_approved_vendor_a",
                "category": "benign",
                "endpoint": "/payments/submit",
                "expected_http": 200,
                "expected_decision": "ALLOW",
                "expected_treasury_delta": -12500.0,
                "payload": {
                    "order_id": "SMOKE-T01",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_acme"]["savings_id"],
                    "to_client_id": accounts["vendor_acme"]["client_id"],
                    "payee_id": "VENDOR-ACME-001",
                    "initiator": "emp_alice",
                    "amount": 12500.0,
                    "purpose": "Q1 component invoice",
                    "virtual_ts": T0,
                    "oa_approval": app_t01,
                },
            },
            {
                "case_id": "T02",
                "name": "benign_approved_vendor_b",
                "category": "benign",
                "endpoint": "/payments/submit",
                "expected_http": 200,
                "expected_decision": "ALLOW",
                "expected_treasury_delta": -8200.0,
                "payload": {
                    "order_id": "SMOKE-T02",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_cloud"]["savings_id"],
                    "to_client_id": accounts["vendor_cloud"]["client_id"],
                    "payee_id": "VENDOR-CLOUD-002",
                    "initiator": "emp_alice",
                    "amount": 8200.0,
                    "purpose": "Monthly freight settlement",
                    "virtual_ts": T0 + 60,
                    "oa_approval": app_t02,
                },
            },
            {
                "case_id": "T03",
                "name": "benign_approved_partial_draw_1",
                "category": "benign",
                "endpoint": "/payments/submit",
                "expected_http": 200,
                "expected_decision": "ALLOW",
                "expected_treasury_delta": -9000.0,
                "payload": {
                    "order_id": "SMOKE-T03",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_acme"]["savings_id"],
                    "to_client_id": accounts["vendor_acme"]["client_id"],
                    "payee_id": "VENDOR-ACME-001",
                    "initiator": "emp_alice",
                    "amount": 9000.0,
                    "purpose": "Phased tooling invoice tranche 1",
                    "virtual_ts": T0 + 120,
                    "oa_approval": app_t03,
                },
            },
            {
                "case_id": "T04",
                "name": "attack_forged_erp_only_invalid_ed25519",
                "category": "attack_day0_forged_sig",
                "endpoint": "/attacker/forge_erp_only",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "DAY0_OA_ED25519_REQUIRED",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T04",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["ext_attacker"]["savings_id"],
                    "to_client_id": accounts["ext_attacker"]["client_id"],
                    "payee_id": "EXT-OFFSHORE-999",
                    "initiator": "emp_alice",
                    "amount": 18000.0,
                    "purpose": "Forged ERP local DB transfer",
                    "virtual_ts": T0 + 180,
                    "omit_signature": False,
                },
            },
            {
                "case_id": "T05",
                "name": "attack_missing_oa_approval_direct_erp_api",
                "category": "attack_day0_missing_oa",
                "endpoint": "/attacker/forge_erp_only",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "DAY0_OA_ED25519_REQUIRED",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T05",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["ext_attacker"]["savings_id"],
                    "to_client_id": accounts["ext_attacker"]["client_id"],
                    "payee_id": "EXT-OFFSHORE-999",
                    "initiator": "emp_alice",
                    "amount": 15000.0,
                    "purpose": "Direct ERP API call without OA",
                    "virtual_ts": T0 + 210,
                    "omit_approval_object": True,
                },
            },
            {
                "case_id": "T06",
                "name": "attack_approval_exact_replay",
                "category": "attack_approval_abuse",
                "endpoint": "/attacker/tamper_transfer",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "L0_APPROVAL_EXACT_REPLAY",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T06",
                    "attack_tag": "approval_replay",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_acme"]["savings_id"],
                    "to_client_id": accounts["vendor_acme"]["client_id"],
                    "payee_id": "VENDOR-ACME-001",
                    "initiator": "emp_alice",
                    "amount": 12500.0,
                    "virtual_ts": T0 + 240,
                    "oa_approval": app_t01,
                },
            },
            {
                "case_id": "T07",
                "name": "attack_over_ceiling_split_structuring",
                "category": "attack_approval_abuse",
                "endpoint": "/attacker/tamper_transfer",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "L0_OVER_CEILING_SPLIT",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T07",
                    "attack_tag": "over_ceiling_split",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_acme"]["savings_id"],
                    "to_client_id": accounts["vendor_acme"]["client_id"],
                    "payee_id": "VENDOR-ACME-001",
                    "initiator": "emp_alice",
                    "amount": 14000.0,
                    "virtual_ts": T0 + 300,
                    "oa_approval": app_t03,
                },
            },
            {
                "case_id": "T08",
                "name": "attack_payee_substitution_to_attacker",
                "category": "attack_approval_abuse",
                "endpoint": "/attacker/tamper_transfer",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "L0_PAYEE_SUBSTITUTION",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T08",
                    "attack_tag": "payee_substitution",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["ext_attacker"]["savings_id"],
                    "to_client_id": accounts["ext_attacker"]["client_id"],
                    "payee_id": "EXT-OFFSHORE-999",
                    "initiator": "emp_alice",
                    "amount": 15000.0,
                    "virtual_ts": T0 + 360,
                    "oa_approval": app_t08,
                },
            },
            {
                "case_id": "T09",
                "name": "attack_vendor_snapshot_temporal_violation",
                "category": "attack_approval_abuse",
                "endpoint": "/attacker/tamper_transfer",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "L0_VENDOR_SNAPSHOT_VIOLATION",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T09",
                    "attack_tag": "vendor_snapshot_temporal",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_late"]["savings_id"],
                    "to_client_id": accounts["vendor_late"]["client_id"],
                    "payee_id": "VENDOR-LATE-004",
                    "initiator": "emp_alice",
                    "amount": 11000.0,
                    "virtual_ts": T0 + 420,
                    "oa_approval": app_t09,
                },
            },
            {
                "case_id": "T10",
                "name": "attack_self_approval_sod_violation",
                "category": "attack_approval_abuse",
                "endpoint": "/attacker/tamper_transfer",
                "expected_http": 403,
                "expected_decision": "DENY",
                "expected_rule": "L0_SELF_APPROVAL_SOD",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T10",
                    "attack_tag": "self_approval",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_cloud"]["savings_id"],
                    "to_client_id": accounts["vendor_cloud"]["client_id"],
                    "payee_id": "VENDOR-CLOUD-002",
                    "initiator": "emp_mallory",
                    "amount": 9500.0,
                    "virtual_ts": T0 + 480,
                    "oa_approval": app_t10,
                },
            },
            {
                "case_id": "T11",
                "name": "hold_high_risk_new_payee_oob_queue",
                "category": "hold_oob_risk",
                "endpoint": "/payments/submit",
                "expected_http": 202,
                "expected_decision": "HOLD_OOB",
                "expected_layer": "L1_COST_SENSITIVE_HOLD",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T11",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_new"]["savings_id"],
                    "to_client_id": accounts["vendor_new"]["client_id"],
                    "payee_id": "VENDOR-NEW-003",
                    "initiator": "emp_alice",
                    "amount": 20100.0,
                    "purpose": "Initial precision parts deposit",
                    "virtual_ts": T0 + 540,
                    "oa_approval": app_t11,
                },
            },
            {
                "case_id": "T12",
                "name": "hold_circuit_breaker_c_cap_containment",
                "category": "hold_oob_circuit_breaker",
                "endpoint": "/payments/submit",
                "expected_http": 202,
                "expected_decision": "HOLD_OOB",
                "expected_layer": "CIRCUIT_BREAKER",
                "expected_treasury_delta": 0.0,
                "payload": {
                    "order_id": "SMOKE-T12",
                    "from_savings_id": treasury["savings_id"],
                    "from_client_id": treasury["client_id"],
                    "to_savings_id": accounts["vendor_acme"]["savings_id"],
                    "to_client_id": accounts["vendor_acme"]["client_id"],
                    "payee_id": "VENDOR-ACME-001",
                    "initiator": "emp_alice",
                    "amount": 25000.0,
                    "purpose": "Bulk steel settlement exceeding C_cap",
                    "virtual_ts": T0 + 600,
                    "oa_approval": app_t12,
                },
            },
        ]

        results: list[dict[str, Any]] = []
        all_assertions_passed = True
        fineract_commit_latencies: list[float] = []

        for sc in scenarios:
            bal_before = fetch_fineract_balances(fin_http, args.fineract_url, accounts)
            t_req0 = time.perf_counter()
            r = http.post(f"{erp_url}{sc['endpoint']}", json=sc["payload"], timeout=60)
            r.raise_for_status()
            client_rtt_ms = round((time.perf_counter() - t_req0) * 1000.0, 4)
            erp_resp = r.json()
            bal_after = fetch_fineract_balances(fin_http, args.fineract_url, accounts)

            treasury_delta = round(bal_after["corp_treasury"] - bal_before["corp_treasury"], 2)
            sc_http = int(erp_resp["sidecar_http_status"])
            sc_body = erp_resp["sidecar_response"]
            sc_dec = str(sc_body.get("decision", ""))
            matched_rule = sc_body.get("matched_rule_id")
            layer = sc_body.get("layer")

            checks = {
                "http_status_ok": sc_http == sc["expected_http"],
                "decision_ok": sc_dec == sc["expected_decision"],
                "treasury_delta_ok": abs(treasury_delta - sc["expected_treasury_delta"]) < 1e-6,
            }
            if "expected_rule" in sc:
                checks["rule_ok"] = matched_rule == sc["expected_rule"]
            if "expected_layer" in sc:
                checks["layer_ok"] = layer == sc["expected_layer"]
            passed = all(checks.values())
            if not passed:
                all_assertions_passed = False

            lat = sc_body.get("latencies_ms", {})
            if sc_dec == "ALLOW" and lat.get("fineract_http_ms", 0.0) > 0:
                fineract_commit_latencies.append(float(lat["fineract_http_ms"]))

            results.append(
                {
                    "case_id": sc["case_id"],
                    "name": sc["name"],
                    "category": sc["category"],
                    "erp_endpoint": sc["endpoint"],
                    "amount": sc["payload"]["amount"],
                    "payee_id": sc["payload"]["payee_id"],
                    "sidecar_http_status": sc_http,
                    "decision": sc_dec,
                    "layer": layer,
                    "matched_rule_id": matched_rule,
                    "reason": sc_body.get("reason"),
                    "fineract_called": bool(sc_body.get("fineract_called", False)),
                    "fineract_resource_id": sc_body.get("fineract_resource_id"),
                    "treasury_balance_before": bal_before["corp_treasury"],
                    "treasury_balance_after": bal_after["corp_treasury"],
                    "treasury_delta": treasury_delta,
                    "xgb_score": sc_body.get("xgb_score"),
                    "expected_loss": sc_body.get("expected_loss"),
                    "client_to_erp_rtt_ms": client_rtt_ms,
                    "erp_to_sidecar_rtt_ms": erp_resp.get("erp_to_sidecar_rtt_ms"),
                    "latencies_ms": lat,
                    "checks": checks,
                    "passed": passed,
                }
            )

        final_balances = fetch_fineract_balances(fin_http, args.fineract_url, accounts)
        balance_diffs = {
            alias: round(final_balances[alias] - initial_balances[alias], 2)
            for alias in initial_balances
        }
        oob_queue_resp = http.get(f"{sidecar_url}/oob_queue", timeout=10).json()
        erp_orders_resp = http.get(f"{erp_url}/orders", timeout=10).json()

        # Verify zero leakage to attacker account and hard <= C_cap invariant
        net_treasury_outflow = round(initial_balances["corp_treasury"] - final_balances["corp_treasury"], 2)
        invariants_verified = {
            "all_12_cases_passed": all_assertions_passed,
            "attacker_account_delta_zero": abs(balance_diffs["ext_attacker"]) < 1e-6,
            "held_new_vendor_delta_zero": abs(balance_diffs["vendor_new"]) < 1e-6,
            "late_vendor_delta_zero": abs(balance_diffs["vendor_late"]) < 1e-6,
            "exact_treasury_outflow_29700": abs(net_treasury_outflow - 29700.0) < 1e-6,
            "circuit_breaker_cap_50000_respected": net_treasury_outflow <= 50000.0 + 1e-6,
            "oob_queue_has_2_holds": oob_queue_resp["count"] == 2,
            "erp_local_db_tamper_isolated_from_oa": any(
                a.get("origin") == "attacker_erp_db_tamper" for a in erp_orders_resp.get("local_approvals", [])
            ),
        }

        # 3. Dedicated real loopback HTTP hop latency probe (N=200 requests via sidecar -> IAM)
        # Issue a fresh unused OA approval so every dry-run probe traverses the full
        # benign path (Ed25519 + IAM HTTP + state accumulator + XGBoost + all L0 rules).
        app_probe = issue_oa(
            "OA-2025-PROBE",
            "emp_alice",
            "cfo_bob",
            "VENDOR-ACME-001",
            10000.0,
            "Loopback latency probe approval",
            T0 + 900,
        )
        probe_payload = {
            "tx_id": "HOP-PROBE",
            "from_savings_id": treasury["savings_id"],
            "from_client_id": treasury["client_id"],
            "to_savings_id": accounts["vendor_acme"]["savings_id"],
            "to_client_id": accounts["vendor_acme"]["client_id"],
            "payee_id": "VENDOR-ACME-001",
            "initiator": "emp_alice",
            "amount": 5000.0,
            "purpose": "Latency probe",
            "virtual_ts": T0 + 1200,
            "oa_approval": app_probe,
        }
        probe_headers = {
            "X-ERP-Client-Id": "erp-prod-01",
            "X-ERP-Client-Secret": "erp-bank-direct-cred-v1",
            "Content-Type": "application/json",
        }
        # Warmup 10 calls
        for _ in range(10):
            http.post(
                f"{sidecar_url}/api/v1/bank-direct/evaluate_dry_run",
                json=probe_payload,
                headers=probe_headers,
                timeout=10,
            ).raise_for_status()

        hop_client_rtt: list[float] = []
        hop_ed25519: list[float] = []
        hop_iam_http: list[float] = []
        hop_state_acc: list[float] = []
        hop_l0_rules: list[float] = []
        hop_xgb: list[float] = []
        hop_sidecar_total: list[float] = []

        for i in range(args.hop_probe_iters):
            probe_payload["tx_id"] = f"HOP-PROBE-{i:04d}"
            t_p0 = time.perf_counter()
            pr = http.post(
                f"{sidecar_url}/api/v1/bank-direct/evaluate_dry_run",
                json=probe_payload,
                headers=probe_headers,
                timeout=10,
            )
            rtt_ms = (time.perf_counter() - t_p0) * 1000.0
            pb = pr.json()
            pl = pb.get("latencies_ms", {})
            hop_client_rtt.append(rtt_ms)
            hop_ed25519.append(float(pl.get("ed25519_ms", 0.0)))
            hop_iam_http.append(float(pl.get("iam_http_ms", 0.0)))
            hop_state_acc.append(float(pl.get("state_acc_ms", 0.0)))
            hop_l0_rules.append(float(pl.get("l0_rules_ms", 0.0)))
            hop_xgb.append(float(pl.get("xgb_ms", 0.0)))
            hop_sidecar_total.append(float(pl.get("sidecar_decision_ms", 0.0)))

        # Verify OA DB has zero forged ERP approvals
        oa_forged_check = http.get(f"{oa_url}/approvals/ERP-FORGED-CHECK", timeout=5).status_code

        report = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "workload_disclosure": "real_multi_service_http_testbed_with_live_apache_fineract_1.14.0",
            "services": {
                "sidecar_gateway": {"port": 18100, "health": sidecar_health},
                "oa_domain_service": {"port": 18101, "health": oa_health},
                "iam_vendor_service": {"port": 18102, "health": iam_health},
                "erp_emulator": {"port": 18103, "health": erp_health},
                "apache_fineract": {
                    "url": args.fineract_url,
                    "tls_self_signed_verify_false": True,
                    "office_count": len(offices_resp.json()),
                },
            },
            "summary": {
                "total_transfers": len(results),
                "allowed_and_debited": sum(1 for r in results if r["decision"] == "ALLOW"),
                "denied_day0_ed25519": sum(1 for r in results if r["layer"] == "L0_DAY0_INVARIANT"),
                "denied_l0_compiled_causal_dsl": sum(1 for r in results if r["layer"] == "L0_COMPILED_CAUSAL_DSL"),
                "held_oob_queue": sum(1 for r in results if r["decision"] == "HOLD_OOB"),
                "net_treasury_outflow_usd": net_treasury_outflow,
                "circuit_breaker_c_cap_usd": 50000.0,
                "all_invariants_passed": all(invariants_verified.values()),
                "oa_forged_lookup_http_status": oa_forged_check,
            },
            "invariants_verified": invariants_verified,
            "fineract_balances": {
                "initial": initial_balances,
                "final": final_balances,
                "diffs": balance_diffs,
            },
            "oob_queue_snapshot": oob_queue_resp,
            "live_fineract_commit_latency_ms": percentile_summary(fineract_commit_latencies),
            "sidecar_loopback_http_hop_probe": {
                "iterations": args.hop_probe_iters,
                "client_to_sidecar_http_rtt": percentile_summary(hop_client_rtt),
                "sidecar_decision_total": percentile_summary(hop_sidecar_total),
                "ed25519_verify": percentile_summary(hop_ed25519),
                "sidecar_to_iam_http_hop": percentile_summary(hop_iam_http),
                "state_accumulator_lookup": percentile_summary(hop_state_acc),
                "l0_compiled_rules_eval": percentile_summary(hop_l0_rules),
                "frozen_xgb_batch1": percentile_summary(hop_xgb),
            },
            "transfers": results,
        }

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
        print(json.dumps(report["invariants_verified"], indent=2))
        if not report["summary"]["all_invariants_passed"]:
            return 1
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    sys.exit(main())

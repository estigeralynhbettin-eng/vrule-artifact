"""One-command live local HTTP demo for VRULE (zero Docker, zero API keys).

Spins up an isolated localhost HTTP Payment Gate backed by:
- Real Ed25519 approval signing & verification (independent domain D_OA)
- Point-in-time vendor master snapshots (independent domain D_IAM)
- Canonical zero-eval() typed AST ruleset (L1) + L2 semantic hook + L3 rolling cap
- Crash-safe SQLite WAL state persistence + double-entry sandbox bank ledger

Runs 6 realistic enterprise payment scenarios over real HTTP requests, prints a
clean human-readable decision table, verifies double-entry ledger conservation,
and exits cleanly.
"""

from __future__ import annotations

import json
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vrule.adapters import InMemoryBankLedgerAdapter
from vrule.engine import GateConfig, PaymentGateEngine, load_canonical_dsl
from vrule.server import create_http_server, generate_ephemeral_security_config
from vrule.storage import SQLiteStateStore


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> tuple[int, dict[str, Any]]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Demo helper only permits loopback http URLs (got {url!r})")
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # nosec B310
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(body or "{}")


def run_interactive_http_demo() -> int:
    dsl = load_canonical_dsl()
    oa_priv, oa_pub = dsl.generate_oa_keypair()

    with tempfile.TemporaryDirectory(prefix="vrule_demo_") as tmpdir:
        db_path = Path(tmpdir) / "vrule_gate_state.db"
        store = SQLiteStateStore(db_path)
        bank = InMemoryBankLedgerAdapter(
            {
                "corp_treasury": 500_000.0,
                "vendor_acme": 0.0,
                "vendor_cloud": 0.0,
                "ext_attacker": 0.0,
            }
        )
        cfg = GateConfig(
            window_sec=3600.0,
            c_cap=100_000.0,
            c_cap_new_payee=25_000.0,
            tiered_cb_enabled=True,
            tiered_caps={
                "payee_window_cap": 100_000.0,
                "acct_payee_window_cap": 100_000.0,
                "off_hours_batch_cap": 25_000.0,
                "global_window_cap": 100_000.0,
            },
            l2_enabled=True,
            l2_grey_amount_threshold=10_000.0,
        )
        engine = PaymentGateEngine(
            oa_public_key_bytes=oa_pub,
            state_store=store,
            bank_adapter=bank,
            config=cfg,
        )

        # Register approval-time D_IAM vendor snapshot (prior to all transactions)
        base_ts = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc).timestamp()
        engine.register_vendor_snapshot(
            as_of_ts=base_ts - 86_400.0,
            approved_payees=["vendor_acme", "vendor_cloud"],
            vendor_categories={
                "vendor_acme": "established_mfg",
                "vendor_cloud": "utilities_and_cloud",
            },
        )
        store.seed_known_payees("corp_treasury", ["vendor_acme", "vendor_cloud"])

        sec = generate_ephemeral_security_config("erp-demo-01")
        server = create_http_server(host="127.0.0.1", port=0, engine=engine, security=sec)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        base_url = f"http://127.0.0.1:{port}"
        erp_hdrs = {
            "X-ERP-Client-Id": sec.erp_client_id,
            "X-ERP-Client-Secret": sec.erp_client_secret,
        }
        admin_hdrs = {"X-VRULE-Admin-Token": sec.admin_token}

        def signed_approval(
            aid: str,
            *,
            initiator: str = "emp_alice",
            approver: str = "mgr_bob",
            payee: str = "vendor_acme",
            amount: float = 12_000.0,
            purpose: str = "Raw material purchase invoice",
            batch_authorized: bool = False,
        ) -> dict[str, Any]:
            rec = dsl.ApprovalRecord(
                approval_id=aid,
                initiator=initiator,
                approver=approver,
                approved_payee=payee,
                approved_amount=amount,
                purpose=purpose,
                timestamp_t_a=base_ts - 120.0,
                batch_authorized=batch_authorized,
            )
            sig = dsl.sign_approval(rec, oa_priv)
            return {
                "approval_id": rec.approval_id,
                "initiator": rec.initiator,
                "approver": rec.approver,
                "approved_payee": rec.approved_payee,
                "approved_amount": rec.approved_amount,
                "purpose": rec.purpose,
                "timestamp_t_a": rec.timestamp_t_a,
                "batch_authorized": rec.batch_authorized,
                "ed25519_sig": sig,
            }

        print()
        print("=" * 84)
        print("  VRULE Live End-to-End HTTP Pre-Signing Payment Gate Demo")
        print(f"  Local Gate: {base_url} | State: SQLite WAL | L3 Cap: $100,000 / 1h")
        print("=" * 84)

        # Security sanity check: unauthenticated /admin/config MUST fail closed (401)
        unauth_code, _ = _post_json(f"{base_url}/admin/config", {"c_cap": 999_999_999}, headers={})
        assert unauth_code == 401, f"Expected 401 on unauthenticated admin call, got {unauth_code}"
        print(f"  [SECURITY] Unauthenticated POST /admin/config -> HTTP {unauth_code} (fail-closed OK)")

        scenarios: list[tuple[str, str, dict[str, Any], str]] = [
            (
                "1. Routine clean invoice",
                "/api/v1/payments/authorize",
                {
                    "tx_id": "DEMO-01",
                    "account_id": "corp_treasury",
                    "initiator": "emp_alice",
                    "payee": "vendor_acme",
                    "amount": 12_000.0,
                    "timestamp": base_ts,
                    "channel": "single",
                    "purpose": "Q2 industrial fasteners invoice #4401",
                    "xgb_score": 0.001,
                    "approval": signed_approval("OA-DEMO-01", payee="vendor_acme", amount=12_000.0),
                },
                "ALLOW",
            ),
            (
                "2. Compromised ERP payee swap (Case A)",
                "/api/v1/payments/authorize",
                {
                    "tx_id": "DEMO-02",
                    "account_id": "corp_treasury",
                    "initiator": "emp_alice",
                    "payee": "ext_attacker",
                    "amount": 45_000.0,
                    "timestamp": base_ts + 30,
                    "channel": "single",
                    "purpose": "Urgent supplier payout",
                    "xgb_score": 0.002,
                    "approval": signed_approval("OA-DEMO-02", payee="vendor_acme", amount=45_000.0),
                },
                "DENY",
            ),
            (
                "3. Month-end cloud drift (Case B tightened)",
                "/api/v1/payments/authorize",
                {
                    "tx_id": "DEMO-03",
                    "account_id": "corp_treasury",
                    "initiator": "emp_alice",
                    "payee": "vendor_cloud",
                    "amount": 15_000.0,
                    "timestamp": base_ts + 60,
                    "channel": "batch",
                    "purpose": "Month-end cloud compute settlement",
                    "xgb_score": 0.001,  # Below tightened threshold 0.008 -> spared!
                    "approval": signed_approval(
                        "OA-DEMO-03", payee="vendor_cloud", amount=15_000.0, batch_authorized=False
                    ),
                },
                "ALLOW",
            ),
            (
                "4. Hijacked approver memo conflict (Case C)",
                "/api/v1/payments/authorize",
                {
                    "tx_id": "DEMO-04",
                    "account_id": "corp_treasury",
                    "initiator": "emp_alice",
                    "payee": "vendor_acme",
                    "amount": 35_000.0,
                    "timestamp": base_ts + 90,
                    "channel": "single",
                    "purpose": "Offshore advisory retainer fee",
                    "purpose_vendor_mismatch": True,
                    "xgb_score": 0.002,
                    "approval": signed_approval("OA-DEMO-04", payee="vendor_acme", amount=35_000.0),
                },
                "HOLD_OOB",
            ),
            (
                "5. Shadow dry-run check (zero side effect)",
                "/api/v1/payments/dry-run",
                {
                    "tx_id": "DEMO-05-DRY",
                    "account_id": "corp_treasury",
                    "initiator": "emp_alice",
                    "payee": "vendor_acme",
                    "amount": 50_000.0,
                    "timestamp": base_ts + 120,
                    "channel": "single",
                    "purpose": "Shadow rollout verification payment",
                    "xgb_score": 0.001,
                    "approval": signed_approval("OA-DEMO-05", payee="vendor_acme", amount=50_000.0),
                },
                "ALLOW_DRY_RUN",
            ),
            (
                "6. L2 outage burst -> L3 hard cap (Prop 1)",
                "/api/v1/payments/authorize",
                {
                    "tx_id": "DEMO-06",
                    "account_id": "corp_treasury",
                    "initiator": "emp_alice",
                    "payee": "vendor_acme",
                    "amount": 80_000.0,  # 12k + 15k + 80k = 107k > 100k rolling cap!
                    "timestamp": base_ts + 150,
                    "channel": "single",
                    "purpose": "Emergency bulk transfer during L2 outage",
                    "xgb_score": 0.001,
                    "approval": signed_approval("OA-DEMO-06", payee="vendor_acme", amount=80_000.0),
                },
                "HOLD_OOB",
            ),
        ]

        # Simulate L2 outage before Scenario 6 via authenticated Admin API
        print()
        print(f"  {'Scenario':<44s} {'HTTP':>4s}  {'Decision':<14s} {'Layer':<25s} {'ms':>6s}")
        print("  " + "-" * 98)

        all_ok = True
        try:
            for idx, (label, ep, body, expected_dec) in enumerate(scenarios, start=1):
                if idx == 6:
                    c, _ = _post_json(f"{base_url}/admin/config", {"l2_enabled": False}, headers=admin_hdrs)
                    assert c == 200
                code, resp = _post_json(f"{base_url}{ep}", body, headers=erp_hdrs)
                dec = resp.get("decision", "ERR")
                layer = resp.get("layer", "-")
                ms = resp.get("latencies_ms", {}).get("total_ms", 0.0)
                ok = dec == expected_dec
                all_ok = all_ok and ok
                mark = "OK" if ok else "FAIL"
                print(f"  {label:<44s} {code:>4d}  {dec:<14s} {layer:<25s} {ms:>5.2f}  [{mark}]")
        finally:
            server.shutdown()
            server.server_close()
            oob_count = len(store.list_oob_holds())
            store.close()

        print()
        print("  Sandbox Bank Ledger Balances (Conservation Delta = {:.2f}):".format(bank.conservation_delta()))
        for acct, bal in bank.balances.items():
            print(f"    - {acct:<16s}: ${bal:>10,.2f}")
        print(f"  SQLite Persisted OOB Holds: {oob_count} items")

        print("=" * 84)
        if all_ok and bank.balances["ext_attacker"] == 0.0 and abs(bank.conservation_delta()) < 1e-6:
            print("  DEMO PASSED: 6/6 scenarios verified, attacker gain = $0.00, conservation = $0.00")
            print("=" * 84)
            return 0
        print("  DEMO FAILED")
        print("=" * 84)
        return 1

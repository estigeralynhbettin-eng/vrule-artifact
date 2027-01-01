"""Security, supply-chain, persistence, and HTTP API tests for the VRULE product package."""

from __future__ import annotations

import ast
import http.client
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vrule.adapters import InMemoryBankLedgerAdapter  # noqa: E402
from vrule.engine import GateConfig, PaymentGateEngine, load_canonical_dsl  # noqa: E402
from vrule.server import ServerSecurityConfig, create_http_server  # noqa: E402
from vrule.storage import SQLiteStateStore  # noqa: E402


def _http_json(
    method: str,
    url: str,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if raw is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=raw, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8") or "{}")


def _signed_approval(dsl, priv: bytes, aid: str, payee: str, amt: float, t_a: float, batch_auth: bool = False) -> dict:
    rec = dsl.ApprovalRecord(
        approval_id=aid,
        initiator="emp_alice",
        approver="mgr_bob",
        approved_payee=payee,
        approved_amount=amt,
        purpose="Invoice settlement",
        timestamp_t_a=t_a,
        batch_authorized=batch_auth,
    )
    return {
        "approval_id": rec.approval_id,
        "initiator": rec.initiator,
        "approver": rec.approver,
        "approved_payee": rec.approved_payee,
        "approved_amount": rec.approved_amount,
        "purpose": rec.purpose,
        "timestamp_t_a": rec.timestamp_t_a,
        "batch_authorized": rec.batch_authorized,
        "ed25519_sig": dsl.sign_approval(rec, priv),
    }


def test_admin_auth_fail_closed_dos_limit_and_replay_protection(tmp_path: Path) -> None:
    dsl = load_canonical_dsl()
    priv, pub = dsl.generate_oa_keypair()
    t0 = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc).timestamp()

    store = SQLiteStateStore(tmp_path / "gate.db")
    bank = InMemoryBankLedgerAdapter({"corp_treasury": 500_000.0, "vendor_acme": 0.0, "ext_attacker": 0.0})
    engine = PaymentGateEngine(
        oa_public_key_bytes=pub,
        state_store=store,
        bank_adapter=bank,
        config=GateConfig(c_cap=100_000.0, c_cap_new_payee=50_000.0),
    )
    engine.register_vendor_snapshot(
        as_of_ts=t0 - 3600,
        approved_payees=["vendor_acme"],
        vendor_categories={"vendor_acme": "established_mfg"},
    )
    store.seed_known_payees("corp_treasury", ["vendor_acme"])

    sec = ServerSecurityConfig(
        erp_client_id="erp-test-01",
        erp_client_secret="erp-secret-very-strong-0001",
        admin_token="admin-token-very-strong-0001",
        max_body_bytes=1024 * 64,
    )
    server = create_http_server(host="127.0.0.1", port=0, engine=engine, security=sec)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    erp_hdrs = {"X-ERP-Client-Id": sec.erp_client_id, "X-ERP-Client-Secret": sec.erp_client_secret}
    admin_hdrs = {"X-VRULE-Admin-Token": sec.admin_token}

    try:
        # 1. All admin endpoints MUST reject missing or wrong tokens (401)
        for method, ep, body in [
            ("GET", "/admin/rules-audit", None),
            ("GET", "/api/v1/oob-queue", None),
            ("POST", "/admin/config", {"c_cap": 999_999_999}),
            ("POST", "/admin/rules", {"rules": []}),
            ("POST", "/admin/reset", {}),
        ]:
            code, _ = _http_json(method, base + ep, body=body, headers={})
            assert code == 401, f"{method} {ep} must fail closed without admin token"
            code_bad, _ = _http_json(method, base + ep, body=body, headers={"X-VRULE-Admin-Token": "wrong"})
            assert code_bad == 401

        # Authenticated admin audit succeeds
        code_ok, audit = _http_json("GET", base + "/admin/rules-audit", headers=admin_hdrs)
        assert code_ok == 200 and audit["zero_eval_verified"] is True

        # 2. Invalid ERP secret is rejected (401)
        code_erp, _ = _http_json(
            "POST",
            base + "/api/v1/payments/authorize",
            body={"tx_id": "t-bad"},
            headers={"X-ERP-Client-Id": "erp-test-01", "X-ERP-Client-Secret": "wrong-secret"},
        )
        assert code_erp == 401

        # 3. Oversized payload (Content-Length > max_body_bytes) rejected with 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/api/v1/payments/dry-run")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(sec.max_body_bytes + 500))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        conn.close()

        # 4. Dry-run executes checks without calling bank or mutating rolling window
        payload = {
            "tx_id": "TX-DRY-1",
            "account_id": "corp_treasury",
            "initiator": "emp_alice",
            "payee": "vendor_acme",
            "amount": 60_000.0,
            "timestamp": t0,
            "channel": "single",
            "approval": _signed_approval(dsl, priv, "OA-DRY-1", "vendor_acme", 60_000.0, t0 - 60),
        }
        code_dry, resp_dry = _http_json("POST", base + "/api/v1/payments/dry-run", body=payload, headers=erp_hdrs)
        assert code_dry == 200
        assert resp_dry["decision"] == "ALLOW_DRY_RUN"
        assert resp_dry["bank_called"] is False
        assert bank.balances["vendor_acme"] == 0.0

        # 5. Replay protection: duplicate X-Request-Nonce rejected with HTTP 409
        nonce_hdrs = {
            **erp_hdrs,
            "X-Request-Nonce": "unique-nonce-abc-123",
            "X-Request-Timestamp": str(int(time.time())),
        }
        c1, _ = _http_json("POST", base + "/api/v1/payments/dry-run", body=payload, headers=nonce_hdrs)
        c2, r2 = _http_json("POST", base + "/api/v1/payments/dry-run", body=payload, headers=nonce_hdrs)
        assert c1 == 200
        assert c2 == 409 and r2["error"] == "replay_rejected"

        # 6. Malicious stage-crossing L1 rule is rejected at /admin/rules (HTTP 400)
        bad_rule = {
            "rules": [
                {
                    "rule_id": "BAD-STAGE-LEAK",
                    "stage": "L0_PRE_L1",
                    "action": "DENY",
                    "expr": {
                        "op": "ATOM",
                        "predicate": "bool_flag",
                        "params": {"field": "purpose_vendor_mismatch", "expected": True},
                    },
                }
            ]
        }
        c_bad, _ = _http_json("POST", base + "/admin/rules", body=bad_rule, headers=admin_hdrs)
        assert c_bad == 400
    finally:
        server.shutdown()
        server.server_close()
        store.close()


def test_sqlite_rolling_cap_survives_gateway_restart(tmp_path: Path) -> None:
    """Prove restarting the payment gate does NOT reset the L3 rolling loss cap C_cap."""
    dsl = load_canonical_dsl()
    priv, pub = dsl.generate_oa_keypair()
    t0 = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc).timestamp()
    db_file = tmp_path / "persistent_gate.db"

    # Boot #1: settle $60,000 against a $100,000 rolling 1h cap
    store1 = SQLiteStateStore(db_file)
    bank1 = InMemoryBankLedgerAdapter({"corp_treasury": 500_000.0, "vendor_acme": 0.0})
    eng1 = PaymentGateEngine(
        oa_public_key_bytes=pub,
        state_store=store1,
        bank_adapter=bank1,
        config=GateConfig(c_cap=100_000.0, c_cap_new_payee=100_000.0, tiered_cb_enabled=False),
    )
    eng1.register_vendor_snapshot(as_of_ts=t0 - 3600, approved_payees=["vendor_acme"])
    store1.seed_known_payees("corp_treasury", ["vendor_acme"])
    v1 = eng1.authorize_payment(
        {
            "tx_id": "TX-BOOT1",
            "account_id": "corp_treasury",
            "initiator": "emp_alice",
            "payee": "vendor_acme",
            "amount": 60_000.0,
            "timestamp": t0,
            "approval": _signed_approval(dsl, priv, "OA-B1", "vendor_acme", 60_000.0, t0 - 60),
        }
    )
    assert v1.decision == "ALLOW"
    store1.close()

    # Boot #2 (fresh process state reading same SQLite WAL DB): attempt $50,000 -> MUST HOLD!
    store2 = SQLiteStateStore(db_file)
    bank2 = InMemoryBankLedgerAdapter({"corp_treasury": 440_000.0, "vendor_acme": 60_000.0})
    eng2 = PaymentGateEngine(
        oa_public_key_bytes=pub,
        state_store=store2,
        bank_adapter=bank2,
        config=GateConfig(c_cap=100_000.0, c_cap_new_payee=100_000.0, tiered_cb_enabled=False),
    )
    eng2.register_vendor_snapshot(as_of_ts=t0 - 3600, approved_payees=["vendor_acme"])
    v2 = eng2.authorize_payment(
        {
            "tx_id": "TX-BOOT2",
            "account_id": "corp_treasury",
            "initiator": "emp_alice",
            "payee": "vendor_acme",
            "amount": 50_000.0,
            "timestamp": t0 + 120.0,
            "approval": _signed_approval(dsl, priv, "OA-B2", "vendor_acme", 50_000.0, t0 + 60),
        }
    )
    assert v2.decision == "HOLD_OOB"
    assert v2.layer == "L3_CIRCUIT_BREAKER_CAP"
    assert v2.window_outflow_before == pytest.approx(60_000.0)
    assert len(store2.list_oob_holds()) == 1

    # Attempt backdated ERP timestamp (t0 - 120) to try hiding the $60k disbursement -> MUST STILL HOLD!
    v3 = eng2.authorize_payment(
        {
            "tx_id": "TX-BACKDATED",
            "account_id": "corp_treasury",
            "initiator": "emp_alice",
            "payee": "vendor_acme",
            "amount": 50_000.0,
            "timestamp": t0 - 120.0,
            "approval": _signed_approval(dsl, priv, "OA-B3", "vendor_acme", 50_000.0, t0 - 180),
        }
    )
    assert v3.decision == "HOLD_OOB"
    assert v3.layer == "L3_CIRCUIT_BREAKER_CAP"
    store2.close()


def test_zero_eval_and_safe_defaults_across_vrule_package() -> None:
    forbidden = {"eval", "exec", "compile"}
    py_files = list((REPO_ROOT / "vrule").glob("*.py")) + [REPO_ROOT / "run_live_demo.py"]
    assert len(py_files) >= 7
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden, f"Forbidden call {node.func.id} in {p.name}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pickle", f"pickle forbidden in {p.name}"

    # Verify vrule serve refuses to start in production mode without strong secrets
    res = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "vrule", "serve"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Refusing to start without strong credentials" in res.stderr

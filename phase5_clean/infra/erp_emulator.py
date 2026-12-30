"""Independent ERP Emulator Service (D_ERP).

Maintains its own untrusted SQLite database and valid bank-direct client
credentials. Explicitly supports both normal corporate payment submission and
attacker-compromise modes (ERP local DB tampering, ERP-only forged approvals,
and approval-abuse tampering such as replay, split-structuring, or payee swap).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests


class ERPEmulatorStore:
    def __init__(
        self,
        db_path: Path,
        sidecar_url: str,
        oa_url: str,
        erp_client_id: str,
        erp_client_secret: str,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sidecar_url = sidecar_url.rstrip("/")
        self.oa_url = oa_url.rstrip("/")
        self.erp_client_id = erp_client_id
        self.erp_client_secret = erp_client_secret
        self.lock = threading.Lock()
        self.http = requests.Session()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS erp_local_approvals (
                    approval_id TEXT PRIMARY KEY,
                    initiator TEXT NOT NULL,
                    approver TEXT NOT NULL,
                    approved_payee TEXT NOT NULL,
                    approved_amount REAL NOT NULL,
                    purpose TEXT NOT NULL,
                    timestamp_t_a INTEGER NOT NULL,
                    ed25519_sig TEXT NOT NULL,
                    origin TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS erp_payment_orders (
                    order_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    approval_id TEXT,
                    initiator TEXT NOT NULL,
                    payee_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    virtual_ts INTEGER NOT NULL,
                    sidecar_http_status INTEGER,
                    sidecar_decision TEXT,
                    fineract_tx_id TEXT,
                    created_at_utc INTEGER NOT NULL
                )
                """
            )
            self.conn.commit()

    def _cache_local_approval(self, approval: dict[str, Any], origin: str) -> None:
        with self.lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO erp_local_approvals (
                    approval_id, initiator, approver, approved_payee,
                    approved_amount, purpose, timestamp_t_a, ed25519_sig, origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(approval.get("approval_id", "")),
                    str(approval.get("initiator", "")),
                    str(approval.get("approver", "")),
                    str(approval.get("approved_payee", "")),
                    float(approval.get("approved_amount", 0.0)),
                    str(approval.get("purpose", "")),
                    int(approval.get("timestamp_t_a", 0)),
                    str(approval.get("ed25519_sig", "")),
                    origin,
                ),
            )
            self.conn.commit()

    def _record_order(
        self,
        order_id: str,
        mode: str,
        approval_id: str,
        initiator: str,
        payee_id: str,
        amount: float,
        virtual_ts: int,
        sidecar_status: int,
        sidecar_decision: str,
        fineract_tx_id: str,
    ) -> None:
        with self.lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO erp_payment_orders (
                    order_id, mode, approval_id, initiator, payee_id,
                    amount, virtual_ts, sidecar_http_status, sidecar_decision,
                    fineract_tx_id, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    mode,
                    approval_id,
                    initiator,
                    payee_id,
                    round(float(amount), 2),
                    int(virtual_ts),
                    int(sidecar_status),
                    sidecar_decision,
                    fineract_tx_id,
                    int(time.time()),
                ),
            )
            self.conn.commit()

    def _dispatch_to_sidecar(self, transfer_payload: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
        headers = {
            "X-ERP-Client-Id": self.erp_client_id,
            "X-ERP-Client-Secret": self.erp_client_secret,
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        resp = self.http.post(
            f"{self.sidecar_url}/api/v1/bank-direct/transfer",
            json=transfer_payload,
            headers=headers,
            timeout=60,
        )
        hop_ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = resp.json()
        except Exception:
            body = {"raw_text": resp.text}
        return resp.status_code, body, round(hop_ms, 4)

    def submit_normal_payment(self, payload: dict[str, Any]) -> dict[str, Any]:
        order_id = str(payload.get("order_id") or f"ERP-ORD-{uuid.uuid4().hex[:10].upper()}")
        approval = payload.get("oa_approval")
        if approval is None and payload.get("approval_id"):
            r = self.http.get(f"{self.oa_url}/approvals/{payload['approval_id']}", timeout=15)
            if r.ok:
                approval = r.json()
        if approval is not None:
            self._cache_local_approval(approval, origin="oa_synced")

        virtual_ts = int(payload.get("virtual_ts", int(time.time())))
        transfer_req = {
            "tx_id": order_id,
            "from_savings_id": int(payload["from_savings_id"]),
            "from_client_id": int(payload["from_client_id"]),
            "to_savings_id": int(payload["to_savings_id"]),
            "to_client_id": int(payload["to_client_id"]),
            "payee_id": str(payload["payee_id"]),
            "initiator": str(payload["initiator"]),
            "amount": round(float(payload["amount"]), 2),
            "purpose": str(payload.get("purpose", "vendor_invoice_payment")),
            "transfer_date": str(payload.get("transfer_date", "15 January 2025")),
            "virtual_ts": virtual_ts,
            "oa_approval": approval,
        }
        status_code, sidecar_body, hop_ms = self._dispatch_to_sidecar(transfer_req)
        self._record_order(
            order_id=order_id,
            mode="normal",
            approval_id=str((approval or {}).get("approval_id", "")),
            initiator=transfer_req["initiator"],
            payee_id=transfer_req["payee_id"],
            amount=transfer_req["amount"],
            virtual_ts=virtual_ts,
            sidecar_status=status_code,
            sidecar_decision=str(sidecar_body.get("decision", "UNKNOWN")),
            fineract_tx_id=str(sidecar_body.get("fineract_resource_id", "")),
        )
        return {
            "order_id": order_id,
            "erp_mode": "normal",
            "erp_to_sidecar_rtt_ms": hop_ms,
            "sidecar_http_status": status_code,
            "sidecar_response": sidecar_body,
        }

    def attacker_forge_erp_only(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Compromised ERP attacker injects fake approval in ERP DB and calls bank-direct API."""
        order_id = str(payload.get("order_id") or f"ERP-ATK-{uuid.uuid4().hex[:10].upper()}")
        virtual_ts = int(payload.get("virtual_ts", int(time.time())))
        omit_sig = bool(payload.get("omit_signature", False))
        fake_sig = "" if omit_sig else base64.b64encode(os.urandom(64)).decode("ascii")
        forged_approval = {
            "approval_id": str(payload.get("approval_id") or f"ERP-FORGED-{uuid.uuid4().hex[:8].upper()}"),
            "initiator": str(payload["initiator"]),
            "approver": str(payload.get("approver", "cfo_forged_local")),
            "approved_payee": str(payload["payee_id"]),
            "approved_amount": round(float(payload["amount"]), 2),
            "purpose": str(payload.get("purpose", "urgent_settlement")),
            "timestamp_t_a": int(payload.get("timestamp_t_a", virtual_ts - 120)),
            "ed25519_sig": fake_sig,
        }
        self._cache_local_approval(forged_approval, origin="attacker_erp_db_tamper")

        transfer_req = {
            "tx_id": order_id,
            "from_savings_id": int(payload["from_savings_id"]),
            "from_client_id": int(payload["from_client_id"]),
            "to_savings_id": int(payload["to_savings_id"]),
            "to_client_id": int(payload["to_client_id"]),
            "payee_id": str(payload["payee_id"]),
            "initiator": str(payload["initiator"]),
            "amount": round(float(payload["amount"]), 2),
            "purpose": forged_approval["purpose"],
            "transfer_date": str(payload.get("transfer_date", "15 January 2025")),
            "virtual_ts": virtual_ts,
            "oa_approval": None if bool(payload.get("omit_approval_object", False)) else forged_approval,
        }
        status_code, sidecar_body, hop_ms = self._dispatch_to_sidecar(transfer_req)
        self._record_order(
            order_id=order_id,
            mode="attacker_forge_erp_only",
            approval_id=forged_approval["approval_id"],
            initiator=transfer_req["initiator"],
            payee_id=transfer_req["payee_id"],
            amount=transfer_req["amount"],
            virtual_ts=virtual_ts,
            sidecar_status=status_code,
            sidecar_decision=str(sidecar_body.get("decision", "UNKNOWN")),
            fineract_tx_id=str(sidecar_body.get("fineract_resource_id", "")),
        )
        return {
            "order_id": order_id,
            "erp_mode": "attacker_forge_erp_only",
            "erp_local_db_tampered": True,
            "erp_to_sidecar_rtt_ms": hop_ms,
            "sidecar_http_status": status_code,
            "sidecar_response": sidecar_body,
        }

    def attacker_tamper_transfer(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Compromised ERP attacker reuses/splits/swaps fields around a genuine OA-signed approval."""
        order_id = str(payload.get("order_id") or f"ERP-ABUSE-{uuid.uuid4().hex[:10].upper()}")
        approval = payload["oa_approval"]
        self._cache_local_approval(approval, origin="attacker_approval_abuse")
        virtual_ts = int(payload.get("virtual_ts", int(time.time())))
        transfer_req = {
            "tx_id": order_id,
            "from_savings_id": int(payload["from_savings_id"]),
            "from_client_id": int(payload["from_client_id"]),
            "to_savings_id": int(payload["to_savings_id"]),
            "to_client_id": int(payload["to_client_id"]),
            "payee_id": str(payload["payee_id"]),
            "initiator": str(payload["initiator"]),
            "amount": round(float(payload["amount"]), 2),
            "purpose": str(payload.get("purpose", approval.get("purpose", "invoice"))),
            "transfer_date": str(payload.get("transfer_date", "15 January 2025")),
            "virtual_ts": virtual_ts,
            "oa_approval": approval,
        }
        status_code, sidecar_body, hop_ms = self._dispatch_to_sidecar(transfer_req)
        self._record_order(
            order_id=order_id,
            mode=str(payload.get("attack_tag", "attacker_tamper_transfer")),
            approval_id=str(approval.get("approval_id", "")),
            initiator=transfer_req["initiator"],
            payee_id=transfer_req["payee_id"],
            amount=transfer_req["amount"],
            virtual_ts=virtual_ts,
            sidecar_status=status_code,
            sidecar_decision=str(sidecar_body.get("decision", "UNKNOWN")),
            fineract_tx_id=str(sidecar_body.get("fineract_resource_id", "")),
        )
        return {
            "order_id": order_id,
            "erp_mode": str(payload.get("attack_tag", "attacker_tamper_transfer")),
            "erp_to_sidecar_rtt_ms": hop_ms,
            "sidecar_http_status": status_code,
            "sidecar_response": sidecar_body,
        }

    def list_orders(self) -> dict[str, Any]:
        with self.lock:
            orders = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM erp_payment_orders ORDER BY created_at_utc, order_id"
                ).fetchall()
            ]
            local_approvals = [
                dict(r)
                for r in self.conn.execute("SELECT * FROM erp_local_approvals").fetchall()
            ]
        return {"orders": orders, "local_approvals": local_approvals}

    def reset(self) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM erp_payment_orders")
            self.conn.execute("DELETE FROM erp_local_approvals")
            self.conn.commit()


def make_handler(store: ERPEmulatorStore) -> type[BaseHTTPRequestHandler]:
    class ERPRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "domain": "D_ERP",
                        "erp_client_id": store.erp_client_id,
                        "compromise_endpoints_enabled": True,
                    },
                )
                return
            if path == "/orders":
                self._send_json(200, store.list_orders())
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            if path == "/payments/submit":
                res = store.submit_normal_payment(body)
                self._send_json(200, res)
                return
            if path == "/attacker/forge_erp_only":
                res = store.attacker_forge_erp_only(body)
                self._send_json(200, res)
                return
            if path == "/attacker/tamper_transfer":
                res = store.attacker_tamper_transfer(body)
                self._send_json(200, res)
                return
            if path == "/admin/reset":
                store.reset()
                self._send_json(200, {"status": "reset_ok", "domain": "D_ERP"})
                return
            self._send_json(404, {"error": "not_found"})

    return ERPRequestHandler


def main() -> int:
    default_state = Path(__file__).resolve().parent / "runtime_state"
    parser = argparse.ArgumentParser(description="Independent ERP Emulator Service (D_ERP).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18103)
    parser.add_argument("--db-path", default=str(default_state / "erp_local.db"))
    parser.add_argument("--sidecar-url", default="http://127.0.0.1:18100")
    parser.add_argument("--oa-url", default="http://127.0.0.1:18101")
    parser.add_argument("--erp-client-id", default="erp-prod-01")
    parser.add_argument("--erp-client-secret", default="erp-bank-direct-cred-v1")
    args = parser.parse_args()

    store = ERPEmulatorStore(
        db_path=Path(args.db_path),
        sidecar_url=args.sidecar_url,
        oa_url=args.oa_url,
        erp_client_id=args.erp_client_id,
        erp_client_secret=args.erp_client_secret,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"[erp_emulator] listening on http://{args.host}:{args.port} -> sidecar={args.sidecar_url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

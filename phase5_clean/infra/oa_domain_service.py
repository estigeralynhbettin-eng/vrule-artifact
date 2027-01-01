"""Independent OA Corporate Approval Domain Service (D_OA).

Maintains its own SQLite database and Ed25519 signing keypair completely
isolated from the ERP domain. Issues and verifies cryptographically signed
corporate payment approval records.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import sqlite3
import stat
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


def canonical_approval_bytes(record: dict[str, Any]) -> bytes:
    """Return canonical deterministic JSON bytes for Ed25519 signing/verification."""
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


class OADomainStore:
    def __init__(self, db_path: Path, key_dir: Path) -> None:
        self.db_path = db_path
        self.key_dir = key_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.private_key, self.public_key, self.key_id = self._load_or_create_keypair()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _load_or_create_keypair(self) -> tuple[Ed25519PrivateKey, Ed25519PublicKey, str]:
        priv_file = self.key_dir / "oa_ed25519_private.pem"
        pub_file = self.key_dir / "oa_ed25519_public.pem"
        if priv_file.exists() and pub_file.exists():
            priv = serialization.load_pem_private_key(priv_file.read_bytes(), password=None)
            assert isinstance(priv, Ed25519PrivateKey)
            pub = priv.public_key()
        else:
            priv = Ed25519PrivateKey.generate()
            pub = priv.public_key()
            priv_file.write_bytes(
                priv.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption(),
                )
            )
            try:
                os.chmod(priv_file, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
            pub_file.write_bytes(
                pub.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                )
            )
        raw_pub = pub.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        key_id = "oa-ed25519-" + raw_pub.hex()[:12]
        return priv, pub, key_id

    def _init_schema(self) -> None:
        with self.lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oa_approvals (
                    approval_id TEXT PRIMARY KEY,
                    initiator TEXT NOT NULL,
                    approver TEXT NOT NULL,
                    approved_payee TEXT NOT NULL,
                    approved_amount REAL NOT NULL,
                    purpose TEXT NOT NULL,
                    timestamp_t_a INTEGER NOT NULL,
                    ed25519_sig TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    created_at_utc INTEGER NOT NULL
                )
                """
            )
            self.conn.commit()

    def get_public_key_info(self) -> dict[str, Any]:
        raw_pub = self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return {
            "domain": "D_OA",
            "algorithm": "Ed25519",
            "key_id": self.key_id,
            "public_key_b64": base64.b64encode(raw_pub).decode("ascii"),
        }

    def issue_approval(self, payload: dict[str, Any]) -> dict[str, Any]:
        approval_id = str(payload.get("approval_id") or f"OA-{uuid.uuid4().hex[:12].upper()}")
        record = {
            "approval_id": approval_id,
            "initiator": str(payload["initiator"]),
            "approver": str(payload["approver"]),
            "approved_payee": str(payload["approved_payee"]),
            "approved_amount": round(float(payload["approved_amount"]), 2),
            "purpose": str(payload.get("purpose", "corporate_invoice_settlement")),
            "timestamp_t_a": int(payload.get("timestamp_t_a", int(time.time()))),
        }
        sig_bytes = self.private_key.sign(canonical_approval_bytes(record))
        sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
        full = dict(record)
        full["ed25519_sig"] = sig_b64
        full["key_id"] = self.key_id

        with self.lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO oa_approvals (
                    approval_id, initiator, approver, approved_payee,
                    approved_amount, purpose, timestamp_t_a, ed25519_sig,
                    key_id, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    full["approval_id"],
                    full["initiator"],
                    full["approver"],
                    full["approved_payee"],
                    full["approved_amount"],
                    full["purpose"],
                    full["timestamp_t_a"],
                    full["ed25519_sig"],
                    full["key_id"],
                    int(time.time()),
                ),
            )
            self.conn.commit()
        return full

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM oa_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def verify_record(self, record: dict[str, Any]) -> dict[str, Any]:
        sig_b64 = str(record.get("ed25519_sig", ""))
        crypto_valid = False
        error_msg = ""
        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
            self.public_key.verify(sig_bytes, canonical_approval_bytes(record))
            crypto_valid = True
        except (InvalidSignature, ValueError, KeyError, TypeError) as exc:
            error_msg = str(exc)

        stored = self.get_approval(str(record.get("approval_id", "")))
        return {
            "approval_id": record.get("approval_id"),
            "ed25519_valid": crypto_valid,
            "exists_in_oa_db": stored is not None,
            "key_id": self.key_id,
            "error": error_msg,
        }

    def reset(self) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM oa_approvals")
            self.conn.commit()


def make_handler(store: OADomainStore) -> type[BaseHTTPRequestHandler]:
    class OARequestHandler(BaseHTTPRequestHandler):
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
            if length < 0 or length > 1_048_576:
                raise OverflowError(f"payload size {length} exceeds 1048576 bytes")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/health":
                self._send_json(200, {"status": "ok", "domain": "D_OA", "key_id": store.key_id})
                return
            if path == "/public_key":
                self._send_json(200, store.get_public_key_info())
                return
            if path.startswith("/approvals/"):
                approval_id = path.split("/approvals/", 1)[1]
                rec = store.get_approval(approval_id)
                if rec is None:
                    self._send_json(404, {"error": "approval_not_found", "approval_id": approval_id})
                else:
                    self._send_json(200, rec)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
            except OverflowError as exc:
                self._send_json(413, {"error": f"payload_too_large: {exc}"})
                return
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            admin_tok = os.environ.get("VRULE_ADMIN_TOKEN", "")
            if path.startswith("/admin/") and admin_tok:
                hdr_tok = self.headers.get("X-VRULE-Admin-Token", "").strip()
                if not hmac.compare_digest(hdr_tok.encode("utf-8"), admin_tok.encode("utf-8")):
                    self._send_json(401, {"error": "admin_unauthorized"})
                    return

            if path == "/approvals":
                required = ("initiator", "approver", "approved_payee", "approved_amount")
                missing = [k for k in required if k not in body]
                if missing:
                    self._send_json(400, {"error": f"missing_fields: {missing}"})
                    return
                rec = store.issue_approval(body)
                self._send_json(201, rec)
                return
            if path == "/verify":
                self._send_json(200, store.verify_record(body))
                return
            if path == "/admin/reset":
                store.reset()
                self._send_json(200, {"status": "reset_ok", "domain": "D_OA"})
                return
            self._send_json(404, {"error": "not_found"})

    return OARequestHandler


def main() -> int:
    default_state = Path(__file__).resolve().parent / "runtime_state"
    parser = argparse.ArgumentParser(description="Independent OA Approval Domain Service (D_OA).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18101)
    parser.add_argument("--db-path", default=str(default_state / "oa_domain.db"))
    parser.add_argument("--key-dir", default=str(default_state / "oa_keys"))
    args = parser.parse_args()

    store = OADomainStore(Path(args.db_path), Path(args.key_dir))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"[oa_domain_service] listening on http://{args.host}:{args.port} key_id={store.key_id}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

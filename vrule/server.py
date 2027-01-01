"""Production-hardened HTTP server for the VRULE Pre-Signing Payment Gate.

Security controls enforced by default:
- Constant-time credential verification via ``hmac.compare_digest()``.
- Mandatory ``X-VRULE-Admin-Token`` (or ``Authorization: Bearer ...``) on ALL
  ``/admin/*`` and ``/api/v1/oob-queue`` endpoints (fail-closed).
- Strict 1 MiB request-body limit (HTTP 413 on oversized requests) before read.
- Optional request replay guard via ``X-Request-Nonce`` + ``X-Request-Timestamp``.
- Durable SQLite WAL persistence for rolling-window L3 caps & OOB queue.
- Defensive HTTP response headers (``nosniff``, ``no-store``, ``DENY``).
"""

from __future__ import annotations

import base64
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from vrule.engine import PaymentGateEngine

MAX_REQUEST_BODY_BYTES = 1_048_576  # 1 MiB hard upper bound
NONCE_WINDOW_SEC = 300.0


@dataclass(frozen=True)
class ServerSecurityConfig:
    """Authentication & request-hardening configuration for the HTTP gate."""

    erp_client_id: str
    erp_client_secret: str
    admin_token: str
    max_body_bytes: int = MAX_REQUEST_BODY_BYTES
    require_replay_nonce: bool = False

    def validate(self) -> None:
        if not self.erp_client_id or len(self.erp_client_secret) < 16:
            raise ValueError(
                "erp_client_id must be non-empty and erp_client_secret must be at least 16 chars"
            )
        if len(self.admin_token) < 16:
            raise ValueError("admin_token must be at least 16 chars (fail-closed)")


def generate_ephemeral_security_config(erp_client_id: str = "erp-sandbox-01") -> ServerSecurityConfig:
    """Generate cryptographically random secrets for local sandbox runs."""
    return ServerSecurityConfig(
        erp_client_id=erp_client_id,
        erp_client_secret=secrets.token_urlsafe(24),
        admin_token=secrets.token_urlsafe(24),
    )


def _ct_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class PayloadTooLargeError(ValueError):
    """Raised when Content-Length exceeds the configured limit."""


def make_gate_handler(
    engine: PaymentGateEngine,
    sec: ServerSecurityConfig,
) -> type[BaseHTTPRequestHandler]:
    sec.validate()

    class VRULEGateHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("negative Content-Length header")
            if length > sec.max_body_bytes:
                raise PayloadTooLargeError(
                    f"request body {length} bytes exceeds limit {sec.max_body_bytes} bytes"
                )
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def _is_erp_authorized(self) -> bool:
            cid = self.headers.get("X-ERP-Client-Id", "")
            csec = self.headers.get("X-ERP-Client-Secret", "")
            return _ct_equal(cid, sec.erp_client_id) and _ct_equal(csec, sec.erp_client_secret)

        def _is_admin_authorized(self) -> bool:
            tok = self.headers.get("X-VRULE-Admin-Token", "").strip()
            if not tok:
                auth_hdr = self.headers.get("Authorization", "").strip()
                if auth_hdr.lower().startswith("bearer "):
                    tok = auth_hdr[7:].strip()
            if not tok:
                return False
            return _ct_equal(tok, sec.admin_token)

        def _check_replay_headers(self) -> tuple[bool, str]:
            nonce = self.headers.get("X-Request-Nonce", "").strip()
            ts_hdr = self.headers.get("X-Request-Timestamp", "").strip()
            if not nonce and not ts_hdr:
                if sec.require_replay_nonce:
                    return False, "missing X-Request-Nonce / X-Request-Timestamp headers"
                return True, ""
            if not nonce or not ts_hdr:
                return False, "both X-Request-Nonce and X-Request-Timestamp must be supplied together"
            try:
                req_ts = float(ts_hdr)
            except ValueError:
                return False, "invalid X-Request-Timestamp"
            now = time.time()
            if abs(now - req_ts) > NONCE_WINDOW_SEC:
                return False, "request timestamp outside 300s replay window"
            fresh = engine.store.check_and_record_nonce(nonce, now, ttl_sec=NONCE_WINDOW_SEC)
            if not fresh:
                return False, "replayed X-Request-Nonce detected"
            return True, ""

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/health":
                audit = engine.rules_audit_summary()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "vrule_payment_gate",
                        "bank_adapter": engine.bank_adapter.name,
                        "rule_count": audit["rule_count"],
                        "total_ast_atoms": audit["total_ast_atoms"],
                        "zero_eval_verified": True,
                        "c_cap": engine.config.c_cap,
                        "tiered_cb_enabled": engine.config.tiered_cb_enabled,
                        "l2_enabled": engine.config.l2_enabled,
                    },
                )
                return

            if path in ("/api/v1/oob-queue", "/oob_queue"):
                if not self._is_admin_authorized():
                    self._send_json(401, {"error": "admin_unauthorized"})
                    return
                items = engine.store.list_oob_holds()
                self._send_json(200, {"count": len(items), "items": items})
                return

            if path in ("/admin/rules-audit", "/admin/rules_audit"):
                if not self._is_admin_authorized():
                    self._send_json(401, {"error": "admin_unauthorized"})
                    return
                self._send_json(200, engine.rules_audit_summary())
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except PayloadTooLargeError as exc:
                self._send_json(413, {"error": "payload_too_large", "detail": str(exc)})
                return
            except Exception as exc:
                self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
                return

            # Payment authorization & shadow dry-run endpoints
            if path in (
                "/api/v1/payments/authorize",
                "/api/v1/payments/dry-run",
                "/api/v1/bank-direct/transfer",
                "/api/v1/bank-direct/evaluate_dry_run",
            ):
                if not self._is_erp_authorized():
                    self._send_json(401, {"error": "erp_unauthorized"})
                    return
                ok_nonce, nonce_err = self._check_replay_headers()
                if not ok_nonce:
                    self._send_json(409, {"error": "replay_rejected", "detail": nonce_err})
                    return
                is_dry_run = path in ("/api/v1/payments/dry-run", "/api/v1/bank-direct/evaluate_dry_run")
                verdict = engine.authorize_payment(body, dry_run=is_dry_run)
                status = 200
                if verdict.decision == "DENY":
                    status = 403
                elif verdict.decision == "HOLD_OOB":
                    status = 202
                elif verdict.decision == "BANK_ERROR":
                    status = 502
                self._send_json(status, verdict.to_dict())
                return

            # All /admin/* endpoints require mandatory constant-time admin token
            if path.startswith("/admin/"):
                if not self._is_admin_authorized():
                    self._send_json(401, {"error": "admin_unauthorized"})
                    return

                if path in ("/admin/rules", "/admin/load_ast_rules"):
                    raw_rules = body.get("rules", [])
                    if not isinstance(raw_rules, list):
                        self._send_json(400, {"error": "rules_must_be_list"})
                        return
                    include_d0 = bool(body.get("include_day0_invariants", True))
                    try:
                        audit = engine.load_rules(raw_rules, include_day0_invariants=include_d0)
                    except Exception as exc:
                        self._send_json(400, {"error": "dsl_validation_error", "detail": str(exc)})
                        return
                    self._send_json(200, audit)
                    return

                if path == "/admin/config":
                    cfg = engine.config
                    if "c_cap" in body:
                        val = float(body["c_cap"])
                        if val <= 0:
                            self._send_json(400, {"error": "c_cap_must_be_positive"})
                            return
                        cfg.c_cap = val
                        cfg.tiered_caps["global_window_cap"] = val
                    if "c_cap_new_payee" in body:
                        cfg.c_cap_new_payee = float(body["c_cap_new_payee"])
                    if "window_sec" in body:
                        cfg.window_sec = float(body["window_sec"])
                    if "tiered_cb_enabled" in body:
                        cfg.tiered_cb_enabled = bool(body["tiered_cb_enabled"])
                    if "l2_enabled" in body:
                        cfg.l2_enabled = bool(body["l2_enabled"])
                    if "known_payees" in body and isinstance(body["known_payees"], list):
                        acct = str(body.get("account_id", "corp_treasury"))
                        engine.store.seed_known_payees(acct, [str(p) for p in body["known_payees"]])
                    self._send_json(
                        200,
                        {
                            "status": "config_updated",
                            "c_cap": cfg.c_cap,
                            "c_cap_new_payee": cfg.c_cap_new_payee,
                            "window_sec": cfg.window_sec,
                            "tiered_cb_enabled": cfg.tiered_cb_enabled,
                            "l2_enabled": cfg.l2_enabled,
                        },
                    )
                    return

                if path == "/admin/oa-public-key":
                    try:
                        if "public_key_b64" in body:
                            raw_pub = base64.b64decode(str(body["public_key_b64"]))
                        elif "public_key_hex" in body:
                            raw_pub = bytes.fromhex(str(body["public_key_hex"]))
                        else:
                            raise ValueError("provide public_key_b64 or public_key_hex")
                        engine.set_oa_public_key(raw_pub)
                    except Exception as exc:
                        self._send_json(400, {"error": "invalid_public_key", "detail": str(exc)})
                        return
                    self._send_json(200, {"status": "oa_public_key_updated"})
                    return

                if path == "/admin/vendor-snapshot":
                    try:
                        as_of_ts = float(body["as_of_ts"])
                        payees = [str(p) for p in body["approved_payees"]]
                        cats = {str(k): str(v) for k, v in dict(body.get("vendor_categories", {})).items()}
                        engine.register_vendor_snapshot(
                            as_of_ts=as_of_ts, approved_payees=payees, vendor_categories=cats
                        )
                    except Exception as exc:
                        self._send_json(400, {"error": "invalid_vendor_snapshot", "detail": str(exc)})
                        return
                    self._send_json(200, {"status": "vendor_snapshot_registered", "count": len(payees)})
                    return

                if path == "/admin/reset":
                    engine.store.reset()
                    self._send_json(200, {"status": "reset_ok"})
                    return

            self._send_json(404, {"error": "not_found"})

    return VRULEGateHandler


def create_http_server(
    *,
    host: str,
    port: int,
    engine: PaymentGateEngine,
    security: ServerSecurityConfig,
) -> ThreadingHTTPServer:
    """Create a hardened multi-threaded HTTP payment gate server."""
    return ThreadingHTTPServer((host, port), make_gate_handler(engine, security))

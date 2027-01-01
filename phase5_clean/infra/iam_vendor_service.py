"""Independent IAM and Vendor Master Snapshot Domain Service (D_IAM).

Maintains its own SQLite database storing timestamped approved vendor
snapshots vendor_snapshot_{D_IAM}(t_a) and corporate employee/approver
directory records, isolated from both ERP and OA databases.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


class IAMVendorStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vendor_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vendor_id TEXT NOT NULL,
                    vendor_name TEXT NOT NULL,
                    bank_account_no TEXT NOT NULL,
                    fineract_savings_id INTEGER NOT NULL,
                    fineract_client_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    effective_from_ts INTEGER NOT NULL,
                    effective_to_ts INTEGER,
                    status TEXT NOT NULL DEFAULT 'ACTIVE'
                )
                """
            )
            self.conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vendor_ts
                ON vendor_snapshots (vendor_id, effective_from_ts, effective_to_ts)
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS employees (
                    employee_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    department TEXT NOT NULL,
                    can_approve INTEGER NOT NULL,
                    max_approval_limit REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE'
                )
                """
            )
            self.conn.commit()

    def upsert_vendor(self, payload: dict[str, Any]) -> dict[str, Any]:
        vendor_id = str(payload["vendor_id"])
        vendor_name = str(payload.get("vendor_name", vendor_id))
        bank_account_no = str(payload["bank_account_no"])
        fineract_savings_id = int(payload["fineract_savings_id"])
        fineract_client_id = int(payload.get("fineract_client_id", 1))
        category = str(payload.get("category", "general_supplier"))
        effective_from_ts = int(payload.get("effective_from_ts", int(time.time())))
        effective_to_ts = payload.get("effective_to_ts")
        effective_to_val = int(effective_to_ts) if effective_to_ts is not None else None
        status = str(payload.get("status", "ACTIVE"))

        with self.lock:
            cur = self.conn.execute(
                """
                INSERT INTO vendor_snapshots (
                    vendor_id, vendor_name, bank_account_no, fineract_savings_id,
                    fineract_client_id, category, effective_from_ts, effective_to_ts, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vendor_id,
                    vendor_name,
                    bank_account_no,
                    fineract_savings_id,
                    fineract_client_id,
                    category,
                    effective_from_ts,
                    effective_to_val,
                    status,
                ),
            )
            self.conn.commit()
            row = self.conn.execute(
                "SELECT * FROM vendor_snapshots WHERE snapshot_id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def get_snapshot_at(self, at_ts: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT * FROM vendor_snapshots
                WHERE status = 'ACTIVE'
                  AND effective_from_ts <= ?
                  AND (effective_to_ts IS NULL OR effective_to_ts > ?)
                ORDER BY vendor_id, effective_from_ts DESC
                """,
                (at_ts, at_ts),
            ).fetchall()
        return [dict(r) for r in rows]

    def check_vendor_at(self, payee_id: str, at_ts: int) -> dict[str, Any]:
        with self.lock:
            active_at_ta = self.conn.execute(
                """
                SELECT * FROM vendor_snapshots
                WHERE vendor_id = ?
                  AND status = 'ACTIVE'
                  AND effective_from_ts <= ?
                  AND (effective_to_ts IS NULL OR effective_to_ts > ?)
                ORDER BY effective_from_ts DESC
                LIMIT 1
                """,
                (payee_id, at_ts, at_ts),
            ).fetchone()
            latest_any = self.conn.execute(
                """
                SELECT * FROM vendor_snapshots
                WHERE vendor_id = ?
                ORDER BY effective_from_ts DESC
                LIMIT 1
                """,
                (payee_id,),
            ).fetchone()
        return {
            "payee_id": payee_id,
            "at_ts": at_ts,
            "in_snapshot_at_ta": active_at_ta is not None,
            "vendor_at_ta": dict(active_at_ta) if active_at_ta is not None else None,
            "exists_in_directory_any_time": latest_any is not None,
            "latest_vendor_record": dict(latest_any) if latest_any is not None else None,
        }

    def upsert_employee(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = (
            str(payload["employee_id"]),
            str(payload.get("full_name", payload["employee_id"])),
            str(payload.get("role", "analyst")),
            str(payload.get("department", "finance")),
            1 if bool(payload.get("can_approve", False)) else 0,
            float(payload.get("max_approval_limit", 0.0)),
            str(payload.get("status", "ACTIVE")),
        )
        with self.lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO employees (
                    employee_id, full_name, role, department,
                    can_approve, max_approval_limit, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                record,
            )
            self.conn.commit()
            row = self.conn.execute(
                "SELECT * FROM employees WHERE employee_id = ?", (record[0],)
            ).fetchone()
        return dict(row)

    def get_employee(self, employee_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM employees WHERE employee_id = ?", (employee_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def reset(self) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM vendor_snapshots")
            self.conn.execute("DELETE FROM employees")
            self.conn.commit()


def make_handler(store: IAMVendorStore) -> type[BaseHTTPRequestHandler]:
    class IAMRequestHandler(BaseHTTPRequestHandler):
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
            qs = parse_qs(parsed.query)
            if path == "/health":
                self._send_json(200, {"status": "ok", "domain": "D_IAM"})
                return
            if path == "/vendors/snapshot":
                at_ts = int(qs.get("at_ts", [str(int(time.time()))])[0])
                items = store.get_snapshot_at(at_ts)
                self._send_json(200, {"at_ts": at_ts, "count": len(items), "vendors": items})
                return
            if path == "/vendors/check":
                payee = qs.get("payee", [""])[0]
                if not payee:
                    self._send_json(400, {"error": "missing_payee_param"})
                    return
                at_ts = int(qs.get("at_ts", [str(int(time.time()))])[0])
                self._send_json(200, store.check_vendor_at(payee, at_ts))
                return
            if path.startswith("/employees/"):
                emp_id = path.split("/employees/", 1)[1]
                emp = store.get_employee(emp_id)
                if emp is None:
                    self._send_json(404, {"error": "employee_not_found", "employee_id": emp_id})
                else:
                    self._send_json(200, emp)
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

            if path == "/vendors":
                required = ("vendor_id", "bank_account_no", "fineract_savings_id")
                missing = [k for k in required if k not in body]
                if missing:
                    self._send_json(400, {"error": f"missing_fields: {missing}"})
                    return
                rec = store.upsert_vendor(body)
                self._send_json(201, rec)
                return
            if path == "/employees":
                if "employee_id" not in body:
                    self._send_json(400, {"error": "missing_employee_id"})
                    return
                rec = store.upsert_employee(body)
                self._send_json(201, rec)
                return
            if path == "/admin/reset":
                store.reset()
                self._send_json(200, {"status": "reset_ok", "domain": "D_IAM"})
                return
            self._send_json(404, {"error": "not_found"})

    return IAMRequestHandler


def main() -> int:
    default_state = Path(__file__).resolve().parent / "runtime_state"
    parser = argparse.ArgumentParser(description="Independent IAM & Vendor Snapshot Service (D_IAM).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18102)
    parser.add_argument("--db-path", default=str(default_state / "iam_vendor.db"))
    args = parser.parse_args()

    store = IAMVendorStore(Path(args.db_path))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"[iam_vendor_service] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

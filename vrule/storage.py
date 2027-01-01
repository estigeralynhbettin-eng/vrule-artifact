"""Pluggable durable state backends for VRULE's pre-signing payment gate.

Why persistence matters:
If a payment gate restarts while holding L3 rolling-window outflow totals only
in process memory, a compromised ERP could crash/restart the gateway to reset
its rolling cap C_cap. ``SQLiteStateStore`` persists every committed transfer,
approval usage count, known-payee registry, OOB hold queue, and replay-nonce
window atomically using SQLite WAL mode.

Production high-availability clusters can implement the same ``StateStore``
protocol backed by PostgreSQL or Redis without modifying the rule engine or
HTTP server.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class RollingWindowSnapshot:
    """Point-in-time read of all stateful counters prior to committing a transfer."""

    approval_uses_before: int
    approval_cum_amount_before: float
    account_window_outflow_before: float
    payee_window_outflow_before: float
    acct_payee_window_outflow_before: float
    off_hours_batch_outflow_before: float
    account_batch_window_count: int
    is_new_payee: bool


class StateStore(Protocol):
    """Storage interface for VRULE's online stateful accumulators and OOB queue."""

    def snapshot_features(
        self,
        *,
        approval_id: str | None,
        account_id: str,
        payee_id: str,
        now_ts: float,
        window_sec: float,
    ) -> RollingWindowSnapshot: ...

    def commit_disbursement(
        self,
        *,
        tx_id: str,
        approval_id: str | None,
        account_id: str,
        payee_id: str,
        amount: float,
        now_ts: float,
        channel: str,
        is_off_hours_or_weekend: bool,
        mark_payee_known: bool = True,
    ) -> None: ...

    def seed_known_payees(self, account_id: str, payees: list[str]) -> None: ...

    def enqueue_oob_hold(self, record: dict[str, Any]) -> dict[str, Any]: ...

    def list_oob_holds(self, limit: int = 200) -> list[dict[str, Any]]: ...

    def check_and_record_nonce(self, nonce: str, now_ts: float, ttl_sec: float = 300.0) -> bool:
        """Return True if nonce is fresh and newly recorded; False on replay."""
        ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class SQLiteStateStore:
    """Durable, crash-safe SQLite (WAL) state store for single-node deployments."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS committed_transfers (
                tx_id TEXT PRIMARY KEY,
                approval_id TEXT,
                account_id TEXT NOT NULL,
                payee_id TEXT NOT NULL,
                amount REAL NOT NULL,
                ts REAL NOT NULL,
                channel TEXT NOT NULL,
                is_off_hours_or_weekend INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_tx_account_ts
                ON committed_transfers (account_id, ts);
            CREATE INDEX IF NOT EXISTS idx_tx_payee_ts
                ON committed_transfers (payee_id, ts);
            CREATE INDEX IF NOT EXISTS idx_tx_approval
                ON committed_transfers (approval_id);

            CREATE TABLE IF NOT EXISTS known_payees (
                account_id TEXT NOT NULL,
                payee_id TEXT NOT NULL,
                first_seen_ts REAL NOT NULL,
                PRIMARY KEY (account_id, payee_id)
            );

            CREATE TABLE IF NOT EXISTS oob_holds (
                hold_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_id TEXT NOT NULL,
                created_at_ts REAL NOT NULL,
                layer TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS request_nonces (
                nonce TEXT PRIMARY KEY,
                expires_at_ts REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def snapshot_features(
        self,
        *,
        approval_id: str | None,
        account_id: str,
        payee_id: str,
        now_ts: float,
        window_sec: float,
    ) -> RollingWindowSnapshot:
        cutoff = float(now_ts) - float(window_sec)
        t_now = float(now_ts)
        with self._lock:
            if approval_id:
                apr_row = self._conn.execute(
                    """
                    SELECT COUNT(*) AS cnt, COALESCE(SUM(amount), 0.0) AS total
                    FROM committed_transfers
                    WHERE approval_id = ?
                    """,
                    (approval_id,),
                ).fetchone()
                uses_before = int(apr_row["cnt"])
                cum_before = float(apr_row["total"])
            else:
                uses_before = 0
                cum_before = 0.0

            # No upper-bound ts filter: prevents backdated ERP payload timestamps
            # from hiding already-committed disbursements inside the active window.
            acct_out = float(
                self._conn.execute(
                    """
                    SELECT COALESCE(SUM(amount), 0.0)
                    FROM committed_transfers
                    WHERE account_id = ? AND ts >= ?
                    """,
                    (account_id, cutoff),
                ).fetchone()[0]
            )
            payee_out = float(
                self._conn.execute(
                    """
                    SELECT COALESCE(SUM(amount), 0.0)
                    FROM committed_transfers
                    WHERE payee_id = ? AND ts >= ?
                    """,
                    (payee_id, cutoff),
                ).fetchone()[0]
            )
            acct_payee_out = float(
                self._conn.execute(
                    """
                    SELECT COALESCE(SUM(amount), 0.0)
                    FROM committed_transfers
                    WHERE account_id = ? AND payee_id = ? AND ts >= ?
                    """,
                    (account_id, payee_id, cutoff),
                ).fetchone()[0]
            )
            off_batch_out = float(
                self._conn.execute(
                    """
                    SELECT COALESCE(SUM(amount), 0.0)
                    FROM committed_transfers
                    WHERE account_id = ?
                      AND channel = 'batch'
                      AND is_off_hours_or_weekend = 1
                      AND ts >= ?
                    """,
                    (account_id, cutoff),
                ).fetchone()[0]
            )
            batch_cnt = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM committed_transfers
                    WHERE account_id = ? AND channel = 'batch' AND ts >= ?
                    """,
                    (account_id, cutoff),
                ).fetchone()[0]
            )
            known_row = self._conn.execute(
                """
                SELECT 1 FROM known_payees WHERE account_id = ? AND payee_id = ?
                """,
                (account_id, payee_id),
            ).fetchone()
            is_new = known_row is None

        return RollingWindowSnapshot(
            approval_uses_before=uses_before,
            approval_cum_amount_before=cum_before,
            account_window_outflow_before=acct_out,
            payee_window_outflow_before=payee_out,
            acct_payee_window_outflow_before=acct_payee_out,
            off_hours_batch_outflow_before=off_batch_out,
            account_batch_window_count=batch_cnt,
            is_new_payee=is_new,
        )

    def commit_disbursement(
        self,
        *,
        tx_id: str,
        approval_id: str | None,
        account_id: str,
        payee_id: str,
        amount: float,
        now_ts: float,
        channel: str,
        is_off_hours_or_weekend: bool,
        mark_payee_known: bool = True,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO committed_transfers (
                    tx_id, approval_id, account_id, payee_id, amount, ts, channel, is_off_hours_or_weekend
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx_id,
                    approval_id,
                    account_id,
                    payee_id,
                    float(amount),
                    float(now_ts),
                    str(channel),
                    1 if is_off_hours_or_weekend else 0,
                ),
            )
            if mark_payee_known:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO known_payees (account_id, payee_id, first_seen_ts)
                    VALUES (?, ?, ?)
                    """,
                    (account_id, payee_id, float(now_ts)),
                )
            self._conn.commit()

    def seed_known_payees(self, account_id: str, payees: list[str]) -> None:
        now = time.time()
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO known_payees (account_id, payee_id, first_seen_ts)
                VALUES (?, ?, ?)
                """,
                [(account_id, str(p), now) for p in payees],
            )
            self._conn.commit()

    def enqueue_oob_hold(self, record: dict[str, Any]) -> dict[str, Any]:
        now = float(record.get("timestamp", time.time()))
        tx_id = str(record.get("tx_id", ""))
        layer = str(record.get("layer", "OOB_HOLD"))
        reason = str(record.get("reason", "manual_review_required"))
        payload_json = json.dumps(record, sort_keys=True)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO oob_holds (tx_id, created_at_ts, layer, reason, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tx_id, now, layer, reason, payload_json),
            )
            self._conn.commit()
            hold_id = int(cur.lastrowid)
        out = dict(record)
        out["hold_id"] = hold_id
        return out

    def list_oob_holds(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT hold_id, tx_id, created_at_ts, layer, reason, payload_json
                FROM oob_holds
                ORDER BY hold_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            item = json.loads(r["payload_json"])
            item["hold_id"] = int(r["hold_id"])
            items.append(item)
        return items

    def check_and_record_nonce(self, nonce: str, now_ts: float, ttl_sec: float = 300.0) -> bool:
        t_now = float(now_ts)
        with self._lock:
            self._conn.execute("DELETE FROM request_nonces WHERE expires_at_ts < ?", (t_now,))
            existing = self._conn.execute(
                "SELECT 1 FROM request_nonces WHERE nonce = ?", (nonce,)
            ).fetchone()
            if existing is not None:
                self._conn.commit()
                return False
            self._conn.execute(
                "INSERT INTO request_nonces (nonce, expires_at_ts) VALUES (?, ?)",
                (nonce, t_now + float(ttl_sec)),
            )
            self._conn.commit()
            return True

    def reset(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                DELETE FROM committed_transfers;
                DELETE FROM known_payees;
                DELETE FROM oob_holds;
                DELETE FROM request_nonces;
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class MemoryStateStore(SQLiteStateStore):
    """In-memory SQLite store for ephemeral tests and benchmarks."""

    def __init__(self) -> None:
        super().__init__(":memory:")

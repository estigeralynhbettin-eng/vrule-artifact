"""Pluggable bank-signing and ERP-connector adapters for VRULE.

VRULE sits strictly outside the ERP host (domain D_SC) and holds exclusive
access to bank-signing credentials. To integrate a new bank rail or core
banking gateway, implement ``BankSignerAdapter.execute_transfer()``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class BankExecutionResult:
    """Outcome returned by a downstream bank/HSM signing adapter."""

    ok: bool
    status_code: int
    bank_tx_id: str | None = None
    raw_response: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class BankSignerAdapter(Protocol):
    """Protocol implemented by bank-side signing / settlement connectors."""

    name: str

    def execute_transfer(self, payment: dict[str, Any]) -> BankExecutionResult: ...


class DryRunBankAdapter:
    """Safe default adapter that never disburses real funds (shadow mode)."""

    name = "dry_run"

    def execute_transfer(self, payment: dict[str, Any]) -> BankExecutionResult:
        return BankExecutionResult(
            ok=True,
            status_code=200,
            bank_tx_id=f"DRYRUN-{payment.get('tx_id', 'TX')}",
            raw_response={"mode": "dry_run", "disbursed": False},
        )


class InMemoryBankLedgerAdapter:
    """Conservative double-entry sandbox bank ledger for local demos & tests."""

    name = "sandbox_ledger"

    def __init__(self, initial_balances: dict[str, float] | None = None) -> None:
        self.balances: dict[str, float] = dict(
            initial_balances
            or {
                "corp_treasury": 1_000_000.0,
                "vendor_acme": 0.0,
                "vendor_cloud": 0.0,
                "vendor_payroll": 0.0,
                "ext_attacker": 0.0,
            }
        )
        self.initial_total = sum(self.balances.values())
        self.ledger: list[dict[str, Any]] = []

    def execute_transfer(self, payment: dict[str, Any]) -> BankExecutionResult:
        src = str(payment.get("account_id", "corp_treasury"))
        dst = str(payment.get("payee", ""))
        amt = float(payment.get("amount", 0.0))
        if amt <= 0:
            return BankExecutionResult(ok=False, status_code=400, error="non_positive_amount")
        src_bal = self.balances.get(src, 0.0)
        if src_bal < amt:
            return BankExecutionResult(ok=False, status_code=409, error="insufficient_funds")
        self.balances[src] = round(src_bal - amt, 2)
        self.balances[dst] = round(self.balances.get(dst, 0.0) + amt, 2)
        bank_tx_id = f"BANK-{len(self.ledger) + 1:05d}"
        entry = {
            "bank_tx_id": bank_tx_id,
            "tx_id": str(payment.get("tx_id", "")),
            "from": src,
            "to": dst,
            "amount": amt,
            "ts": time.time(),
        }
        self.ledger.append(entry)
        return BankExecutionResult(
            ok=True,
            status_code=200,
            bank_tx_id=bank_tx_id,
            raw_response={"settled": True, "entry": entry},
        )

    def conservation_delta(self) -> float:
        return round(sum(self.balances.values()) - self.initial_total, 6)


class FineractBankAdapter:
    """Apache Fineract 1.14.0 REST connector (TLS verification ON by default)."""

    name = "apache_fineract"

    def __init__(
        self,
        *,
        base_url: str,
        username: str,
        password: str,
        tenant: str = "default",
        verify_tls: bool = True,
        timeout_sec: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.tenant = tenant
        self.verify_tls = verify_tls
        self.timeout_sec = float(timeout_sec)

    def execute_transfer(self, payment: dict[str, Any]) -> BankExecutionResult:
        import base64

        url = f"{self.base_url}/fineract-provider/api/v1/accounttransfers"
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("https", "http"):
            raise ValueError(f"Unsupported Fineract URL scheme: {parsed.scheme!r}")
        payload = {
            "fromOfficeId": int(payment.get("from_office_id", 1)),
            "fromClientId": int(payment.get("from_client_id", 1)),
            "fromAccountType": 2,
            "fromAccountId": int(payment["from_savings_id"]),
            "toOfficeId": int(payment.get("to_office_id", 1)),
            "toClientId": int(payment.get("to_client_id", 1)),
            "toAccountType": 2,
            "toAccountId": int(payment["to_savings_id"]),
            "dateFormat": "dd MMMM yyyy",
            "locale": "en",
            "transferDate": str(payment.get("transfer_date", "01 January 2026")),
            "transferAmount": round(float(payment["amount"]), 2),
            "transferDescription": str(payment.get("purpose", ""))[:180],
        }
        raw = json.dumps(payload).encode("utf-8")
        token = base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode("ascii")
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={
                "Authorization": f"Basic {token}",
                "Fineract-Platform-TenantId": self.tenant,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        ctx = ssl.create_default_context()
        if not self.verify_tls:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec, context=ctx) as resp:  # nosec B310
                body = json.loads(resp.read().decode("utf-8") or "{}")
                return BankExecutionResult(
                    ok=200 <= resp.status < 300,
                    status_code=resp.status,
                    bank_tx_id=str(body.get("resourceId", "")),
                    raw_response=body,
                )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            return BankExecutionResult(
                ok=False,
                status_code=exc.code,
                error=f"fineract_http_{exc.code}",
                raw_response={"detail": err_body[:500]},
            )
        except Exception as exc:
            return BankExecutionResult(ok=False, status_code=502, error=str(exc))


class WebhookBankAdapter:
    """Generic HMAC-SHA256 signed HTTPS webhook adapter for custom bank/HSM bridges."""

    name = "signed_webhook"

    def __init__(
        self,
        *,
        endpoint_url: str,
        signing_secret: str,
        verify_tls: bool = True,
        timeout_sec: float = 15.0,
    ) -> None:
        if not endpoint_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ValueError("Webhook endpoint must use https:// (or localhost for local testing)")
        self.endpoint_url = endpoint_url
        self.signing_secret = signing_secret.encode("utf-8")
        self.verify_tls = verify_tls
        self.timeout_sec = float(timeout_sec)

    def execute_transfer(self, payment: dict[str, Any]) -> BankExecutionResult:
        parsed = urllib.parse.urlparse(self.endpoint_url)
        if parsed.scheme not in ("https", "http"):
            raise ValueError(f"Unsupported webhook URL scheme: {parsed.scheme!r}")
        raw = json.dumps(payment, sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig = hmac.new(self.signing_secret, raw, hashlib.sha256).hexdigest()
        req = urllib.request.Request(
            self.endpoint_url,
            data=raw,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-VRULE-Signature-256": f"sha256={sig}",
            },
        )
        ctx = ssl.create_default_context()
        if not self.verify_tls:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec, context=ctx) as resp:  # nosec B310
                body = json.loads(resp.read().decode("utf-8") or "{}")
                return BankExecutionResult(
                    ok=200 <= resp.status < 300,
                    status_code=resp.status,
                    bank_tx_id=str(body.get("bank_tx_id") or body.get("id") or ""),
                    raw_response=body,
                )
        except urllib.error.HTTPError as exc:
            return BankExecutionResult(ok=False, status_code=exc.code, error=f"webhook_http_{exc.code}")
        except Exception as exc:
            return BankExecutionResult(ok=False, status_code=502, error=str(exc))

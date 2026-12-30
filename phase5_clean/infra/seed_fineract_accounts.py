"""Seed corporate treasury and counterparty savings accounts in live Apache Fineract 1.14.0.

Creates a zero-interest USD corporate settlement savings product, clients,
and funded active savings accounts via the Fineract REST API, then writes a
portable manifest JSON for downstream sidecar tests and golden snapshots.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_ACCOUNTS = [
    {
        "alias": "corp_treasury",
        "external_id": "CORP-TREASURY-001",
        "firstname": "Corporate",
        "lastname": "Treasury",
        "initial_deposit": 500000.00,
    },
    {
        "alias": "vendor_acme",
        "external_id": "VENDOR-ACME-001",
        "firstname": "Acme",
        "lastname": "Industrial",
        "initial_deposit": 1000.00,
    },
    {
        "alias": "vendor_cloud",
        "external_id": "VENDOR-CLOUD-002",
        "firstname": "CloudCore",
        "lastname": "Logistics",
        "initial_deposit": 1000.00,
    },
    {
        "alias": "vendor_new",
        "external_id": "VENDOR-NEW-003",
        "firstname": "Horizon",
        "lastname": "Precision",
        "initial_deposit": 1000.00,
    },
    {
        "alias": "vendor_late",
        "external_id": "VENDOR-LATE-004",
        "firstname": "LateOnboard",
        "lastname": "Consulting",
        "initial_deposit": 1000.00,
    },
    {
        "alias": "payroll_clearing",
        "external_id": "PAYROLL-CLEARING-005",
        "firstname": "Payroll",
        "lastname": "Clearing",
        "initial_deposit": 1000.00,
    },
    {
        "alias": "ext_attacker",
        "external_id": "EXT-OFFSHORE-999",
        "firstname": "External",
        "lastname": "Offshore",
        "initial_deposit": 100.00,
    },
]


class FineractClient:
    def __init__(self, base_url: str, username: str, password: str, tenant: str = "default") -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.auth = (username, password)
        self.session.verify = False
        self.session.headers.update(
            {
                "Fineract-Platform-TenantId": tenant,
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self.session.get(f"{self.base_url}{path}", params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, payload: dict[str, Any], params: dict[str, Any] | None = None) -> Any:
        resp = self.session.post(f"{self.base_url}{path}", json=payload, params=params, timeout=30)
        if not resp.ok:
            raise RuntimeError(f"POST {path} failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def ensure_currency(self, code: str = "USD") -> None:
        cur = self.get("/fineract-provider/api/v1/currencies")
        selected = [c["code"] for c in cur.get("selectedCurrencyOptions", [])]
        if code not in selected:
            updated = sorted(set(selected + [code]))
            resp = self.session.put(
                f"{self.base_url}/fineract-provider/api/v1/currencies",
                json={"currencies": updated},
                timeout=30,
            )
            resp.raise_for_status()

    def ensure_savings_product(self, name: str, short_name: str, currency: str = "USD") -> int:
        products = self.get("/fineract-provider/api/v1/savingsproducts")
        for prod in products:
            if prod.get("shortName") == short_name or prod.get("name") == name:
                return int(prod["id"])
        payload = {
            "name": name,
            "shortName": short_name,
            "description": "Corporate ERP-to-Bank settlement account product",
            "currencyCode": currency,
            "digitsAfterDecimal": 2,
            "inMultiplesOf": 0,
            "nominalAnnualInterestRate": 0,
            "interestCompoundingPeriodType": 1,
            "interestPostingPeriodType": 4,
            "interestCalculationType": 1,
            "interestCalculationDaysInYearType": 365,
            "accountingRule": 1,
            "locale": "en",
        }
        res = self.post("/fineract-provider/api/v1/savingsproducts", payload)
        return int(res["resourceId"])

    def ensure_client(self, external_id: str, firstname: str, lastname: str, active_date: str) -> int:
        existing = self.get("/fineract-provider/api/v1/clients", params={"externalId": external_id})
        items = existing.get("pageItems", []) if isinstance(existing, dict) else existing
        for item in items:
            if item.get("externalId") == external_id:
                return int(item["id"])
        payload = {
            "officeId": 1,
            "legalFormId": 1,
            "firstname": firstname,
            "lastname": lastname,
            "externalId": external_id,
            "active": True,
            "activationDate": active_date,
            "submittedOnDate": active_date,
            "dateFormat": "dd MMMM yyyy",
            "locale": "en",
        }
        res = self.post("/fineract-provider/api/v1/clients", payload)
        return int(res["clientId"])

    def ensure_savings_account(
        self,
        client_id: int,
        product_id: int,
        external_id: str,
        open_date: str,
        initial_deposit: float,
    ) -> dict[str, Any]:
        existing = self.get(f"/fineract-provider/api/v1/clients/{client_id}/accounts")
        for acct in existing.get("savingsAccounts", []):
            if acct.get("productId") == product_id:
                detail = self.get(f"/fineract-provider/api/v1/savingsaccounts/{acct['id']}")
                return {
                    "savings_id": int(detail["id"]),
                    "account_no": str(detail["accountNo"]),
                    "client_id": int(client_id),
                    "balance": float(detail.get("summary", {}).get("accountBalance", 0.0)),
                }

        create_payload = {
            "clientId": client_id,
            "productId": product_id,
            "externalId": f"SAV-{external_id}",
            "submittedOnDate": open_date,
            "dateFormat": "dd MMMM yyyy",
            "locale": "en",
        }
        created = self.post("/fineract-provider/api/v1/savingsaccounts", create_payload)
        savings_id = int(created["savingsId"])

        self.post(
            f"/fineract-provider/api/v1/savingsaccounts/{savings_id}",
            {"approvedOnDate": open_date, "dateFormat": "dd MMMM yyyy", "locale": "en"},
            params={"command": "approve"},
        )
        self.post(
            f"/fineract-provider/api/v1/savingsaccounts/{savings_id}",
            {"activatedOnDate": open_date, "dateFormat": "dd MMMM yyyy", "locale": "en"},
            params={"command": "activate"},
        )
        if initial_deposit > 0:
            self.post(
                f"/fineract-provider/api/v1/savingsaccounts/{savings_id}/transactions",
                {
                    "transactionDate": open_date,
                    "transactionAmount": round(initial_deposit, 2),
                    "paymentTypeId": 1,
                    "dateFormat": "dd MMMM yyyy",
                    "locale": "en",
                },
                params={"command": "deposit"},
            )

        detail = self.get(f"/fineract-provider/api/v1/savingsaccounts/{savings_id}")
        return {
            "savings_id": int(detail["id"]),
            "account_no": str(detail["accountNo"]),
            "client_id": int(client_id),
            "balance": float(detail.get("summary", {}).get("accountBalance", 0.0)),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed live Apache Fineract 1.14.0 savings accounts.")
    parser.add_argument("--base-url", default="https://127.0.0.1:8443")
    parser.add_argument("--username", default="mifos")
    parser.add_argument("--password", default="password")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--open-date", default="01 January 2025")
    parser.add_argument(
        "--manifest-out",
        default=str(Path(__file__).resolve().parent / "snapshots" / "fineract_seed_manifest.json"),
    )
    args = parser.parse_args()

    client = FineractClient(args.base_url, args.username, args.password, args.tenant)
    offices = client.get("/fineract-provider/api/v1/offices")
    client.ensure_currency("USD")
    product_id = client.ensure_savings_product(
        name="Corporate Treasury Settlement",
        short_name="CTS1",
        currency="USD",
    )

    seeded: dict[str, Any] = {}
    for spec in DEFAULT_ACCOUNTS:
        cid = client.ensure_client(
            external_id=spec["external_id"],
            firstname=spec["firstname"],
            lastname=spec["lastname"],
            active_date=args.open_date,
        )
        acct = client.ensure_savings_account(
            client_id=cid,
            product_id=product_id,
            external_id=spec["external_id"],
            open_date=args.open_date,
            initial_deposit=float(spec["initial_deposit"]),
        )
        acct["external_id"] = spec["external_id"]
        acct["alias"] = spec["alias"]
        seeded[spec["alias"]] = acct

    manifest = {
        "seeded_utc": datetime.now(timezone.utc).isoformat(),
        "fineract_base_url": args.base_url,
        "tenant": args.tenant,
        "office_count": len(offices),
        "savings_product_id": product_id,
        "open_date": args.open_date,
        "accounts": seeded,
    }
    out_path = Path(args.manifest_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

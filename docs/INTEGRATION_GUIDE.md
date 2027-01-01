# VRULE Product Architecture, Compatibility & Integration Guide

[English](INTEGRATION_GUIDE.md) | [简体中文](INTEGRATION_GUIDE_CN.md)

VRULE is a **non-invasive pre-signing payment gate** deployed outside the ERP host (independent domain `D_SC`). It holds exclusive access to bank-signing credentials (HSM / smart-card gateway / cloud bank-direct API key) so that even a compromised ERP server cannot bypass cross-trust-domain checks or drain funds past a rolling loss cap.

---

## 1. Technology Stack & Compatibility Matrix

| Dimension | Supported Today (`v1.1.0`) | Production Scaling Path |
| :--- | :--- | :--- |
| **Core Language** | **Python 3.10–3.12** (stdlib + `cryptography` only for production gate runtime; `0.005–0.223 ms` L1 CPU latency for 10–500 rules) | Single auditable AST engine shared with the peer-reviewed formal verifier. Ultra-high-TPS payment switches can implement the same `openapi.yaml` + `vrule-ast-v1` JSON schema in Go/Rust without changing any ERP or bank integration. |
| **Operating Systems** | **Linux** (x86_64 / ARM64), **macOS** (Apple Silicon & Intel), **Windows 10/11**, **Docker / Kubernetes** | Hardened non-root Linux container (`Dockerfile`, `read_only: true`, `cap_drop: [ALL]`). |
| **State Databases** | Built-in **SQLite (WAL, crash-safe)** for single-node rolling caps, OOB queue, and replay nonces; **PostgreSQL 16** for Apache Fineract sandbox | Pluggable `StateStore` protocol (`vrule/storage.py`) ready for **PostgreSQL**, **MySQL**, or **Redis** in multi-node HA clusters. |
| **ERP / AP / Treasury Systems** | **ERP-agnostic JSON/HTTPS** — zero modification to ERP internals. Works with any enterprise ERP, open-source ERP (e.g., Odoo, ERPNext), or custom finance backend capable of sending HTTP payment orders | Thin ERP connector maps your ERP's payment payload to `PaymentOrderRequest` in [openapi.yaml](../openapi.yaml). |
| **Approval & Vendor Domains** | Independent Ed25519 OA approval service (`D_OA`) + point-in-time vendor master snapshot (`D_IAM`) | Connect your existing approval/OA system (signing canonical payment fields with Ed25519 or HSM) and read-only vendor master snapshot endpoint. |
| **Bank / Signing Rails** | Built-in `DryRunBankAdapter` (shadow rollout), `FineractBankAdapter` (Apache Fineract 1.14.0, TLS verified by default), and `WebhookBankAdapter` (HMAC-SHA256 signed HTTPS bridge) | Implement `BankSignerAdapter.execute_transfer()` (`vrule/adapters.py`) for corporate HSM/smart-card gateways, ISO 20022 `pain.001` bridges, or cloud bank APIs. |

---

## 2. Three-Stage Zero-Risk Rollout Plan

1. **Stage 1 — Shadow Dry-Run (Zero Disruption, Zero LLM)**
   Point your ERP outbound payment hook (or message queue mirror) to `POST /api/v1/payments/dry-run`. VRULE evaluates Ed25519 signatures, `D_IAM` snapshots, L1 AST rules, and L3 rolling caps without calling the bank (`bank_called: false`). Tune caps and baseline rules until false blocks are 0%.
2. **Stage 2 — Live Deterministic Gate (L1 + L3, Still Zero LLM)**
   Revoke bank-signing credentials from the ERP host and grant them exclusively to VRULE (`D_SC`). Switch ERP calls to `POST /api/v1/payments/authorize`. Deterministic L1 rules + L3 rolling caps enforce immediate containment with sub-millisecond overhead.
3. **Stage 3 — Optional Grey-Zone L2 & Off-Path CVOSC Rule Evolution**
   Enable L2 semantic checks only for high-value grey-zone payments (legitimate signature + whitelisted vendor, e.g., compromised approver) and run off-path CVOSC rule drafting only if your payment workflows drift frequently across months.

---

## 3. API Quick Reference & Code Examples

Full OpenAPI 3.1 contract: [openapi.yaml](../openapi.yaml).

### Authorize a Payment Order (`curl`)

```bash
curl -X POST http://127.0.0.1:18100/api/v1/payments/authorize \
  -H "Content-Type: application/json" \
  -H "X-ERP-Client-Id: erp-prod-01" \
  -H "X-ERP-Client-Secret: $VRULE_ERP_CLIENT_SECRET" \
  -H "X-Request-Nonce: $(uuidgen)" \
  -H "X-Request-Timestamp: $(date +%s)" \
  -d '{
    "tx_id": "PAY-2026-0001",
    "account_id": "corp_treasury",
    "initiator": "emp_alice",
    "payee": "vendor_acme",
    "amount": 12000.0,
    "timestamp": 1781085600,
    "channel": "single",
    "purpose": "Q2 industrial fasteners invoice #4401",
    "approval": {
      "approval_id": "OA-2026-00412",
      "initiator": "emp_alice",
      "approver": "mgr_bob",
      "approved_payee": "vendor_acme",
      "approved_amount": 12000.0,
      "purpose": "Q2 industrial fasteners invoice #4401",
      "timestamp_t_a": 1781085480,
      "batch_authorized": false,
      "ed25519_sig": "<64-byte-hex-signature-from-D_OA>"
    }
  }'
```

### Possible Decisions & HTTP Status Codes

| HTTP | `decision` | Meaning | Funds Moved? |
| :--- | :--- | :--- | :--- |
| `200` | `ALLOW` | Passed L1, L2, and L3; signed and settled via bank adapter | Yes |
| `200` | `ALLOW_DRY_RUN` | Passed all layers in shadow mode (`/api/v1/payments/dry-run`) | No |
| `403` | `DENY` | Blocked pre-signing by deterministic L1 typed AST rule | No |
| `202` | `HOLD_OOB` | Enqueued in persistent OOB hold queue (L2 conflict or L3 cap breach) | No |
| `401` | `erp_unauthorized` / `admin_unauthorized` | Invalid client or admin credential (constant-time rejected) | No |
| `409` | `replay_rejected` | Duplicate or expired `X-Request-Nonce` | No |
| `413` | `payload_too_large` | Body exceeded 1 MiB limit | No |

### Python Client Example

```python
import os, time, uuid, requests

resp = requests.post(
    "https://vrule-gate.internal/api/v1/payments/dry-run",
    headers={
        "X-ERP-Client-Id": "erp-prod-01",
        "X-ERP-Client-Secret": os.environ["VRULE_ERP_CLIENT_SECRET"],
        "X-Request-Nonce": str(uuid.uuid4()),
        "X-Request-Timestamp": str(int(time.time())),
    },
    json=payment_order_payload,
    timeout=10,
)
verdict = resp.json()
print(verdict["decision"], verdict["layer"], verdict["matched_rules"])
```

### Go / Java / Any ERP Adapter

Because VRULE uses standard JSON over HTTPS with header authentication, any Go (`net/http`), Java (`java.net.http.HttpClient` / Spring `RestClient`), ABAP/RFC bridge, or Node.js ERP connector integrates in under 40 lines against [openapi.yaml](../openapi.yaml).

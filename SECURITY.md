# Security Policy & Supply-Chain Governance

## Supported Versions

| Version | Status | Notes |
| :--- | :--- | :--- |
| `1.1.x` | Supported | Production-hardened `vrule` package, mandatory admin auth, SQLite WAL state, CI security gates |
| `1.0.0` | Frozen archival baseline | Initial manuscript reproducibility snapshot |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities (authentication bypass, DSL AST escape, signature verification flaw, or supply-chain compromise).

Instead, report privately via **GitHub Security Advisories** (`Security` -> `Report a vulnerability` in this repository). Include:

1. Affected component and commit / release version.
2. Minimal reproduction steps or proof-of-concept payload.
3. Impact assessment (e.g., L1 bypass, admin auth bypass, state reset, DoS).

We aim to acknowledge reports within 72 hours and publish coordinated fixes with regression tests.

## Core Security Guarantees & Hardening Boundaries

1. **Zero Dynamic Code Evaluation:** Every L1 policy rule is parsed into a bounded, strongly typed boolean AST (`MAX_AST_DEPTH = 4`, `MAX_ATOMS_PER_RULE = 8`) in `phase5_clean/src/dsl_engine.py`. Static AST verification enforces **zero** `eval()`, `exec()`, or `compile()` calls across the core engine and `vrule/` package.
2. **Fail-Closed Control Plane:** All `/admin/*` and `/api/v1/oob-queue` endpoints require constant-time (`hmac.compare_digest`) verification of `X-VRULE-Admin-Token` (or `Authorization: Bearer ...`). `vrule serve` refuses to start unless strong credentials (>= 16 chars) are provided via environment variables or `--dev-sandbox` is explicitly requested for localhost testing.
3. **Crash-Safe Rolling Cap Persistence:** Rolling window outflows (`<= C_cap`), approval replay counts, OOB holds, and replay nonces are stored in SQLite WAL (`PRAGMA synchronous=FULL`) so restarting the payment gate cannot reset loss limits.
4. **Transport & Request Hardening:** Request bodies are capped at 1 MiB (HTTP 413), replay nonces (`X-Request-Nonce` + `X-Request-Timestamp`) are enforced within a +/-300 s window (HTTP 409 on replay), and downstream TLS verification is enabled by default (`--insecure-sandbox-tls` is opt-in for local self-signed sandboxes only).
5. **Minimal Supply Chain & Continuous Auditing:** Production gate installation (`pip install .`) pulls **only one** external package (`cryptography`). Every push triggers GitHub Actions cross-OS verification (`ubuntu`, `macos`, `windows`), `bandit` static security scanning, `pip-audit` CVE scanning, and CycloneDX SBOM generation.
6. **Threat Model Boundary (TCB):** Domain `D_SC` (the pre-signing payment gate) is the minimized trusted computing base. Compromise of `D_SC` itself falls back to bank-side controls (bank transfer limits, beneficiary allowlists, and bank-channel out-of-band confirmation). Always deploy `D_SC` on a dedicated host/container isolated from `D_ERP`, `D_OA`, and `D_IAM`, behind mTLS or a mutually authenticated internal TLS terminator.

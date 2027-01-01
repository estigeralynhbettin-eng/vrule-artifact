# VRULE: Pre-Signing Cross-Trust-Domain Payment Gate

<p align="center">
  <a href="https://github.com/estigeralynhbettin-eng/vrule-artifact/actions/workflows/ci.yml"><img src="https://github.com/estigeralynhbettin-eng/vrule-artifact/actions/workflows/ci.yml/badge.svg" alt="CI &amp; Security"></a>
  <a href="https://estigeralynhbettin-eng.github.io/vrule-artifact/"><img src="https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-1E3A5F" alt="Live Interactive Demo"></a>
  <a href="https://colab.research.google.com/github/estigeralynhbettin-eng/vrule-artifact/blob/main/VRULE_OneClick_Verification.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="openapi.yaml"><img src="https://img.shields.io/badge/OpenAPI-3.1-2A7B76" alt="OpenAPI 3.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B76.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <strong>English</strong> | <a href="README_CN.md">简体中文</a> &nbsp;&bull;&nbsp;
  <a href="https://estigeralynhbettin-eng.github.io/vrule-artifact/">Live Browser Demo (EN)</a> &nbsp;&bull;&nbsp;
  <a href="https://estigeralynhbettin-eng.github.io/vrule-artifact/?lang=zh">在线演示 (中文)</a> &nbsp;&bull;&nbsp;
  <a href="docs/INTEGRATION_GUIDE.md">Integration Guide</a> &nbsp;&bull;&nbsp;
  <a href="SECURITY.md">Security Policy</a>
</p>

---

## What Is VRULE?

When an enterprise runs automated bank-direct corporate payments, bank signing credentials (HSM access, signing certificates, or cloud bank API keys) often sit right next to the ERP server. If an attacker compromises that ERP host, internal ERP approval checks can be bypassed to forge or tamper with outbound payment orders.

**VRULE** moves bank signing authority **outside the ERP** into an independent **pre-signing payment gate (`D_SC`)** that evaluates every outbound payment order across three sequential layers before signing:

1. **L1 — Sub-Millisecond Cross-Trust-Domain Rules (`0.005–0.223 ms`)**: Verifies independent Ed25519 approval signatures (`D_OA`), checks approval-time vendor master snapshots (`D_IAM`), and executes **zero-`eval()` typed AST rules**.
2. **L2 — Optional Grey-Zone Semantic Review**: Inspects only ambiguous high-value payment orders (valid signature + whitelisted vendor, e.g., compromised approver) using desensitized payment purposes, holding suspicious items out-of-band.
3. **L3 — Pure-Code Rolling Loss Cap (Proposition 1)**: Enforces crash-safe, detector-independent rolling window caps (`<= C_cap`). Even if L1 and L2 both have **0% recall** or L2 suffers a total outage, automated outflow cannot exceed `C_cap`.

Off-path **CVOSC** (Counterexample-Verified Off-Path Rule Compilation) drafts new L1 rules as business workflows evolve, requiring held-out certification on unseen clean transactions (`S_cert`) before promotion so poisoned labels or monthly business drift cannot trigger mass false blocks.

<p align="center">
  <img src="docs/figures/fig_p5_0_architecture_v6_en.png" alt="VRULE Five-Domain Pre-Signing Architecture" width="92%">
</p>

---

## Try It in 10 Seconds (Zero Setup or One Command)

| How You Want to Try VRULE | Setup Needed | Command / Link | What You Get |
| :--- | :--- | :--- | :--- |
| **1. Zero-Download Browser Demo** | None (1 click) | [Open Live Demo](https://estigeralynhbettin-eng.github.io/vrule-artifact/) | Interactive L1/L2/L3 simulator (with real BPIC 2019 drift & REST JSON inspector), 40-tx Apache Fineract 1.14.0 ledger explorer, and 35/35 paper audit |
| **2. Local 1-Command Live HTTP Gate Demo** | Python 3.10+ & `cryptography` | `python3 -X utf8 -m vrule demo` | Spins up the hardened HTTP payment gate with SQLite WAL persistence, fires 6 real attack/drift/outage scenarios over HTTP, verifies `$0.00` attacker gain |
| **3. Live Arbitrary-Seed Engine Run** | Python 3.10+ & `cryptography` | `python3 -X utf8 run_live_demo.py --seed 999` | Synthesizes a brand-new 8-wave payment stream for any `--seed`, runs real Ed25519 + AST + Clopper-Pearson + 200-burst Proposition 1 fuzzing in ~1 second |
| **4. Reviewer Full Paper Audit (35/35)** | Python 3 stdlib only (zero `pip`!) | `python3 -X utf8 verify_all.py` | Static zero-`eval()` audit, frozen prompt hashes, `SHA256SUMS.txt` integrity, 35/35 manuscript metrics, 40-tx Fineract raw re-sum, live engine walkthrough (or [1-click Colab](https://colab.research.google.com/github/estigeralynhbettin-eng/vrule-artifact/blob/main/VRULE_OneClick_Verification.ipynb)) |
| **5. One-Command Docker Deployment** | Docker Engine / Desktop | `docker compose up --build -d` | Runs hardened non-root VRULE Payment Gate on `127.0.0.1:18100` with persistent SQLite volume |

> **Double-click launchers:** macOS users can double-click `verify_mac.command`; Windows users can double-click `verify_windows.bat`; offline HTML works by opening `docs/index.html` directly (zero external CDNs).

---

## Product Specs, Compatibility & API at a Glance

| Dimension | Supported Today (`v1.1.0`) | Details & Links |
| :--- | :--- | :--- |
| **Language & Runtime** | **Python 3.10–3.12** (production gate requires **only** Python stdlib + `cryptography`) | Tiny, auditable supply chain; `0.005–0.223 ms` L1 AST latency (10–500 rules). Same JSON AST + OpenAPI contract supports Go/Rust data-plane drop-ins for ultra-high-TPS switches. |
| **Operating Systems** | **Linux**, **macOS** (Apple Silicon & Intel), **Windows**, **Docker / K8s** | Continuously tested across Ubuntu, macOS, and Windows in GitHub Actions. |
| **Databases** | Built-in **SQLite (WAL, crash-safe)** for rolling caps, OOB queue & nonces; **PostgreSQL 16** for Fineract sandbox | Pluggable `StateStore` interface (`vrule/storage.py`) ready for PostgreSQL / MySQL / Redis clusters. |
| **ERP Compatibility** | **ERP-agnostic JSON/HTTPS** (zero changes to ERP internals) | Works with any commercial enterprise ERP, open-source ERP (e.g., Odoo, ERPNext), or in-house finance system via a thin HTTP connector. |
| **Bank / Signer Adapters** | `DryRunBankAdapter` (shadow rollout), `FineractBankAdapter` (Apache Fineract 1.14.0), `WebhookBankAdapter` (HMAC-SHA256 HTTPS) | Extend `BankSignerAdapter` in `vrule/adapters.py` for HSM / smart-card gateways or ISO 20022 bridges. |
| **REST API Contract** | Full **OpenAPI 3.1** specification in [openapi.yaml](openapi.yaml) | Supports live authorization (`POST /api/v1/payments/authorize`) and zero-risk shadow rollout (`POST /api/v1/payments/dry-run`). |

### Quick Install & Serve

```bash
pip install -e .                                      # Installs core gate (cryptography only!)
vrule demo                                            # 1-command live HTTP demo
vrule serve --dev-sandbox --state-db ./vrule_dev.db   # Start local sandbox server
vrule audit-rules vrule/rules/default_day0_rules.json # Statically verify ruleset (zero eval)
```

For full `curl` / Python / Go / Java examples and the 3-stage shadow-to-live enterprise rollout plan, see **[docs/INTEGRATION_GUIDE.md](docs/INTEGRATION_GUIDE.md)** ([中文接入指南](docs/INTEGRATION_GUIDE_CN.md)).

---

## Security & Supply-Chain Hardening

VRULE is built to be audited and deployed safely (full policy in [SECURITY.md](SECURITY.md)):

- **Zero Dynamic Code Execution:** Every L1 rule is parsed into a bounded, strongly typed boolean AST (`MAX_AST_DEPTH=4`, `MAX_ATOMS_PER_RULE=8`). Static AST checks verify **0** calls to `eval()`, `exec()`, or `compile()`.
- **Fail-Closed Admin Authentication:** All `/admin/*` and `/api/v1/oob-queue` endpoints enforce constant-time (`hmac.compare_digest`) verification of `X-VRULE-Admin-Token` / Bearer token.
- **Minimal Supply Chain & Pinned Locks:** Production runtime depends solely on `cryptography` (+ Python stdlib). Pinned dependencies live in `requirements-lock.txt`; CI runs `bandit`, `pip-audit`, and generates a CycloneDX SBOM on every push.
- **Defense-in-Depth Runtime Controls:** 1 MiB request-body DoS cap (HTTP 413), optional `X-Request-Nonce` + `X-Request-Timestamp` replay guard (HTTP 409), TLS certificate verification enabled by default, SQLite WAL persistence across restarts, and non-root read-only Docker hardening.

---

## For Paper Reviewers: Terminology Mapping & Full Reproducibility

This repository accompanies **VRULE: A Pre-Signing Cross-Trust-Domain Payment Gate with Verified Rule Evolution for Programmatic Corporate Payments in Large Enterprises** (submitted to *Journal of Information Security and Applications*).

To preserve byte-for-byte traceability with frozen experiment logs, raw JSON keys retain their experiment-stage identifiers. Use this table to map **Manuscript V6** terminology directly to repository identifiers:

| Manuscript V6 Term | Code / Frozen JSON Identifier | Notes |
| :--- | :--- | :--- |
| **L1** (Deterministic Pre-Signing AST Rules) | `L0_PRE_L1` / `l0_attack_offload` | Sub-millisecond typed cross-trust-domain rule layer |
| **L2** (Grey-Zone Semantic Review) | `L1` / `l1_sys1` / `l1_outage` | Optional semantic review for ambiguous high-value orders |
| **L3** (Pure-Code Rolling Loss Cap) | `CB` / `tiered_4d` / `C_cap` | Detector-independent rolling outflow circuit breaker (Proposition 1) |
| **CVOSC** (Off-Path Rule Compilation) | `L2` / `A8` / `A8_tiered_4d` | Counterexample-verified rule evolution gated by held-out `S_cert` |
| **Payment Order** | `transfer` / `payment` / `eval_waves` | Outbound programmatic corporate payment request from `D_ERP` |
| **Pre-Signing Payment Gate (`D_SC`)** | `vrule/server.py` & `phase5_clean/infra/sidecar_gateway.py` | Independent signing domain holding bank credentials |
| **E1 / E2 / E3 Benchmarks** | `phase6_scale/results/` & `phase5_clean/results/` | E1: 20-seed synthetic; E2: 10-seed BPIC 2019; E3: 40-tx Apache Fineract 1.14.0 |

### Full Reviewer Verification & Figure Regeneration

```bash
# 1. Zero-dependency core audit (35/35 metrics, SHA256SUMS, 40-tx Fineract re-sum)
python3 -X utf8 verify_all.py

# 2. Full unit, security, and 1,000-burst Proposition 1 fuzz tests + V6 figure regeneration
python3 -m pip install -e ".[paper]"
python3 -X utf8 -m pytest -v phase5_clean/tests/test_dsl_and_leakage.py tests/test_vrule_security_and_api.py
python3 -X utf8 run_live_demo.py --seed 999
python3 -X utf8 phase5_clean/scripts/plot_v6_compact_figures.py
```

### Optional Live Apache Fineract 1.14.0 Sandbox Replay

The pre-recorded 40-transfer replay is included in `phase5_clean/results/live_fineract_lossless_replay.json` and independently re-summed by `verify_all.py`. To run a fresh local core-banking sandbox with Docker:

```bash
docker compose -f phase5_clean/infra/docker-compose.fineract.yml up -d
python3 -X utf8 phase5_clean/infra/seed_fineract_accounts.py
python3 -X utf8 phase5_clean/infra/run_lossless_fineract_replay.py
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `vrule/` | Production-hardened Python 3 payment gate package (`engine.py`, `storage.py`, `adapters.py`, `server.py`, `demo.py`, `cli.py`, `rules/`) |
| `openapi.yaml`, `Dockerfile`, `docker-compose.yml` | OpenAPI 3.1 API specification and hardened non-root container deployment |
| `run_live_demo.py` | Concise arbitrary-seed live engine runner (`--seed 999`, zero API keys, zero Docker) |
| `verify_all.py` | Cross-platform verifier (AST safety, prompt hashes, `SHA256SUMS.txt`, 35/35 metrics, 40-tx Fineract re-sum, live engine walkthrough) |
| `tests/test_vrule_security_and_api.py` | Security, auth, DoS limit, SQLite persistence, and end-to-end HTTP API tests |
| `docs/` | Bilingual GitHub Pages interactive demo (`index.html`), integration guides, and V6 publication figures |
| `phase5_clean/`, `phase6_scale/` | Canonical zero-`eval()` DSL engine, frozen benchmark JSONs, Fineract sandbox infra, and 15-test DSL & fuzz suite |
| `SECURITY.md`, `SHA256SUMS.txt`, `requirements-lock.txt` | Security policy, artifact integrity hashes, and pinned dependency lockfile |
| `CLAIM_EVIDENCE_MATRIX.csv`, `RESULT_TRACEABILITY.csv` | Manuscript claim-to-JSON traceability tables |

## Data Provenance, License & Citation

- **No private enterprise payment data, private keys, or live credentials are included.** All Fineract replay amounts use synthetic test currency.
- **BPIC 2019** (public anonymized purchase-to-pay invoice log): 4TU.ResearchData (`doi:10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1`, CC BY 4.0).
- **Apache Fineract 1.14.0:** Open-source core banking platform (`https://fineract.apache.org/`).
- Released under the **[MIT License](LICENSE)**. Machine-readable citation metadata are in [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json).

# Changelog

## [1.1.0] - 2027-01-01

### Added
- **Installable `vrule` Python package (`pyproject.toml`)** with minimal production supply chain (Python stdlib + `cryptography` only) and one-command CLI (`vrule demo`, `vrule serve`, `vrule live-seed`, `vrule verify`, `vrule keygen`, `vrule audit-rules`).
- **Live arbitrary-seed engine runner (`run_live_demo.py --seed <N>`)** executing real Ed25519 signing/verification, typed AST evaluation, Clopper-Pearson certification, and 200-burst Proposition 1 fuzzing with zero API keys and zero Docker.
- **Crash-safe SQLite WAL state backend (`vrule/storage.py`)** persisting rolling-window L3 caps, approval replay counters, OOB hold queue, and replay nonces across gateway restarts.
- **OpenAPI 3.1 contract (`openapi.yaml`)**, hardened non-root **`Dockerfile` & `docker-compose.yml`**, `Makefile`, and bilingual integration guides (`docs/INTEGRATION_GUIDE.md` & `docs/INTEGRATION_GUIDE_CN.md`).
- **Bilingual front door**: pure-English `README.md` (with manuscript V6 terminology mapping) + plain-Chinese `README_CN.md` + upgraded GitHub Pages `docs/index.html` (default English + one-click `EN / 中文` switch & `?lang=zh`, interactive live REST JSON inspector, real BPIC 2019 drift scenario).
- **Automated CI & Supply-Chain Security**: cross-OS GitHub Actions workflow (`.github/workflows/ci.yml` on Linux, macOS, Windows), `bandit`, `pip-audit`, CycloneDX SBOM generation, `.github/dependabot.yml`, `SECURITY.md`, and `requirements-lock.txt`.
- **Expanded verification & tests**: `verify_all.py` now checks `SHA256SUMS.txt` integrity and executes the real `dsl_engine.py`; added Case A/B/C and 1,000-burst Proposition 1 fuzz tests in `phase5_clean/tests/test_dsl_and_leakage.py` plus full API/security tests in `tests/test_vrule_security_and_api.py`.

### Security & Fixes
- Enforced mandatory constant-time (`hmac.compare_digest`) admin token authentication on all `/admin/*` and `/api/v1/oob-queue` endpoints.
- Enabled TLS verification by default for downstream bank connectors (opt-in `--insecure-sandbox-tls` for local self-signed sandboxes only).
- Enforced 1 MiB HTTP request body cap (HTTP 413), optional replay-nonce protection (HTTP 409), and `0600` private key file permissions.
- Fixed `phase5_clean/infra/docker-compose.fineract.yml` default image tag to official `apache/fineract:1.14.0` and externalized sandbox DB credentials.
- Synced updated V6 architecture figure (`payment order` terminology) to `docs/figures/` and pruned unused legacy plotting scripts.

## [1.0.0] - 2026-12-31
- Initial public reproducibility artifact with 35/35 manuscript metric audit, 40-transfer Apache Fineract 1.14.0 replay, Colab notebook, and offline GitHub Pages verifier.

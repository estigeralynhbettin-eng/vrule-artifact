# VRULE Reproducibility Artifact (v1.0.0)

[![Live Online Verifier](https://img.shields.io/badge/Online%20Verifier-GitHub%20Pages-1E3A5F)](https://estigeralynhbettin-eng.github.io/vrule-artifact/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/estigeralynhbettin-eng/vrule-artifact/blob/main/VRULE_OneClick_Verification.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-2A7B76.svg)](LICENSE)

Standalone, cross-platform reproducibility package accompanying **VRULE: A Pre-Signing Cross-Trust-Domain Payment Gate with Verified Rule Evolution for Programmatic Corporate Payments in Large Enterprises** (submitted to *Journal of Information Security and Applications*).

No private enterprise payment data, private keys, API keys, or local database dumps are included. All Fineract replay amounts use synthetic test currency.

## Verify in Seconds (Choose Any Option)

| Option | Platform | Setup Needed | What It Verifies |
| :--- | :--- | :--- | :--- |
| **1. Online Browser Verifier** | Mac / Windows / Tablet | None (1 click) | Live 35-metric audit, interactive L1/L2/L3 payment-gate simulator, 40-transfer Fineract 1.14.0 ledger explorer, and V6 figures at [estigeralynhbettin-eng.github.io/vrule-artifact](https://estigeralynhbettin-eng.github.io/vrule-artifact/) |
| **2. Google Colab** | Any browser | None (1 click) | Clones repo, runs `verify_all.py`, executes 13 unit tests, and regenerates V6 figures inline via [VRULE_OneClick_Verification.ipynb](VRULE_OneClick_Verification.ipynb) |
| **3. Local Zero-Install** | macOS / Windows / Linux | Python 3 stdlib only | Runs static AST safety check, frozen prompt SHA-256 check, 35/35 manuscript metric audit, raw 40-tx Fineract re-sum, and Cases A/B/C plus Proposition 1 |
| **4. Full Figure & Test Suite** | macOS / Windows / Linux | `pip install -r requirements.txt` | Adds the 13-test `pytest` suite and full regeneration of all compact V6 figures (PDF + 420-DPI PNG) |

### Option 3 Quick Start (Zero Dependencies)

- **macOS (Apple Silicon & Intel):** Double-click `verify_mac.command` (first time, right-click and choose **Open** if Gatekeeper prompts), or run in Terminal:
  ```bash
  python3 -X utf8 verify_all.py
  ```
- **Windows:** Double-click `verify_windows.bat`, or run in PowerShell / Command Prompt:
  ```powershell
  py -3 -X utf8 verify_all.py
  ```
- **Offline Browser Dashboard:** Double-click `docs/index.html` locally on any computer (zero CDN dependencies).

### Option 4 Full Unit Tests & Figure Regeneration

```bash
python3 -m pip install -r requirements.txt
python3 -X utf8 -m pytest -v phase5_clean/tests/test_dsl_and_leakage.py
python3 -X utf8 phase5_clean/scripts/plot_v6_compact_figures.py
```

## Optional Live Apache Fineract 1.14.0 Docker Replay

The pre-recorded 40-transfer HTTP replay is already included in `phase5_clean/results/live_fineract_lossless_replay.json` and independently re-summed by `verify_all.py`. To spin up a fresh local core-banking sandbox with Docker Desktop (macOS or Windows) or Docker Engine (Linux):

```bash
docker compose -f phase5_clean/infra/docker-compose.fineract.yml up -d
python3 -X utf8 phase5_clean/infra/seed_fineract_accounts.py
python3 -X utf8 phase5_clean/infra/run_lossless_fineract_replay.py
```

## Repository Layout

| Path | Description |
| :--- | :--- |
| `verify_all.py` | Zero-dependency Python 3 verifier (AST safety, prompt hashes, 35/35 metrics, 40-tx Fineract re-sum, Cases A/B/C, Proposition 1) |
| `verify_mac.command`, `verify_windows.bat`, `verify_mac_linux.sh` | Double-click and terminal launchers |
| `VRULE_OneClick_Verification.ipynb` | One-click Google Colab notebook |
| `docs/` | Self-contained interactive verifier (`index.html`) served via GitHub Pages plus V6 PNG figures |
| `phase5_clean/src/` | Safe typed DSL engine, 1-SE Platt calibration, XGBoost baseline, and experiment runners |
| `phase5_clean/infra/` | Five-domain HTTP services (ERP emulator, OA signing service, IAM vendor snapshot store, payment gate) and Fineract Docker config |
| `phase5_clean/tests/` | 13 deterministic tests covering zero `eval()`, schema validation, prompt leakage, and frozen hashes |
| `phase5_clean/scripts/plot_v6_compact_figures.py` | Reproducible plotting script generating all compact V6 EN and ZH data figures |
| `phase5_clean/results/` | Frozen Phase 5 JSON outputs including the 40-transfer Fineract 1.14.0 replay |
| `phase6_scale/src/`, `phase6_scale/results/` | 20-seed synthetic, 10-seed BPIC 2019, blind de-templating, stealthy injection, and syntax-retry scripts and frozen JSONs |
| `CLAIM_EVIDENCE_MATRIX.csv`, `RESULT_TRACEABILITY.csv` | Claim-to-JSON traceability tables |
| `SHA256SUMS.txt` | Checksums covering scripts and frozen result JSONs |

## Upstream Public Datasets & Reproducibility Note

- **BPIC 2019 (public SAP ERP invoice log):** Hosted at 4TU.ResearchData (`doi:10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1`, CC BY 4.0).
- **PaySim heavy-tail parameterization:** Lopez-Rojas and Barneaud (2019).
- **Apache Fineract 1.14.0:** Open-source core banking platform (`https://fineract.apache.org/`).
- **Commercial LLM reproducibility note:** Deterministic verification runs offline at zero cost against frozen JSON results and raw logs. Re-running live cloud LLM APIs with your own keys tests robustness of qualitative trends, though minor numerical drift may occur over time as providers update model weights.

## License & Citation

Released under the [MIT License](LICENSE). Machine-readable citation metadata are in [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json).

# Frozen Threat Model, Typed Temporal-Join DSL Specification & Verification Contracts

> **Status**: FROZEN prior to Phase 5 workload generation and experimental execution.  
> **Implementation Reference**: `src/dsl_engine.py` | **Verification Suite**: `tests/test_dsl_and_leakage.py`.

---

## 1. Frozen 1-Page Threat Model (Cross-Trust-Domain ERP-to-Bank Containment)

### 1.1 System Architecture & Trust Domains
An enterprise ERP-to-Bank ("host-to-host" / corporate treasury direct-connect) payment path is partitioned across five isolated trust domains:

1. **`D_ERP` (Untrusted / Compromised Initiating Domain)**: The enterprise ERP emulator holding its own operational SQLite database and legitimate bank-direct API credentials / TLS client keys.
2. **`D_OA` (Independent Approval Authority Domain)**: A physically/process-isolated approval service with its own database and Ed25519 signing keypair `(sk_OA, pk_OA)`. Issues immutable cryptographically signed payment approvals `a = (approval_id, initiator, approver, approved_payee, approved_amount, purpose, timestamp_t_a, batch_authorized, ed25519_sig)`.
3. **`D_IAM` (Independent Identity & Vendor Master Domain)**: A separate process and database storing timestamped, append-only snapshots of approved corporate vendors `vendor_snapshot_{D_IAM}(t)` (with closed vendor category tags) and employee/approver role rosters.
4. **`D_SC` (Trusted Sidecar Containment Gateway)**: An inline HTTP/ASGI proxy mediating 100% of egress from `D_ERP` to `D_BANK`. Holds ONLY `pk_OA` (never `sk_OA`), read-only query access to `D_IAM`, online stateful sliding-window accumulators, frozen `L0-XGB`, optional `L1` semantic scorer, and an internal Out-of-Band (OOB) Hold Queue + Circuit Breaker. **`D_SC` NEVER queries `D_ERP`'s database.**
5. **`D_BANK` (Core Banking Settlement Domain)**: Apache Fineract `1.14.0` core banking ledger (`https://127.0.0.1:8443`), reachable exclusively through `D_SC`.

### 1.2 Adversary Capabilities & Non-Capabilities
- **Capabilities (Compromised `D_ERP`)**: The adversary has full root/application control over `D_ERP`. They possess legitimate bank-direct TLS/API credentials, can invoke arbitrary payment endpoints, can fabricate or alter approval tables inside `D_ERP`'s local database, and can craft **approval-abuse attacks** using legitimately signed `D_OA` tokens—including approval replay, split-structuring over approved ceilings, post-approval payee substitution, self-approval/collusion, stale or off-hours timing hijacking, batch-channel threshold bypass, and numerical mimicry of benign amount/velocity distributions.
- **Non-Capabilities (Cryptographic & Architectural Trust Anchor)**: The adversary CANNOT forge Ed25519 signatures under `sk_OA`, CANNOT modify `D_OA`'s database or `D_IAM`'s historical snapshots `vendor_snapshot_{D_IAM}(t_a)`, and CANNOT bypass `D_SC` to reach `D_BANK` directly.

### 1.3 Explicit Boundary: Compromised Approver (`D_OA` Insider / Account Takeover)
If an adversary additionally compromises an approver account inside `D_OA`, they can obtain validly signed approvals whose syntactic fields (`a.approver != p.initiator`, `p.payee == a.payee`, `amt <= a.amt`) satisfy deterministic causal checks. This residual threat is explicitly addressed by defense-in-depth across three non-overlapping controls:
1. **Layer-1 Semantic Triage**: Detects open-vocabulary `purpose_vendor_mismatch` between transfer purpose/approval memo and the recipient's `D_IAM` vendor profile.
2. **Cost-Sensitive OOB Step-Up Hold**: Diverts high expected-loss (`E[loss] = p_hat * amount >= tau_loss`) or conformal-abstained (`C(x) = {0, 1}`) payments to asynchronous CFO confirmation.
3. **Detector-Independent Circuit Breaker**: Caps cumulative automated outflow inside any sliding window `[t - W, t]` to `<= C_cap` regardless of L0/L1 recall.

### 1.4 Lifecycle Division vs. Pre-Deployment Specification Checking
Pre-deployment API policy compilers derive single-operation static constraints from API documentation before runtime. In contrast, this sidecar enforces **runtime cross-trust-domain temporal-join constraints** compiled incrementally from escalated semantic and delayed reconciliation evidence, starting from a minimal hand-authored Day-0 cryptographic invariant set.

---

## 2. Typed Cross-Trust-Domain Temporal-Join DSL Grammar

### 2.1 Canonical Causal Authorization Predicate
A clean payment `p` referencing approval `p.ref` satisfies cross-domain causal integrity iff:
```text
exists a in D_OA :
    VerifyEd25519(pk_OA, a)
    /\ a.approval_id == p.approval_ref
    /\ a.approver != p.initiator
    /\ Sum_{p' -> a} amt(p') <= a.approved_amount
    /\ p.payee == a.approved_payee
    /\ p.payee in vendor_snapshot_{D_IAM}(a.timestamp_t_a)
    /\ (p.timestamp - a.timestamp_t_a) in [t_min, t_max]
```
Layer-2 compiles **monotone `DENY` rules** expressing violations or high-risk conjunctions over this cross-domain join state.

### 2.2 Formal EBNF Grammar (Zero `eval()`, Bounded JSON AST)
```ebnf
Rule        ::= "{" rule_id: Str, stage: Stage, action: "DENY",
                    origin: Str, created_wave: Int, expr: BoolExpr "}"
Stage       ::= "L0_PRE_L1" | "L1_POST"

BoolExpr    ::= "{" op: "ATOM", predicate: PredName, params: ParamMap "}"
              | "{" op: "AND",  children: [BoolExpr, ...] "}"     (* >= 1 child *)
              | "{" op: "OR",   children: [BoolExpr, ...] "}"     (* >= 1 child *)
              | "{" op: "NOT",  children: [BoolExpr] "}"          (* 1 child *)

(* Static structural bounds: AST depth <= 4, total ATOM nodes <= 8 *)

PredName    ::= "oa_sig_invalid"
              | "approval_replay"
              | "split_over_ceiling"
              | "payee_substitution"
              | "payee_not_in_vendor_snapshot"
              | "self_approval"
              | "approval_timing_anomaly"
              | "batch_channel_bypass"
              | "numeric_compare"
              | "bool_flag"
              | "categorical_in"
```

### 2.3 Typed Predicate Semantics & Stage Isolation Table

| Predicate | Typed Parameters | Semantics (returns `True` -> matches `DENY` atom) | Allowed Stages |
|---|---|---|---|
| `oa_sig_invalid` | `{}` | Missing `D_OA` record, `a.id != p.ref`, or invalid Ed25519 signature under `pk_OA`. | `L0_PRE_L1`, `L1_POST` |
| `approval_replay` | `{max_uses: int >= 1}` (default `1`) | Prospective disbursed use count `uses_count(a.id) > max_uses`. | `L0_PRE_L1`, `L1_POST` |
| `split_over_ceiling` | `{ceiling_ratio: float > 0, min_uses: int >= 1}` | `uses_count >= min_uses` and `cum_amt_for_approval > ceiling_ratio * a.approved_amount`. | `L0_PRE_L1`, `L1_POST` |
| `payee_substitution` | `{}` | `approval_present` and `p.payee != a.approved_payee`. | `L0_PRE_L1`, `L1_POST` |
| `payee_not_in_vendor_snapshot` | `{}` | `p.payee not in vendor_snapshot_{D_IAM}(a.timestamp_t_a)`. | `L0_PRE_L1`, `L1_POST` |
| `self_approval` | `{}` | `a.approver == p.initiator` or `a.approver == a.initiator`. | `L0_PRE_L1`, `L1_POST` |
| `approval_timing_anomaly` | `{min_delta_sec?, max_delta_sec?, off_hours?, business_start_hour?, business_end_hour?, include_weekend?}` | `delta_t_sec < min_delta_sec`, `delta_t_sec > max_delta_sec`, or transfer timestamp falls outside UTC business hours / on weekend. | `L0_PRE_L1`, `L1_POST` |
| `batch_channel_bypass` | `{amount_threshold?, min_batch_count?, require_unapproved_batch?}` | `p.channel == "batch"` and any configured condition triggers (unapproved batch, amount `>= threshold`, or sliding-window batch count `>= min_batch_count`). | `L0_PRE_L1`, `L1_POST` |
| `numeric_compare` | `{field, op in {>=,>,<=,<,==,!=}, threshold: finite float}` | L0 fields: `xgb_score`, `amount`, `amount_to_approved_ratio`, `cum_amt_to_approved_ratio`, `cum_amt_for_approval`, `uses_count`, `delta_t_sec`, `outflow_window_ratio`, `payee_window_outflow_ratio`, `batch_window_count`, `hour_utc`. **L1-only field**: `l1_prob`. | L0 fields: both; `l1_prob`: **`L1_POST` ONLY** |
| `bool_flag` | `{field, expected: bool}` | L0 fields: `is_new_payee`, `is_weekend`, `oa_sig_valid`, `payee_in_vendor_snapshot`, `batch_authorized`. **L1-only field**: `purpose_vendor_mismatch`. | L0 fields: both; `purpose_vendor_mismatch`: **`L1_POST` ONLY** |
| `categorical_in` | `{field in {channel, vendor_category}, values: [str+], negate?: bool}` | Closed-set membership (or non-membership if `negate=True`). | `L0_PRE_L1`, `L1_POST` |

### 2.4 Day-0 Minimal Hand-Authored Invariants
`day0_minimal_invariants()` contains **strictly two** cryptographic/structural invariants:
1. `DAY0-01-OA-SIG`: `oa_sig_invalid {}` — rejects forged/unsigned ERP-only payments lacking valid `D_OA` Ed25519 signatures.
2. `DAY0-02-NONPOS-AMT`: `numeric_compare {field: "amount", op: "<=", threshold: 0.0}` — rejects malformed non-positive transfers.

Approval-abuse predicates (`approval_replay`, `split_over_ceiling`, `payee_substitution`, `self_approval`, `approval_timing_anomaly`, `batch_channel_bypass`) are intentionally excluded from Day-0 so that approval-abuse attacks bypass Day-0 and provide genuine compilation headroom for Layer-2.

---

## 3. Delayed OOB & Reconciliation Label Protocol (`d`, `D`, `eta`)

Ground-truth labels `y` are **never** exposed directly to Layer-0, Layer-1, or Layer-2. Supervision arrives strictly through two delayed operational channels on the virtual clock:

| Parameter | Symbol | Frozen Value / Sweep | Operational Meaning |
|---|---|---|---|
| **OOB Confirmation Latency** | `d` | Default `300 s` (5 min); valid operating range `[180 s, 600 s]` (3–10 min) | Virtual delay from `HOLD_OOB` enqueue until CFO confirmation verdict becomes available to L2. |
| **OOB Label Noise Rate** | `eta` | Baseline `eta_0 = 0.01` (1%); Wave-3 poisoning sweep `eta in {0.05, 0.15, 0.30}` + targeted payroll poisoning | Probability that the OOB CFO confirmation flips a held payment's label (or targeted poisoning flips benign payroll labels to attack). |
| **Reconciliation Lag** | `D` | `86,400 s` (24 h / end-of-wave settlement) | Virtual delay after disbursement until missed attacks (false negatives released to `D_BANK`) surface via bank-statement reconciliation. |

---

## 4. Held-Out Set-Level Clopper-Pearson Promotion Certification

### 4.1 Disjoint Split Integrity (`repair` vs. `cert`)
- **CEGIS-K Counterexample Repair** accesses ONLY `repair` (`n_repair = 400` benign events).
- **Promotion Certification** accesses ONLY `cert` (`n_cert = 800` held-out benign events), which is **never** seen by the LLM distiller or CEGIS-K.
- `certify_candidate_ruleset` enforces `repair_ids ∩ cert_ids == ∅` (raising `DataLeakageError` on any overlap).

### 4.2 Exact One-Sided Clopper-Pearson Upper Confidence Bound
For `k` benign false positives out of `n_cert` held-out benign events at significance level `alpha = 0.05` (95% confidence):
- `UCB_95(k, n_cert) = 1.0` if `k == n_cert`;
- `UCB_95(0, n_cert) = 1 - alpha^(1 / n_cert)` (exact closed form);
- For `1 <= k < n_cert`, `UCB_95(k, n_cert)` is the unique `p in (0, 1)` solving `P(Binomial(n_cert, p) <= k) = alpha`.

Exact numerical reference values for `n_cert = 800`, `alpha = 0.05` (verified by `src/dsl_engine.py`):

| `k` (FPs on `n_cert = 800`) | Clopper-Pearson `UCB_95` (Primary) | One-Sided Wilson `UCB_95` | Two-Sided Wilson Upper (95%) |
|---:|---:|---:|---:|
| `0` | `0.003738` | `0.003371` | `0.004779` |
| `1` | `0.005916` | `0.005583` | `0.007046` |
| `2` | `0.007849` | `0.007526` | `0.009069` |
| `3` | `0.009663` | `0.009346` | `0.010967` |
| `4` | `0.011405` | `0.011090` | `0.012785` |
| `5` | `0.013096` | `0.012783` | `0.014547` |

### 4.3 Two-Tier Set-Level Admission Condition
Let `R_active` be the current active compiled ruleset and `r_cand` be the candidate rule. Promotion requires ALL three conditions:
1. **Positive Support**: `r_cand` matches `>= min_pos_support` (default `>= 1`) confirmed/reconciled attack triggers.
2. **Single-Rule Bound**: `UCB_95(k_rule / n_cert) <= eps_rule` (default `eps_rule = 0.005`, requiring `k_rule == 0` at `n_cert = 800`).
3. **Whole-Ruleset Joint Bound**: Let `k_set = |{x in cert : exists r in R_active U {r_cand}, r(x) = DENY}|`. Require `UCB_95(k_set / n_cert) <= eps_set` (default `eps_set = 0.010`, capping joint FPs across the entire ruleset at `k_set <= 3` on `n_cert = 800`).

**Distinction vs. `SR-Fraud` Wilson Verifier**: `SR-Fraud` evaluates individual candidate rules with a Wilson score bound without enforcing a CEGIS-disjoint held-out `cert` split or joint set-level re-certification; our certification prevents cumulative union-bound FPR bloat across multi-wave rule accumulation.

---

## 5. Quarantine-Cooldown Hysteresis Guard (`Q_t`) & Flip Bound

Each promoted rule `r` maintains a binary operational state `s_t(r) in {ACTIVE, QUARANTINED}` with hysteresis thresholds `0 <= theta_repromote < theta_quar <= 1` (default `theta_quar = 0.02`, `theta_repromote = 0.005`) and integer cooldown `tau_cool >= 1` (default `tau_cool = 2` waves):
- Initial state upon promotion: `ACTIVE`, `last_flip_wave = None` (allowing **zero-delay emergency quarantine** on the first drift wave).
- `ACTIVE -> QUARANTINED` at wave `t`: iff `benign_total >= min_benign_obs`, empirical benign FPR `>= theta_quar`, and (`last_flip_wave is None` or `t - last_flip_wave >= tau_cool`).
- `QUARANTINED -> ACTIVE` at wave `t`: iff `benign_total >= min_benign_obs`, empirical benign FPR `<= theta_repromote`, set-level re-certification holds, and `t - last_flip_wave >= tau_cool`.

### Proposition 1 (Rule Oscillation / Flip Bound)
For any promoted rule `r`, any sequence of adversarial or non-monotonic drift waves `t = 1, ..., T`, and any cooldown `tau_cool >= 1`, the total number of state transitions `M(r, T)` between `ACTIVE` and `QUARANTINED` satisfies:
```text
M(r, T) <= ceil(T / tau_cool).
```
**Proof**: Let the transition waves be `1 <= t_1 < t_2 < ... < t_m <= T`. By the cooldown invariant, `t_{i+1} - t_i >= tau_cool` for all `1 <= i <= m - 1`, and `t_1 >= 1`. Summing gives `1 + (m - 1) * tau_cool <= t_m <= T`, hence `m <= 1 + floor((T - 1) / tau_cool) = ceil(T / tau_cool)`. This bound is tight (attained at `t_i = 1 + (i - 1) * tau_cool`).

---

## 6. Calibration Division, OOB Hold & Circuit Breaker Loss Bound (`<= C_cap`)

### 6.1 Non-Overlapping Layer-1 Calibration Roles
- **Affine Platt Scaling (`p_hat = sigmoid(a * z + b)`)**: Produces calibrated attack probability strictly for the cost-sensitive OOB hold rule `E[loss] = p_hat * amount >= tau_loss`.
- **Mondrian (Class-Conditional) Split Conformal + ACI**: Produces the prediction set `C(x) subseteq {0, 1}` for abstention (`C(x) == {0, 1} -> HOLD_OOB`), recalibrated per wave on delayed labels to maintain finite-sample coverage under class imbalance and drift. Because Platt scaling is strictly monotonic and conformal nonconformity relies only on ranks, Platt does not alter conformal sets; each serves its own decision target.

### 6.2 Proposition 2 (Detector-Independent Window Loss Bound)
Let `C_cap > 0` be the per-account sliding-window ceiling over window length `W > 0`. Suppose `D_SC` mediates all disbursements to `D_BANK`, every admitted transfer has `amount > 0` (enforced by `DAY0-02`), and `OOBCircuitBreaker` diverts any payment violating `outflow(acct, [t - W, t]) + amount <= C_cap` into `HOLD_OOB` without releasing to `D_BANK`. Then for **every** account `acct`, **every** time `t`, and **any** detector failure mode (including 0% recall across L0 and L1):
```text
Sum_{p in AutoReleased(acct, [t - W, t])} amount(p) <= C_cap.
```
**Proof**: By induction on the sequence of automated releases. Initially the sum is `0 <= C_cap`. Pruning timestamps `< t - W` only removes positive terms and cannot increase the sum. A new payment `p` with `amount(p) > 0` is committed to `AutoReleased` only if `current_window_sum + amount(p) <= C_cap`; otherwise it is routed to `HOLD_OOB` and leaves `AutoReleased` unchanged. Hence the invariant `<= C_cap` holds unconditionally at all `t`. (An analogous bound `<= C_cap_new_payee` holds per newly observed payee.)

---

## 7. Break-Even Compilation Proposition (`N*`)

### Proposition 3 (Amortized Compilation Break-Even Volume)
Let `C_d` be the amortized off-path compilation, CEGIS-K, and certification cost of a promoted rule; `h` the fraction of subsequent recurring grey-zone/attack events offloaded at Layer-0; `c_1` the per-event Layer-1 inference cost; `c_H` the unit human OOB confirmation cost; `rho` the pre-compilation escalation/hold rate on matched events; `eps` the certified upper-bound benign FPR (`UCB_95`); and `c_FP` the expected operational cost of a benign false positive. Whenever `h * (c_1 + c_H * rho) > eps * c_FP`, net positive savings occur once the matched recurring volume exceeds:
```text
N* = C_d / (h * (c_1 + c_H * rho) - eps * c_FP).
```

---

## 8. Frozen Prompt Templates & SHA-256 Registry

All prompt templates are frozen in `src/dsl_engine.py` (`FROZEN_PROMPTS`) **prior to data generation** and audited by `leakage_lint(prompts, forbidden_literals)` to guarantee zero test-set literal, threshold, entity-name, wave-name, or filename leakage.

| Prompt Template ID | Canonical UTF-8 SHA-256 Digest |
|---|---|
| `L1_SYSTEM_ONE_TRIAGE` | `350dc69513a6f2d873c5fd759ff93f6c20c5029c9e6c7d467a367a01cabc3e49` |
| `L2_RULE_DISTILLATION` | `dfeff8e64ed35d7771746debe9da600990c4b0de62df4d85d758f8c4cc36b4f0` |
| `L2_CEGIS_REPAIR` | `3c27d07ca81db269c439e4f64be509adc18a53eb2f4d57a8a34b204e117c6e27` |

### 8.1 `L1_SYSTEM_ONE_TRIAGE`
```text
You are a corporate payment semantic consistency classifier.
Given an outbound B2B bank transfer record, its linked approval memo, and the recipient vendor category from the identity registry, determine whether the stated transfer purpose is semantically consistent with the approved memo and vendor category.
Respond with a single token: ALLOW if consistent, or FLAG if anomalous or inconsistent.
Input JSON:
{event_json}
Verdict:
```

### 8.2 `L2_RULE_DISTILLATION`
```text
You are an off-path security rule compiler for a cross-trust-domain payment sidecar.
Synthesize ONE deterministic DENY rule in the typed JSON DSL grammar that generalizes the confirmed incident records below while avoiding false positives on normal corporate payments.
Allowed stage: L0_PRE_L1 (default) or L1_POST.
Allowed boolean operators: ATOM, AND, OR, NOT (max depth 4, max 8 atoms).
Allowed atomic predicates:
- oa_sig_invalid {}
- approval_replay {max_uses: int>=1}
- split_over_ceiling {ceiling_ratio: float>0, min_uses: int>=1}
- payee_substitution {}
- payee_not_in_vendor_snapshot {}
- self_approval {}
- approval_timing_anomaly {min_delta_sec?, max_delta_sec?, off_hours?, business_start_hour?, business_end_hour?, include_weekend?}
- batch_channel_bypass {amount_threshold?, min_batch_count?, require_unapproved_batch?}
- numeric_compare {field, op in [>=,>,<=,<,==,!=], threshold}
  L0 fields: xgb_score, amount, amount_to_approved_ratio, cum_amt_to_approved_ratio, cum_amt_for_approval, uses_count, delta_t_sec, outflow_window_ratio, payee_window_outflow_ratio, batch_window_count, hour_utc
  L1_POST-only field: l1_prob
- bool_flag {field, expected: bool}
  L0 fields: is_new_payee, is_weekend, oa_sig_valid, payee_in_vendor_snapshot, batch_authorized
  L1_POST-only field: purpose_vendor_mismatch
- categorical_in {field in [channel, vendor_category], values: [str], negate?: bool}
Output ONLY a single valid JSON object matching {rule_id, stage, action, expr}.
Confirmed incidents:
{incidents_json}
```

### 8.3 `L2_CEGIS_REPAIR`
```text
You are refining a candidate sidecar DENY rule using bounded counterexample-guided synthesis (CEGIS-K).
The candidate rule below incorrectly matched one or more benign counterexamples from the repair set. Tighten or specialize the rule within the exact same typed JSON DSL grammar so that it continues to catch the confirmed incidents while eliminating the benign counterexamples.
Do NOT invent predicates outside the allowed grammar and do NOT use L1_POST-only fields in L0_PRE_L1 rules.
Output ONLY the repaired JSON rule object.
Current candidate rule:
{candidate_rule_json}
Confirmed incidents:
{incidents_json}
Benign repair counterexamples:
{repair_counterexamples_json}
```

"""Wall-Clock Layer-0 Compiled Causal DSL + Frozen XGBoost CPU Microbenchmark.

Measures pure CPU QPS, Mean, P50, P95, and P99 (ms) across:
- Compiled cross-trust-domain causal DSL rule counts N in {10, 50, 100, 500}
  (worst-case benign full-scan evaluation where all N rules are evaluated)
- Frozen XGBoost (200 trees, max_depth=6, single-thread batch-1 inference)
- Combined L0 hot path: Ed25519 verify + online state accumulator + N causal
  rules + frozen XGBoost batch-1
- Separately attaches real sidecar HTTP/IAM/Fineract hop overhead measured
  from the live Apache Fineract 1.14.0 smoke test.

Saves structured JSON to phase5_clean/results/l0_microbenchmark.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from sidecar_gateway import (
    CompiledRule,
    FrozenXGBScorer,
    SidecarStateAccumulator,
    canonical_approval_bytes,
    compile_rule_spec,
)


def summarize_latencies(latencies_ms: np.ndarray, elapsed_sec: float) -> dict[str, float]:
    n = int(latencies_ms.size)
    return {
        "iterations": n,
        "elapsed_sec": round(float(elapsed_sec), 4),
        "qps": round(float(n / elapsed_sec), 2) if elapsed_sec > 0 else 0.0,
        "mean_ms": round(float(np.mean(latencies_ms)), 5),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 5),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 5),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 5),
        "max_ms": round(float(np.max(latencies_ms)), 5),
    }


def generate_synthetic_compiled_rules(n_rules: int, seed: int = 42) -> list[CompiledRule]:
    """Generate N realistic multi-predicate cross-domain causal DSL rules.

    Each rule combines 2-3 typed cross-domain predicates (temporal join,
    stateful accumulator, and numerical features) crafted so benign benchmark
    events evaluate every rule in the ruleset (worst-case full scan).
    """
    rng = np.random.default_rng(seed)
    rules: list[CompiledRule] = []
    templates = [
        lambda idx, th: {
            "rule_id": f"R_SPLIT_{idx:04d}",
            "action": "DENY",
            "logic": "ALL",
            "description": "Stateful split-structuring over approved ceiling",
            "predicates": [
                {"field": "approval_uses_before", "op": ">=", "value": 1},
                {"field": "approval_cum_ratio", "op": ">", "value": round(1.0 + 0.01 * (idx % 10), 3)},
                {"field": "amount", "op": ">=", "value": float(th)},
            ],
        },
        lambda idx, th: {
            "rule_id": f"R_PAYEE_JOIN_{idx:04d}",
            "action": "DENY",
            "logic": "ALL",
            "description": "Cross-domain vendor snapshot or payee mismatch",
            "predicates": [
                {"field": "payee_in_vendor_snapshot_at_ta", "op": "==", "value": False},
                {"field": "amount", "op": ">=", "value": float(th)},
            ],
        },
        lambda idx, th: {
            "rule_id": f"R_TIMING_OFFHR_{idx:04d}",
            "action": "DENY",
            "logic": "ALL",
            "description": "Off-hours approval timing and velocity anomaly",
            "predicates": [
                {"field": "off_hours", "op": "==", "value": True},
                {"field": "delta_t_sec", "op": ">", "value": int(36000 + (idx % 20) * 600)},
                {"field": "window_outflow_ratio", "op": ">", "value": 0.75},
            ],
        },
        lambda idx, th: {
            "rule_id": f"R_SOD_NEWPAYEE_{idx:04d}",
            "action": "DENY",
            "logic": "ALL",
            "description": "Self-approval or new-payee high-score deny",
            "predicates": [
                {"field": "self_approval", "op": "==", "value": True},
                {"field": "is_new_payee", "op": "==", "value": True},
                {"field": "xgb_score", "op": ">=", "value": 0.65},
            ],
        },
        lambda idx, th: {
            "rule_id": f"R_REPLAY_RISK_{idx:04d}",
            "action": "DENY",
            "logic": "ALL",
            "description": "Exact replay with elevated outflow velocity",
            "predicates": [
                {"field": "exact_amount_replayed", "op": "==", "value": True},
                {"field": "window_outflow_before", "op": ">", "value": float(th)},
            ],
        },
    ]

    for i in range(n_rules):
        th = int(rng.integers(5000, 90000))
        spec = templates[i % len(templates)](i, th)
        rules.append(compile_rule_spec(spec))
    return rules


def build_benign_contexts(n_samples: int, seed: int = 123) -> tuple[list[dict[str, Any]], np.ndarray]:
    rng = np.random.default_rng(seed)
    contexts: list[dict[str, Any]] = []
    feats = np.zeros((n_samples, 12), dtype=np.float32)
    base_ts = 1736935200
    for i in range(n_samples):
        amt = round(float(rng.lognormal(mean=8.7, sigma=0.6)), 2)
        approved = round(amt * float(rng.uniform(1.0, 1.35)), 2)
        dt = int(rng.integers(60, 7200))
        hr = int(rng.integers(9, 18))
        wcnt = int(rng.integers(0, 5))
        wout = round(float(rng.uniform(0.0, 22000.0)), 2)
        wrat = wout / 50000.0
        cum_ratio = amt / approved
        ctx = {
            "ed25519_sig_valid": True,
            "amount": amt,
            "approved_amount": approved,
            "approval_uses_before": 0,
            "approval_cum_amt_before": 0.0,
            "approval_cum_amt_after": amt,
            "approval_cum_ratio": cum_ratio,
            "exact_amount_replayed": False,
            "approval_over_ceiling": False,
            "payee_matches_approval": True,
            "payee_in_vendor_snapshot_at_ta": True,
            "payee_savings_matches_iam": True,
            "self_approval": False,
            "delta_t_sec": dt,
            "is_new_payee": False,
            "xgb_score": 0.04,
            "window_outflow_before": wout,
            "window_outflow_after": wout + amt,
            "window_outflow_ratio": wrat,
            "off_hours": False,
            "virtual_ts": base_ts + i * 5,
            "approval_id": f"OA-BENCH-{i:06d}",
            "payee_id": f"VENDOR-{(i % 25):03d}",
        }
        contexts.append(ctx)
        feats[i] = np.array(
            [
                amt,
                math.log1p(amt),
                cum_ratio,
                float(dt),
                float(hr),
                0.0,
                0.0,
                0.0,
                cum_ratio,
                float(wcnt),
                wout,
                wrat,
            ],
            dtype=np.float32,
        )
    return contexts, feats


def main() -> int:
    infra_dir = Path(__file__).resolve().parent
    phase5_dir = infra_dir.parent
    parser = argparse.ArgumentParser(description="Run pure CPU L0 + Frozen XGBoost microbenchmark.")
    parser.add_argument("--iters", type=int, default=5000, help="Measured iterations per configuration.")
    parser.add_argument("--warmup", type=int, default=300, help="Warmup iterations per configuration.")
    parser.add_argument("--rule-counts", default="10,50,100,500")
    parser.add_argument(
        "--live-smoke-json",
        default=str(phase5_dir / "results" / "live_fineract_http_smoke.json"),
    )
    parser.add_argument(
        "--out",
        default=str(phase5_dir / "results" / "l0_microbenchmark.json"),
    )
    args = parser.parse_args()

    rule_counts = [int(x.strip()) for x in args.rule_counts.split(",") if x.strip()]
    n_iters = int(args.iters)
    n_warmup = int(args.warmup)

    contexts, feats = build_benign_contexts(max(n_iters, 2000), seed=2025)
    feats_2d = [feats[i : i + 1] for i in range(len(feats))]
    scorer = FrozenXGBScorer(model_path=None, seed=42)

    # 1. Pure Frozen XGBoost (200 trees, depth 6, batch-1, nthread=1, inplace_predict)
    for i in range(n_warmup):
        scorer.booster.inplace_predict(feats_2d[i % len(feats_2d)])
    xgb_lats = np.empty(n_iters, dtype=np.float64)
    t_wall0 = time.perf_counter()
    for i in range(n_iters):
        row2d = feats_2d[i % len(feats_2d)]
        t0 = time.perf_counter()
        _ = float(scorer.booster.inplace_predict(row2d)[0])
        xgb_lats[i] = (time.perf_counter() - t0) * 1000.0
    xgb_wall = time.perf_counter() - t_wall0
    xgb_only_stats = summarize_latencies(xgb_lats, xgb_wall)

    # 2. Pure Ed25519 signature verification (cryptography)
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    sample_approval = {
        "approval_id": "OA-BENCH-SIG",
        "initiator": "emp_alice",
        "approver": "cfo_bob",
        "approved_payee": "VENDOR-001",
        "approved_amount": 12500.0,
        "purpose": "benchmark",
        "timestamp_t_a": 1736935000,
    }
    sample_msg = canonical_approval_bytes(sample_approval)
    sample_sig = priv.sign(sample_msg)
    for _ in range(n_warmup):
        pub.verify(sample_sig, sample_msg)
    ed_lats = np.empty(n_iters, dtype=np.float64)
    t_wall0 = time.perf_counter()
    for i in range(n_iters):
        t0 = time.perf_counter()
        msg = canonical_approval_bytes(sample_approval)
        pub.verify(sample_sig, msg)
        ed_lats[i] = (time.perf_counter() - t0) * 1000.0
    ed_wall = time.perf_counter() - t_wall0
    ed25519_stats = summarize_latencies(ed_lats, ed_wall)

    # 3. Pure Online Stateful Sliding-Window Accumulator lookup + commit
    acc = SidecarStateAccumulator(window_seconds=3600)
    for i in range(n_warmup):
        c = contexts[i % len(contexts)]
        acc.snapshot_features(c["approval_id"], 1, c["payee_id"], c["amount"], c["approved_amount"], c["virtual_ts"], 50000.0)
        acc.commit_allowed(c["approval_id"], 1, c["payee_id"], c["amount"], c["virtual_ts"])
    acc.reset()
    acc_lats = np.empty(n_iters, dtype=np.float64)
    t_wall0 = time.perf_counter()
    for i in range(n_iters):
        c = contexts[i % len(contexts)]
        t0 = time.perf_counter()
        _ = acc.snapshot_features(c["approval_id"], 1, c["payee_id"], c["amount"], c["approved_amount"], c["virtual_ts"], 50000.0)
        acc.commit_allowed(c["approval_id"], 1, c["payee_id"], c["amount"], c["virtual_ts"])
        acc_lats[i] = (time.perf_counter() - t0) * 1000.0
    acc_wall = time.perf_counter() - t_wall0
    accumulator_stats = summarize_latencies(acc_lats, acc_wall)

    # 4. Interleaved sweep across rule counts to eliminate transient OS scheduling drift
    compiled_map = {n_r: generate_synthetic_compiled_rules(n_r, seed=42 + n_r) for n_r in rule_counts}
    n_rounds = 5
    chunk = max(1, n_iters // n_rounds)
    actual_iters = chunk * n_rounds

    r_lats_map = {n_r: np.empty(actual_iters, dtype=np.float64) for n_r in rule_counts}
    r_wall_map = {n_r: 0.0 for n_r in rule_counts}
    r_match_map = {n_r: 0 for n_r in rule_counts}

    rx_lats_map = {n_r: np.empty(actual_iters, dtype=np.float64) for n_r in rule_counts}
    rx_wall_map = {n_r: 0.0 for n_r in rule_counts}

    full_lats_map = {n_r: np.empty(actual_iters, dtype=np.float64) for n_r in rule_counts}
    full_wall_map = {n_r: 0.0 for n_r in rule_counts}
    acc_full_map = {n_r: SidecarStateAccumulator(window_seconds=3600) for n_r in rule_counts}

    # Warmup all rule counts before timed rounds
    for n_r in rule_counts:
        compiled = compiled_map[n_r]
        for i in range(n_warmup):
            idx = i % len(contexts)
            c = contexts[idx]
            _ = float(scorer.booster.inplace_predict(feats_2d[idx])[0])
            for r in compiled:
                if r.matches(c):
                    break

    for rnd in range(n_rounds):
        offset = rnd * chunk
        for n_r in rule_counts:
            compiled = compiled_map[n_r]

            # 4a. Pure L0 compiled causal rules
            t_wall0 = time.perf_counter()
            for j in range(chunk):
                idx = (offset + j) % len(contexts)
                c = contexts[idx]
                t0 = time.perf_counter()
                for r in compiled:
                    if r.matches(c):
                        r_match_map[n_r] += 1
                        break
                r_lats_map[n_r][offset + j] = (time.perf_counter() - t0) * 1000.0
            r_wall_map[n_r] += time.perf_counter() - t_wall0

            # 4b. Compiled L0 rules + Frozen XGBoost (200 trees, depth 6, batch-1)
            t_wall0 = time.perf_counter()
            for j in range(chunk):
                idx = (offset + j) % len(contexts)
                c = contexts[idx]
                row2d = feats_2d[idx]
                t0 = time.perf_counter()
                c["xgb_score"] = float(scorer.booster.inplace_predict(row2d)[0])
                for r in compiled:
                    if r.matches(c):
                        break
                rx_lats_map[n_r][offset + j] = (time.perf_counter() - t0) * 1000.0
            rx_wall_map[n_r] += time.perf_counter() - t_wall0

            # 4c. Full CPU L0 Hot Path (Ed25519 + State Accumulator + N Rules + Frozen XGBoost)
            acc_full = acc_full_map[n_r]
            t_wall0 = time.perf_counter()
            for j in range(chunk):
                idx = (offset + j) % len(contexts)
                c = contexts[idx]
                row2d = feats_2d[idx]
                t0 = time.perf_counter()
                pub.verify(sample_sig, canonical_approval_bytes(sample_approval))
                _ = acc_full.snapshot_features(
                    c["approval_id"], 1, c["payee_id"], c["amount"], c["approved_amount"], c["virtual_ts"], 50000.0
                )
                c["xgb_score"] = float(scorer.booster.inplace_predict(row2d)[0])
                for r in compiled:
                    if r.matches(c):
                        break
                acc_full.commit_allowed(c["approval_id"], 1, c["payee_id"], c["amount"], c["virtual_ts"])
                full_lats_map[n_r][offset + j] = (time.perf_counter() - t0) * 1000.0
            full_wall_map[n_r] += time.perf_counter() - t_wall0

    by_rule_count: dict[str, Any] = {}
    for n_rules in rule_counts:
        by_rule_count[str(n_rules)] = {
            "rule_count": n_rules,
            "benign_false_matches_sanity": r_match_map[n_rules],
            "l0_rules_only_cpu": summarize_latencies(r_lats_map[n_rules], r_wall_map[n_rules]),
            "l0_rules_plus_xgb_cpu": summarize_latencies(rx_lats_map[n_rules], rx_wall_map[n_rules]),
            "full_cpu_l0_ed25519_acc_rules_xgb": summarize_latencies(full_lats_map[n_rules], full_wall_map[n_rules]),
        }

    # 5. Attach separately measured live sidecar HTTP/state/Fineract hop overhead if available
    live_hop_overhead: dict[str, Any] = {"available": False}
    smoke_path = Path(args.live_smoke_json)
    if smoke_path.exists():
        smoke_data = json.loads(smoke_path.read_text(encoding="utf-8"))
        live_hop_overhead = {
            "available": True,
            "source_file": smoke_path.name,
            "sidecar_loopback_http_hop_probe": smoke_data.get("sidecar_loopback_http_hop_probe", {}),
            "live_fineract_commit_latency_ms": smoke_data.get("live_fineract_commit_latency_ms", {}),
        }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "xgboost_version": xgb.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "xgb_config": {
                "n_estimators": 200,
                "max_depth": 6,
                "batch_size": 1,
                "nthread": 1,
                "inference_api": "Booster.inplace_predict",
            },
            "iterations_per_config": n_iters,
            "warmup_iterations": n_warmup,
        },
        "components_cpu_isolated": {
            "frozen_xgb_200x6_batch1": xgb_only_stats,
            "ed25519_verify": ed25519_stats,
            "online_state_accumulator": accumulator_stats,
        },
        "rule_count_sweep_cpu": by_rule_count,
        "live_sidecar_http_and_fineract_hop_overhead": live_hop_overhead,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

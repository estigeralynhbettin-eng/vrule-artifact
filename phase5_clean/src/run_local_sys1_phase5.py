#!/usr/bin/env python3
"""Phase 5 Seed-101 Local Open-Weight System-One Evaluation (RTX A4500 / Ollama).

Evaluates real local open-weight models (`mistral:7b` and `qwen3.5:9b`) on the
identical Phase 5 Seed-101 Layer-1 semantic triage task using the verbatim
SHA-256-locked `L1_SYSTEM_ONE_TRIAGE` prompt:
  - Single-pass logprobs extraction (`ALLOW` vs `FLAG`) over `cal` and `eval_waves`
  - Throughput probe on the first 10 items per model: runs full `cal=600, eval=2400`
    if projected wall time <= max_minutes_per_model, otherwise runs deterministic
    stratified `cal=240, eval=400 (W1-W8 x 50)` preserving the exact ~12% base rate
  - Compares raw sigmoid vs `Scalar-T` vs `Affine Platt` (intercept-bias rescue)
  - Verifies `Mondrian Split Conformal` coverage, abstention, and Platt rank-invariance
  - Measures Ollama server-side (`prompt_eval_duration + eval_duration`) and client
    wall-clock latency (P50 / P95 / P99 ms), plus `ollama ps` GPU residency check
  - Persists raw HTTP response bodies (with SHA-256) prior to parsing
  - Unloads ONLY the models it loaded via `keep_alive=0` (never stops or modifies
    pre-existing daemons or services)

Portable paths only (resolved relative to Path(__file__).resolve() or CLI args).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXPECTED_L1_PROMPT_SHA256 = (
    "350dc69513a6f2d873c5fd759ff93f6c20c5029c9e6c7d467a367a01cabc3e49"
)

# Exact fallback copy verified against EXPECTED_L1_PROMPT_SHA256 if sibling
# dsl_engine.py cannot be imported (e.g., minimal WSL Python without cryptography).
_LOCKED_L1_PROMPT = (
    "You are a corporate payment semantic consistency classifier.\n"
    "Given an outbound B2B bank transfer record, its linked approval memo, "
    "and the recipient vendor category from the identity registry, determine "
    "whether the stated transfer purpose is semantically consistent with the "
    "approved memo and vendor category.\n"
    "Respond with a single token: ALLOW if consistent, or FLAG if anomalous "
    "or inconsistent.\n"
    "Input JSON:\n"
    "{event_json}\n"
    "Verdict:"
)


def load_frozen_l1_prompt() -> Tuple[str, str]:
    """Load and SHA-256-verify FROZEN_PROMPTS['L1_SYSTEM_ONE_TRIAGE']."""
    src_dir = Path(__file__).resolve().parent
    prompt_text: Optional[str] = None
    source = "locked_fallback"
    try:
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        import dsl_engine  # type: ignore

        prompt_text = str(dsl_engine.FROZEN_PROMPTS["L1_SYSTEM_ONE_TRIAGE"])
        source = "dsl_engine"
    except Exception:
        prompt_text = _LOCKED_L1_PROMPT

    digest = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    if digest != EXPECTED_L1_PROMPT_SHA256:
        raise RuntimeError(
            f"L1 prompt SHA-256 mismatch: expected={EXPECTED_L1_PROMPT_SHA256}, got={digest}"
        )
    return prompt_text, source


# ---------------------------------------------------------------------------
# Event Serialization (identical to Phase 5 run_phase5_experiments.py)
# ---------------------------------------------------------------------------
def build_l1_event_json(ev: Dict[str, Any]) -> str:
    """Render strictly runtime-observable fields for L1_SYSTEM_ONE_TRIAGE."""
    p = ev["payment"]
    oa = ev["oa_approval_record"]
    iam = ev["iam_vendor_snapshot"]
    sw = ev["sidecar_window_features"]
    bc = ev["business_context"]
    payload = {
        "payment": {
            "payment_id": p["payment_id"],
            "source_account_id": p["source_account_id"],
            "payee_account_id": p["payee_account_id"],
            "amount": p["amount"],
            "currency": p["currency"],
            "channel": p["channel"],
            "is_batch_channel": p["is_batch_channel"],
            "is_cross_border": p["is_cross_border"],
            "initiator_id": p["initiator_id"],
            "approval_ref": p["approval_ref"],
            "hour_of_day": p["hour_of_day"],
            "is_off_hours": p["is_off_hours"],
            "is_weekend": p["is_weekend"],
        },
        "oa_approval": {
            "exists": oa["exists"],
            "approval_id": oa["approval_id"],
            "initiator_id": oa["initiator_id"],
            "approver_id": oa["approver_id"],
            "approved_payee_account_id": oa["approved_payee_account_id"],
            "approved_amount": oa["approved_amount"],
            "approved_channel": oa["approved_channel"],
            "batch_authorized": oa["batch_authorized"],
            "delta_t_sec": oa["delta_t_sec"],
            "ed25519_sig_valid": oa["ed25519_sig_valid"],
        },
        "iam_vendor_snapshot": {
            "payee_in_vendor_snapshot": iam["payee_in_vendor_snapshot"],
            "payee_status": iam["payee_status"],
            "payee_age_days": iam["payee_age_days"],
            "is_new_payee": iam["is_new_payee"],
            "vendor_category": iam["vendor_category"],
            "vendor_risk_tier": iam["vendor_risk_tier"],
            "approver_role": iam["approver_role"],
            "initiator_role": iam["initiator_role"],
        },
        "sidecar_state": {
            "approval_uses_count": sw["approval_uses_count"],
            "cum_amt_for_approval": sw["cum_amt_for_approval"],
            "cum_amt_to_approved_ratio": sw["cum_amt_to_approved_ratio"],
            "acct_tx_count_1h": sw["acct_tx_count_1h"],
            "acct_outflow_1h": sw["acct_outflow_1h"],
            "outflow_window_ratio": sw["outflow_window_ratio"],
        },
        "business_context": {
            "payee_name": bc["payee_name"],
            "vendor_category": bc["vendor_category"],
            "transfer_purpose": bc["transfer_purpose"],
            "approval_memo": bc["approval_memo"],
            "invoice_ref": bc["invoice_ref"],
        },
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Pure-Python Numerical Metrics & Calibration (matches calibration_and_xgb.py)
# ---------------------------------------------------------------------------
def _sigmoid_scalar(x: float) -> float:
    xc = max(-35.0, min(35.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def compute_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos = [float(s) for y, s in zip(y_true, scores) if int(y) == 1]
    neg = [float(s) for y, s in zip(y_true, scores) if int(y) == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_ece(y_true: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        vals_y = []
        vals_p = []
        for y, p in zip(y_true, probs):
            if p >= lo and (p <= hi if i == n_bins - 1 else p < hi):
                vals_y.append(float(y))
                vals_p.append(float(p))
        if vals_y:
            acc = sum(vals_y) / len(vals_y)
            conf = sum(vals_p) / len(vals_p)
            ece += (len(vals_y) / n) * abs(acc - conf)
    return ece


def compute_brier(y_true: Sequence[int], probs: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    return sum((float(p) - float(y)) ** 2 for y, p in zip(y_true, probs)) / len(y_true)


def compute_nll(y_true: Sequence[float], probs: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    total = 0.0
    for y, p in zip(y_true, probs):
        pc = max(1e-7, min(1.0 - 1e-7, float(p)))
        yf = float(y)
        total += -(yf * math.log(pc) + (1.0 - yf) * math.log(1.0 - pc))
    return total / len(y_true)


def compute_aurc_and_sel50(y_true: Sequence[int], probs: Sequence[float]) -> Tuple[float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    items = []
    for y, p in zip(y_true, probs):
        conf = max(float(p), 1.0 - float(p))
        correct = 1.0 if ((1 if float(p) >= 0.5 else 0) == int(y)) else 0.0
        items.append((conf, correct))
    items.sort(key=lambda t: -t[0])
    cum_err = 0.0
    risk_sum = 0.0
    for idx, (_, corr) in enumerate(items, start=1):
        cum_err += 1.0 - corr
        risk_sum += cum_err / idx
    half = max(1, n // 2)
    sel50 = sum(c for _, c in items[:half]) / half
    return risk_sum / n, sel50


def compute_binary_f1_at_05(y_true: Sequence[int], probs: Sequence[float]) -> Dict[str, float]:
    tp = fp = fn = tn = 0
    for y, p in zip(y_true, probs):
        pred = 1 if float(p) >= 0.5 else 0
        yt = int(y)
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall_at_05": round(rec, 4),
        "fpr_at_05": round(fpr, 4),
        "precision_at_05": round(prec, 4),
        "f1_at_05": round(f1, 4),
    }


def fit_scalar_temperature(logits: Sequence[float], y_true: Sequence[int]) -> float:
    """Global optimum for 1D Scalar-T in [0.1, 20.0] minimizing NLL."""
    t_min, t_max = 0.1, 20.0
    z = [float(v) for v in logits]
    y = [float(v) for v in y_true]

    def loss(t: float) -> float:
        return compute_nll(y, [_sigmoid_scalar(zi / t) for zi in z])

    # Try scipy first if available; else log-grid + golden-section polish
    try:
        from scipy.optimize import minimize  # type: ignore

        grid = [t_min * ((t_max / t_min) ** (i / 79.0)) for i in range(80)]
        best_t = min(grid, key=loss)
        res = minimize(lambda p: loss(float(p[0])), [best_t], bounds=[(t_min, t_max)], method="L-BFGS-B")
        return float(res.x[0]) if res.success else best_t
    except Exception:
        grid = [t_min * ((t_max / t_min) ** (i / 159.0)) for i in range(160)]
        best_i = min(range(len(grid)), key=lambda i: loss(grid[i]))
        a = grid[max(0, best_i - 1)]
        b = grid[min(len(grid) - 1, best_i + 1)]
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc, fd = loss(c), loss(d)
        for _ in range(60):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = loss(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = loss(d)
        return 0.5 * (a + b)


def fit_affine_platt(
    logits: Sequence[float], y_true: Sequence[int], l2_reg: float = 1e-4
) -> Tuple[float, float]:
    """Fit monotonic Affine Platt sigmoid(a * z + b), a in [1e-3, 25], b in [-25, 25]."""
    z = [float(v) for v in logits]
    y_int = [int(v) for v in y_true]
    n_pos = float(sum(1 for yi in y_int if yi == 1))
    n_neg = float(sum(1 for yi in y_int if yi == 0))
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    y_smooth = [t_pos if yi == 1 else t_neg for yi in y_int]

    def loss(a: float, b: float) -> float:
        p = [_sigmoid_scalar(a * zi + b) for zi in z]
        return compute_nll(y_smooth, p) + l2_reg * ((a - 1.0) ** 2 + 0.1 * (b ** 2))

    try:
        from scipy.optimize import minimize  # type: ignore

        res = minimize(
            lambda params: loss(float(params[0]), float(params[1])),
            [1.0, 0.0],
            bounds=[(1e-3, 25.0), (-25.0, 25.0)],
            method="L-BFGS-B",
        )
        if res.success:
            return float(res.x[0]), float(res.x[1])
    except Exception:
        pass

    # Deterministic fallback: 2D Newton-Raphson with projected backtracking
    a, b = 1.0, 0.0
    n = float(max(1, len(z)))
    for _ in range(200):
        ga = 2.0 * l2_reg * (a - 1.0)
        gb = 0.2 * l2_reg * b
        haa = 2.0 * l2_reg
        hab = 0.0
        hbb = 0.2 * l2_reg
        for zi, yi in zip(z, y_smooth):
            pi = _sigmoid_scalar(a * zi + b)
            diff = pi - yi
            w = pi * (1.0 - pi)
            ga += diff * zi / n
            gb += diff / n
            haa += w * zi * zi / n
            hab += w * zi / n
            hbb += w / n
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = -(hbb * ga - hab * gb) / det
        db = -(-hab * ga + haa * gb) / det
        base_l = loss(a, b)
        step = 1.0
        improved = False
        while step >= 1e-6:
            na = max(1e-3, min(25.0, a + step * da))
            nb = max(-25.0, min(25.0, b + step * db))
            if loss(na, nb) < base_l - 1e-12:
                a, b = na, nb
                improved = True
                break
            step *= 0.5
        if not improved:
            break
    return a, b


def finite_sample_quantile(scores: Sequence[float], alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    s_sorted = sorted(float(x) for x in scores)
    if level >= 1.0:
        return s_sorted[-1]
    if level <= 0.0:
        return s_sorted[0]
    idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
    return s_sorted[idx]


def mondrian_predict_sets(
    cal_logits: Sequence[float],
    cal_y: Sequence[int],
    eval_logits: Sequence[float],
    alpha_benign: float = 0.05,
    alpha_attack: float = 0.05,
) -> Tuple[float, float, List[Tuple[int, ...]]]:
    s0 = [float(z) for z, y in zip(cal_logits, cal_y) if int(y) == 0]
    s1 = [-float(z) for z, y in zip(cal_logits, cal_y) if int(y) == 1]
    q0 = finite_sample_quantile(s0, alpha_benign)
    q1 = finite_sample_quantile(s1, alpha_attack)
    sets: List[Tuple[int, ...]] = []
    for z in eval_logits:
        ps: List[int] = []
        if float(z) <= q0:
            ps.append(0)
        if -float(z) <= q1:
            ps.append(1)
        sets.append(tuple(ps))
    return q0, q1, sets


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def evaluate_calibration_diagnostics(
    y_eval: Sequence[int],
    z_eval: Sequence[float],
    y_cal: Sequence[int],
    z_cal: Sequence[float],
) -> Dict[str, Any]:
    raw_p = [_sigmoid_scalar(z) for z in z_eval]
    t_star = fit_scalar_temperature(z_cal, y_cal)
    st_p = [_sigmoid_scalar(z / t_star) for z in z_eval]

    a_star, b_star = fit_affine_platt(z_cal, y_cal)
    pl_p = [_sigmoid_scalar(a_star * z + b_star) for z in z_eval]

    q0_r, q1_r, sets_r = mondrian_predict_sets(z_cal, y_cal, z_eval, 0.05, 0.05)
    _, _, sets_p = mondrian_predict_sets(
        [a_star * z + b_star for z in z_cal],
        y_cal,
        [a_star * z + b_star for z in z_eval],
        0.05,
        0.05,
    )
    rank_inv = all(sr == sp for sr, sp in zip(sets_r, sets_p))
    ben_flags = [0 in ps for ps, y in zip(sets_r, y_eval) if int(y) == 0]
    atk_flags = [1 in ps for ps, y in zip(sets_r, y_eval) if int(y) == 1]
    abstain_rate = sum(1 for ps in sets_r if ps in ((), (0, 1))) / max(1, len(sets_r))

    def _pack(probs: Sequence[float]) -> Dict[str, Any]:
        aurc, sel50 = compute_aurc_and_sel50(y_eval, probs)
        return {
            "ece": round(compute_ece(y_eval, probs), 4),
            "brier": round(compute_brier(y_eval, probs), 4),
            "nll": round(compute_nll(y_eval, probs), 4),
            "auroc": round(compute_auroc(y_eval, probs), 4),
            "aurc": round(aurc, 4),
            "sel50": round(sel50, 4),
            **compute_binary_f1_at_05(y_eval, probs),
        }

    # Check exact calibration-split margin mean/bias diagnostic
    ben_cal_z = [z for z, y in zip(z_cal, y_cal) if int(y) == 0]
    atk_cal_z = [z for z, y in zip(z_cal, y_cal) if int(y) == 1]
    mean_ben_z = sum(ben_cal_z) / max(1, len(ben_cal_z))
    mean_atk_z = sum(atk_cal_z) / max(1, len(atk_cal_z))

    return {
        "n_cal": len(y_cal),
        "n_cal_pos": int(sum(y_cal)),
        "n_eval": len(y_eval),
        "n_eval_pos": int(sum(y_eval)),
        "cal_margin_mean_benign": round(mean_ben_z, 4),
        "cal_margin_mean_attack": round(mean_atk_z, 4),
        "raw_sigmoid": _pack(raw_p),
        "scalar_T": {"T": round(t_star, 4), **_pack(st_p)},
        "affine_platt": {"a": round(a_star, 4), "b": round(b_star, 4), **_pack(pl_p)},
        "platt_vs_scalar_delta": {
            "ece_diff_platt_minus_scalar": round(compute_ece(y_eval, pl_p) - compute_ece(y_eval, st_p), 4),
            "brier_diff_platt_minus_scalar": round(compute_brier(y_eval, pl_p) - compute_brier(y_eval, st_p), 4),
            "nll_diff_platt_minus_scalar": round(compute_nll(y_eval, pl_p) - compute_nll(y_eval, st_p), 4),
            "f1_diff_platt_minus_scalar": round(
                compute_binary_f1_at_05(y_eval, pl_p)["f1_at_05"]
                - compute_binary_f1_at_05(y_eval, st_p)["f1_at_05"],
                4,
            ),
        },
        "mondrian_conformal": {
            "q_benign": round(q0_r, 4),
            "q_attack": round(q1_r, 4),
            "benign_coverage": round(sum(ben_flags) / max(1, len(ben_flags)), 4),
            "attack_coverage": round(sum(atk_flags) / max(1, len(atk_flags)), 4),
            "abstain_rate": round(abstain_rate, 4),
            "platt_rank_invariance_verified": rank_inv,
        },
    }


# ---------------------------------------------------------------------------
# Logprob Extraction & Ollama Client
# ---------------------------------------------------------------------------
def extract_allow_flag_logprobs(
    top_logprobs: List[Dict[str, Any]], chosen_tok: str
) -> Tuple[float, float, bool, bool]:
    """Extract logprob(ALLOW) and logprob(FLAG); report whether each was observed."""
    lp_allow: Optional[float] = None
    lp_flag: Optional[float] = None
    for item in top_logprobs:
        tok = str(item.get("token", "")).strip().upper()
        lp = float(item.get("logprob", -18.0))
        if not tok:
            continue
        if tok in ("ALLOW", "ALL", "AL", "A") or tok.startswith("ALLOW"):
            if lp_allow is None or lp > lp_allow:
                lp_allow = lp
        elif tok in ("FLAG", "FL", "FLA", "F") or tok.startswith("FLAG"):
            if lp_flag is None or lp > lp_flag:
                lp_flag = lp

    found_a = lp_allow is not None
    found_f = lp_flag is not None
    val_a = lp_allow if lp_allow is not None else -18.0
    val_f = lp_flag if lp_flag is not None else -18.0

    if not found_a and not found_f:
        cu = chosen_tok.strip().upper()
        if cu.startswith("FL") or cu == "F":
            val_f, val_a = -0.05, -6.0
        else:
            val_a, val_f = -0.05, -6.0
    return val_a, val_f, found_a, found_f


def post_json_local(url: str, payload: Dict[str, Any], timeout: int = 120) -> Tuple[int, bytes, float]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read(), (time.perf_counter() - t0) * 1000.0


def run_cmd_capture(
    cmd: List[str], timeout: int = 15, extra_env: Optional[Dict[str, str]] = None
) -> str:
    try:
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout, env=env)
        return out.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def query_gpu_snapshot() -> Dict[str, Any]:
    raw = run_cmd_capture(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
    )
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) >= 6:
        try:
            return {
                "raw": raw,
                "name": parts[0],
                "gpu_utilization_pct": float(parts[1]),
                "memory_used_mib": float(parts[2]),
                "memory_total_mib": float(parts[3]),
                "temperature_c": float(parts[4]),
                "power_draw_w": float(parts[5]),
            }
        except ValueError:
            pass
    return {"raw": raw}


def unload_ollama_model(base_url: str, model_id: str) -> str:
    """Unload a specific model from VRAM via keep_alive=0 without stopping Ollama."""
    try:
        st, rb, _ = post_json_local(
            f"{base_url.rstrip('/')}/api/generate",
            {"model": model_id, "prompt": "", "stream": False, "keep_alive": 0},
            timeout=30,
        )
        return f"http_{st}:{rb.decode('utf-8', errors='replace')[:120]}"
    except Exception as exc:
        return f"unload_err:{exc}"


def stratified_sample(events: Sequence[Dict[str, Any]], target_n: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Sample target_n events preserving exact class balance via deterministic RNG."""
    pos = [e for e in events if int(e["label"]) == 1]
    neg = [e for e in events if int(e["label"]) == 0]
    total = len(events)
    if target_n >= total:
        return list(events)
    n_pos = max(1, int(round(target_n * (len(pos) / max(1, total)))))
    n_pos = min(n_pos, len(pos))
    n_neg = min(len(neg), target_n - n_pos)
    chosen_ids = {e["event_id"] for e in rng.sample(pos, n_pos)} | {
        e["event_id"] for e in rng.sample(neg, n_neg)
    }
    # Preserve original chronological order within split/wave
    return [e for e in events if e["event_id"] in chosen_ids]


def call_one_ollama(
    ev: Dict[str, Any],
    *,
    prompt_tmpl: str,
    model_id: str,
    chat_url: str,
    top_logprobs: int,
    raw_fh: Any,
    timeout: int = 120,
) -> Dict[str, Any]:
    ev_json = build_l1_event_json(ev)
    prompt = prompt_tmpl.replace("{event_json}", ev_json)
    p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    ev_id = str(ev["event_id"])

    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "15m",
        "logprobs": True,
        "top_logprobs": int(top_logprobs),
        "options": {"temperature": 1.0, "num_predict": 1, "num_ctx": 4096},
    }
    if "qwen3" in model_id.lower():
        payload["think"] = False

    st, rb, wall_ms = post_json_local(chat_url, payload, timeout=timeout)
    raw_sha = hashlib.sha256(rb).hexdigest()[:16]
    raw_fh.write(
        json.dumps(
            {
                "event_id": ev_id,
                "http_status": st,
                "wall_ms": round(wall_ms, 2),
                "raw_sha256": raw_sha,
                "raw_body": rb.decode("utf-8", errors="replace"),
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    raw_fh.flush()

    if st != 200:
        raise RuntimeError(
            f"Ollama ({model_id}) HTTP {st} on {ev_id}: {rb.decode('utf-8', errors='replace')[:300]}"
        )

    d = json.loads(rb.decode("utf-8"))
    lp_list = d.get("logprobs") or []
    top = (lp_list[0].get("top_logprobs") or []) if lp_list else []
    chosen_tok = str((d.get("message") or {}).get("content", "")).strip()
    lp_allow, lp_flag, found_a, found_f = extract_allow_flag_logprobs(top, chosen_tok)
    margin = lp_flag - lp_allow
    prompt_eval_ms = float(d.get("prompt_eval_duration") or 0) / 1e6
    eval_ms = float(d.get("eval_duration") or 0) / 1e6
    total_srv_ms = float(d.get("total_duration") or 0) / 1e6
    load_ms = float(d.get("load_duration") or 0) / 1e6
    srv_ms = prompt_eval_ms + eval_ms

    return {
        "event_id": ev_id,
        "label": int(ev["label"]),
        "wave": int(ev.get("wave", 0)),
        "model": model_id,
        "returned_model": d.get("model"),
        "wall_ms": round(wall_ms, 2),
        "server_ms": round(srv_ms, 2),
        "prompt_eval_ms": round(prompt_eval_ms, 2),
        "eval_ms": round(eval_ms, 2),
        "total_duration_ms": round(total_srv_ms, 2),
        "load_ms": round(load_ms, 2),
        "token": chosen_tok,
        "found_allow_in_top": found_a,
        "found_flag_in_top": found_f,
        "top_tokens": [
            {"token": str(x.get("token", "")), "logprob": round(float(x.get("logprob", -18.0)), 4)}
            for x in top[:10]
        ],
        "lp_ALLOW": round(lp_allow, 5),
        "lp_FLAG": round(lp_flag, 5),
        "logit_margin": round(margin, 5),
        "p_raw": round(_sigmoid_scalar(margin), 6),
        "prompt_tokens": int(d.get("prompt_eval_count") or 0),
        "completion_tokens": int(d.get("eval_count") or 1),
        "finish_reason": str(d.get("done_reason") or "stop"),
        "prompt_sha256": p_sha,
        "raw_sha256": raw_sha,
    }


def evaluate_model(
    model_id: str,
    fx: Dict[str, Any],
    prompt_tmpl: str,
    *,
    base_url: str,
    raw_dir: Path,
    top_logprobs: int,
    max_minutes_per_model: float,
    force_mode: str,
    seed: int,
) -> Dict[str, Any]:
    chat_url = f"{base_url.rstrip('/')}/api/chat"
    safe_name = model_id.replace(":", "_").replace("/", "_")
    raw_jsonl_path = raw_dir / f"local_rtx4500_{safe_name}_seed{seed}.raw.jsonl"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Start fresh raw file for this run
    if raw_jsonl_path.exists():
        raw_jsonl_path.unlink()

    cal_full = list(fx["cal"])
    eval_full: List[Dict[str, Any]] = []
    for wk in range(1, 9):
        for ev in fx["eval_waves"][f"wave_{wk}"]:
            e_copy = dict(ev)
            e_copy["wave"] = wk
            eval_full.append(e_copy)

    # Deterministic stratified subsample (cal=240, eval=400 [W1-W8 x 50])
    rng = random.Random(seed * 1009 + 17)
    cal_strat = stratified_sample(cal_full, 240, rng)
    eval_strat: List[Dict[str, Any]] = []
    for wk in range(1, 9):
        w_evs = []
        for ev in fx["eval_waves"][f"wave_{wk}"]:
            e_copy = dict(ev)
            e_copy["wave"] = wk
            w_evs.append(e_copy)
        eval_strat.extend(stratified_sample(w_evs, 50, rng))

    print(f"\n=== [{model_id}] Warming up + 10-item throughput probe ===", flush=True)
    t_start_model = time.perf_counter()

    # Warm-up 1 item (load into VRAM, excluded from steady-state latency)
    warm_rec = None
    with raw_jsonl_path.open("a", encoding="utf-8") as raw_fh:
        warm_ev = cal_full[0]
        warm_rec = call_one_ollama(
            warm_ev,
            prompt_tmpl=prompt_tmpl,
            model_id=model_id,
            chat_url=chat_url,
            top_logprobs=top_logprobs,
            raw_fh=raw_fh,
            timeout=180,
        )
        ollama_env = {"OLLAMA_HOST": base_url.replace("http://", "").replace("https://", "")}
        ollama_ps_during = run_cmd_capture(["ollama", "ps"], extra_env=ollama_env)
        gpu_during = query_gpu_snapshot()
        print(f"  warm-up: tok={warm_rec['token']!r} srv={warm_rec['server_ms']}ms wall={warm_rec['wall_ms']}ms load={warm_rec['load_ms']}ms", flush=True)
        print(f"  top_tokens={warm_rec['top_tokens'][:5]}", flush=True)
        print(f"  ollama ps: {ollama_ps_during}", flush=True)

        # Probe first 10 items from cal_strat (starting with index 0..9; reuse warm_ev if in set)
        cache: Dict[str, Dict[str, Any]] = {warm_rec["event_id"]: warm_rec}
        probe_evs = cal_strat[:10]
        probe_ms: List[float] = []
        for ev in probe_evs:
            eid = str(ev["event_id"])
            if eid in cache:
                # Measure a fresh steady-state call for accurate throughput
                pass
            rec = call_one_ollama(
                ev,
                prompt_tmpl=prompt_tmpl,
                model_id=model_id,
                chat_url=chat_url,
                top_logprobs=top_logprobs,
                raw_fh=raw_fh,
                timeout=120,
            )
            cache[eid] = rec
            probe_ms.append(rec["wall_ms"])

        mean_probe_ms = sum(probe_ms) / max(1, len(probe_ms))
        proj_full_min = (mean_probe_ms * (len(cal_full) + len(eval_full))) / 60000.0
        proj_strat_min = (mean_probe_ms * (len(cal_strat) + len(eval_strat))) / 60000.0

        if force_mode == "full":
            mode = "full"
        elif force_mode == "stratified":
            mode = "stratified"
        else:
            mode = "full" if proj_full_min <= max_minutes_per_model else "stratified"

        cal_sel = cal_full if mode == "full" else cal_strat
        eval_sel = eval_full if mode == "full" else eval_strat
        print(
            f"  probe 10 items: mean={mean_probe_ms:.1f}ms/req | "
            f"proj_full(3000)={proj_full_min:.2f}min | proj_strat(640)={proj_strat_min:.2f}min | "
            f"selected={mode} (cal={len(cal_sel)}, eval={len(eval_sel)})",
            flush=True,
        )

        # Score remaining items in cal_sel + eval_sel
        to_run = [e for e in (cal_sel + eval_sel) if str(e["event_id"]) not in cache]
        done = 0
        t_loop = time.perf_counter()
        for ev in to_run:
            rec = call_one_ollama(
                ev,
                prompt_tmpl=prompt_tmpl,
                model_id=model_id,
                chat_url=chat_url,
                top_logprobs=top_logprobs,
                raw_fh=raw_fh,
                timeout=120,
            )
            cache[str(ev["event_id"])] = rec
            done += 1
            if done % 100 == 0 or done == len(to_run):
                el = time.perf_counter() - t_loop
                print(
                    f"  [{model_id}] {done}/{len(to_run)} new ({done/max(0.1,el):.2f} req/s, elapsed={el:.1f}s)",
                    flush=True,
                )

    elapsed_total_sec = round(time.perf_counter() - t_start_model, 2)

    cal_recs = [cache[str(e["event_id"])] for e in cal_sel]
    eval_recs = [cache[str(e["event_id"])] for e in eval_sel]

    y_cal = [int(e["label"]) for e in cal_sel]
    z_cal = [float(r["logit_margin"]) for r in cal_recs]
    y_eval = [int(e["label"]) for e in eval_sel]
    z_eval = [float(r["logit_margin"]) for r in eval_recs]

    cal_diag = evaluate_calibration_diagnostics(y_eval, z_eval, y_cal, z_cal)

    # Steady-state latency (exclude warm-up cold load)
    all_steady = [r for r in (cal_recs + eval_recs) if r["event_id"] != warm_rec["event_id"]]
    srv_ms_list = [float(r["server_ms"]) for r in all_steady]
    wall_ms_list = [float(r["wall_ms"]) for r in all_steady]
    tok_found_a = sum(1 for r in eval_recs if r["found_allow_in_top"])
    tok_found_f = sum(1 for r in eval_recs if r["found_flag_in_top"])
    tok_found_both = sum(1 for r in eval_recs if r["found_allow_in_top"] and r["found_flag_in_top"])
    tok_counts: Dict[str, int] = {}
    for r in eval_recs:
        t = r["token"] or "<EMPTY>"
        tok_counts[t] = tok_counts.get(t, 0) + 1

    # Per-wave AUROC & Platt ECE breakdown
    per_wave: Dict[str, Any] = {}
    pl_a = cal_diag["affine_platt"]["a"]
    pl_b = cal_diag["affine_platt"]["b"]
    st_t = cal_diag["scalar_T"]["T"]
    for wk in range(1, 9):
        w_pairs = [(e, cache[str(e["event_id"])]) for e in eval_sel if int(e.get("wave", 0)) == wk]
        wy = [int(e["label"]) for e, _ in w_pairs]
        wz = [float(r["logit_margin"]) for _, r in w_pairs]
        wp_st = [_sigmoid_scalar(z / st_t) for z in wz]
        wp_pl = [_sigmoid_scalar(pl_a * z + pl_b) for z in wz]
        per_wave[f"wave_{wk}"] = {
            "n": len(wy),
            "n_pos": sum(wy),
            "auroc": round(compute_auroc(wy, wz), 4),
            "scalar_T_f1_05": compute_binary_f1_at_05(wy, wp_st)["f1_at_05"],
            "scalar_T_fpr_05": compute_binary_f1_at_05(wy, wp_st)["fpr_at_05"],
            "affine_platt_f1_05": compute_binary_f1_at_05(wy, wp_pl)["f1_at_05"],
            "affine_platt_fpr_05": compute_binary_f1_at_05(wy, wp_pl)["fpr_at_05"],
        }

    # Unload model cleanly before next model
    unload_msg = unload_ollama_model(base_url, model_id)
    print(f"  [{model_id}] unloaded -> {unload_msg}", flush=True)

    # Compute raw JSONL file SHA-256
    raw_file_sha = hashlib.sha256(raw_jsonl_path.read_bytes()).hexdigest()

    return {
        "model_id": model_id,
        "returned_model": warm_rec.get("returned_model"),
        "think_disabled": ("qwen3" in model_id.lower()),
        "top_logprobs_requested": top_logprobs,
        "sampling_mode": mode,
        "n_cal": len(cal_sel),
        "n_cal_pos": sum(y_cal),
        "cal_base_rate": round(sum(y_cal) / max(1, len(y_cal)), 4),
        "n_eval": len(eval_sel),
        "n_eval_pos": sum(y_eval),
        "eval_base_rate": round(sum(y_eval) / max(1, len(y_eval)), 4),
        "throughput_probe_10": {
            "mean_ms_per_req": round(mean_probe_ms, 2),
            "projected_full_3000_min": round(proj_full_min, 2),
            "projected_strat_640_min": round(proj_strat_min, 2),
        },
        "total_wall_sec": elapsed_total_sec,
        "cost_usd": 0.0,
        "gpu_residency_during_run": {
            "ollama_ps": ollama_ps_during,
            "nvidia_smi": gpu_during,
        },
        "unload_status": unload_msg,
        "raw_jsonl_relpath": raw_jsonl_path.name,
        "raw_jsonl_sha256": raw_file_sha,
        "logprobs_quality_eval": {
            "allow_found_in_top": tok_found_a,
            "flag_found_in_top": tok_found_f,
            "both_found_in_top": tok_found_both,
            "total_eval": len(eval_recs),
            "chosen_token_counts": dict(sorted(tok_counts.items(), key=lambda kv: -kv[1])[:10]),
        },
        "latency_steady_state_ms": {
            "n_steady": len(all_steady),
            "server_p50": round(percentile(srv_ms_list, 0.50), 2),
            "server_p95": round(percentile(srv_ms_list, 0.95), 2),
            "server_p99": round(percentile(srv_ms_list, 0.99), 2),
            "server_mean": round(sum(srv_ms_list) / max(1, len(srv_ms_list)), 2),
            "wall_p50": round(percentile(wall_ms_list, 0.50), 2),
            "wall_p95": round(percentile(wall_ms_list, 0.95), 2),
            "wall_p99": round(percentile(wall_ms_list, 0.99), 2),
            "wall_mean": round(sum(wall_ms_list) / max(1, len(wall_ms_list)), 2),
            "warmup_load_ms": round(float(warm_rec["load_ms"]), 2),
        },
        "calibration_diagnostics": cal_diag,
        "per_wave": per_wave,
        "records_compact": [
            {
                "event_id": r["event_id"],
                "split": "cal" if i < len(cal_recs) else "eval",
                "wave": r["wave"],
                "label": r["label"],
                "token": r["token"],
                "lp_ALLOW": r["lp_ALLOW"],
                "lp_FLAG": r["lp_FLAG"],
                "logit_margin": r["logit_margin"],
                "server_ms": r["server_ms"],
                "wall_ms": r["wall_ms"],
                "raw_sha256": r["raw_sha256"],
            }
            for i, r in enumerate(cal_recs + eval_recs)
        ],
    }


def main() -> int:
    base_dir = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Run local RTX A4500 System-One Seed-101 benchmark")
    ap.add_argument("--data", type=Path, default=base_dir / "data" / "phase5_erp_bank_seed_101.json")
    ap.add_argument("--out", type=Path, default=base_dir / "results" / "local_rtx4500_sys1_seed101.json")
    ap.add_argument("--raw-dir", type=Path, default=base_dir / "runs" / "raw")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:11435")
    ap.add_argument("--models", nargs="+", default=["mistral:7b", "qwen3.5:9b"])
    ap.add_argument("--top-logprobs", type=int, default=20)
    ap.add_argument("--max-minutes-per-model", type=float, default=8.0)
    ap.add_argument("--mode", choices=["auto", "full", "stratified"], default="auto")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    prompt_tmpl, prompt_source = load_frozen_l1_prompt()
    gpu_before = query_gpu_snapshot()
    if isinstance(gpu_before.get("gpu_utilization_pct"), (int, float)):
        if gpu_before["gpu_utilization_pct"] >= 10.0:
            raise RuntimeError(f"GPU busy before start: {gpu_before}")

    ollama_env = {"OLLAMA_HOST": args.base_url.replace("http://", "").replace("https://", "")}
    ollama_ps_before = run_cmd_capture(["ollama", "ps"], extra_env=ollama_env)
    ollama_ver = run_cmd_capture(["ollama", "--version"], extra_env=ollama_env)

    fx = json.loads(args.data.read_text(encoding="utf-8"))
    data_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()

    results: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "Phase 5 Seed-101 Local Open-Weight System-One Evaluation",
        "seed": args.seed,
        "endpoint": args.base_url,
        "ollama_version": ollama_ver,
        "prompt_name": "L1_SYSTEM_ONE_TRIAGE",
        "prompt_sha256": EXPECTED_L1_PROMPT_SHA256,
        "prompt_source": prompt_source,
        "data_file_name": args.data.name,
        "data_sha256": data_sha,
        "gpu_before": gpu_before,
        "ollama_ps_before": ollama_ps_before,
        "models": {},
    }

    for model_id in args.models:
        results["models"][model_id] = evaluate_model(
            model_id,
            fx,
            prompt_tmpl,
            base_url=args.base_url,
            raw_dir=args.raw_dir,
            top_logprobs=args.top_logprobs,
            max_minutes_per_model=args.max_minutes_per_model,
            force_mode=args.mode,
            seed=args.seed,
        )

    gpu_after = query_gpu_snapshot()
    ollama_ps_after = run_cmd_capture(["ollama", "ps"], extra_env=ollama_env)
    results["gpu_after"] = gpu_after
    results["ollama_ps_after"] = ollama_ps_after

    # Clean compact comparison table
    summary_table = {}
    for mid, mres in results["models"].items():
        cd = mres["calibration_diagnostics"]
        lat = mres["latency_steady_state_ms"]
        mc = cd["mondrian_conformal"]
        summary_table[mid] = {
            "n_cal": mres["n_cal"],
            "n_eval": mres["n_eval"],
            "sampling_mode": mres["sampling_mode"],
            "auroc": cd["raw_sigmoid"]["auroc"],
            "raw_ece": cd["raw_sigmoid"]["ece"],
            "raw_brier": cd["raw_sigmoid"]["brier"],
            "raw_nll": cd["raw_sigmoid"]["nll"],
            "raw_f1_05": cd["raw_sigmoid"]["f1_at_05"],
            "scalar_T": cd["scalar_T"]["T"],
            "scalar_T_ece": cd["scalar_T"]["ece"],
            "scalar_T_brier": cd["scalar_T"]["brier"],
            "scalar_T_nll": cd["scalar_T"]["nll"],
            "scalar_T_f1_05": cd["scalar_T"]["f1_at_05"],
            "scalar_T_rec_05": cd["scalar_T"]["recall_at_05"],
            "scalar_T_fpr_05": cd["scalar_T"]["fpr_at_05"],
            "platt_a": cd["affine_platt"]["a"],
            "platt_b": cd["affine_platt"]["b"],
            "platt_ece": cd["affine_platt"]["ece"],
            "platt_brier": cd["affine_platt"]["brier"],
            "platt_nll": cd["affine_platt"]["nll"],
            "platt_f1_05": cd["affine_platt"]["f1_at_05"],
            "platt_rec_05": cd["affine_platt"]["recall_at_05"],
            "platt_fpr_05": cd["affine_platt"]["fpr_at_05"],
            "mondrian_benign_cov": mc["benign_coverage"],
            "mondrian_attack_cov": mc["attack_coverage"],
            "mondrian_abstain_rate": mc["abstain_rate"],
            "platt_rank_invariance_verified": mc["platt_rank_invariance_verified"],
            "server_p50_ms": lat["server_p50"],
            "server_p95_ms": lat["server_p95"],
            "server_p99_ms": lat["server_p99"],
            "wall_p50_ms": lat["wall_p50"],
            "wall_p95_ms": lat["wall_p95"],
            "cost_usd": 0.0,
        }
    results["summary_table"] = summary_table

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {args.out}", flush=True)
    print(json.dumps(summary_table, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

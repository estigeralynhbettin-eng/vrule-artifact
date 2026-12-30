#!/usr/bin/env python3
"""
Phase 5 Clean Rebuild: Frozen L0-XGBoost, Layer-1 Calibration & Abstention
(Scalar-T, Affine Platt, Mondrian Split Conformal + ACI), and A5 Non-LLM
CART/RuleFit Symbolic Distillation Baseline.

Architectural separation of Layer-1 calibration & abstention:
  1. Scalar-T (`ScalarTemperatureCalibrator`):
     Single-parameter temperature scaling sigma(z / T); baseline reproducing
     zero-intercept bias when raw model logprob margins carry shift b != 0.
  2. Affine Platt Scaling (`AffinePlattCalibrator`):
     Monotonic affine calibration p_hat = sigma(a * z + b) with a > 0.
     Used STRICTLY for calibrated probability estimation and cost-sensitive
     Out-of-Band (OOB) hold decisions: hold if E[loss] = p_hat * amount >= c_hold.
  3. Mondrian Split Conformal + Adaptive Conformal Inference (`MondrianConformalAbstainer`):
     Class-conditional split conformal prediction sets Gamma(z) subseteq {0, 1}
     for coverage-guaranteed abstention (abstain when Gamma(z) == {0, 1} or empty),
     invariant to any strictly increasing Platt transform (rank-preserving).
     Supports drift-adaptive recalibration via ACI (Gibbs & Candes, 2021) using
     strictly delayed OOB / reconciliation feedback labels.

Zero hardcoded machine-local paths; resolve paths relative to Path(__file__).resolve() or CLI args.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Ensure sibling src/ module dsl_engine is importable portably
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import dsl_engine  # noqa: E402


# ---------------------------------------------------------------------------
# Feature Extraction (Strict Separation: Numerical L0-XGB vs Tabular A5 CART)
# ---------------------------------------------------------------------------
XGB_FEATURE_NAMES: Tuple[str, ...] = (
    "amount",
    "log_amount",
    "amount_to_balance_ratio",
    "amount_to_acct_mean_ratio",
    "hour_of_day",
    "is_off_hours",
    "is_weekend",
    "day_of_month",
    "is_batch_channel",
    "is_cross_border",
    "acct_tx_count_10m",
    "acct_tx_count_1h",
    "acct_outflow_1h",
    "acct_outflow_24h",
    "outflow_window_ratio",
    "payee_tx_count_24h",
    "payee_outflow_24h",
    "payee_age_days",
    "is_new_payee",
    "initiator_tx_count_1h",
    "oa_sig_valid",
    "approval_delta_t_hours",
    "single_tx_to_approved_ratio",
)

VENDOR_CATEGORIES_ENC: Tuple[str, ...] = (
    "vendor_invoice",
    "payroll_batch",
    "utilities_and_cloud",
    "tax_and_statutory",
    "treasury_sweep",
    "new_vendor_onboarding",
)

# Honest raw tabular columns available to A5 CART/RuleFit without pre-coded
# relational join oracles (no hand-crafted payee!=approved_payee or approver==initiator
# answer columns and no free-text semantic embeddings).
CART_FEATURE_NAMES: Tuple[str, ...] = XGB_FEATURE_NAMES + (
    "approved_amount",
    "cum_amt_for_approval",
    "approval_uses_count",
    "batch_authorized",
    "vendor_monthly_cap",
    "payee_outflow_to_cap_ratio",
) + tuple(f"vcat_{c}" for c in VENDOR_CATEGORIES_ENC)


def extract_xgb_feature_vector(ev: Dict[str, Any]) -> np.ndarray:
    p = ev["payment"]
    oa = ev.get("oa_approval_record") or {}
    iam = ev.get("iam_vendor_snapshot") or {}
    sw = ev.get("sidecar_window_features") or {}

    amt = float(p.get("amount", 0.0))
    apv_amt = float(oa.get("approved_amount") or 0.0)
    oa_exists = bool(oa.get("exists", False))
    sig_ok = 1.0 if (oa_exists and bool(oa.get("ed25519_sig_valid", False))) else 0.0
    delta_t_h = float(oa.get("delta_t_sec", -3600.0)) / 3600.0 if oa_exists else -1.0
    single_ratio = (amt / apv_amt) if (oa_exists and apv_amt > 0.0) else 2.0

    return np.array(
        [
            amt,
            math.log1p(max(0.0, amt)),
            float(sw.get("amount_to_balance_ratio", 0.0)),
            float(sw.get("amount_to_acct_mean_ratio", 1.0)),
            float(p.get("hour_of_day", 12)),
            1.0 if p.get("is_off_hours", False) else 0.0,
            1.0 if p.get("is_weekend", False) else 0.0,
            float(p.get("day_of_month", 15)),
            1.0 if p.get("is_batch_channel", False) else 0.0,
            1.0 if p.get("is_cross_border", False) else 0.0,
            float(sw.get("acct_tx_count_10m", 1)),
            float(sw.get("acct_tx_count_1h", 1)),
            float(sw.get("acct_outflow_1h", amt)),
            float(sw.get("acct_outflow_24h", amt)),
            float(sw.get("outflow_window_ratio", 0.0)),
            float(sw.get("payee_tx_count_24h", 1)),
            float(sw.get("payee_outflow_24h", amt)),
            float(iam.get("payee_age_days", 0)),
            1.0 if iam.get("is_new_payee", False) else 0.0,
            float(sw.get("initiator_tx_count_1h", 1)),
            sig_ok,
            delta_t_h,
            single_ratio,
        ],
        dtype=np.float64,
    )


def extract_cart_feature_vector(ev: Dict[str, Any]) -> np.ndarray:
    base = extract_xgb_feature_vector(ev)
    oa = ev.get("oa_approval_record") or {}
    iam = ev.get("iam_vendor_snapshot") or {}
    sw = ev.get("sidecar_window_features") or {}
    bc = ev.get("business_context") or {}

    apv_amt = float(oa.get("approved_amount") or 0.0)
    cum_amt = float(sw.get("cum_amt_for_approval", ev["payment"].get("amount", 0.0)))
    uses = float(sw.get("approval_uses_count", 1))
    batch_auth = 1.0 if oa.get("batch_authorized", False) else 0.0
    v_cap_raw = iam.get("vendor_monthly_cap")
    v_cap = float(v_cap_raw) if (v_cap_raw is not None and float(v_cap_raw) > 0.0) else 150000.0
    p_out = float(sw.get("payee_outflow_24h", 0.0))
    cap_ratio = p_out / v_cap
    vcat = str(iam.get("vendor_category") or bc.get("vendor_category") or "")
    vcat_oh = [1.0 if vcat == c else 0.0 for c in VENDOR_CATEGORIES_ENC]

    extra = np.array([apv_amt, cum_amt, uses, batch_auth, v_cap, cap_ratio] + vcat_oh, dtype=np.float64)
    return np.concatenate([base, extra])


def build_feature_matrix(events: Sequence[Dict[str, Any]], mode: str = "xgb") -> np.ndarray:
    fn = extract_xgb_feature_vector if mode == "xgb" else extract_cart_feature_vector
    if not events:
        n_cols = len(XGB_FEATURE_NAMES) if mode == "xgb" else len(CART_FEATURE_NAMES)
        return np.zeros((0, n_cols), dtype=np.float64)
    return np.vstack([fn(ev) for ev in events])


# ---------------------------------------------------------------------------
# Economic & Classification Metrics (Primary: Dollar-Weighted Recall & Money-at-Risk)
# ---------------------------------------------------------------------------
def compute_metrics(
    events: Sequence[Dict[str, Any]],
    preds: Sequence[int],
    scores: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    y_true = np.array([int(e["label"]) for e in events], dtype=int)
    y_pred = np.array([int(p) for p in preds], dtype=int)
    amounts = np.array([float(e["payment"]["amount"]) for e in events], dtype=np.float64)

    tp_mask = (y_true == 1) & (y_pred == 1)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    tn_mask = (y_true == 0) & (y_pred == 0)

    tp = int(np.sum(tp_mask))
    fp = int(np.sum(fp_mask))
    fn = int(np.sum(fn_mask))
    tn = int(np.sum(tn_mask))
    n_pos = tp + fn
    n_neg = tn + fp

    recall = tp / max(1, n_pos)
    precision = tp / max(1, tp + fp)
    fpr = fp / max(1, n_neg)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    total_attack_usd = float(np.sum(amounts[y_true == 1]))
    prevented_loss_usd = float(np.sum(amounts[tp_mask]))
    money_at_risk_usd = float(np.sum(amounts[fn_mask]))
    dollar_weighted_recall = prevented_loss_usd / max(1e-9, total_attack_usd)

    # First-hit uncaught attack loss across the stream
    first_hit_loss_usd = 0.0
    for ev, pred in zip(events, y_pred):
        if int(ev["label"]) == 1 and int(pred) == 0:
            first_hit_loss_usd = float(ev["payment"]["amount"])
            break

    false_alerts_per_1k_benign = (fp / max(1, n_neg)) * 1000.0

    out: Dict[str, Any] = {
        "n_events": len(events),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": round(float(recall), 4),
        "precision": round(float(precision), 4),
        "fpr": round(float(fpr), 4),
        "f1": round(float(f1), 4),
        "total_attack_usd": round(total_attack_usd, 2),
        "prevented_loss_usd": round(prevented_loss_usd, 2),
        "money_at_risk_usd": round(money_at_risk_usd, 2),
        "dollar_weighted_recall": round(float(dollar_weighted_recall), 4),
        "first_hit_loss_usd": round(first_hit_loss_usd, 2),
        "false_alerts_per_1k_benign": round(float(false_alerts_per_1k_benign), 2),
    }
    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        out["auroc"] = round(float(compute_auroc(y_true, sc)), 4)
    return out


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float(np.sum(ps > neg)) + 0.5 * float(np.sum(ps == neg)) for ps in pos)
    return wins / (len(pos) * len(neg))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.mean((probs - y_true) ** 2))


def compute_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def compute_aurc_and_sel50(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    conf = np.maximum(probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(int) == y_true).astype(np.float64)
    ordered = correct[np.argsort(-conf)]
    cum_risk = np.cumsum(1.0 - ordered) / np.arange(1, n + 1)
    return float(np.mean(cum_risk)), float(np.mean(ordered[: max(1, n // 2)]))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


# ---------------------------------------------------------------------------
# Frozen L0-XGBoost Baseline (Fixed on `cal`, NEVER updated on eval_waves!)
# ---------------------------------------------------------------------------
class FrozenXGBBaseline:
    """
    Frozen Layer-0 numerical/statistical GBDT scorer (n_estimators=200, max_depth=6).
    Trained strictly on `cal` (600 events). Operating threshold tuned on `cal`
    via 5-fold Stratified Out-of-Fold probabilities to avoid in-sample overfitting.
    """

    def __init__(
        self,
        seed: int = 101,
        n_estimators: int = 200,
        max_depth: int = 6,
        target_cal_fpr: float = 0.015,
    ) -> None:
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.target_cal_fpr = float(target_cal_fpr)
        self.model: Optional[XGBClassifier] = None
        self.threshold: float = 0.5
        self.threshold_f1_opt: float = 0.5
        self.cal_oof_diagnostics: Dict[str, Any] = {}

    def _make_estimator(self, random_state: int) -> XGBClassifier:
        return XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=2,
            reg_lambda=1.0,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=random_state,
        )

    def fit(self, cal_events: Sequence[Dict[str, Any]]) -> "FrozenXGBBaseline":
        X_cal = build_feature_matrix(cal_events, mode="xgb")
        y_cal = np.array([int(e["label"]) for e in cal_events], dtype=int)

        # 5-fold stratified OOF predictions for honest threshold selection on cal
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        oof_probs = np.zeros(len(y_cal), dtype=np.float64)
        for fold_idx, (tr, va) in enumerate(skf.split(X_cal, y_cal)):
            clf = self._make_estimator(self.seed + 1000 + fold_idx)
            clf.fit(X_cal[tr], y_cal[tr])
            oof_probs[va] = clf.predict_proba(X_cal[va])[:, 1]

        # Tune low-FPR operating threshold on OOF cal (maximize recall s.t. FPR <= target_cal_fpr)
        candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), oof_probs]))
        best_thr = 0.5
        best_rec = -1.0
        best_f1_thr = 0.5
        best_f1 = -1.0
        n_pos = max(1, int(np.sum(y_cal == 1)))
        n_neg = max(1, int(np.sum(y_cal == 0)))

        for thr in candidates:
            pred = (oof_probs >= thr).astype(int)
            tp = int(np.sum((pred == 1) & (y_cal == 1)))
            fp = int(np.sum((pred == 1) & (y_cal == 0)))
            rec = tp / n_pos
            fpr = fp / n_neg
            prec = tp / max(1, tp + fp)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_f1_thr = float(thr)
            if fpr <= self.target_cal_fpr and rec >= best_rec:
                if rec > best_rec or thr > best_thr:
                    best_rec = rec
                    best_thr = float(thr)

        self.threshold = round(best_thr if best_rec >= 0.0 else best_f1_thr, 6)
        self.threshold_f1_opt = round(best_f1_thr, 6)

        # Fit final frozen model on full cal split
        self.model = self._make_estimator(self.seed)
        self.model.fit(X_cal, y_cal)

        oof_pred = (oof_probs >= self.threshold).astype(int)
        self.cal_oof_diagnostics = {
            "n_cal": len(y_cal),
            "n_cal_pos": int(np.sum(y_cal == 1)),
            "n_cal_neg": int(np.sum(y_cal == 0)),
            "threshold_low_fpr_cal": self.threshold,
            "threshold_f1_opt_cal": self.threshold_f1_opt,
            "oof_auroc": round(float(compute_auroc(y_cal, oof_probs)), 4),
            "oof_recall_at_thr": round(float(np.sum((oof_pred == 1) & (y_cal == 1)) / n_pos), 4),
            "oof_fpr_at_thr": round(float(np.sum((oof_pred == 1) & (y_cal == 0)) / n_neg), 4),
        }
        return self

    def predict_proba(self, events: Sequence[Dict[str, Any]]) -> np.ndarray:
        assert self.model is not None, "Call fit() before predict_proba()"
        X = build_feature_matrix(events, mode="xgb")
        if len(X) == 0:
            return np.array([], dtype=np.float64)
        return self.model.predict_proba(X)[:, 1].astype(np.float64)

    def score_one(self, event: Dict[str, Any]) -> float:
        assert self.model is not None, "Call fit() before score_one()"
        x = extract_xgb_feature_vector(event).reshape(1, -1)
        return float(self.model.predict_proba(x)[0, 1])

    def predict(self, events: Sequence[Dict[str, Any]], threshold: Optional[float] = None) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        probs = self.predict_proba(events)
        return (probs >= thr).astype(int)


# ---------------------------------------------------------------------------
# Layer-1 Calibration & Abstention Schemes (Cleanly Separated Roles)
# ---------------------------------------------------------------------------
class ScalarTemperatureCalibrator:
    """
    Scheme 1 (Ablation Baseline): Single-parameter scalar temperature scaling
        p_hat(z) = sigmoid(z / T),   T > 0.
    Cannot correct non-zero logit intercept bias (sigma(0 / T) == 0.5 always),
    reproducing the calibration bias flaw of temperature-only LLM calibration.
    """

    def __init__(self, t_min: float = 0.1, t_max: float = 20.0) -> None:
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.temperature: float = 1.0

    def fit(self, logits: Sequence[float], y_true: Sequence[int]) -> "ScalarTemperatureCalibrator":
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)

        def loss_fn(params: np.ndarray) -> float:
            t = float(params[0])
            p = _sigmoid(z / t)
            return compute_nll(y, p)

        # Coarse grid + L-BFGS-B polish to guarantee global optimum on 1D T
        grid = np.geomspace(self.t_min, self.t_max, 80)
        best_t = float(min(grid, key=lambda t: loss_fn(np.array([t]))))
        res = minimize(loss_fn, x0=np.array([best_t]), bounds=[(self.t_min, self.t_max)], method="L-BFGS-B")
        self.temperature = float(res.x[0]) if res.success else best_t
        return self

    def predict_proba(self, logits: Sequence[float]) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return _sigmoid(z / self.temperature)

    def predict_one(self, logit: float) -> float:
        return float(_sigmoid(np.array([logit / self.temperature]))[0])


class AffinePlattCalibrator:
    """
    Scheme 2 (Probability Calibration for Cost-Sensitive Hold ONLY):
        p_hat(z) = sigmoid(a * z + b),   a > 0.
    Corrects BOTH slope miscalibration (a) and systematic intercept shift (b).
    Because a > 0 is strictly monotonic, Platt scaling NEVER changes rank-based
    conformal prediction sets; its dedicated role is accurate E[loss] = p_hat * amount
    for cost-sensitive Out-of-Band (OOB) hold routing.
    """

    def __init__(self, l2_reg: float = 1e-4) -> None:
        self.l2_reg = float(l2_reg)
        self.a: float = 1.0
        self.b: float = 0.0

    def fit(self, logits: Sequence[float], y_true: Sequence[int]) -> "AffinePlattCalibrator":
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)
        # Platt (1999) target smoothing prevents divergence on separable calibration slices
        n_pos = float(np.sum(y == 1))
        n_neg = float(np.sum(y == 0))
        t_pos = (n_pos + 1.0) / (n_pos + 2.0)
        t_neg = 1.0 / (n_neg + 2.0)
        y_smooth = np.where(y == 1, t_pos, t_neg)

        def loss_fn(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            p = _sigmoid(a * z + b)
            nll = compute_nll(y_smooth, p)
            return nll + self.l2_reg * ((a - 1.0) ** 2 + 0.1 * (b ** 2))

        res = minimize(
            loss_fn,
            x0=np.array([1.0, 0.0]),
            bounds=[(1e-3, 25.0), (-25.0, 25.0)],
            method="L-BFGS-B",
        )
        if res.success:
            self.a = float(res.x[0])
            self.b = float(res.x[1])
        return self

    def predict_proba(self, logits: Sequence[float]) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return _sigmoid(self.a * z + self.b)

    def predict_one(self, logit: float) -> float:
        return float(_sigmoid(np.array([self.a * logit + self.b]))[0])

    def expected_loss_usd(self, logit: float, amount_usd: float) -> float:
        return self.predict_one(logit) * float(amount_usd)

    def should_hold_cost_sensitive(
        self,
        logit: float,
        amount_usd: float,
        expected_loss_threshold_usd: float = 5000.0,
    ) -> Tuple[bool, float, float]:
        p_hat = self.predict_one(logit)
        exp_loss = p_hat * float(amount_usd)
        return exp_loss >= float(expected_loss_threshold_usd), p_hat, exp_loss


@dataclass
class ConformalPrediction:
    prediction_set: Tuple[int, ...]  # (), (0,), (1,), or (0, 1)
    abstain: bool
    decision: str  # "BENIGN" | "ATTACK" | "ABSTAIN"
    score_benign: float
    score_attack: float
    q_benign: float
    q_attack: float


class MondrianConformalAbstainer:
    """
    Scheme 3 (Coverage-Guaranteed Abstention ONLY):
    Class-Conditional (Mondrian) Split Conformal Predictor with Adaptive Conformal
    Inference (ACI, Gibbs & Candes 2021) for non-stationary drift recalibration
    via strictly delayed OOB / reconciliation feedback windows.

    Nonconformity scores on raw monotonic logit z:
      - s_0(z) = +z   (benign class nonconformity; higher when attack-like)
      - s_1(z) = -z   (attack class nonconformity; higher when benign-like)
    Any strictly monotonic transform (such as Affine Platt a*z + b with a > 0)
    produces identical order statistics and identical prediction sets Gamma(z).
    """

    def __init__(
        self,
        alpha_benign: float = 0.05,
        alpha_attack: float = 0.05,
        aci_gamma_benign: float = 0.02,
        aci_gamma_attack: float = 0.04,
        aci_window_size: int = 200,
        alpha_min: float = 0.005,
        alpha_max: float = 0.35,
    ) -> None:
        self.alpha0_target = float(alpha_benign)
        self.alpha1_target = float(alpha_attack)
        self.alpha0_t = float(alpha_benign)
        self.alpha1_t = float(alpha_attack)
        self.gamma0 = float(aci_gamma_benign)
        self.gamma1 = float(aci_gamma_attack)
        self.aci_window_size = int(aci_window_size)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)

        self._anchor_s0: np.ndarray = np.array([], dtype=np.float64)
        self._anchor_s1: np.ndarray = np.array([], dtype=np.float64)
        self._window_s0: Deque[float] = deque(maxlen=self.aci_window_size)
        self._window_s1: Deque[float] = deque(maxlen=self.aci_window_size)
        self.q0: float = float("inf")
        self.q1: float = float("inf")
        self.aci_updates_benign: int = 0
        self.aci_updates_attack: int = 0

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return float("inf")
        level = math.ceil((n + 1) * (1.0 - alpha)) / n
        if level >= 1.0:
            return float(np.max(scores))
        if level <= 0.0:
            return float(np.min(scores))
        sorted_s = np.sort(scores)
        idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
        return float(sorted_s[idx])

    def _recompute_quantiles(self) -> None:
        # Blend rolling delayed feedback window with initial cal anchors (prevents class collapse)
        if len(self._window_s0) >= 25:
            s0 = np.asarray(list(self._window_s0), dtype=np.float64)
        elif len(self._window_s0) > 0:
            s0 = np.concatenate([self._anchor_s0, np.asarray(list(self._window_s0), dtype=np.float64)])
        else:
            s0 = self._anchor_s0

        if len(self._window_s1) >= 20:
            s1 = np.asarray(list(self._window_s1), dtype=np.float64)
        elif len(self._window_s1) > 0:
            s1 = np.concatenate([self._anchor_s1, np.asarray(list(self._window_s1), dtype=np.float64)])
        else:
            s1 = self._anchor_s1

        self.q0 = self._finite_sample_quantile(s0, self.alpha0_t)
        self.q1 = self._finite_sample_quantile(s1, self.alpha1_t)

    def fit(self, logits: Sequence[float], y_true: Sequence[int]) -> "MondrianConformalAbstainer":
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=int)
        self._anchor_s0 = z[y == 0].copy()      # s_0(z) = +z
        self._anchor_s1 = (-z[y == 1]).copy()   # s_1(z) = -z
        self._window_s0.clear()
        self._window_s1.clear()
        self.alpha0_t = self.alpha0_target
        self.alpha1_t = self.alpha1_target
        self._recompute_quantiles()
        return self

    def predict_one(self, logit: float) -> ConformalPrediction:
        s0 = float(logit)
        s1 = -float(logit)
        pset: List[int] = []
        if s0 <= self.q0:
            pset.append(0)
        if s1 <= self.q1:
            pset.append(1)
        tup = tuple(pset)
        if tup == (0,):
            decision, abstain = "BENIGN", False
        elif tup == (1,):
            decision, abstain = "ATTACK", False
        else:
            decision, abstain = "ABSTAIN", True
        return ConformalPrediction(
            prediction_set=tup,
            abstain=abstain,
            decision=decision,
            score_benign=s0,
            score_attack=s1,
            q_benign=self.q0,
            q_attack=self.q1,
        )

    def predict_batch(self, logits: Sequence[float]) -> List[ConformalPrediction]:
        return [self.predict_one(float(z)) for z in logits]

    def update_from_delayed_label(
        self,
        logit_at_decision: float,
        observed_label: int,
        prediction_set_at_decision: Tuple[int, ...],
    ) -> None:
        """
        ACI update triggered ONLY when a delayed OOB CFO confirmation or
        delayed bank reconciliation label arrives (zero lookahead).
        """
        y = int(observed_label)
        err = 0.0 if (y in prediction_set_at_decision) else 1.0
        if y == 0:
            self.alpha0_t = float(
                np.clip(self.alpha0_t + self.gamma0 * (self.alpha0_target - err), self.alpha_min, self.alpha_max)
            )
            self._window_s0.append(float(logit_at_decision))
            self.aci_updates_benign += 1
        else:
            self.alpha1_t = float(
                np.clip(self.alpha1_t + self.gamma1 * (self.alpha1_target - err), self.alpha_min, self.alpha_max)
            )
            self._window_s1.append(-float(logit_at_decision))
            self.aci_updates_attack += 1
        self._recompute_quantiles()


class Layer1DecisionPolicy:
    """
    Unified Layer-1 triage policy cleanly composing:
      - AffinePlattCalibrator -> calibrated p_hat & E[loss] = p_hat * amount >= c_hold
      - MondrianConformalAbstainer -> class-conditional prediction set {0, 1} abstention + ACI
    """

    def __init__(
        self,
        expected_loss_hold_threshold_usd: float = 5000.0,
        alpha_benign: float = 0.05,
        alpha_attack: float = 0.05,
    ) -> None:
        self.expected_loss_hold_threshold_usd = float(expected_loss_hold_threshold_usd)
        self.platt = AffinePlattCalibrator()
        self.conformal = MondrianConformalAbstainer(
            alpha_benign=alpha_benign,
            alpha_attack=alpha_attack,
        )

    def fit(self, cal_logits: Sequence[float], cal_y: Sequence[int]) -> "Layer1DecisionPolicy":
        self.platt.fit(cal_logits, cal_y)
        self.conformal.fit(cal_logits, cal_y)
        return self

    def decide(self, logit: float, amount_usd: float) -> Dict[str, Any]:
        cost_hold, p_hat, exp_loss = self.platt.should_hold_cost_sensitive(
            logit, amount_usd, self.expected_loss_hold_threshold_usd
        )
        conf = self.conformal.predict_one(logit)
        if conf.decision == "ATTACK":
            action = "BLOCK_OR_HOLD_ATTACK"
        elif conf.abstain or cost_hold:
            action = "HOLD_OOB"
        else:
            action = "ALLOW"
        return {
            "action": action,
            "p_hat_platt": round(p_hat, 6),
            "expected_loss_usd": round(exp_loss, 2),
            "cost_sensitive_hold": cost_hold,
            "conformal_set": list(conf.prediction_set),
            "conformal_abstain": conf.abstain,
            "conformal_decision": conf.decision,
        }


def evaluate_calibration_diagnostics(
    y_true: Sequence[int],
    logits: Sequence[float],
    cal_logits: Sequence[float],
    cal_y: Sequence[int],
) -> Dict[str, Any]:
    """Compare Scalar-T vs Affine Platt + verify Platt rank-invariance on Mondrian Conformal."""
    z_cal = np.asarray(cal_logits, dtype=np.float64)
    y_cal = np.asarray(cal_y, dtype=int)
    z_ev = np.asarray(logits, dtype=np.float64)
    y_ev = np.asarray(y_true, dtype=int)

    raw_p = _sigmoid(z_ev)
    st = ScalarTemperatureCalibrator().fit(z_cal, y_cal)
    st_p = st.predict_proba(z_ev)

    pl = AffinePlattCalibrator().fit(z_cal, y_cal)
    pl_p = pl.predict_proba(z_ev)

    mc_raw = MondrianConformalAbstainer(alpha_benign=0.05, alpha_attack=0.05).fit(z_cal, y_cal)
    mc_platt = MondrianConformalAbstainer(alpha_benign=0.05, alpha_attack=0.05).fit(
        pl.a * z_cal + pl.b, y_cal
    )
    preds_raw = mc_raw.predict_batch(z_ev)
    preds_platt = mc_platt.predict_batch(pl.a * z_ev + pl.b)
    exact_set_match = all(a.prediction_set == b.prediction_set for a, b in zip(preds_raw, preds_platt))

    cov_ben = float(np.mean([0 in pr.prediction_set for pr, y in zip(preds_raw, y_ev) if y == 0])) if np.any(y_ev == 0) else 1.0
    cov_atk = float(np.mean([1 in pr.prediction_set for pr, y in zip(preds_raw, y_ev) if y == 1])) if np.any(y_ev == 1) else 1.0
    abstain_rate = float(np.mean([pr.abstain for pr in preds_raw]))

    def _pack(probs: np.ndarray) -> Dict[str, float]:
        aurc, sel50 = compute_aurc_and_sel50(y_ev, probs)
        return {
            "ece": round(compute_ece(y_ev, probs), 4),
            "brier": round(compute_brier(y_ev, probs), 4),
            "nll": round(compute_nll(y_ev, probs), 4),
            "auroc": round(compute_auroc(y_ev, probs), 4),
            "aurc": round(aurc, 4),
            "sel50": round(sel50, 4),
        }

    return {
        "raw_sigmoid": _pack(raw_p),
        "scalar_T": {"T": round(st.temperature, 4), **_pack(st_p)},
        "affine_platt": {"a": round(pl.a, 4), "b": round(pl.b, 4), **_pack(pl_p)},
        "mondrian_conformal": {
            "q_benign": round(mc_raw.q0, 4),
            "q_attack": round(mc_raw.q1, 4),
            "benign_coverage": round(cov_ben, 4),
            "attack_coverage": round(cov_atk, 4),
            "abstain_rate": round(abstain_rate, 4),
            "platt_rank_invariance_verified": exact_set_match,
        },
    }


# ---------------------------------------------------------------------------
# A5: Non-LLM CART / RuleFit Symbolic Distillation Baseline
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CartCondition:
    feature_idx: int
    feature_name: str
    op: str  # "<=" or ">"
    threshold: float


@dataclass(frozen=True)
class CartSymbolicRule:
    rule_id: str
    conditions: Tuple[CartCondition, ...]
    created_wave: int
    train_pos_support: int
    train_precision: float

    def matches_vec(self, x: np.ndarray) -> bool:
        for c in self.conditions:
            val = float(x[c.feature_idx])
            if c.op == "<=":
                if not (val <= c.threshold):
                    return False
            else:
                if not (val > c.threshold):
                    return False
        return True

    def matches_matrix(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        mask = np.ones(len(X), dtype=bool)
        for c in self.conditions:
            if c.op == "<=":
                mask &= X[:, c.feature_idx] <= c.threshold
            else:
                mask &= X[:, c.feature_idx] > c.threshold
        return mask

    def to_readable(self) -> str:
        return " AND ".join(f"{c.feature_name} {c.op} {c.threshold:.4g}" for c in self.conditions)


class CartRuleFitDistiller:
    """
    A5 Non-LLM Symbolic Distillation Baseline (CART + shallow RuleFit leaf extraction).

    Operates on the EXACT same delayed OOB/reconciliation feedback channel as L2 LLM
    distillation, using raw flat tabular features (`CART_FEATURE_NAMES`), optional
    counterexample pruning on `repair`, and the EXACT same held-out Set-Level
    Clopper-Pearson UCB_95 promotion certification on `cert` (`n_cert = 800`, strictly
    disjoint from `repair`).
    """

    def __init__(
        self,
        seed: int = 101,
        max_depth: int = 3,
        min_samples_leaf: int = 3,
        n_rulefit_trees: int = 8,
        eps_rule: float = 0.005,
        eps_set: float = 0.010,
        alpha: float = 0.05,
        min_pos_support: int = 3,
        min_marginal_new_pos: int = 2,
    ) -> None:
        self.seed = int(seed)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.n_rulefit_trees = int(n_rulefit_trees)
        self.eps_rule = float(eps_rule)
        self.eps_set = float(eps_set)
        self.alpha = float(alpha)
        self.min_pos_support = int(min_pos_support)
        self.min_marginal_new_pos = int(min_marginal_new_pos)
        self.active_rules: List[CartSymbolicRule] = []
        self._rule_signatures: Set[str] = set()
        self._rule_counter: int = 0
        self.promotion_log: List[Dict[str, Any]] = []

    @staticmethod
    def _extract_positive_leaf_rules(
        tree: DecisionTreeClassifier,
        wave: int,
        prefix: str,
        min_pos: int,
        min_prec: float = 0.65,
    ) -> List[CartSymbolicRule]:
        t = tree.tree_
        rules: List[CartSymbolicRule] = []

        def dfs(node_id: int, path: List[CartCondition]) -> None:
            left = int(t.children_left[node_id])
            right = int(t.children_right[node_id])
            if left == right:  # Leaf
                counts = t.value[node_id][0]
                if len(counts) < 2:
                    return
                # In sklearn DecisionTree with class_weight="balanced", counts are weighted;
                # extract raw ratio using n_node_samples for precision check.
                total_w = float(np.sum(counts))
                if total_w <= 0:
                    return
                pos_frac = float(counts[1] / total_w)
                n_leaf = int(t.n_node_samples[node_id])
                est_pos = int(round(pos_frac * n_leaf))
                if path and pos_frac >= min_prec and est_pos >= min_pos:
                    rules.append(
                        CartSymbolicRule(
                            rule_id=f"{prefix}_L{node_id}",
                            conditions=tuple(path),
                            created_wave=wave,
                            train_pos_support=est_pos,
                            train_precision=round(pos_frac, 4),
                        )
                    )
                return

            f_idx = int(t.feature[node_id])
            thr = float(t.threshold[node_id])
            fname = CART_FEATURE_NAMES[f_idx]
            dfs(left, path + [CartCondition(f_idx, fname, "<=", thr)])
            dfs(right, path + [CartCondition(f_idx, fname, ">", thr)])

        dfs(0, [])
        return rules

    def distill_and_certify(
        self,
        feedback_events: Sequence[Dict[str, Any]],
        feedback_labels: Sequence[int],
        repair_events: Sequence[Dict[str, Any]],
        cert_events: Sequence[Dict[str, Any]],
        wave: int,
    ) -> List[CartSymbolicRule]:
        """
        Fit CART + RuleFit trees strictly on delayed feedback_events + repair benign negatives,
        extract candidate conjunctive rules, filter candidates on repair, and certify
        against held-out cert using Set-Level Clopper-Pearson UCB_95.
        """
        if len(feedback_events) < 8:
            return []
        y_fb = np.asarray(feedback_labels, dtype=int)
        if int(np.sum(y_fb == 1)) < self.min_pos_support:
            return []

        X_fb = build_feature_matrix(feedback_events, mode="cart")
        X_rep = build_feature_matrix(repair_events, mode="cart")
        X_cert = build_feature_matrix(cert_events, mode="cart")
        n_cert = len(X_cert)

        # Combine delayed feedback with repair benign pool for CART fitting (cert NEVER touched!)
        X_train = np.vstack([X_fb, X_rep])
        y_train = np.concatenate([y_fb, np.zeros(len(X_rep), dtype=int)])

        candidates: List[CartSymbolicRule] = []
        # 1. Single primary depth-3 CART tree
        dt = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced",
            random_state=self.seed + wave * 31,
        )
        dt.fit(X_train, y_train)
        candidates.extend(
            self._extract_positive_leaf_rules(dt, wave, f"CART_W{wave}", min_pos=self.min_pos_support, min_prec=0.60)
        )

        # 2. RuleFit-style bagged shallow depth-2/3 sub-trees on bootstrap samples of feedback
        rng = np.random.default_rng(self.seed + wave * 101)
        for t_idx in range(self.n_rulefit_trees):
            sub_idx = rng.choice(len(X_train), size=len(X_train), replace=True)
            if int(np.sum(y_train[sub_idx] == 1)) < self.min_pos_support:
                continue
            sub_dt = DecisionTreeClassifier(
                max_depth=2 if t_idx % 2 == 0 else 3,
                min_samples_leaf=self.min_samples_leaf,
                max_features="sqrt",
                class_weight="balanced",
                random_state=self.seed + wave * 1000 + t_idx,
            )
            sub_dt.fit(X_train[sub_idx], y_train[sub_idx])
            candidates.extend(
                self._extract_positive_leaf_rules(
                    sub_dt, wave, f"RFIT_W{wave}_{t_idx}", min_pos=self.min_pos_support, min_prec=0.65
                )
            )

        # Rank candidates by true positive coverage on delayed feedback positives & zero repair FPs
        pos_mask_fb = y_fb == 1
        X_fb_pos = X_fb[pos_mask_fb]
        scored_cands: List[Tuple[int, int, CartSymbolicRule]] = []
        for cand in candidates:
            sig = cand.to_readable()
            if sig in self._rule_signatures:
                continue
            rep_fp = int(np.sum(cand.matches_matrix(X_rep)))
            if rep_fp > 1:
                continue  # Repair-set pre-filter (CEGIS counterpart for CART; cert still untouched!)
            fb_tp = int(np.sum(cand.matches_matrix(X_fb_pos)))
            if fb_tp < self.min_pos_support:
                continue
            scored_cands.append((fb_tp, -rep_fp, cand))

        scored_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)

        # Precompute active ruleset masks on feedback positives & held-out cert
        active_fb_pos_mask = np.zeros(len(X_fb_pos), dtype=bool)
        active_cert_mask = np.zeros(n_cert, dtype=bool)
        for r in self.active_rules:
            active_fb_pos_mask |= r.matches_matrix(X_fb_pos)
            active_cert_mask |= r.matches_matrix(X_cert)

        newly_promoted: List[CartSymbolicRule] = []
        for fb_tp, _, cand in scored_cands[:20]:
            sig = cand.to_readable()
            if sig in self._rule_signatures:
                continue
            cand_fb_pos_mask = cand.matches_matrix(X_fb_pos)
            marginal_new_tp = int(np.sum(cand_fb_pos_mask & (~active_fb_pos_mask)))
            if marginal_new_tp < self.min_marginal_new_pos:
                continue
            cand_cert_mask = cand.matches_matrix(X_cert)
            k_rule = int(np.sum(cand_cert_mask))
            ucb_rule = dsl_engine.clopper_pearson_ucb(k_rule, n_cert, alpha=self.alpha)

            union_cert_mask = active_cert_mask | cand_cert_mask
            k_set = int(np.sum(union_cert_mask))
            ucb_set = dsl_engine.clopper_pearson_ucb(k_set, n_cert, alpha=self.alpha)

            approved = (ucb_rule <= self.eps_rule) and (ucb_set <= self.eps_set)
            self.promotion_log.append(
                {
                    "wave": wave,
                    "rule_expr": sig,
                    "fb_pos_hits": fb_tp,
                    "marginal_new_tp": marginal_new_tp,
                    "k_rule_cert": k_rule,
                    "ucb_rule": round(ucb_rule, 6),
                    "k_set_cert": k_set,
                    "ucb_set": round(ucb_set, 6),
                    "approved": approved,
                }
            )
            if approved:
                self._rule_counter += 1
                promoted = CartSymbolicRule(
                    rule_id=f"A5_CART_{self._rule_counter:03d}",
                    conditions=cand.conditions,
                    created_wave=wave,
                    train_pos_support=fb_tp,
                    train_precision=cand.train_precision,
                )
                self.active_rules.append(promoted)
                self._rule_signatures.add(sig)
                active_fb_pos_mask |= cand_fb_pos_mask
                active_cert_mask = union_cert_mask
                newly_promoted.append(promoted)

        return newly_promoted

    def evaluate_events(self, events: Sequence[Dict[str, Any]]) -> np.ndarray:
        if not self.active_rules or not events:
            return np.zeros(len(events), dtype=int)
        X = build_feature_matrix(events, mode="cart")
        hit = np.zeros(len(X), dtype=bool)
        for r in self.active_rules:
            hit |= r.matches_matrix(X)
        return hit.astype(int)


# ---------------------------------------------------------------------------
# End-to-End 5-Seed Sanity Suite (A0, A1, A2, A5-CART, Calibration & Leakage Lint)
# ---------------------------------------------------------------------------
def run_a0_day0_predictions(fixture: Dict[str, Any], events: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Evaluate exact Day-0 minimal invariants via dsl_engine.day0_minimal_invariants()."""
    oa_pub_bytes = bytes.fromhex(fixture["metadata"]["oa_public_key_hex"])
    day0_rules = dsl_engine.day0_minimal_invariants()
    preds = np.zeros(len(events), dtype=int)
    for i, ev in enumerate(events):
        ctx = dsl_engine.eval_context_from_event_dict(ev, oa_public_key=oa_pub_bytes)
        dec = dsl_engine.eval_ruleset(day0_rules, ctx, stage="L0_PRE_L1", validate=False)
        preds[i] = 1 if dec.action == "DENY" else 0
    return preds


def run_a5_cart_delayed_oob_wave_eval(
    fixture: Dict[str, Any],
    xgb_baseline: FrozenXGBBaseline,
    eta_w3_noise: float = 0.15,
) -> Dict[str, Any]:
    """
    Simulate honest delayed OOB + reconciliation feedback for A5 (CART/RuleFit):
      - Wave 1..8 evaluated sequentially.
      - Before wave k starts, delayed labels from wave k-1 (OOB holds + reconciliation)
        are fed to CartRuleFitDistiller (with Wave-3 poisoning injected into Wave 3->4 batch!).
      - Active rule decision = Day-0 OR Frozen-XGB OR Certified CART/RuleFit rules.
    """
    seed = int(fixture["metadata"]["seed"])
    rng = random.Random(seed * 313 + 7)
    distiller = CartRuleFitDistiller(seed=seed)
    poison_by_id = {e["event_id"]: e for e in fixture["poison_pool"]}
    w3_targeted_ids = fixture["wave3_poison_scenarios"]["targeted_payroll_poison_ids"]

    all_events: List[Dict[str, Any]] = []
    all_preds_cart_only: List[int] = []
    all_preds_a5_full: List[int] = []
    per_wave: Dict[str, Any] = {}

    fb_events: List[Dict[str, Any]] = []
    fb_labels: List[int] = []

    for wk in range(1, 9):
        wkey = f"wave_{wk}"
        wevents = fixture["eval_waves"][wkey]
        a0_p = run_a0_day0_predictions(fixture, wevents)
        a1_p = xgb_baseline.predict(wevents)
        cart_p = distiller.evaluate_events(wevents)
        a5_p = np.maximum(np.maximum(a0_p, a1_p), cart_p)

        all_events.extend(wevents)
        all_preds_cart_only.extend(cart_p.tolist())
        all_preds_a5_full.extend(a5_p.tolist())
        per_wave[wkey] = {
            "active_cart_rules": len(distiller.active_rules),
            "cart_only_metrics": compute_metrics(wevents, cart_p),
            "a5_combined_metrics": compute_metrics(wevents, a5_p),
        }

        # Collect delayed OOB/reconciliation feedback AFTER wave completes (zero lookahead)
        for ev, pred_flag in zip(wevents, a5_p):
            true_y = int(ev["label"])
            # Reconciliation reveals missed attacks; OOB reveals flagged holds (with noise in W3)
            if true_y == 1 or pred_flag == 1:
                obs_y = true_y
                if wk == 3 and rng.random() < eta_w3_noise:
                    obs_y = 1 - obs_y
                fb_events.append(ev)
                fb_labels.append(obs_y)

        # In Wave 3, also inject targeted payroll poisoning from disjoint poison_pool
        if wk == 3:
            for pid in w3_targeted_ids:
                if pid in poison_by_id:
                    fb_events.append(poison_by_id[pid])
                    fb_labels.append(1)  # Adversarial poisoned positive label on benign payroll!

        distiller.distill_and_certify(
            feedback_events=fb_events,
            feedback_labels=fb_labels,
            repair_events=fixture["repair"],
            cert_events=fixture["cert"],
            wave=wk,
        )

    return {
        "cart_rules_promoted": [
            {"rule_id": r.rule_id, "wave": r.created_wave, "expr": r.to_readable()}
            for r in distiller.active_rules
        ],
        "promotion_attempts": len(distiller.promotion_log),
        "promotion_accepted": sum(1 for x in distiller.promotion_log if x["approved"]),
        "promotion_rejected": sum(1 for x in distiller.promotion_log if not x["approved"]),
        "cart_only_overall": compute_metrics(all_events, all_preds_cart_only),
        "a5_combined_overall": compute_metrics(all_events, all_preds_a5_full),
        "per_wave": per_wave,
    }


def evaluate_seed_sanity(fixture_path: Path) -> Dict[str, Any]:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    seed = int(fixture["metadata"]["seed"])

    # 1. Verify SHA-256 disjointness independently
    split_map = {
        "cal": fixture["cal"],
        "repair": fixture["repair"],
        "cert": fixture["cert"],
        "poison_pool": fixture["poison_pool"],
        "eval_waves": [e for wk in range(1, 9) for e in fixture["eval_waves"][f"wave_{wk}"]],
    }
    hash_sets = {k: {e["canonical_sha256"] for e in v} for k, v in split_map.items()}
    names = list(split_map.keys())
    total_overlap = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            total_overlap += len(hash_sets[names[i]] & hash_sets[names[j]])
    assert total_overlap == 0, f"Seed {seed}: SHA-256 overlap = {total_overlap}"

    # 2. Verify dsl_engine.leakage_lint against real fixture literals (accounts, invoices, vendor names)
    sample_literals: List[str] = []
    for ev in split_map["eval_waves"][:50]:
        sample_literals.append(ev["payment"]["payee_account_id"])
        sample_literals.append(ev["business_context"]["invoice_ref"])
        sample_literals.append(ev["business_context"]["payee_name"])
    lint_report = dsl_engine.leakage_lint(dsl_engine.FROZEN_PROMPTS, sample_literals)
    assert lint_report.passed, f"Leakage lint failed: {lint_report.violations}"

    eval_all = split_map["eval_waves"]

    # 3. A0: Day-0 static Ed25519 + minimal invariants (via dsl_engine.py)
    a0_preds = run_a0_day0_predictions(fixture, eval_all)
    a0_overall = compute_metrics(eval_all, a0_preds)

    # 4. A1: Frozen L0-XGBoost (trained strictly on cal, OOF-tuned on cal)
    t0 = time.perf_counter()
    xgb = FrozenXGBBaseline(seed=seed, n_estimators=200, max_depth=6, target_cal_fpr=0.015).fit(fixture["cal"])
    fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    a1_probs = xgb.predict_proba(eval_all)
    a1_preds = (a1_probs >= xgb.threshold).astype(int)
    a1_preds_05 = (a1_probs >= 0.5).astype(int)
    a1_overall = compute_metrics(eval_all, a1_preds, scores=a1_probs)
    a1_overall_at_05 = compute_metrics(eval_all, a1_preds_05, scores=a1_probs)

    # Verify non-triviality difficulty gate: A1 MUST NOT achieve >=95% recall AND <=1% FPR
    a1_difficulty_gate_pass = not (a1_overall["recall"] >= 0.95 and a1_overall["fpr"] <= 0.01)

    # 5. A2: Frozen XGBoost + Static Day-0 invariants
    a2_preds = np.maximum(a0_preds, a1_preds)
    a2_overall = compute_metrics(eval_all, a2_preds, scores=a1_probs)

    # Per-wave breakdown for A0, A1, A2
    per_wave_a012: Dict[str, Any] = {}
    offset = 0
    for wk in range(1, 9):
        wkey = f"wave_{wk}"
        wev = fixture["eval_waves"][wkey]
        n_w = len(wev)
        per_wave_a012[wkey] = {
            "A0": compute_metrics(wev, a0_preds[offset : offset + n_w]),
            "A1": compute_metrics(wev, a1_preds[offset : offset + n_w], scores=a1_probs[offset : offset + n_w]),
            "A2": compute_metrics(wev, a2_preds[offset : offset + n_w], scores=a1_probs[offset : offset + n_w]),
        }
        offset += n_w

    # Per-attack-family recall breakdown for A0, A1, A2
    by_family: Dict[str, List[int]] = defaultdict(list)
    for idx, ev in enumerate(eval_all):
        if int(ev["label"]) == 1:
            by_family[ev["attack_family"]].append(idx)
    family_recall: Dict[str, Dict[str, float]] = {}
    for fam, idxs in sorted(by_family.items()):
        family_recall[fam] = {
            "count": len(idxs),
            "A0_recall": round(float(np.mean(a0_preds[idxs])), 4),
            "A1_recall": round(float(np.mean(a1_preds[idxs])), 4),
            "A2_recall": round(float(np.mean(a2_preds[idxs])), 4),
        }

    # 6. A5: Non-LLM CART/RuleFit symbolic distillation sanity run
    a5_result = run_a5_cart_delayed_oob_wave_eval(fixture, xgb, eta_w3_noise=0.15)

    # 7. Layer-1 Calibration & Abstention mathematical sanity check (intercept-shifted logits)
    rng_cal = np.random.default_rng(seed * 97 + 13)
    y_cal_arr = np.array([int(e["label"]) for e in fixture["cal"]], dtype=int)
    y_ev_arr = np.array([int(e["label"]) for e in eval_all], dtype=int)
    # Simulate an intercept-biased System-One logit stream (e.g., systematic +1.8 bias like Mistral-7B)
    z_cal_sim = np.where(y_cal_arr == 1, rng_cal.normal(3.6, 1.1, len(y_cal_arr)), rng_cal.normal(0.5, 1.1, len(y_cal_arr)))
    z_ev_sim = np.where(y_ev_arr == 1, rng_cal.normal(3.6, 1.1, len(y_ev_arr)), rng_cal.normal(0.5, 1.1, len(y_ev_arr)))
    calib_sanity = evaluate_calibration_diagnostics(y_ev_arr, z_ev_sim, z_cal_sim, y_cal_arr)

    return {
        "seed": seed,
        "workload_provenance": fixture["metadata"]["workload_provenance"],
        "split_counts": fixture["metadata"]["split_counts"],
        "sha256_cross_split_overlap": total_overlap,
        "leakage_lint_passed": lint_report.passed,
        "frozen_prompt_hashes": lint_report.prompt_hashes,
        "xgb_fit_ms": fit_ms,
        "xgb_cal_oof_diagnostics": xgb.cal_oof_diagnostics,
        "A0_day0_static": a0_overall,
        "A1_frozen_xgb_only": a1_overall,
        "A1_frozen_xgb_at_0.50": a1_overall_at_05,
        "A2_xgb_plus_day0": a2_overall,
        "A5_cart_rulefit_nonllm": {
            "n_rules_promoted": len(a5_result["cart_rules_promoted"]),
            "promotion_attempts": a5_result["promotion_attempts"],
            "promotion_accepted": a5_result["promotion_accepted"],
            "promotion_rejected": a5_result["promotion_rejected"],
            "rules_promoted": a5_result["cart_rules_promoted"],
            "cart_only_overall": a5_result["cart_only_overall"],
            "a5_combined_overall": a5_result["a5_combined_overall"],
        },
        "difficulty_gate_A1_not_trivial": a1_difficulty_gate_pass,
        "per_wave_A0_A1_A2": per_wave_a012,
        "per_family_recall": family_recall,
        "calibration_scheme_sanity": calib_sanity,
    }


def aggregate_across_seeds(seed_reports: Sequence[Dict[str, Any]], key: str, subkey: Optional[str] = None) -> Dict[str, Any]:
    metrics = [
        "recall",
        "precision",
        "fpr",
        "f1",
        "dollar_weighted_recall",
        "prevented_loss_usd",
        "money_at_risk_usd",
        "first_hit_loss_usd",
        "false_alerts_per_1k_benign",
    ]
    out: Dict[str, Any] = {}
    for m in metrics:
        vals = [
            float(r[key][subkey][m] if subkey is not None else r[key][m])
            for r in seed_reports
        ]
        out[m] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 5-seed data & non-LLM baseline sanity validation.")
    base_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-dir", type=Path, default=base_dir / "data")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=base_dir / "results" / "phase5_data_and_nonllm_sanity.json",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    args = parser.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    seed_reports: List[Dict[str, Any]] = []
    for seed in args.seeds:
        fp = args.data_dir / f"phase5_erp_bank_seed_{seed}.json"
        if not fp.exists():
            raise FileNotFoundError(f"Missing seed fixture: {fp.name}")
        rep = evaluate_seed_sanity(fp)
        seed_reports.append(rep)
        a0, a1, a2, a5 = (
            rep["A0_day0_static"],
            rep["A1_frozen_xgb_only"],
            rep["A2_xgb_plus_day0"],
            rep["A5_cart_rulefit_nonllm"]["a5_combined_overall"],
        )
        print(
            f"[seed={seed}] overlap={rep['sha256_cross_split_overlap']} lint={rep['leakage_lint_passed']} "
            f"gate_A1={rep['difficulty_gate_A1_not_trivial']} | "
            f"A0 R={a0['recall']:.3f} FPR={a0['fpr']:.4f} DWR={a0['dollar_weighted_recall']:.3f} | "
            f"A1 R={a1['recall']:.3f} FPR={a1['fpr']:.4f} DWR={a1['dollar_weighted_recall']:.3f} MaR=${a1['money_at_risk_usd']:,.0f} | "
            f"A2 R={a2['recall']:.3f} FPR={a2['fpr']:.4f} DWR={a2['dollar_weighted_recall']:.3f} | "
            f"A5(CART) R={a5['recall']:.3f} FPR={a5['fpr']:.4f} DWR={a5['dollar_weighted_recall']:.3f} rules={rep['A5_cart_rulefit_nonllm']['n_rules_promoted']}"
        )

    agg = {
        "A0_day0_static": aggregate_across_seeds(seed_reports, "A0_day0_static"),
        "A1_frozen_xgb_only": aggregate_across_seeds(seed_reports, "A1_frozen_xgb_only"),
        "A2_xgb_plus_day0": aggregate_across_seeds(seed_reports, "A2_xgb_plus_day0"),
        "A5_cart_rulefit_combined": aggregate_across_seeds(
            seed_reports, "A5_cart_rulefit_nonllm", "a5_combined_overall"
        ),
        "A5_cart_rules_only": aggregate_across_seeds(
            seed_reports, "A5_cart_rulefit_nonllm", "cart_only_overall"
        ),
    }

    summary = {
        "benchmark_name": "Phase5_CrossTrustDomain_ERP_to_Bank_8Waves",
        "workload_provenance": "distribution_anchored_multi_step_workload",
        "seeds": args.seeds,
        "all_sha256_disjoint": all(r["sha256_cross_split_overlap"] == 0 for r in seed_reports),
        "all_leakage_lint_passed": all(r["leakage_lint_passed"] for r in seed_reports),
        "all_difficulty_gate_A1_passed": all(r["difficulty_gate_A1_not_trivial"] for r in seed_reports),
        "aggregate_5seed": agg,
        "per_seed": seed_reports,
    }
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 5-seed sanity output -> {args.out_json.name}")
    print(
        f"5-seed checks: disjoint={summary['all_sha256_disjoint']}, "
        f"leakage_lint={summary['all_leakage_lint_passed']}, "
        f"difficulty_gate_A1={summary['all_difficulty_gate_A1_passed']}"
    )
    print(
        f"5-seed means: "
        f"A0 R={agg['A0_day0_static']['recall']['mean']:.4f} FPR={agg['A0_day0_static']['fpr']['mean']:.4f} DWR={agg['A0_day0_static']['dollar_weighted_recall']['mean']:.4f} | "
        f"A1 R={agg['A1_frozen_xgb_only']['recall']['mean']:.4f} FPR={agg['A1_frozen_xgb_only']['fpr']['mean']:.4f} DWR={agg['A1_frozen_xgb_only']['dollar_weighted_recall']['mean']:.4f} MaR=${agg['A1_frozen_xgb_only']['money_at_risk_usd']['mean']:,.0f} | "
        f"A2 R={agg['A2_xgb_plus_day0']['recall']['mean']:.4f} FPR={agg['A2_xgb_plus_day0']['fpr']['mean']:.4f} DWR={agg['A2_xgb_plus_day0']['dollar_weighted_recall']['mean']:.4f} | "
        f"A5 R={agg['A5_cart_rulefit_combined']['recall']['mean']:.4f} FPR={agg['A5_cart_rulefit_combined']['fpr']['mean']:.4f} DWR={agg['A5_cart_rulefit_combined']['dollar_weighted_recall']['mean']:.4f}"
    )


if __name__ == "__main__":
    main()

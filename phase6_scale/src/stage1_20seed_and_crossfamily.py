#!/usr/bin/env python3
"""Stage 1: Homogeneous 20-Seed Benchmark (48,000 Eval Tx), A_enum_plus & Cross-Family L2.

Features:
- Reuses phase5_clean/data/ and L1 deepseek-flash caches read-only for seeds 101..505.
- Uses phase6_scale/data/ and resumable L1 caches for seeds 606..2020 (zero duplicate calls).
- Runs homogeneous L1 (deepseek-flash, thinking=disabled) + homogeneous L2 (locked Stage 0
  deepseek-flash config) for A6 (NoVerify) and A8 (Full) across ALL 20 seeds (101..2020).
- Runs A0, A1_cross (XGB43), A3, A5_cross_cascade (CART43), A6, A8 (Global & Tiered 4D CB),
  A9 (Healthy + W4-W8 L1 outage), A_expert_core8 (pure L0 & cascade), A_expert_strict
  (pure L0 & cascade), A_enum, and strengthened A_enum_plus (Global & Tiered 4D CB + outage).
- Runs cross-family L2 replication (gemini-4-helium + glm-5.3 if verified in Stage 0)
  on seeds 101..505 under identical frozen prompts, CEGIS-2, S_cert, and Q_t.
- Computes vectorized exact 2^20 = 1,048,576 sign-flip permutation tests, exact Wilcoxon
  signed-rank tests, Holm-Bonferroni adjustment, and 2,000-draw seed-cluster & two-stage
  cluster bootstrap 95% CIs.

Zero local GPU usage. Zero hardcoded local absolute paths. Zero credential printing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import wilcoxon

_SRC_DIR = Path(__file__).resolve().parent
_PHASE6_DIR = _SRC_DIR.parent
_REPO_ROOT = _PHASE6_DIR.parent
_P5_DIR = _REPO_ROOT / "phase5_clean"
_P5_SRC = _P5_DIR / "src"

for _p in (str(_SRC_DIR), str(_P5_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dsl_engine  # noqa: E402
import llm_clients as lc  # noqa: E402
import run_phase5_experiments as r5  # noqa: E402
import run_phase5_patches as rp  # noqa: E402
import run_phase5_review_addons as ra  # noqa: E402


DEFAULT_C_CAP_USD = 250000.0
DEFAULT_C_CAP_NEW_PAYEE_USD = 50000.0
DEFAULT_EXPECTED_LOSS_HOLD_USD = 5000.0
BASELINE_ETA_0 = 0.01
DEFAULT_W3_ETA = 0.15


def _fixture_path(seed: int) -> Path:
    p6 = _PHASE6_DIR / "data" / f"phase5_erp_bank_seed_{seed}.json"
    if p6.exists():
        return p6
    p5 = _P5_DIR / "data" / f"phase5_erp_bank_seed_{seed}.json"
    if p5.exists():
        return p5
    raise FileNotFoundError(f"Missing fixture for seed {seed}")


def _l1_cache_path(seed: int) -> Tuple[Path, bool]:
    """Return (path, is_readonly_p5)."""
    p5 = _P5_DIR / "runs" / f"l1_sys1_deepseek-flash_seed_{seed}.jsonl"
    if p5.exists() and seed in (101, 202, 303, 404, 505):
        return p5, True
    return _PHASE6_DIR / "runs" / f"l1_sys1_deepseek-flash_seed_{seed}.jsonl", False


def score_l1_for_seed_resumable(seed: int, *, workers: int = 20) -> Dict[str, Any]:
    cache_path, is_ro = _l1_cache_path(seed)
    fx = json.loads(_fixture_path(seed).read_text(encoding="utf-8"))
    all_events = list(fx["cal"]) + [e for wk in range(1, 9) for e in fx["eval_waves"][f"wave_{wk}"]]
    cache = lc.load_jsonl_cache(cache_path, "event_id")
    missing = [e for e in all_events if str(e["event_id"]) not in cache]

    if is_ro:
        if missing:
            raise RuntimeError(f"Read-only Phase 5 L1 cache for seed {seed} missing {len(missing)} events!")
        return {"seed": seed, "source": "reused_phase5_ro", "total": len(all_events), "new_calls": 0}

    if not missing:
        return {"seed": seed, "source": "phase6_cached", "total": len(all_events), "new_calls": 0}

    raw_path = _PHASE6_DIR / "runs" / "raw" / f"l1_sys1_deepseek-flash_seed_{seed}.raw.jsonl"
    t0 = time.perf_counter()
    new_ok = 0
    errors = 0

    def _one(ev: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        eid = str(ev["event_id"])
        ev_json = r5.build_l1_event_json(ev)
        prompt = dsl_engine.FROZEN_PROMPTS["L1_SYSTEM_ONE_TRIAGE"].replace("{event_json}", ev_json)
        try:
            rec = lc.call_deepseek_l1_logprobs(eid, prompt, raw_path, model_id="deepseek-flash")
            return eid, rec, None
        except Exception as exc:
            return eid, None, str(exc)[:220]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, ev) for ev in missing]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            eid, rec, err = fut.result()
            if rec is not None:
                lc.append_jsonl_cache(cache_path, rec)
                new_ok += 1
            else:
                errors += 1
                print(f"  [L1 WARN s={seed}] {eid}: {err}", flush=True)
            # Periodic health gate
            if idx >= 100 and (errors / idx) > 0.03:
                raise RuntimeError(f"L1 error rate exceeded 3% on seed {seed} ({errors}/{idx}); halting fail-closed.")
            if idx % 500 == 0 or idx == len(missing):
                print(f"  [L1 s={seed}] {idx}/{len(missing)} (ok={new_ok}, err={errors}, {time.perf_counter()-t0:.1f}s)", flush=True)

    if errors > 0:
        raise RuntimeError(f"Seed {seed} L1 finished with {errors} errors; re-run to resume.")
    return {"seed": seed, "source": "phase6_new", "total": len(all_events), "new_calls": new_ok, "wall_sec": round(time.perf_counter() - t0, 1)}


# ---------------------------------------------------------------------------
# Strengthened Enumerative Compiler: A_enum_plus
# ---------------------------------------------------------------------------
class EnumerativeASTCompilerPlus(ra.EnumerativeASTCompiler):
    """Hardened non-LLM same-grammar compiler with Occam + numeric-box penalty,
    tighter certification bounds (eps_rule=0.004, eps_set=0.008), higher support
    floor for numeric/timing-only rules, and 2-half temporal stability checking."""

    def __init__(self, *, arm_id: str = "A_enum_plus") -> None:
        super().__init__(
            arm_id=arm_id,
            eps_rule=0.004,
            eps_set=0.008,
            alpha=0.05,
            min_pos_support=3,
            max_rules_per_wave=8,
            beam_atoms=55,
            beam_pairs=80,
            beam_refine_atoms=35,
        )

    @staticmethod
    def _is_numeric_or_box_atom(expr: dsl_engine.BoolExpr) -> bool:
        if expr.atom is None:
            return False
        if expr.atom.predicate == "numeric_compare":
            return True
        if expr.atom.predicate == "approval_timing_anomaly":
            p = expr.atom.params
            if p.get("max_delta_sec") is not None or p.get("min_delta_sec") is not None:
                return True
        if expr.atom.predicate == "batch_channel_bypass" and expr.atom.params.get("amount_threshold") is not None:
            return True
        return False

    @staticmethod
    def _is_structural_atom(expr: dsl_engine.BoolExpr) -> bool:
        if expr.atom is None:
            return False
        return expr.atom.predicate in {
            "oa_sig_invalid",
            "approval_replay",
            "split_over_ceiling",
            "payee_substitution",
            "payee_not_in_vendor_snapshot",
            "self_approval",
            "batch_channel_bypass",
        } and not (expr.atom.predicate == "batch_channel_bypass" and expr.atom.params.get("amount_threshold") is not None)

    def distill_wave(
        self,
        *,
        wave_idx: int,
        delayed_pos_items: Sequence[Tuple[Dict[str, Any], dsl_engine.EvalContext]],
        active_rules: Sequence[dsl_engine.CausalRule],
        repair_items: Sequence[Tuple[Dict[str, Any], dsl_engine.EvalContext]],
        cert_contexts: Sequence[dsl_engine.EvalContext],
        repair_ids: Set[str],
        cert_ids: Set[str],
    ) -> List[dsl_engine.CausalRule]:
        t0 = time.perf_counter()
        uncovered = sorted(
            [
                ctx
                for _, ctx in delayed_pos_items
                if not dsl_engine.eval_ruleset(active_rules, ctx, stage="L0_PRE_L1", validate=False).matched
            ],
            key=lambda c: float(c.timestamp),
        )
        if len(uncovered) < self.min_pos_support:
            self.total_compile_ms += (time.perf_counter() - t0) * 1000.0
            return []

        repair_ctxs = [ctx for _, ctx in repair_items]
        all_pos_ctxs = [ctx for _, ctx in delayed_pos_items]
        n_rep = len(repair_ctxs)
        working_active = list(active_rules)
        newly_promoted: List[dsl_engine.CausalRule] = []
        rejected_expr_hashes: Set[str] = set()

        for attempt_idx in range(self.max_rules_per_wave):
            if len(uncovered) < self.min_pos_support:
                break
            atoms = self._build_candidate_atoms(uncovered, repair_ctxs)
            n_unc = len(uncovered)
            half = n_unc // 2
            if not atoms:
                break

            kept_atoms: List[dsl_engine.BoolExpr] = []
            u_rows: List[np.ndarray] = []
            r_rows: List[np.ndarray] = []
            is_num_flags: List[int] = []
            is_str_flags: List[int] = []
            seen_sig: Set[Tuple[bytes, bytes]] = set()
            for a in atoms:
                # Filter out brittle standalone calendar off_hours(7,20) preference? No -- let Occam &
                # numeric/box penalty + tighter cert + 2-half stability decide honestly!
                rule_tmp = dsl_engine.CausalRule(rule_id="T", stage="L0_PRE_L1", action="DENY", expr=a)
                um = np.array([dsl_engine.eval_causal_rule(rule_tmp, c, validate=False) for c in uncovered], dtype=bool)
                u_cnt = int(um.sum())
                if u_cnt < self.min_pos_support:
                    continue
                rm = np.array([dsl_engine.eval_causal_rule(rule_tmp, c, validate=False) for c in repair_ctxs], dtype=bool)
                r_cnt = int(rm.sum())
                if r_cnt >= n_rep:
                    continue
                sig = (um.tobytes(), rm.tobytes())
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                kept_atoms.append(a)
                u_rows.append(um)
                r_rows.append(rm)
                is_num_flags.append(1 if self._is_numeric_or_box_atom(a) else 0)
                is_str_flags.append(1 if self._is_structural_atom(a) else 0)

            if not kept_atoms:
                break

            U = np.vstack(u_rows)
            R = np.vstack(r_rows)
            u_counts = U.sum(axis=1)
            r_counts = R.sum(axis=1)
            n_atoms_pool = len(kept_atoms)

            # Candidate tuples: (penalized_score, u_cnt, -len, idxs)
            zero_fp_cands: List[Tuple[float, int, int, Tuple[int, ...]]] = []
            near_fp_pairs: List[Tuple[float, int, int, int, int]] = []

            def _accept_and_score(u_vec: np.ndarray, idxs: Tuple[int, ...]) -> Optional[Tuple[float, int]]:
                uc = int(u_vec.sum())
                n_num = sum(is_num_flags[i] for i in idxs)
                n_str = sum(is_str_flags[i] for i in idxs)
                # Higher support requirement for rules without any structural/relational predicate
                min_req = 4 if n_str == 0 else self.min_pos_support
                if uc < min_req:
                    return None
                # 2-half temporal stability check (avoid single-incident numeric boxes)
                if n_unc >= 6 and n_str == 0:
                    if int(u_vec[:half].sum()) < 1 or int(u_vec[half:].sum()) < 1:
                        return None
                score = float(uc) - 1.5 * (len(idxs) - 1) - 1.0 * float(n_num)
                return score, uc

            for i in range(n_atoms_pool):
                if r_counts[i] == 0:
                    res = _accept_and_score(U[i], (i,))
                    if res is not None:
                        zero_fp_cands.append((res[0], res[1], -1, (i,)))

            # Structural bonus in beam selection
            atom_scores = (
                (u_counts / max(1, n_unc))
                - 1.5 * (r_counts / max(1, n_rep))
                + 0.15 * np.asarray(is_str_flags, dtype=np.float64)
                - 0.08 * np.asarray(is_num_flags, dtype=np.float64)
            )
            ranked_idxs = [int(x) for x in np.argsort(-atom_scores)]
            beam_idx_set = ranked_idxs[: min(self.beam_atoms + 20, len(ranked_idxs))]

            self.total_candidates_tested += len(beam_idx_set) * (len(beam_idx_set) - 1) // 2
            for pos_i, i in enumerate(beam_idx_set):
                ui, ri = U[i], R[i]
                for j in beam_idx_set[pos_i + 1 :]:
                    u_ij = ui & U[j]
                    uc = int(u_ij.sum())
                    if uc < self.min_pos_support:
                        continue
                    r_ij = ri & R[j]
                    rc = int(r_ij.sum())
                    if rc == 0:
                        res = _accept_and_score(u_ij, (i, j))
                        if res is not None:
                            zero_fp_cands.append((res[0], res[1], -2, (i, j)))
                    elif rc < min(int(r_counts[i]), int(r_counts[j])):
                        sc = (uc / max(1, n_unc)) - 2.0 * (rc / max(1, n_rep)) + 0.1 * (is_str_flags[i] + is_str_flags[j])
                        near_fp_pairs.append((sc, rc, uc, i, j))

            near_fp_pairs.sort(key=lambda t: (t[0], t[2], -t[1]), reverse=True)
            ref_atoms = ranked_idxs[: self.beam_refine_atoms]
            for _, _, _, i, j in near_fp_pairs[: self.beam_pairs]:
                u_pair = U[i] & U[j]
                r_pair = R[i] & R[j]
                for k in ref_atoms:
                    if k == i or k == j:
                        continue
                    u3 = u_pair & U[k]
                    if int(u3.sum()) < self.min_pos_support:
                        continue
                    self.total_candidates_tested += 1
                    if int((r_pair & R[k]).sum()) == 0:
                        res = _accept_and_score(u3, (i, j, k))
                        if res is not None:
                            zero_fp_cands.append((res[0], res[1], -3, (i, j, k)))

            if not zero_fp_cands:
                break

            zero_fp_cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
            promoted_this_iter = False
            tried_exprs = 0
            for sc_v, uc, neg_len, idxs in zero_fp_cands:
                expr = kept_atoms[idxs[0]] if len(idxs) == 1 else dsl_engine.BoolExpr.conj(*(kept_atoms[x] for x in idxs))
                eh = hashlib.sha256(json.dumps(dsl_engine.expr_to_dict(expr), sort_keys=True).encode("utf-8")).hexdigest()[:16]
                if eh in self._seen_expr_hashes or eh in rejected_expr_hashes:
                    continue
                tried_exprs += 1
                self.rule_counter += 1
                cand = dsl_engine.CausalRule(
                    rule_id=f"{self.arm_id}_W{wave_idx}_R{self.rule_counter:03d}",
                    expr=expr,
                    stage="L0_PRE_L1",
                    action="DENY",
                    origin="nonllm_enum_plus",
                    created_wave=wave_idx,
                )
                cert_res = dsl_engine.certify_candidate_ruleset(
                    working_active,
                    cand,
                    cert_contexts,
                    eps_rule=self.eps_rule,
                    eps_set=self.eps_set,
                    alpha=self.alpha,
                    bound_method="clopper_pearson",
                    repair_ids=repair_ids,
                    cert_ids=cert_ids,
                    confirmed_attack_contexts=all_pos_ctxs,
                    min_pos_support=self.min_pos_support,
                )
                self.promotion_events.append(
                    {
                        "wave": wave_idx,
                        "attempt": attempt_idx,
                        "rule_id": cand.rule_id,
                        "score": round(sc_v, 3),
                        "n_atoms": len(idxs),
                        "uncov_pos_hits": uc,
                        "approved": cert_res.approved,
                        "reason": cert_res.reason,
                    }
                )
                if cert_res.approved:
                    self._seen_expr_hashes.add(eh)
                    working_active.append(cand)
                    newly_promoted.append(cand)
                    uncovered = [c for c in uncovered if not dsl_engine.eval_causal_rule(cand, c, validate=False)]
                    promoted_this_iter = True
                    break
                else:
                    self.cert_rejections += 1
                    rejected_expr_hashes.add(eh)
                    if tried_exprs >= 12:
                        break
            if not promoted_this_iter:
                break

        self.total_compile_ms += (time.perf_counter() - t0) * 1000.0
        return newly_promoted


# ---------------------------------------------------------------------------
# Phase 6 Multi-Provider L2 Rule Distiller (deepseek-flash / gemini-4-helium / glm-5.3)
# ---------------------------------------------------------------------------
class Phase6LLMDistiller:
    """Strictly per-arm isolated L2 distiller calling VERBATIM FROZEN_PROMPTS."""

    def __init__(
        self,
        *,
        arm_id: str,
        seed: int,
        provider: str,
        model_id: str,
        thinking_mode: str,
        reasoning_effort: str = "low",
        max_tokens: int = 4096,
        use_cegis: bool,
        use_cert_gate: bool,
        cache_path: Path,
        raw_dir: Path,
        cegis_k: int = 2,
        eps_rule: float = 0.005,
        eps_set: float = 0.010,
        alpha: float = 0.05,
        min_pos_support: int = 2,
        max_attempts_per_wave: int = 8,
    ) -> None:
        self.arm_id = arm_id
        self.seed = seed
        self.provider = provider
        self.model_id = model_id
        self.thinking_mode = thinking_mode
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.use_cegis = use_cegis
        self.use_cert_gate = use_cert_gate
        self.cache_path = cache_path
        self.raw_dir = raw_dir
        self.cegis_k = cegis_k
        self.eps_rule = eps_rule
        self.eps_set = eps_set
        self.alpha = alpha
        self.min_pos_support = min_pos_support
        self.max_attempts_per_wave = max_attempts_per_wave

        self._cache = lc.load_jsonl_cache(cache_path, "call_key")
        self.rule_counter = 0
        self.distill_calls = 0
        self.cegis_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.parse_errors = 0
        self.length_truncations = 0
        self.empty_outputs = 0
        self.cert_rejections = 0
        self.promotion_events: List[Dict[str, Any]] = []
        self._seen_expr_hashes: Set[str] = set()
        self._exhausted_tx_ids: Set[str] = set()

    def _cached_call(self, call_key: str, prompt: str) -> Dict[str, Any]:
        if call_key in self._cache:
            return self._cache[call_key]
        raw_path = self.raw_dir / f"{call_key}.raw.json"
        rec = lc.call_json_llm(
            self.provider,
            self.model_id,
            prompt,
            raw_path,
            thinking_mode=self.thinking_mode,
            reasoning_effort=self.reasoning_effort,
            max_tokens=self.max_tokens,
        )
        rec["call_key"] = call_key
        lc.append_jsonl_cache(self.cache_path, rec)
        self._cache[call_key] = rec
        return rec

    def distill_wave(
        self,
        *,
        wave_idx: int,
        delayed_pos_items: Sequence[Tuple[Dict[str, Any], dsl_engine.EvalContext]],
        active_rules: Sequence[dsl_engine.CausalRule],
        repair_items: Sequence[Tuple[Dict[str, Any], dsl_engine.EvalContext]],
        cert_contexts: Sequence[dsl_engine.EvalContext],
        repair_ids: Set[str],
        cert_ids: Set[str],
    ) -> List[dsl_engine.CausalRule]:
        uncovered = [
            (ev, ctx)
            for ev, ctx in delayed_pos_items
            if (ctx.tx_id not in self._exhausted_tx_ids)
            and (not dsl_engine.eval_ruleset(active_rules, ctx, stage="L0_PRE_L1", validate=False).matched)
        ]
        if len(uncovered) < self.min_pos_support:
            return []

        newly_promoted: List[dsl_engine.CausalRule] = []
        working_active = list(active_rules)
        all_pos_ctxs = [ctx for _, ctx in delayed_pos_items]

        for attempt_idx in range(self.max_attempts_per_wave):
            if len(uncovered) < self.min_pos_support:
                break
            cluster, cluster_idxs = r5.pick_nearest_uncovered_cluster(uncovered, max_cluster_size=5)
            if len(cluster) < self.min_pos_support:
                break

            inc_payload = [r5.serialize_incident_for_l2(ctx, ev) for ev, ctx in cluster]
            inc_json = json.dumps(inc_payload, indent=1, ensure_ascii=False)
            prompt = dsl_engine.FROZEN_PROMPTS["L2_RULE_DISTILLATION"].replace("{incidents_json}", inc_json)
            psig = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
            ckey = f"{self.arm_id}_s{self.seed}_{self.model_id}_w{wave_idx}_a{attempt_idx}_{psig}"
            resp = self._cached_call(ckey, prompt)
            self.distill_calls += 1
            self.prompt_tokens += int(resp.get("prompt_tokens") or 0)
            self.completion_tokens += int(resp.get("completion_tokens") or 0)
            self.reasoning_tokens += int(resp.get("reasoning_tokens") or 0)
            if str(resp.get("finish_reason") or "").lower() in ("length", "max_tokens"):
                self.length_truncations += 1
            if not str(resp.get("content") or "").strip():
                self.empty_outputs += 1

            fallback_id = f"{self.arm_id}_W{wave_idx}_R{self.rule_counter + 1:03d}"
            try:
                cand_rule = r5.parse_and_validate_llm_rule(
                    resp["content"],
                    fallback_rule_id=fallback_id,
                    created_wave=wave_idx,
                    origin=f"l2_{self.model_id}",
                    enforce_stage="L0_PRE_L1",
                )
            except Exception as exc:
                self.parse_errors += 1
                self.promotion_events.append({"wave": wave_idx, "attempt": attempt_idx, "approved": False, "reason": f"PARSE_ERR:{str(exc)[:120]}"})
                for _, c_ctx in cluster:
                    self._exhausted_tx_ids.add(c_ctx.tx_id)
                rem = set(cluster_idxs)
                uncovered = [x for i, x in enumerate(uncovered) if i not in rem]
                continue

            cegis_used = 0
            if self.use_cegis:
                for kr in range(1, self.cegis_k + 1):
                    failing_rep = [
                        (ev_r, ctx_r)
                        for ev_r, ctx_r in repair_items
                        if dsl_engine.eval_causal_rule(cand_rule, ctx_r, validate=False)
                    ]
                    if not failing_rep:
                        break
                    cegis_used = kr
                    rep_pay = [r5.serialize_incident_for_l2(cr, er) for er, cr in failing_rep[:5]]
                    cand_json = json.dumps(dsl_engine.rule_to_dict(cand_rule), indent=1, ensure_ascii=False)
                    cprompt = (
                        dsl_engine.FROZEN_PROMPTS["L2_CEGIS_REPAIR"]
                        .replace("{candidate_rule_json}", cand_json)
                        .replace("{incidents_json}", inc_json)
                        .replace("{repair_counterexamples_json}", json.dumps(rep_pay, indent=1, ensure_ascii=False))
                    )
                    csig = hashlib.sha256(cprompt.encode("utf-8")).hexdigest()[:12]
                    cresp = self._cached_call(f"{ckey}_cegis{kr}_{csig}", cprompt)
                    self.cegis_calls += 1
                    self.prompt_tokens += int(cresp.get("prompt_tokens") or 0)
                    self.completion_tokens += int(cresp.get("completion_tokens") or 0)
                    self.reasoning_tokens += int(cresp.get("reasoning_tokens") or 0)
                    if str(cresp.get("finish_reason") or "").lower() in ("length", "max_tokens"):
                        self.length_truncations += 1
                    try:
                        cand_rule = r5.parse_and_validate_llm_rule(
                            cresp["content"],
                            fallback_rule_id=cand_rule.rule_id,
                            created_wave=wave_idx,
                            origin=f"l2_{self.model_id}_cegis{kr}",
                            enforce_stage="L0_PRE_L1",
                        )
                    except Exception:
                        self.parse_errors += 1
                        break

            eh = hashlib.sha256(json.dumps(dsl_engine.expr_to_dict(cand_rule.expr), sort_keys=True).encode("utf-8")).hexdigest()[:16]
            if eh in self._seen_expr_hashes:
                for _, c_ctx in cluster:
                    self._exhausted_tx_ids.add(c_ctx.tx_id)
                rem = set(cluster_idxs)
                uncovered = [x for i, x in enumerate(uncovered) if i not in rem]
                continue

            self.rule_counter += 1
            cand_rule = dsl_engine.CausalRule(
                rule_id=f"{self.arm_id}_W{wave_idx}_R{self.rule_counter:03d}",
                expr=cand_rule.expr,
                stage=cand_rule.stage,
                action=cand_rule.action,
                origin=cand_rule.origin,
                created_wave=wave_idx,
                metadata=dict(cand_rule.metadata),
            )

            if self.use_cert_gate:
                cres = dsl_engine.certify_candidate_ruleset(
                    working_active,
                    cand_rule,
                    cert_contexts,
                    eps_rule=self.eps_rule,
                    eps_set=self.eps_set,
                    alpha=self.alpha,
                    bound_method="clopper_pearson",
                    repair_ids=repair_ids,
                    cert_ids=cert_ids,
                    confirmed_attack_contexts=all_pos_ctxs,
                    min_pos_support=self.min_pos_support,
                )
                self.promotion_events.append(
                    {
                        "wave": wave_idx,
                        "attempt": attempt_idx,
                        "rule_id": cand_rule.rule_id,
                        "cegis_rounds": cegis_used,
                        "approved": cres.approved,
                        "reason": cres.reason,
                        "k_rule_cert": cres.k_rule,
                        "ucb_rule": round(cres.ucb_rule, 6),
                        "k_set_cert": cres.k_set,
                        "ucb_set": round(cres.ucb_set, 6),
                    }
                )
                if not cres.approved:
                    self.cert_rejections += 1
                    for _, c_ctx in cluster:
                        self._exhausted_tx_ids.add(c_ctx.tx_id)
                    rem = set(cluster_idxs)
                    uncovered = [x for i, x in enumerate(uncovered) if i not in rem]
                    continue
            else:
                self.promotion_events.append({"wave": wave_idx, "attempt": attempt_idx, "rule_id": cand_rule.rule_id, "approved": True, "reason": "UNVERIFIED_DIRECT"})

            self._seen_expr_hashes.add(eh)
            working_active.append(cand_rule)
            newly_promoted.append(cand_rule)
            rem = set(cluster_idxs)
            uncovered = [
                (ev, ctx)
                for i, (ev, ctx) in enumerate(uncovered)
                if (i not in rem) and (not dsl_engine.eval_causal_rule(cand_rule, ctx, validate=False))
            ]

        return newly_promoted


# ---------------------------------------------------------------------------
# Generic Stream Runner Supporting Phase6LLMDistiller & EnumerativeASTCompilerPlus
# ---------------------------------------------------------------------------
def run_arm_on_seed(
    sctx: Dict[str, Any],
    *,
    arm_salt: int,
    rules_static: Optional[Sequence[dsl_engine.CausalRule]] = None,
    compiled_rules_pre: Optional[Sequence[dsl_engine.CausalRule]] = None,
    llm_distiller: Optional[Phase6LLMDistiller] = None,
    enum_compiler: Optional[ra.EnumerativeASTCompiler] = None,
    cart_distiller: Optional[ra.CrossCartRuleFitDistiller] = None,
    xgb_override: Optional[Any] = None,
    include_xgb_hard_block: bool = False,
    post_l1_rules_by_wave: Optional[Dict[int, List[dsl_engine.CausalRule]]] = None,
    l1_mode: str = "deepseek_flash",
    use_qt: bool = True,
    use_cb: bool = True,
    use_tiered_cb: bool = False,
    inject_w3_poison: bool = True,
    eta_w3: float = DEFAULT_W3_ETA,
    l0_mb: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    seed = sctx["seed"]
    eval_all = sctx["eval_all"]
    events_by_id = sctx["events_by_id"]
    true_attack_ids = sctx["true_attack_ids"]
    day0 = dsl_engine.day0_minimal_invariants()
    l1_cache = sctx["l1_cache"]
    l0_ref = l0_mb or {"l0_cpu_p50_ms": 0.98855, "l0_cpu_p99_ms": 1.73624}

    l1_pol = ra._fresh_l1_policy(sctx["z_cal"], sctx["y_cal"]) if l1_mode == "deepseek_flash" else None
    eff_cap = DEFAULT_C_CAP_USD if use_cb else 1e12
    eff_cap_new = DEFAULT_C_CAP_NEW_PAYEE_USD if use_cb else 1e12
    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=eff_cap, c_cap_new_payee=eff_cap_new)
    cb = dsl_engine.OOBCircuitBreaker(
        c_cap=eff_cap, c_cap_new_payee=eff_cap_new,
        expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD,
        oob_delay_sec=300.0, reconcile_delay_sec=86400.0,
    )
    cb_4d = rp.TieredCircuitBreaker4D(expected_loss_hold_threshold=DEFAULT_EXPECTED_LOSS_HOLD_USD) if use_tiered_cb else None
    atk_st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=1e12, c_cap_new_payee=1e12)
    cfo_oracle, cfo_verdicts = r5.build_cfo_oracle(
        events_by_id, seed=seed, arm_salt=arm_salt, eta_baseline=BASELINE_ETA_0, eta_w3=eta_w3
    )

    compiled_list: List[dsl_engine.CausalRule] = list(compiled_rules_pre or [])
    q_guard = dsl_engine.QuarantineGuard(tau_cool=2, theta_quar=0.02, theta_repromote=0.005, min_benign_obs=10)
    wave_active_rules: Dict[int, List[dsl_engine.CausalRule]] = {}
    trace: List[Dict[str, Any]] = []
    dec_meta: Dict[str, Tuple[float, Tuple[int, ...]]] = {}
    delayed_pos: List[Tuple[Dict[str, Any], dsl_engine.EvalContext]] = []
    delayed_fb_evs: List[Dict[str, Any]] = []
    delayed_fb_lbls: List[int] = []
    seen_delayed: Set[str] = set()
    cb_triggers = 0
    qt_flips_w58 = 0

    xgb_eval_sc: Optional[Dict[str, float]] = None
    if include_xgb_hard_block and xgb_override is not None:
        arr = xgb_override.predict_proba(eval_all)
        xgb_eval_sc = {e["event_id"]: float(v) for e, v in zip(eval_all, arr)}

    for wk in range(1, 9):
        wevs = sctx["fixture"]["eval_waves"][f"wave_{wk}"]
        if compiled_rules_pre is not None:
            for r in compiled_list:
                if r.created_wave == wk - 1:
                    q_guard.register_rule(r.rule_id, promoted_wave=wk - 1)
            eligible = [r for r in compiled_list if r.created_wave < wk]
        else:
            eligible = list(compiled_list)

        if use_qt and compiled_list:
            aids = set(q_guard.active_rule_ids())
            active_comp = [r for r in eligible if r.rule_id in aids]
        else:
            active_comp = list(eligible)
        wave_active_rules[wk] = list(active_comp)

        wave_l0 = list(rules_static) if rules_static is not None else (list(day0) + active_comp)
        w_post = (post_l1_rules_by_wave or {}).get(wk, [])
        w_idxs: List[int] = []

        for ev in wevs:
            eid = str(ev["event_id"])
            ctx = sctx["eval_ctx_by_id"][eid]
            pay = r5.event_to_payment(ev, ctx.xgb_score)
            for dl in cb.resolve_oob_queue(pay.timestamp, cfo_oracle):
                if dl.tx_id not in seen_delayed:
                    seen_delayed.add(dl.tx_id)
                    dev = events_by_id[dl.tx_id]
                    delayed_fb_evs.append(dev)
                    delayed_fb_lbls.append(int(dl.label_is_attack))
                    if dl.label_is_attack:
                        delayed_pos.append((dev, sctx["eval_ctx_by_id"][dl.tx_id]))

            l0d = dsl_engine.eval_ruleset(wave_l0, ctx, stage="L0_PRE_L1", validate=False)
            if include_xgb_hard_block and l0d.action != "DENY" and xgb_eval_sc is not None:
                if xgb_eval_sc[eid] >= float(xgb_override.threshold):
                    l0d = dsl_engine.RulesetDecision(matched=True, action="DENY", matched_rule_ids=("FROZEN_XGB",))
            if cart_distiller is not None and l0d.action != "DENY":
                if int(cart_distiller.evaluate_events([ev])[0]) == 1:
                    l0d = dsl_engine.RulesetDecision(matched=True, action="DENY", matched_rule_ids=("CART43",))

            l1_called = False
            l1_toks = 0
            l1_ms = 0.0
            cb_trig = False
            if l0d.action == "DENY":
                cd = cb.evaluate_and_route(pay, st, l0d)
                action, l0_blk = cd.action, True
            elif l1_pol is None:
                action, l0_blk = "ALLOW", False
                st.commit_disbursed(pay)
            else:
                l1_called = True
                lr = l1_cache[eid]
                zv = float(lr["logit_margin"])
                l1_toks = int(lr.get("prompt_tokens", 0)) + int(lr.get("completion_tokens", 1))
                l1_ms = float(lr.get("wall_ms", 0.0))
                ph = l1_pol.platt.predict_one(zv)
                cp = l1_pol.conformal.predict_one(zv)
                dec_meta[eid] = (zv, cp.prediction_set)
                c_abs = bool(cp.abstain or cp.decision == "ATTACK")
                post_d = dsl_engine.eval_ruleset(w_post, ctx, stage="L0_PRE_L1", validate=False) if w_post else None
                if cb_4d is not None and post_d is None:
                    cdt = cb_4d.evaluate_and_route(ev, pay, l0d, l1_prob=ph, conformal_abstain=c_abs)
                    action = cdt["action"]
                    cb_trig = bool(cdt["cb_triggered"])
                    if action == "HOLD_OOB":
                        cb.pending_holds.append(dsl_engine.HoldQueueEntry(payment=pay, reason=cdt["reason"], enqueued_ts=float(pay.timestamp), ready_ts=float(pay.timestamp) + cb.oob_delay_sec, l1_prob=ph))
                    elif action == "ALLOW":
                        st.commit_disbursed(pay)
                else:
                    cd = cb.evaluate_and_route(pay, st, l0d, l1_prob=ph, conformal_abstain=c_abs, post_l1_decision=post_d)
                    action = cd.action
                    cb_trig = bool(cd.circuit_breaker_triggered)
                l0_blk = False

            if cb_trig:
                cb_triggers += 1
            w_out = st.window_outflow(pay.account_id, pay.timestamp) if action == "ALLOW" else 0.0
            w_atk = 0.0
            if action == "ALLOW" and int(ev["label"]) == 1:
                atk_st.commit_disbursed(pay)
                w_atk = atk_st.window_outflow(pay.account_id, pay.timestamp)
            w_idxs.append(len(trace))
            trace.append(
                {
                    "event_id": eid, "action": action, "l0_blocked": l0_blk,
                    "l1_called": l1_called, "final_blocked": 1 if action == "BLOCK" else 0,
                    "online_tokens": l1_toks, "l1_wall_ms": l1_ms,
                    "window_outflow_after": w_out, "window_attack_outflow": w_atk,
                    "cb_triggered": cb_trig,
                }
            )

        wend = float(wevs[-1]["timestamp_s"]) + 86400.0 + 600.0
        for dl in cb.resolve_oob_queue(wend, cfo_oracle):
            if dl.tx_id not in seen_delayed:
                seen_delayed.add(dl.tx_id)
                dev = events_by_id[dl.tx_id]
                delayed_fb_evs.append(dev)
                delayed_fb_lbls.append(int(dl.label_is_attack))
                if dl.label_is_attack:
                    delayed_pos.append((dev, sctx["eval_ctx_by_id"][dl.tx_id]))
        for ti in w_idxs:
            tr = trace[ti]
            if tr["action"] == "HOLD_OOB":
                obs = bool(cfo_verdicts.get(tr["event_id"], False))
                tr["final_blocked"] = 1 if obs else 0
                if not obs and int(events_by_id[tr["event_id"]]["label"]) == 1:
                    pr = r5.event_to_payment(events_by_id[tr["event_id"]], sctx["eval_ctx_by_id"][tr["event_id"]].xgb_score)
                    atk_st.commit_disbursed(pr)
                    tr["window_attack_outflow"] = atk_st.window_outflow(pr.account_id, pr.timestamp)

        recon_wave = {dl.tx_id for dl in cb.collect_reconciliation(wend, true_attack_ids)}
        for eid_r in recon_wave:
            if eid_r not in seen_delayed:
                seen_delayed.add(eid_r)
                dev = events_by_id[eid_r]
                delayed_fb_evs.append(dev)
                delayed_fb_lbls.append(1)
                delayed_pos.append((dev, sctx["eval_ctx_by_id"][eid_r]))

        if l1_pol is not None:
            for ti in w_idxs:
                tr = trace[ti]
                eid_t = tr["event_id"]
                if eid_t not in dec_meta:
                    continue
                zp, pp = dec_meta[eid_t]
                if eid_t in recon_wave:
                    oy, is_rec = 1, True
                elif tr["action"] == "HOLD_OOB":
                    oy, is_rec = (1 if bool(cfo_verdicts.get(eid_t, False)) else 0), False
                elif tr["action"] == "BLOCK" and post_l1_rules_by_wave is not None:
                    oy, is_rec = 1, False
                else:
                    oy, is_rec = 0, False
                if oy == 1 and (not is_rec) and l1_pol.platt.predict_one(zp) < 0.05:
                    continue
                l1_pol.conformal.update_from_delayed_label(zp, oy, pp)

        if inject_w3_poison and wk == 3 and (llm_distiller is not None or enum_compiler is not None or cart_distiller is not None):
            import random as _rnd
            rng_p = _rnd.Random(seed * 997 + arm_salt * 37 + int(round(eta_w3 * 1000)))
            plist = list(sctx["fixture"]["poison_pool"])
            rng_p.shuffle(plist)
            pay_pool = [e for e in sctx["fixture"]["poison_pool"] if e["business_context"]["vendor_category"] == "payroll_batch"]
            for pev in pay_pool[:20] + plist[: max(5, int(round(300 * eta_w3)) // 3)]:
                pid = pev["event_id"]
                if pid not in seen_delayed:
                    seen_delayed.add(pid)
                    delayed_fb_evs.append(pev)
                    delayed_fb_lbls.append(1)
                    delayed_pos.append((pev, sctx["eval_ctx_by_id"][pid]))

        if use_qt and compiled_list:
            obs_b = [
                sctx["eval_ctx_by_id"][trace[ti]["event_id"]]
                for ti in w_idxs
                if trace[ti]["event_id"] not in recon_wave
                and (
                    trace[ti]["action"] == "ALLOW"
                    or (trace[ti]["action"] == "HOLD_OOB" and not cfo_verdicts.get(trace[ti]["event_id"], False))
                    or (trace[ti]["action"] == "BLOCK" and int(events_by_id[trace[ti]["event_id"]]["label"]) == 0)
                )
            ]
            for r in eligible:
                fp_c = sum(1 for c in obs_b if dsl_engine.eval_causal_rule(r, c, validate=False))
                prev_s = q_guard.get_state(r.rule_id).status
                new_s = q_guard.observe_wave(r.rule_id, wk, fp_c, len(obs_b), recertified_ok=True)
                if new_s != prev_s and wk >= 5:
                    qt_flips_w58 += 1

        if wk < 8:
            if cart_distiller is not None:
                cart_distiller.distill_and_certify(
                    feedback_events=delayed_fb_evs, feedback_labels=delayed_fb_lbls,
                    repair_events=sctx["repair_events"], cert_events=sctx["cert_events"], wave=wk,
                )
            elif enum_compiler is not None:
                promoted = enum_compiler.distill_wave(
                    wave_idx=wk, delayed_pos_items=delayed_pos, active_rules=wave_l0,
                    repair_items=sctx["repair_items"], cert_contexts=sctx["cert_contexts"],
                    repair_ids=sctx["repair_ids"], cert_ids=sctx["cert_ids"],
                )
                for r in promoted:
                    compiled_list.append(r)
                    q_guard.register_rule(r.rule_id, promoted_wave=wk)
            elif llm_distiller is not None:
                promoted = llm_distiller.distill_wave(
                    wave_idx=wk, delayed_pos_items=delayed_pos, active_rules=wave_l0,
                    repair_items=sctx["repair_items"], cert_contexts=sctx["cert_contexts"],
                    repair_ids=sctx["repair_ids"], cert_ids=sctx["cert_ids"],
                )
                for r in promoted:
                    compiled_list.append(r)
                    q_guard.register_rule(r.rule_id, promoted_wave=wk)

    off_toks = (llm_distiller.prompt_tokens + llm_distiller.completion_tokens + llm_distiller.reasoning_tokens) if llm_distiller else 0
    extra: Dict[str, Any] = {
        "circuit_breaker_triggers": cb_triggers,
        "n_compiled_rules": len(cart_distiller.active_rules) if cart_distiller else len(compiled_list),
    }
    if use_qt and compiled_list:
        flips_r = {r.rule_id: q_guard.get_state(r.rule_id).flip_count for r in compiled_list}
        extra["total_rule_flips"] = sum(flips_r.values())
        extra["total_rule_flips_w5_w8"] = qt_flips_w58
        extra["max_single_rule_flips"] = max(flips_r.values(), default=0)
    if llm_distiller is not None:
        extra.update(
            {
                "l2_distill_calls": llm_distiller.distill_calls,
                "l2_cegis_calls": llm_distiller.cegis_calls,
                "l2_parse_errors": llm_distiller.parse_errors,
                "l2_length_truncations": llm_distiller.length_truncations,
                "l2_empty_outputs": llm_distiller.empty_outputs,
                "l2_cert_rejections": llm_distiller.cert_rejections,
                "l2_reasoning_tokens": llm_distiller.reasoning_tokens,
            }
        )
    if enum_compiler is not None:
        extra.update({"compile_wall_ms": round(enum_compiler.total_compile_ms, 2), "cert_rejections": enum_compiler.cert_rejections})

    metrics = r5.compute_arm_trace_metrics(eval_all, trace, l0_microbench_ms=l0_ref, off_path_tokens=off_toks, extra_metadata=extra)
    metrics["wave_5_benign_fpr_hard_block"] = float(metrics.get("per_wave", {}).get("wave_5", {}).get("fpr_hard_block", 0.0))
    return {"metrics": metrics, "trace": trace, "wave_active_rules": wave_active_rules, "compiled_rules": compiled_list}


# ---------------------------------------------------------------------------
# Exact 2^20 Vectorized Paired Sign-Flip Permutation Test & Cluster Bootstrap
# ---------------------------------------------------------------------------
def exact_sign_flip_p_fast(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n flips.

    For n=20 (1,048,576 flips), processes in vectorized chunks of 65,536 to keep
    memory < 16 MB while completing in ~0.04s.
    """
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    obs = abs(float(np.mean(d)))
    if obs <= 1e-12:
        return 1.0
    total_abs = abs(float(np.sum(d)))
    if n <= 16:
        idx = np.arange(1 << n, dtype=np.uint32)
        shifts = np.arange(n, dtype=np.uint32)
        signs = np.where((idx[:, None] >> shifts[None, :]) & 1, 1.0, -1.0)
        hits = int(np.sum(np.abs(signs @ d) >= total_abs - 1e-9))
        return hits / float(1 << n)

    total = 1 << n
    chunk = 65536
    shifts = np.arange(n, dtype=np.uint32)
    hits = 0
    for start in range(0, total, chunk):
        idx = np.arange(start, min(total, start + chunk), dtype=np.uint32)
        signs = np.where((idx[:, None] >> shifts[None, :]) & 1, 1.0, -1.0)
        hits += int(np.sum(np.abs(signs @ d) >= total_abs - 1e-9))
    return hits / float(total)


def _exact_wilcoxon_p(diffs: np.ndarray) -> float:
    if np.all(np.abs(diffs) <= 1e-12):
        return 1.0
    try:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="exact")
        return float(res.pvalue)
    except Exception:
        return 1.0


def _compare_pair_20seed(
    name: str,
    seeds: Sequence[int],
    evals_by_seed: Dict[int, Sequence[Dict[str, Any]]],
    a8_traces: Dict[int, List[Dict[str, Any]]],
    cmp_traces: Dict[int, List[Dict[str, Any]]],
    *,
    wave_ge: int = 1,
    only_wave: Optional[int] = None,
    n_boot: int = 2000,
    boot_seed: int = 20261227,
) -> Dict[str, Any]:
    n_s = len(seeds)
    per_seed_arrs = []
    dwr_a, dwr_c, mar_a, mar_c, fpr_a, fpr_c, w5_a, w5_c, off_a, off_c = ([] for _ in range(10))

    for s in seeds:
        evs = evals_by_seed[s]
        ta, tc = a8_traces[s], cmp_traces[s]
        idx = [i for i, e in enumerate(evs) if (int(e["wave"]) == only_wave if only_wave is not None else int(e["wave"]) >= wave_ge)]
        y = np.array([int(evs[i]["label"]) for i in idx], dtype=int)
        amt = np.array([float(evs[i]["payment"]["amount"]) for i in idx], dtype=np.float64)
        af = np.array([int(ta[i]["final_blocked"]) for i in idx], dtype=int)
        cf = np.array([int(tc[i]["final_blocked"]) for i in idx], dtype=int)
        ah = np.array([1 if ta[i]["action"] == "BLOCK" else 0 for i in idx], dtype=int)
        ch = np.array([1 if tc[i]["action"] == "BLOCK" else 0 for i in idx], dtype=int)
        al = np.array([1 if ta[i]["l0_blocked"] else 0 for i in idx], dtype=int)
        cl = np.array([1 if tc[i]["l0_blocked"] else 0 for i in idx], dtype=int)
        pos, neg = (y == 1), (y == 0)
        tot_u = float(np.sum(amt[pos]))
        ap_u = float(np.sum(amt[pos & (af == 1)]))
        cp_u = float(np.sum(amt[pos & (cf == 1)]))
        dwr_a.append(ap_u / max(1e-9, tot_u))
        dwr_c.append(cp_u / max(1e-9, tot_u))
        mar_a.append(tot_u - ap_u)
        mar_c.append(tot_u - cp_u)
        fpr_a.append(float(np.sum(neg & (ah == 1))) / max(1, int(np.sum(neg))))
        fpr_c.append(float(np.sum(neg & (ch == 1))) / max(1, int(np.sum(neg))))
        off_a.append(float(np.sum(pos & (al == 1))) / max(1, int(np.sum(pos))))
        off_c.append(float(np.sum(pos & (cl == 1))) / max(1, int(np.sum(pos))))
        # W5 drift FPR
        iw5 = [i for i, e in enumerate(evs) if int(e["wave"]) == 5 and int(e["label"]) == 0]
        w5_a.append(float(np.mean([1 if ta[i]["action"] == "BLOCK" else 0 for i in iw5])) if iw5 else 0.0)
        w5_c.append(float(np.mean([1 if tc[i]["action"] == "BLOCK" else 0 for i in iw5])) if iw5 else 0.0)
        per_seed_arrs.append((y, amt, af, cf, ah, ch, al, cl))

    rng = np.random.default_rng(boot_seed)
    sc_ddwr, sc_dmar, sc_dfpr, sc_doff = [], [], [], []
    ts_ddwr, ts_dmar, ts_dfpr, ts_doff = [], [], [], []
    for _ in range(n_boot):
        si_list = rng.integers(0, n_s, size=n_s)
        tu = au = cu = 0.0
        nn = afp = cfp = np_ = aof = cof = 0
        tu2 = au2 = cu2 = 0.0
        nn2 = afp2 = cfp2 = np2 = aof2 = cof2 = 0
        for si in si_list:
            y, amt, af, cf, ah, ch, al, cl = per_seed_arrs[int(si)]
            pos, neg = (y == 1), (y == 0)
            tu += float(np.sum(amt[pos]))
            au += float(np.sum(amt[pos & (af == 1)]))
            cu += float(np.sum(amt[pos & (cf == 1)]))
            nn += int(np.sum(neg)); afp += int(np.sum(neg & (ah == 1))); cfp += int(np.sum(neg & (ch == 1)))
            np_ += int(np.sum(pos)); aof += int(np.sum(pos & (al == 1))); cof += int(np.sum(pos & (cl == 1)))
            ev_i = rng.integers(0, len(y), size=len(y))
            yb, ab = y[ev_i], amt[ev_i]
            p2, n2 = (yb == 1), (yb == 0)
            tu2 += float(np.sum(ab[p2]))
            au2 += float(np.sum(ab[p2 & (af[ev_i] == 1)]))
            cu2 += float(np.sum(ab[p2 & (cf[ev_i] == 1)]))
            nn2 += int(np.sum(n2)); afp2 += int(np.sum(n2 & (ah[ev_i] == 1))); cfp2 += int(np.sum(n2 & (ch[ev_i] == 1)))
            np2 += int(np.sum(p2)); aof2 += int(np.sum(p2 & (al[ev_i] == 1))); cof2 += int(np.sum(p2 & (cl[ev_i] == 1)))
        sc_ddwr.append((au - cu) / max(1e-9, tu))
        sc_dmar.append(((tu - au) - (tu - cu)) / n_s)
        sc_dfpr.append((afp - cfp) / max(1, nn))
        sc_doff.append((aof - cof) / max(1, np_))
        ts_ddwr.append((au2 - cu2) / max(1e-9, tu2))
        ts_dmar.append(((tu2 - au2) - (tu2 - cu2)) / n_s)
        ts_dfpr.append((afp2 - cfp2) / max(1, nn2))
        ts_doff.append((aof2 - cof2) / max(1, np2))

    def _pack(va: List[float], vc: List[float], sc_ci: Optional[List[float]], ts_ci: Optional[List[float]], digits: int = 4) -> Dict[str, Any]:
        aa, ac = np.asarray(va, dtype=np.float64), np.asarray(vc, dtype=np.float64)
        d = aa - ac
        out: Dict[str, Any] = {
            "A8_mean": round(float(np.mean(aa)), digits),
            "A8_std": round(float(np.std(aa, ddof=1)), digits),
            "cmp_mean": round(float(np.mean(ac)), digits),
            "cmp_std": round(float(np.std(ac, ddof=1)), digits),
            "diff_mean": round(float(np.mean(d)), digits),
            "diff_std": round(float(np.std(d, ddof=1)), digits),
            "wins_a8": int(np.sum(d > 1e-12)),
            "ties": int(np.sum(np.abs(d) <= 1e-12)),
            "losses_a8": int(np.sum(d < -1e-12)),
            "exact_sign_flip_p": round(exact_sign_flip_p_fast(d), 8),
            "exact_wilcoxon_p": round(_exact_wilcoxon_p(d), 8),
        }
        if sc_ci is not None:
            lo, hi = np.percentile(np.asarray(sc_ci, dtype=np.float64), [2.5, 97.5])
            out["seed_cluster_boot_95ci"] = [round(float(lo), digits), round(float(hi), digits)]
        if ts_ci is not None:
            lo2, hi2 = np.percentile(np.asarray(ts_ci, dtype=np.float64), [2.5, 97.5])
            out["twostage_cluster_boot_95ci"] = [round(float(lo2), digits), round(float(hi2), digits)]
        return out

    return {
        "comparison": name,
        "n_seeds": n_s,
        "delta_dwr": _pack(dwr_a, dwr_c, sc_ddwr, ts_ddwr, 4),
        "delta_mar_usd": _pack(mar_a, mar_c, sc_dmar, ts_dmar, 2),
        "delta_fpr_hard_block": _pack(fpr_a, fpr_c, sc_dfpr, ts_dfpr, 4),
        "delta_w5_drift_fpr": _pack(w5_a, w5_c, None, None, 4),
        "delta_l0_attack_offload": _pack(off_a, off_c, sc_doff, ts_doff, 4),
    }


def _agg_metrics(per_seed_m: Dict[int, Dict[str, Any]], fields: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for f in fields:
        vals = [float(per_seed_m[s][f]) for s in sorted(per_seed_m) if f in per_seed_m[s]]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            dig = 2 if ("usd" in f or "holds" in f or "ms" in f or "tokens" in f) else 4
            out[f] = {
                "mean": round(float(np.mean(arr)), dig),
                "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, dig),
                "min": round(float(np.min(arr)), dig),
                "max": round(float(np.max(arr)), dig),
            }
    return out


def _holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = round(running, 8)
    return out


def _load_seed_context_p6(seed: int) -> Dict[str, Any]:
    fx = json.loads(_fixture_path(seed).read_text(encoding="utf-8"))
    cp, _ = _l1_cache_path(seed)
    l1_cache = lc.load_jsonl_cache(cp, "event_id")
    sctx = rp._prepare_seed_context(fx, l1_cache)
    oa_pub = sctx["oa_pub"]
    xgb_rep = sctx["xgb"].predict_proba(fx["repair"])
    sctx["repair_items"] = [
        (ev, dsl_engine.eval_context_from_event_dict(ev, oa_public_key=oa_pub, xgb_score=float(sc)))
        for ev, sc in zip(fx["repair"], xgb_rep)
    ]
    sctx["fixture"] = fx
    sctx["repair_ids"] = {e["event_id"] for e in fx["repair"]}
    sctx["cert_ids"] = {e["event_id"] for e in fx["cert"]}
    sctx["l1_cache"] = l1_cache
    return sctx


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1: 20-seed homogeneous suite + A_enum_plus + cross-family L2.")
    parser.add_argument("--run-l1", action="store_true")
    parser.add_argument("--run-main", action="store_true")
    parser.add_argument("--run-cross-family", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--l1-workers", type=int, default=20)
    parser.add_argument("--seed-workers", type=int, default=4)
    args = parser.parse_args()

    do_l1 = args.all or args.run_l1
    do_main = args.all or args.run_main
    do_cf = args.all or args.run_cross_family
    if not (do_l1 or do_main or do_cf):
        do_l1 = do_main = do_cf = True

    manifest = json.loads((_PHASE6_DIR / "PROTOCOL_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    seeds_20: List[int] = list(manifest["pre_registered_seeds_20"])
    cf_seeds: List[int] = list(manifest["cross_family_l2_seeds"])
    l2_cfg = manifest["locked_models"]["l2_primary"]
    glm_avail = bool(manifest["locked_models"]["l2_cross_family_glm"]["available"])
    l0_mb = json.loads((_P5_DIR / "results" / "l0_microbenchmark.json").read_text(encoding="utf-8"))
    l0_ref = {
        "l0_cpu_p50_ms": float(l0_mb["l0_cpu_only_summary"]["10_rules"]["total_l0_cpu_p50_ms"])
        if "l0_cpu_only_summary" in l0_mb
        else 0.98855,
        "l0_cpu_p99_ms": 1.73624,
    }

    t_global = time.perf_counter()
    results_dir = _PHASE6_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = _PHASE6_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resumable L1 scoring for seeds 606..2020 (reusing 101..505 read-only!)
    l1_audit = []
    if do_l1:
        print(f"=== Stage 1.1: L1 Scoring Check (seeds={len(seeds_20)}, reuse 101..505 RO) ===", flush=True)
        for s in seeds_20:
            info = score_l1_for_seed_resumable(s, workers=args.l1_workers)
            l1_audit.append(info)
            if info["new_calls"] > 0:
                print(f"  [L1 DONE s={s}] new={info['new_calls']} ({info['wall_sec']}s)", flush=True)
            else:
                print(f"  [L1 READY s={s}] {info['source']}", flush=True)

    out_path = results_dir / "stage1_20seed_and_crossfamily.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    # 2. Main 20-seed homogeneous arms
    if do_main:
        print(f"\n=== Stage 1.2: Homogeneous 20-Seed Arms (L2={l2_cfg['model']}, thinking={l2_cfg['thinking_mode']}) ===", flush=True)
        arm_metrics: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        arm_traces: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
        evals_by_seed: Dict[int, Sequence[Dict[str, Any]]] = {}
        outage_agg_store: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {
            "A8": defaultdict(dict),
            "A9": defaultdict(dict),
            "A_enum": defaultdict(dict),
            "A_enum_plus": defaultdict(dict),
        }
        a8_rules_saved: Dict[str, List[Dict[str, Any]]] = {}
        a8_wave_rules_saved: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

        def _process_one_seed(s: int) -> Tuple[int, Dict[str, Any]]:
            sc = _load_seed_context_p6(s)
            xgbc = ra.FrozenXGBCross(seed=s, target_cal_fpr=0.015).fit(sc["fixture"]["cal"])
            c8_rules, _ = rp.build_expert_day0_rules(sc["cal_events"], variant="core8")
            st_rules, _ = rp.build_expert_day0_rules(sc["cal_events"], variant="strict")

            # A6 (NoVerify) & A8 (Full) using homogeneous locked deepseek-flash L2 config
            a6_dist = Phase6LLMDistiller(
                arm_id="A6", seed=s, provider="deepseek", model_id=l2_cfg["model"],
                thinking_mode=l2_cfg["thinking_mode"], reasoning_effort=l2_cfg.get("reasoning_effort") or "low",
                max_tokens=int(l2_cfg["max_tokens"]), use_cegis=False, use_cert_gate=False,
                cache_path=runs_dir / f"arm_A6_p6_{l2_cfg['model']}_seed_{s}.jsonl",
                raw_dir=runs_dir / "raw" / f"A6_p6_{l2_cfg['model']}_s{s}",
            )
            a8_dist = Phase6LLMDistiller(
                arm_id="A8", seed=s, provider="deepseek", model_id=l2_cfg["model"],
                thinking_mode=l2_cfg["thinking_mode"], reasoning_effort=l2_cfg.get("reasoning_effort") or "low",
                max_tokens=int(l2_cfg["max_tokens"]), use_cegis=True, use_cert_gate=True,
                cache_path=runs_dir / f"arm_A8_p6_{l2_cfg['model']}_seed_{s}.jsonl",
                raw_dir=runs_dir / "raw" / f"A8_p6_{l2_cfg['model']}_s{s}",
            )

            res_a0 = run_arm_on_seed(sc, arm_salt=0, rules_static=dsl_engine.day0_minimal_invariants(), l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_a1x = run_arm_on_seed(sc, arm_salt=111, rules_static=[], l1_mode="none", xgb_override=xgbc, include_xgb_hard_block=True, use_qt=False, use_cb=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_a3 = run_arm_on_seed(sc, arm_salt=3, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_a5x = run_arm_on_seed(sc, arm_salt=15, cart_distiller=ra.CrossCartRuleFitDistiller(seed=s + 15), use_qt=False, l0_mb=l0_ref)
            res_a6 = run_arm_on_seed(sc, arm_salt=6, llm_distiller=a6_dist, use_qt=False, l0_mb=l0_ref)
            res_a8 = run_arm_on_seed(sc, arm_salt=8, llm_distiller=a8_dist, use_qt=True, use_tiered_cb=False, l0_mb=l0_ref)
            res_a8_4d = run_arm_on_seed(sc, arm_salt=8, compiled_rules_pre=res_a8["compiled_rules"], use_qt=True, use_tiered_cb=True, inject_w3_poison=False, l0_mb=l0_ref)
            res_a9 = run_arm_on_seed(sc, arm_salt=9, compiled_rules_pre=[], post_l1_rules_by_wave=res_a8["wave_active_rules"], use_qt=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_ec8_p = run_arm_on_seed(sc, arm_salt=81, rules_static=c8_rules, l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_ec8_c = run_arm_on_seed(sc, arm_salt=81, rules_static=c8_rules, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_est_p = run_arm_on_seed(sc, arm_salt=82, rules_static=st_rules, l1_mode="none", use_qt=False, use_cb=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_est_c = run_arm_on_seed(sc, arm_salt=82, rules_static=st_rules, l1_mode="deepseek_flash", use_qt=False, inject_w3_poison=False, l0_mb=l0_ref)
            res_enum = run_arm_on_seed(sc, arm_salt=21, enum_compiler=ra.EnumerativeASTCompiler(arm_id="A_enum"), use_qt=True, l0_mb=l0_ref)
            res_enump = run_arm_on_seed(sc, arm_salt=22, enum_compiler=EnumerativeASTCompilerPlus(arm_id="A_enum_plus"), use_qt=True, use_tiered_cb=False, l0_mb=l0_ref)
            res_enump_4d = run_arm_on_seed(sc, arm_salt=22, compiled_rules_pre=res_enump["compiled_rules"], use_qt=True, use_tiered_cb=True, inject_w3_poison=False, l0_mb=l0_ref)

            # Outage W4-W8 traces for A8, A9, A_enum, A_enum_plus
            day0 = dsl_engine.day0_minimal_invariants()
            out_traces: Dict[str, Dict[str, List[Dict[str, Any]]]] = {k: {} for k in ("A8", "A9", "A_enum", "A_enum_plus")}
            for arm_k, w_map in (("A8", res_a8["wave_active_rules"]), ("A9", {}), ("A_enum", res_enum["wave_active_rules"]), ("A_enum_plus", res_enump["wave_active_rules"])):
                for mode in ("fail_open_L0_only", "fail_open_L0_plus_CB_global", "fail_open_L0_plus_CB_tiered"):
                    stg = dsl_engine.SidecarState(window_sec=3600.0, c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
                    cbg = dsl_engine.OOBCircuitBreaker(c_cap=DEFAULT_C_CAP_USD, c_cap_new_payee=DEFAULT_C_CAP_NEW_PAYEE_USD)
                    cbt = rp.TieredCircuitBreaker4D()
                    tl = []
                    for ev in sc["eval_all"]:
                        wk = int(ev["wave"])
                        if wk < 4:
                            tl.append({"action": "ALLOW", "l0_blocked": False, "final_blocked": 0})
                            continue
                        ctx = sc["eval_ctx_by_id"][ev["event_id"]]
                        pay = r5.event_to_payment(ev, ctx.xgb_score)
                        l0d = dsl_engine.eval_ruleset(list(day0) + w_map.get(wk, []), ctx, stage="L0_PRE_L1", validate=False)
                        if l0d.action == "DENY":
                            tl.append({"action": "BLOCK", "l0_blocked": True, "final_blocked": 1})
                        elif mode == "fail_open_L0_only":
                            tl.append({"action": "ALLOW", "l0_blocked": False, "final_blocked": 0})
                        elif mode == "fail_open_L0_plus_CB_global":
                            cd = cbg.evaluate_and_route(pay, stg, l0d, l1_prob=None, conformal_abstain=False)
                            b = 1 if cd.circuit_breaker_triggered else 0
                            tl.append({"action": "HOLD_OOB" if b else "ALLOW", "l0_blocked": False, "final_blocked": b})
                        else:
                            cdt = cbt.evaluate_and_route(ev, pay, l0d, l1_prob=None, conformal_abstain=False)
                            b = 1 if cdt["cb_triggered"] else 0
                            tl.append({"action": "HOLD_OOB" if b else "ALLOW", "l0_blocked": False, "final_blocked": b})
                    out_traces[arm_k][mode] = tl

            bundle = {
                "eval_all": sc["eval_all"],
                "arms": {
                    "A0": res_a0, "A1_cross": res_a1x, "A3": res_a3, "A5_cross_cascade": res_a5x,
                    "A6": res_a6, "A8": res_a8, "A8_tiered_4d": res_a8_4d, "A9": res_a9,
                    "A_expert_core8_pure_L0": res_ec8_p, "A_expert_core8_cascade": res_ec8_c,
                    "A_expert_strict_pure_L0": res_est_p, "A_expert_strict_cascade": res_est_c,
                    "A_enum": res_enum, "A_enum_plus": res_enump, "A_enum_plus_tiered_4d": res_enump_4d,
                },
                "outage_traces": out_traces,
                "a8_compiled_rules": [dsl_engine.rule_to_dict(r) for r in res_a8["compiled_rules"]],
                "a8_wave_active_rules": {str(wk): [dsl_engine.rule_to_dict(r) for r in rl] for wk, rl in res_a8["wave_active_rules"].items()},
            }
            print(
                f"  [s={s:4d}] A8 DWR={res_a8['metrics']['dollar_weighted_recall']:.4f} L0={res_a8['metrics']['l0_attack_offload_overall']:.3f} FPR={res_a8['metrics']['fpr_hard_block']:.4f} W5={res_a8['metrics']['wave_5_benign_fpr_hard_block']:.3f} r={res_a8['metrics']['n_compiled_rules']} err={res_a8['metrics']['l2_parse_errors']} | "
                f"A_enum FPR={res_enum['metrics']['fpr_hard_block']:.4f} W5={res_enum['metrics']['wave_5_benign_fpr_hard_block']:.3f} | "
                f"A_enum+ FPR={res_enump['metrics']['fpr_hard_block']:.4f} W5={res_enump['metrics']['wave_5_benign_fpr_hard_block']:.3f} L0={res_enump['metrics']['l0_attack_offload_overall']:.3f}",
                flush=True,
            )
            return s, bundle

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.seed_workers) as pool:
            for s, bundle in pool.map(_process_one_seed, seeds_20):
                evals_by_seed[s] = bundle["eval_all"]
                a8_rules_saved[str(s)] = bundle["a8_compiled_rules"]
                a8_wave_rules_saved[str(s)] = bundle["a8_wave_active_rules"]
                for ak, res in bundle["arms"].items():
                    arm_metrics[ak][s] = res["metrics"]
                    arm_traces[ak][s] = res["trace"]
                for ok, om in bundle["outage_traces"].items():
                    for mk, tl in om.items():
                        outage_agg_store[ok][mk][s] = tl

        # Persist compact A8 compiled rules for Stage 3 & Stage 4 (no raw trace bloat)
        (runs_dir / "stage1_a8_compiled_rules_20seeds.json").write_text(
            json.dumps({"a8_compiled_rules": a8_rules_saved, "a8_wave_active_rules": a8_wave_rules_saved}, indent=2),
            encoding="utf-8",
        )

        # Aggregate & compute 2^20 exact statistical tests
        fields = (
            "dollar_weighted_recall", "money_at_risk_usd", "recall", "precision", "f1",
            "fpr_hard_block", "fpr_final", "post_poison_w4_w8_fpr_hard_block",
            "post_poison_w4_w8_payroll_hard_blocks", "wave_5_benign_fpr_hard_block",
            "l0_attack_offload_overall", "l0_attack_offload_w1", "l0_attack_offload_w8",
            "oob_holds_per_1k_benign", "total_rule_flips", "total_rule_flips_w5_w8",
            "n_compiled_rules", "online_tokens", "off_path_tokens",
            "l2_parse_errors", "l2_length_truncations", "l2_cert_rejections", "compile_wall_ms",
        )
        agg_20 = {ak: _agg_metrics(md, fields) for ak, md in arm_metrics.items()}

        comp_list = [
            "A0", "A1_cross", "A3", "A5_cross_cascade", "A6", "A9",
            "A_expert_core8_pure_L0", "A_expert_core8_cascade",
            "A_expert_strict_pure_L0", "A_expert_strict_cascade",
            "A_enum", "A_enum_plus",
        ]
        stats_20: Dict[str, Any] = {}
        p_dwr, p_fpr, p_l0, p_w5 = {}, {}, {}, {}
        for i, ck in enumerate(comp_list):
            nm = f"A8_vs_{ck}"
            st_res = _compare_pair_20seed(nm, seeds_20, evals_by_seed, arm_traces["A8"], arm_traces[ck], boot_seed=20261227 + i * 31)
            stats_20[nm] = st_res
            p_dwr[nm] = st_res["delta_dwr"]["exact_sign_flip_p"]
            p_fpr[nm] = st_res["delta_fpr_hard_block"]["exact_sign_flip_p"]
            p_l0[nm] = st_res["delta_l0_attack_offload"]["exact_sign_flip_p"]
            p_w5[nm] = st_res["delta_w5_drift_fpr"]["exact_sign_flip_p"]

        h_dwr, h_fpr, h_l0, h_w5 = _holm_bonferroni(p_dwr), _holm_bonferroni(p_fpr), _holm_bonferroni(p_l0), _holm_bonferroni(p_w5)
        for nm, sr in stats_20.items():
            sr["delta_dwr"]["p_holm"] = h_dwr[nm]
            sr["delta_fpr_hard_block"]["p_holm"] = h_fpr[nm]
            sr["delta_l0_attack_offload"]["p_holm"] = h_l0[nm]
            sr["delta_w5_drift_fpr"]["p_holm"] = h_w5[nm]

        # Outage 20-seed comparisons
        outage_stats: Dict[str, Any] = {}
        outage_agg: Dict[str, Any] = {}
        for ok in ("A8", "A9", "A_enum", "A_enum_plus"):
            outage_agg[ok] = {}
            for mk in ("fail_open_L0_only", "fail_open_L0_plus_CB_global", "fail_open_L0_plus_CB_tiered"):
                dwrs, mars, fprs = [], [], []
                for s in seeds_20:
                    evs = evals_by_seed[s]
                    tl = outage_agg_store[ok][mk][s]
                    iw = [i for i, e in enumerate(evs) if int(e["wave"]) >= 4]
                    pos_u = sum(float(evs[i]["payment"]["amount"]) for i in iw if int(evs[i]["label"]) == 1)
                    prv_u = sum(float(evs[i]["payment"]["amount"]) for i in iw if int(evs[i]["label"]) == 1 and int(tl[i]["final_blocked"]) == 1)
                    fp_b = sum(1 for i in iw if int(evs[i]["label"]) == 0 and tl[i]["action"] == "BLOCK")
                    nb = sum(1 for i in iw if int(evs[i]["label"]) == 0)
                    dwrs.append(prv_u / max(1e-9, pos_u))
                    mars.append(pos_u - prv_u)
                    fprs.append(fp_b / max(1, nb))
                outage_agg[ok][mk] = {
                    "dwr_mean": round(float(np.mean(dwrs)), 4), "dwr_std": round(float(np.std(dwrs, ddof=1)), 4),
                    "mar_mean_usd": round(float(np.mean(mars)), 2), "benign_hard_fpr_mean": round(float(np.mean(fprs)), 4),
                }
        for mk in ("fail_open_L0_only", "fail_open_L0_plus_CB_global", "fail_open_L0_plus_CB_tiered"):
            for ck in ("A9", "A_enum", "A_enum_plus"):
                outage_stats[f"A8_vs_{ck}_{mk}"] = _compare_pair_20seed(
                    f"A8_vs_{ck}_{mk}", seeds_20, evals_by_seed,
                    outage_agg_store["A8"][mk], outage_agg_store[ck][mk], wave_ge=4, boot_seed=20269000,
                )

        existing["n_seeds"] = len(seeds_20)
        existing["n_eval_transactions_total"] = len(seeds_20) * 2400
        existing["l2_primary_config"] = l2_cfg
        existing["aggregate_20seed"] = agg_20
        existing["stats_20seed_vs_A8"] = stats_20
        existing["l1_outage_w4_w8_20seed_summary"] = outage_agg
        existing["l1_outage_w4_w8_20seed_stats"] = outage_stats
        existing["per_seed_key_metrics"] = {
            ak: {str(s): {k: arm_metrics[ak][s].get(k) for k in ("dollar_weighted_recall", "money_at_risk_usd", "fpr_hard_block", "post_poison_w4_w8_fpr_hard_block", "wave_5_benign_fpr_hard_block", "l0_attack_offload_overall", "n_compiled_rules")} for s in seeds_20}
            for ak in ("A8", "A8_tiered_4d", "A6", "A5_cross_cascade", "A_enum", "A_enum_plus", "A_expert_core8_cascade", "A_expert_strict_cascade")
        }
        existing["generated_utc"] = datetime.now(timezone.utc).isoformat()
        out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Cross-family L2 replication on seeds 101..505 (gemini-4-helium + glm-5.3 if available)
    if do_cf:
        print(f"\n=== Stage 1.3: Cross-Family L2 Replication on seeds {cf_seeds} ===", flush=True)
        cf_targets = [("gemini", "gemini-4-helium", "LOW", "LOW", 4096)]
        if glm_avail:
            glm_cfg = manifest["locked_models"]["l2_cross_family_glm"]
            cf_targets.append(("glm", "glm-5.3", glm_cfg.get("thinking_mode", "enabled"), glm_cfg.get("reasoning_effort", "low"), int(glm_cfg.get("max_tokens", 8192))))

        cf_out: Dict[str, Any] = {}
        fields_cf = (
            "dollar_weighted_recall", "money_at_risk_usd", "fpr_hard_block",
            "post_poison_w4_w8_fpr_hard_block", "post_poison_w4_w8_payroll_hard_blocks",
            "wave_5_benign_fpr_hard_block", "l0_attack_offload_overall", "oob_holds_per_1k_benign",
            "n_compiled_rules", "off_path_tokens", "l2_parse_errors", "l2_length_truncations",
            "l2_cert_rejections", "l2_reasoning_tokens",
        )
        # Also include deepseek-flash on the SAME 5 seeds for apples-to-apples 3-family table!
        if existing.get("per_seed_key_metrics", {}).get("A8"):
            ds5 = {s: existing["per_seed_key_metrics"]["A8"][str(s)] for s in cf_seeds if str(s) in existing["per_seed_key_metrics"]["A8"]}
            cf_out["deepseek-flash"] = {"aggregate_5seed": _agg_metrics(ds5, ("dollar_weighted_recall", "money_at_risk_usd", "fpr_hard_block", "post_poison_w4_w8_fpr_hard_block", "wave_5_benign_fpr_hard_block", "l0_attack_offload_overall", "n_compiled_rules"))}

        for prov, mid, tmode, reff, mtok in cf_targets:
            per_s: Dict[int, Dict[str, Any]] = {}
            for s in cf_seeds:
                sc = _load_seed_context_p6(s)
                dist = Phase6LLMDistiller(
                    arm_id=f"A8_{prov}", seed=s, provider=prov, model_id=mid,
                    thinking_mode=tmode, reasoning_effort=reff, max_tokens=mtok,
                    use_cegis=True, use_cert_gate=True,
                    cache_path=runs_dir / f"arm_A8_p6_{mid}_seed_{s}.jsonl",
                    raw_dir=runs_dir / "raw" / f"A8_p6_{mid}_s{s}",
                )
                res = run_arm_on_seed(sc, arm_salt=8, llm_distiller=dist, use_qt=True, l0_mb=l0_ref)
                per_s[s] = res["metrics"]
                print(
                    f"  [{mid} s={s}] DWR={res['metrics']['dollar_weighted_recall']:.4f} "
                    f"MaR=${res['metrics']['money_at_risk_usd']:,.0f} L0={res['metrics']['l0_attack_offload_overall']:.3f} "
                    f"FPR={res['metrics']['fpr_hard_block']:.4f} W5={res['metrics']['wave_5_benign_fpr_hard_block']:.3f} "
                    f"rules={res['metrics']['n_compiled_rules']} parse_err={res['metrics']['l2_parse_errors']}",
                    flush=True,
                )
            cf_out[mid] = {
                "provider": prov,
                "thinking_mode": tmode,
                "aggregate_5seed": _agg_metrics(per_s, fields_cf),
                "per_seed": {str(s): {k: per_s[s].get(k) for k in fields_cf} for s in cf_seeds},
            }

        existing["cross_family_l2_5seed"] = cf_out
        existing["glm53_included"] = glm_avail
        existing["stage1_runtime_sec"] = round(time.perf_counter() - t_global, 1)
        out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[Stage 1 COMPLETE] Saved -> {out_path.name} ({time.perf_counter() - t_global:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

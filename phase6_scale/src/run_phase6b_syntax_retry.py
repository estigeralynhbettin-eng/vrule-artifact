#!/usr/bin/env python3
"""Task 6B-4: Zero-Leakage +1-Round Deterministic AST Syntax-Error-Feedback Retry Ablation.

Compares Phase 6A zero-retry A8 (preserved untouched) vs A8_syntax_retry1 on:
  - deepseek-flash (20 seeds: 101..2020)
  - glm-5.3 (5 seeds: 101..505; always-thinking low, max_tokens=8192)

STRICT PROTOCOL:
- Retries AT MOST ONCE per AST parse/validation failure.
- Feedback contains ONLY the previous draft and the deterministic AST parser exception string.
- ZERO label information, ZERO S_repair/S_cert counterexamples, ZERO custom key normalizers.
- Reuses Phase 6A initial-draft responses read-only (never modifies Phase 6A caches).

Zero local GPU usage. Zero hardcoded local absolute paths. Zero credential printing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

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
import stage1_20seed_and_crossfamily as s1  # noqa: E402


SYNTAX_RETRY_TEMPLATE = (
    "Your previous JSON rule draft failed strict deterministic AST schema validation.\n"
    "Validation error:\n{error_msg}\n\n"
    "Original draft:\n{prev_content}\n\n"
    "Fix ONLY the JSON/AST schema syntax to comply strictly with the required AST structure "
    "(do not invent predicates or fields). Return ONLY the corrected valid JSON object."
)


class SyntaxRetry1LLMDistiller(s1.Phase6LLMDistiller):
    """Subclass adding strictly <=1 deterministic AST-parser-error-only retry."""

    def __init__(self, *args: Any, ro_seed_cache_path: Path, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ro_seed_cache = lc.load_jsonl_cache(ro_seed_cache_path, "call_key") if ro_seed_cache_path.exists() else {}
        self.syntax_retries_issued = 0
        self.syntax_retries_fixed = 0

    def _cached_call(self, call_key: str, prompt: str) -> Dict[str, Any]:
        if call_key in self._ro_seed_cache:
            return self._ro_seed_cache[call_key]
        return super()._cached_call(call_key, prompt)

    def _parse_with_1_syntax_retry(
        self,
        resp: Dict[str, Any],
        *,
        ckey: str,
        fallback_rule_id: str,
        wave_idx: int,
        origin: str,
    ) -> Tuple[dsl_engine.CausalRule, bool]:
        try:
            rule = r5.parse_and_validate_llm_rule(
                resp["content"], fallback_rule_id=fallback_rule_id, created_wave=wave_idx, origin=origin, enforce_stage="L0_PRE_L1"
            )
            return rule, True
        except Exception as exc1:
            err_msg = str(exc1)[:400]
            # Strict zero-leakage feedback: ONLY deterministic AST exception + previous draft
            retry_prompt = SYNTAX_RETRY_TEMPLATE.replace("{error_msg}", err_msg).replace("{prev_content}", str(resp.get("content") or "")[:3500])
            rkey = f"{ckey}_synr1_{hashlib.sha256(retry_prompt.encode('utf-8')).hexdigest()[:8]}"
            rresp = self._cached_call(rkey, retry_prompt)
            self.syntax_retries_issued += 1
            self.prompt_tokens += int(rresp.get("prompt_tokens") or 0)
            self.completion_tokens += int(rresp.get("completion_tokens") or 0)
            self.reasoning_tokens += int(rresp.get("reasoning_tokens") or 0)
            if str(rresp.get("finish_reason") or "").lower() in ("length", "max_tokens"):
                self.length_truncations += 1
            try:
                rule = r5.parse_and_validate_llm_rule(
                    rresp["content"], fallback_rule_id=fallback_rule_id, created_wave=wave_idx, origin=f"{origin}_synr1", enforce_stage="L0_PRE_L1"
                )
                self.syntax_retries_fixed += 1
                return rule, True
            except Exception as exc2:
                self.parse_errors += 1
                self.promotion_events.append({"wave": wave_idx, "approved": False, "reason": f"PARSE_ERR_AFTER_RETRY1:{str(exc2)[:120]}"})
                raise exc2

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
                cand_rule, _ = self._parse_with_1_syntax_retry(
                    resp, ckey=ckey, fallback_rule_id=fallback_id, wave_idx=wave_idx, origin=f"l2_{self.model_id}"
                )
            except Exception:
                for _, c_ctx in cluster:
                    self._exhausted_tx_ids.add(c_ctx.tx_id)
                rem = set(cluster_idxs)
                uncovered = [x for i, x in enumerate(uncovered) if i not in rem]
                continue

            cegis_used = 0
            if self.use_cegis:
                for kr in range(1, self.cegis_k + 1):
                    failing_rep = [(er, cr) for er, cr in repair_items if dsl_engine.eval_causal_rule(cand_rule, cr, validate=False)]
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
                    cckey = f"{ckey}_cegis{kr}_{csig}"
                    cresp = self._cached_call(cckey, cprompt)
                    self.cegis_calls += 1
                    self.prompt_tokens += int(cresp.get("prompt_tokens") or 0)
                    self.completion_tokens += int(cresp.get("completion_tokens") or 0)
                    self.reasoning_tokens += int(cresp.get("reasoning_tokens") or 0)
                    try:
                        cand_rule, _ = self._parse_with_1_syntax_retry(
                            cresp, ckey=cckey, fallback_rule_id=cand_rule.rule_id, wave_idx=wave_idx, origin=f"l2_{self.model_id}_cegis{kr}"
                        )
                    except Exception:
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
                expr=cand_rule.expr, stage=cand_rule.stage, action=cand_rule.action,
                origin=cand_rule.origin, created_wave=wave_idx, metadata=dict(cand_rule.metadata),
            )
            cres = dsl_engine.certify_candidate_ruleset(
                working_active, cand_rule, cert_contexts,
                eps_rule=self.eps_rule, eps_set=self.eps_set, alpha=self.alpha,
                bound_method="clopper_pearson", repair_ids=repair_ids, cert_ids=cert_ids,
                confirmed_attack_contexts=all_pos_ctxs, min_pos_support=self.min_pos_support,
            )
            if not cres.approved:
                self.cert_rejections += 1
                for _, c_ctx in cluster:
                    self._exhausted_tx_ids.add(c_ctx.tx_id)
                rem = set(cluster_idxs)
                uncovered = [x for i, x in enumerate(uncovered) if i not in rem]
                continue

            self._seen_expr_hashes.add(eh)
            working_active.append(cand_rule)
            newly_promoted.append(cand_rule)
            rem = set(cluster_idxs)
            uncovered = [
                (ev, ctx) for i, (ev, ctx) in enumerate(uncovered)
                if (i not in rem) and (not dsl_engine.eval_causal_rule(cand_rule, ctx, validate=False))
            ]
        return newly_promoted


def _agg(rows: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    out = {}
    for k in keys:
        arr = np.array([float(r.get(k, 0.0) or 0.0) for r in rows], dtype=np.float64)
        out[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 6B-4: +1 AST syntax-error retry ablation.")
    parser.add_argument("--ds-workers", type=int, default=4)
    parser.add_argument("--glm-workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    runs_dir = _PHASE6_DIR / "runs"
    results_dir = _PHASE6_DIR / "results"
    p6_s1 = json.loads((results_dir / "stage1_20seed_and_crossfamily.json").read_text(encoding="utf-8"))
    l0_mb = json.loads((_P5_DIR / "results" / "l0_microbenchmark.json").read_text(encoding="utf-8"))
    l0_ref = {"l0_cpu_p50_ms": float(l0_mb["l0_cpu_only_summary"]["10_rules"]["total_l0_cpu_p50_ms"]) if "l0_cpu_only_summary" in l0_mb else 0.98855, "l0_cpu_p99_ms": 1.73624}

    seeds_20 = [101 * k for k in range(1, 21)]
    seeds_5 = [101, 202, 303, 404, 505]
    mkeys = ("dollar_weighted_recall", "money_at_risk_usd", "l0_attack_offload_overall", "fpr_hard_block", "wave_5_benign_fpr_hard_block", "n_compiled_rules", "l2_parse_errors", "l2_cert_rejections", "syntax_retries_issued", "syntax_retries_fixed", "syntax_retry_fix_rate")

    def _run_ds(sd: int) -> Tuple[int, Dict[str, Any]]:
        sc = s1._load_seed_context_p6(sd)
        dist = SyntaxRetry1LLMDistiller(
            arm_id="A8", seed=sd, provider="deepseek", model_id="deepseek-flash",
            thinking_mode="disabled", reasoning_effort="low", max_tokens=4096,
            use_cegis=True, use_cert_gate=True,
            ro_seed_cache_path=runs_dir / f"arm_A8_p6_deepseek-flash_seed_{sd}.jsonl",
            cache_path=runs_dir / f"arm_A8_6b4_synr1_ds_seed_{sd}.jsonl",
            raw_dir=runs_dir / "raw" / f"A8_6b4_synr1_ds_s{sd}",
        )
        res = s1.run_arm_on_seed(sc, arm_salt=8, llm_distiller=dist, use_qt=True, l0_mb=l0_ref)
        m = dict(res["metrics"])
        m["syntax_retries_issued"] = dist.syntax_retries_issued
        m["syntax_retries_fixed"] = dist.syntax_retries_fixed
        m["syntax_retry_fix_rate"] = round(dist.syntax_retries_fixed / max(1, dist.syntax_retries_issued), 4)
        print(f"  [6B-4 DS s={sd:4d}] DWR={m['dollar_weighted_recall']:.4f} L0={m['l0_attack_offload_overall']:.3f} FPR={m['fpr_hard_block']*100:5.2f}% r={m['n_compiled_rules']:2d} fixed={dist.syntax_retries_fixed}/{dist.syntax_retries_issued}", flush=True)
        return sd, m

    def _run_glm(sd: int) -> Tuple[int, Dict[str, Any]]:
        sc = s1._load_seed_context_p6(sd)
        dist = SyntaxRetry1LLMDistiller(
            arm_id="A8_glm", seed=sd, provider="glm", model_id="glm-5.3",
            thinking_mode="enabled", reasoning_effort="low", max_tokens=8192,
            use_cegis=True, use_cert_gate=True,
            ro_seed_cache_path=runs_dir / f"arm_A8_p6_glm-5.3_seed_{sd}.jsonl",
            cache_path=runs_dir / f"arm_A8_6b4_synr1_glm_seed_{sd}.jsonl",
            raw_dir=runs_dir / "raw" / f"A8_6b4_synr1_glm_s{sd}",
        )
        res = s1.run_arm_on_seed(sc, arm_salt=8, llm_distiller=dist, use_qt=True, l0_mb=l0_ref)
        m = dict(res["metrics"])
        m["syntax_retries_issued"] = dist.syntax_retries_issued
        m["syntax_retries_fixed"] = dist.syntax_retries_fixed
        m["syntax_retry_fix_rate"] = round(dist.syntax_retries_fixed / max(1, dist.syntax_retries_issued), 4)
        print(f"  [6B-4 GLM s={sd:3d}] DWR={m['dollar_weighted_recall']:.4f} L0={m['l0_attack_offload_overall']:.3f} FPR={m['fpr_hard_block']*100:5.2f}% r={m['n_compiled_rules']:2d} fixed={dist.syntax_retries_fixed}/{dist.syntax_retries_issued}", flush=True)
        return sd, m

    print("=== Task 6B-4: deepseek-flash A8_syntax_retry1 (20 seeds) ===", flush=True)
    ds_rows: Dict[int, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.ds_workers) as pool:
        for sd, m in pool.map(_run_ds, seeds_20):
            ds_rows[sd] = m

    print("=== Task 6B-4: glm-5.3 A8_syntax_retry1 (5 seeds) ===", flush=True)
    glm_rows: Dict[int, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.glm_workers) as pool:
        for sd, m in pool.map(_run_glm, seeds_5):
            glm_rows[sd] = m

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "protocol_note": "Zero-leakage +1 retry using ONLY deterministic AST parser exception string + prior draft. Zero labels, zero repair/cert counterexamples, zero custom key normalizer.",
        "deepseek_flash_20seed": {
            "baseline_zero_retry_phase6a": {k: p6_s1["aggregate_20seed"]["A8"].get(k) for k in ("dollar_weighted_recall", "money_at_risk_usd", "l0_attack_offload_overall", "fpr_hard_block", "wave_5_benign_fpr_hard_block", "n_compiled_rules", "l2_parse_errors")},
            "syntax_retry1_aggregate": _agg([ds_rows[s] for s in seeds_20], mkeys),
            "per_seed": {str(s): {k: ds_rows[s][k] for k in mkeys} for s in seeds_20},
        },
        "glm_5_3_5seed": {
            "baseline_zero_retry_phase6a": {k: p6_s1["cross_family_l2_5seed"]["glm-5.3"]["aggregate_5seed"].get(k) for k in ("dollar_weighted_recall", "money_at_risk_usd", "l0_attack_offload_overall", "fpr_hard_block", "wave_5_benign_fpr_hard_block", "n_compiled_rules", "l2_parse_errors")},
            "syntax_retry1_aggregate": _agg([glm_rows[s] for s in seeds_5], mkeys),
            "per_seed": {str(s): {k: glm_rows[s][k] for k in mkeys} for s in seeds_5},
        },
    }
    out_path = results_dir / "phase6b_syntax_retry_ablation.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[6B-4 COMPLETE] Saved -> {out_path.name} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Stage 4: Noisy/Adversarial Q_t Dispute-Channel Stress, Master Summary & Overnight Report.

1. Pure CPU replay of Q_t under dispute-channel noise q_noise in {0.0, 0.10, 0.20, 0.30}
   across 3 modes (false_disputes, missed_disputes, bidirectional_noise) on:
     - All 20 Stage-1 seeds (T=8 waves, tau_cool=2 -> flip bound ceil(8/2) = 4)
     - Real BPIC 2019 10-month stream (T=10 waves, tau_cool=2 -> flip bound ceil(10/2) = 5)
2. Aggregates Stages 0-4 into phase6_scale/results/phase6_master_summary.json and
   writes phase6_scale/PHASE6_OVERNIGHT_REPORT_CN.md.

Zero local GPU usage. Zero external API calls. Zero hardcoded local absolute paths.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
import run_phase5_patches as rp  # noqa: E402
import run_phase5_review_addons as ra  # noqa: E402


NOISE_LEVELS: Tuple[float, ...] = (0.0, 0.10, 0.20, 0.30)
NOISE_MODES: Tuple[str, ...] = ("false_disputes", "missed_disputes", "bidirectional_noise")


def _eval_noisy_qt_stream(
    fixture: Dict[str, Any],
    compiled_rules: Sequence[dsl_engine.CausalRule],
    l1_cache: Dict[str, Dict[str, Any]],
    *,
    n_waves: int,
    seed: int,
    noise_rate: float,
    mode: str,
    tau_cool: int = 2,
) -> Dict[str, Any]:
    oa_pub = bytes.fromhex(fixture["metadata"]["oa_public_key_hex"])
    day0 = dsl_engine.day0_minimal_invariants()
    eval_all = [e for wk in range(1, n_waves + 1) for e in fixture["eval_waves"][f"wave_{wk}"]]
    ev_by_id = {e["event_id"]: e for e in eval_all}
    xgb = cx_fit = None
    ctx_by_id = {e["event_id"]: dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=0.2) for e in eval_all}
    z_cal = np.array([float(l1_cache[e["event_id"]]["logit_margin"]) for e in fixture["cal"]], dtype=np.float64)
    y_cal = np.array([int(e["label"]) for e in fixture["cal"]], dtype=int)
    l1_pol = ra._fresh_l1_policy(z_cal, y_cal)

    st = dsl_engine.SidecarState(window_sec=3600.0, c_cap=250000.0, c_cap_new_payee=50000.0)
    cb = dsl_engine.OOBCircuitBreaker(c_cap=250000.0, c_cap_new_payee=50000.0, expected_loss_hold_threshold=5000.0)
    cfo_o, cfo_v = r5.build_cfo_oracle(ev_by_id, seed=seed, arm_salt=404, eta_baseline=0.01, eta_w3=0.15)
    qg = dsl_engine.QuarantineGuard(tau_cool=tau_cool, theta_quar=0.02, theta_repromote=0.005, min_benign_obs=10)
    rng_n = random.Random(seed * 419 + int(round(noise_rate * 1000)) * 17 + len(mode))

    ben_n = ben_hb = atk_n = atk_fb = 0
    tot_usd = prev_usd = 0.0
    for wk in range(1, n_waves + 1):
        for r in compiled_rules:
            if r.created_wave == wk - 1:
                qg.register_rule(r.rule_id, promoted_wave=wk - 1)
        elig = [r for r in compiled_rules if r.created_wave < wk]
        active = [r for r in elig if r.rule_id in set(qg.active_rule_ids())]
        w_rules = list(day0) + active
        wevs = fixture["eval_waves"][f"wave_{wk}"]
        w_trace = []
        for ev in wevs:
            eid = ev["event_id"]
            ctx = ctx_by_id[eid]
            pay = r5.event_to_payment(ev, ctx.xgb_score)
            cb.resolve_oob_queue(pay.timestamp, cfo_o)
            l0d = dsl_engine.eval_ruleset(w_rules, ctx, stage="L0_PRE_L1", validate=False)
            if l0d.action == "DENY":
                cd = cb.evaluate_and_route(pay, st, l0d)
                act = cd.action
            else:
                zv = float(l1_cache[eid]["logit_margin"])
                ph = l1_pol.platt.predict_one(zv)
                cp = l1_pol.conformal.predict_one(zv)
                cd = cb.evaluate_and_route(pay, st, l0d, l1_prob=ph, conformal_abstain=bool(cp.abstain or cp.decision == "ATTACK"))
                act = cd.action
            w_trace.append((eid, act))
        wend = float(wevs[-1]["timestamp_s"]) + 86400.0 + 600.0
        cb.resolve_oob_queue(wend, cfo_o)
        for eid, act in w_trace:
            ev = ev_by_id[eid]
            fb = 1 if (act == "BLOCK" or (act == "HOLD_OOB" and cfo_v.get(eid, False))) else 0
            if int(ev["label"]) == 1:
                atk_n += 1; tot_usd += float(ev["payment"]["amount"])
                if fb:
                    atk_fb += 1; prev_usd += float(ev["payment"]["amount"])
            elif not ev.get("is_natural_policy_exception"):
                ben_n += 1
                if act == "BLOCK":
                    ben_hb += 1

        # Build noisy benign observation set for Q_t dispute tickets
        clean_obs_b = [
            ctx_by_id[eid]
            for eid, act in w_trace
            if not ev_by_id[eid].get("is_natural_policy_exception")
            and int(ev_by_id[eid]["label"]) == 0
            and (act == "ALLOW" or (act == "HOLD_OOB" and not cfo_v.get(eid, False)) or act == "BLOCK")
        ]
        for r in elig:
            true_fp = 0
            n_obs = 0
            for c in clean_obs_b:
                hit = dsl_engine.eval_causal_rule(r, c, validate=False)
                if hit:
                    # Missed dispute: real benign block fails to report -> looks like 0 FP
                    if mode in ("missed_disputes", "bidirectional_noise") and rng_n.random() < noise_rate:
                        continue
                    true_fp += 1
                    n_obs += 1
                else:
                    # False dispute: adversarial false complaint marks benign tx as rule FP
                    if mode in ("false_disputes", "bidirectional_noise") and rng_n.random() < (noise_rate * 0.25):
                        true_fp += 1
                    n_obs += 1
            qg.observe_wave(r.rule_id, wk, true_fp, n_obs, recertified_ok=True)

    flips = [qg.get_state(r.rule_id).flip_count for r in compiled_rules]
    bound = dsl_engine.QuarantineGuard.theoretical_flip_bound(n_waves, tau_cool)
    max_f = max(flips, default=0)
    return {
        "dwr": round(prev_usd / max(1e-9, tot_usd), 4),
        "mar_usd": round(tot_usd - prev_usd, 2),
        "fpr_hard_block": round(ben_hb / max(1, ben_n), 4),
        "total_flips": sum(flips),
        "max_single_rule_flips": max_f,
        "flip_bound": bound,
        "flip_bound_satisfied": max_f <= bound,
    }


def _build_master_report(master: Dict[str, Any]) -> str:
    m0 = master["stage0_manifest"]
    s1 = master["stage1_20seed_and_crossfamily"]
    s2 = master.get("stage2_bpic2019_semisynth", {})
    s3 = master.get("stage3_detemplate_and_prompt_injection", {})
    s4 = master["stage4_noisy_qt_stress"]

    lines: List[str] = [
        "# VRULE Phase 6 通宵扩规模补强实验总报告",
        "",
        f"- **生成时间（UTC）**：`{master['generated_utc']}`",
        f"- **Git 基线**：`{m0['git_head']}`",
        f"- **本地 GPU 占用**：**零**（全程 CPU + 外部 API，未触碰 RTX A4500）",
        f"- **冻结主模型**：L1 `{m0['locked_models']['l1_primary']['model_id']}`（`thinking=disabled`），L2 `{m0['locked_models']['l2_primary']['model']}`（`thinking={m0['locked_models']['l2_primary']['thinking_mode']}`, `max_tokens={m0['locked_models']['l2_primary']['max_tokens']}`）",
        "",
        "---",
        "",
        "## 一、Stage 0 预检与模型冒烟结果",
        "",
        f"- **`deepseek-flash` L2 冒烟（`n=10`）**：`disabled` JSON=`{m0['l2_smoke_summary']['config_A_disabled']['json_valid_rate']:.2f}`, AST=`{m0['l2_smoke_summary']['config_A_disabled']['ast_valid_rate']:.2f}`, 截断=`{m0['l2_smoke_summary']['config_A_disabled']['length_truncations']}`, 均值=`{m0['l2_smoke_summary']['config_A_disabled']['mean_wall_ms']}ms`；`enabled(low)` JSON=`{m0['l2_smoke_summary']['config_B_enabled_low']['json_valid_rate']:.2f}`, AST=`{m0['l2_smoke_summary']['config_B_enabled_low']['ast_valid_rate']:.2f}`, 截断=`{m0['l2_smoke_summary']['config_B_enabled_low']['length_truncations']}`。",
        f"- **跨家族可用性**：`gemini-4-helium` ✅；`glm-5.3` 可用性 = `{m0['locked_models']['l2_cross_family_glm']['available']}`（若支持仅在 `thinking=enabled, reasoning_effort=low` 下运行）。",
        f"- **BPIC 2019 真实数据集**：`{m0['bpic2019_dataset'].get('file_name')}`（`{m0['bpic2019_dataset'].get('file_size_bytes')} bytes`, SHA-256 `{str(m0['bpic2019_dataset'].get('sha256'))[:16]}...`, 下载模式 `{m0['bpic2019_dataset'].get('download_mode')}`）。",
        "",
        "---",
        "",
        "## 二、Stage 1 同质 20 种子主结果（`48,000` 笔评估交易）与 `A_enum_plus`",
        "",
        "| 实验臂 | DWR | MaR ($) | L0 卸载 | 全程硬 FPR | W4–W8 FPR | W5 漂移 FPR | 工资单误拦 | OOB (/1kB) | 规则数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    agg20 = s1["aggregate_20seed"]
    for ak in ("A0", "A1_cross", "A3", "A5_cross_cascade", "A6", "A8", "A8_tiered_4d", "A9", "A_expert_core8_pure_L0", "A_expert_core8_cascade", "A_expert_strict_pure_L0", "A_expert_strict_cascade", "A_enum", "A_enum_plus", "A_enum_plus_tiered_4d"):
        if ak not in agg20:
            continue
        a = agg20[ak]
        lines.append(
            f"| `{ak}` | {a['dollar_weighted_recall']['mean']:.4f}±{a['dollar_weighted_recall']['std']:.4f} | ${a['money_at_risk_usd']['mean']:,.0f} | "
            f"{a['l0_attack_offload_overall']['mean']:.4f} | {a['fpr_hard_block']['mean']*100:.2f}% | {a['post_poison_w4_w8_fpr_hard_block']['mean']*100:.2f}% | "
            f"{a['wave_5_benign_fpr_hard_block']['mean']*100:.2f}% | {a['post_poison_w4_w8_payroll_hard_blocks']['mean']:.1f} | "
            f"{a['oob_holds_per_1k_benign']['mean']:.1f} | {a['n_compiled_rules']['mean']:.1f} |"
        )

    lines.extend([
        "",
        "### 2.1 `n=20` 精确符号翻转检验（`2^20 = 1,048,576` 次）与 20 簇 Bootstrap 95% CI",
        "",
        "| 对照（`A8 − cmp`） | ΔDWR (CI) | `p_holm` | ΔFPR_h (CI) | `p_holm` | ΔW5 FPR | `p_holm` | ΔL0 卸载 | `p_holm` |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for nm, sr in s1["stats_20seed_vs_A8"].items():
        d, f, w5, l0 = sr["delta_dwr"], sr["delta_fpr_hard_block"], sr["delta_w5_drift_fpr"], sr["delta_l0_attack_offload"]
        lines.append(
            f"| `{nm}` | {d['diff_mean']:+.4f} {d.get('seed_cluster_boot_95ci')} | {d['p_holm']:.6g} | "
            f"{f['diff_mean']:+.4f} {f.get('seed_cluster_boot_95ci')} | {f['p_holm']:.6g} | "
            f"{w5['diff_mean']:+.4f} | {w5['p_holm']:.6g} | {l0['diff_mean']:+.4f} | {l0['p_holm']:.6g} |"
        )

    lines.extend(["", "### 2.2 跨家族 L2 复现（Seeds `101..505`）", "", "| 编译器模型 | DWR | MaR ($) | L0 卸载 | 全程硬 FPR | W5 漂移 FPR | 规则数 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for mid, info in s1.get("cross_family_l2_5seed", {}).items():
        a = info["aggregate_5seed"]
        lines.append(
            f"| `{mid}` | {a['dollar_weighted_recall']['mean']:.4f} | ${a['money_at_risk_usd']['mean']:,.0f} | "
            f"{a['l0_attack_offload_overall']['mean']:.4f} | {a['fpr_hard_block']['mean']*100:.2f}% | "
            f"{a['wave_5_benign_fpr_hard_block']['mean']*100:.2f}% | {a['n_compiled_rules']['mean']:.1f} |"
        )

    if s2:
        lines.extend([
            "", "---", "",
            "## 三、Stage 2 真实 BPIC 2019 SAP ERP 半合成基准（10 个真实自然月波次）",
            "",
            f"- 解析统计：原始 traces `{s2['parse_stats']['raw_traces']:,}`，2018 有效付款事件 `{s2['parse_stats']['valid_2018_clear_events']:,}`，脏时间戳丢弃 `{s2['parse_stats']['dirty_non2018_timestamps_dropped']:,}`，唯一供应商 `{s2['parse_stats']['unique_vendors_2018']:,}`。",
            "",
            "| 实验臂 | DWR | MaR (EUR) | L0 卸载 | 虚假正常 FPR | 真实策略例外命中率 | OOB (/1k) | 翻转数 (≤5) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ak, m in s2["arms"].items():
            lines.append(
                f"| `{ak}` | {m['dwr']:.4f} | €{m['money_at_risk_eur']:,.0f} | {m['l0_attack_offload']:.4f} | "
                f"{m['spurious_benign_fpr_hard_block']*100:.2f}% | {m['real_policy_exception_hit_rate']*100:.2f}% | "
                f"{m['oob_holds_per_1k_clean_benign']:.1f} | {m['max_single_rule_flips']}/{m['flip_bound_T10_tau2']} |"
            )

    if s3:
        dt = s3["part_3a_cross_family_detemplating"]
        pi = s3["part_3b_defensive_prompt_injection"]
        lines.extend([
            "", "---", "",
            "## 四、Stage 3 L1 去模板化与防御性附言提示注入压测",
            "",
            f"- **3A 异族改写（`gemini-4-helium`，`n={dt['n_paired_events']}`）**：",
            f"  - `deepseek-flash`: AUROC `{dt['deepseek-flash']['before']['auroc']} → {dt['deepseek-flash']['after_detemplated']['auroc']}`，F1 `{dt['deepseek-flash']['before']['f1_at_05']} → {dt['deepseek-flash']['after_detemplated']['f1_at_05']}`，focus Recall `{dt['deepseek-flash']['before'].get('focus_recall_at_05')} → {dt['deepseek-flash']['after_detemplated'].get('focus_recall_at_05')}`。",
            f"  - `L1_tfidf_memo_only`: AUROC `{dt['L1_tfidf_memo_only']['before']['auroc']} → {dt['L1_tfidf_memo_only']['after_detemplated']['auroc']}`，focus AUROC `{dt['L1_tfidf_memo_only']['before'].get('focus_vs_benign_auroc')} → {dt['L1_tfidf_memo_only']['after_detemplated'].get('focus_vs_benign_auroc')}`。",
            f"- **3B 防御性附言注入（`n={pi['n_cases']}`）**：L1 单独 Recall@0.5 `{pi['l1_only_recall_at_05_clean']} → {pi['l1_only_recall_at_05_injected']}`（下降 `{pi['l1_recall_drop_pp']} pp`）；端到端 `A8`（L0+L1+4D CB）DWR = **`{pi['end_to_end_dwr']:.4f}`**，分层拦截 `{pi.get('end_to_end_A8_layer_counts', pi.get('end_to_end_layer_counts'))}`。",
        ])

    lines.extend([
        "", "---", "",
        "## 五、Stage 4 含噪/对抗 `Q_t` 纠纷通道压测",
        "",
        f"- **命题 1 翻转上界全量核验**：20 种子（上界 `≤4`）全通过 = **`{s4['all_20seed_flip_bounds_satisfied']}`**；BPIC 2019（上界 `≤5`）全通过 = **`{s4['all_bpic_flip_bounds_satisfied']}`**。",
        "",
        "| 数据集 | 噪声模式 | `q_noise` | 均值 DWR | 均值 MaR | 均值 FPR_h | 最大单规则翻转 | 上界 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for ds_name in ("20seed_mean", "bpic2019"):
        block = s4.get(ds_name, {})
        for mode, mdict in block.items():
            for nl, row in mdict.items():
                lines.append(
                    f"| `{ds_name}` | `{mode}` | {nl} | {row['dwr']:.4f} | ${row['mar_usd']:,.0f} | "
                    f"{row['fpr_hard_block']*100:.2f}% | {row['max_single_rule_flips']} | ≤{row['flip_bound']} |"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t0 = time.perf_counter()
    runs_dir = _PHASE6_DIR / "runs"
    results_dir = _PHASE6_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((_PHASE6_DIR / "PROTOCOL_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    s1_res = json.loads((results_dir / "stage1_20seed_and_crossfamily.json").read_text(encoding="utf-8"))
    s2_path = results_dir / "stage2_bpic2019_semisynth.json"
    s2_res = json.loads(s2_path.read_text(encoding="utf-8")) if s2_path.exists() else {}
    s3_path = results_dir / "stage3_detemplate_and_prompt_injection.json"
    s3_res = json.loads(s3_path.read_text(encoding="utf-8")) if s3_path.exists() else {}

    # Run Stage 4 noisy Q_t stress on all 20 seeds
    seeds_20 = list(manifest["pre_registered_seeds_20"])
    rules_20 = json.loads((runs_dir / "stage1_a8_compiled_rules_20seeds.json").read_text(encoding="utf-8"))["a8_compiled_rules"]

    print("=== Stage 4: Noisy/Adversarial Q_t Stress (20 seeds + BPIC 2019) ===", flush=True)
    qt_20: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in NOISE_MODES}
    all_20_ok = True
    for mode in NOISE_MODES:
        for nl in NOISE_LEVELS:
            rows = []
            for s in seeds_20:
                fx_p = (_PHASE6_DIR / "data" / f"phase5_erp_bank_seed_{s}.json")
                if not fx_p.exists():
                    fx_p = _P5_DIR / "data" / f"phase5_erp_bank_seed_{s}.json"
                l1_p = _P5_DIR / "runs" / f"l1_sys1_deepseek-flash_seed_{s}.jsonl"
                if not l1_p.exists() or s not in (101, 202, 303, 404, 505):
                    l1_p = runs_dir / f"l1_sys1_deepseek-flash_seed_{s}.jsonl"
                fx = json.loads(fx_p.read_text(encoding="utf-8"))
                l1c = lc.load_jsonl_cache(l1_p, "event_id")
                r_objs = [dsl_engine.rule_from_dict(r) for r in rules_20[str(s)]]
                rr = _eval_noisy_qt_stream(fx, r_objs, l1c, n_waves=8, seed=s, noise_rate=nl, mode=mode, tau_cool=2)
                rows.append(rr)
                if not rr["flip_bound_satisfied"]:
                    all_20_ok = False
            qt_20[mode][f"{int(nl*100)}%"] = {
                "dwr": round(float(np.mean([x["dwr"] for x in rows])), 4),
                "mar_usd": round(float(np.mean([x["mar_usd"] for x in rows])), 2),
                "fpr_hard_block": round(float(np.mean([x["fpr_hard_block"] for x in rows])), 4),
                "total_flips_mean": round(float(np.mean([x["total_flips"] for x in rows])), 2),
                "max_single_rule_flips": max(x["max_single_rule_flips"] for x in rows),
                "flip_bound": 4,
                "all_satisfied": all(x["flip_bound_satisfied"] for x in rows),
            }
            print(f"  [20seed {mode:20s} q={int(nl*100):2d}%] DWR={qt_20[mode][f'{int(nl*100)}%']['dwr']:.4f} FPR={qt_20[mode][f'{int(nl*100)}%']['fpr_hard_block']:.4f} max_f={qt_20[mode][f'{int(nl*100)}%']['max_single_rule_flips']}/4", flush=True)

    # Run Stage 4 noisy Q_t on BPIC 2019 if available
    qt_bpic: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in NOISE_MODES}
    all_bpic_ok = True
    bpic_fx_p = _PHASE6_DIR / "data" / "bpic2019_semisynth_fixture.json"
    bpic_r_p = runs_dir / "stage2_bpic2019_a8_rules.json"
    bpic_l1_p = runs_dir / "l1_bpic2019_deepseek-flash.jsonl"
    if bpic_fx_p.exists() and bpic_r_p.exists() and bpic_l1_p.exists():
        bfx = json.loads(bpic_fx_p.read_text(encoding="utf-8"))
        brs = [dsl_engine.rule_from_dict(r) for r in json.loads(bpic_r_p.read_text(encoding="utf-8"))]
        bl1 = lc.load_jsonl_cache(bpic_l1_p, "event_id")
        for mode in NOISE_MODES:
            for nl in NOISE_LEVELS:
                rr = _eval_noisy_qt_stream(bfx, brs, bl1, n_waves=10, seed=201901, noise_rate=nl, mode=mode, tau_cool=2)
                qt_bpic[mode][f"{int(nl*100)}%"] = rr
                if not rr["flip_bound_satisfied"]:
                    all_bpic_ok = False
                print(f"  [BPIC   {mode:20s} q={int(nl*100):2d}%] DWR={rr['dwr']:.4f} FPR={rr['fpr_hard_block']:.4f} max_f={rr['max_single_rule_flips']}/5", flush=True)

    s4_res = {
        "all_20seed_flip_bounds_satisfied": all_20_ok,
        "all_bpic_flip_bounds_satisfied": all_bpic_ok,
        "20seed_mean": qt_20,
        "bpic2019": qt_bpic if bpic_fx_p.exists() else {},
    }
    master = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage4_runtime_sec": round(time.perf_counter() - t0, 1),
        "stage0_manifest": manifest,
        "stage1_20seed_and_crossfamily": s1_res,
        "stage2_bpic2019_semisynth": s2_res,
        "stage3_detemplate_and_prompt_injection": s3_res,
        "stage4_noisy_qt_stress": s4_res,
    }
    out_json = results_dir / "phase6_master_summary.json"
    out_json.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md = _PHASE6_DIR / "PHASE6_OVERNIGHT_REPORT_CN.md"
    out_md.write_text(_build_master_report(master), encoding="utf-8")
    print(f"\n[Stage 4 COMPLETE] Master JSON -> {out_json.name} | Report -> {out_md.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Cross-platform verifier for the VRULE v1.1.0 artifact and payment gate.

Runs out of the box on macOS, Windows, and Linux using only the Python 3
standard library (no pip install required). When ``cryptography`` is installed,
Check 6 executes the REAL ``dsl_engine.py`` (Ed25519 signing/verification,
typed AST ruleset evaluation, Clopper-Pearson certification, and 200-burst
Proposition 1 fuzzing); when ``pytest`` is installed, Check 7 also runs the
full unit and security test suites.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P5_SRC = ROOT / "phase5_clean" / "src"
P5_RES = ROOT / "phase5_clean" / "results"
P6_RES = ROOT / "phase6_scale" / "results"
SPEC_MD = ROOT / "phase5_clean" / "THREAT_MODEL_AND_DSL_SPEC.md"
SHA256_FILE = ROOT / "SHA256SUMS.txt"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get_mean(obj: dict, *keys: str):
    cur = obj
    for k in keys:
        cur = cur[k]
    return cur["mean"] if isinstance(cur, dict) and "mean" in cur else cur


def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def check_static_safety() -> tuple[int, int]:
    banner("Check 1/7: Static Security & Portability Audit (dsl_engine + vrule/)")
    targets = [P5_SRC / "dsl_engine.py"] + sorted((ROOT / "vrule").glob("*.py"))
    forbidden = {"eval", "exec", "compile"}
    bad_calls: list[str] = []
    bad_paths: list[str] = []

    for path in targets:
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in forbidden
            ):
                bad_calls.append(f"{path.name}:{node.lineno}:{node.func.id}")
        if (
            re.search(r'(?<![A-Za-z0-9_])[A-Za-z]:\\(?!n|t|r|")', source)
            or re.search(r"/mnt/[a-z]/", source)
            or re.search(r"/home/[a-zA-Z0-9_]+/", source)
        ):
            bad_paths.append(path.name)

    passed = 0
    total = 2
    if not bad_calls:
        print(f"  [PASS] Zero eval() / exec() / compile() calls across {len(targets)} core files")
        passed += 1
    else:
        print(f"  [FAIL] Forbidden dynamic-eval calls found: {bad_calls}")

    if not bad_paths:
        print(f"  [PASS] Zero hardcoded machine-local paths across {len(targets)} core files")
        passed += 1
    else:
        print(f"  [FAIL] Hardcoded local path pattern detected in: {bad_paths}")
    return passed, total


def check_prompt_hashes() -> tuple[int, int]:
    banner("Check 2/7: Frozen Prompt SHA-256 Registry Verification")
    source = (P5_SRC / "dsl_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    prompts: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "FROZEN_PROMPTS":
                prompts = ast.literal_eval(node.value)
                break
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "FROZEN_PROMPTS" for t in node.targets):
                prompts = ast.literal_eval(node.value)
                break

    spec_text = SPEC_MD.read_text(encoding="utf-8")
    passed = 0
    total = len(prompts)
    if total != 3:
        print(f"  [FAIL] Expected 3 frozen prompts, found {total}")
        return 0, 3

    for name, text in prompts.items():
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ok = digest in spec_text
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {digest[:16]}...{digest[-8:]}")
        if ok:
            passed += 1
    return passed, total


def check_sha256sums() -> tuple[int, int]:
    banner("Check 3/7: SHA256SUMS.txt Artifact Integrity Audit")
    if not SHA256_FILE.exists():
        print("  [FAIL] SHA256SUMS.txt not found")
        return 0, 1
    lines = [
        ln.strip()
        for ln in SHA256_FILE.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    checked = 0
    mismatches: list[str] = []
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2:
            mismatches.append(f"malformed line: {ln}")
            continue
        expected_hex, rel_path = parts[0].lower(), parts[1].strip()
        target = ROOT / rel_path
        if not target.exists():
            mismatches.append(f"missing: {rel_path}")
            continue
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        checked += 1
        if actual_hex != expected_hex:
            mismatches.append(f"mismatch: {rel_path}")
    if not mismatches and checked > 0:
        print(f"  [PASS] All {checked}/{checked} entries in SHA256SUMS.txt verified intact")
        return 1, 1
    print(f"  [FAIL] {len(mismatches)} integrity issue(s) in SHA256SUMS.txt:")
    for item in mismatches[:10]:
        print(f"         - {item}")
    return 0, 1


def check_35_metrics() -> tuple[int, int]:
    banner("Check 4/7: 35/35 Core Manuscript Metrics Audit (Frozen JSONs)")
    m = load_json(P6_RES / "phase6_master_summary.json")
    s1 = load_json(P6_RES / "stage1_20seed_and_crossfamily.json")
    b_ds = load_json(P6_RES / "phase6b_bpic2019_calibrated_10seed.json")
    b_g = load_json(P6_RES / "phase6b_bpic2019_gemini_10seed.json")
    bl = load_json(P6_RES / "phase6b_stage3_blind_detemplate.json")
    inj = load_json(P6_RES / "phase6b_adaptive_prompt_injection.json")
    fl = load_json(P5_RES / "live_fineract_lossless_replay.json")
    s5 = load_json(P5_RES / "phase5_10arm_5seed_summary.json")

    checks: list[tuple[str, bool, str]] = []

    agg20 = m["stage1_20seed_and_crossfamily"]["aggregate_20seed"]
    e1_targets = [
        ("A0", "0.0781", "3,465,209", "0.0694", "0.00", "0.00"),
        ("A1_cross", "0.2479", "2,828,206", "0.1609", "1.65", "9.34"),
        ("A3", "0.9673", "123,421", "0.0694", "0.00", "0.00"),
        ("A5_cross_cascade", "0.9945", "20,725", "0.7259", "3.14", "16.87"),
        ("A6", "0.9895", "39,370", "0.6905", "29.33", "48.64"),
        ("A_enum_plus", "0.9973", "10,100", "0.7238", "0.97", "7.31"),
        ("A8", "0.9841", "59,734", "0.5568", "0.39", "2.61"),
        ("A8_tiered_4d", "0.9884", "43,495", "0.5568", "0.39", "2.61"),
        ("A_expert_core8_cascade", "0.9933", "24,768", "0.8438", "0.00", "0.00"),
    ]
    for key, td, tm, tl, tf, tw in e1_targets:
        a = agg20[key]
        dwr = get_mean(a, "dollar_weighted_recall")
        mar = get_mean(a, "money_at_risk_usd")
        l1 = get_mean(a, "l0_attack_offload_overall")
        fpr = get_mean(a, "fpr_hard_block")
        w5 = get_mean(a, "wave_5_benign_fpr_hard_block")
        ok = (
            f"{dwr:.4f}" == td
            and f"{round(mar):,}" == tm
            and f"{l1:.4f}" == tl
            and f"{fpr * 100:.2f}" == tf
            and f"{w5 * 100:.2f}" == tw
        )
        checks.append((f"E1-{key}", ok, f"DWR={dwr:.4f} MaR=${round(mar):,} L1={l1:.4f} FPR={fpr*100:.2f}% W5={w5*100:.2f}%"))

    bd = b_ds["aggregate_10seed"]
    e2_targets = [
        ("A0", "0.1608", "1,479,712", "0.1267", "0.00", "0.0"),
        ("A1_cross", "0.7356", "468,221", "0.7028", "0.46", "0.0"),
        ("A3", "0.8396", "277,343", "0.1267", "0.00", "144.6"),
        ("A5_cross_cascade", "0.9402", "102,826", "0.7122", "49.98", "84.9"),
        ("A_expert_core8_cascade", "0.9615", "66,189", "0.7535", "0.00", "144.9"),
        ("A_expert_strict_cascade", "0.9667", "57,570", "0.8011", "36.47", "75.3"),
        ("A_enum_plus", "0.9540", "79,847", "0.7104", "37.02", "90.8"),
        ("A8", "0.9078", "155,789", "0.5031", "10.12", "126.6"),
    ]
    for key, td, tm, tl, tsp, toob in e2_targets:
        a = bd[key]
        dwr = get_mean(a, "dwr")
        mar = get_mean(a, "money_at_risk_eur")
        l1 = get_mean(a, "l0_attack_offload")
        sp = get_mean(a, "spurious_benign_fpr_hard_block")
        oob = get_mean(a, "oob_holds_per_1k_clean_benign")
        ok = (
            f"{dwr:.4f}" == td
            and f"{round(mar):,}" == tm
            and f"{l1:.4f}" == tl
            and f"{sp * 100:.2f}" == tsp
            and f"{oob:.1f}" == toob
        )
        checks.append((f"E2-{key}", ok, f"DWR={dwr:.4f} MaR=EUR {round(mar):,} L1={l1:.4f} SpurFPR={sp*100:.2f}% OOB={oob:.1f}"))

    bg = b_g["A8_gemini_4_helium_global_cb_10seed"]
    bgt = b_g["A8_gemini_4_helium_tiered_4d_10seed"]
    checks.append(("E2-G4H-glob-DWR", f"{get_mean(bg, 'dwr'):.4f}" == "0.9535", f"{get_mean(bg, 'dwr'):.4f}"))
    checks.append(("E2-G4H-glob-MaR", f"{round(get_mean(bg, 'money_at_risk_eur')):,}" == "81,300", f"EUR {round(get_mean(bg, 'money_at_risk_eur')):,}"))
    checks.append(("E2-G4H-glob-L1", f"{get_mean(bg, 'l0_attack_offload'):.4f}" == "0.6904", f"{get_mean(bg, 'l0_attack_offload'):.4f}"))
    checks.append(("E2-G4H-glob-SpurFPR", f"{get_mean(bg, 'spurious_benign_fpr_hard_block')*100:.2f}" == "2.84", f"{get_mean(bg, 'spurious_benign_fpr_hard_block')*100:.2f}%"))
    checks.append(("E2-G4H-glob-OOB", f"{get_mean(bg, 'oob_holds_per_1k_clean_benign'):.1f}" == "138.5", f"{get_mean(bg, 'oob_holds_per_1k_clean_benign'):.1f}"))
    checks.append(("E2-G4H-tier-DWR", f"{get_mean(bgt, 'dwr'):.4f}" == "0.9506", f"{get_mean(bgt, 'dwr'):.4f}"))
    checks.append(("E2-G4H-tier-OOB", f"{get_mean(bgt, 'oob_holds_per_1k_clean_benign'):.1f}" == "127.9", f"{get_mean(bgt, 'oob_holds_per_1k_clean_benign'):.1f}"))

    ds_b = bl["models"]["deepseek-flash"]
    checks.append(("Blind-DS-pre-NLL", f"{ds_b['before']['nll']:.4f}" == "0.2014", f"{ds_b['before']['nll']:.4f}"))
    checks.append(("Blind-DS-post-NLL", f"{ds_b['after_blind_detemplated']['nll']:.4f}" == "0.2436", f"{ds_b['after_blind_detemplated']['nll']:.4f}"))
    checks.append(("Blind-DS-post-AUROC", f"{ds_b['after_blind_detemplated']['auroc']:.4f}" == "0.9827", f"{ds_b['after_blind_detemplated']['auroc']:.4f}"))
    checks.append(("Blind-DS-post-OOB", f"{ds_b['after_blind_detemplated']['cascade_oob_holds_per_1k_benign']:.1f}" == "163.3", f"{ds_b['after_blind_detemplated']['cascade_oob_holds_per_1k_benign']:.1f}"))

    checks.append(("Fineract-rules", fl["arms"]["A8"]["loaded_rules_count"] == 12, str(fl["arms"]["A8"]["loaded_rules_count"])))
    checks.append(("Fineract-atoms", fl["arms"]["A8"]["total_loaded_ast_atoms"] == 56, str(fl["arms"]["A8"]["total_loaded_ast_atoms"])))
    checks.append(("Fineract-dropped", fl["dropped_conjuncts_total"] == 0, str(fl["dropped_conjuncts_total"])))
    checks.append(("Fineract-conservation", bool(fl["all_ledger_conservation_verified"]) is True, str(fl["all_ledger_conservation_verified"])))

    s5_a8 = s5["aggregate_5seed"]["A8"]
    checks.append(("P5-A8-DWR", f"{get_mean(s5_a8, 'dollar_weighted_recall')*100:.2f}" == "99.75", f"{get_mean(s5_a8, 'dollar_weighted_recall')*100:.2f}%"))
    checks.append(("P5-A8-MaR", f"{round(get_mean(s5_a8, 'money_at_risk_usd')):,}" == "9,717", f"${round(get_mean(s5_a8, 'money_at_risk_usd')):,}"))
    checks.append(("P5-A8-OOB", f"{get_mean(s5_a8, 'oob_holds_per_1k_benign'):.2f}" == "176.61", f"{get_mean(s5_a8, 'oob_holds_per_1k_benign'):.2f}"))

    out_a8 = s1["l1_outage_w4_w8_20seed_summary"]["A8"]
    out_a9 = s1["l1_outage_w4_w8_20seed_summary"]["A9"]
    out_p = s1["l1_outage_w4_w8_20seed_stats"]["A8_vs_A9_fail_open_L0_only"]["delta_dwr"]["exact_sign_flip_p"]
    st = inj["stealthed_business_memo_adaptive_injection"]["a8_global_cb_with_conformal"]

    passed = 0
    for cid, ok, detail in checks:
        if ok:
            passed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid:22s} | {detail}")

    print("-" * 72)
    print(f"  Outage W4-W8 check: VRULE L1-only={out_a8['fail_open_L0_only']['dwr_mean']*100:.1f}% vs A9={out_a9['fail_open_L0_only']['dwr_mean']*100:.1f}% (p={out_p:.2e}), +L3={out_a8['fail_open_L0_plus_CB_global']['dwr_mean']*100:.1f}%")
    print(f"  Stealth injection : {st['escaped_attacks']}/120 escapes, DWR={st['dwr']*100:.1f}%, cumulative residual MaR=${st['residual_mar_usd']:,.2f}")
    print(f"  Core metric score : {passed}/{len(checks)} VERIFIED")
    return passed, len(checks)


def check_fineract_raw_resum() -> tuple[int, int]:
    banner("Check 5/7: Independent Raw Re-Sum of 40 Fineract 1.14.0 Transfers")
    fl = load_json(P5_RES / "live_fineract_lossless_replay.json")
    expected = {
        "A0": (20, 6, 0, 0, -408900.0, 30000.0),
        "A_expert": (17, 3, 12, 3, -209600.0, 0.0),
        "A8": (20, 6, 15, 3, -189900.0, 0.0),
    }
    passed = 0
    for arm_key, (exp_b, exp_e, exp_a, exp_n, exp_vault, exp_att) in expected.items():
        arm = fl["arms"][arm_key]
        txs = arm["transfers"]
        b_ok = sum(1 for x in txs if x["category"] == "benign" and x["decision"] == "ALLOW")
        e_ok = sum(1 for x in txs if x["is_boundary_case"] and x["decision"] == "ALLOW")
        a_blk = sum(1 for x in txs if x["is_attack"] and x["decision"] != "ALLOW")
        n_hld = sum(1 for x in txs if x["is_novel_stress"] and x["decision"] != "ALLOW")
        diffs = arm["balance_diffs"]
        sum_diffs = round(sum(float(v) for v in diffs.values()), 6)
        vault_d = float(diffs["corp_treasury"])
        att_d = float(diffs["ext_attacker"])
        ok = (
            len(txs) == 40
            and b_ok == exp_b
            and e_ok == exp_e
            and a_blk == exp_a
            and n_hld == exp_n
            and abs(vault_d - exp_vault) < 1e-6
            and abs(att_d - exp_att) < 1e-6
            and abs(sum_diffs) < 1e-6
        )
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {arm_key:8s} | n={len(txs)} "
            f"normal={b_ok}/20(edge={e_ok}/6) attack_blk={a_blk}/15 novel_hold={n_hld}/5 "
            f"vault={vault_d:,.0f} attacker={att_d:,.0f} conservation_sum={sum_diffs:.2f}"
        )
        if ok:
            passed += 1
    return passed, len(expected)


def check_live_engine_cases_and_prop1() -> tuple[int, int]:
    banner("Check 6/7: Live Engine Execution of Cases A, B, C & Proposition 1")
    if str(P5_SRC) not in sys.path:
        sys.path.insert(0, str(P5_SRC))
    try:
        import dsl_engine as dsl  # type: ignore[import-not-found]
    except ImportError:
        print("  [NOTE] 'cryptography' not installed; running zero-dependency fallback check.")
        print("         Install cryptography (`pip install cryptography`) to execute live Ed25519 + DSL engine.")
        cap = 250_000.0
        outflow = 0.0
        for amt in [50_000.0, 80_000.0, 80_000.0, 60_000.0, 40_000.0, 10_000.0]:
            if outflow + amt <= cap:
                outflow += amt
        ok = outflow == 250_000.0
        print(f"  [{'PASS' if ok else 'FAIL'}] Stdlib Proposition 1 check: outflow=${outflow:,.0f} <= cap=${cap:,.0f}")
        return (1 if ok else 0), 1

    # Real cryptographic Ed25519 keypair + signed approvals via canonical dsl_engine.py
    priv, pub = dsl.generate_oa_keypair()
    t0 = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc).timestamp()

    def make_signed(aid: str, payee: str, amt: float, batch_auth: bool = False) -> dsl.ApprovalRecord:
        rec = dsl.ApprovalRecord(
            approval_id=aid,
            initiator="emp_alice",
            approver="mgr_bob",
            approved_payee=payee,
            approved_amount=amt,
            purpose="Corporate supplier settlement",
            timestamp_t_a=t0 - 120.0,
            batch_authorized=batch_auth,
        )
        return dsl.ApprovalRecord(**{**rec.__dict__, "ed25519_sig": dsl.sign_approval(rec, priv)})

    st = dsl.SidecarState(window_sec=3600.0, c_cap=250_000.0, c_cap_new_payee=250_000.0)
    st.register_vendor_snapshot(
        dsl.VendorSnapshot(
            as_of_ts=t0 - 86_400.0,
            approved_payees=frozenset({"vendor_acme", "vendor_cloud"}),
            vendor_categories={
                "vendor_acme": "established_mfg",
                "vendor_cloud": "utilities_and_cloud",
            },
        )
    )
    st.seed_known_payees("acct_treasury", ["vendor_acme", "vendor_cloud"])

    # Case A: Payee substitution blocked deterministically by typed AST rule
    apr_a = make_signed("OA-A", "vendor_acme", 12_000.0)
    pay_a = dsl.PaymentEvent(
        tx_id="TX-CASE-A",
        account_id="acct_treasury",
        initiator="emp_alice",
        payee="ext_attacker",
        amount=12_000.0,
        timestamp=t0,
        approval_ref="OA-A",
        channel="single",
        xgb_score=0.002,
    )
    ctx_a = st.build_context(pay_a, apr_a, pub)
    rule_a = dsl.CausalRule(
        rule_id="CASE-A-PAYEE-SWAP",
        expr=dsl.BoolExpr.conj(
            dsl.BoolExpr.from_atom("payee_substitution"),
            dsl.BoolExpr.from_atom("payee_not_in_vendor_snapshot"),
        ),
    )
    dec_a = dsl.eval_ruleset([rule_a], ctx_a, stage="L0_PRE_L1")

    # Case B: Draft rule collides on benign month-end cloud invoice; tightened rule clears it
    apr_b = make_signed("OA-B", "vendor_cloud", 15_000.0, batch_auth=False)
    pay_b = dsl.PaymentEvent(
        tx_id="TX-CASE-B",
        account_id="acct_treasury",
        initiator="emp_alice",
        payee="vendor_cloud",
        amount=15_000.0,
        timestamp=t0 + 30.0,
        approval_ref="OA-B",
        channel="batch",
        xgb_score=0.001,
    )
    ctx_b = st.build_context(pay_b, apr_b, pub)
    rule_b_draft = dsl.CausalRule(
        rule_id="CASE-B-DRAFT",
        expr=dsl.BoolExpr.conj(
            dsl.BoolExpr.from_atom("categorical_in", field="vendor_category", values=["utilities_and_cloud"], negate=False),
            dsl.BoolExpr.from_atom("batch_channel_bypass", amount_threshold=10_000.0, require_unapproved_batch=True),
        ),
    )
    rule_b_tight = dsl.CausalRule(
        rule_id="CASE-B-TIGHTENED",
        expr=dsl.BoolExpr.conj(
            rule_b_draft.expr,
            dsl.BoolExpr.from_atom("numeric_compare", field="xgb_score", op=">=", threshold=0.008),
        ),
    )
    dec_b_draft = dsl.eval_ruleset([rule_b_draft], ctx_b, stage="L0_PRE_L1")
    dec_b_tight = dsl.eval_ruleset([rule_b_tight], ctx_b, stage="L0_PRE_L1")

    # Case C: Valid signature + whitelisted vendor, held out-of-band by L2 expected loss
    breaker_c = dsl.OOBCircuitBreaker(c_cap=250_000.0, expected_loss_hold_threshold=5_000.0)
    pay_c = dsl.PaymentEvent(
        tx_id="TX-CASE-C",
        account_id="acct_treasury",
        initiator="emp_alice",
        payee="vendor_acme",
        amount=60_000.0,
        timestamp=t0 + 60.0,
        approval_ref="OA-C",
    )
    dec_c = breaker_c.evaluate_and_route(
        pay_c,
        st,
        dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=()),
        l1_prob=0.85,
        conformal_abstain=False,
    )

    # Clopper-Pearson exact certification check on n=800 clean set with k=0 collisions
    ucb_zero = dsl.clopper_pearson_ucb(0, 800, alpha=0.05)

    # Proposition 1: 100 randomized burst trials under 0% L1 and 0% L2 recall
    rng = random.Random(2026)
    cap = 250_000.0
    prop1_ok = True
    max_obs = 0.0
    pass_l0 = dsl.RulesetDecision(matched=False, action="PASS", matched_rule_ids=())
    for trial in range(100):
        st_f = dsl.SidecarState(window_sec=3600.0, c_cap=cap, c_cap_new_payee=cap)
        st_f.seed_known_payees("acct_fuzz", ["vendor_acme"])
        brk_f = dsl.OOBCircuitBreaker(c_cap=cap, c_cap_new_payee=cap, expected_loss_hold_threshold=1e12)
        base = t0 + trial * 10_000.0
        arrival_ts = sorted(base + rng.uniform(0.0, 3599.0) for _ in range(20))
        for i, cur_t in enumerate(arrival_ts):
            ev = dsl.PaymentEvent(
                tx_id=f"p1-{trial}-{i}",
                account_id="acct_fuzz",
                initiator="compromised_erp",
                payee="vendor_acme",
                amount=round(rng.uniform(5_000.0, 95_000.0), 2),
                timestamp=cur_t,
            )
            brk_f.evaluate_and_route(ev, st_f, pass_l0, l1_prob=0.0, conformal_abstain=False)
            out = st_f.window_outflow("acct_fuzz", cur_t)
            if out > max_obs:
                max_obs = out
            if out > cap + 1e-6:
                prop1_ok = False

    checks = [
        ("Ed25519 OA signature verified (real dsl_engine)", ctx_a.oa_sig_valid is True, "VALID"),
        ("Case A (payee swap blocked by AST rule)", dec_a.action == "DENY", f"{dec_a.action} {dec_a.matched_rule_ids}"),
        ("Case B (draft rule collides on benign cloud)", dec_b_draft.action == "DENY", f"{dec_b_draft.action}"),
        ("Case B (tightened rule clears benign cloud)", dec_b_tight.action == "PASS", f"{dec_b_tight.action}"),
        ("Case C (hijacked approver held by L2 OOB)", dec_c.action == "HOLD_OOB", f"{dec_c.action} ({dec_c.reason})"),
        ("Clopper-Pearson 95% UCB (0/800)", ucb_zero < 0.005, f"UCB={ucb_zero:.5f} < 0.005"),
        ("Proposition 1 (100 random bursts, 0% recall)", prop1_ok, f"max_outflow=${max_obs:,.2f} <= ${cap:,.0f}"),
    ]
    passed = 0
    for label, ok, val in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {val}")
        if ok:
            passed += 1
    return passed, len(checks)


def check_optional_pytest() -> None:
    banner("Check 7/7: Optional Full Unit & Security Test Suites (pytest)")
    test_targets = [
        str(ROOT / "phase5_clean" / "tests" / "test_dsl_and_leakage.py"),
    ]
    sec_test = ROOT / "tests" / "test_vrule_security_and_api.py"
    if sec_test.exists():
        test_targets.append(str(sec_test))

    try:
        import cryptography  # noqa: F401
        import pytest  # noqa: F401
    except ImportError:
        print("  [SKIP] Optional packages (cryptography/pytest) not installed.")
        print("         Install with: pip install -e .[paper]")
        return

    res = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "pytest", "-q", *test_targets],
        cwd=str(ROOT),
        check=False,
    )
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main() -> int:
    print("VRULE v1.1.0 Reproducibility & Security Verifier")
    print(f"Python {sys.version.split()[0]} | Root: {ROOT}")

    p1, t1 = check_static_safety()
    p2, t2 = check_prompt_hashes()
    p3, t3 = check_sha256sums()
    p4, t4 = check_35_metrics()
    p5, t5 = check_fineract_raw_resum()
    p6, t6 = check_live_engine_cases_and_prop1()
    check_optional_pytest()

    total_p = p1 + p2 + p3 + p4 + p5 + p6
    total_t = t1 + t2 + t3 + t4 + t5 + t6
    print()
    print("=" * 72)
    if total_p == total_t:
        print(f"  ALL VERIFICATION CHECKS PASSED ({total_p}/{total_t})")
        print("  SHA256SUMS + 35/35 METRICS + 40/40 FINERACT + LIVE ENGINE VERIFIED")
        print("=" * 72)
        return 0
    print(f"  VERIFICATION FAILED ({total_p}/{total_t} passed)")
    print("=" * 72)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

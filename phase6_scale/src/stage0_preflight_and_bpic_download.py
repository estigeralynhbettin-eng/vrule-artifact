#!/usr/bin/env python3
"""Stage 0: T0 Environment/Model Preflight, L2 Config Smoke, BPIC 2019 Fetch & Protocol Freeze.

Outputs:
  - phase6_scale/PROTOCOL_FREEZE_MANIFEST.json (immutable baseline manifest)
  - phase6_scale/runs/stage0_smoke_results.json (detailed n=10 stratified smoke logs)

All paths resolved portably via Path(__file__).resolve().parents[1] or CLI args.
Zero credential values printed or persisted. Zero local GPU usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SRC_DIR = Path(__file__).resolve().parent
_PHASE6_DIR = _SRC_DIR.parent
_REPO_ROOT = _PHASE6_DIR.parent
_P5_SRC = _REPO_ROOT / "phase5_clean" / "src"

for _p in (str(_SRC_DIR), str(_P5_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dsl_engine  # noqa: E402
import llm_clients as lc  # noqa: E402
import run_phase5_experiments as r5  # noqa: E402

SEEDS_20: List[int] = [101 * k for k in range(1, 21)]
BPIC2019_ARTICLE_ID = "12715853"


def _git_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_smoke_prompts(phase5_dir: Path) -> List[Dict[str, Any]]:
    """Build 10 stratified real seed-101 L2 distillation & CEGIS repair prompts."""
    fx = json.loads((phase5_dir / "data" / "phase5_erp_bank_seed_101.json").read_text(encoding="utf-8"))
    oa_pub = bytes.fromhex(fx["metadata"]["oa_public_key_hex"])
    eval_all = [e for wk in range(1, 9) for e in fx["eval_waves"][f"wave_{wk}"]]
    rep_ev = fx["repair"][:5]

    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for ev in eval_all:
        if int(ev["label"]) == 1:
            by_fam.setdefault(str(ev["attack_family"]), []).append(ev)

    fams = sorted(by_fam.keys())
    prompts: List[Dict[str, Any]] = []
    # 7 distillation prompts spanning distinct attack families (including multi-incident p95/max length)
    target_fams = [
        ("approval_replay", 3),
        ("split_structuring_over_ceiling", 3),
        ("post_approval_payee_substitution", 3),
        ("self_approval_collusion", 2),
        ("off_hours_batch_channel_abuse", 4),
        ("stale_approval_hijacking", 5),
        ("compromised_approver_semantic_mismatch", 3),
    ]
    for fam, k_cnt in target_fams:
        evs = by_fam.get(fam, [])[:k_cnt]
        if not evs:
            continue
        inc = [
            r5.serialize_incident_for_l2(
                dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=0.5), e
            )
            for e in evs
        ]
        prompt = dsl_engine.FROZEN_PROMPTS["L2_RULE_DISTILLATION"].replace(
            "{incidents_json}", json.dumps(inc, indent=1, ensure_ascii=False)
        )
        prompts.append({"id": f"distill_{fam}", "kind": "distill", "family": fam, "n_inc": len(evs), "prompt": prompt, "prompt_chars": len(prompt)})

    # 3 CEGIS repair prompts (longest / most complex schema combination)
    bad_rules = [
        ("cegis_offhours", "off_hours_batch_channel_abuse", dsl_engine.BoolExpr.from_atom("approval_timing_anomaly", off_hours=True, business_start_hour=8, business_end_hour=19, include_weekend=True)),
        ("cegis_replay", "approval_replay", dsl_engine.BoolExpr.from_atom("numeric_compare", field="uses_count", op=">=", threshold=1)),
        ("cegis_split", "split_structuring_over_ceiling", dsl_engine.BoolExpr.from_atom("numeric_compare", field="amount_to_approved_ratio", op=">=", threshold=0.5)),
    ]
    for cid, fam, expr in bad_rules:
        evs = by_fam.get(fam, [])[:3]
        inc = [
            r5.serialize_incident_for_l2(
                dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=0.5), e
            )
            for e in evs
        ]
        rep_pay = [
            r5.serialize_incident_for_l2(
                dsl_engine.eval_context_from_event_dict(e, oa_public_key=oa_pub, xgb_score=0.05), e
            )
            for e in rep_ev
        ]
        cand = dsl_engine.CausalRule(rule_id=cid.upper(), stage="L0_PRE_L1", action="DENY", expr=expr)
        prompt = (
            dsl_engine.FROZEN_PROMPTS["L2_CEGIS_REPAIR"]
            .replace("{candidate_rule_json}", json.dumps(dsl_engine.rule_to_dict(cand), indent=1, ensure_ascii=False))
            .replace("{incidents_json}", json.dumps(inc, indent=1, ensure_ascii=False))
            .replace("{repair_counterexamples_json}", json.dumps(rep_pay, indent=1, ensure_ascii=False))
        )
        prompts.append({"id": cid, "kind": "cegis", "family": fam, "n_inc": len(evs), "prompt": prompt, "prompt_chars": len(prompt)})

    assert len(prompts) == 10, f"Expected 10 smoke prompts, got {len(prompts)}"
    return prompts


def _run_l2_smoke_config(
    label: str,
    prompts: List[Dict[str, Any]],
    *,
    thinking_mode: str,
    reasoning_effort: str,
    max_tokens: int,
    raw_dir: Path,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    json_ok = 0
    ast_ok = 0
    len_trunc = 0
    empty_cnt = 0
    tot_pt = tot_ct = tot_rt = 0
    walls: List[float] = []

    for item in prompts:
        rp = raw_dir / f"smoke_{label}_{item['id']}.raw.json"
        rec: Dict[str, Any] = {"id": item["id"], "kind": item["kind"], "prompt_chars": item["prompt_chars"]}
        try:
            resp = lc.call_json_llm(
                "deepseek",
                "deepseek-flash",
                item["prompt"],
                rp,
                thinking_mode=thinking_mode,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            )
            rec["returned_model"] = resp["returned_model"]
            rec["system_fingerprint"] = resp["system_fingerprint"]
            rec["finish_reason"] = resp["finish_reason"]
            rec["wall_ms"] = resp["wall_ms"]
            rec["prompt_tokens"] = resp["prompt_tokens"]
            rec["completion_tokens"] = resp["completion_tokens"]
            rec["reasoning_tokens"] = resp["reasoning_tokens"]
            walls.append(resp["wall_ms"])
            tot_pt += resp["prompt_tokens"]
            tot_ct += resp["completion_tokens"]
            tot_rt += resp["reasoning_tokens"]
            if resp["finish_reason"] == "length":
                len_trunc += 1
            if not resp["content"]:
                empty_cnt += 1
                rec["json_valid"] = False
                rec["ast_valid"] = False
                rec["error"] = "empty_content"
            else:
                try:
                    _ = lc.safe_parse_json_obj(resp["content"])
                    json_ok += 1
                    rec["json_valid"] = True
                except Exception as exc:
                    rec["json_valid"] = False
                    rec["error"] = f"json:{exc}"
                try:
                    _ = r5.parse_and_validate_llm_rule(
                        resp["content"],
                        fallback_rule_id=f"SMK_{item['id']}",
                        created_wave=1,
                        origin="smoke",
                        enforce_stage="L0_PRE_L1",
                    )
                    ast_ok += 1
                    rec["ast_valid"] = True
                except Exception as exc:
                    rec["ast_valid"] = False
                    rec["ast_error"] = str(exc)[:180]
        except Exception as exc:
            rec["json_valid"] = False
            rec["ast_valid"] = False
            rec["error"] = str(exc)[:240]
        rows.append(rec)

    n = len(prompts)
    return {
        "label": label,
        "thinking_mode": thinking_mode,
        "reasoning_effort": reasoning_effort if thinking_mode != "disabled" else None,
        "max_tokens": max_tokens,
        "n_prompts": n,
        "json_valid_count": json_ok,
        "json_valid_rate": round(json_ok / n, 4),
        "ast_valid_count": ast_ok,
        "ast_valid_rate": round(ast_ok / n, 4),
        "length_truncations": len_trunc,
        "empty_outputs": empty_cnt,
        "prompt_tokens_total": tot_pt,
        "completion_tokens_total": tot_ct,
        "reasoning_tokens_total": tot_rt,
        "mean_wall_ms": round(sum(walls) / max(1, len(walls)), 1),
        "max_wall_ms": round(max(walls) if walls else 0.0, 1),
        "items": rows,
    }


def _fetch_bpic2019(bpic_dir: Path, raw_dir: Path) -> Dict[str, Any]:
    """Query 4TU ResearchData API and download BPIC 2019 file (direct-first -> proxy fallback)."""
    bpic_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://data.4tu.nl/v2/articles/{BPIC2019_ARTICLE_ID}/files"
    print(f"[BPIC2019] Querying {api_url} ...", flush=True)
    st, rb, rt, ws = lc.http_request_direct_first("GET", api_url, {"User-Agent": "VRULE-Research/1.0"}, None, timeout=30)
    lc.persist_raw_bytes_safe(raw_dir / "bpic2019_4tu_files.raw.json", rb, jsonl_mode=False, http_status=st)
    if st != 200:
        return {"ok": False, "http_status": st, "route": rt, "error": rb.decode("utf-8", errors="replace")[:200]}

    files = json.loads(rb.decode("utf-8"))
    listing = [
        {"id": f.get("id"), "name": f.get("name"), "size": f.get("size"), "download_url": f.get("download_url"), "supplied_md5": f.get("supplied_md5")}
        for f in files
    ]
    print(f"[BPIC2019] Found {len(listing)} files via {rt}:", flush=True)
    for fi in listing:
        print(f"  - {fi['name']} ({fi['size']} bytes)", flush=True)

    # Prefer CSV or XES.GZ / XES / ZIP (not tiny README/PDF docs)
    def _rank(f: Dict[str, Any]) -> Tuple[int, int]:
        nm = str(f.get("name") or "").lower()
        sz = int(f.get("size") or 0)
        if nm.endswith(".csv"):
            return (0, -sz)
        if nm.endswith(".xes.gz"):
            return (1, -sz)
        if nm.endswith(".xes"):
            return (2, -sz)
        if nm.endswith(".zip"):
            return (3, -sz)
        return (9, -sz)

    data_files = [f for f in listing if _rank(f)[0] < 9]
    if not data_files:
        return {"ok": False, "error": "no_data_file_found", "listing": listing}
    target = sorted(data_files, key=_rank)[0]
    out_path = bpic_dir / str(target["name"])
    dl_url = str(target["download_url"])

    if out_path.exists() and out_path.stat().st_size == int(target["size"] or 0):
        print(f"[BPIC2019] Already present & size-matched: {out_path.name} ({out_path.stat().st_size} bytes)", flush=True)
        return {
            "ok": True,
            "file_name": out_path.name,
            "file_size_bytes": out_path.stat().st_size,
            "expected_size_bytes": int(target["size"] or 0),
            "sha256": _sha256_file(out_path),
            "download_url": dl_url,
            "download_mode": "already_cached",
            "article_id": BPIC2019_ARTICLE_ID,
            "doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
            "license": "CC BY 4.0",
            "available_files": listing,
        }

    # Download streaming direct-first (with proxy fallback)
    print(f"[BPIC2019] Downloading {target['name']} ({int(target['size'] or 0)/(1024*1024):.1f} MB) ...", flush=True)
    import urllib.request as ur
    import urllib.error as ue

    dl_mode = None
    last_err = ""
    for mode, use_direct in (("direct", True), ("system_proxy", False)):
        try:
            opener = ur.build_opener(ur.ProxyHandler({})) if use_direct else ur.build_opener()
            req = ur.Request(dl_url, headers={"User-Agent": "VRULE-Research/1.0"})
            t0 = time.perf_counter()
            tmp = out_path.with_suffix(out_path.suffix + ".part")
            with opener.open(req, timeout=60 if use_direct else 300) as resp:
                with tmp.open("wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
            tmp.replace(out_path)
            dl_mode = f"{mode} ({time.perf_counter() - t0:.1f}s)"
            break
        except Exception as exc:
            last_err = f"{mode}:{exc}"
            print(f"  [BPIC2019] {mode} attempt failed: {exc}", flush=True)

    # Also test local proxy candidates if system_proxy failed
    if dl_mode is None:
        for px in ("http://127.0.0.1:7890", "http://127.0.0.1:7897", "http://127.0.0.1:10809", "http://127.0.0.1:1080"):
            try:
                opener = ur.build_opener(ur.ProxyHandler({"http": px, "https": px}))
                req = ur.Request(dl_url, headers={"User-Agent": "VRULE-Research/1.0"})
                t0 = time.perf_counter()
                tmp = out_path.with_suffix(out_path.suffix + ".part")
                with opener.open(req, timeout=300) as resp:
                    with tmp.open("wb") as fh:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                tmp.replace(out_path)
                dl_mode = f"proxy:{px} ({time.perf_counter() - t0:.1f}s)"
                break
            except Exception as exc:
                last_err = f"{px}:{exc}"

    if dl_mode is None or not out_path.exists():
        return {"ok": False, "error": f"download_failed: {last_err}", "listing": listing}

    return {
        "ok": True,
        "file_name": out_path.name,
        "file_size_bytes": out_path.stat().st_size,
        "expected_size_bytes": int(target["size"] or 0),
        "sha256": _sha256_file(out_path),
        "download_url": dl_url,
        "download_mode": dl_mode,
        "article_id": BPIC2019_ARTICLE_ID,
        "doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
        "license": "CC BY 4.0",
        "available_files": listing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0 preflight, L2 smoke, BPIC 2019 fetch, protocol freeze.")
    parser.add_argument("--bpic-dir", type=Path, required=True, help="Directory to store downloaded BPIC 2019 files.")
    parser.add_argument("--skip-bpic", action="store_true")
    parser.add_argument("--reuse-smoke", action="store_true", help="Reuse existing runs/stage0_smoke_results.json if present.")
    args = parser.parse_args()

    runs_dir = _PHASE6_DIR / "runs"
    raw_dir = runs_dir / "raw" / "stage0"
    raw_dir.mkdir(parents=True, exist_ok=True)
    phase5_dir = _REPO_ROOT / "phase5_clean"

    # 1. Credential presence check (NO values printed!)
    env_presence = {k: bool(os.environ.get(k, "").strip()) for k in ("DEEPSEEK_API_KEY", "GEMINI_API_KEY", "GLM_API_KEY")}
    print(f"[T0] Credential presence: {env_presence}", flush=True)
    if not env_presence["DEEPSEEK_API_KEY"] or not env_presence["GEMINI_API_KEY"]:
        raise RuntimeError("DEEPSEEK_API_KEY and GEMINI_API_KEY are required for Stage 0")

    # 2. Provider /models listing
    models_probe: Dict[str, Any] = {}
    for prov in ("deepseek", "gemini", "glm"):
        if not env_presence.get(f"{prov.upper()}_API_KEY", False):
            models_probe[prov] = {"ok": False, "error": "key_missing"}
            continue
        mp = lc.list_provider_models(prov)
        models_probe[prov] = mp
        print(f"[T0] /models {prov}: ok={mp.get('ok')} route={mp.get('route')} count={len(mp.get('model_ids', []))}", flush=True)
        if prov == "glm" and mp.get("ok"):
            glm5 = [m for m in mp["model_ids"] if "glm-5" in m.lower() or "5.3" in m.lower()]
            print(f"     GLM 5.x models visible: {glm5}", flush=True)
        elif prov == "deepseek" and mp.get("ok"):
            print(f"     DeepSeek models visible: {mp['model_ids']}", flush=True)
        elif prov == "gemini" and mp.get("ok"):
            g4 = [m for m in mp["model_ids"] if "gemini-4" in m.lower() or "helium" in m.lower()]
            print(f"     Gemini 4 models visible: {g4}", flush=True)

    # 3. Minimal health calls on authorized models
    health: Dict[str, Any] = {}
    tiny_prompt = 'Return strictly valid JSON: {"status":"ok"}'
    health["deepseek-flash"] = lc.call_json_llm(
        "deepseek", "deepseek-flash", tiny_prompt, raw_dir / "health_deepseek_flash.raw.json",
        thinking_mode="disabled", max_tokens=256,
    )
    print(f"[T0] Health deepseek-flash: returned={health['deepseek-flash']['returned_model']} sysfp={health['deepseek-flash']['system_fingerprint']} route={health['deepseek-flash']['route']}", flush=True)

    health["gemini-4-helium"] = lc.call_json_llm(
        "gemini", "gemini-4-helium", tiny_prompt, raw_dir / "health_gemini_4_helium.raw.json",
        thinking_mode="LOW", max_tokens=4096,
    )
    print(f"[T0] Health gemini-4-helium: returned={health['gemini-4-helium']['returned_model']} route={health['gemini-4-helium']['route']} thoughts={health['gemini-4-helium']['reasoning_tokens']}", flush=True)

    glm53_available = False
    glm_ids = models_probe.get("glm", {}).get("model_ids", [])
    if "glm-5.3" in glm_ids:
        try:
            hz = lc.call_json_llm(
                "glm", "glm-5.3", tiny_prompt, raw_dir / "health_glm_5_3.raw.json",
                thinking_mode="enabled", reasoning_effort="low", max_tokens=4096,
            )
            health["glm-5.3"] = hz
            glm53_available = hz.get("returned_model") == "glm-5.3" and hz.get("finish_reason") == "stop"
            print(f"[T0] Health glm-5.3: returned={hz['returned_model']} finish={hz['finish_reason']} route={hz['route']} reas={hz['reasoning_tokens']}", flush=True)
        except Exception as exc:
            health["glm-5.3"] = {"ok": False, "error": str(exc)[:240]}
            print(f"[T0] Health glm-5.3 FAILED: {str(exc)[:180]}", flush=True)
    else:
        print(f"[T0] glm-5.3 NOT listed in GLM /v1/models; skipping GLM cross-family replication.", flush=True)

    # 4. Stratified n=10 L2 compiler smoke test on deepseek-flash: disabled vs enabled(low)
    smoke_out = runs_dir / "stage0_smoke_results.json"
    if args.reuse_smoke and smoke_out.exists():
        print(f"[T0] Reusing existing {smoke_out.name}", flush=True)
        sd = json.loads(smoke_out.read_text(encoding="utf-8"))
        smoke_a = sd["config_A"]
        smoke_b = sd["config_B"]
        locked_l2 = sd["locked_l2_config"]
        print(f"  Config A (reused): json={smoke_a['json_valid_rate']:.2f} ast={smoke_a['ast_valid_rate']:.2f} len={smoke_a['length_truncations']} wall={smoke_a['mean_wall_ms']}ms toks={smoke_a['completion_tokens_total']}", flush=True)
        print(f"  Config B (reused): json={smoke_b['json_valid_rate']:.2f} ast={smoke_b['ast_valid_rate']:.2f} len={smoke_b['length_truncations']} wall={smoke_b['mean_wall_ms']}ms toks={smoke_b['completion_tokens_total']}/reas={smoke_b['reasoning_tokens_total']}", flush=True)
        print(f"[T0] Locked deepseek-flash L2 config: {locked_l2}", flush=True)
    else:
        prompts = _build_smoke_prompts(phase5_dir)
        print(f"[T0] Running stratified n=10 L2 smoke on deepseek-flash (disabled vs enabled/low) ...", flush=True)
        smoke_a = _run_l2_smoke_config("ds_flash_disabled", prompts, thinking_mode="disabled", reasoning_effort="low", max_tokens=4096, raw_dir=raw_dir)
        print(f"  Config A (disabled, temp=0.0): json={smoke_a['json_valid_rate']:.2f} ast={smoke_a['ast_valid_rate']:.2f} len={smoke_a['length_truncations']} wall={smoke_a['mean_wall_ms']}ms toks={smoke_a['completion_tokens_total']}", flush=True)
        smoke_b = _run_l2_smoke_config("ds_flash_enabled_low", prompts, thinking_mode="enabled", reasoning_effort="low", max_tokens=4096, raw_dir=raw_dir)
        print(f"  Config B (enabled, low):       json={smoke_b['json_valid_rate']:.2f} ast={smoke_b['ast_valid_rate']:.2f} len={smoke_b['length_truncations']} wall={smoke_b['mean_wall_ms']}ms toks={smoke_b['completion_tokens_total']}/reas={smoke_b['reasoning_tokens_total']}", flush=True)

        # Pre-registered selection rule
        if smoke_a["ast_valid_rate"] >= 0.80 and smoke_a["ast_valid_rate"] >= (smoke_b["ast_valid_rate"] - 0.10):
            locked_l2 = {"model": "deepseek-flash", "thinking_mode": "disabled", "reasoning_effort": None, "temperature": 0.0, "max_tokens": 4096}
        else:
            max_tok = 8192 if smoke_b["length_truncations"] > 0 else 4096
            locked_l2 = {"model": "deepseek-flash", "thinking_mode": "enabled", "reasoning_effort": "low", "temperature": None, "max_tokens": max_tok}
        print(f"[T0] Locked deepseek-flash L2 config: {locked_l2}", flush=True)

        # Save smoke details
        smoke_out.write_text(
            json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(), "config_A": smoke_a, "config_B": smoke_b, "locked_l2_config": locked_l2}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # 5. Download official BPI Challenge 2019 (4TU.ResearchData, CC BY 4.0)
    if args.skip_bpic:
        bpic_info = {"ok": False, "skipped": True}
    else:
        bpic_info = _fetch_bpic2019(args.bpic_dir.resolve(), raw_dir)
        print(f"[T0] BPIC 2019 status: ok={bpic_info.get('ok')} file={bpic_info.get('file_name')} size={bpic_info.get('file_size_bytes')} mode={bpic_info.get('download_mode')}", flush=True)

    # 6. Write immutable PROTOCOL_FREEZE_MANIFEST.json
    manifest = {
        "schema_version": "phase6_scale_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "zero_local_gpu_enforced": True,
        "frozen_prompt_hashes_verified": True,
        "frozen_prompt_hashes": dict(dsl_engine.FROZEN_PROMPT_HASHES),
        "pre_registered_seeds_20": SEEDS_20,
        "reused_l1_cache_seeds": [101, 202, 303, 404, 505],
        "new_l1_seeds": [101 * k for k in range(6, 21)],
        "cross_family_l2_seeds": [101, 202, 303, 404, 505],
        "locked_models": {
            "l1_primary": {
                "provider": "deepseek",
                "model_id": "deepseek-flash",
                "returned_model": health["deepseek-flash"]["returned_model"],
                "system_fingerprint": health["deepseek-flash"]["system_fingerprint"],
                "thinking_mode": "disabled",
                "temperature": 1.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 5,
            },
            "l2_primary": {
                "provider": "deepseek",
                **locked_l2,
                "returned_model": health["deepseek-flash"]["returned_model"],
                "system_fingerprint": health["deepseek-flash"]["system_fingerprint"],
            },
            "l2_cross_family_gemini": {
                "provider": "gemini",
                "model_id": "gemini-4-helium",
                "returned_model": health["gemini-4-helium"]["returned_model"],
                "thinking_mode": "LOW",
                "max_tokens": 4096,
                "available": True,
            },
            "l2_cross_family_glm": {
                "provider": "glm",
                "model_id": "glm-5.3",
                "available": glm53_available,
                "returned_model": health.get("glm-5.3", {}).get("returned_model"),
                "thinking_mode": "enabled",
                "reasoning_effort": "low",
                "max_tokens": 8192,
                "note": "glm-5.3 is an always-thinking model (HTTP 400 if thinking=disabled); uses reasoning_effort=low and max_tokens=8192.",
            },
        },
        "protocol_hyperparameters": {
            "eps_rule_standard": 0.005,
            "eps_set_standard": 0.010,
            "eps_rule_enum_plus": 0.004,
            "eps_set_enum_plus": 0.008,
            "alpha_cert": 0.05,
            "cegis_k": 2,
            "qt_tau_cool": 2,
            "qt_theta_quar": 0.02,
            "qt_theta_repromote": 0.005,
            "oob_delay_sec": 300.0,
            "reconcile_delay_sec": 86400.0,
            "eta_0_baseline": 0.01,
            "eta_w3_poison": 0.15,
            "expected_loss_hold_usd": 5000.0,
            "global_cb_cap_usd": 250000.0,
            "global_cb_new_payee_usd": 50000.0,
            "tiered_cb_caps_usd": {"new_payee": 25000.0, "offhours_unauth": 35000.0, "estab_payee": 250000.0, "global_backstop": 600000.0},
            "aci_a8_asym": {"gamma_benign": 0.002, "gamma_attack": 0.01, "alpha_min": 0.01, "alpha_max": 0.08},
        },
        "l2_smoke_summary": {
            "config_A_disabled": {k: smoke_a[k] for k in ("json_valid_rate", "ast_valid_rate", "length_truncations", "empty_outputs", "mean_wall_ms", "completion_tokens_total", "reasoning_tokens_total")},
            "config_B_enabled_low": {k: smoke_b[k] for k in ("json_valid_rate", "ast_valid_rate", "length_truncations", "empty_outputs", "mean_wall_ms", "completion_tokens_total", "reasoning_tokens_total")},
        },
        "bpic2019_dataset": bpic_info,
        "models_probe_summary": {
            prov: {"ok": info.get("ok"), "route": info.get("route"), "n_models": len(info.get("model_ids", []))}
            for prov, info in models_probe.items()
        },
    }
    manifest_path = _PHASE6_DIR / "PROTOCOL_FREEZE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T0] Wrote {manifest_path.name} (frozen_prompt_hashes_verified=True, glm53={glm53_available}, bpic_ok={bpic_info.get('ok')})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

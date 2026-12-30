#!/usr/bin/env python3
"""Shared external-API transport and raw-first persistence clients for Phase 6.

Enforces:
- Direct-first routing with 3s direct probe and thread-safe host route caching.
- Bounded pre-HTTP TLS/network retries (<= 4 attempts); HTTP 4xx/5xx are never retried.
- Raw HTTP response bytes persisted atomically to disk BEFORE JSON parsing.
- Secret-leak guard checking raw response bytes against active env credential values.
- Explicit model/thinking logging with zero credential printing.
- Portable paths only (no hardcoded machine-local paths).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROUTE_LOCK = threading.Lock()
_ROUTE_CACHE: Dict[str, str] = {}
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: Dict[str, threading.Lock] = {}

DEEPSEEK_BASE = "https://api.deepseek.com/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GLM_BASE = "https://open.bigmodel.cn/api/paas/v4"


def _get_file_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[key] = lock
        return lock


def active_secret_values(var_names: Sequence[str] = ("DEEPSEEK_API_KEY", "GEMINI_API_KEY", "GLM_API_KEY")) -> List[bytes]:
    secrets: List[bytes] = []
    for vn in var_names:
        val = os.environ.get(vn, "").strip()
        if len(val) >= 8:
            secrets.append(val.encode("utf-8"))
    return secrets


def persist_raw_bytes_safe(
    raw_path: Path,
    raw_bytes: bytes,
    *,
    jsonl_mode: bool = False,
    record_key: Optional[str] = None,
    http_status: Optional[int] = None,
    wall_ms: Optional[float] = None,
    extra_secrets: Sequence[bytes] = (),
) -> str:
    """Persist raw HTTP response bytes atomically BEFORE parsing.

    Fails closed with RuntimeError('secret_leak_detected: ...') if any active
    credential value appears in the raw response bytes.
    """
    for sec in list(active_secret_values()) + list(extra_secrets):
        if sec and sec in raw_bytes:
            raise RuntimeError("secret_leak_detected: raw response bytes contain an active credential value")

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    digest_full = hashlib.sha256(raw_bytes).hexdigest()
    digest_short = digest_full[:16]

    lock = _get_file_lock(raw_path)
    with lock:
        if jsonl_mode:
            rec: Dict[str, Any] = {
                "key": record_key,
                "http_status": http_status,
                "raw_sha256": digest_full,
                "raw_bytes": len(raw_bytes),
                "raw_body": raw_bytes.decode("utf-8", errors="replace"),
            }
            if wall_ms is not None:
                rec["wall_ms"] = round(float(wall_ms), 2)
            with raw_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            tmp_path = raw_path.with_suffix(raw_path.suffix + ".tmp")
            tmp_path.write_bytes(raw_bytes)
            tmp_path.replace(raw_path)
    return digest_short


def http_request_direct_first(
    method: str,
    url: str,
    headers: Dict[str, str],
    body_bytes: Optional[bytes] = None,
    *,
    timeout: int = 90,
    direct_probe_timeout: int = 3,
    max_transport_attempts: int = 4,
) -> Tuple[int, bytes, str, float]:
    """HTTP request with one-shot 3s direct probe -> host route cache and
    bounded pre-HTTP TLS/network retry (never retries HTTP 4xx/5xx responses)."""
    host_key = url.split("/")[2]

    def _send(direct: bool, tout: int) -> Tuple[int, bytes, float]:
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method.upper())
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if direct
            else urllib.request.build_opener()
        )
        t0 = time.perf_counter()
        try:
            with opener.open(req, timeout=tout) as resp:
                return int(resp.status), resp.read(), round(time.perf_counter() - t0, 4)
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read(), round(time.perf_counter() - t0, 4)

    with _ROUTE_LOCK:
        cached = _ROUTE_CACHE.get(host_key)

    if cached:
        last_exc: Optional[Exception] = None
        for attempt in range(max_transport_attempts):
            try:
                st, rb, ws = _send(cached == "direct", timeout)
                return st, rb, cached, ws
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < max_transport_attempts - 1:
                    time.sleep(1.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    # One-shot direct probe first
    try:
        st, rb, ws = _send(True, direct_probe_timeout)
        with _ROUTE_LOCK:
            _ROUTE_CACHE[host_key] = "direct"
        return st, rb, "direct", ws
    except (urllib.error.URLError, TimeoutError, OSError):
        # Fallback to system proxy for this host
        with _ROUTE_LOCK:
            _ROUTE_CACHE[host_key] = "system_proxy"
        last_exc = None
        for attempt in range(max_transport_attempts):
            try:
                st, rb, ws = _send(False, timeout)
                return st, rb, "system_proxy", ws
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < max_transport_attempts - 1:
                    time.sleep(1.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc


def load_jsonl_cache(path: Path, key_field: str) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                k = obj.get(key_field)
                if k is not None:
                    cache[str(k)] = obj
            except json.JSONDecodeError:
                continue
    return cache


def append_jsonl_cache(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _get_file_lock(path)
    with lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _extract_allow_flag_logprobs(top_logprobs: List[Dict[str, Any]], chosen_tok: str) -> Tuple[float, float]:
    lp_allow: Optional[float] = None
    lp_flag: Optional[float] = None
    for item in top_logprobs:
        tok_raw = str(item.get("token", "")).strip().upper()
        lp = float(item.get("logprob", -18.0))
        if tok_raw in ("ALLOW", "ALL", "A"):
            lp_allow = lp if lp_allow is None else max(lp_allow, lp)
        elif tok_raw in ("FLAG", "FL", "F"):
            lp_flag = lp if lp_flag is None else max(lp_flag, lp)
    if lp_allow is None and lp_flag is None:
        c_up = chosen_tok.strip().upper()
        if c_up.startswith("A"):
            lp_allow, lp_flag = -0.1, -18.0
        elif c_up.startswith("F"):
            lp_allow, lp_flag = -18.0, -0.1
        else:
            lp_allow, lp_flag = -10.0, -10.0
    elif lp_allow is None:
        lp_allow = -18.0
    elif lp_flag is None:
        lp_flag = -18.0
    return float(lp_allow), float(lp_flag)


def safe_parse_json_obj(content: str) -> Dict[str, Any]:
    s = (content or "").strip()
    if not s:
        raise ValueError("empty_content")
    # Strip markdown code fence if present
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(s[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"json_parse_failed: {s[:160]!r}")


def list_provider_models(provider: str, timeout: int = 20) -> Dict[str, Any]:
    """Query provider /models endpoint without printing credentials."""
    if provider == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            return {"ok": False, "error": "DEEPSEEK_API_KEY_missing"}
        url = f"{DEEPSEEK_BASE}/models"
        headers = {"Authorization": f"Bearer {key}"}
    elif provider == "glm":
        key = os.environ.get("GLM_API_KEY", "").strip()
        if not key:
            return {"ok": False, "error": "GLM_API_KEY_missing"}
        url = f"{GLM_BASE}/models"
        headers = {"Authorization": f"Bearer {key}"}
    elif provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            return {"ok": False, "error": "GEMINI_API_KEY_missing"}
        url = f"{GEMINI_BASE}/models"
        headers = {"x-goog-api-key": key}
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    st, rb, rt, ws = http_request_direct_first("GET", url, headers, None, timeout=timeout)
    if st != 200:
        return {"ok": False, "http_status": st, "route": rt, "error_preview": rb.decode("utf-8", errors="replace")[:200]}
    data = json.loads(rb.decode("utf-8"))
    if provider == "gemini":
        ids = [str(m.get("name", "")).replace("models/", "") for m in data.get("models", [])]
    else:
        ids = [str(m.get("id", "")) for m in data.get("data", [])]
    return {"ok": True, "http_status": st, "route": rt, "wall_ms": round(ws * 1000.0, 2), "model_ids": sorted(ids)}


def call_deepseek_l1_logprobs(
    ev_id: str,
    prompt: str,
    raw_jsonl_path: Path,
    *,
    model_id: str = "deepseek-flash",
    timeout: int = 60,
) -> Dict[str, Any]:
    """Single-pass L1 logprobs call using deepseek-flash with thinking disabled."""
    if model_id != "deepseek-flash":
        raise ValueError(f"Phase 6 restricts DeepSeek calls to deepseek-flash, got {model_id!r}")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing")

    p_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "max_tokens": 1,
        "thinking": {"type": "disabled"},
        "logprobs": True,
        "top_logprobs": 5,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    st, rb, rt, ws = http_request_direct_first(
        "POST",
        f"{DEEPSEEK_BASE}/chat/completions",
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        body,
        timeout=timeout,
    )
    raw_sha = persist_raw_bytes_safe(
        raw_jsonl_path, rb, jsonl_mode=True, record_key=ev_id, http_status=st, wall_ms=ws * 1000.0
    )
    if st != 200:
        raise RuntimeError(f"DeepSeek L1 HTTP {st} on {ev_id}: {rb.decode('utf-8', errors='replace')[:240]}")
    d = json.loads(rb.decode("utf-8"))
    ch = (d.get("choices") or [{}])[0]
    tok_list = (ch.get("logprobs") or {}).get("content") or [{}]
    tok_info = tok_list[0] if tok_list else {}
    chosen_tok = str(tok_info.get("token", "")).strip()
    top = tok_info.get("top_logprobs") or []
    lp_allow, lp_flag = _extract_allow_flag_logprobs(top, chosen_tok)
    margin = lp_flag - lp_allow
    p_raw = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin))))
    usage = d.get("usage") or {}
    return {
        "event_id": ev_id,
        "backend": "deepseek",
        "model": model_id,
        "returned_model": d.get("model"),
        "system_fingerprint": d.get("system_fingerprint"),
        "route": rt,
        "wall_ms": round(ws * 1000.0, 2),
        "token": chosen_tok,
        "top_tokens": [
            {"token": str(x.get("token", "")), "logprob": round(float(x.get("logprob", -18.0)), 4)}
            for x in top[:5]
        ],
        "lp_ALLOW": round(lp_allow, 5),
        "lp_FLAG": round(lp_flag, 5),
        "logit_margin": round(margin, 5),
        "p_raw": round(p_raw, 6),
        "finish_reason": str(ch.get("finish_reason") or ""),
        "prompt_sha256": p_hash,
        "raw_sha256": raw_sha,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 1),
    }


def call_json_llm(
    provider: str,
    model_id: str,
    user_prompt: str,
    raw_path: Path,
    *,
    thinking_mode: str = "disabled",
    reasoning_effort: str = "low",
    max_tokens: int = 4096,
    system_prompt: Optional[str] = None,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Call deepseek-flash / gemini-4-helium / glm-5.3 returning structured JSON.

    Enforces raw-first persistence, secret-leak checking, thinking-field recording,
    and Gemini thought-part filtering.
    """
    p_hash = hashlib.sha256(
        ((system_prompt or "") + "\n" + user_prompt).encode("utf-8")
    ).hexdigest()[:16]

    if provider == "deepseek":
        if model_id != "deepseek-flash":
            raise ValueError(f"Phase 6 restricts DeepSeek calls to deepseek-flash, got {model_id!r}")
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is missing")
        msgs: List[Dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": msgs,
            "max_tokens": int(max_tokens),
            "response_format": {"type": "json_object"},
        }
        if thinking_mode == "disabled":
            payload["thinking"] = {"type": "disabled"}
            payload["temperature"] = 0.0
        else:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = reasoning_effort
        st, rb, rt, ws = http_request_direct_first(
            "POST",
            f"{DEEPSEEK_BASE}/chat/completions",
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        raw_sha = persist_raw_bytes_safe(raw_path, rb, jsonl_mode=False, http_status=st, wall_ms=ws * 1000.0)
        if st != 200:
            raise RuntimeError(f"DeepSeek ({model_id}) HTTP {st}: {rb.decode('utf-8', errors='replace')[:280]}")
        d = json.loads(rb.decode("utf-8"))
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = d.get("usage") or {}
        comp_det = usage.get("completion_tokens_details") or {}
        return {
            "provider": provider,
            "model": model_id,
            "returned_model": d.get("model"),
            "system_fingerprint": d.get("system_fingerprint"),
            "thinking_mode": thinking_mode,
            "reasoning_effort": reasoning_effort if thinking_mode != "disabled" else None,
            "max_tokens": int(max_tokens),
            "route": rt,
            "wall_ms": round(ws * 1000.0, 2),
            "finish_reason": str(ch.get("finish_reason") or ""),
            "content": str(msg.get("content") or "").strip(),
            "prompt_sha256": p_hash,
            "raw_sha256": raw_sha,
            "raw_bytes": len(rb),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": int(comp_det.get("reasoning_tokens") or 0),
        }

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is missing")
        eff_max = max(4096, int(max_tokens))
        url = f"{GEMINI_BASE}/models/{model_id}:generateContent"
        payload_g: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": eff_max,
                "thinkingConfig": {"thinkingLevel": "LOW"},
                "responseMimeType": "application/json",
            },
        }
        if system_prompt:
            payload_g["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        st, rb, rt, ws = http_request_direct_first(
            "POST",
            url,
            {"x-goog-api-key": key, "Content-Type": "application/json"},
            json.dumps(payload_g, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        raw_sha = persist_raw_bytes_safe(raw_path, rb, jsonl_mode=False, http_status=st, wall_ms=ws * 1000.0)
        if st != 200:
            raise RuntimeError(f"Gemini ({model_id}) HTTP {st}: {rb.decode('utf-8', errors='replace')[:280]}")
        d = json.loads(rb.decode("utf-8"))
        cands = d.get("candidates") or []
        cand = cands[0] if cands else {}
        parts = (cand.get("content") or {}).get("parts") or []
        vis = "".join(str(p.get("text", "")) for p in parts if not p.get("thought")).strip()
        usage = d.get("usageMetadata") or {}
        return {
            "provider": provider,
            "model": model_id,
            "returned_model": d.get("modelVersion"),
            "system_fingerprint": None,
            "thinking_mode": "LOW",
            "reasoning_effort": "LOW",
            "max_tokens": eff_max,
            "route": rt,
            "wall_ms": round(ws * 1000.0, 2),
            "finish_reason": str(cand.get("finishReason") or ""),
            "content": vis,
            "prompt_sha256": p_hash,
            "raw_sha256": raw_sha,
            "raw_bytes": len(rb),
            "prompt_tokens": int(usage.get("promptTokenCount") or 0),
            "completion_tokens": int(usage.get("candidatesTokenCount") or 0),
            "reasoning_tokens": int(usage.get("thoughtsTokenCount") or 0),
        }

    if provider == "glm":
        key = os.environ.get("GLM_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GLM_API_KEY is missing")
        msgs_g: List[Dict[str, str]] = []
        if system_prompt:
            msgs_g.append({"role": "system", "content": system_prompt})
        msgs_g.append({"role": "user", "content": user_prompt})
        payload_z: Dict[str, Any] = {
            "model": model_id,
            "messages": msgs_g,
            "stream": False,
            "max_tokens": int(max_tokens),
            "thinking": {"type": thinking_mode},
            "response_format": {"type": "json_object"},
        }
        if thinking_mode == "disabled":
            payload_z["temperature"] = 0.0
        else:
            payload_z["reasoning_effort"] = reasoning_effort
        st, rb, rt, ws = http_request_direct_first(
            "POST",
            f"{GLM_BASE}/chat/completions",
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json.dumps(payload_z, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        raw_sha = persist_raw_bytes_safe(raw_path, rb, jsonl_mode=False, http_status=st, wall_ms=ws * 1000.0)
        if st != 200:
            raise RuntimeError(f"GLM ({model_id}) HTTP {st}: {rb.decode('utf-8', errors='replace')[:280]}")
        d = json.loads(rb.decode("utf-8"))
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = d.get("usage") or {}
        comp_det = usage.get("completion_tokens_details") or {}
        return {
            "provider": provider,
            "model": model_id,
            "returned_model": d.get("model"),
            "system_fingerprint": d.get("system_fingerprint"),
            "thinking_mode": thinking_mode,
            "reasoning_effort": reasoning_effort if thinking_mode != "disabled" else None,
            "max_tokens": int(max_tokens),
            "route": rt,
            "wall_ms": round(ws * 1000.0, 2),
            "finish_reason": str(ch.get("finish_reason") or ""),
            "content": str(msg.get("content") or "").strip(),
            "prompt_sha256": p_hash,
            "raw_sha256": raw_sha,
            "raw_bytes": len(rb),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": int(comp_det.get("reasoning_tokens") or 0),
        }

    raise ValueError(f"Unsupported provider: {provider!r}")

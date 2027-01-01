"""Unified CLI for VRULE (`vrule` / `python3 -m vrule`).

Subcommands:
- ``demo``        Run a 1-command live localhost 4-domain HTTP demo (zero Docker).
- ``live-seed``   Synthesize and evaluate a fresh arbitrary-seed workload live.
- ``serve``       Start the production-hardened pre-signing HTTP payment gate.
- ``verify``      Run the full 35/35 paper verification & integrity suite.
- ``keygen``      Generate an Ed25519 keypair for the independent D_OA domain.
- ``audit-rules`` Statically validate a JSON AST ruleset (zero eval()).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from vrule import __version__
from vrule.adapters import DryRunBankAdapter, FineractBankAdapter, WebhookBankAdapter
from vrule.demo import run_interactive_http_demo
from vrule.engine import GateConfig, PaymentGateEngine, load_canonical_dsl
from vrule.server import ServerSecurityConfig, create_http_server, generate_ephemeral_security_config
from vrule.storage import SQLiteStateStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cmd_demo(_args: argparse.Namespace) -> int:
    return run_interactive_http_demo()


def _cmd_verify(_args: argparse.Namespace) -> int:
    verifier = REPO_ROOT / "verify_all.py"
    res = subprocess.run([sys.executable, "-X", "utf8", str(verifier)], cwd=str(REPO_ROOT), check=False)
    return int(res.returncode)


def _cmd_live_seed(args: argparse.Namespace) -> int:
    script = REPO_ROOT / "run_live_demo.py"
    cmd = [sys.executable, "-X", "utf8", str(script), "--seed", str(args.seed)]
    if args.c_cap is not None:
        cmd.extend(["--c-cap", str(args.c_cap)])
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return int(res.returncode)


def _cmd_keygen(args: argparse.Namespace) -> int:
    dsl = load_canonical_dsl()
    priv_bytes, pub_bytes = dsl.generate_oa_keypair()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_path = out_dir / "oa_ed25519_private.hex"
    pub_path = out_dir / "oa_ed25519_public.b64"
    priv_path.write_text(priv_bytes.hex() + "\n", encoding="utf-8")
    try:
        os.chmod(priv_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600 on POSIX
    except OSError:
        pass
    pub_b64 = base64.b64encode(pub_bytes).decode("ascii")
    pub_path.write_text(pub_b64 + "\n", encoding="utf-8")
    print(f"Generated Ed25519 keypair in {out_dir}")
    print(f"  Private key (keep in D_OA only, chmod 0600): {priv_path.name}")
    print(f"  Public key  (load into VRULE Gate):          {pub_b64}")
    return 0


def _cmd_audit_rules(args: argparse.Namespace) -> int:
    dsl = load_canonical_dsl()
    path = Path(args.rules_file)
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_rules = data["rules"] if isinstance(data, dict) and "rules" in data else data
    if not isinstance(raw_rules, list):
        print("FAIL: rules file must contain a JSON list or an object with a 'rules' list")
        return 1
    engine = PaymentGateEngine()
    audit = engine.load_rules(raw_rules, include_day0_invariants=False)
    print(
        f"PASS: {audit['rule_count']} rules ({audit['total_ast_atoms']} typed AST atoms) "
        f"validated cleanly with zero eval()."
    )
    for item in audit["rules_audit"]:
        print(
            f"  - {item['rule_id']:32s} stage={item['stage']} atoms={item['atom_count']} "
            f"sha256={item['sha256'][:16]}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    erp_client_id = args.erp_client_id or os.environ.get("VRULE_ERP_CLIENT_ID", "erp-prod-01")
    erp_secret = args.erp_client_secret or os.environ.get("VRULE_ERP_CLIENT_SECRET", "")
    admin_token = args.admin_token or os.environ.get("VRULE_ADMIN_TOKEN", "")

    if args.dev_sandbox:
        ephemeral = generate_ephemeral_security_config(erp_client_id)
        sec = ServerSecurityConfig(
            erp_client_id=erp_client_id,
            erp_client_secret=erp_secret or ephemeral.erp_client_secret,
            admin_token=admin_token or ephemeral.admin_token,
            require_replay_nonce=args.require_replay_nonce,
        )
        print("[vrule] DEV SANDBOX MODE enabled (localhost testing only)")
        print(f"[vrule] Ephemeral X-ERP-Client-Id:     {sec.erp_client_id}")
        print(f"[vrule] Ephemeral X-ERP-Client-Secret: {sec.erp_client_secret}")
        print(f"[vrule] Ephemeral X-VRULE-Admin-Token: {sec.admin_token}")
    else:
        if len(erp_secret) < 16 or len(admin_token) < 16:
            print(
                "ERROR: Refusing to start without strong credentials.\n"
                "Set VRULE_ERP_CLIENT_SECRET and VRULE_ADMIN_TOKEN (>= 16 chars each), "
                "or pass --dev-sandbox for local testing.",
                file=sys.stderr,
            )
            return 2
        sec = ServerSecurityConfig(
            erp_client_id=erp_client_id,
            erp_client_secret=erp_secret,
            admin_token=admin_token,
            require_replay_nonce=args.require_replay_nonce,
        )

    store = SQLiteStateStore(args.state_db)
    cfg = GateConfig(
        window_sec=args.window_sec,
        c_cap=args.c_cap,
        c_cap_new_payee=args.c_cap_new_payee,
        tiered_cb_enabled=not args.flat_cap_only,
        l2_enabled=not args.disable_l2,
    )

    if args.bank_adapter == "fineract":
        fin_user = os.environ.get("FINERACT_USER", "")
        fin_pass = os.environ.get("FINERACT_PASSWORD", "")
        if not fin_user or not fin_pass:
            print("ERROR: Set FINERACT_USER and FINERACT_PASSWORD for fineract adapter", file=sys.stderr)
            return 2
        adapter = FineractBankAdapter(
            base_url=args.bank_url,
            username=fin_user,
            password=fin_pass,
            tenant=os.environ.get("FINERACT_TENANT", "default"),
            verify_tls=not args.insecure_sandbox_tls,
        )
    elif args.bank_adapter == "webhook":
        wh_secret = os.environ.get("VRULE_WEBHOOK_SECRET", "")
        if len(wh_secret) < 16:
            print("ERROR: Set VRULE_WEBHOOK_SECRET (>= 16 chars) for webhook adapter", file=sys.stderr)
            return 2
        adapter = WebhookBankAdapter(
            endpoint_url=args.bank_url,
            signing_secret=wh_secret,
            verify_tls=not args.insecure_sandbox_tls,
        )
    else:
        adapter = DryRunBankAdapter()

    oa_pub_bytes: bytes | None = None
    oa_pub_b64 = args.oa_public_key_b64 or os.environ.get("VRULE_OA_PUBLIC_KEY_B64", "").strip()
    if oa_pub_b64:
        oa_pub_bytes = base64.b64decode(oa_pub_b64)

    engine = PaymentGateEngine(
        oa_public_key_bytes=oa_pub_bytes,
        state_store=store,
        bank_adapter=adapter,
        config=cfg,
    )
    if args.rules_file:
        raw = json.loads(Path(args.rules_file).read_text(encoding="utf-8"))
        rules = raw["rules"] if isinstance(raw, dict) and "rules" in raw else raw
        engine.load_rules(rules, include_day0_invariants=True)

    server = create_http_server(host=args.host, port=args.port, engine=engine, security=sec)
    print(
        f"[vrule] Payment Gate v{__version__} listening on http://{args.host}:{args.port} "
        f"| adapter={adapter.name} | db={args.state_db} | c_cap={cfg.c_cap:,.0f}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vrule",
        description="VRULE: Pre-Signing Cross-Trust-Domain Payment Gate CLI",
    )
    p.add_argument("--version", action="version", version=f"vrule {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run a 1-command local end-to-end HTTP demo (zero Docker)").set_defaults(
        func=_cmd_demo
    )

    p_live = sub.add_parser(
        "live-seed",
        help="Synthesize & verify a fresh corporate payment stream with any random seed",
    )
    p_live.add_argument("--seed", type=int, default=999, help="Random seed (default: 999)")
    p_live.add_argument("--c-cap", type=float, default=None, help="Override L3 rolling 1h cap (USD)")
    p_live.set_defaults(func=_cmd_live_seed)

    sub.add_parser("verify", help="Run the full paper verification & SHA-256 integrity suite").set_defaults(
        func=_cmd_verify
    )

    p_kg = sub.add_parser("keygen", help="Generate an Ed25519 keypair for domain D_OA")
    p_kg.add_argument("--out-dir", default="./vrule_keys", help="Output directory")
    p_kg.set_defaults(func=_cmd_keygen)

    p_au = sub.add_parser("audit-rules", help="Statically validate a JSON AST ruleset (zero eval())")
    p_au.add_argument("rules_file", help="Path to JSON ruleset file")
    p_au.set_defaults(func=_cmd_audit_rules)

    p_srv = sub.add_parser("serve", help="Start the hardened VRULE HTTP Payment Gate")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=18100)
    p_srv.add_argument("--state-db", default="./data/vrule_gate_state.db")
    p_srv.add_argument("--rules-file", default="")
    p_srv.add_argument("--oa-public-key-b64", default="")
    p_srv.add_argument("--erp-client-id", default="")
    p_srv.add_argument("--erp-client-secret", default="")
    p_srv.add_argument("--admin-token", default="")
    p_srv.add_argument("--c-cap", type=float, default=250_000.0)
    p_srv.add_argument("--c-cap-new-payee", type=float, default=20_000.0)
    p_srv.add_argument("--window-sec", type=float, default=3600.0)
    p_srv.add_argument("--flat-cap-only", action="store_true")
    p_srv.add_argument("--disable-l2", action="store_true")
    p_srv.add_argument("--require-replay-nonce", action="store_true")
    p_srv.add_argument("--bank-adapter", choices=["dry_run", "fineract", "webhook"], default="dry_run")
    p_srv.add_argument("--bank-url", default="https://127.0.0.1:8443")
    p_srv.add_argument(
        "--insecure-sandbox-tls",
        action="store_true",
        help="Disable TLS verification ONLY for local self-signed bank sandboxes",
    )
    p_srv.add_argument(
        "--dev-sandbox",
        action="store_true",
        help="Generate ephemeral random credentials for local testing",
    )
    p_srv.set_defaults(func=_cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

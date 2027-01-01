"""VRULE: Pre-Signing Cross-Trust-Domain Payment Gate with Verified Rule Evolution.

Public Python package providing:
- Canonical zero-eval() typed AST rule evaluation (reusing phase5_clean/src/dsl_engine.py)
- Persistent SQLite (WAL) / in-memory rolling-window state store for L3 loss caps
- Hardened HTTP pre-signing payment gate server with mandatory admin auth
- Pluggable ERP & bank-signer adapters (dry-run, Apache Fineract, webhook)
- One-command CLI (`vrule demo`, `vrule serve`, `vrule verify`, `vrule keygen`, `vrule audit-rules`)
"""

from __future__ import annotations

__version__ = "1.1.0"

from vrule.adapters import (
    BankExecutionResult,
    BankSignerAdapter,
    DryRunBankAdapter,
    FineractBankAdapter,
    InMemoryBankLedgerAdapter,
    WebhookBankAdapter,
)
from vrule.engine import GateConfig, GateVerdict, PaymentGateEngine, load_canonical_dsl
from vrule.storage import MemoryStateStore, SQLiteStateStore, StateStore

__all__ = [
    "__version__",
    "BankExecutionResult",
    "BankSignerAdapter",
    "DryRunBankAdapter",
    "FineractBankAdapter",
    "GateConfig",
    "GateVerdict",
    "InMemoryBankLedgerAdapter",
    "MemoryStateStore",
    "PaymentGateEngine",
    "SQLiteStateStore",
    "StateStore",
    "WebhookBankAdapter",
    "load_canonical_dsl",
]

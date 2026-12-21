from __future__ import annotations

import importlib

import dojo_audit
from dojo_audit import cli


def test_version() -> None:
    assert dojo_audit.__version__ == "0.0.1"


def test_modules_importable() -> None:
    modules = [
        "dojo_audit.io",
        "dojo_audit.preflight",
        "dojo_audit.verdict",
        "dojo_audit.record",
        "dojo_audit.cli",
        "dojo_audit.synthetic",
        "dojo_audit.selftest",
        "dojo_audit.report",
        "dojo_audit.adapters",
        "dojo_audit.adapters.shortkit",
    ]
    for name in modules:
        mod = importlib.import_module(name)
        assert mod is not None


def test_cli_entrypoint_callable() -> None:
    assert callable(cli.main)

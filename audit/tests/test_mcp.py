from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import os
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from dojo_audit.adapters import shortkit, shortkit_mcp
from dojo_audit.cli import main
from dojo_audit.record import read_record
from dojo_audit.synthetic import make_demo


def _compare(a: Any, b: Any) -> None:
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            if key != "seconds":
                _compare(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            _compare(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    else:
        assert a == b


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_real_shortkit_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    mcp = pytest.importorskip("mcp")
    reference = shortkit.run_audit
    calls: list[Any] = []
    initialize = mcp.ClientSession.initialize
    servers: list[str] = []
    parameters = mcp.StdioServerParameters
    stages: list[Path] = []

    def observe_launch(**kwargs: Any) -> Any:
        assert kwargs["args"] == ["-I", "-m", "shortcut_detect.mcp_server"]
        stages.append(kwargs["cwd"])
        return parameters(**kwargs)

    async def observe_server(session: Any, *args: Any, **kwargs: Any) -> Any:
        info = await initialize(session, *args, **kwargs)
        servers.append(info.serverInfo.name)
        return info

    def observe(E: Any, A: Any, Y: Any, groups: Any, **kwargs: Any) -> dict[str, Any]:
        hashes = {}
        for key, value in zip(shortkit_mcp._PATHS, (E, A, Y, groups), strict=True):
            buf = io.BytesIO()
            np.save(buf, value, allow_pickle=False)
            hashes[key] = hashlib.sha256(buf.getvalue()).hexdigest()
        result = reference(E, A, Y, groups, **kwargs)
        calls.append((hashes, result))
        return result

    monkeypatch.setattr(shortkit, "run_audit", observe)
    monkeypatch.setattr(mcp.ClientSession, "initialize", observe_server)
    monkeypatch.setattr(mcp, "StdioServerParameters", observe_launch)
    for backend in ("native", "mcp") if seed != 1 else ("mcp", "native"):
        folder = tmp_path / backend
        args = ["audit", "--demo", "--backend", backend, "--seed", str(seed), "--out", str(folder)]
        assert main(args) == 0
        assert (folder / "report.html").is_file()
    native, external = [read_record(tmp_path / name / "record.json") for name in ("native", "mcp")]
    assert servers == ["ShortKit-ML"] * 5
    assert len(set(stages)) == 5 and not any(stage.exists() for stage in stages)
    assert native["selftest"]["ok"] and native["verdict"]["status"] == "failed"
    for key in ("command", "created_utc", "runtime"):
        del native[key], external[key]
    _compare(native, external)
    evidence = json.loads((tmp_path / "mcp" / "mcp.json").read_text(encoding="utf-8"))
    assert len(calls) == len(evidence["calls"]) == 5
    for (hashes, block), call in zip(calls, evidence["calls"], strict=True):
        assert hashes == call["inputs"]
        assert block["config"] == call["config"]
        for detector, row in zip(block["detectors"], call["result"]["detectors"], strict=True):
            _compare(detector, {key: row[key] for key in detector})
            for field in (
                "n",
                "n_groups",
                "fold_strata",
                "attribute_level",
                "n_inconsistent_groups",
            ):
                assert row[field] == block[field]


def _run() -> None:
    demo = make_demo()
    shortkit_mcp.LocalShortKit()(
        demo["E"],
        demo["A"],
        demo["Y"],
        demo["groups"],
        seed=0,
        n_permutations=5,
        n_permutations_probe=5,
    )


@pytest.mark.parametrize("case", ["timeout", "terminated", "error", "missing", "invalid"])
def test_failure_cleanup(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    pytest.importorskip("mcp")
    staged: list[Path] = []

    async def fixture(folder: Path, arguments: dict[str, Any]) -> tuple[dict[str, Any], str]:
        staged.append(folder)
        assert all(Path(arguments[k]).is_file() for k in shortkit_mcp._PATHS)
        if case == "timeout":
            await asyncio.sleep(1)
        if case == "terminated":
            raise EOFError("sensitive")
        if case == "error":
            return {"error": "sensitive"}, "fixture"
        return {"detectors": [] if case == "missing" else [{"detector": "invalid"}]}, "fixture"

    monkeypatch.setattr(shortkit_mcp, "_exchange", fixture)
    monkeypatch.setattr(shortkit_mcp, "_TIMEOUT", 0.1)
    with pytest.raises(ValueError, match="No result") as error:
        _run()
    assert "sensitive" not in str(error.value)
    assert staged and not staged[0].exists()


def test_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        if name == "mcp":
            raise PackageNotFoundError(name)
        return "0.2.1"

    monkeypatch.setattr(shortkit_mcp, "version", missing)
    with pytest.raises(ValueError, match="optional"):
        _run()


@pytest.mark.parametrize(
    "flag,payload", [(True, "{}"), (False, '{"error":"private"}'), (False, "null"), (False, "{")]
)
def test_protocol_and_application_errors(flag: bool, payload: str) -> None:
    with pytest.raises(ValueError):
        shortkit_mcp._decode(SimpleNamespace(isError=flag, structuredContent={"result": payload}))


@pytest.mark.skipif(os.name != "posix", reason="POSIX process check")
@pytest.mark.parametrize("delay", [0, 30])
def test_stdio_cleanup(delay: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp = pytest.importorskip("mcp")
    original = mcp.StdioServerParameters
    pid_file = tmp_path / "pid"
    monkeypatch.setenv("DOJO_TEST_SECRET", "fixture")

    def fixture(**kw: Any) -> Any:
        assert kw["args"] == ["-I", "-m", "shortcut_detect.mcp_server"]
        script = (
            "import os,time,pathlib; assert 'DOJO_TEST_SECRET' not in os.environ; "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep({delay})"
        )
        kw["args"] = ["-I", "-c", script]
        return original(**kw)

    monkeypatch.setattr(mcp, "StdioServerParameters", fixture)
    monkeypatch.setattr(shortkit_mcp, "_TIMEOUT", 1.5)
    with pytest.raises(ValueError, match="No result"):
        _run()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_reject_stale_output(tmp_path: Path) -> None:
    old = tmp_path / "record.json"
    old.write_text("keep")
    assert main(["audit", "--demo", "--backend", "mcp", "--out", str(tmp_path)]) == 1
    assert old.read_text() == "keep"


@pytest.mark.parametrize(
    "args",
    [
        ["--demo", "--alpha", "0.1"],
        ["--demo", "--backend", "https"],
        ["--embeddings", "file"],
        ["--demo", "--seed", "-1"],
    ],
)
def test_reject_config(args: list[str], tmp_path: Path) -> None:
    assert main(["audit", "--backend", "mcp", "--out", str(tmp_path), *args]) == 2
    assert not list(tmp_path.iterdir())


def test_discovery_contract() -> None:
    pytest.importorskip("mcp")
    tool = SimpleNamespace(
        name="run_audit",
        inputSchema={"properties": {"seed": {"type": "integer"}}},
        outputSchema={"properties": {"result": {"type": "string"}}},
    )
    with pytest.raises(ValueError):
        shortkit_mcp._check_tool([], {"seed": 0})
    with pytest.raises(ValueError):
        shortkit_mcp._check_tool([tool], {"seed": "bad"})
    tool.outputSchema = None
    with pytest.raises(ValueError):
        shortkit_mcp._check_tool([tool], {"seed": 0})


def test_wrong_shape() -> None:
    pytest.importorskip("mcp")
    demo = make_demo()
    with pytest.raises(ValueError):
        shortkit_mcp.LocalShortKit()(
            demo["E"],
            demo["A"],
            demo["Y"][:-1],
            demo["groups"],
            seed=0,
            n_permutations=10,
            n_permutations_probe=10,
        )

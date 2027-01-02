"""Exercise real SDK transport with recorded synthetic evidence only."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from dojo_audit.adapters import shortkit_mcp as client
from dojo_audit.cli import main
from dojo_audit.synthetic import make_demo


@pytest.mark.parametrize(
    "mode",
    [
        "repeat",
        "unsupported",
        "schema",
        "error",
        "raise",
        "partial",
        "missing",
        "invalid",
        "nonfinite",
        "mismatch",
        "exit",
        "timeout",
        "cancel",
    ],
)
def test_recorded_stdio(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mcp = pytest.importorskip("mcp")
    original = mcp.StdioServerParameters
    marker = tmp_path / "pid"
    called = tmp_path / "pid.called"
    server = Path(__file__).resolve().parent / "fixtures" / "mcp_replay.py"
    folders: list[Path] = []
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(key, "3")

    def fixture(**kw: Any) -> Any:
        assert kw["args"] == ["-I", "-m", "shortcut_detect.mcp_server"]
        folders.append(kw["cwd"])
        kw["args"] = ["-I", str(server), mode, str(marker)]
        return original(**kw)

    exchange = client._exchange

    async def cancel(folder: Path, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        task = asyncio.create_task(exchange(folder, args))
        while not called.exists() and not task.done():
            await asyncio.sleep(0.02)
        task.cancel()
        return await task

    monkeypatch.setattr(mcp, "StdioServerParameters", fixture)
    monkeypatch.setattr(client, "_TIMEOUT", 6 if mode == "timeout" else 20)
    if mode == "cancel":
        monkeypatch.setattr(client, "_exchange", cancel)
    demo = make_demo(0)
    adapter = client.LocalShortKit()

    def run() -> dict[str, Any]:
        return adapter(
            demo["E"],
            demo["A"],
            demo["Y"],
            demo["groups"],
            seed=0,
            n_permutations=200,
            n_permutations_probe=500,
        )

    if mode == "repeat":
        first = run()
        if os.name == "posix":
            with pytest.raises(ProcessLookupError):
                os.kill(int(marker.read_text()), 0)
        assert first == run()
        assert len(adapter.calls) == 2 and folders[0] != folders[1]
    elif mode == "nonfinite":
        out = tmp_path / "audit"
        args = ["audit", "--demo", "--backend", "mcp", "--skip-selftest", "--out", str(out)]
        assert main(args) == 1
        assert "No result" in capsys.readouterr().err
        assert not out.exists() or not list(out.iterdir())
    elif mode == "cancel":
        with pytest.raises(asyncio.CancelledError):
            run()
    else:
        message = {"timeout": "timed out", "invalid": "geometric", "mismatch": "seed"}.get(
            mode, "No result"
        )
        with pytest.raises(ValueError, match=message) as error:
            run()
        assert "private" not in str(error.value)
    assert called.exists() == (mode not in ("unsupported", "schema"))
    assert folders and all(not folder.exists() for folder in folders)
    assert mode == "repeat" or not adapter.calls
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)

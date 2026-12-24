from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, fields
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from dojo_audit.adapters import shortkit
from dojo_audit.io import sha256_file

_TIMEOUT = 300.0
_TOOL = "run_audit"
_PATHS = ("embeddings_path", "attribute_path", "task_path", "groups_path")
_PARAMS = ("n_permutations", "n_permutations_probe", "seed")


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Incompatible or incomplete ShortKit MCP evidence.")


def _check_tool(tools: list[Any], arguments: dict[str, Any]) -> None:
    from jsonschema import Draft202012Validator

    matches = [item for item in tools if item.name == _TOOL]
    _require(len(matches) == 1)
    schema = matches[0].inputSchema
    _require(set(arguments) <= schema["properties"].keys())
    _require(Draft202012Validator(schema).is_valid(arguments))
    output = matches[0].outputSchema
    _require(output is not None and output["properties"]["result"]["type"] == "string")


async def _exchange(folder: Path, arguments: dict[str, Any]) -> tuple[dict[str, Any], str]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
    env.update(HOME=str(folder), TMPDIR=str(folder), MPLCONFIGDIR=str(folder))
    server = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-m", "shortcut_detect.mcp_server"],
        env=env,
        cwd=folder,
    )
    with open(os.devnull, "w") as sink:
        async with stdio_client(server, errlog=sink) as streams, ClientSession(*streams) as session:
            info = await session.initialize()
            _require(info.serverInfo.name == "ShortKit-ML")
            _check_tool((await session.list_tools()).tools, arguments)
            reply = await session.call_tool(_TOOL, arguments)
            return _decode(reply), str(info.protocolVersion)


def _decode(reply: Any) -> dict[str, Any]:
    _require(not reply.isError and reply.structuredContent is not None)
    raw: dict[str, Any] = json.loads(reply.structuredContent["result"])
    _require(isinstance(raw, dict) and "error" not in raw)
    return raw


def _number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _audit_block(
    raw: dict[str, Any], config: dict[str, Any], sizes: Counter[str], labels: list[str]
) -> dict[str, Any]:
    rows = raw["detectors"]
    _require([r["detector"] for r in rows] == config["detectors"])
    _require(all(type(raw[k]) is int and raw[k] == config[k] for k in _PARAMS))
    _require(raw["group_sizes"] == dict(sizes) and raw["attribute_levels"] == labels)
    _require(raw["n"] == sum(sizes.values()) and raw["n_groups"] == len(labels))
    _require(raw["task_levels"] == ["0", "1"])
    shared = {k: rows[0][k] for k in ("fold_strata", "n_inconsistent_groups", "attribute_level")}
    _require(shared["attribute_level"] == "patient" and shared["n_inconsistent_groups"] == 0)
    _require(isinstance(shared["fold_strata"], str) and bool(shared["fold_strata"]))
    detectors = []
    for row in rows:
        _require(all(row[k] == v for k, v in shared.items()))
        _require(row["n"] == raw["n"] and row["n_groups"] == len(labels))
        name = row["detector"]
        primary = name == shortkit.PRIMARY
        repeated = name in ("probe", "frequency_topk")
        _require(row["n_repeats"] == (config["cv_repeats"] if repeated else 1))
        _require(
            row["n_permutations"] == config["n_permutations_probe" if primary else "n_permutations"]
        )
        _require(type(row["flag"]) is bool and isinstance(row["note"], str))
        _require(_number(row["seconds"]) and row["seconds"] >= 0)
        _require(_number(row["statistic"]) and _number(row["null_mean"]))
        _require(_number(row["p_value"]) and 0 <= row["p_value"] <= 1)
        _require(row["p_bh"] is None if primary else _number(row["p_bh"]) and 0 <= row["p_bh"] <= 1)
        _require(row["flag"] == (row["p_value" if primary else "p_bh"] < config["alpha"]))
        _require(_number(row["repeat_sd"]) if repeated else row["repeat_sd"] is None)
        for key in ("ci_low", "ci_high"):
            _require(row[key] is None if name == "statistical" else _number(row[key]))
        _require(_number(row["null_sd"]) if row["n_permutations"] > 1 else row["null_sd"] is None)
        _require(_number(row["z"]) if row["null_sd"] else row["z"] is None)
        if primary:
            for key in (
                "statistic",
                "ci_low",
                "ci_high",
                "null_mean",
                "null_sd",
                "p_value",
                "flag",
                "n_permutations",
            ):
                _require(raw["probe"][key] == row[key])
        detectors.append({f.name: row[f.name] for f in fields(shortkit.DetectorResult)})
    _require(raw["n_flagged"] == sum(r["flag"] for r in detectors))
    return dict(
        **shared,
        n=raw["n"],
        n_groups=raw["n_groups"],
        groups=labels,
        group_sizes=raw["group_sizes"],
        primary=shortkit.PRIMARY,
        alpha=config["alpha"],
        config=config,
        detectors=detectors,
    )


class LocalShortKit:
    """Call the installed ShortKit server for grouped DOJO synthetic fixtures only."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, E: np.ndarray, A: np.ndarray, Y: np.ndarray, groups: np.ndarray, **options: Any
    ) -> dict[str, Any]:
        if version("shortkit-ml") != "0.2.1":
            raise ValueError("The MCP demo requires ShortKit-ML 0.2.1.")
        try:
            version("mcp")
        except ImportError:
            raise ValueError("Install the optional dojo-audit[mcp] dependencies.") from None
        _require(set(_PARAMS) <= options.keys())
        params = {key: options[key] for key in _PARAMS}
        config = json.loads(json.dumps(asdict(shortkit.AuditConfig(**params))))
        _require(all(k in config and config[k] == v for k, v in options.items()))
        _require(all(type(v) is int and v >= (0 if k == "seed" else 1) for k, v in params.items()))
        _require(E.ndim == 2 and bool(np.isfinite(E).all()))
        _require(all(x is not None and x.shape == (len(E),) for x in (A, Y, groups)))
        _require(A.dtype.kind == groups.dtype.kind == "U" and Y.dtype.kind in "iu")
        sizes = Counter(f"Y={y},A={a}" for y, a in zip(Y, A, strict=True))
        with tempfile.TemporaryDirectory() as tmp:
            paths = {key: Path(tmp) / (key + ".npy") for key in _PATHS}
            for path, array in zip(paths.values(), (E, A, Y, groups), strict=True):
                np.save(path, array, allow_pickle=False)
            args = {**params, **{k: str(v) for k, v in paths.items()}}
            hashes = {k: sha256_file(path) for k, path in paths.items()}
            try:
                raw, protocol = asyncio.run(asyncio.wait_for(_exchange(Path(tmp), args), _TIMEOUT))
                block = _audit_block(raw, config, sizes, np.unique(A).tolist())
                json.dumps(raw, allow_nan=False)
            except asyncio.TimeoutError:
                raise ValueError("ShortKit MCP timed out. No result.") from None
            except Exception:
                raise ValueError(
                    "ShortKit MCP failed or returned incompatible evidence. No result."
                ) from None
        self.calls.append({"protocol": protocol, "inputs": hashes, "config": config, "result": raw})
        return block

    def write_evidence(self, record: dict[str, Any], folder: Path) -> None:
        """Preserve the original MCP responses separately from the replay record."""
        fingerprint = hashlib.sha256(
            json.dumps(record["config"], sort_keys=True).encode()
        ).hexdigest()
        evidence = {
            "adapter": "shortkit-mcp/1",
            "transport": "stdio",
            "tool": _TOOL,
            "sdk": version("mcp"),
            "evaluator": version("shortkit-ml"),
            "created_utc": record["created_utc"],
            "config_sha256": fingerprint,
            "calls": self.calls,
        }
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "mcp.json").write_text(
            json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8"
        )

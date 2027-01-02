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


class _InvalidEvidence(ValueError):
    pass


def _require(condition: bool, detail: str = "check the tool schema and request parameters") -> None:
    if not condition:
        raise _InvalidEvidence(
            f"Incompatible or incomplete ShortKit MCP evidence: {detail}. No result."
        )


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

    env = dict.fromkeys(
        (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ),
        str(shortkit.NUMERICAL_THREADS),
    )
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


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _decode(reply: Any) -> dict[str, Any]:
    _require(not reply.isError and isinstance(reply.structuredContent, dict), "tool failure")
    payload = reply.structuredContent.get("result")
    _require(isinstance(payload, str), "expected a JSON result string")
    raw: dict[str, Any] = json.loads(payload, object_pairs_hook=_unique_fields)
    _require(isinstance(raw, dict) and "error" not in raw, "server rejected the audit")
    return raw


def _number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _counts(data: dict[str, Any], **expected: int) -> None:
    for key, value in expected.items():
        _require(
            type(data.get(key)) is int and data[key] == value, f"invalid count or parameter {key}"
        )


def _validate_metrics(row: dict[str, Any], config: dict[str, Any]) -> None:
    name = row["detector"]
    primary = name == shortkit.PRIMARY
    repeated = name in ("probe", "frequency_topk")
    budget = config["n_permutations_probe" if primary else "n_permutations"]
    _counts(row, n_repeats=config["cv_repeats"] if repeated else 1, n_permutations=budget)
    _require(isinstance(row["note"], str), f"{name} note")
    _require(_number(row["seconds"]) and row["seconds"] >= 0, f"{name} seconds")
    upper = math.inf if name in ("geometric", "bias_direction") else 1.0
    for key in ("statistic", "null_mean", "ci_low", "ci_high"):
        value = row[key]
        if name == "statistical" and key.startswith("ci_"):
            _require(value is None, f"{name} unexpected interval")
        else:
            _require(_number(value) and 0 <= value <= upper, f"{name} {key} outside domain")
    if name != "statistical":
        _require(row["ci_low"] <= row["ci_high"], f"{name} reversed interval")
    for key, count in (("repeat_sd", row["n_repeats"]), ("null_sd", budget)):
        value = row[key]
        _require((_number(value) and value >= 0) if count > 1 else value is None, f"{name} {key}")
        if count > 1 and upper == 1.0:
            max_sample_sd = 0.5 * math.sqrt(count / (count - 1))
            _require(value <= max_sample_sd + 1e-12, f"{name} impossible {key}")
    if row["null_sd"]:
        z = (row["statistic"] - row["null_mean"]) / row["null_sd"]
        _require(
            _number(row["z"]) and math.isclose(row["z"], z, rel_tol=1e-9, abs_tol=1e-12),
            f"{name} inconsistent z",
        )
    else:
        _require(row["z"] is None, f"{name} unexpected z")
    p = row["p_value"]
    _require(_number(p) and 0 < p <= 1, f"{name} invalid p_value")
    rank = p * (budget + 1)
    _require(
        round(rank) >= 1 and math.isclose(rank, round(rank), rel_tol=0, abs_tol=1e-9),
        f"{name} off-grid permutation p_value",
    )
    q = row["p_bh"]
    _require(q is None if primary else _number(q) and 0 < q <= 1, f"{name} p_bh")
    _require(row["flag"] is ((p if primary else q) < config["alpha"]), f"{name} inconsistent flag")


def _audit_block(
    raw: dict[str, Any], config: dict[str, Any], sizes: Counter[str], labels: list[str]
) -> dict[str, Any]:
    try:
        return _validated_block(raw, config, sizes, labels)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError):
        raise _InvalidEvidence(
            "Incompatible or incomplete ShortKit MCP evidence: missing or malformed field. No result."
        ) from None


def _validated_block(
    raw: dict[str, Any], config: dict[str, Any], sizes: Counter[str], labels: list[str]
) -> dict[str, Any]:
    rows = raw["detectors"]
    _require(
        isinstance(rows, list) and [r["detector"] for r in rows] == config["detectors"],
        "unexpected detector list",
    )
    if "config" in raw:
        _require(
            json.dumps(raw["config"], sort_keys=True) == json.dumps(config, sort_keys=True),
            "inconsistent configuration",
        )
    _require(raw.get("alpha", config["alpha"]) == config["alpha"], "inconsistent alpha")
    _counts(raw, n=sum(sizes.values()), n_groups=len(labels), **{k: config[k] for k in _PARAMS})
    _require(
        raw["group_sizes"] == dict(sizes) and raw["attribute_levels"] == labels, "group composition"
    )
    _require(all(type(v) is int for v in raw["group_sizes"].values()), "group count types")
    _require(raw["task_levels"] == ["0", "1"])
    shared = {k: rows[0][k] for k in ("fold_strata", "n_inconsistent_groups", "attribute_level")}
    _require(shared["attribute_level"] == "patient" and shared["n_inconsistent_groups"] == 0)
    strata = "A,Y grouped" if min(sizes.values()) >= config["n_folds"] else "A grouped"
    _require(shared["fold_strata"] == strata, "invalid grouped folds")
    detectors = []
    for row in rows:
        _require(all(row[k] == v for k, v in shared.items()))
        _counts(row, n=raw["n"], n_groups=len(labels), n_inconsistent_groups=0)
        _validate_metrics(row, config)
        if row["detector"] == shortkit.PRIMARY:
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
                value = raw["probe"][key]
                _require(
                    type(value) is type(row[key]) and value == row[key], f"inconsistent probe {key}"
                )
        detectors.append({f.name: row[f.name] for f in fields(shortkit.DetectorResult)})
    _counts(raw, n_flagged=sum(r["flag"] for r in detectors))
    secondary = [r for r in detectors if r["detector"] != shortkit.PRIMARY]
    adjusted = shortkit.benjamini_hochberg(np.array([r["p_value"] for r in secondary]))
    for row, expected in zip(secondary, adjusted, strict=True):
        _require(
            math.isclose(row["p_bh"], expected, rel_tol=1e-9, abs_tol=1e-12),
            "inconsistent BH adjustment",
        )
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
            except _InvalidEvidence:
                raise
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

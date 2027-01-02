"""Protocol-free replay of the real 0.2.1 synthetic demo, Python 3.11.14, seed 0."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from dojo_audit.adapters import shortkit
from dojo_audit.adapters import shortkit_mcp as client
from dojo_audit.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "shortkit_demo_seed0.json"


@pytest.fixture
def call() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def replay(call: dict[str, Any]) -> dict[str, Any]:
    original = json.loads(FIXTURE.read_text(encoding="utf-8"))["result"]
    return client._audit_block(
        call["result"],
        call["config"],
        Counter(original["group_sizes"]),
        original["attribute_levels"],
    )


def test_recorded_demo(call: dict[str, Any]) -> None:
    block = replay(call)
    assert block["detectors"][3]["statistic"] > 1
    assert block["detectors"][2]["ci_high"] < block["detectors"][2]["statistic"]
    assert block["detectors"][1]["ci_low"] is None
    assert block["detectors"][0]["p_bh"] is None
    for before, after in zip(call["result"]["detectors"], block["detectors"], strict=True):
        assert {k: before[k] for k in after} == after


def test_bh_boundaries_and_monotonicity() -> None:
    p = np.array([1.0, 0.0, 0.9, 0.02])
    adjusted = shortkit.benjamini_hochberg(p)
    np.testing.assert_allclose(adjusted, [1.0, 0.0, 1.0, 0.04], rtol=1e-12, atol=0)
    assert np.all(np.diff(adjusted[np.argsort(p)]) >= 0)
    assert np.all((0 <= adjusted) & (adjusted <= 1))


def test_bh_unsorted_tied_secondaries(call: dict[str, Any]) -> None:
    rows = call["result"]["detectors"][1:]
    p = np.array([1, 1, 1, 6, 1]) / 201
    # Four tied minima share the rank-four adjustment. The largest p keeps rank five.
    expected = [5 / 804, 5 / 804, 5 / 804, 6 / 201, 5 / 804]
    np.testing.assert_allclose(shortkit.benjamini_hochberg(p), expected, rtol=1e-12, atol=0)
    for row, value, adjusted in zip(rows, p, expected, strict=True):
        assert row["p_value"] == value
        row["p_bh"] = adjusted
    replay(call)
    rows[0]["p_bh"] = 5 / 201
    with pytest.raises(ValueError, match="inconsistent BH adjustment"):
        replay(call)


def test_wrong_engine_stops_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "version", lambda name: "0.2.0")
    assert main(["audit", "--demo", "--backend", "mcp", "--out", str(tmp_path)]) == 1
    assert "requires ShortKit-ML 0.2.1" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_duplicate_keys() -> None:
    reply = SimpleNamespace(
        isError=False, structuredContent={"result": '{"probe":{"flag":0,"flag":true}}'}
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        client._decode(reply)


@pytest.mark.parametrize("case", ["stratification", "echo", "alpha", "impossible_sd"])
def test_consistency(call: dict[str, Any], case: str) -> None:
    raw = call["result"]
    if case == "stratification":
        for row in raw["detectors"]:
            row["fold_strata"] = "A grouped"
    elif case == "echo":
        raw["config"] = {**call["config"], "seed": False}
    elif case == "alpha":
        raw["alpha"] = 0.9
    else:
        raw["detectors"][0]["repeat_sd"] = 2.0
    with pytest.raises(ValueError):
        replay(call)


@pytest.mark.parametrize(
    ("position", "field", "bad"),
    [
        (0, "statistic", 1.2),
        (0, "ci_low", -0.1),
        (0, "ci_high", 0.5),
        (0, "null_mean", 1.01),
        (0, "null_sd", -0.5),
        (0, "repeat_sd", -0.1),
        (0, "statistic", True),
        (0, "p_value", 0.0),
        (0, "p_value", 0.001),
        (0, "z", 3.0),
        (0, "z", float("inf")),
        (0, "null_sd", None),
        (0, "n_permutations", 500.0),
        (0, "n", 600.0),
        (0, "n_inconsistent_groups", False),
        (1, "n_repeats", True),
        (1, "p_bh", 0.03),
        (1, "statistic", 1.1),
        (1, "repeat_sd", 0),
        (2, "statistic", -1.0),
        (3, "ci_high", -2.0),
        (4, "null_mean", 1.5),
        (5, "ci_high", None),
        (5, "flag", False),
        (5, "p_value", 1.1),
        (5, "statistic", float("nan")),
    ],
)
def test_corrupt_row(call: dict[str, Any], position: int, field: str, bad: Any) -> None:
    raw = call["result"]
    raw["detectors"][position][field] = bad
    if position == 0 and field in raw["probe"]:
        raw["probe"][field] = bad
    with pytest.raises(ValueError):
        replay(call)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("seed", 42),
        ("n", 600.0),
        ("n_groups", 2.0),
        ("n_flagged", 6.0),
        ("n_permutations", 201),
        ("n_permutations_probe", 200),
        ("attribute_levels", ["other"]),
    ],
)
def test_inconsistent_run(call: dict[str, Any], field: str, bad: Any) -> None:
    call["result"][field] = bad
    with pytest.raises(ValueError):
        replay(call)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "duplicate",
        "summary",
        "boolean",
        "strata",
        "count",
        "missing_ci",
        "schema",
        "group_type",
        "configuration",
    ],
)
def test_structural_corruption(call: dict[str, Any], case: str) -> None:
    raw = call["result"]
    rows = raw["detectors"]
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[-1] = rows[0]
    elif case == "summary":
        raw["probe"]["statistic"] = 0.1
    elif case == "boolean":
        raw["probe"]["flag"] = 1
    elif case == "strata":
        for row in rows:
            row["fold_strata"] = "ungrouped"
    elif case == "count":
        raw["group_sizes"][next(iter(raw["group_sizes"]))] += 1
    elif case == "group_type":
        k = next(iter(raw["group_sizes"]))
        raw["group_sizes"][k] = float(raw["group_sizes"][k])
    elif case == "missing_ci":
        del rows[0]["ci_high"]
    elif case == "configuration":
        raw["config"] = {**call["config"], "alpha": 0.2}
    else:
        raw["detectors"] = [None]
    with pytest.raises(ValueError):
        replay(call)

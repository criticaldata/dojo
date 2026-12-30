"""Optional behavior checks against the public SAIL package, using fixed toy rows."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest
import sail

CASES = {
    "separated": (12, [(0, 5)], 0.0, False),
    "half": (12, [(7, 9), (8, 9)], 0.5, False),
    "overlap_only": (12, [(7, 10)], 0.75, False),
    "timing_only": (9, [], 0.0, True),
    "tie": (10, [(10, 11)], 0.0, False),
    "unknown": (None, [], 0.0, None),
    "all_inputs": (9, [(7, 10)], 0.75, True),
}


def scenario(name: str) -> dict[str, Any]:
    """Run one deterministic SAIL case on a shared timeline in relative hours."""
    start, intervals, _, _ = CASES[name]
    frame = pd.DataFrame(
        {
            "signal": [1, 2, 1, 2],
            "dose": [0, 0, 1, 1],
            "end": [10] * 4,
            "window": [4] * 4,
            "start": [start] * 4,
            "component": [2, 1, 3, 2],
            "hidden": [1, 1, 2, 2],
            "total": [3, 2, 5, 4],
        }
    )
    extra: dict[str, Any] = {}
    if name == "all_inputs":
        extra = {
            "construction_spec": {
                "signal_col": "signal",
                "treatment_cols": ["dose"],
                "scoring_fn": lambda row: 10 if row.dose else row.signal,
            },
            "reconstruction_spec": {
                "total_col": "total",
                "component_cols": ["component"],
                "target_col": "hidden",
            },
            "persistence_auroc": 0.81,
            "full_state_auroc": 0.82,
            "margin": 0.02,
        }
    report = sail.check(
        frame,
        state_cols=["signal"],
        action_col="dose",
        window_col="window",
        timestamp_col="end",
        action_start_col="start",
        treatment_intervals=intervals,
        **extra,
    )
    result: dict[str, Any] = json.loads(report.to_json())
    return result


@pytest.mark.parametrize("name", CASES)
def test_sail_scenario(name: str) -> None:
    report = scenario(name)
    assert report["sail_version"] == "0.1.6"
    _, _, fraction, timing = CASES[name]
    findings = {item["category"]: item for item in report["findings"]}
    overlap = findings["temporal_overlap_leakage"]
    assert not overlap["inconclusive"]
    assert overlap["evidence"]["threshold"] == 0.5
    assert [r["overlap_fraction"] for r in overlap["evidence"]["records"]] == [fraction] * 4
    assert overlap["flagged"] is (name in {"overlap_only", "all_inputs"})
    order = findings["timing_violation_leakage"]
    assert order["flagged"] is (timing is True)
    assert order["inconclusive"] is (timing is None)
    assert order["evidence"]["n_missing"] == (4 if timing is None else 0)
    assert order["evidence"]["n_violations"] == (4 if timing else 0)
    if name == "all_inputs":
        construction = findings["construction_leakage_1a"]
        reconstruction = findings["reconstruction_leakage"]
        assert construction["flagged"] and construction["evidence"]["active_rows"] == 2
        assert reconstruction["flagged"] and reconstruction["evidence"]["max_abs_error"] == 0
        persistence = findings["persistence_dominance"]
        assert persistence["kind"] == "diagnostic" and persistence["flagged"]
        assert persistence["evidence"]["gap"] == pytest.approx(0.01)
        assert report["result"] == {
            "leakage_flagged": 4,
            "diagnostics_flagged": 1,
            "inconclusive": 0,
            "not_run": 0,
        }
    else:
        assert set(report["skipped"]) == {
            "construction_leakage",
            "reconstruction_leakage",
            "persistence_dominance",
        }
        assert report["result"] == {
            "leakage_flagged": int(name in {"overlap_only", "timing_only"}),
            "diagnostics_flagged": 0,
            "inconclusive": int(name == "unknown"),
            "not_run": 3,
        }

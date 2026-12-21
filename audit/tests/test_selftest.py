from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from dojo_audit.selftest import (
    BATTERY,
    FULL_SHAPE,
    QUICK_SHAPE,
    AuditFn,
    evaluate_selftest_rates,
    run_selftest,
)
from dojo_audit.synthetic import make_demo


def _signal_strength(E: np.ndarray, A: np.ndarray) -> float:
    mask = A == "group_1"
    diff = E[mask, 4:8].mean(axis=0) - E[~mask, 4:8].mean(axis=0)
    return float(np.mean(np.abs(diff)))


def _make_fake_audit_fn(
    *,
    threshold: float = 0.25,
    force_flag_by_call: dict[int, bool] | None = None,
    p_bh_value: float | None = None,
) -> AuditFn:
    calls = {"count": 0}

    def audit_fn(
        E: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
        groups: np.ndarray | None,
    ) -> dict[str, Any]:
        idx = calls["count"]
        calls["count"] += 1
        signal = _signal_strength(E, A)
        stat = min(0.99, 0.5 + 0.35 * signal)
        flag = signal >= threshold
        if force_flag_by_call and idx in force_flag_by_call:
            flag = force_flag_by_call[idx]
        p_val = 0.005 if flag else 0.42
        return {
            "n": len(Y),
            "n_groups": len(np.unique(A)),
            "groups": sorted(np.unique(A).tolist()),
            "group_sizes": {},
            "primary": "probe",
            "detectors": [
                {
                    "detector": "probe",
                    "statistic": stat,
                    "null_mean": 0.5,
                    "null_sd": 0.03,
                    "z": (stat - 0.5) / 0.03,
                    "p_value": p_val,
                    "p_bh": p_bh_value,
                    "flag": flag,
                    "ci_low": stat - 0.04,
                    "ci_high": min(1.0, stat + 0.04),
                    "note": "",
                }
            ],
        }

    return audit_fn


def test_battery_keys_ordering_and_demo_alignment() -> None:
    assert list(BATTERY.keys()) == [
        "planted_weak",
        "planted_medium",
        "planted_strong",
        "decoy",
    ]
    assert BATTERY["decoy"] == 0.0
    assert 0.0 < BATTERY["planted_weak"] < BATTERY["planted_medium"] < BATTERY["planted_strong"]
    demo = make_demo(seed=0)
    assert demo["meta"]["strength"] == BATTERY["planted_medium"]


def test_run_selftest_pass_and_schema() -> None:
    result = run_selftest(_make_fake_audit_fn(threshold=0.25), seed=0, quick=True)
    assert result["ok"] is True
    assert result["quick"] is True
    assert len(result["cases"]) == 4
    expected_keys = {
        "name",
        "strength",
        "expected_flag",
        "primary_flag",
        "statistic",
        "p_value",
        "p_bh",
        "correct",
    }
    by_name = {case["name"]: case for case in result["cases"]}
    for case in result["cases"]:
        assert set(case.keys()) == expected_keys
        assert case["p_bh"] is None
    assert by_name["decoy"]["expected_flag"] is False
    assert by_name["decoy"]["primary_flag"] is False
    assert by_name["decoy"]["correct"] is True
    assert by_name["planted_medium"]["primary_flag"] is True
    assert by_name["planted_strong"]["primary_flag"] is True
    assert (
        by_name["decoy"]["statistic"]
        < by_name["planted_weak"]["statistic"]
        < by_name["planted_medium"]["statistic"]
        < by_name["planted_strong"]["statistic"]
    )


def test_run_selftest_weak_miss_still_ok() -> None:
    result = run_selftest(
        _make_fake_audit_fn(force_flag_by_call={0: False, 1: True, 2: True, 3: False}),
        seed=0,
        quick=True,
    )
    by_name = {case["name"]: case for case in result["cases"]}
    assert by_name["planted_weak"]["correct"] is False
    assert result["ok"] is True


def test_run_selftest_fails_on_missed_medium_or_strong_or_decoy_fp() -> None:
    missed_medium = run_selftest(
        _make_fake_audit_fn(force_flag_by_call={0: True, 1: False, 2: True, 3: False}),
        seed=0,
    )
    assert missed_medium["ok"] is False

    missed_strong = run_selftest(
        _make_fake_audit_fn(force_flag_by_call={0: True, 1: True, 2: False, 3: False}),
        seed=0,
    )
    assert missed_strong["ok"] is False

    decoy_fp = run_selftest(
        _make_fake_audit_fn(force_flag_by_call={0: True, 1: True, 2: True, 3: True}),
        seed=0,
    )
    assert decoy_fp["ok"] is False


def test_run_selftest_handles_nan_p_bh_and_shapes() -> None:
    seen_shapes: list[tuple[int, int]] = []

    def recording_audit(
        E: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
        groups: np.ndarray | None,
    ) -> dict[str, Any]:
        seen_shapes.append((int(E.shape[0]), int(E.shape[1])))
        assert groups is not None
        return _make_fake_audit_fn(p_bh_value=float("nan"))(E, A, Y, groups)

    quick_res = run_selftest(recording_audit, seed=0, quick=True)
    assert all(shape == QUICK_SHAPE for shape in seen_shapes)
    assert all(case["p_bh"] is None for case in quick_res["cases"])
    assert json.dumps(quick_res, allow_nan=False)

    seen_shapes.clear()
    full_res = run_selftest(recording_audit, seed=0, quick=False)
    assert full_res["quick"] is False
    assert all(shape == FULL_SHAPE for shape in seen_shapes)


def test_run_selftest_determinism_and_missing_primary_error() -> None:
    r1 = run_selftest(_make_fake_audit_fn(), seed=5, quick=True)
    r2 = run_selftest(_make_fake_audit_fn(), seed=5, quick=True)
    assert r1 == r2

    def bad_audit(
        E: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
        groups: np.ndarray | None,
    ) -> dict[str, Any]:
        return {"primary": "probe", "detectors": [{"detector": "other", "flag": False}]}

    with pytest.raises(ValueError, match="primary detector"):
        run_selftest(bad_audit, seed=0, quick=True)


def test_evaluate_selftest_rates() -> None:
    summary = evaluate_selftest_rates(_make_fake_audit_fn(threshold=0.25), [0, 1, 2], quick=True)
    assert summary["quick"] is True
    assert summary["seeds"] == [0, 1, 2]
    assert summary["n_seeds"] == 3
    assert summary["ok_count"] == 3
    assert summary["ok_rate"] == 1.0
    by_name = {c["name"]: c for c in summary["cases"]}
    assert by_name["decoy"]["detection_rate"] == 0.0
    assert by_name["planted_medium"]["detection_rate"] == 1.0
    assert by_name["planted_strong"]["detection_rate"] == 1.0

    with pytest.raises(ValueError, match="seeds"):
        evaluate_selftest_rates(_make_fake_audit_fn(), [], quick=True)

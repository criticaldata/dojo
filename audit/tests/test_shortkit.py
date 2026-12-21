from __future__ import annotations

import base64
import json
import math

import numpy as np
from shortcut_detect.audit import AuditConfig, conditional_audit

from dojo_audit.adapters.shortkit import build_report_section, run_audit


def _make_small_audit_data(
    n: int = 80,
    d: int = 8,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    Y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    A = np.array(["GroupA" if (i // 2) % 2 == 0 else "GroupB" for i in range(n)])
    groups = np.array([f"PAT_{i // 2:03d}" for i in range(n)])
    E = rng.normal(size=(n, d)).astype(np.float32)
    E[:, 0] += 1.2 * (A == "GroupB").astype(np.float32)
    E[:, 1] += 0.8 * Y.astype(np.float32)
    return E, A, Y, groups


def _assert_float_matches(actual: float | None, raw: float) -> None:
    if math.isnan(raw) or math.isinf(raw):
        assert actual is None
    else:
        assert actual is not None
        assert math.isclose(actual, float(raw), rel_tol=0.0, abs_tol=0.0)


def test_run_audit_matches_conditional_audit_exact_numbers() -> None:
    E, A, Y, _ = _make_small_audit_data(n=80, d=8, seed=11)
    direct = conditional_audit(
        E,
        A,
        Y,
        config=AuditConfig(
            n_permutations=12,
            seed=3,
            alpha=0.05,
            n_folds=4,
            cv_repeats=2,
            n_bootstrap=20,
        ),
    )
    adapted = run_audit(
        E,
        A,
        Y,
        n_permutations=12,
        seed=3,
        alpha=0.05,
        n_folds=4,
        cv_repeats=2,
        n_bootstrap=20,
    )

    assert adapted["n"] == direct.n
    assert adapted["n_groups"] == direct.n_groups
    assert adapted["groups"] == direct.groups
    assert adapted["group_sizes"] == direct.group_sizes
    assert adapted["primary"] == "probe"
    assert adapted["alpha"] == 0.05
    assert adapted["n_inconsistent_groups"] == direct.n_inconsistent_groups
    assert adapted["attribute_level"] == direct.attribute_level
    assert len(adapted["detectors"]) == len(direct.results)

    by_name = {det["detector"]: det for det in adapted["detectors"]}
    for name, raw in direct.results.items():
        got = by_name[name]
        _assert_float_matches(got["statistic"], raw.statistic)
        _assert_float_matches(got["null_mean"], raw.null_mean)
        _assert_float_matches(got["null_sd"], raw.null_sd)
        _assert_float_matches(got["z"], raw.z)
        _assert_float_matches(got["p_value"], raw.p_value)
        _assert_float_matches(got["p_bh"], raw.p_bh)
        _assert_float_matches(got["ci_low"], raw.ci_low)
        _assert_float_matches(got["ci_high"], raw.ci_high)
        _assert_float_matches(got["repeat_sd"], raw.repeat_sd)
        assert got["flag"] is bool(raw.flag)
        assert got["n_permutations"] == raw.n_permutations
        assert got["n_repeats"] == raw.n_repeats

    assert by_name["probe"]["p_bh"] is None
    assert by_name["statistical"]["ci_low"] is None
    assert by_name["statistical"]["ci_high"] is None

    serialized = json.dumps(adapted, allow_nan=False)
    roundtrip = json.loads(serialized)
    assert roundtrip["primary"] == "probe"


def test_run_audit_with_groups_and_inconsistent_patient() -> None:
    E, A, Y, groups = _make_small_audit_data(n=80, d=8, seed=19)
    A_mixed = A.copy()
    A_mixed[0] = "GroupA"
    A_mixed[1] = "GroupB"

    direct = conditional_audit(
        E,
        A_mixed,
        Y,
        config=AuditConfig(
            n_permutations=10,
            seed=5,
            alpha=0.05,
            n_folds=4,
            cv_repeats=2,
            n_bootstrap=20,
        ),
        groups=groups,
    )
    adapted = run_audit(
        E,
        A_mixed,
        Y,
        groups=groups,
        n_permutations=10,
        seed=5,
        alpha=0.05,
        n_folds=4,
        cv_repeats=2,
        n_bootstrap=20,
    )

    assert adapted["attribute_level"] == "patient"
    assert adapted["n_inconsistent_groups"] == 1
    assert adapted["n_inconsistent_groups"] == direct.n_inconsistent_groups
    by_name = {det["detector"]: det for det in adapted["detectors"]}
    _assert_float_matches(by_name["probe"]["statistic"], direct.results["probe"].statistic)
    _assert_float_matches(by_name["probe"]["p_value"], direct.results["probe"].p_value)

    json.dumps(adapted, allow_nan=False)


def test_run_audit_accepts_string_binary_labels() -> None:
    E, A, Y, _ = _make_small_audit_data(n=80, d=8, seed=23)
    Y_str = np.where(Y == 1, "yes", "no")
    adapted = run_audit(
        E,
        A,
        Y_str,
        n_permutations=8,
        seed=0,
        n_folds=4,
        cv_repeats=1,
        n_bootstrap=0,
    )
    assert adapted["n"] == 80
    assert len(adapted["detectors"]) == 6
    json.dumps(adapted, allow_nan=False)


def test_build_report_section_and_minimal_audit_dict() -> None:
    E, A, Y, groups = _make_small_audit_data(n=80, d=8, seed=29)
    adapted = run_audit(
        E,
        A,
        Y,
        groups=groups,
        n_permutations=10,
        seed=0,
        n_folds=4,
        cv_repeats=2,
        n_bootstrap=20,
    )
    section = build_report_section(adapted, attribute="race", task="pleural effusion")

    assert set(section.keys()) == {"summary", "figure_png_b64", "headers", "rows", "labels"}
    assert "race" in section["summary"]
    assert "pleural effusion" in section["summary"]
    assert "\u2014" not in section["summary"]
    assert "nan" not in section["summary"].lower()

    png_bytes = base64.b64decode(section["figure_png_b64"])
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(section["rows"]) == 6
    assert all(len(row) == len(section["headers"]) for row in section["rows"])
    assert "probe" in section["labels"]

    minimal_audit = {
        "n": 80,
        "n_groups": 2,
        "groups": ["GroupA", "GroupB"],
        "group_sizes": {"Y=0,A=GroupA": 20, "Y=0,A=GroupB": 20, "Y=1,A=GroupA": 20, "Y=1,A=GroupB": 20},
        "primary": "probe",
        "detectors": [
            {
                "detector": "probe",
                "statistic": 0.72,
                "null_mean": 0.50,
                "null_sd": 0.04,
                "z": 5.5,
                "p_value": 0.01,
                "p_bh": None,
                "flag": True,
                "ci_low": 0.65,
                "ci_high": 0.79,
                "note": "",
            }
        ],
    }
    minimal_section = build_report_section(minimal_audit, attribute="race", task="pleural effusion")
    assert "race" in minimal_section["summary"]
    assert base64.b64decode(minimal_section["figure_png_b64"]).startswith(b"\x89PNG\r\n\x1a\n")

    empty_section = build_report_section({"detectors": []}, attribute="race", task="pleural effusion")
    assert empty_section["figure_png_b64"] == ""
    assert empty_section["rows"] == []
    assert "did not run" in empty_section["summary"]

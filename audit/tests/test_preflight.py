from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from dojo_audit.preflight import apply_patient_majority, run_preflight

_VALID_SHA = "a" * 64


def _make_valid_inputs(
    n: int = 500,
    d: int = 8,
    *,
    with_groups: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, str]]:
    rng = np.random.default_rng(0)
    E = rng.normal(size=(n, d)).astype(np.float32)
    Y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    half = n // 2
    A = np.array(["GroupA"] * half + ["GroupB"] * (n - half))
    groups = None
    if with_groups:
        groups = np.array([f"PAT_{i // 2:04d}" for i in range(n)])
        if half % 2 == 1:
            A[half] = "GroupA"
    fingerprints = {
        "embeddings": _VALID_SHA,
        "labels": "b" * 64,
        "attribute": "c" * 64,
    }
    if with_groups:
        fingerprints["groups"] = "d" * 64
    return E, Y, A, groups, fingerprints


def _find_check(result: dict[str, Any], name: str) -> dict[str, str]:
    for check in result["checks"]:
        if check["name"] == name:
            return dict(check)
    raise AssertionError(f"Check '{name}' not found in {result['checks']}")


def test_preflight_all_pass() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    ids = {name: np.arange(len(Y)) for name in fps}
    result = run_preflight(E, Y, A, groups=groups, fingerprints=fps, row_ids=ids)
    assert result["ok"] is True
    assert len(result["checks"]) == 12
    assert all(check["status"] == "pass" for check in result["checks"])


def test_shapes_agree_pass_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    ok_res = run_preflight(E, Y, A, groups=groups, fingerprints=fps)
    assert _find_check(ok_res, "shapes_agree")["status"] == "pass"

    bad_1d = run_preflight(np.zeros(500), Y, A, groups=groups, fingerprints=fps)
    assert bad_1d["ok"] is False
    assert _find_check(bad_1d, "shapes_agree")["status"] == "fail"

    bad_len = run_preflight(E, Y[:-1], A, groups=groups, fingerprints=fps)
    assert bad_len["ok"] is False
    assert _find_check(bad_len, "shapes_agree")["status"] == "fail"

    bad_grp = run_preflight(E, Y, A, groups=groups[:-2] if groups is not None else None)
    assert bad_grp["ok"] is False
    assert _find_check(bad_grp, "shapes_agree")["status"] == "fail"


def test_no_missing_values_pass_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    ok_res = run_preflight(E, Y, A, groups=groups, fingerprints=fps)
    assert _find_check(ok_res, "no_missing_values")["status"] == "pass"

    E_nan = E.copy()
    E_nan[0, 0] = np.nan
    res_e = run_preflight(E_nan, Y, A, groups=groups, fingerprints=fps)
    assert res_e["ok"] is False
    assert _find_check(res_e, "no_missing_values")["status"] == "fail"

    A_empty = A.copy()
    A_empty[1] = "   "
    res_a = run_preflight(E, Y, A_empty, groups=groups, fingerprints=fps)
    assert res_a["ok"] is False
    assert _find_check(res_a, "no_missing_values")["status"] == "fail"

    Y_obj = Y.astype(object)
    Y_obj[2] = None
    res_y = run_preflight(E, Y_obj, A, groups=groups, fingerprints=fps)
    assert res_y["ok"] is False
    assert _find_check(res_y, "no_missing_values")["status"] == "fail"

    assert groups is not None
    G_obj = groups.astype(object)
    G_obj[3] = np.nan
    res_g = run_preflight(E, Y, A, groups=G_obj, fingerprints=fps)
    assert res_g["ok"] is False
    assert _find_check(res_g, "no_missing_values")["status"] == "fail"


def test_embeddings_finite_pass_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    assert _find_check(run_preflight(E, Y, A, groups=groups, fingerprints=fps), "embeddings_finite")[
        "status"
    ] == "pass"

    E_inf = E.copy()
    E_inf[5, 2] = np.inf
    res_inf = run_preflight(E_inf, Y, A, groups=groups, fingerprints=fps)
    assert res_inf["ok"] is False
    assert _find_check(res_inf, "embeddings_finite")["status"] == "fail"
    assert _find_check(res_inf, "no_missing_values")["status"] == "pass"


def test_labels_binary_pass_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    assert _find_check(run_preflight(E, Y, A, groups=groups, fingerprints=fps), "labels_binary")[
        "status"
    ] == "pass"

    Y_bool = Y.astype(bool)
    assert _find_check(run_preflight(E, Y_bool, A, groups=groups, fingerprints=fps), "labels_binary")[
        "status"
    ] == "pass"

    Y_one = np.zeros_like(Y)
    res_one = run_preflight(E, Y_one, A, groups=groups, fingerprints=fps)
    assert res_one["ok"] is False
    assert _find_check(res_one, "labels_binary")["status"] == "fail"

    Y_three = np.array([i % 3 for i in range(len(Y))], dtype=np.int64)
    res_three = run_preflight(E, Y_three, A, groups=groups, fingerprints=fps)
    assert res_three["ok"] is False
    assert _find_check(res_three, "labels_binary")["status"] == "fail"


def test_attribute_groups_pass_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    assert _find_check(run_preflight(E, Y, A, groups=groups, fingerprints=fps), "attribute_groups")[
        "status"
    ] == "pass"

    A_single = np.array(["OnlyGroup"] * len(A))
    res = run_preflight(E, Y, A_single, groups=groups, fingerprints=fps)
    assert res["ok"] is False
    assert _find_check(res, "attribute_groups")["status"] == "fail"


def test_group_sizes_pass_warn_and_fail() -> None:
    E, Y, A, _, fps = _make_valid_inputs(n=500, with_groups=False)
    assert _find_check(run_preflight(E, Y, A, fingerprints=fps), "group_sizes")["status"] == "pass"

    A_warn = np.array(["GroupA"] * 40 + ["GroupB"] * 460)
    res_warn = run_preflight(E, Y, A_warn, fingerprints=fps)
    assert res_warn["ok"] is True
    assert _find_check(res_warn, "group_sizes")["status"] == "warn"

    A_fail = np.array(["GroupA"] * 29 + ["GroupB"] * 471)
    res_fail = run_preflight(E, Y, A_fail, fingerprints=fps)
    assert res_fail["ok"] is False
    assert _find_check(res_fail, "group_sizes")["status"] == "fail"


def test_sample_size_pass_warn_and_fail() -> None:
    E_pass, Y_pass, A_pass, _, fps = _make_valid_inputs(n=500, with_groups=False)
    assert _find_check(run_preflight(E_pass, Y_pass, A_pass, fingerprints=fps), "sample_size")[
        "status"
    ] == "pass"

    E_warn, Y_warn, A_warn, _, fps_warn = _make_valid_inputs(n=300, with_groups=False)
    res_warn = run_preflight(E_warn, Y_warn, A_warn, fingerprints=fps_warn)
    assert res_warn["ok"] is True
    assert _find_check(res_warn, "sample_size")["status"] == "warn"

    E_fail, Y_fail, A_fail, _, fps_fail = _make_valid_inputs(n=150, with_groups=False)
    res_fail = run_preflight(E_fail, Y_fail, A_fail, fingerprints=fps_fail)
    assert res_fail["ok"] is False
    assert _find_check(res_fail, "sample_size")["status"] == "fail"


def test_patient_consistency_pass_warn_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    assert groups is not None

    res_none = run_preflight(E, Y, A, groups=None, fingerprints=None)
    assert _find_check(res_none, "patient_consistency")["status"] == "pass"

    res_ok = run_preflight(E, Y, A, groups=groups, fingerprints=fps)
    assert _find_check(res_ok, "patient_consistency")["status"] == "pass"

    A_mixed = A.copy()
    A_mixed[0] = "GroupA"
    A_mixed[1] = "GroupB"
    res_warn = run_preflight(E, Y, A_mixed, groups=groups, fingerprints=fps)
    assert res_warn["ok"] is True
    check_warn = _find_check(res_warn, "patient_consistency")
    assert check_warn["status"] == "warn"
    assert "majority vote" in check_warn["detail"]

    res_bad = run_preflight(E, Y, A, groups=groups[:-1], fingerprints=fps)
    assert res_bad["ok"] is False
    assert _find_check(res_bad, "patient_consistency")["status"] == "fail"


def test_file_fingerprints_pass_and_fail() -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    assert _find_check(run_preflight(E, Y, A, groups=groups, fingerprints=fps), "file_fingerprints")[
        "status"
    ] == "pass"

    res_synth = run_preflight(E, Y, A, groups=groups, fingerprints=None)
    assert res_synth["ok"] is True
    assert _find_check(res_synth, "file_fingerprints")["status"] == "pass"
    assert "Synthetic" in _find_check(res_synth, "file_fingerprints")["detail"]

    res_empty = run_preflight(E, Y, A, groups=groups, fingerprints={})
    assert res_empty["ok"] is False
    assert _find_check(res_empty, "file_fingerprints")["status"] == "fail"

    bad_fps = dict(fps)
    bad_fps["embeddings"] = "not-a-valid-sha256"
    res_bad = run_preflight(E, Y, A, groups=groups, fingerprints=bad_fps)
    assert res_bad["ok"] is False
    assert _find_check(res_bad, "file_fingerprints")["status"] == "fail"


def test_apply_patient_majority() -> None:
    A = np.array(["GroupA", "GroupA", "GroupB", "GroupB", "GroupA", "GroupB"])
    groups = np.array(["P1", "P1", "P1", "P2", "P2", "P2"])
    harmonized, n_inconsistent = apply_patient_majority(A, groups)
    assert n_inconsistent == 2
    np.testing.assert_array_equal(
        harmonized,
        np.array(["GroupA", "GroupA", "GroupA", "GroupB", "GroupB", "GroupB"]),
    )

    consistent_a = np.array(["GroupA", "GroupA", "GroupB", "GroupB"])
    consistent_g = np.array(["P1", "P1", "P2", "P2"])
    out_ok, n_ok = apply_patient_majority(consistent_a, consistent_g)
    assert n_ok == 0
    np.testing.assert_array_equal(out_ok, consistent_a)

    tie_a = np.array(["GroupB", "GroupA"], dtype=object)
    tie_g = np.array(["P1", "P1"])
    out_tie, n_tie = apply_patient_majority(tie_a, tie_g)
    assert n_tie == 1
    assert list(out_tie) == ["GroupA", "GroupA"]

    with pytest.raises(ValueError, match="lengths disagree"):
        apply_patient_majority(np.array(["A", "B"]), np.array(["P1"]))


def test_preflight_fails_when_patient_majority_collapses_groups() -> None:
    rng = np.random.default_rng(7)
    n = 240
    E = rng.normal(size=(n, 8)).astype(np.float32)
    Y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    G = np.repeat([f"PAT_{i:03d}" for i in range(80)], 3)
    A_collapse = np.tile(["GroupA", "GroupA", "GroupB"], 80)

    res_collapse = run_preflight(E, Y, A_collapse, groups=G)
    assert res_collapse["ok"] is False
    assert _find_check(res_collapse, "patient_consistency")["status"] == "warn"
    attr_check = _find_check(res_collapse, "attribute_groups")
    assert attr_check["status"] == "fail"
    assert "majority vote" in attr_check["detail"]

    A_shrink = np.array(["GroupA"] * 180 + ["GroupB"] * 60)
    for pat_idx in range(60, 72):
        start = pat_idx * 3
        A_shrink[start] = "GroupA"
        A_shrink[start + 1] = "GroupA"
        A_shrink[start + 2] = "GroupB"
    res_shrink = run_preflight(E, Y, A_shrink, groups=G)
    assert res_shrink["ok"] is False
    assert _find_check(res_shrink, "patient_consistency")["status"] == "warn"
    size_check = _find_check(res_shrink, "group_sizes")
    assert size_check["status"] == "fail"
    assert "majority vote" in size_check["detail"]


def test_patient_count_must_support_configured_folds() -> None:
    E, Y, A, _, _ = _make_valid_inputs(n=600)
    groups = np.repeat(np.arange(4), 150)
    result = run_preflight(E, Y, A, groups)
    assert not result["ok"]
    assert _find_check(result, "patient_folds")["status"] == "fail"
    assert run_preflight(E, Y, A, groups, n_folds=4)["ok"]


@pytest.mark.parametrize("grouped", [False, True])
def test_no_exchangeable_attribute_values(grouped: bool) -> None:
    E, Y, _, _, _ = _make_valid_inputs(n=600)
    groups = np.arange(600) if grouped else None
    result = run_preflight(E, Y, Y.copy(), groups)
    assert not result["ok"]
    assert _find_check(result, "conditional_overlap")["status"] == "fail"
    partial = Y.copy()
    partial[:100] = 1
    assert run_preflight(E, Y, partial, groups)["ok"]


def test_exchangeability_uses_patient_label_patterns_after_majority() -> None:
    E, _, _, _, _ = _make_valid_inputs(n=600)
    groups = np.repeat(np.arange(200), 3)
    Y = np.tile([0, 0, 0, 0, 1, 1], 100)
    A = np.tile(["a", "a", "b", "b", "b", "b"], 100)
    result = run_preflight(E, Y, A, groups)
    assert _find_check(result, "conditional_overlap")["status"] == "fail"
    A[:3] = "b"
    assert run_preflight(E, Y, A, groups)["ok"]


@pytest.mark.parametrize("role", ["labels", "attribute", "groups"])
def test_alignment_checks_every_metadata_input(role: str) -> None:
    E, Y, A, groups, fps = _make_valid_inputs()
    ids = {name: np.arange(len(Y)) for name in fps}
    ids[role] = ids[role][::-1]
    result = run_preflight(E, Y, A, groups, row_ids=ids)
    assert not result["ok"]
    assert role in _find_check(result, "row_alignment")["detail"]

from __future__ import annotations

import copy
import json
import tracemalloc
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from dojo_audit.record import (
    REQUIRED_TOP_LEVEL_KEYS,
    SCHEMA_VERSION,
    build_record,
    collect_environment,
    compare_records,
    measure_runtime,
    read_record,
    write_record,
)
from dojo_audit.verdict import LIMITATIONS, decide

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "example_record.json"


def _sample_record() -> dict[str, Any]:
    preflight = {
        "ok": True,
        "checks": [{"name": "shapes_agree", "status": "pass", "detail": "Shapes match."}],
    }
    selftest = {
        "ok": True,
        "quick": True,
        "cases": [
            {
                "name": "planted_medium",
                "strength": 0.8,
                "expected_flag": True,
                "primary_flag": True,
                "statistic": 0.78,
                "p_value": 0.005,
                "p_bh": None,
                "correct": True,
            },
            {
                "name": "decoy",
                "strength": 0.0,
                "expected_flag": False,
                "primary_flag": False,
                "statistic": 0.50,
                "p_value": 0.45,
                "p_bh": None,
                "correct": True,
            },
        ],
    }
    audit = {
        "n": 600,
        "n_groups": 2,
        "groups": ["A", "B"],
        "group_sizes": {"Y=0,A=A": 150, "Y=0,A=B": 150, "Y=1,A=A": 150, "Y=1,A=B": 150},
        "primary": "probe",
        "alpha": 0.05,
        "detectors": [
            {
                "detector": "probe",
                "statistic": 0.78,
                "null_mean": 0.50,
                "null_sd": 0.03,
                "z": 9.33,
                "p_value": 0.005,
                "p_bh": None,
                "flag": True,
                "ci_low": 0.74,
                "ci_high": 0.82,
                "note": "",
            },
            {
                "detector": "statistical",
                "statistic": 0.42,
                "null_mean": 0.08,
                "null_sd": 0.04,
                "z": 8.5,
                "p_value": 0.005,
                "p_bh": 0.0125,
                "flag": True,
                "ci_low": None,
                "ci_high": None,
                "note": "",
            },
        ],
    }
    verdict = decide(preflight, selftest, audit)
    return build_record(
        command="dojo audit --demo --quick --out results/demo",
        inputs={
            "task": "pleural effusion",
            "attribute_name": "race",
            "embeddings": {"path": None, "sha256": None, "shape": [600, 64]},
            "labels": {"path": None, "sha256": None, "n": 600},
            "attribute": {
                "path": None,
                "sha256": None,
                "n": 600,
                "groups": {"A": 300, "B": 300},
            },
            "groups": {"path": None, "sha256": None, "n_patients": 200},
            "synthetic": {
                "strength": 0.8,
                "kind": "planted",
                "seed": 0,
                "description": "Synthetic data with a medium planted shortcut.",
            },
        },
        config={"seed": 0, "n_permutations": 200, "alpha": 0.05},
        preflight=preflight,
        selftest=selftest,
        audit=audit,
        verdict=verdict,
        runtime={"seconds": 1.25, "peak_memory_mb": 32.0},
    )


def test_collect_environment_keys_and_missing_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    env = collect_environment()
    assert set(env.keys()) == {
        "python",
        "platform",
        "dojo_audit",
        "shortkit_ml",
        "numpy",
        "torch",
    }
    assert isinstance(env["python"], str) and env["python"]
    assert isinstance(env["platform"], str) and env["platform"]
    assert env["dojo_audit"] == "0.0.1"

    real_version = metadata.version

    def fake_version(name: str) -> str:
        if name == "torch":
            raise metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(metadata, "version", fake_version)
    env_no_torch = collect_environment()
    assert env_no_torch["torch"] is None
    assert env_no_torch["numpy"] is not None


def test_build_record_schema_completeness() -> None:
    record = _sample_record()
    assert tuple(record.keys()) == REQUIRED_TOP_LEVEL_KEYS
    assert record["schema_version"] == SCHEMA_VERSION
    assert record["dojo_version"] == "0.0.1"
    assert record["limitations"] == list(LIMITATIONS)
    parsed_dt = datetime.fromisoformat(record["created_utc"].replace("Z", "+00:00"))
    assert parsed_dt.tzinfo is not None


def test_write_and_read_record_roundtrip(tmp_path: Path) -> None:
    record = _sample_record()
    out_path = tmp_path / "nested" / "dir" / "record.json"
    written = write_record(record, out_path)
    assert written == out_path
    text = out_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "\n  \"schema_version\": \"0.1\"" in text

    loaded = read_record(out_path)
    assert loaded == record


def test_write_record_rejects_nan_and_inf(tmp_path: Path) -> None:
    bad_nan = _sample_record()
    bad_nan["audit"]["detectors"][0]["p_bh"] = float("nan")
    nan_path = tmp_path / "nan_record.json"
    with pytest.raises(ValueError):
        write_record(bad_nan, nan_path)
    assert not nan_path.exists()

    bad_inf = _sample_record()
    bad_inf["runtime"]["seconds"] = float("inf")
    inf_path = tmp_path / "inf_record.json"
    with pytest.raises(ValueError):
        write_record(bad_inf, inf_path)
    assert not inf_path.exists()


def test_read_record_validation_errors(tmp_path: Path) -> None:
    wrong_version = _sample_record()
    wrong_version["schema_version"] = "0.2"
    p1 = tmp_path / "bad_version.json"
    p1.write_text(json.dumps(wrong_version), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        read_record(p1)

    missing_keys = _sample_record()
    del missing_keys["limitations"]
    del missing_keys["runtime"]
    p2 = tmp_path / "missing_keys.json"
    p2.write_text(json.dumps(missing_keys), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required top-level keys"):
        read_record(p2)

    p3 = tmp_path / "list.json"
    p3.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level object"):
        read_record(p3)

    p4 = tmp_path / "raw_nan.json"
    p4.write_text('{"schema_version": "0.1", "runtime": {"seconds": NaN}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        read_record(p4)


def test_example_record_fixture_is_valid() -> None:
    text = FIXTURE_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in text
    assert "NaN" not in text
    record = read_record(FIXTURE_PATH)
    assert record["schema_version"] == "0.1"
    assert record["limitations"] == list(LIMITATIONS)
    inputs = record["inputs"]
    assert set(inputs.keys()) == {
        "task",
        "attribute_name",
        "embeddings",
        "labels",
        "attribute",
        "groups",
        "synthetic",
    }
    assert set(inputs["embeddings"].keys()) == {"path", "sha256", "shape"}
    assert set(inputs["labels"].keys()) == {"path", "sha256", "n"}
    assert set(inputs["attribute"].keys()) == {"path", "sha256", "n", "groups"}
    assert isinstance(inputs["attribute"]["groups"], dict)
    assert set(inputs["groups"].keys()) == {"path", "sha256", "n_patients"}
    assert set(inputs["synthetic"].keys()) == {"strength", "kind", "seed", "description"}
    detectors = {d["detector"]: d for d in record["audit"]["detectors"]}
    assert set(detectors.keys()) == {
        "probe",
        "statistical",
        "geometric",
        "bias_direction",
        "hbac_nmi",
        "frequency_topk",
    }
    assert detectors["probe"]["p_bh"] is None
    assert detectors["statistical"]["ci_low"] is None
    assert detectors["statistical"]["ci_high"] is None

    recomputed = decide(
        record["preflight"],
        record["selftest"],
        record["audit"],
        population="synthetic demo cohort (n=600)",
        data_source="synthetic demo dataset",
        code_version=record["dojo_version"],
    )
    assert recomputed == record["verdict"]


def test_measure_runtime_sanity_and_cleanup() -> None:
    def allocate(n: int) -> int:
        buf = bytearray(n)
        return len(buf)

    value, runtime = measure_runtime(allocate, 256 * 1024)
    assert value == 256 * 1024
    assert isinstance(runtime["seconds"], float) and runtime["seconds"] >= 0.0
    assert isinstance(runtime["peak_memory_mb"], float) and runtime["peak_memory_mb"] > 0.0
    assert not tracemalloc.is_tracing()

    def boom() -> None:
        raise RuntimeError("expected failure")

    with pytest.raises(RuntimeError, match="expected failure"):
        measure_runtime(boom)
    assert not tracemalloc.is_tracing()

    tracemalloc.start()
    try:
        val2, rt2 = measure_runtime(allocate, 64 * 1024)
        assert val2 == 64 * 1024
        assert rt2["peak_memory_mb"] > 0.0
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()


def test_compare_records_exact_and_tolerance() -> None:
    expected = read_record(FIXTURE_PATH)
    actual = copy.deepcopy(expected)
    res_exact = compare_records(expected, actual)
    assert res_exact == {"match": True, "diffs": []}

    actual["audit"]["detectors"][0]["statistic"] += 1e-13
    actual["runtime"]["seconds"] = 99.9
    res_close = compare_records(expected, actual)
    assert res_close == {"match": True, "diffs": []}


def test_compare_records_detects_mismatches() -> None:
    expected = read_record(FIXTURE_PATH)

    diff_verdict = copy.deepcopy(expected)
    diff_verdict["verdict"]["status"] = "passed"
    res_verdict = compare_records(expected, diff_verdict)
    assert res_verdict["match"] is False
    assert any("verdict.status" in d for d in res_verdict["diffs"])

    diff_flag = copy.deepcopy(expected)
    diff_flag["audit"]["detectors"][0]["flag"] = False
    res_flag = compare_records(expected, diff_flag)
    assert res_flag["match"] is False
    assert any("audit.detectors.probe.flag" in d for d in res_flag["diffs"])

    diff_metric = copy.deepcopy(expected)
    diff_metric["audit"]["detectors"][0]["statistic"] = 0.61
    diff_metric["audit"]["detectors"][0]["p_bh"] = 0.01
    res_metric = compare_records(expected, diff_metric)
    assert res_metric["match"] is False
    assert any("audit.detectors.probe.statistic" in d for d in res_metric["diffs"])
    assert any("audit.detectors.probe.p_bh" in d for d in res_metric["diffs"])

    diff_missing_det = copy.deepcopy(expected)
    diff_missing_det["audit"]["detectors"] = diff_missing_det["audit"]["detectors"][:-1]
    res_missing = compare_records(expected, diff_missing_det)
    assert res_missing["match"] is False
    assert any("frequency_topk" in d for d in res_missing["diffs"])

    diff_selftest = copy.deepcopy(expected)
    diff_selftest["selftest"]["cases"][1]["primary_flag"] = False
    diff_selftest["selftest"]["cases"][1]["statistic"] = 0.51
    res_st = compare_records(expected, diff_selftest)
    assert res_st["match"] is False
    assert any("selftest.cases.planted_medium.primary_flag" in d for d in res_st["diffs"])
    assert any("selftest.cases.planted_medium.statistic" in d for d in res_st["diffs"])


def test_compare_records_optional_selftest_and_null_audit() -> None:
    expected = read_record(FIXTURE_PATH)
    actual_no_selftest = copy.deepcopy(expected)
    actual_no_selftest["selftest"] = None
    assert compare_records(expected, actual_no_selftest) == {"match": True, "diffs": []}

    exp_null = copy.deepcopy(expected)
    act_null = copy.deepcopy(expected)
    exp_null["audit"] = None
    act_null["audit"] = None
    assert compare_records(exp_null, act_null) == {"match": True, "diffs": []}

    res_mismatch_null = compare_records(expected, act_null)
    assert res_mismatch_null["match"] is False
    assert any("audit:" in d for d in res_mismatch_null["diffs"])

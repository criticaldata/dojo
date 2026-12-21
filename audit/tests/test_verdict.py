from __future__ import annotations

from typing import Any

from dojo_audit.verdict import LIMITATIONS, decide


def _passing_preflight() -> dict[str, Any]:
    return {
        "ok": True,
        "checks": [
            {"name": "shapes_agree", "status": "pass", "detail": "Shapes match."},
            {"name": "sample_size", "status": "warn", "detail": "Sample size is below 500."},
        ],
    }


def _passing_selftest() -> dict[str, Any]:
    return {
        "ok": True,
        "quick": True,
        "cases": [
            {"name": "planted_medium", "correct": True},
            {"name": "planted_strong", "correct": True},
            {"name": "decoy", "correct": True},
        ],
    }


def _make_audit(
    *,
    probe_flag: bool = False,
    probe_p_bh: float | None = None,
    secondary_flags: dict[str, bool] | None = None,
    primary: str = "probe",
    alpha: float = 0.05,
) -> dict[str, Any]:
    flags = {
        "statistical": False,
        "geometric": False,
        "bias_direction": False,
        "hbac_nmi": False,
        "frequency_topk": False,
    }
    if secondary_flags:
        flags.update(secondary_flags)
    detectors: list[dict[str, Any]] = [
        {
            "detector": primary,
            "statistic": 0.52 if not probe_flag else 0.78,
            "null_mean": 0.50,
            "null_sd": 0.03,
            "z": 0.67 if not probe_flag else 9.33,
            "p_value": 0.25 if not probe_flag else 0.005,
            "p_bh": probe_p_bh,
            "flag": probe_flag,
            "ci_low": 0.46,
            "ci_high": 0.58,
            "note": "",
        }
    ]
    for name, flagged in flags.items():
        detectors.append(
            {
                "detector": name,
                "statistic": 0.10 if not flagged else 0.65,
                "null_mean": 0.08,
                "null_sd": 0.02,
                "z": 1.0 if not flagged else 5.0,
                "p_value": 0.30 if not flagged else 0.005,
                "p_bh": 0.40 if not flagged else 0.01,
                "flag": flagged,
                "ci_low": None if name == "statistical" else 0.05,
                "ci_high": None if name == "statistical" else 0.15,
                "note": "",
            }
        )
    return {
        "n": 600,
        "n_groups": 2,
        "groups": ["A", "B"],
        "group_sizes": {"Y=0,A=A": 150, "Y=0,A=B": 150, "Y=1,A=A": 150, "Y=1,A=B": 150},
        "primary": primary,
        "alpha": alpha,
        "detectors": detectors,
    }


def test_limitations_exact_four_sentences() -> None:
    assert len(LIMITATIONS) == 4
    assert LIMITATIONS == (
        "A flag means the attribute can be read from the embeddings beyond what the task label explains; it is shortcut potential, not proof the model uses it.",
        "The verdict holds only for this population, data source, preprocessing and model version.",
        "Detection only: version 0 does not suggest or apply fixes.",
        "Self-test thresholds and the verdict rule are version 0 proposals.",
    )
    assert all("\u2014" not in sentence for sentence in LIMITATIONS)


def test_decide_passed_with_and_without_selftest() -> None:
    result = decide(_passing_preflight(), _passing_selftest(), _make_audit())
    assert result["status"] == "passed"
    assert "self-test" in result["reason"].lower()
    assert "\u2014" not in result["reason"]

    result_no_selftest = decide(_passing_preflight(), None, _make_audit())
    assert result_no_selftest["status"] == "passed"
    assert "preflight" in result_no_selftest["reason"].lower()


def test_decide_warned_when_secondary_flags() -> None:
    single = decide(
        _passing_preflight(),
        _passing_selftest(),
        _make_audit(probe_flag=False, probe_p_bh=None, secondary_flags={"geometric": True}),
    )
    assert single["status"] == "warned"
    assert "geometric" in single["reason"]

    multiple = decide(
        _passing_preflight(),
        None,
        _make_audit(
            probe_flag=False,
            probe_p_bh=None,
            secondary_flags={"geometric": True, "hbac_nmi": True},
        ),
    )
    assert multiple["status"] == "warned"
    assert "geometric" in multiple["reason"]
    assert "hbac_nmi" in multiple["reason"]


def test_decide_failed_primary_flag_with_p_bh_none() -> None:
    result = decide(
        _passing_preflight(),
        _passing_selftest(),
        _make_audit(probe_flag=True, probe_p_bh=None, secondary_flags={"geometric": True}),
    )
    assert result["status"] == "failed"
    assert "probe" in result["reason"]


def test_decide_failed_when_numeric_p_bh_below_alpha() -> None:
    result = decide(
        _passing_preflight(),
        None,
        _make_audit(probe_flag=False, probe_p_bh=0.01, alpha=0.05),
    )
    assert result["status"] == "failed"

    not_flagged = decide(
        _passing_preflight(),
        None,
        _make_audit(probe_flag=False, probe_p_bh=0.12, alpha=0.05),
    )
    assert not_flagged["status"] == "passed"

    nan_p_bh = decide(
        _passing_preflight(),
        None,
        _make_audit(probe_flag=False, probe_p_bh=float("nan"), alpha=0.05),
    )
    assert nan_p_bh["status"] == "passed"


def test_decide_insufficient_evidence_preflight_failure() -> None:
    preflight_bad_ok = {"ok": False, "checks": []}
    res1 = decide(preflight_bad_ok, _passing_selftest(), _make_audit(probe_flag=True))
    assert res1["status"] == "insufficient_evidence"
    assert "preflight" in res1["reason"].lower()

    preflight_failed_check = {
        "ok": True,
        "checks": [{"name": "sample_size", "status": "fail", "detail": "n < 200"}],
    }
    res2 = decide(preflight_failed_check, _passing_selftest(), _make_audit())
    assert res2["status"] == "insufficient_evidence"
    assert "sample_size" in res2["reason"]


def test_decide_insufficient_evidence_selftest_failure() -> None:
    bad_selftest = {
        "ok": False,
        "quick": True,
        "cases": [
            {"name": "planted_medium", "correct": False},
            {"name": "decoy", "correct": True},
        ],
    }
    result = decide(_passing_preflight(), bad_selftest, _make_audit(probe_flag=True))
    assert result["status"] == "insufficient_evidence"
    assert "planted_medium" in result["reason"]


def test_decide_insufficient_evidence_missing_audit_or_primary() -> None:
    res_none = decide(_passing_preflight(), _passing_selftest(), None)
    assert res_none["status"] == "insufficient_evidence"
    assert "audit" in res_none["reason"].lower()

    res_missing_primary = decide(
        _passing_preflight(),
        _passing_selftest(),
        {"primary": "probe", "detectors": []},
    )
    assert res_missing_primary["status"] == "insufficient_evidence"
    assert "probe" in res_missing_primary["reason"]


def test_decide_conditions_wording() -> None:
    result = decide(
        _passing_preflight(),
        _passing_selftest(),
        _make_audit(),
        population="adult chest X-ray cohort",
        data_source="site-a embeddings",
        code_version="0.0.1",
    )
    conditions = result["conditions"]
    assert "adult chest X-ray cohort" in conditions
    assert "site-a embeddings" in conditions
    assert "0.0.1" in conditions
    assert "shortcut potential" in conditions.lower()
    assert "not proof" in conditions.lower()
    assert "\u2014" not in conditions

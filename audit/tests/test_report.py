from __future__ import annotations

import ast
import base64
import re
from pathlib import Path
from typing import Any

import pytest

from dojo_audit import report
from dojo_audit.adapters import shortkit

LIMITATIONS = [
    "A flag means the attribute can be read from the embeddings beyond what the task label explains; it is shortcut potential, not proof the model uses it.",
    "The verdict holds only for this population, data source, preprocessing and model version.",
    "Detection only: version 0 does not suggest or apply fixes.",
    "Self-test thresholds and the verdict rule are version 0 proposals.",
]


def _sample_detectors(
    *, probe_flag: bool = True, secondary_flag: bool = True
) -> list[dict[str, Any]]:
    return [
        {
            "detector": "probe",
            "statistic": 0.782 if probe_flag else 0.512,
            "null_mean": 0.501,
            "null_sd": 0.024,
            "z": 11.71 if probe_flag else 0.46,
            "p_value": 0.005 if probe_flag else 0.31,
            "p_bh": None,
            "flag": probe_flag,
            "ci_low": 0.731 if probe_flag else 0.462,
            "ci_high": 0.833 if probe_flag else 0.562,
            "note": "",
        },
        {
            "detector": "statistical",
            "statistic": 0.142 if secondary_flag else 0.011,
            "null_mean": 0.012,
            "null_sd": 0.008,
            "z": 16.25 if secondary_flag else -0.12,
            "p_value": 0.005 if secondary_flag else 0.55,
            "p_bh": 0.0125 if secondary_flag else 0.72,
            "flag": secondary_flag,
            "ci_low": None,
            "ci_high": None,
            "note": "",
        },
        {
            "detector": "geometric",
            "statistic": 0.214,
            "null_mean": 0.105,
            "null_sd": 0.031,
            "z": 3.52,
            "p_value": 0.015,
            "p_bh": 0.0375 if secondary_flag else 0.18,
            "flag": secondary_flag,
            "ci_low": 0.160,
            "ci_high": 0.270,
            "note": "",
        },
        {
            "detector": "bias_direction",
            "statistic": 0.088,
            "null_mean": 0.082,
            "null_sd": 0.019,
            "z": 0.32,
            "p_value": 0.36,
            "p_bh": 0.60,
            "flag": False,
            "ci_low": None,
            "ci_high": None,
            "note": "",
        },
        {
            "detector": "hbac_nmi",
            "statistic": 0.019,
            "null_mean": 0.018,
            "null_sd": 0.006,
            "z": 0.17,
            "p_value": 0.44,
            "p_bh": 0.60,
            "flag": False,
            "ci_low": None,
            "ci_high": None,
            "note": "",
        },
        {
            "detector": "frequency_topk",
            "statistic": 0.525,
            "null_mean": 0.502,
            "null_sd": 0.025,
            "z": 0.92,
            "p_value": 0.19,
            "p_bh": 0.475,
            "flag": False,
            "ci_low": None,
            "ci_high": None,
            "note": "",
        },
    ]


def _sample_record(
    *,
    status: str = "failed",
    synthetic: Any = True,
    include_selftest: bool = True,
    include_audit: bool = True,
    preflight_ok: bool = True,
) -> dict[str, Any]:
    probe_flag = status == "failed"
    secondary_flag = status in {"failed", "warned"}
    reasons = {
        "passed": "Neither the primary conditional probe nor any secondary detector flagged shortcut potential.",
        "warned": "The primary conditional probe did not flag, but at least one secondary detector flagged after multiple-testing adjustment.",
        "failed": "The primary conditional probe flagged shortcut potential for the attribute beyond the task label.",
        "insufficient_evidence": "Evidence is insufficient because preflight checks or calibration did not pass or the audit did not run.",
    }
    preflight_checks = [
        {"name": "shapes_agree", "status": "pass", "detail": "E (600, 64), Y (600,), A (600,) match."},
        {"name": "no_missing_values", "status": "pass", "detail": "No missing values detected."},
        {"name": "embeddings_finite", "status": "pass", "detail": "All 38400 values are finite."},
        {"name": "labels_binary", "status": "pass", "detail": "2 unique label classes (0, 1)."},
        {"name": "attribute_groups", "status": "pass", "detail": "2 attribute groups present."},
        {
            "name": "group_sizes",
            "status": "pass" if preflight_ok else "fail",
            "detail": "Minimum group size is 280 (>= 50)."
            if preflight_ok
            else "Minimum group size is 12 (< 30).",
        },
        {"name": "sample_size", "status": "warn", "detail": "n = 420 (< 500 recommended)."},
        {"name": "patient_consistency", "status": "pass", "detail": "Attribute constant within all 200 patients."},
    ]
    selftest = (
        {
            "ok": True,
            "quick": True,
            "cases": [
                {
                    "name": "planted_weak",
                    "strength": 0.25,
                    "expected_flag": False,
                    "primary_flag": False,
                    "statistic": 0.541,
                    "p_value": 0.14,
                    "p_bh": None,
                    "correct": True,
                },
                {
                    "name": "planted_medium",
                    "strength": 0.60,
                    "expected_flag": True,
                    "primary_flag": True,
                    "statistic": 0.742,
                    "p_value": 0.005,
                    "p_bh": None,
                    "correct": True,
                },
                {
                    "name": "planted_strong",
                    "strength": 1.20,
                    "expected_flag": True,
                    "primary_flag": True,
                    "statistic": 0.931,
                    "p_value": 0.005,
                    "p_bh": None,
                    "correct": True,
                },
                {
                    "name": "decoy",
                    "strength": 0.0,
                    "expected_flag": False,
                    "primary_flag": False,
                    "statistic": 0.503,
                    "p_value": 0.48,
                    "p_bh": None,
                    "correct": True,
                },
            ],
        }
        if include_selftest
        else None
    )
    audit = (
        {
            "n": 600,
            "n_groups": 2,
            "groups": ["Group A", "Group B"],
            "group_sizes": {"Y=0,A=Group A": 140, "Y=0,A=Group B": 160, "Y=1,A=Group A": 150, "Y=1,A=Group B": 150},
            "primary": "probe",
            "alpha": 0.05,
            "config": {"n_permutations": 200, "seed": 0, "alpha": 0.05},
            "detectors": _sample_detectors(probe_flag=probe_flag, secondary_flag=secondary_flag),
        }
        if include_audit
        else None
    )
    return {
        "schema_version": "0.1",
        "dojo_version": "0.0.1",
        "created_utc": "2026-12-21T19:30:00Z",
        "command": "dojo audit --demo --quick --out demo_out",
        "inputs": {
            "task": "pleural effusion",
            "attribute_name": "race",
            "synthetic": synthetic,
            "embeddings": {"path": "data/embeddings.npy", "sha256": "a1b2c3d4e5f600112233445566778899aabbccddeeff00112233445566778899", "shape": [600, 64]},
            "labels": {"path": "data/labels.npy", "sha256": "b2c3d4e5f600112233445566778899aabbccddeeff00112233445566778899aa", "n": 600},
            "attribute": {"path": "data/attribute.csv", "sha256": "c3d4e5f600112233445566778899aabbccddeeff00112233445566778899aabb", "n": 600},
        },
        "environment": {
            "python": "3.11.14",
            "platform": "Linux-x86_64",
            "dojo_audit": "0.0.1",
            "shortkit_ml": "0.2.1",
            "numpy": "1.26.4",
            "torch": "2.2.2",
        },
        "config": {"n_permutations": 200, "seed": 0, "alpha": 0.05, "quick": True},
        "preflight": {"ok": preflight_ok, "checks": preflight_checks},
        "selftest": selftest,
        "audit": audit,
        "verdict": {
            "status": status,
            "reason": reasons[status],
            "conditions": (
                "Holds only for synthetic chest X-ray demo cohort, provided files, and dojo-audit 0.0.1. "
                "A flag indicates shortcut potential in the embeddings, not proof the model relies on it."
            ),
        },
        "limitations": list(LIMITATIONS),
        "runtime": {"seconds": 4.25, "peak_memory_mb": 42.8},
    }


@pytest.mark.parametrize(
    ("status", "expected_badge", "expected_class"),
    [
        ("passed", "PASSED", "status--passed"),
        ("warned", "WARNED", "status--warned"),
        ("failed", "FAILED", "status--failed"),
        ("insufficient_evidence", "INSUFFICIENT EVIDENCE", "status--insufficient"),
    ],
)
def test_render_all_verdict_statuses(
    tmp_path: Path, status: str, expected_badge: str, expected_class: str
) -> None:
    record = _sample_record(status=status)
    out = tmp_path / "nested" / f"{status}.html"
    returned = report.render_html(record, out)

    assert returned == out
    assert out.is_file()
    content = out.read_text(encoding="utf-8")

    assert expected_badge in content
    assert expected_class in content
    assert record["verdict"]["reason"] in content
    assert record["verdict"]["conditions"] in content
    for sentence in LIMITATIONS:
        assert sentence in content


def test_render_without_selftest(tmp_path: Path) -> None:
    record = _sample_record(status="passed", include_selftest=False)
    out = tmp_path / "no_selftest.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    assert "Skipped" in content
    assert "Self-test battery was skipped" in content
    assert "PASSED" in content


def test_render_without_audit_preflight_failure(tmp_path: Path) -> None:
    record = _sample_record(
        status="insufficient_evidence", include_audit=False, preflight_ok=False
    )
    out = tmp_path / "no_audit_pf.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    assert "INSUFFICIENT EVIDENCE" in content
    assert "Not Run" in content
    assert "preflight validation failed (group_sizes)" in content


def test_render_without_audit_selftest_failure(tmp_path: Path) -> None:
    record = _sample_record(status="insufficient_evidence", include_audit=False)
    assert record["selftest"] is not None
    record["selftest"]["ok"] = False
    out = tmp_path / "no_audit_st.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    assert "self-test battery failed" in content


def test_zero_external_loads(tmp_path: Path) -> None:
    record = _sample_record(status="failed")
    out = tmp_path / "self_contained.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    lower = content.lower()
    assert "<script" not in lower
    assert "<link" not in lower
    assert "@import" not in lower
    assert "http://" not in lower
    assert "https://" not in lower
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?:', lower)
    assert not re.search(r"url\(\s*['\"]?https?:", lower)
    assert "@page" in content
    assert "@media print" in content


def test_zero_em_dashes_and_zero_nan(tmp_path: Path) -> None:
    record = _sample_record(status="failed")
    record["audit"]["detectors"][0]["p_bh"] = float("nan")
    record["audit"]["detectors"][1]["ci_low"] = float("nan")
    record["audit"]["detectors"][1]["ci_high"] = float("inf")
    record["audit"]["detectors"][2]["null_sd"] = 0.0
    record["audit"]["detectors"][2]["z"] = float("nan")
    record["verdict"]["reason"] = "Primary probe flagged \u2014 shortcut signal detected."

    out = tmp_path / "clean_tokens.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    assert "\u2014" not in content
    assert "NaN" not in content
    assert not re.search(r"\bnan\b", content, flags=re.IGNORECASE)
    assert "n/a" in content


def test_synthetic_data_label_present_and_absent(tmp_path: Path) -> None:
    syn_record = _sample_record(
        status="failed",
        synthetic={"kind": "planted", "strength": 0.6, "description": "Planted demo shortcut."},
    )
    syn_out = tmp_path / "synthetic.html"
    report.render_html(syn_record, syn_out)
    syn_html = syn_out.read_text(encoding="utf-8")

    assert "SYNTHETIC DATA" in syn_html
    assert "synthetic data" in syn_html.lower()
    assert "Planted demo shortcut." in syn_html

    real_record = _sample_record(status="passed", synthetic=False)
    real_out = tmp_path / "real.html"
    report.render_html(real_record, real_out)
    real_html = real_out.read_text(encoding="utf-8")

    assert "SYNTHETIC DATA" not in real_html
    assert "synthetic-banner" not in real_html.split("</style>", 1)[1]


def test_html_escaping_in_dynamic_fields(tmp_path: Path) -> None:
    record = _sample_record(status="failed")
    record["inputs"]["task"] = '<script>alert("task")</script>'
    record["inputs"]["attribute_name"] = 'race & <img src="https://evil.test/x.png">'
    record["verdict"]["reason"] = 'Reason with <b>"quotes"</b> & tags'
    record["preflight"]["checks"][0]["detail"] = "Detail <script>bad()</script>"
    record["command"] = 'dojo audit --task "<svg/onload=1>" --out demo_out'

    out = tmp_path / "escaped.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    assert "<script>" not in content
    assert "&lt;script&gt;alert(&quot;task&quot;)&lt;/script&gt;" in content
    assert "race &amp; &lt;img src=&quot;https://evil.test/x.png&quot;&gt;" in content
    assert "&lt;b&gt;&quot;quotes&quot;&lt;/b&gt;" in content


def test_detector_table_primary_and_provenance_footer(tmp_path: Path) -> None:
    record = _sample_record(status="failed")
    out = tmp_path / "full.html"
    report.render_html(record, out)
    content = out.read_text(encoding="utf-8")

    assert 'data-detector="probe"' in content
    assert "Primary</span>" in content
    assert "a1b2c3d4e5f6" in content
    assert "a1b2c3d4e5f600112233445566778899aabbccddeeff00112233445566778899" in content
    assert "0.0.1" in content
    assert "0.2.1" in content
    assert "4.25 s" in content
    assert "42.8 MB" in content
    assert "dojo rerun demo_out/record.json" in content


def test_shortkit_report_section_integration_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png-bytes").decode("ascii")

    def fake_builder(
        audit: dict[str, Any], attribute: str = "the attribute", task: str = "the task label"
    ) -> dict[str, Any]:
        return {
            "summary": f"ShortKit summary for {attribute} given {task} (n={audit['n']}).",
            "figure_png_b64": fake_png,
            "headers": ["Detector", "Statistic"],
            "rows": [],
            "labels": {"probe": "Conditional probe (primary)"},
        }

    monkeypatch.setattr(shortkit, "build_report_section", fake_builder, raising=False)
    record = _sample_record(status="failed")
    out_with_sk = tmp_path / "with_shortkit.html"
    report.render_html(record, out_with_sk)
    html_with_sk = out_with_sk.read_text(encoding="utf-8")

    assert "ShortKit summary for race given pleural effusion (n=600)." in html_with_sk
    assert f'src="data:image/png;base64,{fake_png}"' in html_with_sk
    assert "http://" not in html_with_sk.lower()
    assert "https://" not in html_with_sk.lower()

    def failing_builder(
        audit: dict[str, Any], attribute: str = "the attribute", task: str = "the task label"
    ) -> dict[str, Any]:
        raise RuntimeError("matplotlib backend unavailable")

    monkeypatch.setattr(shortkit, "build_report_section", failing_builder, raising=False)
    out_fallback = tmp_path / "fallback_svg.html"
    report.render_html(record, out_fallback)
    html_fallback = out_fallback.read_text(encoding="utf-8")

    assert '<svg class="audit-figure__svg"' in html_fallback
    assert "primary conditional probe flagged shortcut potential" in html_fallback.lower()


def test_report_module_does_not_import_shortcut_detect() -> None:
    source = Path(report.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("shortcut_detect")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("shortcut_detect")

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dojo_audit import cli
from dojo_audit.adapters import shortkit
from dojo_audit.record import read_record, write_record


def _fake_run_audit(
    E: Any,
    A: Any,
    Y: Any,
    groups: Any | None = None,
    *,
    n_permutations: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    n_permutations_probe: int | None = None,
    n_folds: int = 5,
    cv_repeats: int = 5,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    e_arr = np.asarray(E, dtype=np.float64)
    a_arr = np.asarray(A).astype(str)
    y_arr = np.asarray(Y).astype(np.int64)
    names = sorted(set(a_arr.tolist()))
    seps: list[float] = []
    for yv in sorted(set(y_arr.tolist())):
        m0 = (y_arr == yv) & (a_arr == names[0])
        m1 = (y_arr == yv) & (a_arr == names[1])
        if m0.any() and m1.any():
            diff = np.abs(e_arr[m1].mean(axis=0) - e_arr[m0].mean(axis=0))
            se = float(np.sqrt(1.0 / m0.sum() + 1.0 / m1.sum()))
            seps.append(float(diff.max()) / max(se, 1e-6))
    sep = float(np.mean(seps)) if seps else 0.0
    stat = min(0.99, 0.50 + 0.06 * sep)
    flagged = sep > 3.0
    p_val = 0.005 if flagged else 0.42
    sizes: dict[str, int] = {}
    for yv in sorted(set(y_arr.tolist())):
        for name in names:
            sizes[f"Y={yv},A={name}"] = int(((y_arr == yv) & (a_arr == name)).sum())
    return {
        "n": int(len(y_arr)),
        "n_groups": len(names),
        "groups": names,
        "group_sizes": sizes,
        "primary": "probe",
        "alpha": float(alpha),
        "fold_strata": "A,Y",
        "n_inconsistent_groups": 0,
        "attribute_level": "patient" if groups is not None else "image",
        "config": {
            "n_permutations": int(n_permutations),
            "n_permutations_probe": n_permutations_probe,
            "alpha": float(alpha),
            "seed": int(seed),
            "n_folds": int(n_folds),
            "cv_repeats": int(cv_repeats),
            "n_bootstrap": int(n_bootstrap),
        },
        "detectors": [
            {
                "detector": "probe",
                "statistic": stat,
                "null_mean": 0.50,
                "null_sd": 0.03,
                "z": (stat - 0.50) / 0.03,
                "p_value": p_val,
                "p_bh": None,
                "flag": flagged,
                "ci_low": max(0.0, stat - 0.04),
                "ci_high": min(1.0, stat + 0.04),
                "n_permutations": int(n_permutations_probe or n_permutations),
                "seconds": 0.01,
                "note": "",
                "repeat_sd": 0.01,
                "n_repeats": int(cv_repeats),
            }
        ],
    }


def _write_dataset_files(
    tmp_path: Path,
    *,
    n: int = 240,
    d: int = 8,
    inconsistent_patient: bool = False,
) -> tuple[Path, Path, Path, Path]:
    rng = np.random.default_rng(12)
    E = rng.normal(size=(n, d)).astype(np.float32)
    Y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    A = np.array(["GroupA" if (i // 2) % 2 == 0 else "GroupB" for i in range(n)])
    G = np.array([f"PAT_{i // 2:04d}" for i in range(n)])
    if inconsistent_patient:
        A[0] = "GroupA"
        A[1] = "GroupB"
    E[:, 0] += 1.5 * (A == "GroupB").astype(np.float32)

    emb_path = tmp_path / "E.npy"
    lbl_path = tmp_path / "y.csv"
    attr_path = tmp_path / "meta.csv"
    grp_path = tmp_path / "g.csv"

    np.save(emb_path, E)
    lbl_path.write_text("label\n" + "\n".join(str(v) for v in Y) + "\n", encoding="utf-8")
    attr_lines = ["row_id,race"] + [f"{i},{val}" for i, val in enumerate(A)]
    attr_path.write_text("\n".join(attr_lines) + "\n", encoding="utf-8")
    grp_path.write_text("patient_id\n" + "\n".join(G) + "\n", encoding="utf-8")
    return emb_path, lbl_path, attr_path, grp_path


def test_audit_demo_writes_only_record_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    out_dir = tmp_path / "demo"

    rc = cli.main(["audit", "--demo", "--quick", "--out", str(out_dir)])
    assert rc == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["record.json", "report.html"]

    rec = read_record(out_dir / "record.json")
    assert rec["inputs"]["task"] == "pleural effusion"
    assert rec["inputs"]["attribute_name"] == "race"
    assert rec["inputs"]["synthetic"]["demo"] is True
    assert rec["config"]["quick"] is True
    assert rec["config"]["n_permutations_probe"] == 200
    assert rec["preflight"]["ok"] is True
    assert rec["selftest"]["ok"] is True
    assert rec["audit"] is not None
    assert "synthetic data" in rec["verdict"]["conditions"].lower()

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "synthetic data" in html_text.lower()
    assert "\u2014" not in html_text

    out_text = capsys.readouterr().out
    assert "Verdict:" in out_text
    assert "record.json" in out_text


def test_audit_non_quick_sets_500_probe_permutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    out_dir = tmp_path / "full-demo"

    rc = cli.main(["audit", "--demo", "--out", str(out_dir)])
    assert rc == 0
    rec = read_record(out_dir / "record.json")
    assert rec["config"]["quick"] is False
    assert rec["config"]["n_permutations"] == 200
    assert rec["config"]["n_permutations_probe"] == 500
    assert rec["selftest"]["quick"] is False


def test_audit_file_based_with_groups_and_named_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    emb_path, lbl_path, attr_path, grp_path = _write_dataset_files(tmp_path)
    out_dir = tmp_path / "run"

    rc = cli.main(
        [
            "audit",
            "--embeddings",
            str(emb_path),
            "--labels",
            str(lbl_path),
            "--attribute",
            str(attr_path),
            "--attribute-column",
            "race",
            "--groups",
            str(grp_path),
            "--task",
            "effusion",
            "--attribute-name",
            "race",
            "--quick",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["record.json", "report.html"]

    rec = read_record(out_dir / "record.json")
    assert rec["inputs"]["synthetic"] is None
    assert rec["inputs"]["embeddings"]["sha256"] is not None
    assert rec["inputs"]["attribute"]["column"] == "race"
    assert rec["inputs"]["groups"]["n_patients"] == 120
    assert rec["verdict"]["status"] == "failed"


def test_audit_inconsistent_patient_applies_majority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    emb_path, lbl_path, attr_path, grp_path = _write_dataset_files(
        tmp_path,
        inconsistent_patient=True,
    )
    out_dir = tmp_path / "mixed"

    rc = cli.main(
        [
            "audit",
            "--embeddings",
            str(emb_path),
            "--labels",
            str(lbl_path),
            "--attribute",
            str(attr_path),
            "--attribute-column",
            "race",
            "--groups",
            str(grp_path),
            "--skip-selftest",
            "--quick",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    rec = read_record(out_dir / "record.json")
    assert rec["selftest"] is None
    assert rec["audit"]["n_inconsistent_groups"] == 1
    checks = {c["name"]: c["status"] for c in rec["preflight"]["checks"]}
    assert checks["patient_consistency"] == "warn"


def test_audit_preflight_failure_returns_insufficient_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    emb_path, lbl_path, attr_path, grp_path = _write_dataset_files(tmp_path, n=40)
    out_dir = tmp_path / "too-small"

    rc = cli.main(
        [
            "audit",
            "--embeddings",
            str(emb_path),
            "--labels",
            str(lbl_path),
            "--attribute",
            str(attr_path),
            "--attribute-column",
            "race",
            "--groups",
            str(grp_path),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["record.json", "report.html"]
    rec = read_record(out_dir / "record.json")
    assert rec["preflight"]["ok"] is False
    assert rec["selftest"] is None
    assert rec["audit"] is None
    assert rec["verdict"]["status"] == "insufficient_evidence"


def test_audit_cli_argument_validation_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["audit", "--out", str(tmp_path / "x")]) == 2
    assert cli.main(["audit", "--demo", "--embeddings", "a.npy", "--out", str(tmp_path / "x")]) == 2
    assert cli.main(["audit", "--demo", "--permutations", "0", "--out", str(tmp_path / "x")]) == 2
    assert cli.main(["audit", "--demo", "--alpha", "1.5", "--out", str(tmp_path / "x")]) == 2
    assert (
        cli.main(
            [
                "audit",
                "--embeddings",
                str(tmp_path / "missing.npy"),
                "--labels",
                str(tmp_path / "missing.csv"),
                "--attribute",
                str(tmp_path / "missing_a.csv"),
                "--out",
                str(tmp_path / "x"),
            ]
        )
        == 1
    )
    assert "Error:" in capsys.readouterr().err


def test_selftest_out_and_seeds_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)

    assert cli.main(["selftest"]) == 2
    assert cli.main(["selftest", "--seeds", "0"]) == 2

    out_dir = tmp_path / "st"
    rc = cli.main(["selftest", "--out", str(out_dir), "--quick"])
    assert rc == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["record.json", "report.html"]
    rec = read_record(out_dir / "record.json")
    assert rec["selftest"]["ok"] is True
    assert rec["audit"] is None

    capsys.readouterr()
    rc_rates = cli.main(["selftest", "--seeds", "3", "--quick"])
    assert rc_rates == 0
    rates_out = capsys.readouterr().out
    assert "Dojo self-test calibration" in rates_out
    assert "Overall battery ok: 3/3 (100.0%)" in rates_out


def test_out_path_pointing_to_existing_file_exits_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    blocker = tmp_path / "existing-file"
    blocker.write_text("not a directory", encoding="utf-8")

    capsys.readouterr()
    assert cli.main(["audit", "--demo", "--quick", "--out", str(blocker)]) == 1
    assert "not a directory" in capsys.readouterr().err

    capsys.readouterr()
    assert cli.main(["selftest", "--quick", "--out", str(blocker)]) == 1
    assert "not a directory" in capsys.readouterr().err


@pytest.mark.parametrize("invalid", ["patient_folds", "conditional_overlap"])
def test_unsupported_cohort_stops_before_selftest(tmp_path: Path, invalid: str) -> None:
    emb, labels, attr, groups = _write_dataset_files(tmp_path)
    if invalid == "patient_folds":
        groups.write_text("patient_id\n" + "0\n0\n1\n1\n2\n2\n3\n3\n" * 30, encoding="utf-8")
    else:
        labels.write_text("label\n" + "0\n0\n1\n1\n" * 60, encoding="utf-8")
    out = tmp_path / "unsupported"
    args = [
        "audit", "--embeddings", str(emb), "--labels", str(labels),
        "--attribute", str(attr), "--attribute-column", "race",
        "--groups", str(groups), "--out", str(out),
    ]
    assert cli.main(args) == 0
    record = read_record(out / "record.json")
    assert record["audit"] is None and record["selftest"] is None
    assert record["verdict"]["status"] == "insufficient_evidence"
    assert invalid in record["verdict"]["reason"]
    assert invalid in (out / "report.html").read_text()


def _keyed_args(tmp_path: Path) -> list[str]:
    rows = ["exam,f1,f2"]
    meta = ["exam,label,attr,patient"]
    for i in range(240):
        exam = f"00{i:03d}"
        rows.append(f"{exam},{i % 2},{i % 3}")
        meta.append(f"{exam},{i % 2},{(i // 2) % 2},P{i // 2}")
    emb = tmp_path / "emb.csv"
    table = tmp_path / "metadata.csv"
    emb.write_text("\n".join(rows) + "\n")
    table.write_text("\n".join(meta) + "\n")
    return [
        "audit", "--embeddings", str(emb), "--row-id-column", "exam",
        "--labels", str(table), "--label-column", "label",
        "--attribute", str(table), "--attribute-column", "attr",
        "--groups", str(table), "--groups-column", "patient",
        "--skip-selftest", "--out", str(tmp_path / "run"),
    ]


def test_verified_alignment_replays_without_recording_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    args = _keyed_args(tmp_path)
    assert cli.main(args) == 0
    path = tmp_path / "run" / "record.json"
    rec = read_record(path)
    assert rec["inputs"]["embeddings"]["shape"] == [240, 2]
    assert rec["inputs"]["row_id_column"] == "exam"
    assert rec["verdict"]["status"] == "passed"
    assert '"00042"' not in path.read_text()
    assert "00042," not in path.with_name("report.html").read_text()
    assert cli.main(["rerun", str(path)]) == 0
    assert "MATCH" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("problem", ["reordered", "duplicate", "missing", "lost_zero"])
def test_misaligned_rows_block_audit(tmp_path: Path, problem: str) -> None:
    args = _keyed_args(tmp_path)
    emb = tmp_path / "emb.csv"
    lines = emb.read_text().splitlines()
    if problem == "reordered":
        lines[1], lines[2] = lines[2], lines[1]
    elif problem == "duplicate":
        lines[2] = lines[1]
    elif problem == "missing":
        lines[1] = ",0,0"
    else:
        lines[1] = "0,0,0"
    emb.write_text("\n".join(lines) + "\n")
    assert cli.main(args) == 0
    path = tmp_path / "run" / "record.json"
    record = read_record(path)
    assert record["verdict"]["status"] == "insufficient_evidence"
    assert "row_alignment" in record["verdict"]["reason"]
    assert record["audit"] is None
    assert cli.main(["rerun", str(path)]) == 0


def test_unkeyed_files_cannot_get_a_clean_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    emb, labels, attr, groups = _write_dataset_files(tmp_path)
    np.save(emb, np.zeros((240, 8)))
    out = tmp_path / "run"
    args = [
        "audit", "--embeddings", str(emb), "--labels", str(labels),
        "--attribute", str(attr), "--attribute-column", "race",
        "--groups", str(groups), "--skip-selftest", "--out", str(out),
    ]
    assert cli.main(args) == 0
    record = read_record(out / "record.json")
    assert record["verdict"]["status"] == "warned"
    html = (out / "report.html").read_text()
    assert "unverified" in html
    assert 'pill--warn">Warnings</span>' in html
    assert cli.main([*args, "--row-id-column", "exam"]) == 1


def test_rerun_detects_changed_alignment_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shortkit, "run_audit", _fake_run_audit)
    assert cli.main(_keyed_args(tmp_path)) == 0
    path = tmp_path / "run" / "record.json"
    record = read_record(path)
    check = next(c for c in record["preflight"]["checks"] if c["name"] == "row_alignment")
    check["status"] = "warn"
    write_record(record, path)
    assert cli.main(["rerun", str(path)]) == 1
    assert "preflight.row_alignment" in capsys.readouterr().out

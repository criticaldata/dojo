from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dojo_audit import cli
from dojo_audit.record import read_record, write_record


def _write_real_inputs(tmp_path: Path, n: int = 200, d: int = 8) -> tuple[Path, Path, Path, Path]:
    rng = np.random.default_rng(42)
    Y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    A = np.array(["GroupA" if (i // 2) % 2 == 0 else "GroupB" for i in range(n)])
    G = np.array([f"PAT_{i // 2:04d}" for i in range(n)])
    E = rng.normal(size=(n, d)).astype(np.float32)
    E[:, 0] += 1.4 * (A == "GroupB").astype(np.float32)
    E[:, 1] += 0.8 * Y.astype(np.float32)

    emb_path = tmp_path / "E.npy"
    lbl_path = tmp_path / "y.csv"
    attr_path = tmp_path / "a.csv"
    grp_path = tmp_path / "g.csv"

    np.save(emb_path, E)
    lbl_path.write_text("label\n" + "\n".join(str(v) for v in Y) + "\n", encoding="utf-8")
    attr_path.write_text("race\n" + "\n".join(A) + "\n", encoding="utf-8")
    grp_path.write_text("patient_id\n" + "\n".join(G) + "\n", encoding="utf-8")
    return emb_path, lbl_path, attr_path, grp_path


def test_rerun_demo_end_to_end_match(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "demo"
    rc_audit = cli.main(
        [
            "audit",
            "--demo",
            "--quick",
            "--permutations",
            "15",
            "--out",
            str(out_dir),
        ]
    )
    assert rc_audit == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["record.json", "report.html"]

    capsys.readouterr()
    rc_rerun = cli.main(["rerun", str(out_dir / "record.json")])
    assert rc_rerun == 0
    assert capsys.readouterr().out.strip() == "MATCH"


def test_rerun_file_based_match_and_changed_or_missing_input_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    emb_path, lbl_path, attr_path, grp_path = _write_real_inputs(tmp_path)
    out_dir = tmp_path / "file-run"

    rc_audit = cli.main(
        [
            "audit",
            "--embeddings",
            str(emb_path),
            "--labels",
            str(lbl_path),
            "--attribute",
            str(attr_path),
            "--groups",
            str(grp_path),
            "--skip-selftest",
            "--quick",
            "--permutations",
            "10",
            "--out",
            str(out_dir),
        ]
    )
    assert rc_audit == 0
    record_path = out_dir / "record.json"

    capsys.readouterr()
    assert cli.main(["rerun", str(record_path)]) == 0
    assert capsys.readouterr().out.strip() == "MATCH"

    E_mod = np.load(emb_path)
    E_mod[0, 0] += 1.0
    np.save(emb_path, E_mod)

    capsys.readouterr()
    rc_changed = cli.main(["rerun", str(record_path)])
    assert rc_changed == 1
    changed_out = capsys.readouterr().out
    assert "MISMATCH" in changed_out
    assert "changed" in changed_out

    attr_path.unlink()
    capsys.readouterr()
    rc_missing = cli.main(["rerun", str(record_path)])
    assert rc_missing == 1
    missing_out = capsys.readouterr().out
    assert "MISMATCH" in missing_out
    assert "missing" in missing_out


def test_rerun_tampered_record_statistic_mismatch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    emb_path, lbl_path, attr_path, grp_path = _write_real_inputs(tmp_path)
    out_dir = tmp_path / "tamper-run"

    assert (
        cli.main(
            [
                "audit",
                "--embeddings",
                str(emb_path),
                "--labels",
                str(lbl_path),
                "--attribute",
                str(attr_path),
                "--groups",
                str(grp_path),
                "--skip-selftest",
                "--quick",
                "--permutations",
                "10",
                "--out",
                str(out_dir),
            ]
        )
        == 0
    )

    record_path = out_dir / "record.json"
    rec = read_record(record_path)
    rec["audit"]["detectors"][0]["statistic"] = 0.123456
    write_record(rec, record_path)

    capsys.readouterr()
    rc = cli.main(["rerun", str(record_path)])
    assert rc == 1
    out_text = capsys.readouterr().out
    assert "MISMATCH" in out_text
    assert "statistic" in out_text


def test_rerun_selftest_record_match(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "selftest-run"
    assert cli.main(["selftest", "--out", str(out_dir), "--quick", "--permutations", "10"]) == 0

    capsys.readouterr()
    assert cli.main(["rerun", str(out_dir / "record.json")]) == 0
    assert capsys.readouterr().out.strip() == "MATCH"


def test_rerun_missing_record_file_exits_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(["rerun", str(tmp_path / "does-not-exist.json")])
    assert rc == 1
    assert "Error:" in capsys.readouterr().err


def test_rerun_malformed_record_fields_exit_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base: dict[str, object] = {
        "schema_version": "0.1",
        "dojo_version": "0.0.1",
        "created_utc": "2026-01-01T00:00:00Z",
        "command": "dojo audit --demo --out runs/demo",
        "inputs": {"synthetic": {"kind": "selftest"}},
        "environment": {},
        "config": {"n_permutations": 10, "alpha": 0.05, "seed": 0, "quick": True},
        "preflight": {"ok": True, "checks": []},
        "selftest": None,
        "audit": None,
        "verdict": {"status": "insufficient_evidence", "reason": "x", "conditions": "y"},
        "limitations": [],
        "runtime": {"seconds": 0.1, "peak_memory_mb": 1.0},
    }

    bad_cfg = dict(base, config="not-an-object")
    p_cfg = tmp_path / "bad_cfg.json"
    p_cfg.write_text(json.dumps(bad_cfg), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["rerun", str(p_cfg)]) == 1
    assert "Error:" in capsys.readouterr().err

    bad_pf = dict(base, preflight=None)
    p_pf = tmp_path / "bad_pf.json"
    p_pf.write_text(json.dumps(bad_pf), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["rerun", str(p_pf)]) == 1
    assert "Error:" in capsys.readouterr().err

    bad_syn = dict(base, inputs={"synthetic": {"strength": "invalid"}})
    p_syn = tmp_path / "bad_syn.json"
    p_syn.write_text(json.dumps(bad_syn), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["rerun", str(p_syn)]) == 1
    assert "Error:" in capsys.readouterr().err

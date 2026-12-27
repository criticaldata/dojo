from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from dojo_audit.io import load_column, load_embeddings, load_inputs, sha256_file


class _FakeParquetTable:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def to_pandas(self) -> pd.DataFrame:
        return self._frame.copy()


def _install_fake_pyarrow(monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame) -> None:
    fake_pyarrow: Any = types.ModuleType("pyarrow")
    fake_parquet: Any = types.ModuleType("pyarrow.parquet")

    def _read_table(path: Any) -> _FakeParquetTable:
        assert Path(path).is_file()
        return _FakeParquetTable(frame)

    fake_parquet.read_table = _read_table
    fake_pyarrow.parquet = fake_parquet
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_parquet)


def test_sha256_file_stable_and_sensitive(tmp_path: Path) -> None:
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"
    first.write_bytes(b"dojo-audit-payload")
    second.write_bytes(b"dojo-audit-payload")

    digest_a = sha256_file(first)
    digest_b = sha256_file(second)
    assert digest_a == digest_b
    assert len(digest_a) == 64
    assert all(ch in "0123456789abcdef" for ch in digest_a)

    second.write_bytes(b"dojo-audit-payload-changed")
    assert sha256_file(second) != digest_a


def test_sha256_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.npy")


def test_load_embeddings_npy(tmp_path: Path) -> None:
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    npy_path = tmp_path / "E.npy"
    np.save(npy_path, arr)

    loaded = load_embeddings(npy_path)
    assert loaded.shape == (4, 3)
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, arr)

    int_path = tmp_path / "E_int.npy"
    np.save(int_path, np.arange(6, dtype=np.int64).reshape(3, 2))
    loaded_int = load_embeddings(int_path)
    assert loaded_int.shape == (3, 2)
    assert np.issubdtype(loaded_int.dtype, np.floating)

    bad_path = tmp_path / "bad_1d.npy"
    np.save(bad_path, np.arange(5, dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        load_embeddings(bad_path)


def test_load_embeddings_csv_with_and_without_header(tmp_path: Path) -> None:
    no_header = tmp_path / "E_plain.csv"
    no_header.write_text("0.5,1.5,2.5\n3.5,4.5,5.5\n", encoding="utf-8")
    loaded_plain = load_embeddings(no_header)
    assert loaded_plain.shape == (2, 3)
    np.testing.assert_allclose(loaded_plain, [[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]])

    with_header = tmp_path / "E_header.csv"
    with_header.write_text("d0,d1,d2\n0.5,1.5,2.5\n3.5,4.5,5.5\n", encoding="utf-8")
    loaded_header = load_embeddings(with_header)
    assert loaded_header.shape == (2, 3)
    np.testing.assert_allclose(loaded_header, [[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]])

    non_numeric = tmp_path / "E_bad.csv"
    non_numeric.write_text("d0,d1\n1.0,text\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-numeric"):
        load_embeddings(non_numeric)


def test_load_embeddings_parquet_missing_and_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pq_path = tmp_path / "E.parquet"
    pq_path.write_bytes(b"placeholder")

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="pyarrow"):
        load_embeddings(pq_path)

    frame = pd.DataFrame({"e0": [1.0, 2.0, 3.0], "e1": [4.0, 5.0, 6.0]})
    _install_fake_pyarrow(monkeypatch, frame)
    loaded = load_embeddings(pq_path)
    assert loaded.shape == (3, 2)
    np.testing.assert_allclose(loaded, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])


def test_load_column_npy(tmp_path: Path) -> None:
    vec = np.array([0, 1, 0, 1], dtype=np.int64)
    p1 = tmp_path / "y.npy"
    np.save(p1, vec)
    np.testing.assert_array_equal(load_column(p1), vec)

    col_2d = tmp_path / "y2d.npy"
    np.save(col_2d, vec.reshape(-1, 1))
    np.testing.assert_array_equal(load_column(col_2d), vec)

    with pytest.raises(ValueError, match="only supported"):
        load_column(p1, column="label")

    bad_2d = tmp_path / "bad.npy"
    np.save(bad_2d, np.zeros((4, 2)))
    with pytest.raises(ValueError, match="1D"):
        load_column(bad_2d)


def test_load_column_csv_single_column_variants(tmp_path: Path) -> None:
    num_plain = tmp_path / "y_plain.csv"
    num_plain.write_text("0\n1\n0\n1\n", encoding="utf-8")
    np.testing.assert_array_equal(load_column(num_plain), np.array([0, 1, 0, 1]))

    num_header = tmp_path / "y_header.csv"
    num_header.write_text("label\n0\n1\n0\n1\n", encoding="utf-8")
    np.testing.assert_array_equal(load_column(num_header), np.array([0, 1, 0, 1]))

    str_header = tmp_path / "a_header.csv"
    str_header.write_text("race\nGroupA\nGroupB\nGroupA\nGroupB\n", encoding="utf-8")
    np.testing.assert_array_equal(
        load_column(str_header), np.array(["GroupA", "GroupB", "GroupA", "GroupB"])
    )

    str_plain = tmp_path / "a_plain.csv"
    str_plain.write_text("GroupA\nGroupB\nGroupA\nGroupB\n", encoding="utf-8")
    np.testing.assert_array_equal(
        load_column(str_plain), np.array(["GroupA", "GroupB", "GroupA", "GroupB"])
    )

    pid_plain = tmp_path / "g_plain.csv"
    pid_plain.write_text("PAT_001\nPAT_002\nPAT_003\n", encoding="utf-8")
    np.testing.assert_array_equal(
        load_column(pid_plain), np.array(["PAT_001", "PAT_002", "PAT_003"])
    )

    pid_header = tmp_path / "g_header.csv"
    pid_header.write_text("patient_id\nPAT_001\nPAT_002\nPAT_003\n", encoding="utf-8")
    np.testing.assert_array_equal(
        load_column(pid_header), np.array(["PAT_001", "PAT_002", "PAT_003"])
    )


def test_load_column_csv_multicolumn_and_errors(tmp_path: Path) -> None:
    multi = tmp_path / "meta.csv"
    multi.write_text(
        "patient_id,label,race\nP1,0,GroupA\nP2,1,GroupB\nP3,0,GroupA\n",
        encoding="utf-8",
    )

    np.testing.assert_array_equal(
        load_column(multi, column="race"), np.array(["GroupA", "GroupB", "GroupA"])
    )
    np.testing.assert_array_equal(load_column(multi, column="label"), np.array([0, 1, 0]))

    with pytest.raises(ValueError, match="Specify a column name"):
        load_column(multi)

    with pytest.raises(ValueError, match="Available columns: patient_id, label, race"):
        load_column(multi, column="nonexistent")

    bad_ext = tmp_path / "labels.json"
    bad_ext.write_text("[0, 1]", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_column(bad_ext)


def test_load_column_parquet_missing_and_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pq_path = tmp_path / "meta.parquet"
    pq_path.write_bytes(b"placeholder")

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="pyarrow"):
        load_column(pq_path, column="race")

    frame = pd.DataFrame({"race": ["GroupA", "GroupB"], "label": [0, 1]})
    _install_fake_pyarrow(monkeypatch, frame)
    np.testing.assert_array_equal(
        load_column(pq_path, column="race"), np.array(["GroupA", "GroupB"])
    )
    with pytest.raises(ValueError, match="Available columns"):
        load_column(pq_path, column="missing")
    with pytest.raises(ValueError, match="Specify a column name"):
        load_column(pq_path)


def test_load_inputs_full_and_without_groups(tmp_path: Path) -> None:
    emb_path = tmp_path / "embeddings.npy"
    lbl_path = tmp_path / "labels.csv"
    attr_path = tmp_path / "meta.csv"
    grp_path = tmp_path / "groups.csv"

    E = np.ones((4, 6), dtype=np.float32)
    np.save(emb_path, E)
    lbl_path.write_text("label\n0\n1\n0\n1\n", encoding="utf-8")
    attr_path.write_text("id,race\n1,GroupA\n2,GroupB\n3,GroupA\n4,GroupB\n", encoding="utf-8")
    grp_path.write_text("patient_id\nP1\nP1\nP2\nP3\n", encoding="utf-8")

    loaded = load_inputs(
        emb_path,
        lbl_path,
        attr_path,
        grp_path,
        attribute_column="race",
    )
    assert loaded["E"].shape == (4, 6)
    assert len(loaded["Y"]) == 4
    assert len(loaded["A"]) == 4
    assert loaded["groups"] is not None
    assert len(loaded["groups"]) == 4

    inputs_meta = loaded["inputs"]
    assert inputs_meta["embeddings"]["shape"] == [4, 6]
    assert inputs_meta["embeddings"]["sha256"] == sha256_file(emb_path)
    assert inputs_meta["labels"]["n"] == 4
    assert inputs_meta["labels"]["sha256"] == sha256_file(lbl_path)
    assert inputs_meta["attribute"]["n"] == 4
    assert inputs_meta["attribute"]["groups"] == {"GroupA": 2, "GroupB": 2}
    assert inputs_meta["groups"]["n_patients"] == 3
    assert inputs_meta["groups"]["sha256"] == sha256_file(grp_path)
    assert set(loaded["fingerprints"].keys()) == {"embeddings", "labels", "attribute", "groups"}

    loaded_no_grp = load_inputs(
        emb_path,
        lbl_path,
        attr_path,
        attribute_column="race",
    )
    assert loaded_no_grp["groups"] is None
    assert loaded_no_grp["inputs"]["groups"] is None
    assert set(loaded_no_grp["fingerprints"].keys()) == {"embeddings", "labels", "attribute"}


def test_load_inputs_preserves_missing_values(tmp_path: Path) -> None:
    emb_path = tmp_path / "E.npy"
    lbl_path = tmp_path / "y.csv"
    attr_path = tmp_path / "a.csv"

    np.save(emb_path, np.zeros((3, 2), dtype=np.float32))
    lbl_path.write_text("label\n0\n1\n0\n", encoding="utf-8")
    attr_path.write_text("race\nGroupA\nNA\nGroupB\n", encoding="utf-8")

    loaded = load_inputs(emb_path, lbl_path, attr_path)
    assert loaded["inputs"]["attribute"]["n"] == 3
    assert loaded["inputs"]["attribute"]["groups"] == {"GroupA": 1, "GroupB": 1}
    assert pd.isna(loaded["A"][1])


def test_load_npy_rejects_corrupted_pickled_and_npz(tmp_path: Path) -> None:
    trunc = tmp_path / "trunc.npy"
    trunc.write_bytes(b"\x93NUMPY\x01\x00")
    with pytest.raises(ValueError, match="Could not load .npy file"):
        load_embeddings(trunc)

    pickled = tmp_path / "pickled.npy"
    np.save(pickled, np.array([{"k": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="without pickle"):
        load_embeddings(pickled)

    npz_src = tmp_path / "archive.npz"
    np.savez(npz_src, E=np.zeros((4, 3), dtype=np.float32))
    disguised = tmp_path / "disguised.npy"
    disguised.write_bytes(npz_src.read_bytes())
    with pytest.raises(ValueError, match="\\.npz archive"):
        load_embeddings(disguised)


@pytest.mark.parametrize("named", [False, True])
def test_csv_patient_ids_keep_leading_zeros(tmp_path: Path, named: bool) -> None:
    ids = [value for i in range(1000, 1300) for value in (str(i), f"0{i}")]
    np.save(tmp_path / "E.npy", np.ones((600, 2)))
    np.save(tmp_path / "col.npy", np.arange(600) % 2)
    path = tmp_path / "groups.csv"
    lines = ["patient_id,x", *(f"{x},1" for x in ids)] if named else ids
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = load_inputs(
        tmp_path / "E.npy",
        tmp_path / "col.npy",
        tmp_path / "col.npy",
        path,
        groups_column="patient_id" if named else None,
    )
    assert data["inputs"]["groups"]["n_patients"] == 600
    assert data["groups"].tolist() == ids


@pytest.mark.parametrize("header", ["other,f", "exam,exam"])
def test_keyed_csv_requires_one_id_column(tmp_path: Path, header: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(f"{header}\n01,1\n02,2\n")
    with pytest.raises(ValueError, match="exactly one row ID column"):
        load_inputs(path, path, path, row_id_column="exam")


def test_nullable_parquet_keys_stay_out_of_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "input.parquet"
    path.touch()
    frame = pd.DataFrame({"exam": pd.array([1, None], dtype="Int64"), "value": [0, 1]})
    _install_fake_pyarrow(monkeypatch, frame)
    data = load_inputs(path, path, path, row_id_column="exam")
    assert data["E"].shape == (2, 1)
    assert data["row_ids"]["embeddings"].tolist() == ["1", ""]

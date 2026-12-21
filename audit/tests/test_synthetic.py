from __future__ import annotations

import numpy as np
import pytest

from dojo_audit.synthetic import make_dataset, make_demo


def test_make_dataset_determinism() -> None:
    d1 = make_dataset(n=200, d=32, strength=0.6, seed=7)
    d2 = make_dataset(n=200, d=32, strength=0.6, seed=7)
    d3 = make_dataset(n=200, d=32, strength=0.6, seed=8)
    assert np.array_equal(d1["E"], d2["E"])
    assert np.array_equal(d1["Y"], d2["Y"])
    assert np.array_equal(d1["A"], d2["A"])
    assert np.array_equal(d1["groups"], d2["groups"])
    assert d1["meta"] == d2["meta"]
    assert not np.array_equal(d1["E"], d3["E"])


def test_make_dataset_shapes_and_dtypes() -> None:
    data = make_dataset(n=240, d=32, strength=0.5, seed=0)
    assert data["E"].shape == (240, 32)
    assert data["E"].dtype == np.float32
    assert np.isfinite(data["E"]).all()
    assert data["Y"].shape == (240,)
    assert data["Y"].dtype == np.int64
    assert set(np.unique(data["Y"]).tolist()) == {0, 1}
    assert data["A"].shape == (240,)
    assert np.issubdtype(data["A"].dtype, np.str_)
    assert set(np.unique(data["A"]).tolist()) == {"group_0", "group_1"}
    assert data["groups"] is not None
    assert data["groups"].shape == (240,)
    assert np.issubdtype(data["groups"].dtype, np.str_)


def test_make_dataset_decoy_and_planted_metadata() -> None:
    decoy = make_dataset(n=200, d=32, strength=0.0, seed=3)
    planted = make_dataset(n=200, d=32, strength=0.8, seed=3)
    assert decoy["meta"]["kind"] == "decoy"
    assert decoy["meta"]["strength"] == 0.0
    assert decoy["meta"]["seed"] == 3
    assert "synthetic data" in decoy["meta"]["description"].lower()
    assert planted["meta"]["kind"] == "planted"
    assert planted["meta"]["strength"] == 0.8
    assert "synthetic data" in planted["meta"]["description"].lower()
    diff = np.abs(planted["E"] - decoy["E"])
    assert float(diff[:, :4].max()) == 0.0
    assert float(diff[:, 4:8].mean()) > 0.3
    assert float(diff[:, 8:].max()) == 0.0


def test_make_dataset_patients_true_and_false() -> None:
    with_patients = make_dataset(n=300, d=32, strength=0.5, patients=True, seed=1)
    groups = with_patients["groups"]
    assert groups is not None
    unique_pids, counts = np.unique(groups, return_counts=True)
    assert len(unique_pids) < 300
    assert float(counts.mean()) > 1.5
    assert int(counts.min()) >= 2
    for pid in unique_pids:
        mask = groups == pid
        assert len(np.unique(with_patients["A"][mask])) == 1
        assert len(np.unique(with_patients["Y"][mask])) == 1

    no_patients = make_dataset(n=300, d=32, strength=0.5, patients=False, seed=1)
    assert no_patients["groups"] is None


def test_make_dataset_three_groups() -> None:
    decoy = make_dataset(n=300, d=32, strength=0.0, n_groups_attr=3, patients=True, seed=2)
    planted = make_dataset(n=300, d=32, strength=0.8, n_groups_attr=3, patients=True, seed=2)
    assert set(np.unique(decoy["A"]).tolist()) == {"group_0", "group_1", "group_2"}
    assert set(np.unique(planted["A"]).tolist()) == {"group_0", "group_1", "group_2"}
    assert decoy["meta"]["kind"] == "decoy"
    assert planted["meta"]["kind"] == "planted"
    assert decoy["groups"] is not None
    for pid in np.unique(decoy["groups"]):
        mask = decoy["groups"] == pid
        assert len(np.unique(decoy["A"][mask])) == 1
    diff = np.abs(planted["E"] - decoy["E"])
    assert float(diff[:, :4].max()) == 0.0
    assert float(diff[:, 4:8].mean()) > 0.2
    assert float(diff[:, 8:].max()) == 0.0


def test_make_dataset_validation() -> None:
    with pytest.raises(ValueError, match="n must be"):
        make_dataset(n=1)
    with pytest.raises(ValueError, match="d must be"):
        make_dataset(d=1)
    with pytest.raises(ValueError, match="non-negative"):
        make_dataset(strength=-0.1)
    with pytest.raises(ValueError, match="n_groups_attr"):
        make_dataset(n_groups_attr=1)


def test_make_demo() -> None:
    demo = make_demo(seed=0)
    demo_repeat = make_demo(seed=0)
    assert demo["E"].shape == (600, 64)
    assert demo["E"].dtype == np.float32
    assert demo["Y"].shape == (600,)
    assert demo["A"].shape == (600,)
    assert demo["groups"] is not None
    assert demo["meta"]["kind"] == "planted"
    assert demo["meta"]["strength"] > 0.0
    assert demo["meta"]["task"] == "pleural effusion"
    assert demo["meta"]["attribute_name"] == "race"
    assert "synthetic data" in demo["meta"]["description"].lower()
    assert all("synthetic" in label.lower() for label in np.unique(demo["A"]))
    assert np.array_equal(demo["E"], demo_repeat["E"])
    assert np.array_equal(demo["A"], demo_repeat["A"])
    assert np.array_equal(demo["groups"], demo_repeat["groups"])

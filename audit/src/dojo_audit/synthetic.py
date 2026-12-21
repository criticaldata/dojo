from __future__ import annotations

from typing import Any

import numpy as np
from shortcut_detect.benchmark.conditional_synthetic import generate_conditional_synthetic

DEFAULT_RHO = 0.7
DEFAULT_TASK_EFFECT = 1.0
DEFAULT_DEMO_STRENGTH = 0.7
DEMO_LABELS = ("Synthetic Group A", "Synthetic Group B")


def _feature_dims(d: int) -> tuple[int, int]:
    task_dims = min(4, d // 2)
    attr_dims = min(4, d - task_dims)
    return task_dims, attr_dims


def _sample_multi_group_codes(Y: np.ndarray, n_groups_attr: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, n_groups_attr]))
    u = np.linspace(-1.0, 1.0, n_groups_attr)
    p0 = (1.0 - 0.5 * u) / n_groups_attr
    p1 = (1.0 + 0.5 * u) / n_groups_attr
    mask0 = Y == 0
    n0 = int(mask0.sum())
    n1 = int(len(Y) - n0)
    a_codes = np.empty(len(Y), dtype=np.int64)
    for _ in range(32):
        a_codes[mask0] = rng.choice(n_groups_attr, size=n0, p=p0)
        a_codes[~mask0] = rng.choice(n_groups_attr, size=n1, p=p1)
        if len(np.unique(a_codes)) == n_groups_attr:
            return a_codes
    return a_codes


def _assign_patient_groups(Y: np.ndarray, a_codes: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7919]))
    chunks: list[np.ndarray] = []
    for yv in np.unique(Y):
        for av in np.unique(a_codes):
            idx = np.flatnonzero((Y == yv) & (a_codes == av))
            if len(idx) == 0:
                continue
            perm = rng.permutation(idx)
            pos = 0
            total = len(perm)
            while pos < total:
                rem = total - pos
                if rem <= 3:
                    size = rem
                elif rem == 4:
                    size = 2
                else:
                    size = int(rng.choice([2, 3]))
                chunks.append(perm[pos : pos + size])
                pos += size
    order = rng.permutation(len(chunks))
    width = max(4, len(str(len(chunks))))
    groups = np.empty(len(Y), dtype=f"<U{4 + width}")
    for pid_idx, chunk_idx in enumerate(order, start=1):
        groups[chunks[int(chunk_idx)]] = f"PAT_{pid_idx:0{width}d}"
    return groups


def _make_description(strength: float) -> str:
    if strength == 0.0:
        return "Synthetic data decoy with no attribute signal beyond the task label."
    return (
        f"Synthetic data with a planted shortcut of strength {strength:.2f} "
        "beyond the task label."
    )


def make_dataset(
    n: int = 600,
    d: int = 64,
    strength: float = 0.0,
    n_groups_attr: int = 2,
    patients: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate a deterministic synthetic dataset with optional planted shortcut and patient groups."""
    if n < 2:
        raise ValueError("n must be at least 2")
    if d < 2:
        raise ValueError("d must be at least 2")
    if strength < 0.0:
        raise ValueError("strength must be non-negative")
    if n_groups_attr < 2:
        raise ValueError("n_groups_attr must be at least 2")

    task_dims, attr_dims = _feature_dims(d)
    base_delta = float(strength) if n_groups_attr == 2 else 0.0
    ds = generate_conditional_synthetic(
        n_samples=n,
        embedding_dim=d,
        delta=base_delta,
        rho=DEFAULT_RHO,
        variant="linear",
        attribute_dims=attr_dims,
        task_dims=task_dims,
        task_effect=DEFAULT_TASK_EFFECT,
        seed=seed,
    )
    E = np.array(ds.embeddings, dtype=np.float32, copy=True)
    Y = np.array(ds.task_labels, dtype=np.int64, copy=True)

    if n_groups_attr == 2:
        a_codes = np.array(ds.attribute, dtype=np.int64, copy=True)
    else:
        a_codes = _sample_multi_group_codes(Y, n_groups_attr, seed)
        if strength > 0.0:
            shifts = np.linspace(-0.5, 0.5, n_groups_attr)
            E[:, ds.attribute_dims] += (shifts[a_codes, None] * float(strength)).astype(np.float32)

    labels = np.array([f"group_{i}" for i in range(n_groups_attr)], dtype=str)
    A = labels[a_codes]
    groups = _assign_patient_groups(Y, a_codes, seed) if patients else None
    kind = "decoy" if strength == 0.0 else "planted"

    return {
        "E": E,
        "Y": Y,
        "A": A,
        "groups": groups,
        "meta": {
            "strength": float(strength),
            "kind": kind,
            "seed": int(seed),
            "description": _make_description(float(strength)),
        },
    }


def make_demo(seed: int = 0) -> dict[str, Any]:
    """Generate the synthetic chest X-ray style demo dataset with a medium planted shortcut."""
    data = make_dataset(
        n=600,
        d=64,
        strength=DEFAULT_DEMO_STRENGTH,
        n_groups_attr=len(DEMO_LABELS),
        patients=True,
        seed=seed,
    )
    mapping = {f"group_{i}": label for i, label in enumerate(DEMO_LABELS)}
    data["A"] = np.array([mapping[str(val)] for val in data["A"]], dtype=str)
    data["meta"] = {
        "strength": float(DEFAULT_DEMO_STRENGTH),
        "kind": "planted",
        "seed": int(seed),
        "task": "pleural effusion",
        "attribute_name": "race",
        "description": (
            "Synthetic data for a chest X-ray pleural effusion demo with a medium "
            "planted race shortcut."
        ),
    }
    return data

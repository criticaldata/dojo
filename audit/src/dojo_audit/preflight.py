from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_MIN_GROUP_FAIL = 30
_MIN_GROUP_WARN = 50
_MIN_SAMPLE_FAIL = 200
_MIN_SAMPLE_WARN = 500


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, bytes):
        return value.strip() == b""
    return False


def _count_missing(arr: np.ndarray) -> int:
    if arr.size == 0:
        return 0
    if np.issubdtype(arr.dtype, np.floating):
        return int(np.isnan(arr).sum())
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        return 0
    if arr.dtype.kind == "U":
        return sum(1 for item in arr.ravel().tolist() if item.strip() == "")
    if arr.dtype.kind == "S":
        return sum(1 for item in arr.ravel().tolist() if item.strip() == b"")
    return sum(1 for item in arr.ravel().tolist() if _is_missing_scalar(item))


def _non_missing_items(arr: np.ndarray) -> list[Any]:
    if arr.size == 0:
        return []
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        return list(arr.ravel().tolist())
    return [item for item in arr.ravel().tolist() if not _is_missing_scalar(item)]


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _check(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _check_shapes(
    e_arr: np.ndarray,
    y_arr: np.ndarray,
    a_arr: np.ndarray,
    g_arr: np.ndarray | None,
) -> dict[str, str]:
    if e_arr.ndim != 2:
        return _check(
            "shapes_agree",
            "fail",
            f"Embeddings must be a 2D array, got {e_arr.ndim}D with shape {e_arr.shape}.",
        )
    if e_arr.shape[0] == 0 or e_arr.shape[1] == 0:
        return _check(
            "shapes_agree",
            "fail",
            f"Embeddings must have non-zero rows and columns, got shape {e_arr.shape}.",
        )
    if y_arr.ndim != 1:
        return _check(
            "shapes_agree",
            "fail",
            f"Labels must be a 1D array, got shape {y_arr.shape}.",
        )
    if a_arr.ndim != 1:
        return _check(
            "shapes_agree",
            "fail",
            f"Attribute must be a 1D array, got shape {a_arr.shape}.",
        )
    if g_arr is not None and g_arr.ndim != 1:
        return _check(
            "shapes_agree",
            "fail",
            f"Groups must be a 1D array, got shape {g_arr.shape}.",
        )
    lengths = {
        "embeddings": int(e_arr.shape[0]),
        "labels": int(y_arr.shape[0]),
        "attribute": int(a_arr.shape[0]),
    }
    if g_arr is not None:
        lengths["groups"] = int(g_arr.shape[0])
    if len(set(lengths.values())) != 1:
        summary = ", ".join(f"{key}={val}" for key, val in lengths.items())
        return _check("shapes_agree", "fail", f"Row counts disagree: {summary}.")
    n_rows, n_dims = int(e_arr.shape[0]), int(e_arr.shape[1])
    suffix = " with patient groups" if g_arr is not None else ""
    return _check(
        "shapes_agree",
        "pass",
        f"All inputs have {n_rows} rows (embeddings {n_rows} x {n_dims}){suffix}.",
    )


def _check_missing(
    e_arr: np.ndarray,
    y_arr: np.ndarray,
    a_arr: np.ndarray,
    g_arr: np.ndarray | None,
) -> dict[str, str]:
    missing: list[str] = []
    targets: list[tuple[str, np.ndarray]] = [
        ("embeddings", e_arr),
        ("labels", y_arr),
        ("attribute", a_arr),
    ]
    if g_arr is not None:
        targets.append(("groups", g_arr))
    for name, arr in targets:
        count = _count_missing(arr)
        if count > 0:
            missing.append(f"{name} ({count})")
    if missing:
        return _check("no_missing_values", "fail", f"Missing values found in {', '.join(missing)}.")
    names = ", ".join(name for name, _ in targets)
    return _check("no_missing_values", "pass", f"No missing values found in {names}.")


def _check_embeddings_finite(e_arr: np.ndarray) -> dict[str, str]:
    if e_arr.size == 0:
        return _check("embeddings_finite", "fail", "Embeddings array is empty.")
    try:
        numeric = np.asarray(e_arr, dtype=np.float64)
    except (TypeError, ValueError):
        return _check("embeddings_finite", "fail", "Embeddings contain non-numeric values.")
    bad = int((~np.isfinite(numeric)).sum())
    if bad > 0:
        return _check(
            "embeddings_finite",
            "fail",
            f"Embeddings contain {bad} non-finite values (NaN or Inf).",
        )
    return _check("embeddings_finite", "pass", "All embedding values are finite.")


def _check_labels_binary(y_arr: np.ndarray) -> dict[str, str]:
    valid = _non_missing_items(y_arr)
    unique_values = set(valid)
    n_unique = len(unique_values)
    if n_unique != 2:
        return _check(
            "labels_binary",
            "fail",
            f"Task labels must be binary (exactly 2 unique values), found {n_unique}.",
        )
    return _check("labels_binary", "pass", "Task labels are binary (2 unique values).")


def _group_counts(a_arr: np.ndarray) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in _non_missing_items(a_arr):
        counts[str(item)] += 1
    return dict(sorted(counts.items()))


def _check_attribute_groups(
    counts: dict[str, int],
    *,
    after_majority: bool = False,
) -> dict[str, str]:
    n_groups = len(counts)
    if n_groups < 2:
        prefix = "After patient majority vote, attribute" if after_majority else "Attribute"
        return _check(
            "attribute_groups",
            "fail",
            f"{prefix} must have at least 2 groups, found {n_groups}.",
        )
    return _check("attribute_groups", "pass", f"Attribute has {n_groups} groups.")


def _check_group_sizes(
    counts: dict[str, int],
    *,
    after_majority: bool = False,
) -> dict[str, str]:
    if not counts:
        return _check("group_sizes", "fail", "No valid attribute groups found.")
    smallest_name, smallest_size = min(counts.items(), key=lambda pair: (pair[1], pair[0]))
    prefix = "After patient majority vote, smallest" if after_majority else "Smallest"
    if smallest_size < _MIN_GROUP_FAIL:
        return _check(
            "group_sizes",
            "fail",
            f"{prefix} attribute group '{smallest_name}' has {smallest_size} rows (minimum required is {_MIN_GROUP_FAIL}).",
        )
    if smallest_size < _MIN_GROUP_WARN:
        return _check(
            "group_sizes",
            "warn",
            f"{prefix} attribute group '{smallest_name}' has {smallest_size} rows (recommended minimum is {_MIN_GROUP_WARN}).",
        )
    return _check(
        "group_sizes",
        "pass",
        f"All {len(counts)} attribute groups have at least {_MIN_GROUP_WARN} rows (smallest: {smallest_size}).",
    )


def _check_sample_size(e_arr: np.ndarray) -> dict[str, str]:
    n_rows = int(e_arr.shape[0]) if e_arr.ndim >= 1 else 0
    if n_rows < _MIN_SAMPLE_FAIL:
        return _check(
            "sample_size",
            "fail",
            f"Sample size is {n_rows} rows (minimum required is {_MIN_SAMPLE_FAIL}).",
        )
    if n_rows < _MIN_SAMPLE_WARN:
        return _check(
            "sample_size",
            "warn",
            f"Sample size is {n_rows} rows (recommended minimum is {_MIN_SAMPLE_WARN}).",
        )
    return _check(
        "sample_size",
        "pass",
        f"Sample size is {n_rows} rows (meets recommended minimum of {_MIN_SAMPLE_WARN}).",
    )


def _check_patient_consistency(a_arr: np.ndarray, g_arr: np.ndarray | None) -> dict[str, str]:
    if g_arr is None:
        return _check(
            "patient_consistency",
            "pass",
            "No patient groups provided; row-level audit will be used.",
        )
    if g_arr.ndim != 1 or a_arr.ndim != 1 or len(g_arr) != len(a_arr):
        return _check(
            "patient_consistency",
            "fail",
            "Cannot check patient consistency because groups and attribute lengths disagree.",
        )
    by_patient: dict[str, set[str]] = defaultdict(set)
    for grp, attr in zip(g_arr.tolist(), a_arr.tolist(), strict=True):
        if _is_missing_scalar(grp) or _is_missing_scalar(attr):
            continue
        by_patient[str(grp)].add(str(attr))
    n_patients = len(by_patient)
    n_inconsistent = sum(1 for values in by_patient.values() if len(values) > 1)
    if n_inconsistent > 0:
        return _check(
            "patient_consistency",
            "warn",
            f"{n_inconsistent} of {n_patients} patients have conflicting attribute values; majority vote will be applied.",
        )
    return _check(
        "patient_consistency",
        "pass",
        f"Attribute is constant within all {n_patients} patients.",
    )


def _check_fingerprints(fingerprints: dict[str, str] | None) -> dict[str, str]:
    if fingerprints is None:
        return _check(
            "file_fingerprints",
            "pass",
            "Synthetic or in-memory inputs; no file fingerprints to verify.",
        )
    if not fingerprints:
        return _check("file_fingerprints", "fail", "No file fingerprints were computed.")
    invalid = [name for name, digest in sorted(fingerprints.items()) if not _is_valid_sha256(digest)]
    if invalid:
        return _check(
            "file_fingerprints",
            "fail",
            f"Invalid SHA-256 fingerprint for: {', '.join(invalid)}.",
        )
    return _check(
        "file_fingerprints",
        "pass",
        f"Computed valid SHA-256 fingerprints for {len(fingerprints)} input files.",
    )


def apply_patient_majority(A: Any, groups: Any) -> tuple[np.ndarray, int]:
    """Assign each patient's majority attribute value to all rows for that patient."""
    a_arr = np.asarray(A)
    g_arr = np.asarray(groups)
    if a_arr.ndim != 1 or g_arr.ndim != 1:
        raise ValueError("Attribute and groups must be 1D arrays.")
    if len(a_arr) != len(g_arr):
        raise ValueError(
            f"Attribute and groups lengths disagree: {len(a_arr)} vs {len(g_arr)}."
        )
    if len(a_arr) == 0:
        return a_arr.copy(), 0

    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(g_arr.tolist()):
        by_group[str(grp)].append(idx)

    out = np.empty_like(a_arr)
    n_inconsistent = 0
    for indices in by_group.values():
        idx_arr = np.asarray(indices, dtype=np.int64)
        values = a_arr[idx_arr]
        if a_arr.dtype != object:
            uniq, counts = np.unique(values, return_counts=True)
            winner = uniq[int(np.argmax(counts))]
            n_inconsistent += int(len(uniq) > 1)
        else:
            counts_map: Counter[Any] = Counter(values.tolist())
            winner = min(counts_map.items(), key=lambda pair: (-pair[1], str(pair[0])))[0]
            n_inconsistent += int(len(counts_map) > 1)
        out[idx_arr] = winner
    return out, n_inconsistent


def _check_row_alignment(
    row_ids: dict[str, np.ndarray] | None, n_rows: int, grouped: bool
) -> dict[str, str]:
    name = "row_alignment"
    if row_ids is None:
        return _check(name, "warn", "Row order unverified. Supply --row-id-column to check it.")
    required = ["embeddings", "labels", "attribute"]
    if grouped:
        required.append("groups")
    for role in required:
        ids = row_ids.get(role)
        if ids is None or ids.shape != (n_rows,) or _count_missing(ids):
            return _check(name, "fail", f"Expected one nonempty ID per row in {role}.")
        if len(set(ids.tolist())) != n_rows:
            return _check(name, "fail", f"Duplicate row IDs in {role}.")
        if not np.array_equal(ids, row_ids["embeddings"]):
            return _check(name, "fail", f"Row IDs or order differ between embeddings and {role}.")
    return _check(name, "pass", f"All {n_rows} unique row IDs match in order.")


def _check_conditional_overlap(
    labels: np.ndarray, attributes: np.ndarray, groups: np.ndarray | None
) -> dict[str, str]:
    by_stratum: dict[frozenset[Any], set[str]] = defaultdict(set)
    if groups is None:
        for label, attr in zip(labels, attributes, strict=True):
            by_stratum[frozenset([label])].add(str(attr))
    else:
        patient_labels: dict[str, set[Any]] = defaultdict(set)
        patient_attributes: dict[str, str] = {}
        for group, label, attr in zip(groups, labels, attributes, strict=True):
            patient_labels[str(group)].add(label)
            patient_attributes[str(group)] = str(attr)
        for patient, pattern in patient_labels.items():
            by_stratum[frozenset(pattern)].add(patient_attributes[patient])

    varying = sum(len(values) > 1 for values in by_stratum.values())
    if not varying:
        return _check(
            "conditional_overlap",
            "fail",
            "No attribute variation within label strata. Conditional permutations cannot change the attribute.",
        )
    return _check(
        "conditional_overlap",
        "pass",
        f"Attribute varies in {varying} of {len(by_stratum)} permutation strata.",
    )


def run_preflight(
    E: Any,
    Y: Any,
    A: Any,
    groups: Any | None = None,
    *,
    fingerprints: dict[str, str] | None = None,
    n_folds: int = 5,
    row_ids: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run all preflight input checks and return the preflight status block."""
    e_arr = np.asarray(E)
    y_arr = np.asarray(Y)
    a_arr = np.asarray(A)
    g_arr = None if groups is None else np.asarray(groups)
    shapes_check = _check_shapes(e_arr, y_arr, a_arr, g_arr)
    missing_check = _check_missing(e_arr, y_arr, a_arr, g_arr)
    patient_check = _check_patient_consistency(a_arr, g_arr)

    after_majority = False
    harmonized = a_arr
    if (
        g_arr is not None
        and shapes_check["status"] == "pass"
        and missing_check["status"] == "pass"
        and patient_check["status"] == "warn"
    ):
        harmonized, _ = apply_patient_majority(a_arr, g_arr)
        after_majority = True

    counts = _group_counts(harmonized)
    checks = [
        shapes_check,
        missing_check,
        _check_embeddings_finite(e_arr),
        _check_labels_binary(y_arr),
        _check_attribute_groups(counts, after_majority=after_majority),
        _check_group_sizes(counts, after_majority=after_majority),
        _check_sample_size(e_arr),
        patient_check,
        _check_fingerprints(fingerprints),
    ]
    if shapes_check["status"] == "pass" and (row_ids is not None or fingerprints is not None):
        checks.append(_check_row_alignment(row_ids, len(y_arr), g_arr is not None))
    if shapes_check["status"] == "pass" and missing_check["status"] == "pass":
        if g_arr is not None:
            patients = len(set(g_arr.astype(str).tolist()))
            checks.append(
                _check(
                    "patient_folds",
                    "pass" if patients >= n_folds else "fail",
                    f"{patients} distinct patients for {n_folds} patient-disjoint folds.",
                )
            )
        checks.append(_check_conditional_overlap(y_arr, harmonized, g_arr))
    ok = all(item["status"] != "fail" for item in checks)
    return {"ok": ok, "checks": checks}

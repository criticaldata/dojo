from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SUPPORTED_SUFFIXES = (".npy", ".csv", ".parquet")
_MISSING_TOKENS = frozenset({"na", "n/a", "nan", "null", "none"})
_BOOL_TOKENS = frozenset({"true", "false"})


def _ensure_exists(path: str | Path) -> Path:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    return file_path


def _is_float_token(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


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


def _read_parquet(file_path: Path) -> pd.DataFrame:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading .parquet files requires pyarrow. Install it with: pip install 'dojo-audit[parquet]'."
        ) from exc
    table = pq.read_table(file_path)
    frame: pd.DataFrame = table.to_pandas()
    return frame


def _read_csv_rows(file_path: Path) -> list[list[str]]:
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        return [row for row in reader if any(cell.strip() != "" for cell in row)]


def _embeddings_row_is_header(row: list[str]) -> bool:
    for cell in row:
        stripped = cell.strip()
        if stripped != "" and not _is_float_token(stripped):
            return True
    return False


def _single_column_has_header(values: list[str]) -> bool:
    if len(values) < 2:
        return False
    first = values[0].strip()
    tail = [value.strip() for value in values[1:]]
    lowered = first.lower()
    if first == "" or _is_float_token(first) or lowered in _MISSING_TOKENS or lowered in _BOOL_TOKENS:
        return False
    non_empty_tail = [value for value in tail if value != ""]
    if non_empty_tail and all(_is_float_token(value) for value in non_empty_tail):
        return True
    if first in tail:
        return False
    if _has_digit(first) and any(_has_digit(value) for value in non_empty_tail):
        return False
    return True


def _series_to_array(series: pd.Series) -> np.ndarray:
    if series.isna().any():
        return np.asarray(series.to_numpy())
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return np.asarray(series.to_numpy())
    return np.asarray(series.astype(str).to_numpy(dtype=str))


def _load_npy(file_path: Path) -> np.ndarray:
    try:
        loaded = np.load(file_path, allow_pickle=False)
    except (ValueError, EOFError, OSError) as exc:
        if "pickle" in str(exc).lower():
            raise ValueError(
                f"Could not load {file_path.name} without pickle. Save arrays with standard numeric or Unicode dtypes."
            ) from exc
        raise ValueError(f"Could not load .npy file {file_path.name}: {exc}") from exc
    if isinstance(loaded, np.lib.npyio.NpzFile):
        loaded.close()
        raise ValueError(f"{file_path.name} is an .npz archive, not a single .npy array.")
    return np.asarray(loaded)


def _to_float_matrix(raw: np.ndarray, file_path: Path) -> np.ndarray:
    if raw.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array, got shape {raw.shape} in {file_path.name}.")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"Embeddings file contains no data: {file_path.name}.")
    if np.issubdtype(raw.dtype, np.floating):
        return raw
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Embeddings file contains non-numeric values: {file_path.name}.") from exc


def _frame_to_float_matrix(frame: pd.DataFrame, file_path: Path) -> np.ndarray:
    if frame.empty or frame.shape[1] == 0:
        raise ValueError(f"Embeddings file contains no data: {file_path.name}.")
    if frame.shape[1] == 1:
        first = frame.iloc[0, 0]
        if isinstance(first, (list, tuple, np.ndarray)):
            try:
                stacked = np.vstack([np.asarray(item, dtype=np.float64) for item in frame.iloc[:, 0]])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Embeddings column could not be converted to a 2D float array: {file_path.name}.") from exc
            return _to_float_matrix(stacked, file_path)
    try:
        raw = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Embeddings file contains non-numeric values: {file_path.name}.") from exc
    return _to_float_matrix(np.asarray(raw), file_path)


def _select_frame_column(frame: pd.DataFrame, column: str | None, file_path: Path) -> np.ndarray:
    if frame.empty and frame.shape[1] == 0:
        raise ValueError(f"Input table is empty: {file_path.name}.")
    if column is not None:
        if column not in frame.columns:
            available = ", ".join(str(name) for name in frame.columns)
            raise ValueError(
                f"Column '{column}' was not found in {file_path.name}. Available columns: {available}."
            )
        return _series_to_array(frame[column])
    if frame.shape[1] != 1:
        available = ", ".join(str(name) for name in frame.columns)
        raise ValueError(
            f"{file_path.name} has {frame.shape[1]} columns ({available}). Specify a column name."
        )
    return _series_to_array(frame.iloc[:, 0])


def _count_groups(values: np.ndarray) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in values.tolist():
        if not _is_missing_scalar(item):
            counts[str(item)] += 1
    return dict(sorted(counts.items()))


def _count_patients(groups: np.ndarray) -> int:
    seen = {str(item) for item in groups.tolist() if not _is_missing_scalar(item)}
    return len(seen)


def sha256_file(path: str | Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file."""
    file_path = _ensure_exists(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_embeddings(path: str | Path) -> np.ndarray:
    """Load a 2D float embedding matrix from a .npy, .csv, or .parquet file."""
    file_path = _ensure_exists(path)
    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        return _to_float_matrix(_load_npy(file_path), file_path)
    if suffix == ".csv":
        rows = _read_csv_rows(file_path)
        if not rows:
            raise ValueError(f"Embeddings file is empty: {file_path.name}.")
        header = 0 if _embeddings_row_is_header(rows[0]) else None
        frame = pd.read_csv(file_path, header=header)
        return _frame_to_float_matrix(frame, file_path)
    if suffix == ".parquet":
        frame = _read_parquet(file_path)
        return _frame_to_float_matrix(frame, file_path)
    supported = ", ".join(_SUPPORTED_SUFFIXES)
    raise ValueError(f"Unsupported embeddings format '{suffix}'. Use one of: {supported}.")


def load_column(
    path: str | Path, column: str | None = None, *, identifier: bool = False
) -> np.ndarray:
    """Load a 1D column of labels, attributes, or group IDs from .npy, .csv, or .parquet."""
    file_path = _ensure_exists(path)
    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        if column is not None:
            raise ValueError(
                f"Column selection ('{column}') is only supported for .csv and .parquet files, not .npy."
            )
        arr = _load_npy(file_path)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 1:
            raise ValueError(f"Expected a 1D column in {file_path.name}, got shape {arr.shape}.")
        return arr
    if suffix == ".csv":
        rows = _read_csv_rows(file_path)
        if not rows:
            raise ValueError(f"CSV file is empty: {file_path.name}.")
        if column is not None:
            frame = pd.read_csv(file_path, header=0, dtype=str if identifier else None)
            return _select_frame_column(frame, column, file_path)
        n_cols = len(rows[0])
        if n_cols != 1:
            header_preview = ", ".join(cell.strip() for cell in rows[0])
            raise ValueError(
                f"{file_path.name} has {n_cols} columns ({header_preview}). Specify a column name."
            )
        has_header = _single_column_has_header([row[0] for row in rows])
        frame = pd.read_csv(
            file_path, header=0 if has_header else None, dtype=str if identifier else None
        )
        return _series_to_array(frame.iloc[:, 0])
    if suffix == ".parquet":
        frame = _read_parquet(file_path)
        return _select_frame_column(frame, column, file_path)
    supported = ", ".join(_SUPPORTED_SUFFIXES)
    raise ValueError(f"Unsupported column format '{suffix}'. Use one of: {supported}.")


def _keyed_table(
    path: Path, key: str, *, patient_ids: bool = False
) -> tuple[np.ndarray, pd.DataFrame]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        if header.count(key) != 1:
            raise ValueError(f"Expected exactly one row ID column '{key}' in {path.name}.")
        frame = pd.read_csv(
            path, dtype=str if patient_ids else {key: str}, skip_blank_lines=False
        )
    elif suffix == ".parquet":
        frame = _read_parquet(path)
    else:
        raise ValueError("--row-id-column requires CSV or Parquet tables for every input.")
    if list(frame.columns).count(key) != 1:
        raise ValueError(f"Expected exactly one row ID column '{key}' in {path.name}.")
    ids = frame.pop(key)
    return ids.astype("string").fillna("").to_numpy(dtype=str), frame


def load_inputs(
    embeddings_path: str | Path,
    labels_path: str | Path,
    attribute_path: str | Path,
    groups_path: str | Path | None = None,
    *,
    label_column: str | None = None,
    attribute_column: str | None = None,
    groups_column: str | None = None,
    row_id_column: str | None = None,
) -> dict[str, Any]:
    """Load audit input arrays together with file metadata and SHA-256 fingerprints."""
    emb_file = _ensure_exists(embeddings_path)
    lbl_file = _ensure_exists(labels_path)
    attr_file = _ensure_exists(attribute_path)
    grp_file = _ensure_exists(groups_path) if groups_path is not None else None

    row_ids: dict[str, np.ndarray] | None = None
    if row_id_column is None:
        embeddings = load_embeddings(emb_file)
        labels = load_column(lbl_file, column=label_column)
        attribute = load_column(attr_file, column=attribute_column)
        groups = (
            load_column(grp_file, column=groups_column, identifier=True)
            if grp_file is not None
            else None
        )
    else:
        if not isinstance(row_id_column, str) or not row_id_column.strip():
            raise ValueError("Expected a nonempty row ID column name.")
        row_ids = {}
        row_ids["embeddings"], frame = _keyed_table(emb_file, row_id_column)
        embeddings = _frame_to_float_matrix(frame, emb_file)
        row_ids["labels"], frame = _keyed_table(lbl_file, row_id_column)
        labels = _select_frame_column(frame, label_column, lbl_file)
        row_ids["attribute"], frame = _keyed_table(attr_file, row_id_column)
        attribute = _select_frame_column(frame, attribute_column, attr_file)
        groups = None
        if grp_file is not None:
            row_ids["groups"], frame = _keyed_table(grp_file, row_id_column, patient_ids=True)
            groups = _select_frame_column(frame, groups_column, grp_file)

    emb_sha = sha256_file(emb_file)
    lbl_sha = sha256_file(lbl_file)
    attr_sha = sha256_file(attr_file)

    labels_meta: dict[str, Any] = {
        "path": str(lbl_file),
        "sha256": lbl_sha,
        "n": int(len(labels)),
    }
    if label_column is not None:
        labels_meta["column"] = label_column

    attribute_meta: dict[str, Any] = {
        "path": str(attr_file),
        "sha256": attr_sha,
        "n": int(len(attribute)),
        "groups": _count_groups(attribute),
    }
    if attribute_column is not None:
        attribute_meta["column"] = attribute_column

    fingerprints: dict[str, str] = {
        "embeddings": emb_sha,
        "labels": lbl_sha,
        "attribute": attr_sha,
    }

    groups_meta: dict[str, Any] | None = None
    if grp_file is not None and groups is not None:
        grp_sha = sha256_file(grp_file)
        fingerprints["groups"] = grp_sha
        groups_meta = {
            "path": str(grp_file),
            "sha256": grp_sha,
            "n_patients": _count_patients(groups),
        }
        if groups_column is not None:
            groups_meta["column"] = groups_column

    inputs_meta: dict[str, Any] = {
        "embeddings": {
            "path": str(emb_file),
            "sha256": emb_sha,
            "shape": [int(embeddings.shape[0]), int(embeddings.shape[1])],
        },
        "labels": labels_meta,
        "attribute": attribute_meta,
        "groups": groups_meta,
    }

    if row_id_column is not None:
        inputs_meta["row_id_column"] = row_id_column

    return {
        "row_ids": row_ids,
        "E": embeddings,
        "Y": labels,
        "A": attribute,
        "groups": groups,
        "inputs": inputs_meta,
        "fingerprints": fingerprints,
    }

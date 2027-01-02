from __future__ import annotations

import base64
import math
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from threading import RLock
from typing import Any

import numpy as np
import torch
from shortcut_detect.audit import (
    PRIMARY,
    AuditConfig,
    AuditResult,
    DetectorResult,
    conditional_audit,
)
from shortcut_detect.audit import benjamini_hochberg as benjamini_hochberg
from shortcut_detect.audit.report import (
    HEADERS,
    LABELS,
    _figure_png,
    _table_rows,
    summary_text,
)
from threadpoolctl import threadpool_info, threadpool_limits

NUMERICAL_THREADS = 1
_pool_lock = RLock()


def _torch_mkl_threads() -> int | None:
    """Read the internal MKL limit when PyTorch exposes it in its CPU diagnostics."""
    match = re.search(r"mkl_get_max_threads\(\)\s*:\s*([1-9]\d*)", torch.__config__.parallel_info())
    return int(match[1]) if match else None


@contextmanager
def _numerical_scope() -> Iterator[None]:
    """Load lazy pools first and cover PyTorch's internally linked MKL too.

    Some BLAS pools are process-wide. Keep overlapping DOJO calls serialized
    until both the intra-op count and the visible pool limits are restored.
    An outer pool context may have changed OpenMP independently of MKL.
    """
    import_module("sklearn.cluster")
    with _pool_lock:
        previous = _torch_mkl_threads() or torch.get_num_threads()
        with threadpool_limits(limits=NUMERICAL_THREADS):
            if any(pool["num_threads"] != NUMERICAL_THREADS for pool in threadpool_info()):
                raise ValueError(
                    "Cannot limit a numerical thread pool. Run the audit in a separate process."
                )
            try:
                torch.set_num_threads(NUMERICAL_THREADS)
                if torch.get_num_threads() != NUMERICAL_THREADS or _torch_mkl_threads() not in (
                    None,
                    NUMERICAL_THREADS,
                ):
                    raise ValueError("Cannot limit PyTorch threads. Run in a separate process.")
                yield
            finally:
                torch.set_num_threads(previous)


def _clean_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _to_float_or_nan(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _clean_float(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_value(item) for item in value.tolist()]
    return str(value)


def _encode_labels(labels: Any) -> np.ndarray:
    arr = np.asarray(labels)
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        return np.asarray(arr, dtype=np.int64)
    if np.issubdtype(arr.dtype, np.floating):
        if np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr)):
            return np.asarray(arr, dtype=np.int64)
    _, codes = np.unique(arr.astype(str), return_inverse=True)
    return np.asarray(codes, dtype=np.int64)


def _serialize_detector(det: DetectorResult) -> dict[str, Any]:
    return {
        "detector": str(det.detector),
        "statistic": _clean_float(det.statistic),
        "null_mean": _clean_float(det.null_mean),
        "null_sd": _clean_float(det.null_sd),
        "z": _clean_float(det.z),
        "p_value": _clean_float(det.p_value),
        "p_bh": _clean_float(det.p_bh),
        "flag": bool(det.flag),
        "ci_low": _clean_float(det.ci_low),
        "ci_high": _clean_float(det.ci_high),
        "n_permutations": int(det.n_permutations),
        "seconds": _clean_float(det.seconds),
        "note": str(det.note),
        "repeat_sd": _clean_float(det.repeat_sd),
        "n_repeats": int(det.n_repeats),
    }


def _reconstruct_audit_result(audit: dict[str, Any]) -> AuditResult:
    detectors_raw = audit.get("detectors") or []
    results: dict[str, DetectorResult] = {}
    default_perms = 0
    for item in detectors_raw:
        name = str(item["detector"])
        n_perm = int(item.get("n_permutations", 0))
        if default_perms == 0 and n_perm > 0:
            default_perms = n_perm
        results[name] = DetectorResult(
            detector=name,
            statistic=_to_float_or_nan(item.get("statistic")),
            null_mean=_to_float_or_nan(item.get("null_mean")),
            null_sd=_to_float_or_nan(item.get("null_sd")),
            z=_to_float_or_nan(item.get("z")),
            p_value=_to_float_or_nan(item.get("p_value")),
            p_bh=_to_float_or_nan(item.get("p_bh")),
            flag=bool(item.get("flag", False)),
            ci_low=_to_float_or_nan(item.get("ci_low")),
            ci_high=_to_float_or_nan(item.get("ci_high")),
            n_permutations=n_perm,
            seconds=float(item.get("seconds") or 0.0),
            note=str(item.get("note") or ""),
            repeat_sd=_to_float_or_nan(item.get("repeat_sd")),
            n_repeats=int(item.get("n_repeats", 1)),
        )
    cfg = dict(audit.get("config") or {})
    if "alpha" not in cfg:
        cfg["alpha"] = float(audit.get("alpha", 0.05))
    if "n_permutations" not in cfg:
        cfg["n_permutations"] = default_perms
    return AuditResult(
        n=int(audit.get("n", 0)),
        n_groups=int(audit.get("n_groups", 0)),
        groups=[str(group) for group in (audit.get("groups") or [])],
        group_sizes={str(k): int(v) for k, v in (audit.get("group_sizes") or {}).items()},
        fold_strata=str(audit.get("fold_strata") or ""),
        config=cfg,
        results=results,
        n_inconsistent_groups=int(audit.get("n_inconsistent_groups", 0)),
        attribute_level=str(audit.get("attribute_level") or "image"),
    )


def run_audit(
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
    """Run the ShortKit-ML conditional audit and return a JSON-safe audit block."""
    config = AuditConfig(
        n_permutations=n_permutations,
        n_permutations_probe=n_permutations_probe,
        alpha=alpha,
        n_folds=n_folds,
        n_bootstrap=n_bootstrap,
        seed=seed,
        cv_repeats=cv_repeats,
    )
    y_encoded = _encode_labels(Y)
    with _numerical_scope():
        result = conditional_audit(
            np.asarray(E),
            np.asarray(A),
            y_encoded,
            config=config,
            groups=None if groups is None else np.asarray(groups),
        )
    return {
        "n": int(result.n),
        "n_groups": int(result.n_groups),
        "groups": [str(group) for group in result.groups],
        "group_sizes": {str(k): int(v) for k, v in result.group_sizes.items()},
        "primary": PRIMARY,
        "alpha": float(alpha),
        "fold_strata": str(result.fold_strata),
        "n_inconsistent_groups": int(result.n_inconsistent_groups),
        "attribute_level": str(result.attribute_level),
        "config": _sanitize_value(result.config),
        "detectors": [_serialize_detector(det) for det in result.results.values()],
    }


def build_report_section(
    audit: dict[str, Any],
    attribute: str = "the attribute",
    task: str = "the task label",
) -> dict[str, Any]:
    """Build ShortKit-ML summary text, base64 PNG figure, and detector table rows."""
    result = _reconstruct_audit_result(audit)
    summary = summary_text(result, attribute=attribute, task=task)
    figure_png_b64 = ""
    if result.results:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="This figure includes Axes that are not compatible with tight_layout",
                category=UserWarning,
            )
            png_bytes = _figure_png(result, attribute=attribute)
        figure_png_b64 = base64.b64encode(png_bytes).decode("ascii")
    return {
        "summary": summary,
        "figure_png_b64": figure_png_b64,
        "headers": list(HEADERS),
        "rows": _table_rows(result),
        "labels": dict(LABELS),
    }

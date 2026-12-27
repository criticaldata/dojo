from __future__ import annotations

import json
import math
import platform
import time
import tracemalloc
from collections.abc import Callable
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, TypeVar

from dojo_audit import __version__
from dojo_audit.verdict import LIMITATIONS

SCHEMA_VERSION = "0.1"

REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "dojo_version",
    "created_utc",
    "command",
    "inputs",
    "environment",
    "config",
    "preflight",
    "selftest",
    "audit",
    "verdict",
    "limitations",
    "runtime",
)

DETECTOR_NUMERIC_FIELDS: tuple[str, ...] = (
    "statistic",
    "null_mean",
    "null_sd",
    "z",
    "p_value",
    "p_bh",
    "ci_low",
    "ci_high",
)

SELFTEST_NUMERIC_FIELDS: tuple[str, ...] = (
    "strength",
    "statistic",
    "p_value",
    "p_bh",
)

SELFTEST_BOOL_FIELDS: tuple[str, ...] = (
    "expected_flag",
    "primary_flag",
    "correct",
)

T = TypeVar("T")


def _package_version(dist_name: str, *, fallback: str | None = None) -> str | None:
    try:
        return metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        return fallback


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _compare_optional_number(
    label: str,
    expected: Any,
    actual: Any,
    *,
    rtol: float,
    atol: float,
    diffs: list[str],
) -> None:
    if expected is None and actual is None:
        return
    if expected is None or actual is None:
        diffs.append(f"{label}: expected {expected!r}, got {actual!r}")
        return
    exp_num = _as_finite_float(expected)
    act_num = _as_finite_float(actual)
    if exp_num is None or act_num is None:
        diffs.append(f"{label}: expected numeric {expected!r}, got {actual!r}")
        return
    if not math.isclose(exp_num, act_num, rel_tol=rtol, abs_tol=atol):
        diffs.append(f"{label}: expected {exp_num!r}, got {act_num!r}")


def _index_by_key(items: Any, key: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    if not isinstance(items, list):
        return indexed
    for item in items:
        if isinstance(item, dict) and key in item:
            indexed[str(item[key])] = item
    return indexed


def _ordered_union_keys(
    left: dict[str, Any],
    right: dict[str, Any],
) -> list[str]:
    keys = list(left.keys())
    for key in right:
        if key not in left:
            keys.append(key)
    return keys


def _compare_audit(
    expected_audit: Any,
    actual_audit: Any,
    *,
    rtol: float,
    atol: float,
    diffs: list[str],
) -> None:
    if expected_audit is None and actual_audit is None:
        return
    if not isinstance(expected_audit, dict) or not isinstance(actual_audit, dict):
        diffs.append(f"audit: expected {type(expected_audit).__name__}, got {type(actual_audit).__name__}")
        return
    exp_primary = expected_audit.get("primary")
    act_primary = actual_audit.get("primary")
    if exp_primary != act_primary:
        diffs.append(f"audit.primary: expected {exp_primary!r}, got {act_primary!r}")
    exp_detectors = _index_by_key(expected_audit.get("detectors", []), "detector")
    act_detectors = _index_by_key(actual_audit.get("detectors", []), "detector")
    for name in _ordered_union_keys(exp_detectors, act_detectors):
        if name not in act_detectors:
            diffs.append(f"audit.detectors.{name}: missing in actual record")
            continue
        if name not in exp_detectors:
            diffs.append(f"audit.detectors.{name}: unexpected in actual record")
            continue
        exp_det = exp_detectors[name]
        act_det = act_detectors[name]
        if exp_det.get("flag") != act_det.get("flag"):
            diffs.append(
                f"audit.detectors.{name}.flag: expected {exp_det.get('flag')!r}, got {act_det.get('flag')!r}"
            )
        for field in DETECTOR_NUMERIC_FIELDS:
            _compare_optional_number(
                f"audit.detectors.{name}.{field}",
                exp_det.get(field),
                act_det.get(field),
                rtol=rtol,
                atol=atol,
                diffs=diffs,
            )


def _compare_selftest(
    expected_selftest: Any,
    actual_selftest: Any,
    *,
    rtol: float,
    atol: float,
    diffs: list[str],
) -> None:
    if not isinstance(expected_selftest, dict) or not isinstance(actual_selftest, dict):
        return
    if expected_selftest.get("ok") != actual_selftest.get("ok"):
        diffs.append(
            f"selftest.ok: expected {expected_selftest.get('ok')!r}, got {actual_selftest.get('ok')!r}"
        )
    exp_cases = _index_by_key(expected_selftest.get("cases", []), "name")
    act_cases = _index_by_key(actual_selftest.get("cases", []), "name")
    for name in _ordered_union_keys(exp_cases, act_cases):
        if name not in act_cases:
            diffs.append(f"selftest.cases.{name}: missing in actual record")
            continue
        if name not in exp_cases:
            diffs.append(f"selftest.cases.{name}: unexpected in actual record")
            continue
        exp_case = exp_cases[name]
        act_case = act_cases[name]
        for field in SELFTEST_BOOL_FIELDS:
            if exp_case.get(field) != act_case.get(field):
                diffs.append(
                    f"selftest.cases.{name}.{field}: expected {exp_case.get(field)!r}, got {act_case.get(field)!r}"
                )
        for field in SELFTEST_NUMERIC_FIELDS:
            if field in exp_case or field in act_case:
                _compare_optional_number(
                    f"selftest.cases.{name}.{field}",
                    exp_case.get(field),
                    act_case.get(field),
                    rtol=rtol,
                    atol=atol,
                    diffs=diffs,
                )


def collect_environment() -> dict[str, str | None]:
    """Collect runtime environment and installed package versions."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dojo_audit": _package_version("dojo-audit", fallback=__version__),
        "shortkit_ml": _package_version("shortkit-ml"),
        "numpy": _package_version("numpy"),
        "torch": _package_version("torch"),
    }


def build_record(
    *,
    command: str,
    inputs: dict[str, Any],
    config: dict[str, Any],
    preflight: dict[str, Any],
    selftest: dict[str, Any] | None,
    audit: dict[str, Any] | None,
    verdict: dict[str, Any],
    runtime: dict[str, Any],
    environment: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build a schema 0.1 audit record dictionary."""
    return {
        "schema_version": SCHEMA_VERSION,
        "dojo_version": __version__,
        "created_utc": created_utc if created_utc is not None else _utc_now_iso(),
        "command": command,
        "inputs": inputs,
        "environment": dict(environment) if environment is not None else collect_environment(),
        "config": config,
        "preflight": preflight,
        "selftest": selftest,
        "audit": audit,
        "verdict": verdict,
        "limitations": list(limitations) if limitations is not None else list(LIMITATIONS),
        "runtime": runtime,
    }


def write_record(record: dict[str, Any], path: str | Path) -> Path:
    """Write a record dictionary as UTF-8 JSON without NaN values."""
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload, encoding="utf-8")
    return target


def read_record(path: str | Path) -> dict[str, Any]:
    """Read a JSON audit record and validate its schema version and top-level keys."""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(raw, dict):
        raise ValueError("Record JSON must decode to a top-level object.")
    schema_version = raw.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported record schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}."
        )
    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in raw]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Record is missing required top-level keys: {joined}.")
    return raw


def measure_runtime(
    fn: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> tuple[T, dict[str, float]]:
    """Run a callable and return its result with elapsed seconds and peak memory in MB."""
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    start = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        elapsed = time.perf_counter() - start
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    runtime = {
        "seconds": float(elapsed),
        "peak_memory_mb": float(peak_bytes) / (1024.0 * 1024.0),
    }
    return result, runtime


def compare_records(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Compare recorded preflight checks, verdict, detector outputs, and self-test cases."""
    diffs: list[str] = []

    exp_pf = expected.get("preflight")
    act_pf = actual.get("preflight")
    exp_checks = _index_by_key(exp_pf.get("checks") if isinstance(exp_pf, dict) else None, "name")
    act_checks = _index_by_key(act_pf.get("checks") if isinstance(act_pf, dict) else None, "name")
    for name, check in exp_checks.items():
        recorded = check.get("status")
        observed = act_checks.get(name, {}).get("status")
        if recorded != observed:
            diffs.append(f"preflight.{name}: expected {recorded!r}, got {observed!r}")

    exp_verdict = expected.get("verdict")
    act_verdict = actual.get("verdict")
    exp_status = exp_verdict.get("status") if isinstance(exp_verdict, dict) else None
    act_status = act_verdict.get("status") if isinstance(act_verdict, dict) else None
    if exp_status != act_status:
        diffs.append(f"verdict.status: expected {exp_status!r}, got {act_status!r}")

    _compare_audit(
        expected.get("audit"),
        actual.get("audit"),
        rtol=rtol,
        atol=atol,
        diffs=diffs,
    )
    _compare_selftest(
        expected.get("selftest"),
        actual.get("selftest"),
        rtol=rtol,
        atol=atol,
        diffs=diffs,
    )

    return {"match": len(diffs) == 0, "diffs": diffs}

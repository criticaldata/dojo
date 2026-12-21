from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from dojo_audit.synthetic import make_dataset

AuditFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], dict[str, Any]]

BATTERY: dict[str, float] = {
    "planted_weak": 0.35,
    "planted_medium": 0.7,
    "planted_strong": 1.0,
    "decoy": 0.0,
}

REQUIRED_CASES: tuple[str, ...] = ("planted_medium", "planted_strong", "decoy")
QUICK_SHAPE: tuple[int, int] = (300, 32)
FULL_SHAPE: tuple[int, int] = (600, 64)


def _clean_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def _extract_primary(audit: dict[str, Any]) -> dict[str, Any]:
    primary_name = str(audit.get("primary", "probe"))
    detectors = audit.get("detectors")
    if not isinstance(detectors, list):
        raise ValueError("audit block must include a detectors list")
    for entry in detectors:
        if isinstance(entry, dict) and entry.get("detector") == primary_name:
            return entry
    raise ValueError(f"primary detector '{primary_name}' not found in audit block")


def _case_seed(seed: int, index: int) -> int:
    return int(seed) * 100 + index


def run_selftest(audit_fn: AuditFn, seed: int = 0, quick: bool = True) -> dict[str, Any]:
    """Run the planted-shortcut and decoy self-test battery using the given audit function."""
    n, d = QUICK_SHAPE if quick else FULL_SHAPE
    cases: list[dict[str, Any]] = []
    for index, (name, strength) in enumerate(BATTERY.items()):
        dataset = make_dataset(
            n=n,
            d=d,
            strength=strength,
            n_groups_attr=2,
            patients=True,
            seed=_case_seed(seed, index),
        )
        audit = audit_fn(dataset["E"], dataset["A"], dataset["Y"], dataset["groups"])
        primary = _extract_primary(audit)
        expected_flag = strength > 0.0
        primary_flag = bool(primary["flag"])
        cases.append(
            {
                "name": name,
                "strength": float(strength),
                "expected_flag": expected_flag,
                "primary_flag": primary_flag,
                "statistic": float(primary["statistic"]),
                "p_value": float(primary["p_value"]),
                "p_bh": _clean_optional_float(primary.get("p_bh")),
                "correct": primary_flag is expected_flag,
            }
        )
    ok = all(case["correct"] for case in cases if case["name"] in REQUIRED_CASES)
    return {
        "ok": ok,
        "quick": bool(quick),
        "cases": cases,
    }


def evaluate_selftest_rates(
    audit_fn: AuditFn,
    seeds: Sequence[int],
    quick: bool = True,
) -> dict[str, Any]:
    """Evaluate self-test detection and pass rates across multiple seeds."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed")
    runs = [run_selftest(audit_fn, seed=s, quick=quick) for s in seed_list]
    n_seeds = len(seed_list)
    ok_count = sum(1 for run in runs if run["ok"])
    summary_cases: list[dict[str, Any]] = []
    for index, (name, strength) in enumerate(BATTERY.items()):
        case_runs = [run["cases"][index] for run in runs]
        flagged = sum(1 for c in case_runs if c["primary_flag"])
        stats = [float(c["statistic"]) for c in case_runs]
        p_vals = [float(c["p_value"]) for c in case_runs]
        summary_cases.append(
            {
                "name": name,
                "strength": float(strength),
                "expected_flag": strength > 0.0,
                "flagged": flagged,
                "n_seeds": n_seeds,
                "detection_rate": flagged / n_seeds,
                "mean_statistic": sum(stats) / n_seeds,
                "mean_p_value": sum(p_vals) / n_seeds,
            }
        )
    return {
        "quick": bool(quick),
        "seeds": seed_list,
        "n_seeds": n_seeds,
        "ok_count": ok_count,
        "ok_rate": ok_count / n_seeds,
        "cases": summary_cases,
    }

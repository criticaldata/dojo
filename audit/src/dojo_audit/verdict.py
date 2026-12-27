from __future__ import annotations

import math
from typing import Any

from dojo_audit import __version__

LIMITATIONS: tuple[str, ...] = (
    "A flag means the attribute can be read from the embeddings beyond what the task label explains; it is shortcut potential, not proof the model uses it.",
    "The verdict holds only for this population, data source, preprocessing and model version.",
    "Detection only: version 0 does not suggest or apply fixes.",
    "Self-test thresholds and the verdict rule are version 0 proposals.",
)

VALID_STATUSES: tuple[str, ...] = (
    "passed",
    "warned",
    "failed",
    "insufficient_evidence",
)


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _build_conditions(population: str, data_source: str, code_version: str) -> str:
    return (
        f"This verdict holds only for population {population}, data source {data_source}, "
        f"and dojo-audit version {code_version}. "
        "A flag means shortcut potential in the embeddings, not proof that the model relies on it."
    )


def _failed_check_names(preflight: dict[str, Any]) -> list[str]:
    checks = preflight.get("checks", [])
    if not isinstance(checks, list):
        return []
    return [
        str(check.get("name", "unknown"))
        for check in checks
        if isinstance(check, dict) and check.get("status") == "fail"
    ]


def _failed_selftest_cases(selftest: dict[str, Any]) -> list[str]:
    cases = selftest.get("cases", [])
    if not isinstance(cases, list):
        return []
    return [
        str(case.get("name", "unknown"))
        for case in cases
        if isinstance(case, dict) and case.get("correct") is False
    ]


def _extract_alpha(audit: dict[str, Any]) -> float:
    raw = _as_finite_float(audit.get("alpha"))
    if raw is not None:
        return raw
    config = audit.get("config")
    if isinstance(config, dict):
        config_alpha = _as_finite_float(config.get("alpha"))
        if config_alpha is not None:
            return config_alpha
    return 0.05


def _find_primary_detector(
    detectors: list[dict[str, Any]],
    primary_name: str,
) -> dict[str, Any] | None:
    for detector in detectors:
        if str(detector.get("detector", "")) == primary_name:
            return detector
    return None


def _is_primary_flagged(detector: dict[str, Any], alpha: float) -> bool:
    if detector.get("flag") is True:
        return True
    p_bh = _as_finite_float(detector.get("p_bh"))
    if p_bh is not None and p_bh < alpha:
        return True
    return False


def _flagged_secondary_names(
    detectors: list[dict[str, Any]],
    primary_name: str,
) -> list[str]:
    flagged: list[str] = []
    for detector in detectors:
        name = str(detector.get("detector", ""))
        if name != primary_name and detector.get("flag") is True:
            flagged.append(name or "unknown")
    return flagged


def decide(
    preflight: dict[str, Any],
    selftest: dict[str, Any] | None,
    audit: dict[str, Any] | None,
    *,
    population: str = "the provided cohort",
    data_source: str = "the provided input files",
    code_version: str = __version__,
) -> dict[str, str]:
    """Determine the audit verdict from preflight, self-test, and audit outputs."""
    conditions = _build_conditions(population, data_source, code_version)

    failed_checks = _failed_check_names(preflight)
    if not preflight.get("ok") or failed_checks:
        if failed_checks:
            joined = ", ".join(failed_checks)
            reason = f"Preflight failed ({joined}), so evidence is insufficient to issue a verdict."
        else:
            reason = "Preflight did not pass, so evidence is insufficient to issue a verdict."
        return {"status": "insufficient_evidence", "reason": reason, "conditions": conditions}

    if selftest is not None and not selftest.get("ok"):
        failed_cases = _failed_selftest_cases(selftest)
        if failed_cases:
            joined = ", ".join(failed_cases)
            reason = f"Self-test failed ({joined}), so evidence is insufficient to trust the audit result."
        else:
            reason = "Self-test did not pass, so evidence is insufficient to trust the audit result."
        return {"status": "insufficient_evidence", "reason": reason, "conditions": conditions}

    if audit is None:
        reason = "The audit did not run, so evidence is insufficient to issue a verdict."
        return {"status": "insufficient_evidence", "reason": reason, "conditions": conditions}

    raw_detectors = audit.get("detectors", [])
    detectors = [d for d in raw_detectors if isinstance(d, dict)] if isinstance(raw_detectors, list) else []
    primary_name = str(audit.get("primary") or "probe")
    primary = _find_primary_detector(detectors, primary_name)
    if primary is None:
        reason = f"The primary detector ({primary_name}) is missing from the audit output, so evidence is insufficient."
        return {"status": "insufficient_evidence", "reason": reason, "conditions": conditions}

    alpha = _extract_alpha(audit)
    if _is_primary_flagged(primary, alpha):
        reason = f"The primary detector ({primary_name}) flagged shortcut potential in the embeddings."
        return {"status": "failed", "reason": reason, "conditions": conditions}

    flagged_others = _flagged_secondary_names(detectors, primary_name)
    if flagged_others:
        noun = "detector" if len(flagged_others) == 1 else "detectors"
        joined = ", ".join(flagged_others)
        reason = f"The primary detector ({primary_name}) did not flag, but secondary {noun} {joined} flagged."
        return {"status": "warned", "reason": reason, "conditions": conditions}

    if any(
        check.get("name") == "row_alignment" and check.get("status") == "warn"
        for check in preflight.get("checks", [])
        if isinstance(check, dict)
    ):
        reason = "No detector flagged, but row order is unverified. Check exam IDs before interpreting this result."
        return {"status": "warned", "reason": reason, "conditions": conditions}

    if selftest is not None:
        reason = f"Preflight and self-test passed, and neither {primary_name} nor any secondary detector flagged."
    else:
        reason = f"Preflight passed, and neither {primary_name} nor any secondary detector flagged."
    return {"status": "passed", "reason": reason, "conditions": conditions}

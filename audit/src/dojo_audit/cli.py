from __future__ import annotations

import argparse
import shlex
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from dojo_audit import __version__
from dojo_audit.adapters import shortkit
from dojo_audit.io import load_inputs, sha256_file
from dojo_audit.preflight import apply_patient_majority, run_preflight
from dojo_audit.record import (
    build_record,
    compare_records,
    measure_runtime,
    read_record,
    write_record,
)
from dojo_audit.report import render_html
from dojo_audit.selftest import (
    FULL_SHAPE,
    QUICK_SHAPE,
    AuditFn,
    evaluate_selftest_rates,
    run_selftest,
)
from dojo_audit.synthetic import make_dataset, make_demo
from dojo_audit.verdict import decide

_DEFAULT_N_FOLDS = 5
_DEFAULT_CV_REPEATS = 5
_DEFAULT_N_BOOTSTRAP = 2000
_T = TypeVar("_T")


def _peak_memory_mb() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _measure_run(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> tuple[_T, dict[str, float]]:
    if _peak_memory_mb() is None:
        return measure_runtime(fn, *args, **kwargs)
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - start
    peak_mb = _peak_memory_mb() or 0.0
    return result, {"seconds": float(elapsed), "peak_memory_mb": float(peak_mb)}


def _count_group_values(values: np.ndarray) -> dict[str, int]:
    counts: Counter[str] = Counter(str(item) for item in values.tolist())
    return dict(sorted(counts.items()))


def _count_unique_patients(groups: np.ndarray) -> int:
    return len({str(item) for item in groups.tolist()})


def _flag_was_passed(argv: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(token == flag or token.startswith(prefix) for token in argv)


def _format_command(argv: list[str]) -> str:
    return shlex.join(["dojo", *argv])


def _make_selftest_audit_fn(
    *,
    evaluator: Callable[..., dict[str, Any]] | None = None,
    n_permutations: int,
    seed: int,
    alpha: float,
    n_folds: int,
    cv_repeats: int,
    n_bootstrap: int,
) -> AuditFn:
    def _audit_fn(
        E: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
        groups: np.ndarray | None,
    ) -> dict[str, Any]:
        return (evaluator or shortkit.run_audit)(
            E,
            A,
            Y,
            groups=groups,
            n_permutations=n_permutations,
            seed=seed,
            alpha=alpha,
            n_permutations_probe=n_permutations,
            n_folds=n_folds,
            cv_repeats=cv_repeats,
            n_bootstrap=n_bootstrap,
        )

    return _audit_fn


def _has_patient_warning(preflight: dict[str, Any]) -> bool:
    for check in preflight.get("checks", []):
        if check.get("name") == "patient_consistency" and check.get("status") == "warn":
            return True
    return False


def _execute_pipeline(
    *,
    evaluator: Callable[..., dict[str, Any]] | None = None,
    E: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    groups: np.ndarray | None,
    fingerprints: dict[str, str] | None,
    config: dict[str, Any],
    run_selftest_step: bool,
    run_audit_step: bool,
    population: str,
    data_source: str,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, str]]:
    preflight = run_preflight(E, Y, A, groups=groups, fingerprints=fingerprints)
    n_permutations = int(config["n_permutations"])
    n_permutations_probe = int(config.get("n_permutations_probe") or n_permutations)
    seed = int(config["seed"])
    alpha = float(config["alpha"])
    n_folds = int(config.get("n_folds", _DEFAULT_N_FOLDS))
    cv_repeats = int(config.get("cv_repeats", _DEFAULT_CV_REPEATS))
    n_bootstrap = int(config.get("n_bootstrap", _DEFAULT_N_BOOTSTRAP))
    quick = bool(config.get("quick", False))

    a_for_audit = A
    n_harmonized = 0
    if preflight["ok"] and groups is not None and _has_patient_warning(preflight):
        a_for_audit, n_harmonized = apply_patient_majority(A, groups)

    selftest_block: dict[str, Any] | None = None
    if preflight["ok"] and run_selftest_step:
        selftest_fn = _make_selftest_audit_fn(
            evaluator=evaluator,
            n_permutations=n_permutations,
            seed=seed,
            alpha=alpha,
            n_folds=n_folds,
            cv_repeats=cv_repeats,
            n_bootstrap=n_bootstrap,
        )
        selftest_block = run_selftest(selftest_fn, seed=seed, quick=quick)

    audit_block: dict[str, Any] | None = None
    can_audit = preflight["ok"] and (selftest_block is None or bool(selftest_block.get("ok")))
    if run_audit_step and can_audit:
        audit_block = (evaluator or shortkit.run_audit)(
            E,
            a_for_audit,
            Y,
            groups=groups,
            n_permutations=n_permutations,
            seed=seed,
            alpha=alpha,
            n_permutations_probe=n_permutations_probe,
            n_folds=n_folds,
            cv_repeats=cv_repeats,
            n_bootstrap=n_bootstrap,
        )
        if n_harmonized > 0:
            current = int(audit_block.get("n_inconsistent_groups", 0))
            audit_block["n_inconsistent_groups"] = max(current, n_harmonized)

    verdict_block = decide(
        preflight,
        selftest_block,
        audit_block,
        population=population,
        data_source=data_source,
        code_version=__version__,
    )
    return preflight, selftest_block, audit_block, verdict_block


def _validate_out_dir(out_value: str) -> Path:
    out_dir = Path(out_value).expanduser()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {out_dir}")
    return out_dir


def _write_outputs(record: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = write_record(record, out_dir / "record.json")
    report_path = render_html(record, out_dir / "report.html")
    return record_path, report_path


def _primary_detector_summary(audit_block: dict[str, Any] | None) -> str | None:
    if audit_block is None:
        return None
    primary_name = str(audit_block.get("primary", "probe"))
    for det in audit_block.get("detectors", []):
        if det.get("detector") == primary_name:
            stat = det.get("statistic")
            p_val = det.get("p_value")
            if isinstance(stat, (int, float)) and isinstance(p_val, (int, float)):
                return f"{primary_name} statistic={stat:.4f}, p={p_val:.4f}"
    return None


def _validate_common_args(n_permutations: int, alpha: float) -> str | None:
    if n_permutations < 1:
        return "--permutations must be at least 1."
    if not (0.0 < alpha < 1.0):
        return "--alpha must be strictly between 0 and 1."
    return None


def _run_audit_command(args: argparse.Namespace, argv: list[str]) -> int:
    validation_error = _validate_common_args(args.permutations, args.alpha)
    if validation_error is not None:
        print(f"Error: {validation_error}", file=sys.stderr)
        return 2

    file_flags = (args.embeddings, args.labels, args.attribute, args.groups)
    evaluator = None
    if args.backend == "mcp":
        if not args.demo or args.alpha != 0.05 or args.seed < 0:
            print("Error: MCP requires --demo, alpha 0.05 and a nonnegative seed.", file=sys.stderr)
            return 2
        from dojo_audit.adapters.shortkit_mcp import LocalShortKit

        evaluator = LocalShortKit()
    if args.demo and any(value is not None for value in file_flags):
        print("Error: --demo cannot be combined with file input flags.", file=sys.stderr)
        return 2
    if not args.demo and (args.embeddings is None or args.labels is None or args.attribute is None):
        print(
            "Error: provide --embeddings, --labels, and --attribute, or use --demo.",
            file=sys.stderr,
        )
        return 2

    try:
        out_dir = _validate_out_dir(args.out)
        if evaluator is not None and out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("Use a fresh output directory for the MCP demo.")
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    n_permutations = int(args.permutations)
    n_permutations_probe = n_permutations if args.quick else max(500, n_permutations)
    config: dict[str, Any] = {
        "n_permutations": n_permutations,
        "n_permutations_probe": n_permutations_probe,
        "alpha": float(args.alpha),
        "seed": int(args.seed),
        "n_folds": _DEFAULT_N_FOLDS,
        "cv_repeats": _DEFAULT_CV_REPEATS,
        "n_bootstrap": _DEFAULT_N_BOOTSTRAP,
        "quick": bool(args.quick),
        "skip_selftest": bool(args.skip_selftest),
    }

    def _work() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, str]]:
        if args.demo:
            demo = make_demo(seed=int(args.seed))
            E = demo["E"]
            Y = demo["Y"]
            A = demo["A"]
            groups = demo["groups"]
            meta = dict(demo["meta"])
            meta["demo"] = True
            meta["n"] = int(E.shape[0])
            meta["d"] = int(E.shape[1])
            meta["patients"] = groups is not None
            task = args.task if _flag_was_passed(argv, "--task") else str(meta.get("task", args.task))
            attribute_name = (
                args.attribute_name
                if _flag_was_passed(argv, "--attribute-name")
                else str(meta.get("attribute_name", args.attribute_name))
            )
            inputs_block: dict[str, Any] = {
                "task": task,
                "attribute_name": attribute_name,
                "embeddings": {
                    "path": None,
                    "sha256": None,
                    "shape": [int(E.shape[0]), int(E.shape[1])],
                },
                "labels": {
                    "path": None,
                    "sha256": None,
                    "n": int(len(Y)),
                },
                "attribute": {
                    "path": None,
                    "sha256": None,
                    "n": int(len(A)),
                    "groups": _count_group_values(A),
                },
                "groups": (
                    {
                        "path": None,
                        "sha256": None,
                        "n_patients": _count_unique_patients(groups),
                    }
                    if groups is not None
                    else None
                ),
                "synthetic": meta,
            }
            fingerprints = None
            population = f"synthetic demo cohort (n={E.shape[0]})"
            data_source = "synthetic data (dojo demo)"
        else:
            loaded = load_inputs(
                args.embeddings,
                args.labels,
                args.attribute,
                args.groups,
                label_column=args.label_column,
                attribute_column=args.attribute_column,
                groups_column=args.groups_column,
            )
            E = loaded["E"]
            Y = loaded["Y"]
            A = loaded["A"]
            groups = loaded["groups"]
            fingerprints = loaded["fingerprints"]
            inputs_block = {
                "task": args.task,
                "attribute_name": args.attribute_name,
                **loaded["inputs"],
                "synthetic": None,
            }
            emb_name = Path(args.embeddings).name
            lbl_name = Path(args.labels).name
            attr_name = Path(args.attribute).name
            population = f"cohort from {emb_name} (n={E.shape[0]})"
            data_source = f"local files ({emb_name}, {lbl_name}, {attr_name})"

        preflight, selftest_block, audit_block, verdict_block = _execute_pipeline(
            evaluator=evaluator,
            E=E,
            Y=Y,
            A=A,
            groups=groups,
            fingerprints=fingerprints,
            config=config,
            run_selftest_step=not bool(args.skip_selftest),
            run_audit_step=True,
            population=population,
            data_source=data_source,
        )
        return inputs_block, preflight, selftest_block, audit_block, verdict_block

    try:
        (inputs_block, preflight, selftest_block, audit_block, verdict_block), runtime = _measure_run(_work)
    except (FileNotFoundError, ImportError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    rec = build_record(
        command=_format_command(argv),
        inputs=inputs_block,
        config=config,
        preflight=preflight,
        selftest=selftest_block,
        audit=audit_block,
        verdict=verdict_block,
        runtime=runtime,
    )
    try:
        if evaluator is not None:
            evaluator.write_evidence(rec, out_dir)
        record_path, report_path = _write_outputs(rec, out_dir)
    except OSError as exc:
        print(f"Error: could not write outputs to {out_dir}: {exc}", file=sys.stderr)
        return 1

    print(f"Verdict: {verdict_block['status'].upper()}")
    print(f"Reason: {verdict_block['reason']}")
    primary_summary = _primary_detector_summary(audit_block)
    if primary_summary is not None:
        print(f"Primary detector: {primary_summary}")
    print(f"Record: {record_path}")
    print(f"Report: {report_path}")
    return 0


def _print_rates_table(rates: dict[str, Any], runtime: dict[str, float]) -> None:
    mode = "quick" if rates["quick"] else "full"
    n_seeds = rates["n_seeds"]
    print(f"Dojo self-test calibration ({mode} mode, {n_seeds} seeds, {runtime['seconds']:.2f}s)")
    print("Case             Strength  Expected  Flagged        Mean stat  Mean p")
    for case in rates["cases"]:
        expected = "flag" if case["expected_flag"] else "clear"
        pct = 100.0 * float(case["detection_rate"])
        flagged_str = f"{case['flagged']}/{n_seeds} ({pct:5.1f}%)"
        print(
            f"{case['name']:<16} {case['strength']:>8.2f}  {expected:<8}  "
            f"{flagged_str:<14} {case['mean_statistic']:>9.4f}  {case['mean_p_value']:>6.4f}"
        )
    ok_pct = 100.0 * float(rates["ok_rate"])
    print(f"Overall battery ok: {rates['ok_count']}/{n_seeds} ({ok_pct:.1f}%)")


def _run_selftest_command(args: argparse.Namespace, argv: list[str]) -> int:
    validation_error = _validate_common_args(args.permutations, args.alpha)
    if validation_error is not None:
        print(f"Error: {validation_error}", file=sys.stderr)
        return 2

    if args.seeds is None and args.out is None:
        print("Error: provide --out <dir> or --seeds <count>.", file=sys.stderr)
        return 2

    quick = not bool(args.full)
    n_permutations = int(args.permutations)
    alpha = float(args.alpha)
    seed = int(args.seed)

    if args.seeds is not None:
        if args.seeds < 1:
            print("Error: --seeds must be at least 1.", file=sys.stderr)
            return 2
        selftest_fn = _make_selftest_audit_fn(
            n_permutations=n_permutations,
            seed=seed,
            alpha=alpha,
            n_folds=_DEFAULT_N_FOLDS,
            cv_repeats=_DEFAULT_CV_REPEATS,
            n_bootstrap=_DEFAULT_N_BOOTSTRAP,
        )
        rates, runtime = _measure_run(
            evaluate_selftest_rates,
            selftest_fn,
            list(range(int(args.seeds))),
            quick=quick,
        )
        _print_rates_table(rates, runtime)
        return 0

    try:
        out_dir = _validate_out_dir(args.out)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    config: dict[str, Any] = {
        "n_permutations": n_permutations,
        "n_permutations_probe": n_permutations,
        "alpha": alpha,
        "seed": seed,
        "n_folds": _DEFAULT_N_FOLDS,
        "cv_repeats": _DEFAULT_CV_REPEATS,
        "n_bootstrap": _DEFAULT_N_BOOTSTRAP,
        "quick": quick,
        "skip_selftest": False,
    }
    selftest_fn = _make_selftest_audit_fn(
        n_permutations=n_permutations,
        seed=seed,
        alpha=alpha,
        n_folds=_DEFAULT_N_FOLDS,
        cv_repeats=_DEFAULT_CV_REPEATS,
        n_bootstrap=_DEFAULT_N_BOOTSTRAP,
    )
    selftest_block, runtime = _measure_run(run_selftest, selftest_fn, seed=seed, quick=quick)
    n_rows, n_dims = QUICK_SHAPE if quick else FULL_SHAPE
    inputs_block: dict[str, Any] = {
        "task": "synthetic self-test",
        "attribute_name": "synthetic attribute",
        "embeddings": {"path": None, "sha256": None, "shape": [n_rows, n_dims]},
        "labels": {"path": None, "sha256": None, "n": n_rows},
        "attribute": {"path": None, "sha256": None, "n": n_rows, "groups": {}},
        "groups": None,
        "synthetic": {
            "strength": 0.0,
            "kind": "selftest",
            "seed": seed,
            "quick": quick,
            "description": "Synthetic data self-test battery covering planted shortcuts and a decoy.",
        },
    }
    preflight = {
        "ok": True,
        "checks": [
            {
                "name": "selftest_battery",
                "status": "pass",
                "detail": f"Synthetic self-test battery generated ({n_rows} rows, {n_dims} dimensions).",
            }
        ],
    }
    verdict_block = decide(
        preflight,
        selftest_block,
        None,
        population="synthetic self-test battery",
        data_source="synthetic data (dojo selftest)",
        code_version=__version__,
    )
    rec = build_record(
        command=_format_command(argv),
        inputs=inputs_block,
        config=config,
        preflight=preflight,
        selftest=selftest_block,
        audit=None,
        verdict=verdict_block,
        runtime=runtime,
    )
    try:
        record_path, report_path = _write_outputs(rec, out_dir)
    except OSError as exc:
        print(f"Error: could not write outputs to {out_dir}: {exc}", file=sys.stderr)
        return 1

    status = "PASSED" if selftest_block["ok"] else "FAILED"
    print(f"Self-test: {status} ({'quick' if quick else 'full'} mode)")
    for case in selftest_block["cases"]:
        observed = "flag" if case["primary_flag"] else "clear"
        print(
            f"  {case['name']}: stat={case['statistic']:.4f}, p={case['p_value']:.4f}, "
            f"observed={observed}, ok={case['correct']}"
        )
    print(f"Record: {record_path}")
    print(f"Report: {report_path}")
    return 0


def _resolve_input_path(path_value: Any, record_path: Path) -> Path | None:
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    candidate = Path(path_value).expanduser()
    if candidate.is_file():
        return candidate
    relative = record_path.parent / path_value
    if relative.is_file():
        return relative
    return None


def _verify_file_hashes(
    inputs_block: dict[str, Any],
    record_path: Path,
) -> tuple[dict[str, Path], list[str]]:
    resolved: dict[str, Path] = {}
    errors: list[str] = []
    keys = ["embeddings", "labels", "attribute"]
    if inputs_block.get("groups") is not None:
        keys.append("groups")

    for key in keys:
        entry = inputs_block.get(key)
        if not isinstance(entry, dict):
            errors.append(f"Input entry '{key}' is missing from the record.")
            continue
        raw_path = entry.get("path")
        expected_sha = entry.get("sha256")
        file_path = _resolve_input_path(raw_path, record_path)
        if file_path is None:
            errors.append(f"Input file for {key} is missing: {raw_path}")
            continue
        actual_sha = sha256_file(file_path)
        if not isinstance(expected_sha, str) or actual_sha != expected_sha:
            errors.append(
                f"Input file for {key} changed ({file_path}): expected sha256 {expected_sha}, got {actual_sha}."
            )
            continue
        resolved[key] = file_path
    return resolved, errors


def _reconstruct_synthetic_dataset(
    inputs_block: dict[str, Any],
    syn_meta: dict[str, Any],
    fallback_seed: int,
) -> dict[str, Any]:
    try:
        syn_seed = int(syn_meta.get("seed", fallback_seed))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Record synthetic seed is invalid: {exc}") from exc
    is_demo = bool(syn_meta.get("demo")) or (
        syn_meta.get("task") == "pleural effusion" and syn_meta.get("attribute_name") == "race"
    )
    if is_demo:
        return make_demo(seed=syn_seed)
    emb_meta = inputs_block.get("embeddings")
    raw_shape = emb_meta.get("shape") if isinstance(emb_meta, dict) else None
    shape: list[Any] = raw_shape if isinstance(raw_shape, list) and len(raw_shape) == 2 else [600, 64]
    raw_n: Any = syn_meta.get("n", shape[0])
    raw_d: Any = syn_meta.get("d", shape[1])
    raw_strength: Any = syn_meta.get("strength", 0.0)
    try:
        n_val = int(raw_n)
        d_val = int(raw_d)
        strength = float(raw_strength)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Record synthetic metadata contains invalid numeric values: {exc}") from exc
    attr_entry = inputs_block.get("attribute")
    attr_groups = attr_entry.get("groups") if isinstance(attr_entry, dict) else None
    n_groups_attr = max(2, len(attr_groups)) if isinstance(attr_groups, dict) else 2
    patients = bool(syn_meta.get("patients", inputs_block.get("groups") is not None))
    return make_dataset(
        n=n_val,
        d=d_val,
        strength=strength,
        n_groups_attr=n_groups_attr,
        patients=patients,
        seed=syn_seed,
    )


def _rerun_config(original: dict[str, Any]) -> dict[str, Any]:
    raw_cfg_val = original.get("config")
    if raw_cfg_val is None:
        raw_cfg: dict[str, Any] = {}
    elif isinstance(raw_cfg_val, dict):
        raw_cfg = dict(raw_cfg_val)
    else:
        raise ValueError("Record config block must be a JSON object.")
    orig_selftest = original.get("selftest")
    if orig_selftest is not None and not isinstance(orig_selftest, dict):
        raise ValueError("Record selftest block must be a JSON object or null.")
    try:
        n_permutations = int(raw_cfg.get("n_permutations", 200))
        raw_probe = raw_cfg.get("n_permutations_probe")
        n_permutations_probe = int(raw_probe) if raw_probe is not None else n_permutations
        alpha = float(raw_cfg.get("alpha", 0.05))
        seed = int(raw_cfg.get("seed", 0))
        n_folds = int(raw_cfg.get("n_folds", _DEFAULT_N_FOLDS))
        cv_repeats = int(raw_cfg.get("cv_repeats", _DEFAULT_CV_REPEATS))
        n_bootstrap = int(raw_cfg.get("n_bootstrap", _DEFAULT_N_BOOTSTRAP))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Record config contains invalid numeric parameter: {exc}") from exc
    validation_error = _validate_common_args(n_permutations, alpha)
    if validation_error is not None:
        raise ValueError(f"Record config is invalid: {validation_error}")
    quick = bool(
        raw_cfg.get(
            "quick",
            orig_selftest.get("quick", True) if isinstance(orig_selftest, dict) else False,
        )
    )
    return {
        "n_permutations": n_permutations,
        "n_permutations_probe": n_permutations_probe,
        "alpha": alpha,
        "seed": seed,
        "n_folds": n_folds,
        "cv_repeats": cv_repeats,
        "n_bootstrap": n_bootstrap,
        "quick": quick,
        "skip_selftest": orig_selftest is None,
    }


def _run_rerun_command(args: argparse.Namespace, argv: list[str]) -> int:
    record_path = Path(args.record).expanduser()
    try:
        original = read_record(record_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: could not read record {record_path}: {exc}", file=sys.stderr)
        return 1

    orig_inputs = original.get("inputs")
    if not isinstance(orig_inputs, dict):
        print("Error: record is missing a valid inputs block.", file=sys.stderr)
        return 1

    try:
        config = _rerun_config(original)
    except ValueError as exc:
        print(f"Error: invalid record {record_path}: {exc}", file=sys.stderr)
        return 1

    orig_selftest = original.get("selftest")
    orig_audit = original.get("audit")
    syn_meta = orig_inputs.get("synthetic")

    if isinstance(syn_meta, dict) and syn_meta.get("kind") == "selftest":
        orig_preflight = original.get("preflight")
        if not isinstance(orig_preflight, dict):
            print("Error: record is missing a valid preflight block.", file=sys.stderr)
            return 1
        selftest_fn = _make_selftest_audit_fn(
            n_permutations=int(config["n_permutations"]),
            seed=int(config["seed"]),
            alpha=float(config["alpha"]),
            n_folds=int(config["n_folds"]),
            cv_repeats=int(config["cv_repeats"]),
            n_bootstrap=int(config["n_bootstrap"]),
        )
        st_only_block, runtime = _measure_run(
            run_selftest,
            selftest_fn,
            seed=int(config["seed"]),
            quick=bool(config["quick"]),
        )
        preflight = dict(orig_preflight)
        verdict_block = decide(
            preflight,
            st_only_block,
            None,
            population="synthetic self-test battery",
            data_source="synthetic data (dojo selftest)",
            code_version=__version__,
        )
        rerun_rec = build_record(
            command=_format_command(argv),
            inputs=orig_inputs,
            config=config,
            preflight=preflight,
            selftest=st_only_block,
            audit=None,
            verdict=verdict_block,
            runtime=runtime,
        )
    else:
        if isinstance(syn_meta, dict):
            try:
                dataset = _reconstruct_synthetic_dataset(orig_inputs, syn_meta, int(config["seed"]))
            except ValueError as exc:
                print(f"Error: invalid synthetic record {record_path}: {exc}", file=sys.stderr)
                return 1
            E = dataset["E"]
            Y = dataset["Y"]
            A = dataset["A"]
            groups = dataset["groups"]
            fingerprints = None
            population = f"synthetic cohort (n={E.shape[0]})"
            data_source = "synthetic data (dojo rerun)"
        else:
            resolved, errors = _verify_file_hashes(orig_inputs, record_path)
            if errors:
                print("MISMATCH")
                for line in errors:
                    print(f"  - {line}")
                return 1
            try:
                loaded = load_inputs(
                    resolved["embeddings"],
                    resolved["labels"],
                    resolved["attribute"],
                    resolved.get("groups"),
                    label_column=(orig_inputs.get("labels") or {}).get("column"),
                    attribute_column=(orig_inputs.get("attribute") or {}).get("column"),
                    groups_column=(orig_inputs.get("groups") or {}).get("column"),
                )
            except (FileNotFoundError, ImportError, ValueError, OSError) as exc:
                print(f"Error: could not reload inputs: {exc}", file=sys.stderr)
                return 1
            E = loaded["E"]
            Y = loaded["Y"]
            A = loaded["A"]
            groups = loaded["groups"]
            fingerprints = loaded["fingerprints"]
            population = f"cohort from {resolved['embeddings'].name} (n={E.shape[0]})"
            data_source = "verified local input files"

        (preflight, selftest_block, audit_block, verdict_block), runtime = _measure_run(
            _execute_pipeline,
            E=E,
            Y=Y,
            A=A,
            groups=groups,
            fingerprints=fingerprints,
            config=config,
            run_selftest_step=orig_selftest is not None,
            run_audit_step=orig_audit is not None,
            population=population,
            data_source=data_source,
        )
        rerun_rec = build_record(
            command=_format_command(argv),
            inputs=orig_inputs,
            config=config,
            preflight=preflight,
            selftest=selftest_block,
            audit=audit_block,
            verdict=verdict_block,
            runtime=runtime,
        )

    comparison = compare_records(original, rerun_rec)
    if comparison["match"]:
        print("MATCH")
        return 0
    print("MISMATCH")
    for diff in comparison["diffs"]:
        print(f"  - {diff}")
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for the dojo CLI."""
    parser = argparse.ArgumentParser(
        prog="dojo",
        description="Dojo version 0: local shortcut auditing for clinical imaging embeddings.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"dojo-audit {__version__}",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    audit_parser = subparsers.add_parser(
        "audit",
        help="Run preflight checks, self-test battery, and ShortKit-ML conditional audit.",
    )
    audit_parser.add_argument("--embeddings", type=str, default=None, help="Path to 2D embeddings (.npy, .csv, .parquet).")
    audit_parser.add_argument("--labels", type=str, default=None, help="Path to binary task labels (.npy, .csv, .parquet).")
    audit_parser.add_argument("--attribute", type=str, default=None, help="Path to sensitive attribute (.npy, .csv, .parquet).")
    audit_parser.add_argument("--groups", type=str, default=None, help="Optional path to patient IDs (.npy, .csv, .parquet).")
    audit_parser.add_argument("--label-column", type=str, default=None, help="Column name in a multi-column labels file.")
    audit_parser.add_argument("--attribute-column", type=str, default=None, help="Column name in a multi-column attribute file.")
    audit_parser.add_argument("--groups-column", type=str, default=None, help="Column name in a multi-column groups file.")
    audit_parser.add_argument("--demo", action="store_true", help="Run offline on synthetic chest X-ray style demo data.")
    audit_parser.add_argument("--backend", choices=("native", "mcp"), default="native", help="Optional local ShortKit MCP demo. Rerun always cross-checks natively.")
    audit_parser.add_argument("--out", type=str, required=True, help="Output directory for record.json and report.html.")
    audit_parser.add_argument("--task", type=str, default="pleural effusion", help="Task label name for the report.")
    audit_parser.add_argument("--attribute-name", type=str, default="race", help="Sensitive attribute name for the report.")
    audit_parser.add_argument("--seed", type=int, default=0, help="Random seed for deterministic auditing.")
    audit_parser.add_argument("--permutations", type=int, default=200, help="Number of conditional permutations.")
    audit_parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold.")
    audit_parser.add_argument("--quick", action="store_true", help="Use quick self-test size and matching probe permutations.")
    audit_parser.add_argument("--skip-selftest", action="store_true", help="Skip the synthetic self-test battery.")

    selftest_parser = subparsers.add_parser(
        "selftest",
        help="Run the planted-shortcut and decoy self-test battery.",
    )
    selftest_parser.add_argument("--out", type=str, default=None, help="Output directory for record.json and report.html.")
    mode_group = selftest_parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Run the quick self-test battery (default).")
    mode_group.add_argument("--full", action="store_true", help="Run the full self-test battery.")
    selftest_parser.add_argument("--seed", type=int, default=0, help="Random seed for single self-test run.")
    selftest_parser.add_argument("--permutations", type=int, default=200, help="Number of conditional permutations.")
    selftest_parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold.")
    selftest_parser.add_argument("--seeds", type=int, default=None, help="Evaluate detection rates over seeds 0..N-1.")

    rerun_parser = subparsers.add_parser(
        "rerun",
        help="Verify input fingerprints and replay a record.json to check exact reproduction.",
    )
    rerun_parser.add_argument("record", type=str, help="Path to an existing record.json file.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the dojo command line interface."""
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1

    if args.subcommand == "audit":
        return _run_audit_command(args, raw_argv)
    if args.subcommand == "selftest":
        return _run_selftest_command(args, raw_argv)
    if args.subcommand == "rerun":
        return _run_rerun_command(args, raw_argv)
    return 2

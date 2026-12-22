# Contributing to DOJO

Thank you for your interest in contributing to **DOJO (Distributed Open Justice Oversight)**, led by [MIT Critical Data](https://criticaldata.mit.edu). This guide covers local development setup, package architecture, adding detector adapters, coding standards, data governance, and the reproducibility and verification bar required before opening a pull request.

For project overview and citations, see [`README.md`](README.md). For full CLI documentation, see [`audit/README.md`](audit/README.md). For pinned environment details, full reproduction steps, and verified 20-seed calibration rates, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## 1. Local Development Setup

`dojo-audit` requires **Python 3.10, 3.11, or 3.12** (`requires-python = ">=3.10,<3.13"` in [`audit/pyproject.toml`](audit/pyproject.toml)) and runs locally on CPU with no GPU required.

### Clone the repository

```bash
git clone https://github.com/criticaldata/dojo.git
cd dojo/audit
```

### Install with `uv` (recommended)

```bash
uv sync --extra dev
```

To include optional `.parquet` input support (`pyarrow>=14.0.0,<20.0.0`, pinned below 20 to match `numpy<2`):

```bash
uv sync --extra dev --extra parquet
```

### Install with `pip` (including Linux CPU-only PyTorch wheels)

On CPU-only Linux machines or clusters, install CPU-only PyTorch wheels first to avoid multi-GB CUDA downloads:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<2.3.0" "torchvision>=0.17.0,<0.18.0"
pip install -e ".[dev]"
```

For optional `.parquet` input support with `pip`:

```bash
pip install -e ".[parquet]"
```

Verify the local CLI installation:

```bash
dojo --version
```

Expected output: `dojo-audit 0.0.1`.

---

## 2. Repository and Package Architecture

The repository contains the version 0 Python audit package under [`audit/`](audit/), a pre-generated synthetic example report under [`demo/`](demo/), the static website (`index.html`, `styles.css`, `script.js`, `assets/`), website QA scripts under `scripts/`, and three root documentation files (`README.md`, `CONTRIBUTING.md`, `REPRODUCIBILITY.md`).

### `audit/src/dojo_audit/` Module Map

| Module | Responsibility |
|---|---|
| [`io.py`](audit/src/dojo_audit/io.py) | Loads `.npy`, `.csv`, and `.parquet` embeddings and columns (`load_embeddings`, `load_column`, `load_inputs`) and computes lowercase hex SHA-256 fingerprints (`sha256_file`). |
| [`preflight.py`](audit/src/dojo_audit/preflight.py) | Runs the 9 preflight data-integrity checks (`run_preflight`) and patient-level attribute majority resolution (`apply_patient_majority`). |
| [`adapters/shortkit.py`](audit/src/dojo_audit/adapters/shortkit.py) | **Sole module in `dojo_audit` that imports `shortcut_detect.audit` or `shortcut_detect.audit.report`.** Exposes `run_audit` and `build_report_section`. |
| [`synthetic.py`](audit/src/dojo_audit/synthetic.py) | Deterministic patient-grouped synthetic cohort generator (`make_dataset`, `make_demo`) for self-tests and the offline `--demo`. |
| [`selftest.py`](audit/src/dojo_audit/selftest.py) | Four-case planted-shortcut and null-decoy calibration battery (`run_selftest`, `evaluate_selftest_rates`) accepting any callable matching `AuditFn`. |
| [`verdict.py`](audit/src/dojo_audit/verdict.py) | Explicit verdict rules (`decide`) returning `passed`, `warned`, `failed`, or `insufficient_evidence`, plus version 0 `LIMITATIONS`. |
| [`record.py`](audit/src/dojo_audit/record.py) | Schema `0.1` record assembly (`build_record`), strict JSON I/O (`write_record`, `read_record` with `allow_nan=False`), runtime/environment capture, and replay diffing (`compare_records`). |
| [`report.py`](audit/src/dojo_audit/report.py) | Renders the single-page, self-contained printable `report.html` (`render_html`), delegating optional summary/figure rendering to the adapter's `build_report_section` with built-in fallbacks. |
| [`cli.py`](audit/src/dojo_audit/cli.py) | `dojo` CLI entrypoint (`audit`, `selftest`, `rerun`, `--version`) connecting preflight, self-test, adapter audit, verdict, record, and HTML report output. |

Tests mirror the module structure under [`audit/tests/`](audit/tests/).

---

## 3. Adding a New Detector Adapter

Detector backends live under [`audit/src/dojo_audit/adapters/`](audit/src/dojo_audit/adapters/). Keeping third-party detector imports isolated inside an adapter module lets you add a new backend without rewriting preflight, self-test, verdicts, records, or reports.

### 3.1 Required `run_audit` contract

Create a new module (for example `audit/src/dojo_audit/adapters/<backend>.py`) that confines all backend-specific imports to that file and exposes:

```python
from __future__ import annotations

from typing import Any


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
    """Run the backend conditional audit and return a JSON-safe schema 0.1 audit block."""
    ...
```

### 3.2 Schema `0.1` `audit` block

`run_audit` must return a strictly JSON-safe dictionary (`json.dumps(block, allow_nan=False)` must succeed, with every `NaN` or `Inf` converted to `None`) and remain deterministic in `seed`:

```python
{
    "n": 600,
    "n_groups": 2,
    "groups": ["GroupA", "GroupB"],
    "group_sizes": {"Y=0,A=GroupA": 150, "Y=0,A=GroupB": 150, "Y=1,A=GroupA": 150, "Y=1,A=GroupB": 150},
    "primary": "probe",
    "alpha": 0.05,
    "fold_strata": "Y",
    "n_inconsistent_groups": 0,
    "attribute_level": "patient",
    "config": {"n_permutations": 200, "seed": 0, "alpha": 0.05},
    "detectors": [
        {
            "detector": "probe",
            "statistic": 0.8412,
            "null_mean": 0.5010,
            "null_sd": 0.0412,
            "z": 8.257,
            "p_value": 0.005,
            "p_bh": None,
            "flag": True,
            "ci_low": 0.7901,
            "ci_high": 0.8923,
            "n_permutations": 200,
            "seconds": 1.42,
            "note": "",
            "repeat_sd": 0.011,
            "n_repeats": 5,
        }
    ],
}
```

Key invariants enforced by [`verdict.py`](audit/src/dojo_audit/verdict.py), [`selftest.py`](audit/src/dojo_audit/selftest.py), and [`record.py`](audit/src/dojo_audit/record.py):

- `"primary"` names a detector present in `"detectors"` (`verdict.decide` returns `insufficient_evidence` if it is missing).
- Every numeric field (`statistic`, `null_mean`, `null_sd`, `z`, `p_value`, `p_bh`, `ci_low`, `ci_high`, `seconds`, `repeat_sd`) is a finite Python `float` or `None` (never `NaN` or `Inf`).
- `"flag"` is a plain Python `bool`.
- Re-running with the same inputs, config, and `seed` reproduces all detector fields within `rtol = 1e-9, atol = 1e-12` for `compare_records`.

### 3.3 Optional `build_report_section` hook

An adapter may optionally define:

```python
def build_report_section(
    audit: dict[str, Any],
    attribute: str = "the attribute",
    task: str = "the task label",
) -> dict[str, Any]:
    """Build adapter summary text, optional base64 PNG figure, and table metadata."""
    return {
        "summary": "...",
        "figure_png_b64": "",
        "headers": [...],
        "rows": [...],
        "labels": {"probe": "Conditional probe"},
    }
```

`report.py` checks `getattr(adapter, "build_report_section", None)` and falls back cleanly to its built-in summary and detector table whenever the hook is omitted or returns `None`. Ensure any generated `summary` uses plain English without `NaN` tokens or em dashes.

### 3.4 Self-test calibration without modifying the rest of the package

[`selftest.py`](audit/src/dojo_audit/selftest.py) accepts any callable matching `AuditFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], dict[str, Any]]`. Validate a new adapter against the synthetic planted-shortcut and null-decoy battery directly:

```python
from dojo_audit.adapters import my_backend
from dojo_audit.selftest import evaluate_selftest_rates, run_selftest


def audit_fn(E, A, Y, groups):
    return my_backend.run_audit(E, A, Y, groups=groups, n_permutations=200, seed=0, alpha=0.05)


single = run_selftest(audit_fn, seed=0, quick=True)
rates = evaluate_selftest_rates(audit_fn, seeds=range(20), quick=True)
```

Before submitting a new adapter, add unit tests mirroring [`audit/tests/test_shortkit.py`](audit/tests/test_shortkit.py) covering exact schema compliance, `json.dumps(..., allow_nan=False)`, patient-grouped inputs, deterministic replay, and self-test calibration behavior.

---

## 4. Coding Standards and Data Governance

### Code style in `audit/src/`

- **Small, typed functions:** Use `from __future__ import annotations` and full type annotations compatible with Python 3.10 (`mypy src tests` must pass cleanly).
- **Docstrings:** Write concise one-line docstrings on public functions only. Keep internal helpers (`_helper`) small and self-explanatory.
- **No inline comments in `audit/src/`:** Keep package source files free of inline `#` comments; express intent through clear naming and small functions.
- **Linting and formatting:** Follow the `ruff` configuration in [`audit/pyproject.toml`](audit/pyproject.toml) (`line-length = 100`, `target-version = "py310"`, rules `E`, `W`, `F`, `I`, `B`, `C4`, `UP`).
- **Offline and local-first:** Never introduce outbound network calls, telemetry, or external service dependencies at runtime.
- **Plain English prose:** Keep documentation, CLI output, and report text crisp and clear, with zero em dashes (`U+2014`) anywhere in code or docs.

### Data governance and clinical scope

- **Never commit data or credentials:** Never commit `.npy`, `.csv`, `.parquet`, patient-level records, API keys, credentials, or any clinical or PhysioNet/credentialed data or derived numbers to this repository.
- **Synthetic-only demos and tests:** All tests, `--demo` runs, and checked-in examples (such as [`demo/example-report.html`](demo/example-report.html)) must use locally generated synthetic data only.
- **Detection-only framing:** Preserve DOJO version 0's scope wording: a flag indicates shortcut potential in the embeddings beyond what the task label explains, not proof that a deployed model relies on it and not a regulatory safety guarantee.

---

## 5. Reproducibility and Verification Bar (Before Opening a PR)

Run the relevant checks below before opening or updating a pull request.

### 5.1 Python test suite, static checks, and lockfile

From [`audit/`](audit/):

```bash
cd audit
pytest
ruff check src tests
mypy src tests
uv lock --check
```

- `pytest` runs the full 92-test suite, including deterministic replay and SHA-256 tamper checks.
- If you change dependencies in [`audit/pyproject.toml`](audit/pyproject.toml), refresh [`audit/uv.lock`](audit/uv.lock) with `uv lock` and confirm `uv lock --check` passes.
- The GitHub Actions workflow [`.github/workflows/audit-tests.yml`](.github/workflows/audit-tests.yml) runs `pytest tests/ -v --cov=dojo_audit --cov-report=term-missing` across Python `3.10`, `3.11`, and `3.12`.

### 5.2 Offline demo, deterministic replay, and 20-seed calibration

Verify offline synthetic execution and exact replay (`dojo rerun` must print `MATCH` and exit `0`):

```bash
dojo audit --demo --quick --out runs/demo
dojo rerun runs/demo/record.json
```

When modifying detectors, adapters, synthetic generation, or self-test thresholds, also verify the 20-seed calibration battery:

```bash
dojo selftest --seeds 20 --quick
dojo selftest --seeds 20 --full
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full reproduction protocol, offline loopback proxy check, real-data cross-site replay workflow, and the verified 20-seed calibration table.

### 5.3 Static website QA checks

For any change affecting `index.html`, `styles.css`, `script.js`, `assets/`, or `demo/`, serve the repository root locally (default `http://127.0.0.1:4173/`, configurable via `DOJO_QA_URL`) and run all three QA scripts from the repository root:

```bash
python3 -m http.server 4173 --bind 127.0.0.1 &
SERVER_PID=$!
node scripts/qa.mjs
node scripts/qa-bibliography.mjs
node scripts/qa-team.mjs
kill $SERVER_PID
```

---

## 6. Git and Review Hygiene

- **Feature branches and small commits:** Work on a descriptive feature branch with small, logical commits. Keep unrelated formatting or documentation changes separate from functional changes.
- **Shared history is immutable:** Never force-push, squash, amend pushed commits, or rebase shared branches (`main`, `v0`).
- **Keep the tree clean:** Never commit temporary outputs under `runs/`, virtual environments (`.venv/`), caches, or local data files.
- **Pull requests and issues:** For larger design changes or new detector backends, [open an issue](https://github.com/criticaldata/dojo/issues) first to align on scope. In every pull request, summarize what changed, why it is needed, and which verification commands you ran.
- **License:** Contributions to DOJO are licensed under the [MIT License](LICENSE).

# Dojo Audit (version 0)

> **Dojo Audit** runs local, CPU-only, reproducible shortcut audits on clinical imaging embeddings using [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML). Nothing leaves the machine. Detection only: a flag means shortcut potential in the embeddings beyond what the task label explains, not proof that a model relies on it.

[![DOJO Paper (SSRN preprint)](https://img.shields.io/badge/paper-SSRN%20preprint-8f3f30.svg)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818)
[![Audit Tests](https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml/badge.svg)](https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-2f634e.svg)](https://www.python.org/downloads/)
[![Built on ShortKit-ML](https://img.shields.io/badge/built%20on-ShortKit--ML%200.2.1-25221f.svg)](https://github.com/criticaldata/ShortKit-ML)
[![MIT License](https://img.shields.io/badge/license-MIT-6e6861.svg)](../LICENSE)

Part of [DOJO (Distributed Open Justice Oversight)](../README.md) by [MIT Critical Data](https://criticaldata.mit.edu) ([read the DOJO paper on SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818)), built on [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML). View a pre-generated synthetic output in [`demo/example-report.html`](../demo/example-report.html) ([live preview](https://criticaldata.github.io/dojo/demo/example-report.html)).

---

## Overview

Given image embeddings, binary task labels, a sensitive attribute, and optional patient IDs, `dojo` executes a deterministic three-stage pipeline:

1. **Preflight:** Checks row counts, exam ID order when supplied, patient counts for cross-validation, variation within permutation strata, finite numeric embeddings, no missing values, binary task labels, at least two attribute groups, minimum sample and group sizes, patient-level attribute consistency, and SHA-256 file fingerprints.
2. **Self-test:** Checks detector calibration on synthetic controls covering three planted shortcut strengths (`planted_weak`, `planted_medium`, `planted_strong`) and one null control (`decoy`).
3. **Conditional audit:** Runs the ShortKit-ML calibrated conditional audit (stratified by task label and grouped by patient ID when provided) and applies explicit verdict rules.

Each run writes exactly two files to `--out`:

- `report.html`: one self-contained, printable page containing the verdict, detector table and figure, self-test battery, preflight checks, limitations, and input fingerprints.
- `record.json`: a deterministic schema 0.1 run record that `dojo rerun` replays to verify exact reproduction.

### Verdict Rules

| Status | Condition |
|---|---|
| `passed` | Preflight passes, self-test passes (if run), no detector flags, and file inputs have verified exam order. The built-in demo generates all arrays together. |
| `warned` | Preflight allows the audit, the self-test passes (if run), and the primary detector (`probe`) is clear, but a secondary detector flags or file order is unverified. |
| `failed` | Preflight and self-test pass, and the primary detector (`probe`) flags shortcut potential (`flag=true` or `p_bh < alpha`). |
| `insufficient_evidence` | Preflight fails, self-test fails, or the audit did not produce a primary detector result. |

---

## Install

Requires Python 3.10, 3.11, or 3.12 (matching `shortkit-ml>=0.2.1`).

```bash
pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"
```

On CPU-only Linux machines or clusters, install CPU-only PyTorch wheels before `dojo-audit` to avoid multi-GB CUDA downloads:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<2.3.0" "torchvision>=0.17.0,<0.18.0"
```

Verify the installation:

```bash
dojo --version
```

For local development with `uv`:

```bash
git clone https://github.com/criticaldata/dojo.git
cd dojo/audit
uv sync --extra dev
```

Or with `pip` in a Python 3.10-3.12 virtual environment:

```bash
pip install -e ".[dev]"
```

For optional `.parquet` input support:

```bash
pip install -e ".[parquet]"
```

---

## Quick Start

### 1. Run the Offline Synthetic Demo

Runs locally on CPU using chest X-ray style synthetic embeddings with a medium planted shortcut (`strength=0.7`, `n=600`, `d=64`, patient-grouped). No clinical data is required or included:

```bash
dojo audit --demo --out runs/demo
```

For a faster check (quick self-test size and matching probe permutations):

```bash
dojo audit --demo --quick --out runs/demo
```

### 2. Audit Local Files

Point `dojo audit` to local `.npy`, `.csv`, or `.parquet` files:

```bash
dojo audit \
  --embeddings E.npy \
  --labels y.csv \
  --attribute a.csv \
  --groups g.csv \
  --task "pleural effusion" \
  --attribute-name race \
  --out runs/my-run
```

Without exam IDs, even a permuted embedding matrix can have the right shape. File-based audits without `--row-id-column` (including `.npy` inputs) report unverified order and return `warned` when they would otherwise pass. A primary flag still gives `failed`.

To check order, export a unique exam ID alongside each embedding and in every metadata table. Use a separate patient column for repeated visits. For example, with `exam_id` and only numeric features in `embeddings.csv`, run

```bash
dojo audit \
  --embeddings embeddings.csv --row-id-column exam_id \
  --labels metadata.csv --label-column label \
  --attribute metadata.csv --attribute-column race \
  --groups metadata.csv --groups-column patient_id \
  --task "pleural effusion" --attribute-name race \
  --out runs/verified
```

Every input must be a CSV with a header or a Parquet table containing that column exactly once. Missing, duplicate, or out-of-order IDs stop the audit with `insufficient_evidence`. Dojo compares IDs in order without sorting rows, excludes the key from features, and records only the column name for replay. Always keep IDs attached to their original vectors. If values were swapped under unchanged IDs upstream, this check cannot detect it.

Grouped audits require at least one distinct patient per fold. After resolving inconsistent patient attributes by majority vote, at least one permutation stratum must contain different attribute values. Strata use the task label for independent rows and the set of observed labels for each patient in grouped audits.

For multi-column CSV or Parquet files, select columns with `--label-column`, `--attribute-column`, and `--groups-column`. Additional options include `--seed` (default `0`), `--permutations` (default `200`), `--alpha` (default `0.05`), `--quick`, and `--skip-selftest`.

### 3. Self-Test and Replay Verification

Run the standalone self-test battery or verify an existing run record:

```bash
dojo selftest --out runs/selftest
dojo rerun runs/my-run/record.json
```

`dojo rerun` verifies SHA-256 hashes of the input files (or reconstructs synthetic inputs from metadata), replays the audit with the recorded configuration and seed, and prints `MATCH` (exit code `0`) or `MISMATCH` (exit code `1`).

---

## Reproduce

See [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the full reproducibility guide (environment pinning, offline verification, local real-data protocol, and CI checks).

1. Regenerate the synthetic demo (quick mode finishes in under 2 minutes on CPU) and verify deterministic replay (`MATCH`):

```bash
dojo audit --demo --quick --out runs/demo
dojo rerun runs/demo/record.json
```

2. Reproduce the 20-seed self-test calibration rates (`seeds 0..19`, `n_permutations=200`, `alpha=0.05`, patient-grouped synthetic data):

```bash
dojo selftest --seeds 20 --quick
dojo selftest --seeds 20 --full
```

Verified 20-seed calibration rates (`shortkit-ml` 0.2.1):

| Case | Strength | Expected | Quick (`n=300, d=32`) | Full (`n=600, d=64`) |
|---|---|---|---|---|
| `planted_weak` | `0.35` | Flag | `13/20` (`65.0%`, mean stat `0.7229`, mean p `0.0878`) | `20/20` (`100.0%`, mean stat `0.7278`, mean p `0.0100`) |
| `planted_medium` | `0.70` | Flag | `20/20` (`100.0%`, mean stat `0.8198`, mean p `0.0050`) | `20/20` (`100.0%`, mean stat `0.8317`, mean p `0.0050`) |
| `planted_strong` | `1.00` | Flag | `20/20` (`100.0%`, mean stat `0.9106`, mean p `0.0050`) | `20/20` (`100.0%`, mean stat `0.9038`, mean p `0.0050`) |
| `decoy` | `0.00` | Clear | `1/20` (`5.0%`, mean stat `0.6764`, mean p `0.3821`) | `0/20` (`0.0%`, mean stat `0.6605`, mean p `0.5147`) |
| **Overall battery `ok`** | - | Pass | **`19/20` (`95.0%`)** | **`20/20` (`100.0%`)** |

The self-test passes (`ok=true`) when `planted_medium` and `planted_strong` both flag and `decoy` stays clear.

---

## Contribute

See [`../CONTRIBUTING.md`](../CONTRIBUTING.md) for the full developer and adapter guide (local setup, module architecture, schema `0.1` adapter contract, coding standards, and PR verification bar).

Detector backends live under [`src/dojo_audit/adapters/`](https://github.com/criticaldata/dojo/tree/main/audit/src/dojo_audit/adapters). `adapters/shortkit.py` is the only module in `dojo_audit` that imports `shortcut_detect.audit` or `shortcut_detect.audit.report`. To add another detector backend without modifying the rest of the package, implement an adapter exposing:

```python
def run_audit(
    E,
    A,
    Y,
    groups=None,
    *,
    n_permutations: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    n_permutations_probe: int | None = None,
    n_folds: int = 5,
    cv_repeats: int = 5,
    n_bootstrap: int = 2000,
) -> dict: ...
```

returning the schema 0.1 `audit` block (JSON-safe, with `None` instead of `NaN`).

Before submitting a pull request, confirm all checks pass and outputs remain deterministic in `seed`:

```bash
pytest
ruff check src tests
mypy src
uv lock --check
```

Code under `src/dojo_audit/` uses small typed functions, one-line docstrings on public functions, and no inline comments. Never commit `.npy`, `.csv`, `.parquet`, or credentialed clinical files.

---

## Limitations

- A flag means the attribute can be read from the embeddings beyond what the task label explains; it is shortcut potential, not proof the model uses it.
- The verdict holds only for this population, data source, preprocessing and model version.
- Detection only: version 0 does not suggest or apply fixes.
- Self-test thresholds and the verdict rule are version 0 proposals.

## Citation

If you use `dojo-audit`, please cite the primary DOJO paper, [Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818) (Alexa Q. Xiang et al., 2026, SSRN preprint), [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML), and the `dojo-audit` software (see BibTeX entries in the [root README](../README.md#citation) and [`CITATION.cff`](../CITATION.cff)).

## License

MIT License. See [LICENSE](../LICENSE).

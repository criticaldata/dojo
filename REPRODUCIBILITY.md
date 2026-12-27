# Reproducibility Guide

This guide documents how to reproduce every verification result in **DOJO (Distributed Open Justice Oversight)** version 0 (`dojo-audit`), built on [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML). All audits run locally on CPU with no outbound network access and no GPU required.

For project overview and citations, see [`README.md`](README.md). For full CLI documentation and backend adapter details, see [`audit/README.md`](audit/README.md).

---

## 1. Pinned Environment

`dojo-audit` requires **Python 3.10, 3.11, or 3.12** (`requires-python = ">=3.10,<3.13"` in [`audit/pyproject.toml`](audit/pyproject.toml)). Exact resolved dependencies are locked in [`audit/uv.lock`](audit/uv.lock) (`dojo-audit 0.0.1`, `shortkit-ml 0.2.1`, `numpy 1.26.4`, `torch 2.2.2`, `torchvision 0.17.2`).

### Reproducible setup with `uv` (recommended)

```bash
git clone https://github.com/criticaldata/dojo.git
cd dojo/audit
uv sync --frozen --extra dev
```

To include optional `.parquet` support (`pyarrow>=14.0.0,<20.0.0`, pinned below 20 to match `numpy<2`):

```bash
uv sync --frozen --extra dev --extra parquet
```

### CPU-only install on Linux workstations or clusters with `pip`

On CPU-only Linux machines, install CPU-only PyTorch wheels first to avoid multi-GB CUDA downloads:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<2.3.0" "torchvision>=0.17.0,<0.18.0"
pip install -e ".[dev]"
```

For optional `.parquet` input support with `pip`:

```bash
pip install -e ".[parquet]"
```

To install `dojo-audit` directly without cloning the repository:

```bash
pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"
```

Verify the installation:

```bash
dojo --version
```

Expected output: `dojo-audit 0.0.1`.

---

## 2. Offline Synthetic Demo and Deterministic Replay

The `--demo` command generates a deterministic, patient-grouped synthetic chest X-ray style cohort (`n = 600`, `d = 64`, planted shortcut `strength = 0.7`, `seed = 0`, task `"pleural effusion"`, attribute `"race"`). No external dataset or network connection is used.

### Quick demo (~42s on CPU)

Runs the quick self-test battery (`n = 300, d = 32`) and `K = 200` conditional permutations for the primary `probe` detector:

```bash
dojo audit --demo --quick --out runs/demo
```

Expected output:

- Verdict: `failed`
- Primary detector (`probe`): statistic `0.8412`, `p = 0.0050`
- Self-test: `ok = true`
- Outputs written: `runs/demo/record.json` and `runs/demo/report.html`

### Full demo (~81s on CPU, regenerates `demo/example-report.html`)

Runs the full self-test battery (`n = 600, d = 64`) and `K = 500` conditional permutations for the primary `probe` detector (matching the checked-in [`demo/example-report.html`](demo/example-report.html)):

```bash
dojo audit --demo --out runs/demo
```

Expected output:

- Verdict: `failed`
- Primary detector (`probe`): statistic `0.8412`, `p = 0.0020` (`K = 500` probe permutations)
- Self-test: `ok = true`
- Outputs written: `runs/demo/record.json` and `runs/demo/report.html`

### Deterministic replay check

Replay any run record to verify exact reproduction:

```bash
dojo rerun runs/demo/record.json
```

- Prints `MATCH` and exits with code `0` when the verdict status, all detector metrics (`statistic`, `null_mean`, `null_sd`, `z`, `p_value`, `p_bh`, `ci_low`, `ci_high`, `flag`), and all self-test case outputs match within floating-point tolerance (`rtol = 1e-9, atol = 1e-12`).
- Modifying any input file causes `dojo rerun` to print `MISMATCH` with the SHA-256 mismatch details and exit with code `1`.

### Offline network-isolation check

Run both `audit` and `rerun` with proxy variables pointed at a closed loopback port to confirm zero runtime network calls:

```bash
HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 NO_PROXY= \
  dojo audit --demo --quick --out runs/demo-offline
HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 NO_PROXY= \
  dojo rerun runs/demo-offline/record.json
```

Both commands complete locally and print `MATCH` with exit code `0`.

---

## 3. 20-Seed Self-Test Calibration

Reproduce the multi-seed self-test calibration across `seeds 0..19` (`n_permutations = 200`, `alpha = 0.05`, patient-grouped synthetic cohorts):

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

The self-test battery passes (`ok = true`) when `planted_medium` and `planted_strong` both flag and `decoy` stays clear. To run and persist a single-seed self-test record (`seed = 0` by default) and verify its replay:

```bash
dojo selftest --out runs/selftest
dojo rerun runs/selftest/record.json
```

---

## 4. Running and Reproducing on Local Real Data

### Audit command

Point `dojo audit` to local `.npy`, `.csv`, or `.parquet` files containing 2D image embeddings, binary task labels, a sensitive attribute, and optional patient IDs for patient-level splits:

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

Optional flags supported by `dojo audit`:

- `--row-id-column exam_id` checks that every CSV or Parquet input contains the same unique exam IDs in the same order. See the [keyed example](audit/README.md#2-audit-local-files).
- `--label-column`, `--attribute-column`, `--groups-column`: select specific columns from multi-column `.csv` or `.parquet` files.
- `--seed` (default `0`): random seed for deterministic splits, permutations, and self-tests.
- `--permutations` (default `200`): number of conditional permutations (`probe` uses `max(500, permutations)` unless `--quick` is set).
- `--alpha` (default `0.05`): significance threshold.
- `--quick`: run the quick self-test battery (`n = 300, d = 32`) and use `--permutations` directly for `probe`.
- `--skip-selftest`: skip the synthetic self-test battery and run only preflight plus the conditional audit.

### What `record.json` (schema `0.1`) captures

Every run writes `record.json` (JSON without `NaN` values) and `report.html` to `--out`. `record.json` records all provenance needed for independent replay:

- **Top-level metadata:** `schema_version` (`0.1`), `dojo_version`, `created_utc`, and the exact CLI `command`.
- **Inputs and integrity (`inputs`):** task and attribute names, file paths, optional column selections, array shapes and group counts, and lowercase hexadecimal **SHA-256 fingerprints** of every input file (`embeddings`, `labels`, `attribute`, and optional `groups`).
- **Configuration (`config`):** exact `seed`, `n_permutations`, `n_permutations_probe`, `alpha`, `n_folds` (`5`), `cv_repeats` (`5`), `n_bootstrap` (`2000`), `quick`, and `skip_selftest`.
- **Environment (`environment`):** Python version, OS platform, and installed versions of `dojo-audit`, `shortkit-ml`, `numpy`, and `torch`.
- **Pipeline results (`preflight`, `selftest`, `audit`, `verdict`):** all applicable preflight checks, per-case self-test metrics, primary (`probe`) and secondary ShortKit-ML detector statistics/p-values/CIs/flags, and the verdict (`passed`, `warned`, `failed`, or `insufficient_evidence`) with its scope conditions.
- **Limitations and runtime (`limitations`, `runtime`):** version 0 interpretation boundaries plus elapsed `seconds` and `peak_memory_mb`.

Replay reads `inputs.row_id_column` when present and repeats the order check. It compares the status of each recorded preflight check, even if the overall verdict remains the same. File fingerprints verify that inputs have not changed since the original run. They cannot establish that the files were aligned when exported. Older records without exam keys can replay as `MISMATCH` when a previous `passed` becomes `warned` or when a cohort fails a new preflight check. Keep the original record and software revision for comparison.

### Cross-site replay

To independently verify an audit without moving protected data outside governed storage:

1. Share `runs/my-run/record.json` (and optionally `report.html`) with an authorized collaborator who has local access to the exact same input files.
2. Ensure the collaborator has the matching input files at the recorded paths (or placed alongside `record.json`).
3. Run:

```bash
dojo rerun runs/my-run/record.json
```

`dojo rerun` validates every file's SHA-256 hash against `record.json` before re-executing the pipeline with the exact recorded configuration and seed, then prints `MATCH` (exit code `0`) if the reproduced audit matches or `MISMATCH` (exit code `1`) with specific differences.

### Privacy and scope

- **No clinical data in this repository:** No patient, clinical, or credentialed datasets are stored in or required by this repository. Never commit `.npy`, `.csv`, `.parquet`, or protected health files.
- **Detection only:** Version 0 measures shortcut potential in embeddings beyond what the task label explains. A flag is not proof that a deployed model relies on the sensitive attribute, and a passing run is not a universal safety guarantee or regulatory approval.

---

## 5. Automated Test Suite, Static Checks, and Website QA

### Python package tests and static checks

Run from [`audit/`](audit/):

```bash
cd audit
pytest
ruff check src tests
mypy src tests
uv lock --check
```

The GitHub Actions workflow [`.github/workflows/audit-tests.yml`](.github/workflows/audit-tests.yml) automatically executes `pytest tests/ -v --cov=dojo_audit --cov-report=term-missing` across Python `3.10`, `3.11`, and `3.12` on pushes and pull requests affecting `audit/**` or the workflow file.

### Static website QA checks

Run from the repository root (with a local HTTP server serving the repository at `DOJO_QA_URL`, defaulting to `http://127.0.0.1:4173/`, for the Playwright checks in `scripts/qa.mjs`):

```bash
node scripts/qa.mjs
node scripts/qa-bibliography.mjs
node scripts/qa-team.mjs
```

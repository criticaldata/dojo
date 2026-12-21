# Dojo Audit (version 0)

> **Dojo Audit** runs local, CPU-only, reproducible shortcut audits on clinical imaging embeddings using [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML). Nothing leaves the machine. Detection only: a flag means shortcut potential in the embeddings beyond what the task label explains, not proof that a model relies on it.

[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](../LICENSE)
[![CI](https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml/badge.svg)](https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml)
[![Built on ShortKit-ML](https://img.shields.io/badge/built%20on-ShortKit--ML%200.2.1-2f634e.svg)](https://github.com/criticaldata/ShortKit-ML)

## Overview

Given image embeddings, binary task labels, a sensitive attribute, and optional patient IDs, Dojo checks the inputs (preflight), tests itself on planted shortcuts and random decoys (self-test), and runs the ShortKit-ML calibrated conditional audit. Each run writes exactly two files to `--out`:

- `report.html`: one self-contained, printable page with verdict, detector table, self-test battery, preflight checks, limitations, and input fingerprints.
- `record.json`: a deterministic schema 0.1 run record that `dojo rerun` can replay to verify exact reproduction.

## Install

Requires Python 3.10, 3.11, or 3.12 (matching `shortkit-ml>=0.2.1`).

```bash
pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"
```

For local development with `uv`:

```bash
git clone https://github.com/criticaldata/dojo.git
cd dojo/audit
uv sync --extra dev
```

Or with `pip` in a Python 3.10 to 3.12 virtual environment:

```bash
pip install -e ".[dev]"
```

For optional `.parquet` input support:

```bash
pip install -e ".[parquet]"
```

## Quick Start

Run the offline synthetic demo (chest X-ray style synthetic data with a medium planted shortcut, no clinical data required):

```bash
dojo audit --demo --out runs/demo
```

Audit local embedding and metadata files (`.npy`, `.csv`, or `.parquet`):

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

For multi-column CSV or Parquet files, select columns with `--label-column`, `--attribute-column`, and `--groups-column`.

Run the self-test battery alone or verify an existing run record:

```bash
dojo selftest --out runs/selftest
dojo rerun runs/my-run/record.json
```

## Reproduce

1. Regenerate the synthetic demo (quick mode, finishes in under 2 minutes on CPU) and verify exact replay (`MATCH`):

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
|------|----------|----------|-----------------------|----------------------|
| `planted_weak` | `0.35` | Flag | `13/20` (`65.0%`, mean stat `0.7229`) | `20/20` (`100.0%`, mean stat `0.7278`) |
| `planted_medium` | `0.70` | Flag | `20/20` (`100.0%`, mean stat `0.8198`) | `20/20` (`100.0%`, mean stat `0.8317`) |
| `planted_strong` | `1.00` | Flag | `20/20` (`100.0%`, mean stat `0.9106`) | `20/20` (`100.0%`, mean stat `0.9038`) |
| `decoy` | `0.00` | Clear | `1/20` (`5.0%`, mean stat `0.6764`) | `0/20` (`0.0%`, mean stat `0.6605`) |
| **Overall battery `ok`** | - | Pass | **`19/20` (`95.0%`)** | **`20/20` (`100.0%`)** |

The self-test passes (`ok=true`) when `planted_medium` and `planted_strong` both flag and `decoy` stays clear.

## Contribute

Detector backends live under `src/dojo_audit/adapters/`. `adapters/shortkit.py` is the only module in `dojo_audit` that imports `shortcut_detect.audit` or `shortcut_detect.audit.report`. To plug in another detector backend without modifying the rest of the package, add an adapter module exposing:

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
) -> dict: ...
```

returning the schema 0.1 `audit` block (JSON-safe, with `None` instead of `NaN`).

Before submitting changes, confirm all checks pass and results remain deterministic in `seed`:

```bash
pytest
ruff check src tests
mypy src
```

Code under `src/dojo_audit/` uses small typed functions, one-line docstrings on public functions, and no inline comments. Do not commit `.npy`, `.csv`, `.parquet`, or credentialed clinical files.

## Limitations

- A flag means the attribute can be read from the embeddings beyond what the task label explains; it is shortcut potential, not proof the model uses it.
- The verdict holds only for this population, data source, preprocessing and model version.
- Detection only: version 0 does not suggest or apply fixes.
- Self-test thresholds and the verdict rule are version 0 proposals.

## License

MIT License. See [LICENSE](../LICENSE).

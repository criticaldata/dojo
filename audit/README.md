# Dojo Audit (version 0)

> **Dojo Audit** runs local, reproducible shortcut audits on medical imaging embeddings using [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML). Nothing leaves the machine.

[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](../LICENSE)
[![CI](https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml/badge.svg)](https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml)

## Overview

Given image embeddings, binary task labels, a sensitive attribute, and optional patient IDs, Dojo runs input preflight checks, executes a self-test battery on planted shortcuts and decoys, calls the ShortKit-ML calibrated conditional audit, and writes:

- `report.html`: a self-contained one-page report with verdict, detector table, self-test results, preflight checks, and limitations.
- `record.json`: a deterministic run record that `dojo rerun` can replay to verify exact reproduction.

A flagged audit indicates shortcut potential in the embeddings beyond what the task label explains; it is not proof that a downstream model relies on that attribute.

## Installation

Requires Python 3.10, 3.11, or 3.12 (matching `shortkit-ml>=0.2.1`).

```bash
pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"
```

For local development:

```bash
git clone https://github.com/criticaldata/dojo.git
cd dojo/audit
uv sync --extra dev
```

Or with pip in a Python 3.10 to 3.12 virtual environment:

```bash
pip install -e ".[dev]"
```

For optional `.parquet` input support:

```bash
pip install -e ".[parquet]"
```

## Quick Start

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

## Demo (Synthetic Data)

Run the full workflow offline on synthetic chest X-ray style embeddings with a planted shortcut:

```bash
dojo audit --demo --out runs/demo
```

## Reproduce

Exact commands to regenerate the demo report, verify deterministic rerun, and reproduce self-test calibration rates across seeds:

```bash
dojo audit --demo --out runs/demo
dojo rerun runs/demo/record.json
dojo selftest --out runs/selftest
```

Calibration rates across seeds will be listed here once the self-test battery is finalized.

## Contribute

Detector backends live under `src/dojo_audit/adapters/`. To plug in another detector backend, implement a module exposing `run_audit(E, A, Y, groups=None, *, n_permutations=200, seed=0, alpha=0.05) -> dict` returning the `audit` record block.

Run the test suite before submitting changes:

```bash
pytest
```

## License

MIT License. See [LICENSE](../LICENSE).

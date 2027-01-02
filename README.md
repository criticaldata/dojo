<p align="center">
  <a href="https://criticaldata.github.io/dojo/">
    <img src="assets/dojo-logo.gif" alt="DOJO, Distributed Open Justice Oversight" width="560">
  </a>
</p>

<p align="center">
  <strong>Open, community-driven adversarial evaluation of clinical AI, led by <a href="https://criticaldata.mit.edu">MIT Critical Data</a>.</strong>
</p>

<p align="center">
  <a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818"><img src="https://img.shields.io/badge/paper-SSRN%20preprint-8f3f30.svg" alt="DOJO Paper (SSRN preprint)"></a>
  <a href="https://criticaldata.github.io/dojo/"><img src="https://img.shields.io/badge/website-criticaldata.github.io%2Fdojo-25221f.svg" alt="Website"></a>
  <a href="https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml"><img src="https://github.com/criticaldata/dojo/actions/workflows/audit-tests.yml/badge.svg" alt="Audit Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10--3.12-2f634e.svg" alt="Python 3.10-3.12"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6e6861.svg" alt="MIT License"></a>
</p>

---

DOJO tests a health AI system as a system rather than celebrating an isolated benchmark score. Every finding stays linked to the model, data, evaluator, environment, and re-test that produced it, so claims about clinical readiness can be traced, inspected, and repeated across institutions.

> **DOJO Paper:** [**Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI**](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818)
>
> Alexa Q. Xiang et al. (2026, SSRN preprint). Introduces DOJO's community-driven adversarial evaluation layer, its three connected planes, and its system-level framework for assessing health AI. [Read on SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818) · [Cite](#citation)

### Three Connected Planes

| Plane | What DOJO evaluates |
|---|---|
| **01 / Data** | Cohort integrity, missingness, documentation inequity, data leakage, and spurious signals before they reach a model. |
| **02 / Model** | Shortcut encoding, subgroup robustness, calibration, rare cases, shifted inputs, unsafe confidence, and abstention. |
| **03 / Clinical workflow** | Interoperability, local infrastructure, human-AI interaction, and operational readiness in clinical context. |

---

## Version 0: Local Shortcut Audit

Version 0 lives in [`audit/`](audit/) as the `dojo-audit` Python package. It runs local-first, reproducible shortcut audits on clinical imaging embeddings on CPU using [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML). Nothing leaves your machine.

### Hospital Workflow (5 Steps)

1. **Frame the clinical question:** Choose a binary task and sensitive attribute (for example, whether race can be read from pleural effusion chest X-ray embeddings beyond what the task label explains).
2. **Install locally on CPU:** Install `dojo-audit` on your hospital workstation or laptop with Python 3.10-3.12 and no GPU or external service required.
3. **Point to local files:** Supply embeddings (`.npy`, `.csv`, or `.parquet`), binary task labels, sensitive attribute values, and optional patient IDs for patient-level splits.
4. **Run preflight, self-test, and audit:** Dojo validates shapes and group sizes, verifies detector calibration against planted shortcuts and random decoys, and runs the ShortKit-ML conditional audit.
5. **Inspect and verify reruns:** Review the single-page printable `report.html` and schema 0.1 `record.json` (with SHA-256 input fingerprints), and verify exact replay anytime with `dojo rerun`.

### Quick Start

Run the offline synthetic demo on CPU and verify deterministic replay:

```bash
pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"
dojo audit --demo --out runs/demo
dojo rerun runs/demo/record.json
```

#### Optional ShortKit MCP demo

Use the default Python backend for local data. To try the same synthetic audit
through a local ShortKit-ML server, follow the [CPU setup](audit/README.md)
and run these commands from the `audit/` directory in your checkout:

```bash
python -m pip install -e ".[dev,mcp]"
dojo audit --demo --backend mcp --out runs/mcp
dojo rerun runs/mcp/record.json
```

The MCP backend supports only the grouped synthetic demo at alpha 0.05.
Installation may require network access. The audit runs locally over stdio
and stops if the server is unavailable or incompatible. Do not supply private data.

- **Interpret the result.** A successful demo returns a `FAILED` audit verdict
  because the synthetic data contains a deliberately planted shortcut.
- **Inspect the evidence.** Alongside the standard report and `record.json`,
  `mcp.json` stores input hashes and server responses in call order.
- **Verify the run.** `dojo rerun` checks the result with the native evaluator.
  To test the MCP connection again, repeat the audit with a fresh output directory.

See the [MCP guide](audit/README.md#optional-local-shortkit-mcp-demo) for
dependency versions, thread settings and parity tests.

#### Audit local data with the native backend

Use local `.npy`, `.csv`, or `.parquet` files.

```bash
dojo audit \
  --embeddings E.npy \
  --labels y.csv \
  --attribute a.csv \
  --groups g.csv \
  --task "pleural effusion" \
  --attribute-name race \
  --out runs/my-run
dojo rerun runs/my-run/record.json
```

> **Synthetic data and scope:** The public `--demo` command and [`demo/example-report.html`](demo/example-report.html) run strictly offline on CPU using **synthetic data** generated locally; no clinical or credentialed data is stored in this repository. Version 0 is **detection only**: a flag indicates shortcut potential in the embeddings beyond what the task label explains, not proof that a deployed model relies on it.

- Example report (synthetic data): [`demo/example-report.html`](demo/example-report.html) ([live preview](https://criticaldata.github.io/dojo/demo/example-report.html))
- Contributing guide (local dev setup, package architecture, detector adapter contract, coding standards, and PR verification bar): [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Reproducibility guide (pinned environment, offline demo, 20-seed calibration, real-data replay, and CI checks): [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- Full CLI reference, calibration rates, and adapter guide: [`audit/README.md`](audit/README.md)

---

## Papers

| Paper | Authors | Venue | Links |
|---|---|---|---|
| **Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI** | **Alexa Q. Xiang et al.** | **SSRN preprint, 2026** | **[paper (SSRN)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818)** |
| Agents Catching Agents: Shortcut Cascades and Benchmark Gaming in Clinical Multi-Agent Systems | Cajas Ordóñez et al. | MICCAI 2026 MedAgent Workshop (LNCS) | [paper (open access)](https://papers.miccai.org/miccai-2026-sat/paper/MedAgent_040.pdf) · [arXiv](https://arxiv.org/abs/2608.03744) · [code](https://github.com/criticaldata/benchmaxxing) |
| Silent Gaming and Observer Effects in the Evaluation of AI Agents | Cajas Ordóñez et al. | SSRN preprint, 2026 | [paper](https://ssrn.com/abstract=7805464) |
| ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs | Cajas Ordóñez et al. | arXiv preprint, 2026 | [arXiv](https://arxiv.org/abs/2609.15635) · [code](https://github.com/criticaldata/MODALENS) |
| Towards a Deterministic Math Solver for Clinical Language Models | Ocampo Osorio et al. | NeurIPS 2026 Global South CV Workshop (accepted) | [arXiv](https://arxiv.org/abs/2609.10728) · [code](https://github.com/felipeocampoos/BODHI-Medcalc-NeurIPS) |

---

## Repository Layout

| Path | Description |
|---|---|
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Developer and contributor guide: local setup, package map, detector adapter contract, coding standards, and PR verification bar. |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | End-to-end reproducibility guide: pinned environment, offline demo replay, 20-seed calibration, real-data protocol, and QA checks. |
| [`audit/`](audit/) | Version 0 Python package (`dojo-audit`), CLI, ShortKit-ML adapter, self-test battery, and test suite. |
| [`demo/`](demo/) | Pre-generated synthetic example report (`demo/example-report.html`). |
| `index.html`, `styles.css`, `script.js`, `assets/` | Static DOJO website published at [criticaldata.github.io/dojo](https://criticaldata.github.io/dojo/). |
| `scripts/` | Pre-publish QA checks for site links, bibliography entries, and team metadata. |
| [`CITATION.cff`](CITATION.cff) | Machine-readable citation metadata for the software. |

---

## Contact

- Leo Anthony Celi, Principal Investigator ([lceli@mit.edu](mailto:lceli@mit.edu))
- Sebastián Cajas Ordóñez ([sebasmos@mit.edu](mailto:sebasmos@mit.edu))

For collaboration, contributions, or institutional questions, [open an issue](https://github.com/criticaldata/dojo/issues).

## Citation

If you use DOJO or `dojo-audit` in your work, please cite the DOJO paper (Alexa Q. Xiang et al., 2026) and the software ([`CITATION.cff`](CITATION.cff)):

**DOJO paper**

```bibtex
@misc{xiang_dojo_2026,
  author       = {Xiang, Alexa Q. and others},
  title        = {{Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI}},
  howpublished = {SSRN preprint, abstract 6676818},
  year         = {2026},
  url          = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818}
}
```

**Software (`dojo-audit`)**

```bibtex
@software{cajas_ordonez_dojo_2026,
  author = {Cajas Ord{\'o}{\~n}ez, Sebastian},
  title  = {Dojo: Distributed Open Justice Oversight},
  year   = {2026},
  url    = {https://github.com/criticaldata/dojo}
}
```

## Acknowledgements

DOJO version 0 was supported in part by Anthropic's AI for Science program.

## Scope and License

The website is static (HTML, CSS, JavaScript) and holds no clinical data, credentials, API keys, or live evaluation services; never commit clinical or credentialed files to this repository. DOJO describes an evaluation framework and detection tooling, not a regulatory approval, a universal safety claim, or proof of patient-outcome benefit.

Licensed under the [MIT License](LICENSE).

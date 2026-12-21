<p align="center"><img src="assets/dojo-logo.gif" alt="DOJO, Distributed Open Justice Oversight" width="560"></p>

# DOJO: Distributed Open Justice Oversight

DOJO is an open, community-driven platform for continuous adversarial evaluation of clinical AI, led by [MIT Critical Data](https://criticaldata.mit.edu). It tests a health AI system as a system, across three connected planes: the data that shapes a model, the model itself, and the clinical workflow in which people rely on it. Findings stay linked to the model, data, evaluator, environment and re-test that produced them, so a claim about readiness can be traced and repeated.

Website: [criticaldata.github.io/dojo](https://criticaldata.github.io/dojo/)

## Version 0: local shortcut auditing

The version 0 Python package lives in [`audit/`](audit/). It runs local-first, reproducible shortcut audits on clinical imaging embeddings on CPU using [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML):

```bash
pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"
dojo audit --demo --out runs/demo
dojo rerun runs/demo/record.json
```

See [`audit/README.md`](audit/README.md) for full usage and calibration details, or view the generated [`demo/example-report.html`](demo/example-report.html) (synthetic data only).

## Papers

| Paper | Venue | Links |
|---|---|---|
| Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI | SSRN preprint, 2026 | [paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818) |
| Agents Catching Agents: Shortcut Cascades and Benchmark Gaming in Clinical Multi-Agent Systems | MICCAI 2026 MedAgent Workshop (LNCS) | [paper (open access)](https://papers.miccai.org/miccai-2026-sat/paper/MedAgent_040.pdf) · [arXiv](https://arxiv.org/abs/2608.03744) · [code](https://github.com/criticaldata/benchmaxxing) |
| Silent Gaming and Observer Effects in the Evaluation of AI Agents | SSRN preprint, 2026 | [paper](https://ssrn.com/abstract=7805464) |
| ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs | arXiv preprint, 2026 | [arXiv](https://arxiv.org/abs/2609.15635) · [code](https://github.com/criticaldata/MODALENS) |
| Towards a Deterministic Math Solver for Clinical Language Models | NeurIPS 2026 Global South CV Workshop (accepted) | [arXiv](https://arxiv.org/abs/2609.10728) · [code](https://github.com/felipeocampoos/BODHI-Medcalc-NeurIPS) |

## Contact

- Leo Anthony Celi, Principal Investigator ([lceli@mit.edu](mailto:lceli@mit.edu))
- Sebastián Cajas Ordóñez ([sebasmos@mit.edu](mailto:sebasmos@mit.edu))
- Yehudhah Rodriguez ([yehudhah.rodriguez@yachaytech.edu.ec](mailto:yehudhah.rodriguez@yachaytech.edu.ec))

Collaboration, contributions and institutional questions: [open an issue](https://github.com/criticaldata/dojo/issues).

Repository layout: `index.html`, `styles.css`, `script.js` and `assets/` are the site; `audit/` holds the version 0 Python package (`dojo-audit`); `demo/` holds the synthetic example report (`demo/example-report.html`); `scripts/` holds the QA checks run before publishing (links, bibliography, team entries); `docs/` holds working notes. Licensed under the MIT License.

The site is static (HTML, CSS, JavaScript) and holds no clinical data, credentials, API keys or live evaluation services; never commit those here. It describes an evaluation concept and a contribution model, not a regulatory approval, a universal safety claim or a patient-outcome benefit.

# Seven optional SAIL behavior checks

These tests call the public [SAIL implementation](https://github.com/MohShahin/SAIL_State-Action-Information-Leakage/tree/a5aaae53cc36d9e3b733d024b829d05b9db4a9ea) directly. Use a separate environment from the standard DOJO installation. From audit/ on Linux with Python 3.11, provision once with network access, then run isolated.

```bash
python3.11 -m venv .venv-sail
source .venv-sail/bin/activate
python -m pip install pytest==9.2.0 pandas==2.3.3 numpy==1.26.4
git clone https://github.com/MohShahin/SAIL_State-Action-Information-Leakage.git ../sail-reference
git -C ../sail-reference checkout --detach a5aaae53cc36d9e3b733d024b829d05b9db4a9ea
PYTHONPATH="$PWD/../sail-reference" unshare -Urn python -m pytest scenarios/test_sail.py -v
```

Use a host supporting user and network namespaces or an equivalent offline environment. Append `-k half` to select one case. Explicit invocation requires SAIL 0.1.6. The default test suite and package dependencies are unchanged.

Each case uses four deterministic synthetic rows, no random seed, and one shared timeline. The state window is [6, 10) in relative hours. Only the combined case supplies all five detector inputs.

| ID | Action start | Treatment intervals | Expected behavior |
|---|---:|---|---|
| separated | 12 | [0, 5) | No timing or overlap flag |
| half | 12 | [7, 9), [8, 9) | Nested intervals count once. Exactly 50% remains unflagged |
| overlap_only | 12 | [7, 10) | 75% flags overlap alone |
| timing_only | 9 | [] | All four actions begin early |
| tie | 10 | [10, 11) | Boundary equality is unflagged. Actual ordering remains ambiguous |
| unknown | Missing | [] | Timing is inconclusive |
| all_inputs | 9 | [7, 10) | Construction, reconstruction, overlap and timing flag. Persistence flags separately as a diagnostic |

The combined example forces a constant score during dosing and makes the hidden component recoverable by subtraction. The supplied AUROCs 0.81 and 0.82 and the 0.02 margin are artificial. No model was trained. The checks establish software behavior only. They provide no scientific or clinical validation or official DOJO integration.

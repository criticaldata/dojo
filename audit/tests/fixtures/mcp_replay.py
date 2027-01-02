"""ShortKit-shaped local test peer. Never runs an evaluator."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mode, marker = sys.argv[1:]
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    assert os.environ[key] == "1"
app = FastMCP("ShortKit-ML")
Path(marker).write_text(str(os.getpid()))


def replay(
    embeddings_path: str,
    attribute_path: str,
    task_path: str,
    groups_path: str,
    n_permutations: int,
    n_permutations_probe: int,
    seed: int,
) -> str:
    args = locals()
    data = json.loads(Path(__file__).with_name("shortkit_demo_seed0.json").read_text())
    for key, digest in data["inputs"].items():
        assert hashlib.sha256(Path(args[key]).read_bytes()).hexdigest() == digest
    for key in ("n_permutations", "n_permutations_probe", "seed"):
        assert args[key] == data["config"][key]
    Path(marker + ".called").touch()
    result = data["result"]
    if mode == "error":
        return json.dumps({"error": "private"})
    if mode == "raise":
        raise RuntimeError("private")
    if mode == "partial":
        return '{"probe":'
    if mode == "missing":
        del result["probe"]
    if mode == "invalid":
        result["detectors"][2]["ci_high"] = -1
    if mode == "nonfinite":
        result["extra"] = float("nan")
    if mode == "mismatch":
        result["seed"] += 1
    if mode == "exit":
        os._exit(7)
    if mode in ("timeout", "cancel"):
        time.sleep(60)
    return json.dumps(result)


def incompatible(seed: str) -> str:
    Path(marker + ".called").touch()
    return seed


app.tool(name="other" if mode == "unsupported" else "run_audit")(
    incompatible if mode == "schema" else replay
)
app.run(transport="stdio")

"""Fail CI if a required MCP test disappears or reports anything but success."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

REQUIRED = {
    "test_mcp": {
        *(f"test_real_shortkit_parity[{seed}]" for seed in (0, 1, 42)),
        *(
            f"test_failure_cleanup[{case}]"
            for case in ("timeout", "terminated", "error", "missing", "invalid")
        ),
        "test_stdio_cleanup[0]",
        "test_stdio_cleanup[30]",
        "test_discovery_contract",
        "test_wrong_shape",
    },
    "test_mcp_stdio": {
        f"test_recorded_stdio[{case}]"
        for case in (
            "repeat",
            "unsupported",
            "schema",
            "error",
            "raise",
            "partial",
            "missing",
            "invalid",
            "nonfinite",
            "mismatch",
            "exit",
            "timeout",
            "cancel",
        )
    },
    "test_mcp_evidence": {"test_recorded_demo", "test_bh_unsorted_tied_secondaries"},
    "test_threads": {"test_native_thread_scope", "test_uncontrolled_pool_stops_before_scoring"},
}


def check(path: Path) -> None:
    """Check JUnit from a single MCP-enabled job, including all real server seeds."""
    cases = ElementTree.parse(path).findall(".//testcase")
    seen: Counter[tuple[str, str]] = Counter()
    for case in cases:
        name = case.attrib["name"]
        if any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
            raise SystemExit(f"MCP test did not pass: {name}")
        seen[case.attrib["classname"].split(".")[-1], name] += 1
    for module, tests in REQUIRED.items():
        for test in sorted(tests):
            if seen[module, test] != 1:
                raise SystemExit(f"Expected exactly one result for {module}::{test}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))

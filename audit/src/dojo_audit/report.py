from __future__ import annotations

import base64
import binascii
import html
import math
import shlex
from pathlib import Path
from typing import Any

from dojo_audit.adapters import shortkit

DETECTOR_ORDER: tuple[str, ...] = (
    "probe",
    "statistical",
    "geometric",
    "bias_direction",
    "hbac_nmi",
    "frequency_topk",
)

DETECTOR_LABELS: dict[str, str] = {
    "probe": "Conditional probe",
    "statistical": "Statistical",
    "geometric": "Geometric",
    "bias_direction": "Bias direction PCA",
    "hbac_nmi": "HBAC (NMI)",
    "frequency_topk": "Frequency (top-k probe)",
}

VERDICT_META: dict[str, tuple[str, str]] = {
    "passed": ("PASSED", "status--passed"),
    "warned": ("WARNED", "status--warned"),
    "failed": ("FAILED", "status--failed"),
    "insufficient_evidence": ("INSUFFICIENT EVIDENCE", "status--insufficient"),
}

REPORT_CSS = """
:root {
  --ivory: #f5f1eb;
  --paper: #fffdf9;
  --ink: #25221f;
  --muted: #6e6861;
  --line: #d8d0c7;
  --soft: #ece6de;
  --terracotta: #8f3f30;
  --terracotta-bg: #faefed;
  --terracotta-line: #d9a79d;
  --sage: #2f634e;
  --sage-bg: #eef5f1;
  --sage-line: #a4c3b4;
  --ochre: #9a6700;
  --ochre-bg: #fdf6e7;
  --ochre-line: #dcc082;
  --slate: #524d47;
  --slate-bg: #f0eeeb;
  --slate-line: #c6c0b8;
  --font-display: Georgia, 'Times New Roman', serif;
  --font-body: system-ui, -apple-system, 'Segoe UI', sans-serif;
  --font-mono: ui-monospace, 'SFMono-Regular', Menlo, Consolas, monospace;
}

*, *::before, *::after {
  box-sizing: border-box;
}

html, body {
  margin: 0;
  padding: 0;
  background: var(--ivory);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 13.5px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}

.page {
  max-width: 920px;
  margin: 22px auto;
  padding: 26px 30px 24px;
  background: var(--paper);
  border: 1px solid var(--line);
  box-shadow: 0 12px 36px rgba(37, 34, 31, 0.06);
}

.header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  padding-bottom: 12px;
  border-bottom: 2px solid var(--ink);
}

.header__brand {
  display: flex;
  align-items: flex-start;
  gap: 12px;
}

.brand-mark {
  width: 34px;
  height: 34px;
  flex: 0 0 34px;
  margin-top: 2px;
}

.eyebrow {
  margin: 0 0 2px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
}

.header__title {
  margin: 0;
  font-family: var(--font-display);
  font-size: 22px;
  font-weight: 400;
  line-height: 1.15;
  letter-spacing: -0.01em;
}

.header__subtitle {
  margin: 4px 0 0;
  font-size: 12.5px;
  color: var(--muted);
}

.header__subtitle strong {
  color: var(--ink);
  font-weight: 600;
}

.header__meta {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 5px;
  text-align: right;
  font-size: 11.5px;
  color: var(--muted);
  flex-shrink: 0;
}

.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

.pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 2px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  line-height: 1.35;
  border: 1px solid transparent;
  white-space: nowrap;
}

.pill--synthetic {
  background: var(--ochre-bg);
  color: var(--ochre);
  border-color: var(--ochre-line);
}

.pill--pass {
  background: var(--sage-bg);
  color: var(--sage);
  border-color: var(--sage-line);
}

.pill--warn {
  background: var(--ochre-bg);
  color: var(--ochre);
  border-color: var(--ochre-line);
}

.pill--fail {
  background: var(--terracotta-bg);
  color: var(--terracotta);
  border-color: var(--terracotta-line);
}

.pill--neutral {
  background: var(--slate-bg);
  color: var(--slate);
  border-color: var(--slate-line);
}

.pill--primary {
  background: var(--ivory);
  color: var(--ink);
  border-color: var(--line);
  margin-left: 6px;
  font-size: 9px;
  padding: 1px 6px;
}

.synthetic-banner {
  margin-top: 10px;
  padding: 7px 12px;
  background: var(--ochre-bg);
  border: 1px solid var(--ochre-line);
  border-left: 3px solid var(--ochre);
  font-size: 11.5px;
  color: var(--ink);
}

.verdict {
  margin-top: 14px;
  padding: 14px 16px;
  border: 1px solid var(--line);
  border-left-width: 5px;
  background: var(--paper);
}

.verdict.status--passed {
  border-left-color: var(--sage);
  background: var(--sage-bg);
  border-color: var(--sage-line);
}

.verdict.status--warned {
  border-left-color: var(--ochre);
  background: var(--ochre-bg);
  border-color: var(--ochre-line);
}

.verdict.status--failed {
  border-left-color: var(--terracotta);
  background: var(--terracotta-bg);
  border-color: var(--terracotta-line);
}

.verdict.status--insufficient {
  border-left-color: var(--slate);
  background: var(--slate-bg);
  border-color: var(--slate-line);
}

.verdict__top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}

.verdict__badge {
  display: inline-block;
  padding: 4px 12px;
  border-radius: 2px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--paper);
  background: var(--slate);
}

.status--passed .verdict__badge {
  background: var(--sage);
}

.status--warned .verdict__badge {
  background: var(--ochre);
}

.status--failed .verdict__badge {
  background: var(--terracotta);
}

.status--insufficient .verdict__badge {
  background: var(--slate);
}

.verdict__metrics {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 11.5px;
  color: var(--muted);
}

.verdict__metrics strong {
  color: var(--ink);
  font-family: var(--font-mono);
  font-weight: 600;
}

.verdict__reason {
  margin: 9px 0 0;
  font-size: 14px;
  font-weight: 500;
  color: var(--ink);
}

.verdict__conditions {
  margin-top: 9px;
  padding: 7px 10px;
  background: rgba(255, 253, 249, 0.78);
  border: 1px solid var(--line);
  font-size: 11.5px;
  color: var(--slate);
}

.verdict__conditions-label {
  font-weight: 700;
  color: var(--ink);
  margin-right: 4px;
}

.section {
  margin-top: 16px;
}

.section__head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 8px;
  padding-bottom: 4px;
  border-bottom: 1px solid var(--line);
}

.section__title {
  margin: 0;
  font-family: var(--font-display);
  font-size: 15.5px;
  font-weight: 400;
  color: var(--ink);
}

.summary-box {
  margin: 0 0 10px;
  padding: 9px 12px;
  background: var(--ivory);
  border-left: 3px solid var(--ink);
  font-size: 12px;
  color: var(--ink);
}

.notice-box {
  padding: 10px 12px;
  background: var(--slate-bg);
  border: 1px solid var(--slate-line);
  font-size: 12px;
  color: var(--slate);
}

.figure-frame {
  margin: 0 0 10px;
  padding: 8px 10px;
  background: var(--paper);
  border: 1px solid var(--line);
  text-align: center;
}

.audit-figure__img {
  display: block;
  margin: 0 auto;
  max-width: 100%;
  max-height: 230px;
  height: auto;
  object-fit: contain;
}

.audit-figure__svg {
  display: block;
  width: 100%;
  max-height: 215px;
  height: auto;
}

.figure-caption {
  margin: 5px 0 0;
  font-size: 10.5px;
  color: var(--muted);
  text-align: left;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11.5px;
}

th, td {
  padding: 5px 7px;
  border-bottom: 1px solid var(--line);
  text-align: left;
  vertical-align: middle;
}

th {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  background: var(--ivory);
  border-top: 1px solid var(--line);
}

td.num, th.num {
  text-align: right;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

tr.row--primary td {
  background: #fbf8f3;
  font-weight: 600;
}

tr.row--flagged td {
  color: var(--terracotta);
}

.table-note {
  margin: 6px 0 0;
  font-size: 10.5px;
  color: var(--muted);
}

.two-col {
  display: grid;
  grid-template-columns: 1.18fr 1fr;
  gap: 14px;
  margin-top: 16px;
}

.card {
  border: 1px solid var(--line);
  background: var(--paper);
  padding: 11px 13px;
}

.card__head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--line);
}

.card__title {
  margin: 0;
  font-family: var(--font-display);
  font-size: 14px;
  font-weight: 400;
}

.card__meta {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 10.5px;
  color: var(--muted);
}

.compact-table th, .compact-table td {
  padding: 4px 5px;
  font-size: 10.5px;
}

.checks-list {
  list-style: none;
  margin: 0;
  padding: 0;
}

.checks-list__item {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 6px 8px;
  align-items: baseline;
  padding: 4px 0;
  border-bottom: 1px solid var(--soft);
  font-size: 11px;
}

.checks-list__item:last-child {
  border-bottom: none;
}

.checks-list__name {
  font-weight: 600;
  color: var(--ink);
  margin-right: 4px;
}

.checks-list__detail {
  color: var(--muted);
}

.limitations {
  margin-top: 14px;
  padding: 10px 14px;
  background: var(--ivory);
  border: 1px solid var(--line);
}

.limitations__list {
  margin: 6px 0 0;
  padding-left: 18px;
  font-size: 11px;
  color: var(--slate);
}

.limitations__list li {
  margin-bottom: 3px;
}

.limitations__list li:last-child {
  margin-bottom: 0;
}

.footer {
  margin-top: 14px;
  padding: 11px 14px;
  border: 1px solid var(--line);
  background: var(--paper);
}

.footer__grid {
  display: grid;
  grid-template-columns: 1fr 1fr 1.15fr;
  gap: 12px;
  margin-top: 6px;
  font-size: 10.5px;
}

.meta-block__title {
  margin: 0 0 4px;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}

.meta-dl {
  margin: 0;
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 2px 8px;
}

.meta-dl dt {
  color: var(--muted);
}

.meta-dl dd {
  margin: 0;
  color: var(--ink);
  word-break: break-word;
}

.rerun-bar {
  margin-top: 9px;
  padding: 7px 10px;
  background: var(--ink);
  color: var(--paper);
  font-family: var(--font-mono);
  font-size: 10.5px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  overflow-x: auto;
}

.rerun-bar__row {
  display: flex;
  gap: 8px;
  align-items: baseline;
  white-space: nowrap;
}

.rerun-bar__label {
  color: #b8afa5;
  text-transform: uppercase;
  font-size: 9px;
  letter-spacing: 0.08em;
  flex-shrink: 0;
}

@media (max-width: 740px) {
  .page {
    margin: 0;
    padding: 16px;
    border: none;
    box-shadow: none;
  }
  .two-col, .footer__grid {
    grid-template-columns: 1fr;
  }
  .header {
    flex-direction: column;
  }
  .header__meta {
    align-items: flex-start;
    text-align: left;
  }
}

@page {
  size: letter;
  margin: 6mm 8mm;
}

@media print {
  html, body {
    background: var(--paper);
    font-size: 8.4px;
    line-height: 1.2;
    print-color-adjust: exact;
    -webkit-print-color-adjust: exact;
  }
  .page {
    max-width: none;
    margin: 0;
    padding: 0;
    border: none;
    box-shadow: none;
  }
  .header {
    padding-bottom: 4px;
  }
  .eyebrow {
    font-size: 7px;
    margin-bottom: 1px;
  }
  .header__title {
    font-size: 15px;
  }
  .header__subtitle, .header__meta {
    font-size: 8px;
    gap: 2px;
  }
  .brand-mark {
    width: 22px;
    height: 22px;
    flex-basis: 22px;
  }
  .synthetic-banner {
    margin-top: 4px;
    padding: 3px 7px;
    font-size: 7.6px;
  }
  .verdict {
    margin-top: 5px;
    padding: 5px 9px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .verdict__badge {
    font-size: 8.5px;
    padding: 1.5px 8px;
  }
  .verdict__metrics {
    font-size: 8px;
    gap: 9px;
  }
  .verdict__reason {
    margin-top: 3px;
    font-size: 9.2px;
  }
  .verdict__conditions {
    margin-top: 3px;
    padding: 3px 6px;
    font-size: 7.6px;
  }
  .section {
    margin-top: 5px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .section__head {
    margin-bottom: 3px;
    padding-bottom: 1.5px;
  }
  .section__title {
    font-size: 11px;
  }
  .summary-box {
    margin-bottom: 4px;
    padding: 3.5px 7px;
    font-size: 7.7px;
    line-height: 1.22;
  }
  .figure-frame {
    margin-bottom: 4px;
    padding: 2.5px 6px;
  }
  .audit-figure__img {
    max-height: 29mm;
  }
  .audit-figure__svg {
    max-height: 29mm;
  }
  .figure-caption, .table-note {
    margin-top: 2px;
    font-size: 7px;
  }
  table {
    font-size: 7.7px;
  }
  th, td {
    padding: 1.8px 4.5px;
  }
  th {
    font-size: 6.8px;
  }
  .two-col {
    margin-top: 5px;
    gap: 7px;
    grid-template-columns: 0.96fr 1.14fr;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .card {
    padding: 5px 7px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .card__head {
    margin-bottom: 4px;
    padding-bottom: 2px;
  }
  .card__title {
    font-size: 10px;
  }
  .compact-table th, .compact-table td {
    padding: 1.6px 3px;
    font-size: 7.2px;
  }
  .checks-list__item {
    padding: 1px 0;
    gap: 3px 5px;
    font-size: 7px;
    line-height: 1.18;
  }
  .pill {
    font-size: 6.6px;
    padding: 0.5px 4px;
  }
  .limitations {
    margin-top: 5px;
    padding: 4px 8px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .limitations__list {
    margin-top: 2px;
    font-size: 7.2px;
  }
  .limitations__list li {
    margin-bottom: 0.8px;
  }
  .footer {
    margin-top: 5px;
    padding: 4px 8px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .footer__grid {
    margin-top: 3px;
    gap: 7px;
    font-size: 7.1px;
  }
  .meta-block__title {
    font-size: 7px;
    margin-bottom: 1.5px;
  }
  .meta-dl {
    gap: 0.8px 5px;
  }
  .rerun-bar {
    margin-top: 4px;
    padding: 3px 6px;
    font-size: 7.2px;
    gap: 1.5px;
  }
}
"""


def _esc(value: Any) -> str:
    text = "" if value is None else str(value)
    return html.escape(text.replace("\u2014", "-"), quote=True)


def _to_finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    return None


def _fmt_num(value: Any, digits: int = 3) -> str:
    num = _to_finite_float(value)
    if num is None:
        return "n/a"
    return f"{num:.{digits}f}"


def _fmt_p(value: Any) -> str:
    num = _to_finite_float(value)
    if num is None:
        return "n/a"
    if 0.0 <= num < 0.0001:
        return "<0.0001"
    if num < 0.01:
        return f"{num:.4f}"
    return f"{num:.3f}"


def _fmt_ci(low: Any, high: Any) -> str:
    lo = _to_finite_float(low)
    hi = _to_finite_float(high)
    if lo is None or hi is None:
        return "n/a"
    return f"[{lo:.3f}, {hi:.3f}]"


def _humanize_name(name: str) -> str:
    cleaned = name.replace("_", " ").strip()
    if not cleaned:
        return "Check"
    return cleaned[0].upper() + cleaned[1:]


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _extract_task_and_attribute(record: dict[str, Any]) -> tuple[str, str]:
    inputs = _as_dict(record.get("inputs"))
    config = _as_dict(record.get("config"))
    meta = _as_dict(inputs.get("meta"))
    synthetic = _as_dict(inputs.get("synthetic"))

    task = ""
    for candidate in (
        inputs.get("task"),
        config.get("task"),
        meta.get("task"),
        synthetic.get("task"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            task = candidate.strip()
            break

    attribute = ""
    for candidate in (
        inputs.get("attribute_name"),
        config.get("attribute_name"),
        meta.get("attribute_name"),
        synthetic.get("attribute_name"),
        config.get("attribute"),
        inputs.get("attribute") if isinstance(inputs.get("attribute"), str) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            attribute = candidate.strip()
            break

    return (task or "unspecified task", attribute or "unspecified attribute")


def _extract_synthetic_info(record: dict[str, Any]) -> tuple[bool, str]:
    inputs = _as_dict(record.get("inputs"))
    raw = inputs.get("synthetic")
    if not raw:
        return (False, "")
    detail = ""
    if isinstance(raw, dict):
        desc = raw.get("description")
        if isinstance(desc, str) and desc.strip():
            detail = desc.strip()
    else:
        meta = _as_dict(inputs.get("meta"))
        desc = meta.get("description") or inputs.get("description")
        if isinstance(desc, str) and desc.strip():
            detail = desc.strip()
    return (True, detail)


def _extract_file_hashes(inputs: dict[str, Any]) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    files_map = _as_dict(inputs.get("files"))
    for key in ("embeddings", "labels", "attribute", "groups"):
        entry = _as_dict(files_map.get(key)) or _as_dict(inputs.get(key))
        digest = entry.get("sha256")
        if isinstance(digest, str) and digest.strip():
            path_val = entry.get("path")
            items.append((key, str(path_val) if path_val else "", digest.strip()))
            seen.add(key)

    for mapping_key in ("fingerprints", "sha256"):
        mapping = _as_dict(inputs.get(mapping_key))
        for key, digest in mapping.items():
            if key not in seen and isinstance(digest, str) and digest.strip():
                items.append((str(key), "", digest.strip()))
                seen.add(str(key))

    return items


def _extract_rerun_command(record: dict[str, Any]) -> str:
    explicit = record.get("rerun_command")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    command = record.get("command")
    if isinstance(command, str) and command.strip():
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
        for idx, token in enumerate(tokens):
            if token == "--out" and idx + 1 < len(tokens):
                out_dir = tokens[idx + 1].rstrip("/")
                if out_dir:
                    return f"dojo rerun {out_dir}/record.json"
            if token.startswith("--out="):
                out_dir = token.split("=", 1)[1].rstrip("/")
                if out_dir:
                    return f"dojo rerun {out_dir}/record.json"
    return "dojo rerun record.json"


def _ordered_detectors(audit: dict[str, Any]) -> list[dict[str, Any]]:
    primary = str(audit.get("primary") or "probe")
    raw_list = _as_list(audit.get("detectors"))
    detectors = [item for item in raw_list if isinstance(item, dict)]
    rank = {name: idx for idx, name in enumerate(DETECTOR_ORDER)}

    def sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
        name = str(item.get("detector") or "")
        return (0 if name == primary else 1, rank.get(name, len(DETECTOR_ORDER)), name)

    return sorted(detectors, key=sort_key)


def _detector_label(name: str, labels: dict[str, str], is_primary: bool) -> str:
    raw = labels.get(name) or DETECTOR_LABELS.get(name) or _humanize_name(name)
    if is_primary and raw.lower().endswith("(primary)"):
        return raw[: -len("(primary)")].strip()
    return raw


def _detector_z(detector: dict[str, Any]) -> float | None:
    stat = _to_finite_float(detector.get("statistic"))
    null_mean = _to_finite_float(detector.get("null_mean"))
    null_sd = _to_finite_float(detector.get("null_sd"))
    if stat is not None and null_mean is not None and null_sd is not None and null_sd > 0.0:
        return (stat - null_mean) / null_sd
    return _to_finite_float(detector.get("z"))


def _render_brand_mark() -> str:
    return (
        '<svg class="brand-mark" viewBox="0 0 64 64" role="img" aria-label="DOJO">'
        '<rect width="64" height="64" rx="14" fill="#25221f"/>'
        '<circle cx="32" cy="32" r="19" fill="none" stroke="#8f3f30" stroke-width="3.5"/>'
        '<circle cx="32" cy="32" r="8.5" fill="#2f634e"/>'
        "</svg>"
    )


def _render_header(
    record: dict[str, Any],
    task: str,
    attribute: str,
    is_synthetic: bool,
    synthetic_detail: str,
) -> str:
    created = str(record.get("created_utc") or "unknown timestamp")
    schema_version = str(record.get("schema_version") or "0.1")
    synthetic_pill = (
        '<span class="pill pill--synthetic">SYNTHETIC DATA</span>' if is_synthetic else ""
    )
    banner = ""
    if is_synthetic:
        detail_suffix = f" {_esc(synthetic_detail)}" if synthetic_detail else ""
        banner = (
            '<div class="synthetic-banner" role="note">'
            "<strong>Synthetic data:</strong> This audit ran on synthetic data for demonstration "
            "or calibration, not real patient records."
            f"{detail_suffix}"
            "</div>"
        )
    return (
        '<header class="header">'
        '<div class="header__brand">'
        f"{_render_brand_mark()}"
        "<div>"
        '<p class="eyebrow">DOJO Audit Report</p>'
        '<h1 class="header__title">Embedding Shortcut Audit</h1>'
        '<p class="header__subtitle">'
        f"Task: <strong>{_esc(task)}</strong> &middot; "
        f"Attribute: <strong>{_esc(attribute)}</strong>"
        "</p>"
        "</div>"
        "</div>"
        '<div class="header__meta">'
        f"{synthetic_pill}"
        f'<span class="mono">{_esc(created)}</span>'
        f"<span>Schema {_esc(schema_version)}</span>"
        "</div>"
        "</header>"
        f"{banner}"
    )


def _render_verdict(record: dict[str, Any]) -> str:
    verdict = _as_dict(record.get("verdict"))
    raw_status = str(verdict.get("status") or "insufficient_evidence").strip().lower()
    badge_text, status_cls = VERDICT_META.get(
        raw_status, (raw_status.replace("_", " ").upper(), "status--insufficient")
    )
    reason = str(verdict.get("reason") or "No verdict explanation provided.")
    conditions = str(verdict.get("conditions") or "")

    audit = _as_dict(record.get("audit"))
    metric_chips: list[str] = []
    if audit:
        primary_name = str(audit.get("primary") or "probe")
        detectors = _ordered_detectors(audit)
        primary_det = next(
            (d for d in detectors if str(d.get("detector") or "") == primary_name), None
        )
        if primary_det is not None:
            metric_chips.append(
                f'<span>Primary stat <strong>{_fmt_num(primary_det.get("statistic"))}</strong></span>'
            )
            metric_chips.append(
                f'<span>p-value <strong>{_fmt_p(primary_det.get("p_value"))}</strong></span>'
            )
        n_val = _to_finite_float(audit.get("n"))
        if n_val is not None:
            metric_chips.append(f"<span>n <strong>{int(n_val)}</strong></span>")

    metrics_html = (
        f'<div class="verdict__metrics">{"".join(metric_chips)}</div>' if metric_chips else ""
    )
    conditions_html = ""
    if conditions:
        conditions_html = (
            '<div class="verdict__conditions">'
            '<span class="verdict__conditions-label">Scope and conditions:</span>'
            f"{_esc(conditions)}"
            "</div>"
        )

    return (
        f'<section class="verdict {status_cls}" aria-label="Audit verdict">'
        '<div class="verdict__top">'
        f'<span class="verdict__badge">{_esc(badge_text)}</span>'
        f"{metrics_html}"
        "</div>"
        f'<p class="verdict__reason">{_esc(reason)}</p>'
        f"{conditions_html}"
        "</section>"
    )


def _render_fallback_summary(audit: dict[str, Any], attribute: str, task: str) -> str:
    primary_name = str(audit.get("primary") or "probe")
    detectors = _ordered_detectors(audit)
    primary_det = next(
        (d for d in detectors if str(d.get("detector") or "") == primary_name), None
    )
    if primary_det is None:
        return "The primary conditional probe did not run, so no shortcut decision could be computed."

    stat = _fmt_num(primary_det.get("statistic"))
    null_mean = _fmt_num(primary_det.get("null_mean"))
    null_sd = _fmt_num(primary_det.get("null_sd"))
    p_val = _fmt_p(primary_det.get("p_value"))
    ci_str = _fmt_ci(primary_det.get("ci_low"), primary_det.get("ci_high"))
    ci_clause = f" (95% CI {ci_str})" if ci_str != "n/a" else ""

    secondary = [d for d in detectors if str(d.get("detector") or "") != primary_name]
    flagged_sec = sum(1 for d in secondary if bool(d.get("flag")))

    outcome = (
        f"The primary conditional probe flagged shortcut potential for {attribute} beyond {task}."
        if bool(primary_det.get("flag"))
        else f"The primary conditional probe did not flag shortcut potential for {attribute} beyond {task}."
    )
    return (
        f"{outcome} Observed statistic is {stat}{ci_clause} against a conditional permutation null "
        f"of {null_mean} (SD {null_sd}), p = {p_val}. Among {len(secondary)} secondary detectors, "
        f"{flagged_sec} flagged after Benjamini-Hochberg correction."
    )


def _render_audit_svg(audit: dict[str, Any], labels: dict[str, str]) -> str:
    detectors = _ordered_detectors(audit)
    if not detectors:
        return ""

    primary = str(audit.get("primary") or "probe")
    cap = 40.0
    z_values: list[float | None] = [_detector_z(d) for d in detectors]

    max_plot_z = 6.0
    for d, z_val in zip(detectors, z_values, strict=True):
        if z_val is not None:
            max_plot_z = max(max_plot_z, min(z_val, cap) + 2.5)
        if str(d.get("detector") or "") == primary:
            null_mean = _to_finite_float(d.get("null_mean"))
            null_sd = _to_finite_float(d.get("null_sd"))
            ci_hi = _to_finite_float(d.get("ci_high"))
            if ci_hi is not None and null_mean is not None and null_sd is not None and null_sd > 0.0:
                z_hi = (ci_hi - null_mean) / null_sd
                max_plot_z = max(max_plot_z, min(z_hi, cap) + 2.5)

    x_min = -3.5
    x_max = math.ceil(max_plot_z / 2.0) * 2.0
    width = 760.0
    left = 185.0
    right = 708.0
    plot_w = right - left
    top = 28.0
    row_h = 26.0
    bottom = 34.0
    height = top + len(detectors) * row_h + bottom

    def to_x(val: float) -> float:
        clamped = max(x_min, min(val, x_max))
        return left + ((clamped - x_min) / (x_max - x_min)) * plot_w

    parts: list[str] = [
        f'<svg class="audit-figure__svg" viewBox="0 0 {int(width)} {int(height)}" '
        'role="img" aria-label="Detector statistics relative to the conditional permutation null">',
        f'<rect x="0" y="0" width="{width:.1f}" height="{height:.1f}" fill="#fffdf9"/>',
    ]

    band_x1 = to_x(-2.0)
    band_x2 = to_x(2.0)
    plot_bottom = top + len(detectors) * row_h
    parts.append(
        f'<rect x="{band_x1:.1f}" y="{top - 4:.1f}" width="{band_x2 - band_x1:.1f}" '
        f'height="{plot_bottom - top + 4:.1f}" fill="#ece6de"/>'
    )
    zero_x = to_x(0.0)
    parts.append(
        f'<line x1="{zero_x:.1f}" y1="{top - 4:.1f}" x2="{zero_x:.1f}" '
        f'y2="{plot_bottom:.1f}" stroke="#9b938a" stroke-width="1" stroke-dasharray="3 3"/>'
    )

    parts.append(
        '<text x="14" y="14" font-size="10" font-weight="700" '
        'fill="#25221f" font-family="system-ui, sans-serif">'
        "Signal vs. conditional permutation null (null SD)</text>"
    )

    legend_x = right - 205.0
    parts.append(
        f'<circle cx="{legend_x:.1f}" cy="11" r="3.5" fill="#8f3f30"/>'
        f'<text x="{legend_x + 8:.1f}" y="14" font-size="9" fill="#524d47" '
        'font-family="system-ui, sans-serif">Flagged</text>'
        f'<circle cx="{legend_x + 62:.1f}" cy="11" r="3.5" fill="#2f634e"/>'
        f'<text x="{legend_x + 70:.1f}" y="14" font-size="9" fill="#524d47" '
        'font-family="system-ui, sans-serif">Clear</text>'
        f'<rect x="{legend_x + 110:.1f}" y="7" width="11" height="8" fill="#ece6de" stroke="#d8d0c7"/>'
        f'<text x="{legend_x + 126:.1f}" y="14" font-size="9" fill="#524d47" '
        'font-family="system-ui, sans-serif">+/- 2 SD null</text>'
    )

    for idx, (det, z_val) in enumerate(zip(detectors, z_values, strict=True)):
        y = top + idx * row_h + row_h * 0.5
        name = str(det.get("detector") or "")
        is_primary = name == primary
        flagged = bool(det.get("flag"))
        color = "#8f3f30" if flagged else "#2f634e"
        label = _detector_label(name, labels, is_primary)
        p_str = _fmt_p(det.get("p_value"))

        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}" y2="{y:.1f}" '
            'stroke="#eee8e0" stroke-width="1"/>'
        )
        weight = "700" if is_primary else "500"
        parts.append(
            f'<text x="{left - 10:.1f}" y="{y - 1.5:.1f}" text-anchor="end" font-size="9.8" '
            f'font-weight="{weight}" fill="#25221f" font-family="system-ui, sans-serif">'
            f"{_esc(label)}</text>"
        )
        parts.append(
            f'<text x="{left - 10:.1f}" y="{y + 8.5:.1f}" text-anchor="end" font-size="8.2" '
            f'fill="#6e6861" font-family="ui-monospace, monospace">p = {_esc(p_str)}</text>'
        )

        if z_val is None:
            parts.append(
                f'<text x="{zero_x + 6:.1f}" y="{y + 3:.1f}" font-size="8.5" '
                'fill="#6e6861" font-family="system-ui, sans-serif">null SD is 0 (see table)</text>'
            )
            continue

        z_draw = min(z_val, cap)
        cx = to_x(z_draw)
        radius = 5.5 if is_primary else 4.2
        label_anchor_x = cx + radius

        if is_primary:
            null_mean = _to_finite_float(det.get("null_mean"))
            null_sd = _to_finite_float(det.get("null_sd"))
            ci_lo = _to_finite_float(det.get("ci_low"))
            ci_hi = _to_finite_float(det.get("ci_high"))
            if (
                ci_lo is not None
                and ci_hi is not None
                and null_mean is not None
                and null_sd is not None
                and null_sd > 0.0
            ):
                z_lo = min((ci_lo - null_mean) / null_sd, cap)
                z_hi = min((ci_hi - null_mean) / null_sd, cap)
                x_hi = to_x(z_hi)
                label_anchor_x = max(label_anchor_x, x_hi)
                parts.append(
                    f'<line x1="{to_x(z_lo):.1f}" y1="{y:.1f}" x2="{x_hi:.1f}" y2="{y:.1f}" '
                    f'stroke="{color}" stroke-width="3.5" stroke-linecap="round" opacity="0.55"/>'
                )

        parts.append(
            f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" '
            'stroke="#fffdf9" stroke-width="1.5"/>'
        )
        label_z = f"{z_val:.0f} SD" if z_val > cap else f"{z_val:+.1f}"
        parts.append(
            f'<text x="{label_anchor_x + 6:.1f}" y="{y + 3:.1f}" font-size="8.5" '
            f'fill="{color}" font-family="ui-monospace, monospace">{_esc(label_z)}</text>'
        )

    parts.append(
        f'<line x1="{left:.1f}" y1="{plot_bottom:.1f}" x2="{right:.1f}" '
        f'y2="{plot_bottom:.1f}" stroke="#b8afa5" stroke-width="1"/>'
    )

    step = max(2, int(math.ceil(x_max / 5.0 / 2.0) * 2))
    ticks = [0]
    cur = step
    while cur <= x_max:
        ticks.append(cur)
        cur += step

    for tick in ticks:
        tx = to_x(float(tick))
        parts.append(
            f'<line x1="{tx:.1f}" y1="{plot_bottom:.1f}" x2="{tx:.1f}" '
            f'y2="{plot_bottom + 4:.1f}" stroke="#9b938a" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{plot_bottom + 14:.1f}" text-anchor="middle" font-size="8.5" '
            f'fill="#6e6861" font-family="ui-monospace, monospace">{tick}</text>'
        )

    parts.append(
        f'<text x="{(left + right) / 2.0:.1f}" y="{height - 6:.1f}" text-anchor="middle" '
        'font-size="8.5" fill="#6e6861" font-family="system-ui, sans-serif">'
        "Standard deviations above conditional permutation null</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def _render_detector_table(audit: dict[str, Any], labels: dict[str, str]) -> str:
    primary = str(audit.get("primary") or "probe")
    detectors = _ordered_detectors(audit)
    rows_html: list[str] = []

    for det in detectors:
        name = str(det.get("detector") or "")
        is_primary = name == primary
        flagged = bool(det.get("flag"))
        label = _detector_label(name, labels, is_primary)
        primary_tag = '<span class="pill pill--primary">Primary</span>' if is_primary else ""

        row_classes: list[str] = []
        if is_primary:
            row_classes.append("row--primary")
        if flagged:
            row_classes.append("row--flagged")
        cls_attr = f' class="{" ".join(row_classes)}"' if row_classes else ""

        status_pill = (
            '<span class="pill pill--fail">Flagged</span>'
            if flagged
            else '<span class="pill pill--pass">Clear</span>'
        )
        rows_html.append(
            f'<tr{cls_attr} data-detector="{_esc(name)}">'
            f"<td>{_esc(label)}{primary_tag}</td>"
            f'<td class="num">{_esc(_fmt_num(det.get("statistic")))}</td>'
            f'<td class="num">{_esc(_fmt_ci(det.get("ci_low"), det.get("ci_high")))}</td>'
            f'<td class="num">{_esc(_fmt_p(det.get("p_value")))}</td>'
            f'<td class="num">{_esc(_fmt_p(det.get("p_bh")))}</td>'
            f"<td>{status_pill}</td>"
            "</tr>"
        )

    return (
        "<table>"
        "<thead><tr>"
        "<th>Detector</th>"
        '<th class="num">Statistic</th>'
        '<th class="num">95% CI</th>'
        '<th class="num">p-value</th>'
        '<th class="num">BH p-value</th>'
        "<th>Status</th>"
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table>"
        '<p class="table-note">'
        "Primary detector (probe) is judged at raw p &lt; alpha; secondary detectors use "
        "Benjamini-Hochberg adjusted p-values across the five secondary tests and are descriptive. "
        "Values marked n/a are not applicable or not estimated for that detector."
        "</p>"
    )


def _audit_missing_reason(record: dict[str, Any]) -> str:
    preflight = _as_dict(record.get("preflight"))
    checks = _as_list(preflight.get("checks"))
    failed_checks = [
        str(c.get("name") or "")
        for c in checks
        if isinstance(c, dict) and str(c.get("status") or "").lower() == "fail"
    ]
    if failed_checks or preflight.get("ok") is False:
        names = ", ".join(failed_checks) if failed_checks else "one or more checks"
        return (
            f"The shortcut audit did not run because preflight validation failed ({names}). "
            "Resolve the failed preflight checks below and rerun the audit."
        )
    selftest = record.get("selftest")
    if isinstance(selftest, dict) and selftest.get("ok") is False:
        return (
            "The shortcut audit did not run because the self-test battery failed on synthetic "
            "controls. Review the self-test results below before trusting audit output."
        )
    return "No shortcut audit results were recorded for this run."


def _load_shortkit_section(
    audit: dict[str, Any], attribute: str, task: str
) -> dict[str, Any] | None:
    builder = getattr(shortkit, "build_report_section", None)
    if not callable(builder):
        return None
    try:
        section = builder(audit, attribute=attribute, task=task)
    except Exception:
        return None
    return section if isinstance(section, dict) else None


def _clean_base64_image(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    compact = "".join(value.split())
    if not compact:
        return None
    try:
        raw = base64.b64decode(compact.encode("ascii"), validate=True)
    except (ValueError, binascii.Error):
        return None
    return compact if raw else None


def _render_audit_section(record: dict[str, Any], attribute: str, task: str) -> str:
    audit = record.get("audit")
    if not isinstance(audit, dict):
        reason = _audit_missing_reason(record)
        return (
            '<section class="section" aria-label="Audit findings">'
            '<div class="section__head">'
            '<div><p class="eyebrow">01 / Audit Findings</p>'
            '<h2 class="section__title">Shortcut Detection Results</h2></div>'
            '<span class="pill pill--neutral">Not Run</span>'
            "</div>"
            f'<div class="notice-box">{_esc(reason)}</div>'
            "</section>"
        )

    section = _load_shortkit_section(audit, attribute=attribute, task=task)
    labels = dict(DETECTOR_LABELS)
    if section is not None:
        raw_labels = section.get("labels")
        if isinstance(raw_labels, dict):
            for key, val in raw_labels.items():
                if isinstance(key, str) and isinstance(val, str) and val.strip():
                    labels[key] = val.strip()

    raw_summary = section.get("summary") if section is not None else None
    summary = (
        raw_summary.strip()
        if isinstance(raw_summary, str) and raw_summary.strip()
        else _render_fallback_summary(audit, attribute=attribute, task=task)
    )

    b64_png = _clean_base64_image(section.get("figure_png_b64")) if section is not None else None
    if b64_png is not None:
        visual = (
            f'<img class="audit-figure__img" src="data:image/png;base64,{b64_png}" '
            'alt="Detector statistics relative to the conditional permutation null">'
        )
    else:
        visual = _render_audit_svg(audit, labels)

    figure_html = ""
    if visual:
        figure_html = (
            '<figure class="figure-frame">'
            f"{visual}"
            '<figcaption class="figure-caption">'
            "Each point shows a detector statistic in standard deviations from its conditional "
            "permutation null (attribute shuffled within task strata). Shaded band indicates "
            "within 2 SD of null."
            "</figcaption>"
            "</figure>"
        )

    table_html = _render_detector_table(audit, labels)
    return (
        '<section class="section" aria-label="Audit findings">'
        '<div class="section__head">'
        '<div><p class="eyebrow">01 / Audit Findings</p>'
        '<h2 class="section__title">Shortcut Detection Results</h2></div>'
        "</div>"
        f'<p class="summary-box">{_esc(summary)}</p>'
        f"{figure_html}"
        f"{table_html}"
        "</section>"
    )


def _render_selftest_card(selftest: Any) -> str:
    if not isinstance(selftest, dict):
        return (
            '<section class="card" aria-label="Self-test battery">'
            '<div class="card__head">'
            '<div><p class="eyebrow">02 / Calibration</p>'
            '<h2 class="card__title">Self-Test Battery</h2></div>'
            '<span class="pill pill--neutral">Skipped</span>'
            "</div>"
            '<div class="notice-box">'
            "Self-test battery was skipped for this run. Run without skipping self-test to "
            "confirm detector sensitivity on planted and decoy synthetic controls."
            "</div>"
            "</section>"
        )

    ok = bool(selftest.get("ok"))
    mode = "Quick" if bool(selftest.get("quick")) else "Full"
    badge = (
        '<span class="pill pill--pass">Passed</span>'
        if ok
        else '<span class="pill pill--fail">Failed</span>'
    )

    cases = [c for c in _as_list(selftest.get("cases")) if isinstance(c, dict)]
    rows: list[str] = []
    for case in cases:
        raw_name = str(case.get("name") or "")
        display_name = _humanize_name(raw_name)
        strength = _fmt_num(case.get("strength"), 2)
        expected = "Flag" if bool(case.get("expected_flag")) else "Clear"
        observed = "Flag" if bool(case.get("primary_flag")) else "Clear"
        stat = _fmt_num(case.get("statistic"))
        p_raw = case.get("p_value") if case.get("p_value") is not None else case.get("p_bh")
        p_val = _fmt_p(p_raw)
        correct = bool(case.get("correct"))
        res_pill = (
            '<span class="pill pill--pass">Pass</span>'
            if correct
            else '<span class="pill pill--fail">Fail</span>'
        )
        rows.append(
            f'<tr data-case="{_esc(raw_name)}">'
            f"<td>{_esc(display_name)}</td>"
            f'<td class="num">{_esc(strength)}</td>'
            f"<td>{expected}</td>"
            f"<td>{observed}</td>"
            f'<td class="num">{_esc(stat)}</td>'
            f'<td class="num">{_esc(p_val)}</td>'
            f"<td>{res_pill}</td>"
            "</tr>"
        )

    table_html = (
        '<table class="compact-table">'
        "<thead><tr>"
        "<th>Case</th>"
        '<th class="num">Str.</th>'
        "<th>Exp.</th>"
        "<th>Obs.</th>"
        '<th class="num">Stat</th>'
        '<th class="num">p-value</th>'
        "<th>Check</th>"
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table>"
    )
    return (
        '<section class="card" aria-label="Self-test battery">'
        '<div class="card__head">'
        '<div><p class="eyebrow">02 / Calibration</p>'
        '<h2 class="card__title">Self-Test Battery</h2></div>'
        f'<div class="card__meta"><span>{mode} mode</span>{badge}</div>'
        "</div>"
        f"{table_html}"
        "</section>"
    )


def _render_preflight_card(preflight: Any) -> str:
    pf = _as_dict(preflight)
    ok = bool(pf.get("ok"))
    checks = [c for c in _as_list(pf.get("checks")) if isinstance(c, dict)]
    if not ok:
        badge = '<span class="pill pill--fail">Failed</span>'
    elif any(c.get("status") == "warn" for c in checks):
        badge = '<span class="pill pill--warn">Warnings</span>'
    else:
        badge = '<span class="pill pill--pass">Passed</span>'

    items: list[str] = []
    for check in checks:
        raw_name = str(check.get("name") or "")
        status = str(check.get("status") or "fail").lower()
        detail = str(check.get("detail") or "")
        if status == "pass":
            pill_cls, pill_text = "pill--pass", "Pass"
        elif status == "warn":
            pill_cls, pill_text = "pill--warn", "Warn"
        else:
            pill_cls, pill_text = "pill--fail", "Fail"
        items.append(
            f'<li class="checks-list__item" data-check="{_esc(raw_name)}">'
            f'<span class="pill {pill_cls}">{pill_text}</span>'
            f'<div><span class="checks-list__name">{_esc(_humanize_name(raw_name))}:</span>'
            f'<span class="checks-list__detail">{_esc(detail)}</span></div>'
            "</li>"
        )

    body = (
        f'<ul class="checks-list">{"".join(items)}</ul>'
        if items
        else '<div class="notice-box">No preflight checks recorded.</div>'
    )
    return (
        '<section class="card" aria-label="Preflight checks">'
        '<div class="card__head">'
        '<div><p class="eyebrow">03 / Input Integrity</p>'
        '<h2 class="card__title">Preflight Checks</h2></div>'
        f"{badge}"
        "</div>"
        f"{body}"
        "</section>"
    )


def _render_limitations(limitations: Any) -> str:
    items = [str(item) for item in _as_list(limitations) if str(item).strip()]
    if not items:
        return ""
    lis = "".join(f"<li>{_esc(text)}</li>" for text in items)
    return (
        '<section class="limitations" aria-label="Limitations">'
        '<p class="eyebrow">04 / Limitations and Interpretation</p>'
        f'<ol class="limitations__list">{lis}</ol>'
        "</section>"
    )


def _format_group_counts(record: dict[str, Any]) -> str:
    audit = _as_dict(record.get("audit"))
    group_sizes = _as_dict(audit.get("group_sizes"))
    if group_sizes:
        return ", ".join(f"{k}: {v}" for k, v in group_sizes.items())
    inputs = _as_dict(record.get("inputs"))
    for key in ("group_counts", "group_sizes"):
        counts = _as_dict(inputs.get(key))
        if counts:
            return ", ".join(f"{k}: {v}" for k, v in counts.items())
    attr_entry = _as_dict(inputs.get("attribute"))
    attr_groups = _as_dict(attr_entry.get("groups"))
    if attr_groups:
        return ", ".join(f"{k}: {v}" for k, v in attr_groups.items())
    return "n/a"


def _format_sample_size(record: dict[str, Any]) -> str:
    audit = _as_dict(record.get("audit"))
    audit_n = _to_finite_float(audit.get("n"))
    if audit_n is not None:
        return str(int(audit_n))
    inputs = _as_dict(record.get("inputs"))
    input_n = _to_finite_float(inputs.get("n"))
    if input_n is not None:
        return str(int(input_n))
    emb = _as_dict(inputs.get("embeddings"))
    shape = _as_list(emb.get("shape"))
    shape_n = _to_finite_float(shape[0]) if shape else None
    if shape_n is not None:
        return str(int(shape_n))
    return "n/a"


def _render_footer(record: dict[str, Any]) -> str:
    inputs = _as_dict(record.get("inputs"))
    config = _as_dict(record.get("config"))
    env = _as_dict(record.get("environment"))
    runtime = _as_dict(record.get("runtime"))
    audit = _as_dict(record.get("audit"))
    audit_cfg = _as_dict(audit.get("config"))

    seed = config.get("seed") if config.get("seed") is not None else audit_cfg.get("seed")
    perms = (
        config.get("n_permutations")
        if config.get("n_permutations") is not None
        else audit_cfg.get("n_permutations")
    )
    alpha = config.get("alpha") if config.get("alpha") is not None else audit_cfg.get("alpha")

    dojo_ver = env.get("dojo_audit") or record.get("dojo_version") or "n/a"
    sk_ver = env.get("shortkit_ml") or "n/a"
    py_ver = env.get("python") or "n/a"
    seconds = _to_finite_float(runtime.get("seconds"))
    sec_str = f"{seconds:.2f} s" if seconds is not None else "n/a"
    peak_mb = _to_finite_float(runtime.get("peak_memory_mb"))
    mem_str = f"{peak_mb:.1f} MB" if peak_mb is not None else "n/a"

    hashes = _extract_file_hashes(inputs)
    if hashes:
        hash_rows = "".join(
            f"<dt>{_esc(name)}</dt>"
            f'<dd class="mono" title="{_esc(digest)}">'
            f"{_esc(digest[:12])}..."
            f"{f' ({_esc(Path(src).name)})' if src else ''}"
            "</dd>"
            for name, src, digest in hashes
        )
    elif inputs.get("synthetic"):
        hash_rows = "<dt>source</dt><dd>Synthetic data (deterministic seed)</dd>"
    else:
        hash_rows = "<dt>source</dt><dd>n/a</dd>"

    command = str(record.get("command") or "").strip()
    rerun_cmd = _extract_rerun_command(record)
    cmd_row = (
        '<div class="rerun-bar__row">'
        '<span class="rerun-bar__label">Run</span>'
        f"<span>{_esc(command)}</span>"
        "</div>"
        if command
        else ""
    )

    return (
        '<footer class="footer" aria-label="Provenance and reproducibility">'
        '<p class="eyebrow">05 / Provenance and Reproducibility</p>'
        '<div class="footer__grid">'
        "<div>"
        '<p class="meta-block__title">Cohort and Configuration</p>'
        '<dl class="meta-dl">'
        f"<dt>Samples</dt><dd class=\"mono\">{_esc(_format_sample_size(record))}</dd>"
        f"<dt>Groups</dt><dd>{_esc(_format_group_counts(record))}</dd>"
        f'<dt>Seed</dt><dd class="mono">{_esc("n/a" if seed is None else seed)}</dd>'
        f'<dt>Permutations</dt><dd class="mono">{_esc("n/a" if perms is None else perms)}</dd>'
        f'<dt>Alpha</dt><dd class="mono">{_esc("n/a" if alpha is None else alpha)}</dd>'
        "</dl>"
        "</div>"
        "<div>"
        '<p class="meta-block__title">Environment and Runtime</p>'
        '<dl class="meta-dl">'
        f'<dt>Dojo</dt><dd class="mono">{_esc(dojo_ver)}</dd>'
        f'<dt>ShortKit-ML</dt><dd class="mono">{_esc(sk_ver)}</dd>'
        f'<dt>Python</dt><dd class="mono">{_esc(py_ver)}</dd>'
        f'<dt>Duration</dt><dd class="mono">{_esc(sec_str)}</dd>'
        f'<dt>Peak memory</dt><dd class="mono">{_esc(mem_str)}</dd>'
        "</dl>"
        "</div>"
        "<div>"
        '<p class="meta-block__title">Input SHA-256 Fingerprints</p>'
        f'<dl class="meta-dl">{hash_rows}</dl>'
        "</div>"
        "</div>"
        '<div class="rerun-bar">'
        f"{cmd_row}"
        '<div class="rerun-bar__row">'
        '<span class="rerun-bar__label">Verify</span>'
        f"<span>{_esc(rerun_cmd)}</span>"
        "</div>"
        "</div>"
        "</footer>"
    )


def render_html(record: dict[str, Any], path: str | Path) -> Path:
    """Render a self-contained printable HTML audit report from a schema 0.1 record."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    task, attribute = _extract_task_and_attribute(record)
    is_synthetic, synthetic_detail = _extract_synthetic_info(record)

    title = f"DOJO Audit Report - {task} / {attribute}"
    document = (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>{REPORT_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="page">\n'
        f"{_render_header(record, task, attribute, is_synthetic, synthetic_detail)}\n"
        f"{_render_verdict(record)}\n"
        f"{_render_audit_section(record, attribute, task)}\n"
        '<div class="two-col">\n'
        f"{_render_selftest_card(record.get('selftest'))}\n"
        f"{_render_preflight_card(record.get('preflight'))}\n"
        "</div>\n"
        f"{_render_limitations(record.get('limitations'))}\n"
        f"{_render_footer(record)}\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )

    target.write_text(document, encoding="utf-8")
    return target

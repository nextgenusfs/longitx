"""Shared helpers for compact, self-contained HTML report payloads.

Both ``report.html`` and ``cluster_report.html`` embed one JSON document. To keep
all-gene reports (up to ~10,000 genes) shareable as a single file, the JSON is
gzip-compressed + base64-encoded by default and decoded in the browser with the
native ``DecompressionStream`` API (no external assets, works offline from ``file://``).
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from typing import Any, Callable

import numpy as np

#: ``"auto"`` embeds every gene up to this many genes (larger genomes keep the top-ranked ones).
AUTO_GENE_LIMIT = 10_000

#: Maximum timepoints embedded per spline curve in HTML reports (keeps 10k-gene payloads compact).
CURVE_MAX_POINTS = 25


def subsample_indices(n: int, max_pts: int = CURVE_MAX_POINTS) -> np.ndarray:
    """Return sorted indices of length <= ``max_pts`` preserving exact endpoints ``0`` and ``n-1``."""
    n = int(n)
    max_pts = max(2, int(max_pts))
    if n <= max_pts:
        return np.arange(n, dtype=int)
    return np.unique(np.round(np.linspace(0, n - 1, max_pts)).astype(int))


def nan_to_none_3(arr: np.ndarray) -> Any:
    """Round to 3 decimals and convert non-finite entries to ``None`` (nested lists)."""
    a = np.asarray(arr, dtype=np.float64)
    out = np.round(a, 3).astype(object)
    out[~np.isfinite(a)] = None
    return out.tolist()


def resolve_gene_budget(value: int | str | None, n_total: int) -> int:
    """Resolve ``"auto"`` / ``"all"`` / ``0`` / positive int into a number of genes to embed."""
    n_total = max(1, int(n_total))
    if value is None:
        return min(n_total, AUTO_GENE_LIMIT)
    if isinstance(value, str):
        key = value.strip().lower()
        if key == "auto":
            return min(n_total, AUTO_GENE_LIMIT)
        if key == "all":
            return n_total
        value = int(key)
    v = int(value)
    if v <= 0:
        return n_total
    return min(v, n_total)


def parse_gene_limit(raw: str | int | None) -> int | str:
    """Argparse/TOML helper: return ``"auto"``, ``"all"``, or an int (``0`` means all)."""
    if raw is None:
        return "auto"
    if isinstance(raw, int):
        return raw
    s = str(raw).strip().lower()
    if s in ("auto", "all"):
        return s
    return int(s)


def encode_payload_script(script_id: str, payload: dict[str, Any], *, compress: bool = True) -> str:
    """Return a ``<script>`` element embedding ``payload`` (gzip+base64 by default)."""
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    if not compress:
        safe = raw.replace("</", "<\\/")
        return f'<script id="{script_id}" type="application/json">{safe}</script>'
    blob = gzip.compress(raw.encode("utf-8"), compresslevel=9, mtime=0)
    b64 = base64.b64encode(blob).decode("ascii")
    return (
        f'<script id="{script_id}" type="application/octet-stream" '
        f'data-encoding="gzip+base64">{b64}</script>'
    )


def decode_report_payload(
    html_text: str,
    script_id: str = "ltx-data",
    *,
    parse_constant: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Decode the JSON payload embedded in a longitx HTML report (compressed or plain)."""
    pat = re.compile(
        rf'<script id="{re.escape(script_id)}"([^>]*)>(.*?)</script>',
        re.S,
    )
    m = pat.search(html_text)
    if m is None:
        raise ValueError(f"No <script id='{script_id}'> payload found in HTML")
    attrs, body = m.group(1), m.group(2)
    kwargs: dict[str, Any] = {}
    if parse_constant is not None:
        kwargs["parse_constant"] = parse_constant
    if "gzip+base64" in attrs:
        raw = gzip.decompress(base64.b64decode(body.strip())).decode("utf-8")
        return json.loads(raw, **kwargs)
    return json.loads(body.replace("<\\/", "</"), **kwargs)


#: Browser-side loader (shared by both reports).
LOADER_JS = r"""
async function ltxLoadData(id) {
  const el = document.getElementById(id);
  const enc = el.getAttribute("data-encoding");
  if (!enc) return JSON.parse(el.textContent);
  if (typeof DecompressionStream === "undefined") {
    throw new Error("This report stores its data gzip-compressed and needs a current browser (Chrome/Edge 80+, Safari 16.4+, Firefox 113+).");
  }
  const bin = atob(el.textContent.trim());
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}
function ltxShowLoadError(err) {
  const d = document.createElement("div");
  d.style.cssText = "background:#fee2e2;border-left:4px solid #dc2626;padding:0.8rem 1rem;margin:1rem 0;border-radius:6px";
  d.textContent = "longitx report failed to load its data: " + (err && err.message ? err.message : err);
  document.body.insertBefore(d, document.body.firstChild);
}
"""

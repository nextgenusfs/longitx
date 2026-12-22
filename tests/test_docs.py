"""Offline validation for MkDocs Material docs, nav entries, relative links, and assets."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MKDOCS = ROOT / "mkdocs.yml"
WORKFLOW = ROOT / ".github" / "workflows" / "docs.yml"


def _extract_nav_md_files(yml_text: str) -> list[str]:
    files: list[str] = []
    in_nav = False
    for line in yml_text.splitlines():
        if line.startswith("nav:"):
            in_nav = True
            continue
        if in_nav:
            if line and not line.startswith(" ") and not line.startswith("-"):
                break
            m = re.search(r":\s+([A-Za-z0-9_./-]+\.md)\s*$", line)
            if m:
                files.append(m.group(1))
    return files


def test_mkdocs_config_and_workflow_exist():
    assert MKDOCS.exists()
    assert WORKFLOW.exists()
    yml = MKDOCS.read_text(encoding="utf-8")
    nav_files = _extract_nav_md_files(yml)
    assert len(nav_files) >= 10
    for rel in nav_files:
        target = DOCS / rel
        assert target.exists(), f"Missing nav doc page: {target}"


def test_docs_relative_links_and_assets_resolve():
    # Match [text](target) and ![alt](target), ignoring external URLs and anchors
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    fence_re = re.compile(r"```.*?```", re.S)
    missing: list[str] = []

    for md_path in sorted(DOCS.rglob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        text = fence_re.sub("", raw)
        for m in link_re.finditer(text):
            target = m.group(1).strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (md_path.parent / path_part).resolve()
            if not resolved.exists():
                missing.append(f"{md_path.relative_to(ROOT)} -> {target}")

    assert not missing, f"Broken relative docs links/assets: {missing}"


def test_gse41834_assets_present_and_nonempty():
    expected = ["dynamics_map.png", "gene_YLR079W.png", "gene_YDR508C.png", "qc_variance.png"]
    for fname in expected:
        p = DOCS / "assets" / "gse41834" / fname
        assert p.exists(), f"Missing docs asset: {p}"
        assert p.stat().st_size > 5000, f"Docs asset unexpectedly small: {p}"


def test_gse189556_assets_present_and_nonempty():
    expected = [
        "dynamics_map.png",
        "gene_liaH.png",
        "gene_dltB.png",
        "gene_xkdF.png",
        "qc_variance.png",
        "cluster_profiles.png",
        "geo_vs_kallisto_comparison.png",
    ]
    for fname in expected:
        p = DOCS / "assets" / "gse189556" / fname
        assert p.exists(), f"Missing docs asset: {p}"
        assert p.stat().st_size > 5000, f"Docs asset unexpectedly small: {p}"


def test_generic_docs_avoid_domain_hardcoding():
    generic_pages = [
        DOCS / "index.md",
        DOCS / "getting-started" / "input-formatting.md",
        DOCS / "tutorials" / "covariates-and-dual-contrast.md",
        DOCS / "reference" / "cli.md",
    ]
    forbidden = ("cell_density", "od600", "glucose_conc", "ethanol_conc")
    for p in generic_pages:
        txt = p.read_text(encoding="utf-8").lower()
        for bad in forbidden:
            assert bad not in txt, f"Domain-specific term '{bad}' found in generic doc {p}"

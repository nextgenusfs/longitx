"""Self-contained interactive HTML explorer for longitudinal expression-pattern clusters."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..schema import linear_unit_label, to_linear_values
from ..tl.cluster import ClusterResult
from ._payload import (
    LOADER_JS,
    encode_payload_script,
    nan_to_none_3,
    resolve_gene_budget,
    subsample_indices,
)

_RESERVED_ASSIGN_COLS = frozenset(
    {
        "gene",
        "symbol",
        "biotype",
        "cluster_id",
        "cluster_label",
        "rank_in_cluster",
        "corr_to_centroid",
        "dynamic_range_log2",
        "fold_change",
        "peak_time",
        "trough_time",
        "peak_expr_log2",
        "min_expr_log2",
        "mean_expr_log2",
        "peak_tpm",
        "min_tpm",
        "mean_tpm",
        "tpm_amplitude",
        "t_half_max",
        "mean_se",
        "temporal_cv",
        "cross_group_range_log2",
        "replicate_cv",
        "stability_score",
        "constitutive_tier",
        "ltx_qval",
        "ltx_regime",
    }
)


def _safe_scale(val: float) -> float | None:
    v = float(val)
    if not np.isfinite(v) or v <= 0.0:
        return None
    return round(v, 6) if v >= 1e-3 else float(f"{v:.6g}")


def _r4(val: float) -> float | None:
    v = float(val)
    return round(v, 4) if np.isfinite(v) else None


def _r4_list(arr: np.ndarray) -> list[float | None]:
    return [_r4(float(v)) for v in arr]


def _build_cluster_payload(
    cl: ClusterResult,
    *,
    max_genes_per_cluster: int | str | None = "auto",
) -> dict[str, Any]:
    assign = cl.assignments
    summary = cl.summary
    t_grid = np.asarray(cl.time_grid, dtype=np.float64)
    transform_mode = str(cl.transform)
    prior = float(cl.prior)
    has_tpm_scale = cl.tpm_scale is not None
    lin_label = linear_unit_label(
        {"expression_unit": cl.expression_unit},
        has_tpm_scale=has_tpm_scale,
    )

    def _to_linear(mat: np.ndarray) -> np.ndarray:
        if cl.mode != "diff":
            return to_linear_values(
                mat, transform=transform_mode, prior=prior, tpm_scale=cl.tpm_scale
            )
        return mat

    has_symbol = "symbol" in assign.columns
    has_biotype = "biotype" in assign.columns
    priority = [
        "alias", "aliases", "Alias", "product", "description", "ec_number",
        "cazy", "pfam", "interpro", "merops", "busco", "cog", "eggnog", "go_terms", "note",
    ]
    extra_ann_cols: list[str] = []
    seen_c: set[str] = set()
    for c in priority + [str(x) for x in assign.columns]:
        if c in assign.columns and c not in _RESERVED_ASSIGN_COLS and c not in seen_c and not c.startswith("ltx_"):
            seen_c.add(c)
            extra_ann_cols.append(c)
    table_ann_cols = extra_ann_cols[:2]

    raw_all_full = np.asarray(cl.curves_raw, dtype=np.float64)
    z_all_full = np.asarray(cl.curves_z, dtype=np.float64)
    se_all_full = np.asarray(cl.curves_se, dtype=np.float64) if cl.curves_se is not None else None
    t_sub_idx = subsample_indices(len(t_grid))
    t_grid_sub = t_grid[t_sub_idx]
    raw_all = raw_all_full[:, t_sub_idx] if raw_all_full.size else raw_all_full
    z_all = z_all_full[:, t_sub_idx] if z_all_full.size else z_all_full
    se_all = se_all_full[:, t_sub_idx] if (se_all_full is not None and se_all_full.size) else None
    lin_all = _to_linear(raw_all) if raw_all.size else raw_all
    z_json = nan_to_none_3(z_all) if z_all.size else []
    raw_json = nan_to_none_3(raw_all) if raw_all.size else []
    se_json = nan_to_none_3(se_all) if se_all is not None else None

    def _fcol(name: str) -> list[float | None]:
        if name not in assign.columns:
            return [np.nan] * len(assign)
        arr = assign[name].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(arr), np.round(arr, 4), np.nan).tolist()

    gene_col = assign["gene"].astype(str).tolist()
    sym_col_vals = ["" if pd.isna(v) else str(v) for v in assign["symbol"].tolist()] if has_symbol else []
    bio_col_vals = ["" if pd.isna(v) else str(v) for v in assign["biotype"].tolist()] if has_biotype else []
    extra_col_vals = {
        ac: ["" if pd.isna(v) else str(v) for v in assign[ac].tolist()]
        for ac in extra_ann_cols
    }
    rank_col = assign["rank_in_cluster"].to_numpy(dtype=np.int64).tolist()
    corr_col = _fcol("corr_to_centroid")
    dyn_col = _fcol("dynamic_range_log2")
    fc_col = _fcol("fold_change")
    pt_col = _fcol("peak_time")
    tt_col = _fcol("trough_time")
    thm_col = _fcol("t_half_max")
    pk_tpm_col = _fcol("peak_tpm")
    mn_tpm_col = _fcol("min_tpm")
    mean_tpm_col = _fcol("mean_tpm")
    amp_tpm_col = _fcol("tpm_amplitude")
    mse_col = _fcol("mean_se")
    tcv_col = _fcol("temporal_cv")
    xgr_col = _fcol("cross_group_range_log2")
    rcv_col = _fcol("replicate_cv")
    stab_col = _fcol("stability_score")
    tier_col = (
        ["" if pd.isna(v) else str(v) for v in assign["constitutive_tier"].tolist()]
        if "constitutive_tier" in assign.columns
        else [""] * len(assign)
    )
    sc_all = np.asarray(cl.tpm_scale, dtype=np.float64) if cl.tpm_scale is not None else None

    def _opt_f(v: float | None) -> float | None:
        return None if (v is None or v != v) else v

    clusters_out: list[dict[str, Any]] = []
    genes_out: list[dict[str, Any]] = []
    total_genes_all = len(assign)
    if max_genes_per_cluster is None or isinstance(max_genes_per_cluster, str):
        budget_all = resolve_gene_budget(max_genes_per_cluster, total_genes_all)
        frac = min(1.0, budget_all / max(total_genes_all, 1))

        def _limit_for(n_c: int) -> int:
            return n_c if frac >= 1.0 else max(1, int(round(n_c * frac)))
    else:
        cap = int(max_genes_per_cluster)

        def _limit_for(n_c: int) -> int:
            return n_c if cap <= 0 else cap

    cluster_id_arr = assign["cluster_id"].astype(str).to_numpy()
    for _, srow in summary.iterrows():
        cid = str(srow["cluster_id"])
        clbl = str(srow["cluster_label"])
        idxs = np.flatnonzero(cluster_id_arr == cid)

        def _stats_curves(mat: np.ndarray) -> dict[str, list[float | None]]:
            if len(mat) == 0:
                return {"med": [], "q25": [], "q75": []}
            return {
                "med": _r4_list(np.nanmedian(mat, axis=0)),
                "q25": _r4_list(np.nanpercentile(mat, 25, axis=0)),
                "q75": _r4_list(np.nanpercentile(mat, 75, axis=0)),
            }

        clusters_out.append(
            {
                "cluster_id": cid,
                "cluster_label": clbl,
                "n_genes": int(srow["n_genes"]),
                "peak_time": _r4(float(srow["peak_time"])),
                "trough_time": _r4(float(srow["trough_time"])),
                "median_dynamic_range_log2": _r4(float(srow["median_dynamic_range_log2"])),
                "median_fold_change": _r4(float(srow["median_fold_change"])),
                "median_peak_tpm": _r4(float(srow["median_peak_tpm"])),
                "max_peak_tpm": _r4(float(srow["max_peak_tpm"])),
                "top_genes": str(srow["top_genes"]),
                "curves": {
                    "zscore": _stats_curves(z_all[idxs]),
                    "log2": _stats_curves(raw_all[idxs]),
                    "linear": _stats_curves(lin_all[idxs]),
                },
            }
        )

        for pos in idxs[: _limit_for(len(idxs))].tolist():
            ann_dict = {
                ac: val
                for ac in extra_ann_cols
                if (val := extra_col_vals[ac][pos]) != ""
            }
            g_obj: dict[str, Any] = {
                "gene": gene_col[pos],
                "symbol": sym_col_vals[pos] if has_symbol else "",
                "biotype": bio_col_vals[pos] if has_biotype else "",
                "ann": ann_dict,
                "cluster_id": cid,
                "cluster_label": clbl,
                "rank": rank_col[pos],
                "corr": _opt_f(corr_col[pos]),
                "dyn_range": _opt_f(dyn_col[pos]),
                "fc": _opt_f(fc_col[pos]),
                "peak_time": _opt_f(pt_col[pos]),
                "trough_time": _opt_f(tt_col[pos]),
                "t_half_max": _opt_f(thm_col[pos]),
                "peak_tpm": _opt_f(pk_tpm_col[pos]),
                "min_tpm": _opt_f(mn_tpm_col[pos]),
                "mean_tpm": _opt_f(mean_tpm_col[pos]),
                "tpm_amp": _opt_f(amp_tpm_col[pos]),
                "mean_se": _opt_f(mse_col[pos]),
                "temporal_cv": _opt_f(tcv_col[pos]),
                "cross_group_range": _opt_f(xgr_col[pos]),
                "replicate_cv": _opt_f(rcv_col[pos]),
                "stability_score": _opt_f(stab_col[pos]),
                "constitutive_tier": tier_col[pos],
                "zscore": z_json[pos] if z_json else [],
                "log2": raw_json[pos] if raw_json else [],
            }
            if se_json is not None:
                g_obj["se"] = se_json[pos]
            if sc_all is not None:
                sc_clean = _safe_scale(float(sc_all[pos]))
                if sc_clean is not None:
                    g_obj["tpm_scale"] = sc_clean
            genes_out.append(g_obj)

    # Unified metadata for interactive Show/Hide annotation columns picker
    ann_cols_meta: list[dict[str, Any]] = []
    if has_symbol:
        sym_cnt = sum(1 for g in genes_out if g["symbol"])
        ann_cols_meta.append(
            {
                "key": "symbol",
                "label": "Symbol",
                "source": "top",
                "count": int(sym_cnt),
                "default_visible": True,
            }
        )
    if has_biotype:
        bio_cnt = sum(1 for g in genes_out if g["biotype"])
        ann_cols_meta.append(
            {
                "key": "biotype",
                "label": "Biotype",
                "source": "top",
                "count": int(bio_cnt),
                "default_visible": False,
            }
        )
    default_extra_used = 0
    for ac in extra_ann_cols:
        cnt = sum(1 for g in genes_out if g["ann"].get(ac))
        is_def = False
        if cnt > 0 and default_extra_used < 2:
            is_def = True
            default_extra_used += 1
        ann_cols_meta.append(
            {
                "key": ac,
                "label": ac,
                "source": "ann",
                "count": int(cnt),
                "default_visible": is_def,
            }
        )

    return {
        "meta": {
            "mode": str(cl.mode),
            "group": str(cl.group or ""),
            "rank_by": str(cl.rank_by),
            "transform": transform_mode,
            "prior": prior,
            "linear_unit": lin_label,
            "expression_unit": str(cl.expression_unit),
            "has_true_tpm": bool(cl.has_true_tpm),
            "total_genes": int(len(assign)),
            "embedded_genes": int(len(genes_out)),
            "max_per_cluster": int(max((_limit_for(int(n)) for n in summary["n_genes"]), default=0)),
            "has_symbol": has_symbol,
            "has_biotype": has_biotype,
            "extra_ann_cols": extra_ann_cols,
            "table_ann_cols": table_ann_cols,
            "ann_cols": ann_cols_meta,
        },
        "time_grid": _r4_list(t_grid_sub),
        "clusters": clusters_out,
        "genes": genes_out,
    }


_CLUSTER_JS = r"""
(async function() {
  let DATA;
  try { DATA = await ltxLoadData("ltx-cl-data"); } catch (err) { ltxShowLoadError(err); return; }
  const PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"];

  let activeCluster = "";
  let activeGene = DATA.genes.length ? DATA.genes[0].gene : null;
  let sortKey = "rank";
  let sortAsc = true;
  let pinnedGenes = [];
  const TABLE_STEP = 200;
  let tableLimit = TABLE_STEP;
  let lastRows = [];

  const cardsEl = document.getElementById("ltx-cl-cards");
  const inpSearch = document.getElementById("ltx-cl-search");
  const inpMinTpm = document.getElementById("ltx-cl-mintpm");
  const inpMaxBasal = document.getElementById("ltx-cl-maxbasal");
  const inpMinFc = document.getElementById("ltx-cl-minfc");
  const inpMinCorr = document.getElementById("ltx-cl-mincorr");
  const selScale = document.getElementById("ltx-cl-scale");
  const chkAutoZoom = document.getElementById("ltx-cl-autozoom");
  const chkSE = document.getElementById("ltx-cl-se");
  const colPickerWrap = document.getElementById("ltx-cl-col-picker");
  const btnCols = document.getElementById("ltx-cl-cols-btn");
  const menuCols = document.getElementById("ltx-cl-cols-menu");
  const btnClear = document.getElementById("ltx-cl-clear");
  const btnDownload = document.getElementById("ltx-cl-download");
  const countEl = document.getElementById("ltx-cl-count");
  const shortlistBar = document.getElementById("ltx-cl-shortlist-bar");
  const shortlistChips = document.getElementById("ltx-cl-shortlist-chips");
  const chkOverlayPinned = document.getElementById("ltx-cl-overlay-pinned");
  const btnShortCsv = document.getElementById("ltx-cl-shortlist-csv");
  const btnShortClear = document.getElementById("ltx-cl-shortlist-clear");
  const btnOvSvg = document.getElementById("ltx-cl-ov-svg");
  const btnOvPng = document.getElementById("ltx-cl-ov-png");
  const btnGeneSvg = document.getElementById("ltx-cl-save-svg");
  const btnGenePng = document.getElementById("ltx-cl-save-png");
  const svgOverlay = document.getElementById("ltx-cl-overlay-svg");
  const overlayTitle = document.getElementById("ltx-cl-overlay-title");
  const svgGene = document.getElementById("ltx-cl-gene-svg");
  const geneBanner = document.getElementById("ltx-cl-gene-banner");
  const geneLegend = document.getElementById("ltx-cl-gene-legend");
  const geneCallout = document.getElementById("ltx-cl-gene-callout");
  const thead = document.getElementById("ltx-cl-thead");
  const tbody = document.getElementById("ltx-cl-tbody");

  const annColsMeta = DATA.meta.ann_cols || [];
  const defaultAnnKeys = annColsMeta.filter(c => c.default_visible).map(c => c.key);
  const visibleAnnCols = new Set(defaultAnnKeys);
  const isDiffMode = DATA.meta.mode === "diff";
  const isLog2 = DATA.meta.transform === "log2";
  const priorVal = (DATA.meta.prior !== undefined && DATA.meta.prior !== null) ? DATA.meta.prior : 1.0;
  const linUnit = DATA.meta.linear_unit || "Normalized TPM";
  const linShort = linUnit.includes("TPM") ? "TPM" : "abund";

  const clusterById = {};
  const colorById = {};
  DATA.clusters.forEach((c, idx) => {
    clusterById[c.cluster_id] = c;
    colorById[c.cluster_id] = c.cluster_id === "C0" ? "#6b7280" : PALETTE[idx % PALETTE.length];
  });

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function fmt(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "NaN";
    const av = Math.abs(v);
    if (av >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (av >= 1e3) return (v / 1e3).toFixed(1) + "k";
    if (av >= 10) return Number(v).toFixed(1);
    if (av > 0 && av < 0.01) return Number(v).toExponential(2);
    return Number(v).toFixed(2);
  }
  function svgEl(tag, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    return el;
  }

  function exportSvgAsSvg(svgElNode, filename) {
    if (!svgElNode) return;
    const clone = svgElNode.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const xml = new XMLSerializer().serializeToString(clone);
    const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function exportSvgAsPng(svgElNode, filename) {
    if (!svgElNode) return;
    const vb = (svgElNode.getAttribute("viewBox") || "0 0 500 250").split(/\s+/).map(Number);
    const w = vb[2] || 500, h = vb[3] || 250;
    const scale = 2;
    const clone = svgElNode.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(w * scale));
    clone.setAttribute("height", String(h * scale));
    const xml = new XMLSerializer().serializeToString(clone);
    const svgBlob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = function() {
      const canvas = document.createElement("canvas");
      canvas.width = w * scale; canvas.height = h * scale;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob(blob => {
        if (!blob) return;
        const pngUrl = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = pngUrl; a.download = filename;
        document.body.appendChild(a); a.click(); document.body.removeChild(a);
        URL.revokeObjectURL(pngUrl);
      }, "image/png");
    };
    img.src = url;
  }

  function togglePin(geneName) {
    const idx = pinnedGenes.indexOf(geneName);
    if (idx >= 0) pinnedGenes.splice(idx, 1);
    else if (pinnedGenes.length < 25) pinnedGenes.push(geneName);
    renderShortlist();
    renderPanels(lastRows);
    renderTable(lastRows);
  }

  function renderShortlist() {
    if (!shortlistBar || !shortlistChips) return;
    if (!pinnedGenes.length) {
      shortlistBar.style.display = "none";
      return;
    }
    shortlistBar.style.display = "flex";
    const gMap = {};
    DATA.genes.forEach(g => { gMap[g.gene] = g; });
    shortlistChips.innerHTML = pinnedGenes.map(gn => {
      const gg = gMap[gn];
      const lbl = gg && gg.symbol ? gg.symbol : gn;
      return `<button type="button" class="ltx-pin-chip" data-unpin="${esc(gn)}" title="Click to remove">${esc(lbl)} ×</button>`;
    }).join("");
    Array.from(shortlistChips.querySelectorAll("[data-unpin]")).forEach(b => {
      b.addEventListener("click", () => togglePin(b.getAttribute("data-unpin")));
    });
  }

  function getGeneCurve(g, scale) {
    if (scale === "zscore") return g.zscore || g.z || [];
    if (scale === "log2") return g.log2 || [];
    if (scale === "linear") {
      if (!isDiffMode) {
        const sc = g.tpm_scale || 1.0;
        if (isLog2) {
          return (g.log2 || []).map(v => (v === null || v === undefined || Number.isNaN(v)) ? null : Math.max(0.0, Math.pow(2.0, Math.min(v, 50.0)) - priorVal) * sc);
        }
        return (g.log2 || []).map(v => (v === null || v === undefined || Number.isNaN(v)) ? null : Math.max(0.0, v) * sc);
      }
      return g.log2 || [];
    }
    return g.log2 || [];
  }

  function computeYDomain(vals, scale, isConstit, isDiff, autoZoom) {
    const lo0 = Math.min(...vals);
    const hi0 = Math.max(...vals);
    const span0 = hi0 - lo0;
    if (autoZoom) {
      const pad = Math.max(span0 * 0.12, scale === "linear" ? 0.5 : 0.15);
      return [scale === "linear" && !isDiff ? Math.max(0, lo0 - pad * 0.25) : (lo0 - pad), hi0 + pad];
    }
    if (scale === "zscore") {
      if (isConstit) {
        return [Math.min(-2.5, lo0 - 0.15), Math.max(2.5, hi0 + 0.15)];
      }
      const pad = Math.max(span0 * 0.1, 0.2);
      return [lo0 - pad, hi0 + pad];
    }
    if (isDiff) {
      const lo = Math.min(0, lo0);
      const hi = Math.max(0, hi0);
      const pad = Math.max((hi - lo) * 0.14, 0.15);
      let yLo = lo - pad;
      let yHi = hi + pad;
      if (yHi - yLo < 1.0) {
        const mid = 0.5 * (lo + hi);
        yLo = Math.min(0, mid - 0.5);
        yHi = Math.max(0, mid + 0.5);
        if (yHi - yLo < 1.0) {
          yHi = yLo + 1.0;
        }
      }
      return [yLo, yHi];
    }
    if (scale === "linear") {
      return [0, Math.max(hi0 * 1.12, 1.0)];
    }
    // log2: enforce a minimum 2.0-unit (4x) visual span so flat curves look flat
    const pad = Math.max(span0 * 0.12, 0.2);
    let yLo = lo0 - pad;
    let yHi = hi0 + pad;
    if (yHi - yLo < 2.0) {
      const mid = 0.5 * (lo0 + hi0);
      yLo = mid - 1.0;
      yHi = mid + 1.0;
      if (lo0 >= 0 && yLo < 0) {
        yLo = 0;
        yHi = Math.max(hi0 + 0.2, 2.0);
      }
    }
    return [yLo, yHi];
  }

  function renderColPicker() {
    if (!colPickerWrap || !btnCols || !menuCols) return;
    if (!annColsMeta.length) {
      colPickerWrap.style.display = "none";
      return;
    }
    colPickerWrap.style.display = "inline-block";
    btnCols.textContent = `Annotations (${visibleAnnCols.size}/${annColsMeta.length}) ▾`;
    const itemsHtml = annColsMeta.map(c => {
      const checked = visibleAnnCols.has(c.key) ? " checked" : "";
      return `<label class="ltx-col-opt"><input type="checkbox" data-ann-key="${esc(c.key)}"${checked} /> <span>${esc(c.label)}</span> <span class="ltx-col-cnt">(${c.count})</span></label>`;
    }).join("");
    menuCols.innerHTML = `<div class="ltx-col-actions">` +
      `<button type="button" class="ltx-btn-xs" data-col-act="all">All</button>` +
      `<button type="button" class="ltx-btn-xs" data-col-act="none">None</button>` +
      `<button type="button" class="ltx-btn-xs" data-col-act="default">Default</button></div>` +
      `<div class="ltx-col-list">${itemsHtml}</div>`;
    Array.from(menuCols.querySelectorAll("input[data-ann-key]")).forEach(chk => {
      chk.addEventListener("change", () => {
        const k = chk.getAttribute("data-ann-key");
        if (chk.checked) visibleAnnCols.add(k);
        else visibleAnnCols.delete(k);
        btnCols.textContent = `Annotations (${visibleAnnCols.size}/${annColsMeta.length}) ▾`;
        renderTable(lastRows);
      });
    });
    Array.from(menuCols.querySelectorAll("button[data-col-act]")).forEach(btn => {
      btn.addEventListener("click", () => {
        const act = btn.getAttribute("data-col-act");
        visibleAnnCols.clear();
        if (act === "all") annColsMeta.forEach(c => visibleAnnCols.add(c.key));
        else if (act === "default") defaultAnnKeys.forEach(k => visibleAnnCols.add(k));
        renderColPicker();
        renderTable(lastRows);
      });
    });
  }

  function makeSparkline(vals, color, isConstit) {
    const W = 120, H = 34, P = 3;
    const valid = vals.filter(v => v !== null && !Number.isNaN(v));
    if (!valid.length) return "";
    let lo = Math.min(...valid), hi = Math.max(...valid);
    if (isConstit) {
      lo = Math.min(-2.0, lo);
      hi = Math.max(2.0, hi);
    }
    const span = Math.max(hi - lo, 1e-6);
    const pts = vals.map((v, i) => {
      if (v === null) return null;
      const x = P + (i / Math.max(vals.length - 1, 1)) * (W - 2 * P);
      const y = H - P - ((v - lo) / span) * (H - 2 * P);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).filter(Boolean);
    return `<svg viewBox="0 0 ${W} ${H}" class="spark"><polyline fill="none" stroke="${color}" stroke-width="2" points="${pts.join(" ")}"/></svg>`;
  }

  function renderCards() {
    cardsEl.innerHTML = DATA.clusters.map(c => {
      const col = colorById[c.cluster_id];
      const spark = makeSparkline(c.curves.zscore.med || [], col, c.cluster_id === "C0");
      const pk = c.peak_time !== null ? (Math.abs(c.peak_time - Math.round(c.peak_time)) < 0.05 ? c.peak_time.toFixed(0) : c.peak_time.toFixed(1)) : "—";
      const metaStat = isDiffMode
        ? `med Δ ${fmt(c.median_dynamic_range_log2)} log2`
        : `med FC ${fmt(c.median_fold_change)}×`;
      return `<button type="button" class="ltx-ccard${activeCluster === c.cluster_id ? " active" : ""}" data-cid="${esc(c.cluster_id)}" style="border-top-color:${col}">` +
        `<div class="cc-head"><span class="cc-lbl">${esc(c.cluster_label)}</span><span class="cc-n">n=${c.n_genes}</span></div>` +
        `${spark}` +
        `<div class="cc-meta">peak≈${pk} · ${metaStat}</div>` +
        `<div class="cc-top">Top: ${esc(c.top_genes)}</div></button>`;
    }).join("");
    Array.from(cardsEl.querySelectorAll("[data-cid]")).forEach(btn => {
      btn.addEventListener("click", () => {
        const cid = btn.getAttribute("data-cid");
        activeCluster = (activeCluster === cid) ? "" : cid;
        tableLimit = TABLE_STEP;
        const rows = filteredRows();
        if (rows.length) activeGene = rows[0].gene;
        renderAll();
      });
    });
    if (btnClear) btnClear.style.display = activeCluster ? "inline-block" : "none";
  }

  function filteredRows() {
    const q = inpSearch.value.trim().toLowerCase();
    const minTpm = parseFloat(inpMinTpm.value);
    const maxBasal = inpMaxBasal ? parseFloat(inpMaxBasal.value) : NaN;
    const minFc = parseFloat(inpMinFc.value);
    const minCorr = parseFloat(inpMinCorr.value);
    const rows = DATA.genes.filter(g => {
      if (activeCluster && g.cluster_id !== activeCluster) return false;
      if (q) {
        if (g._hay === undefined) {
          const extra = g.ann ? Object.values(g.ann).join(" ") : "";
          g._hay = `${g.gene} ${g.symbol} ${g.biotype} ${g.cluster_label} ${g.constitutive_tier || ""} ${extra}`.toLowerCase();
        }
        if (!g._hay.includes(q)) return false;
      }
      if (!Number.isNaN(minTpm) && (g.peak_tpm === null || g.peak_tpm < minTpm)) return false;
      if (!Number.isNaN(maxBasal) && (g.min_tpm === null || g.min_tpm > maxBasal)) return false;
      if (!Number.isNaN(minFc) && (g.fc === null || g.fc < minFc)) return false;
      if (!Number.isNaN(minCorr) && g.cluster_id !== "C0" && (g.corr === null || g.corr < minCorr)) return false;
      return true;
    });
    rows.sort((a, b) => {
      if (sortKey.startsWith("ann:")) {
        const ac = sortKey.slice(4);
        const cmp = String((a.ann && a.ann[ac]) || "").localeCompare(String((b.ann && b.ann[ac]) || ""));
        return sortAsc ? cmp : -cmp;
      }
      if (sortKey === "gene" || sortKey === "symbol" || sortKey === "biotype" || sortKey === "cluster_label") {
        const cmp = String(a[sortKey] || "").localeCompare(String(b[sortKey] || ""));
        return sortAsc ? cmp : -cmp;
      }
      const va = a[sortKey], vb = b[sortKey];
      const na = va === null || va === undefined || Number.isNaN(va);
      const nb = vb === null || vb === undefined || Number.isNaN(vb);
      if (na && nb) return 0; if (na) return 1; if (nb) return -1;
      return sortAsc ? (va - vb) : (vb - va);
    });
    return rows;
  }

  function renderPanels(rows) {
    const scale = selScale.value || "zscore";
    const autoZoom = chkAutoZoom ? chkAutoZoom.checked : false;
    const showSE = chkSE ? chkSE.checked : true;
    const g = rows.find(r => r.gene === activeGene) || rows[0] || DATA.genes[0];
    if (!g) {
      svgOverlay.innerHTML = "";
      svgGene.innerHTML = "";
      geneBanner.textContent = "No genes match current filters.";
      geneCallout.style.display = "none";
      return;
    }
    activeGene = g.gene;
    const cl = clusterById[g.cluster_id];
    const isConstit = g.cluster_id === "C0";
    const col = colorById[g.cluster_id] || "#1f77b4";
    const tGrid = DATA.time_grid;
    const xArr = (DATA.meta.mode === "joint") ? tGrid.map((_, i) => i) : tGrid;
    const xMin = Math.min(...xArr), xMax = Math.max(...xArr);

    // 1. Cluster overlay SVG
    overlayTitle.textContent = `${cl.cluster_label} (n=${cl.n_genes}) — highlighted: ${g.symbol || g.gene}`;
    const W = 500, H = 250, P = { l: 54, r: 16, t: 14, b: 32 };
    svgOverlay.innerHTML = "";
    svgOverlay.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const members = DATA.genes.filter(m => m.cluster_id === g.cluster_id).slice(0, 60);
    const band = cl.curves[scale] || cl.curves.zscore;
    const gOverlayVals = getGeneCurve(g, scale);
    const yAll = [];
    (band.q25 || []).forEach(v => { if (v !== null) yAll.push(v); });
    (band.q75 || []).forEach(v => { if (v !== null) yAll.push(v); });
    gOverlayVals.forEach(v => { if (v !== null) yAll.push(v); });
    if (yAll.length) {
      const [yMin, yMax] = computeYDomain(yAll, scale, isConstit, isDiffMode, autoZoom);
      const sx = x => P.l + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - P.l - P.r);
      const sy = y => H - P.b - ((y - yMin) / Math.max(yMax - yMin, 1e-6)) * (H - P.t - P.b);

      svgOverlay.appendChild(svgEl("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "#fafafa", stroke: "#e5e7eb" }));
      for (let i = 0; i <= 4; i++) {
        const yv = yMin + ((yMax - yMin) * i) / 4;
        svgOverlay.appendChild(svgEl("line", { x1: P.l, y1: sy(yv), x2: W - P.r, y2: sy(yv), stroke: "#e5e7eb" }));
        const ty = svgEl("text", { x: P.l - 6, y: sy(yv) + 3.5, "text-anchor": "end", "font-size": 9.5, fill: "#4b5563" });
        ty.textContent = fmt(yv); svgOverlay.appendChild(ty);
        const xv = xMin + ((xMax - xMin) * i) / 4;
        const tx = svgEl("text", { x: sx(xv), y: H - P.b + 14, "text-anchor": "middle", "font-size": 9.5, fill: "#4b5563" });
        tx.textContent = xv.toFixed(1); svgOverlay.appendChild(tx);
      }
      if ((scale === "zscore" || isDiffMode) && yMin <= 0 && yMax >= 0) {
        svgOverlay.appendChild(svgEl("line", { x1: P.l, y1: sy(0), x2: W - P.r, y2: sy(0), stroke: "#9ca3af", "stroke-dasharray": "3,3" }));
      }
      members.forEach(m => {
        const arr = getGeneCurve(m, scale);
        const d = arr.map((v, i) => v === null ? "" : `${i === 0 ? "M" : "L"}${sx(xArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).filter(Boolean).join(" ");
        if (d) svgOverlay.appendChild(svgEl("path", { d, fill: "none", stroke: col, "stroke-opacity": 0.14, "stroke-width": 1 }));
      });
      const up = [], lo = [];
      for (let i = 0; i < xArr.length; i++) {
        if (band.q25[i] !== null && band.q75[i] !== null) {
          up.push(`${sx(xArr[i]).toFixed(1)},${sy(band.q75[i]).toFixed(1)}`);
          lo.unshift(`${sx(xArr[i]).toFixed(1)},${sy(band.q25[i]).toFixed(1)}`);
        }
      }
      if (up.length) svgOverlay.appendChild(svgEl("polygon", { points: up.concat(lo).join(" "), fill: col, "fill-opacity": 0.22 }));
      const medD = (band.med || []).map((v, i) => v === null ? "" : `${i === 0 ? "M" : "L"}${sx(xArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).filter(Boolean).join(" ");
      if (medD) svgOverlay.appendChild(svgEl("path", { d: medD, fill: "none", stroke: col, "stroke-width": 2.2, "stroke-dasharray": "5,3" }));
      const gD = gOverlayVals.map((v, i) => v === null ? "" : `${i === 0 ? "M" : "L"}${sx(xArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).filter(Boolean).join(" ");
      if (gD) svgOverlay.appendChild(svgEl("path", { d: gD, fill: "none", stroke: "#111827", "stroke-width": 2.6 }));
      if (scale === "zscore" && isConstit) {
        const yov = svgEl("text", { x: 14, y: (P.t + H - P.b) / 2, "text-anchor": "middle", "font-size": 9.5, fill: "#4b5563", transform: `rotate(-90 14 ${(P.t + H - P.b) / 2})` });
        yov.textContent = "Centered log2";
        svgOverlay.appendChild(yov);
      }
    }

    // 2. Selected gene banner + collapsible overflow annotations
    const symTag = g.symbol && g.symbol !== g.gene ? ` <span class="gene-sym">(${esc(g.symbol)})</span>` : "";
    const bioTag = g.biotype ? ` <span class="badge badge-bio">${esc(g.biotype)}</span>` : "";
    const extraItems = (DATA.meta.extra_ann_cols || []).filter(ac => g.ann && g.ann[ac]).map(ac => [ac, String(g.ann[ac])]);
    const shortAnns = extraItems.filter(([, v]) => v.length <= 42).map(([k, v]) => ` <span class="badge badge-ann">${esc(k)}: ${esc(v)}</span>`).join("");
    const longList = extraItems.filter(([, v]) => v.length > 42).map(([k, v]) => `<div class="gene-ann-line"><strong>${esc(k)}:</strong> ${esc(v)}</div>`);
    let longAnns = longList.slice(0, 3).join("");
    if (longList.length > 3) {
      longAnns += `<details class="gene-ann-more"><summary>More annotations (${longList.length - 3})</summary>${longList.slice(3).join("")}</details>`;
    }
    const peakBadge = isDiffMode
      ? `<code>Δlog2=${fmt(g.dyn_range)}</code>`
      : `<code>peak=${fmt(g.peak_tpm)} ${linShort}</code>`;
    const tierBadge = g.constitutive_tier ? ` <span class="badge badge-bio">tier: ${esc(g.constitutive_tier)}</span>` : "";
    const thmBadge = (g.t_half_max !== null && g.t_half_max !== undefined) ? ` <code>t½=${fmt(g.t_half_max)}</code>` : "";
    const fcBadge = isDiffMode ? "" : ` <code>FC=${fmt(g.fc)}×</code>`;
    const isPinned = pinnedGenes.includes(g.gene);
    const pinBtn = `<button type="button" id="ltx-cl-pin-active" class="ltx-pin-btn${isPinned ? " pinned" : ""}" title="Pin promoter to shortlist">${isPinned ? "★ Pinned" : "☆ Pin"}</button>`;
    geneBanner.innerHTML = `${pinBtn} <strong>${esc(g.gene)}</strong>${symTag}${bioTag} <span class="badge">${esc(g.cluster_label)} #${g.rank}</span>${tierBadge}${shortAnns}` +
      ` <code>r=${fmt(g.corr)}</code> ${peakBadge}${fcBadge}${thmBadge}${longAnns}`;
    const pinActiveEl = document.getElementById("ltx-cl-pin-active");
    if (pinActiveEl) pinActiveEl.addEventListener("click", () => togglePin(g.gene));
    geneCallout.style.display = "block";
    if (isDiffMode) {
      geneCallout.innerHTML = `<strong>${esc(g.symbol || g.gene)}</strong> difference curve spans <strong>${fmt(g.dyn_range)} log2 units</strong> (peak≈${fmt(g.peak_time)}, trough≈${fmt(g.trough_time)}).`;
    } else {
      const thmTxt = (g.t_half_max !== null && g.t_half_max !== undefined) ? `, t½≈${fmt(g.t_half_max)}` : "";
      const cvTxt = (g.temporal_cv !== null && g.temporal_cv !== undefined) ? `, CV=${fmt(g.temporal_cv)}` : "";
      geneCallout.innerHTML = `<strong>${esc(g.symbol || g.gene)}</strong> ranges from <strong>${fmt(g.min_tpm)}</strong> to <strong>${fmt(g.peak_tpm)} ${linShort}</strong> (Δ <strong>${fmt(g.tpm_amp)} ${linShort}</strong>, <strong>${fmt(g.fc)}×</strong>; peak≈${fmt(g.peak_time)}, trough≈${fmt(g.trough_time)}${thmTxt}${cvTxt}).`;
    }

    // 3. Individual gene SVG OR multi-promoter overlay (2-5 pinned genes)
    const gScale = (scale === "zscore") ? (isDiffMode ? "log2" : "linear") : scale;
    const overlayOn = Boolean(chkOverlayPinned && chkOverlayPinned.checked && pinnedGenes.length >= 2 && pinnedGenes.length <= 5);
    if (overlayOn) {
      const gMap = {};
      DATA.genes.forEach(item => { gMap[item.gene] = item; });
      const series = pinnedGenes.map((gn, si) => {
        const item = gMap[gn];
        if (!item) return null;
        return {
          name: item.symbol || item.gene,
          color: PALETTE[si % PALETTE.length],
          vals: getGeneCurve(item, gScale),
          isC0: item.cluster_id === "C0",
        };
      }).filter(Boolean);
      if (series.length >= 2) {
        if (geneLegend) {
          geneLegend.innerHTML = series.map(s => `<span class="leg-item"><span class="line-solid" style="background:${s.color}"></span>${esc(s.name)}</span>`).join("");
        }
        geneCallout.innerHTML = `Overlaying <strong>${series.length} pinned promoters</strong> on shared <code>${esc(gScale)}</code> scale (${esc(isDiffMode ? "log2FC difference" : (gScale === "linear" ? linUnit : "Expression (log2)"))}).`;
        svgGene.innerHTML = "";
        svgGene.setAttribute("viewBox", `0 0 ${W} ${H}`);
        const ovVals = [];
        series.forEach(s => s.vals.forEach(v => { if (v !== null && v !== undefined && !Number.isNaN(v)) ovVals.push(v); }));
        if (ovVals.length) {
          const allC0 = series.every(s => s.isC0);
          const [yLo, yHi] = computeYDomain(ovVals, gScale, allC0, isDiffMode, autoZoom);
          const sx = x => P.l + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - P.l - P.r);
          const sy = y => H - P.b - ((y - yLo) / Math.max(yHi - yLo, 1e-6)) * (H - P.t - P.b);
          svgGene.appendChild(svgEl("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "#fafafa", stroke: "#e5e7eb" }));
          for (let i = 0; i <= 4; i++) {
            const yv = yLo + ((yHi - yLo) * i) / 4;
            svgGene.appendChild(svgEl("line", { x1: P.l, y1: sy(yv), x2: W - P.r, y2: sy(yv), stroke: "#e5e7eb" }));
            const ty = svgEl("text", { x: P.l - 6, y: sy(yv) + 3.5, "text-anchor": "end", "font-size": 9.5, fill: "#4b5563" });
            ty.textContent = fmt(yv); svgGene.appendChild(ty);
            const xv = xMin + ((xMax - xMin) * i) / 4;
            const tx = svgEl("text", { x: sx(xv), y: H - P.b + 14, "text-anchor": "middle", "font-size": 9.5, fill: "#4b5563" });
            tx.textContent = xv.toFixed(1); svgGene.appendChild(tx);
          }
          if (isDiffMode && yLo <= 0 && yHi >= 0) {
            svgGene.appendChild(svgEl("line", { x1: P.l, y1: sy(0), x2: W - P.r, y2: sy(0), stroke: "#9ca3af", "stroke-dasharray": "3,3" }));
          }
          series.forEach(s => {
            const d = s.vals.map((v, i) => v === null ? "" : `${i === 0 ? "M" : "L"}${sx(xArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).filter(Boolean).join(" ");
            if (d) svgGene.appendChild(svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2.4 }));
          });
          const yt = svgEl("text", { x: 14, y: (P.t + H - P.b) / 2, "text-anchor": "middle", "font-size": 10, fill: "#374151", transform: `rotate(-90 14 ${(P.t + H - P.b) / 2})` });
          yt.textContent = isDiffMode ? "log2FC difference" : ((gScale === "linear") ? linUnit : "Expression (log2)");
          svgGene.appendChild(yt);
        }
        return;
      }
    }
    if (geneLegend) geneLegend.innerHTML = "";
    const gVals = getGeneCurve(g, gScale);
    const gLoArr = [], gHiArr = [];
    const hasSE = showSE && Array.isArray(g.se) && Array.isArray(g.log2) && g.se.length === g.log2.length;
    if (hasSE) {
      const sc = g.tpm_scale || 1.0;
      for (let i = 0; i < g.log2.length; i++) {
        const mv = g.log2[i], sv = g.se[i];
        if (mv === null || mv === undefined || sv === null || sv === undefined || Number.isNaN(mv) || Number.isNaN(sv)) {
          gLoArr.push(null); gHiArr.push(null);
        } else if (gScale === "linear" && !isDiffMode) {
          if (isLog2) {
            gLoArr.push(Math.max(0.0, Math.pow(2.0, Math.min(mv - 1.96 * sv, 50.0)) - priorVal) * sc);
            gHiArr.push(Math.max(0.0, Math.pow(2.0, Math.min(mv + 1.96 * sv, 50.0)) - priorVal) * sc);
          } else {
            gLoArr.push(Math.max(0.0, mv - 1.96 * sv) * sc);
            gHiArr.push(Math.max(0.0, mv + 1.96 * sv) * sc);
          }
        } else {
          gLoArr.push(mv - 1.96 * sv);
          gHiArr.push(mv + 1.96 * sv);
        }
      }
    }
    svgGene.innerHTML = "";
    svgGene.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const gv = gVals.filter(v => v !== null && !Number.isNaN(v));
    if (hasSE) {
      gLoArr.forEach(v => { if (v !== null && !Number.isNaN(v)) gv.push(v); });
      gHiArr.forEach(v => { if (v !== null && !Number.isNaN(v)) gv.push(v); });
    }
    if (gv.length) {
      const [yLo, yHi] = computeYDomain(gv, gScale, isConstit, isDiffMode, autoZoom);
      const sx = x => P.l + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - P.l - P.r);
      const sy = y => H - P.b - ((y - yLo) / Math.max(yHi - yLo, 1e-6)) * (H - P.t - P.b);
      svgGene.appendChild(svgEl("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "#fafafa", stroke: "#e5e7eb" }));
      for (let i = 0; i <= 4; i++) {
        const yv = yLo + ((yHi - yLo) * i) / 4;
        svgGene.appendChild(svgEl("line", { x1: P.l, y1: sy(yv), x2: W - P.r, y2: sy(yv), stroke: "#e5e7eb" }));
        const ty = svgEl("text", { x: P.l - 6, y: sy(yv) + 3.5, "text-anchor": "end", "font-size": 9.5, fill: "#4b5563" });
        ty.textContent = fmt(yv); svgGene.appendChild(ty);
        const xv = xMin + ((xMax - xMin) * i) / 4;
        const tx = svgEl("text", { x: sx(xv), y: H - P.b + 14, "text-anchor": "middle", "font-size": 9.5, fill: "#4b5563" });
        tx.textContent = xv.toFixed(1); svgGene.appendChild(tx);
      }
      if (isDiffMode && yLo <= 0 && yHi >= 0) {
        svgGene.appendChild(svgEl("line", { x1: P.l, y1: sy(0), x2: W - P.r, y2: sy(0), stroke: "#9ca3af", "stroke-dasharray": "3,3" }));
      }
      if (hasSE) {
        const up = [], lo = [];
        for (let i = 0; i < xArr.length; i++) {
          if (gLoArr[i] !== null && gHiArr[i] !== null) {
            up.push(`${sx(xArr[i]).toFixed(1)},${sy(gHiArr[i]).toFixed(1)}`);
            lo.unshift(`${sx(xArr[i]).toFixed(1)},${sy(gLoArr[i]).toFixed(1)}`);
          }
        }
        if (up.length) svgGene.appendChild(svgEl("polygon", { points: up.concat(lo).join(" "), fill: col, "fill-opacity": 0.16 }));
      }
      const d = gVals.map((v, i) => v === null ? "" : `${i === 0 ? "M" : "L"}${sx(xArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).filter(Boolean).join(" ");
      if (d) svgGene.appendChild(svgEl("path", { d, fill: "none", stroke: col, "stroke-width": 2.6 }));
      let pkI = -1, trI = -1, pkV = -Infinity, trV = Infinity;
      for (let i = 0; i < gVals.length; i++) {
        const vv = gVals[i];
        if (vv === null || vv === undefined || Number.isNaN(vv)) continue;
        if (vv > pkV) { pkV = vv; pkI = i; }
        if (vv < trV) { trV = vv; trI = i; }
      }
      if (pkI >= 0) svgGene.appendChild(svgEl("circle", { cx: sx(xArr[pkI]), cy: sy(gVals[pkI]), r: 4.5, fill: "#dc2626", stroke: "#fff", "stroke-width": 1.2 }));
      if (trI >= 0) svgGene.appendChild(svgEl("circle", { cx: sx(xArr[trI]), cy: sy(gVals[trI]), r: 4.5, fill: "#2563eb", stroke: "#fff", "stroke-width": 1.2 }));
      const yt = svgEl("text", { x: 14, y: (P.t + H - P.b) / 2, "text-anchor": "middle", "font-size": 10, fill: "#374151", transform: `rotate(-90 14 ${(P.t + H - P.b) / 2})` });
      yt.textContent = isDiffMode ? "log2FC difference" : ((gScale === "linear") ? linUnit : "Expression (log2)");
      svgGene.appendChild(yt);
    }
  }

  function selectGene(geneName) {
    activeGene = geneName;
    if (tbody) {
      Array.from(tbody.querySelectorAll("tr")).forEach(tr => {
        tr.classList.toggle("active-row", tr.getAttribute("data-gene") === activeGene);
      });
    }
    renderPanels(lastRows);
  }

  function renderTable(rows) {
    countEl.textContent = `Showing ${rows.length} of ${DATA.meta.embedded_genes} embedded (${DATA.meta.total_genes} total)`;
    const activeAnn = annColsMeta.filter(c => visibleAnnCols.has(c.key));
    const headCols = [
      { key: "_pin", label: "★", sortable: false },
      { key: "rank", label: "Rank", sortable: true },
      { key: "gene", label: "Gene", sortable: true },
    ];
    activeAnn.forEach(c => {
      headCols.push({ key: c.source === "top" ? c.key : `ann:${c.key}`, label: c.label, sortable: true });
    });
    headCols.push(
      { key: "cluster_label", label: "Cluster", sortable: true },
      { key: "corr", label: "Corr", sortable: true },
      { key: "min_tpm", label: isDiffMode ? "Min Δ" : `Basal ${linShort}`, sortable: true },
      { key: "peak_tpm", label: isDiffMode ? "Peak Δ" : `Peak ${linShort}`, sortable: true },
      { key: "tpm_amp", label: isDiffMode ? "Amp Δ" : `${linShort} Amp`, sortable: true },
      { key: "fc", label: "Fold-Change", sortable: true },
      { key: "peak_time", label: "Peak Time", sortable: true },
      { key: "t_half_max", label: "t½", sortable: true }
    );
    if (thead) {
      const arrow = k => (k === sortKey ? (sortAsc ? " ▲" : " ▼") : "");
      thead.innerHTML = "<tr>" + headCols.map(c =>
        c.sortable
          ? `<th data-sort="${esc(c.key)}" data-label="${esc(c.label)}">${esc(c.label)}${arrow(c.key)}</th>`
          : `<th>${esc(c.label)}</th>`
      ).join("") + "</tr>";
      Array.from(thead.querySelectorAll("th[data-sort]")).forEach(th => {
        th.style.cursor = "pointer";
        th.addEventListener("click", () => {
          const k = th.getAttribute("data-sort");
          if (sortKey === k) sortAsc = !sortAsc;
          else { sortKey = k; sortAsc = (k === "rank" || k === "gene" || k === "symbol" || k === "biotype" || k === "cluster_label" || k.startsWith("ann:")); }
          tableLimit = TABLE_STEP;
          renderAll();
        });
      });
    }
    tbody.innerHTML = "";
    rows.slice(0, tableLimit).forEach(g => {
      const tr = document.createElement("tr");
      tr.setAttribute("data-gene", g.gene);
      if (g.gene === activeGene) tr.className = "active-row";
      const annTds = activeAnn.map(c => {
        const val = c.source === "top" ? String(g[c.key] || "") : String((g.ann && g.ann[c.key]) || "");
        return `<td title="${esc(val)}">${esc(val.length > 34 ? val.slice(0, 31) + "…" : val)}</td>`;
      }).join("");
      const tierHtml = g.constitutive_tier ? ` <span class="badge badge-bio">${esc(g.constitutive_tier)}</span>` : "";
      const pinned = pinnedGenes.includes(g.gene);
      const pinCell = `<td class="ltx-pin-cell" data-pin="${esc(g.gene)}" title="Pin/unpin promoter">${pinned ? "★" : "☆"}</td>`;
      tr.innerHTML = `${pinCell}<td>${g.rank}</td><td><strong>${esc(g.gene)}</strong></td>${annTds}` +
        `<td><span class="badge">${esc(g.cluster_label)}</span>${tierHtml}</td>` +
        `<td>${fmt(g.corr)}</td><td>${fmt(g.min_tpm)}</td><td>${fmt(g.peak_tpm)}</td><td>${fmt(g.tpm_amp)}</td><td>${fmt(g.fc)}×</td><td>${fmt(g.peak_time)}</td><td>${fmt(g.t_half_max)}</td>`;
      const pinTd = tr.querySelector("[data-pin]");
      if (pinTd) pinTd.addEventListener("click", ev => { ev.stopPropagation(); togglePin(g.gene); });
      tr.addEventListener("click", () => selectGene(g.gene));
      tbody.appendChild(tr);
    });
    const btnMore = document.getElementById("ltx-cl-more");
    if (btnMore) {
      if (rows.length > tableLimit) {
        btnMore.style.display = "inline-block";
        btnMore.textContent = `Show ${Math.min(TABLE_STEP, rows.length - tableLimit)} more (${tableLimit} of ${rows.length} shown; use filters or Download CSV for all)`;
      } else {
        btnMore.style.display = "none";
      }
    }
  }

  function _exportClusterRowsCsv(rows, filename) {
    const extra = DATA.meta.extra_ann_cols || [];
    const cols = ["cluster_label", "rank", "gene"];
    if (DATA.meta.has_symbol) cols.push("symbol");
    if (DATA.meta.has_biotype) cols.push("biotype");
    const allCols = cols.concat(extra, ["corr", "peak_tpm", "min_tpm", "mean_tpm", "tpm_amp", "dyn_range", "fc", "peak_time", "trough_time", "t_half_max", "mean_se", "temporal_cv", "cross_group_range", "replicate_cv", "stability_score", "constitutive_tier"]);
    const csvEsc = v => { const s = v === null || v === undefined ? "" : String(v); return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    const lines = [allCols.join(",")];
    rows.forEach(g => lines.push(allCols.map(c => extra.includes(c) ? ((g.ann && g.ann[c]) || "") : g[c]).map(csvEsc).join(",")));
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a); URL.revokeObjectURL(url);
  }

  function downloadCsv() {
    _exportClusterRowsCsv(filteredRows(), "longitx_cluster_candidates.csv");
  }

  function downloadShortlistCsv() {
    const gMap = {};
    DATA.genes.forEach(g => { gMap[g.gene] = g; });
    const rows = pinnedGenes.map(gn => gMap[gn]).filter(Boolean);
    _exportClusterRowsCsv(rows, "longitx_cluster_shortlist.csv");
  }

  function renderAll() {
    renderCards();
    const rows = filteredRows();
    lastRows = rows;
    renderShortlist();
    renderPanels(rows);
    renderTable(rows);
  }

  if (btnCols && menuCols && colPickerWrap) {
    btnCols.addEventListener("click", ev => {
      ev.stopPropagation();
      menuCols.style.display = (menuCols.style.display === "none" || !menuCols.style.display) ? "block" : "none";
    });
    document.addEventListener("click", ev => {
      if (!colPickerWrap.contains(ev.target)) menuCols.style.display = "none";
    });
    document.addEventListener("keydown", ev => {
      if (ev.key === "Escape") menuCols.style.display = "none";
    });
  }
  let debounceTimer = null;
  [inpSearch, inpMinTpm, inpMaxBasal, inpMinFc, inpMinCorr].forEach(el => {
    if (!el) return;
    el.addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => { tableLimit = TABLE_STEP; renderAll(); }, 150);
    });
  });
  const btnMoreEl = document.getElementById("ltx-cl-more");
  if (btnMoreEl) btnMoreEl.addEventListener("click", () => { tableLimit += TABLE_STEP; renderTable(lastRows); });
  selScale.addEventListener("change", () => renderPanels(lastRows));
  if (chkAutoZoom) chkAutoZoom.addEventListener("change", () => renderPanels(lastRows));
  if (chkSE) chkSE.addEventListener("change", () => renderPanels(lastRows));
  if (chkOverlayPinned) chkOverlayPinned.addEventListener("change", () => renderPanels(lastRows));
  if (btnShortCsv) btnShortCsv.addEventListener("click", downloadShortlistCsv);
  if (btnShortClear) btnShortClear.addEventListener("click", () => { pinnedGenes = []; renderShortlist(); renderPanels(lastRows); renderTable(lastRows); });
  if (btnOvSvg) btnOvSvg.addEventListener("click", () => exportSvgAsSvg(svgOverlay, "longitx_cluster_profile.svg"));
  if (btnOvPng) btnOvPng.addEventListener("click", () => exportSvgAsPng(svgOverlay, "longitx_cluster_profile.png"));
  if (btnGeneSvg) btnGeneSvg.addEventListener("click", () => exportSvgAsSvg(svgGene, `longitx_promoter_${activeGene || "overlay"}.svg`));
  if (btnGenePng) btnGenePng.addEventListener("click", () => exportSvgAsPng(svgGene, `longitx_promoter_${activeGene || "overlay"}.png`));
  if (btnClear) btnClear.addEventListener("click", () => { activeCluster = ""; tableLimit = TABLE_STEP; renderAll(); });
  btnDownload.addEventListener("click", downloadCsv);
  renderColPicker();
  renderAll();
})();
"""


def export_cluster_html(
    cluster_result: ClusterResult,
    output_path: str | Path,
    *,
    max_genes_per_cluster: int | str | None = "auto",
    compress: bool = True,
    title: str = "longitx Expression Pattern Explorer",
) -> Path:
    """Export a 100%-offline interactive HTML explorer for expression-pattern clusters."""
    payload = _build_cluster_payload(
        cluster_result, max_genes_per_cluster=max_genes_per_cluster
    )
    payload_script = encode_payload_script("ltx-cl-data", payload, compress=compress)

    sym_th = '<th data-sort="symbol" data-label="Symbol">Symbol</th>' if payload["meta"]["has_symbol"] else ""
    extra_ths = "".join(
        f'<th data-sort="ann:{html.escape(c)}" data-label="{html.escape(c)}">{html.escape(c)}</th>'
        for c in payload["meta"]["table_ann_cols"]
    )
    grp_lbl = f" ({cluster_result.group})" if cluster_result.group else ""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 1.5rem auto; max-width: 1240px; padding: 0 1.25rem; color: #1f2937; line-height: 1.45; }}
  h1, h2, h3 {{ color: #111827; margin-top: 0.3rem; }}
  .sub {{ color: #4b5563; font-size: 0.9rem; margin-bottom: 1rem; }}
  .ltx-ccards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 0.65rem; margin-bottom: 0.85rem; }}
  .ltx-ccard {{ text-align: left; background: #fff; border: 1px solid #e5e7eb; border-top: 4px solid #6b7280;
                border-radius: 8px; padding: 0.55rem 0.7rem; cursor: pointer; }}
  .ltx-ccard:hover {{ box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .ltx-ccard.active {{ box-shadow: 0 0 0 2px #1d4ed8; background: #eff6ff; }}
  .cc-head {{ display: flex; justify-content: space-between; font-size: 0.86rem; font-weight: 700; color: #111827; }}
  .cc-n {{ font-weight: 500; color: #4b5563; }}
  .spark {{ width: 100%; height: 34px; display: block; margin: 0.2rem 0; }}
  .cc-meta {{ font-size: 0.75rem; color: #4b5563; }}
  .cc-top {{ font-size: 0.74rem; color: #1f2937; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .ltx-controls {{ display: flex; flex-wrap: wrap; gap: 0.65rem; align-items: center; background: #f9fafb;
                   border: 1px solid #e5e7eb; padding: 0.55rem 0.75rem; border-radius: 6px; margin-bottom: 0.8rem; font-size: 0.85rem; }}
  .ltx-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1rem; margin-bottom: 0.9rem; }}
  .ltx-card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.75rem; background: #fff; }}
  svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .ltx-table-wrap {{ max-height: 400px; overflow: auto; border: 1px solid #e5e7eb; border-radius: 6px; }}
  .ltx-table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
  .ltx-table th, .ltx-table td {{ padding: 0.36rem 0.52rem; border-bottom: 1px solid #e5e7eb; text-align: left; }}
  .ltx-table th {{ background: #f9fafb; font-weight: 600; position: sticky; top: 0; white-space: nowrap; }}
  .ltx-table tbody tr {{ cursor: pointer; }}
  .ltx-table tbody tr:hover {{ background: #eff6ff; }}
  .ltx-table tbody tr.active-row {{ background: #dbeafe; }}
  .badge {{ display: inline-block; padding: 0.1rem 0.4rem; border-radius: 999px; font-size: 0.75rem; background: #e5e7eb; color: #1f2937; }}
  .badge-bio {{ background: #e0f2fe; color: #075985; }}
  .badge-ann {{ background: #f3e8ff; color: #6b21a8; }}
  .gene-sym {{ color: #4b5563; font-weight: 500; }}
  .gene-ann-line {{ font-size: 0.78rem; color: #4b5563; margin-top: 0.2rem; }}
  .gene-ann-more {{ font-size: 0.78rem; color: #4b5563; margin-top: 0.25rem; }}
  .gene-ann-more summary {{ cursor: pointer; color: #2563eb; font-weight: 500; }}
  .ltx-col-picker {{ position: relative; display: inline-block; }}
  .ltx-cols-menu {{ position: absolute; right: 0; top: calc(100% + 4px); z-index: 50; background: #fff;
                    border: 1px solid #d1d5db; border-radius: 8px; box-shadow: 0 8px 20px rgba(0,0,0,0.12);
                    min-width: 220px; max-width: 300px; padding: 0.45rem 0.55rem; }}
  .ltx-col-actions {{ display: flex; gap: 0.35rem; margin-bottom: 0.35rem; padding-bottom: 0.3rem; border-bottom: 1px solid #e5e7eb; }}
  .ltx-btn-xs {{ background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; border-radius: 4px; padding: 0.15rem 0.45rem; font-size: 0.74rem; cursor: pointer; }}
  .ltx-btn-xs:hover {{ background: #e5e7eb; }}
  .ltx-col-list {{ max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 0.22rem; }}
  .ltx-col-opt {{ display: flex; align-items: center; gap: 0.35rem; font-size: 0.8rem; color: #1f2937; cursor: pointer; }}
  .ltx-col-cnt {{ color: #6b7280; font-size: 0.74rem; margin-left: auto; }}
  .callout {{ font-size: 0.82rem; padding: 0.38rem 0.6rem; border-radius: 6px; margin: 0.35rem 0;
              background: #eff6ff; border-left: 3px solid #2563eb; }}
  .ltx-btn {{ background: #2563eb; color: #fff; border: none; border-radius: 5px; padding: 0.34rem 0.65rem; font-size: 0.82rem; cursor: pointer; }}
  .ltx-btn-secondary {{ background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; border-radius: 5px; padding: 0.28rem 0.6rem; font-size: 0.8rem; cursor: pointer; }}
  .ltx-count {{ margin-left: auto; font-size: 0.82rem; color: #4b5563; }}
  .ltx-card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.3rem; }}
  .ltx-card-head h3 {{ margin: 0; font-size: 1rem; }}
  .ltx-inline-ctrl {{ font-size: 0.82rem; color: #374151; }}
  .ltx-legend-strip {{ display: flex; flex-wrap: wrap; gap: 0.7rem; align-items: center; font-size: 0.78rem; color: #374151; padding: 0.2rem 0.2rem 0.3rem 0.2rem; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 0.3rem; }}
  .line-solid {{ display: inline-block; width: 16px; height: 3px; border-radius: 2px; }}
  .ltx-shortlist-bar {{ display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center;
                        background: #eff6ff; border: 1px solid #bfdbfe; padding: 0.45rem 0.7rem;
                        border-radius: 6px; margin-bottom: 0.75rem; font-size: 0.82rem; }}
  .ltx-shortlist-chips {{ display: flex; flex-wrap: wrap; gap: 0.3rem; flex: 1; }}
  .ltx-pin-chip {{ background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; border-radius: 999px;
                   padding: 0.1rem 0.5rem; font-size: 0.76rem; cursor: pointer; }}
  .ltx-pin-btn {{ background: #f9fafb; color: #374151; border: 1px solid #d1d5db; border-radius: 5px;
                  padding: 0.1rem 0.45rem; font-size: 0.76rem; cursor: pointer; margin-right: 0.35rem; }}
  .ltx-pin-btn.pinned {{ background: #fef3c7; border-color: #d97706; color: #92400e; }}
  .ltx-pin-cell {{ cursor: pointer; text-align: center; color: #d97706; user-select: none; }}
  .ltx-glossary {{ margin-top: 1.1rem; border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.55rem 0.85rem; background: #f9fafb; font-size: 0.82rem; }}
  .ltx-glossary summary {{ cursor: pointer; font-weight: 600; color: #1f2937; }}
  .ltx-glossary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.45rem 1rem; margin-top: 0.55rem; color: #374151; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.88em; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="sub">
  mode=<code>{html.escape(str(cluster_result.mode))}{html.escape(grp_lbl)}</code> ·
  ranked by=<code>{html.escape(str(cluster_result.rank_by))}</code> ·
  {len(cluster_result.summary)} cluster(s) ·
  {len(cluster_result.assignments)} gene(s) ({payload['meta']['embedded_genes']} embedded, top-ranked per cluster)
</div>
<div id="ltx-cl-cards" class="ltx-ccards"></div>
<div class="ltx-controls">
  <label>Search <input id="ltx-cl-search" type="text" placeholder="Gene / symbol / alias / annotation..." /></label>
  <label>Overlay scale <select id="ltx-cl-scale"><option value="zscore">Z-score</option><option value="log2">log2</option><option value="linear">Linear TPM</option></select></label>
  <label>Min Peak TPM <input id="ltx-cl-mintpm" type="number" step="1" min="0" placeholder="0" style="width:72px" /></label>
  <label title="Filter out leaky promoters with basal expression above this value">Max Basal <input id="ltx-cl-maxbasal" type="number" step="1" min="0" placeholder="∞" style="width:68px" /></label>
  <label>Min FC <input id="ltx-cl-minfc" type="number" step="0.5" min="1" placeholder="1" style="width:60px" /></label>
  <label>Min r <input id="ltx-cl-mincorr" type="number" step="0.05" min="0" max="1" placeholder="0" style="width:60px" /></label>
  <label title="Show ±1.96 SE confidence ribbon around individual gene trajectory"><input id="ltx-cl-se" type="checkbox" checked /> ±1.96 SE</label>
  <label title="Zoom y-axis tightly to curve min/max instead of anchoring at 0 TPM / 2-unit log2 span"><input id="ltx-cl-autozoom" type="checkbox" /> Auto-zoom y-axis</label>
  <div class="ltx-col-picker" id="ltx-cl-col-picker">
    <button id="ltx-cl-cols-btn" type="button" class="ltx-btn-secondary">Annotations ▾</button>
    <div id="ltx-cl-cols-menu" class="ltx-cols-menu" style="display:none"></div>
  </div>
  <button id="ltx-cl-clear" type="button" class="ltx-btn-secondary" style="display:none">All clusters</button>
  <button id="ltx-cl-download" type="button" class="ltx-btn">Download candidates CSV</button>
  <span id="ltx-cl-count" class="ltx-count"></span>
</div>
<div id="ltx-cl-shortlist-bar" class="ltx-shortlist-bar" style="display:none">
  <strong>Shortlist:</strong>
  <div id="ltx-cl-shortlist-chips" class="ltx-shortlist-chips"></div>
  <label class="ltx-inline-ctrl"><input id="ltx-cl-overlay-pinned" type="checkbox" checked /> Overlay Pinned (2–5)</label>
  <button id="ltx-cl-shortlist-csv" type="button" class="ltx-btn-xs">Download Shortlist CSV</button>
  <button id="ltx-cl-shortlist-clear" type="button" class="ltx-btn-xs">Clear</button>
</div>
<div class="ltx-grid">
  <div class="ltx-card">
    <div class="ltx-card-head">
      <h3 id="ltx-cl-overlay-title">Cluster Profile</h3>
      <div style="display:flex; gap:0.35rem">
        <button id="ltx-cl-ov-svg" type="button" class="ltx-btn-xs">Save SVG</button>
        <button id="ltx-cl-ov-png" type="button" class="ltx-btn-xs">Save PNG</button>
      </div>
    </div>
    <svg id="ltx-cl-overlay-svg"></svg>
  </div>
  <div class="ltx-card">
    <div class="ltx-card-head">
      <div id="ltx-cl-gene-banner" style="flex:1"></div>
      <div style="display:flex; gap:0.35rem; align-items:flex-start">
        <button id="ltx-cl-save-svg" type="button" class="ltx-btn-xs">Save SVG</button>
        <button id="ltx-cl-save-png" type="button" class="ltx-btn-xs">Save PNG</button>
      </div>
    </div>
    <div id="ltx-cl-gene-callout" class="callout" style="display:none"></div>
    <div id="ltx-cl-gene-legend" class="ltx-legend-strip"></div>
    <svg id="ltx-cl-gene-svg"></svg>
  </div>
</div>
<div class="ltx-table-wrap">
  <table class="ltx-table">
    <thead id="ltx-cl-thead"><tr>
      <th>★</th>
      <th data-sort="rank" data-label="Rank">Rank ▲</th>
      <th data-sort="gene" data-label="Gene">Gene</th>
      {sym_th}
      {extra_ths}
      <th data-sort="cluster_label" data-label="Cluster">Cluster</th>
      <th data-sort="corr" data-label="Corr">Corr</th>
      <th data-sort="min_tpm" data-label="Basal TPM">Basal TPM</th>
      <th data-sort="peak_tpm" data-label="Peak TPM">Peak TPM</th>
      <th data-sort="tpm_amp" data-label="TPM Amp">TPM Amp</th>
      <th data-sort="fc" data-label="Fold-Change">Fold-Change</th>
      <th data-sort="peak_time" data-label="Peak Time">Peak Time</th>
      <th data-sort="t_half_max" data-label="t½">t½</th>
    </tr></thead>
    <tbody id="ltx-cl-tbody"></tbody>
  </table>
</div>
<div style="margin:0.4rem 0"><button id="ltx-cl-more" type="button" class="ltx-btn-secondary" style="display:none"></button></div>
<details id="ltx-glossary" class="ltx-glossary">
  <summary>Glossary &amp; Promoter Engineering Metrics</summary>
  <div class="ltx-glossary-grid">
    <div><strong>C0 constitutive:</strong> Genes with fitted dynamic range below <code>min_dynamic_range</code>; centered in log2 (not z-scored) and have <code>Corr = NaN</code>.</div>
    <div><strong>constitutive_tier:</strong> Expression tertile (<em>low</em>, <em>medium</em>, <em>high</em>) inside <code>C0</code> based on mean linear TPM.</div>
    <div><strong>Basal TPM (min_tpm):</strong> Minimum fitted linear expression across the observed window; use <em>Max Basal</em> to exclude leaky promoters.</div>
    <div><strong>Peak TPM:</strong> Maximum fitted linear expression across the observed window (length de-biased when <code>ltx_tpm_scale</code> is available).</div>
    <div><strong>TPM Amp:</strong> Linear dynamic span (<code>Peak TPM − Basal TPM</code>).</div>
    <div><strong>Fold-Change:</strong> Fitted max/min expression ratio (<code>2^dynamic_range_log2</code>); set to <code>NaN</code> in <code>mode="diff"</code>.</div>
    <div><strong>t½ (t_half_max):</strong> Interpolated time crossing halfway between trough and peak expression (useful for induction timing).</div>
    <div><strong>Temporal CV:</strong> Standard deviation divided by mean linear TPM across the time course (lower = steadier constitutive expression).</div>
    <div><strong>Replicate CV:</strong> Median within-timepoint biological replicate CV in linear space when replicate expression data are available.</div>
    <div><strong>Stability Score:</strong> <code>1 / (1 + temporal_cv + 0.5·replicate_cv + 0.25·cross_group_range)</code>; higher values rank the most stable constitutive promoters first.</div>
  </div>
</details>
{payload_script}
<script>{LOADER_JS}
{_CLUSTER_JS}</script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out

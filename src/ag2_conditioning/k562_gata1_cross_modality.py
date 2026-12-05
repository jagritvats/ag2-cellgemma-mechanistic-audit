"""Pilot 1 Reviewer #2 Stress-Test #2: Cross-Modality Generalization Check on
Replogle K562 GATA1 CRISPRi (60 AlphaGenome 2 API calls).

Strictly training-free (zero sklearn, zero fitted models) and AlphaGenome 2 ToS compliant:
  - Raw gradients and per-gene API caches are stored strictly inside gitignored
    `results/raw/k562_gata1_gradients/`.
  - Aggregate summary JSON/CSV are written to `results/ag2_phase1/`.
  - Publication figure is written to `results/figures/fig5_k562_gata1_cross_modality.png`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ag2_conditioning import motif_enrichment as me
from ag2_conditioning.phase1_analyze import (
    compute_region_scale_rewiring,
    reconstruct_ref_codes_from_grad4,
    signed_ref_track,
)

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
RAW_H5AD = Path(r"E:\research\ag2_cellgemma_data\k562_encode_cells_subset.h5ad")
JASPAR_DIR = ROOT / "data" / "ag2_phase1_assets" / "jaspar_pwms"
RAW_GRAD_DIR = ROOT / "results" / "raw" / "k562_gata1_gradients"
OUT_DIR = ROOT / "results" / "ag2_phase1"
FIG_DIR = ROOT / "results" / "figures"

# Exact 30-gene K562 GATA1 CRISPRi panel (15 erythroid_down, 10 myeloid_up, 5 constitutive_ctrl)
# Selected from observed Replogle K562 GATA1 KD vs NTC pseudobulk CPM on k562_encode_cells_subset.h5ad,
# all verified primary-nuclear GRCh38 protein-coding ENSG IDs.
K562_GATA1_PANEL: list[dict[str, str]] = [
    # 15 GATA1-downregulated erythroid targets (ntc_cpm >= 30)
    {"gene_symbol": "HEMGN", "ensembl_id": "ENSG00000136929", "panel_group": "erythroid_down"},
    {"gene_symbol": "RHAG", "ensembl_id": "ENSG00000112077", "panel_group": "erythroid_down"},
    {"gene_symbol": "HBA1", "ensembl_id": "ENSG00000206172", "panel_group": "erythroid_down"},
    {"gene_symbol": "MYL4", "ensembl_id": "ENSG00000198336", "panel_group": "erythroid_down"},
    {"gene_symbol": "GAL", "ensembl_id": "ENSG00000069482", "panel_group": "erythroid_down"},
    {"gene_symbol": "GYPE", "ensembl_id": "ENSG00000197465", "panel_group": "erythroid_down"},
    {"gene_symbol": "MS4A3", "ensembl_id": "ENSG00000149516", "panel_group": "erythroid_down"},
    {"gene_symbol": "HBD", "ensembl_id": "ENSG00000223609", "panel_group": "erythroid_down"},
    {"gene_symbol": "GYPA", "ensembl_id": "ENSG00000170180", "panel_group": "erythroid_down"},
    {"gene_symbol": "HBZ", "ensembl_id": "ENSG00000130656", "panel_group": "erythroid_down"},
    {"gene_symbol": "MYC", "ensembl_id": "ENSG00000136997", "panel_group": "erythroid_down"},
    {"gene_symbol": "KLF1", "ensembl_id": "ENSG00000105610", "panel_group": "erythroid_down"},
    {"gene_symbol": "GYPB", "ensembl_id": "ENSG00000250361", "panel_group": "erythroid_down"},
    {"gene_symbol": "NFE2", "ensembl_id": "ENSG00000123405", "panel_group": "erythroid_down"},
    {"gene_symbol": "HBG2", "ensembl_id": "ENSG00000196565", "panel_group": "erythroid_down"},
    # 10 GATA1-upregulated myeloid / lineage-switch targets (g1_cpm >= 30, protein-coding)
    {"gene_symbol": "LTB", "ensembl_id": "ENSG00000227507", "panel_group": "myeloid_up"},
    {"gene_symbol": "LST1", "ensembl_id": "ENSG00000204482", "panel_group": "myeloid_up"},
    {"gene_symbol": "S100A4", "ensembl_id": "ENSG00000196154", "panel_group": "myeloid_up"},
    {"gene_symbol": "EGLN3", "ensembl_id": "ENSG00000129521", "panel_group": "myeloid_up"},
    {"gene_symbol": "SAT1", "ensembl_id": "ENSG00000130066", "panel_group": "myeloid_up"},
    {"gene_symbol": "CTSC", "ensembl_id": "ENSG00000109861", "panel_group": "myeloid_up"},
    {"gene_symbol": "AIF1", "ensembl_id": "ENSG00000204472", "panel_group": "myeloid_up"},
    {"gene_symbol": "LGALS1", "ensembl_id": "ENSG00000100097", "panel_group": "myeloid_up"},
    {"gene_symbol": "IL6ST", "ensembl_id": "ENSG00000134352", "panel_group": "myeloid_up"},
    {"gene_symbol": "FCER1G", "ensembl_id": "ENSG00000158869", "panel_group": "myeloid_up"},
    # 5 constitutive K562 nuclear housekeeping controls (|log2fc| < 0.08, >= 200 CPM in both)
    {"gene_symbol": "PCLAF", "ensembl_id": "ENSG00000166803", "panel_group": "constitutive_ctrl"},
    {"gene_symbol": "PSMC5", "ensembl_id": "ENSG00000087191", "panel_group": "constitutive_ctrl"},
    {"gene_symbol": "RPN2", "ensembl_id": "ENSG00000118705", "panel_group": "constitutive_ctrl"},
    {"gene_symbol": "UBE2L3", "ensembl_id": "ENSG00000185651", "panel_group": "constitutive_ctrl"},
    {"gene_symbol": "SUPT16H", "ensembl_id": "ENSG00000092201", "panel_group": "constitutive_ctrl"},
]

# JASPAR CORE Vertebrate TF motif panel (4 erythroid, 2 myeloid, 2 constitutive controls)
K562_JASPAR_PANEL: list[dict[str, str]] = [
    {"tf_label": "GATA1", "matrix_id": "MA0035.5", "group": "erythroid", "element": "GATA"},
    {"tf_label": "GATA2", "matrix_id": "MA0036.4", "group": "erythroid", "element": "GATA"},
    {"tf_label": "GATA1::TAL1", "matrix_id": "MA0140.3", "group": "erythroid", "element": "EBOX_GATA"},
    {"tf_label": "KLF1", "matrix_id": "MA0493.3", "group": "erythroid", "element": "CACCC"},
    {"tf_label": "SPI1", "matrix_id": "MA0080.7", "group": "myeloid", "element": "PU1_ETS"},
    {"tf_label": "CEBPA", "matrix_id": "MA0102.5", "group": "myeloid", "element": "CEBP"},
    {"tf_label": "CTCF", "matrix_id": "MA0139.2", "group": "control", "element": "CTCF"},
    {"tf_label": "SP1", "matrix_id": "MA0079.5", "group": "control", "element": "GC_BOX"},
]


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def verify_anndata_contract(adata: ad.AnnData, label: str, max_cells: int = 256) -> None:
    if adata.n_obs > max_cells:
        raise ValueError(f"{label} has {adata.n_obs} cells > max_cells={max_cells}")
    if not all(str(v).startswith("ENSG") for v in adata.var_names):
        raise ValueError(f"{label}.var_names must all start with ENSG")
    X = adata.X
    vals = X.data if hasattr(X, "data") else np.asarray(X).ravel()
    if not (np.all(vals == np.floor(vals)) and np.all(vals >= 0)):
        raise ValueError(f"{label}.X must contain non-negative integer UMI counts")


def cache_paths(gene_symbol: str, cond: str) -> tuple[Path, Path]:
    safe = sanitize_name(gene_symbol)
    return RAW_GRAD_DIR / f"{safe}_{cond}.npz", RAW_GRAD_DIR / f"{safe}_{cond}.json"


def fetch_k562_jaspar_pwms(force: bool = False) -> list[me.MotifPWM]:
    """Fetch any missing erythroid PWMs into JASPAR_DIR without overwriting Pilot 1 manifest."""
    JASPAR_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"Accept": "application/json", "User-Agent": "ag2-cellgemma-k562/0.1"})

    motifs: list[me.MotifPWM] = []
    manifest: list[dict[str, Any]] = []
    for entry in K562_JASPAR_PANEL:
        mid = entry["matrix_id"]
        jpath = JASPAR_DIR / f"{mid}.json"
        if jpath.exists() and not force:
            raw = json.loads(jpath.read_text(encoding="utf-8"))
        else:
            url = f"{me.JASPAR_API_BASE}/{mid}/?format=json"
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    resp = session.get(url, timeout=30)
                    resp.raise_for_status()
                    raw = resp.json()
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(f"Failed to fetch JASPAR {mid}: {last_err}")
            jpath.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            print(f"Downloaded JASPAR {mid} ({raw.get('name')}) -> {jpath}")
            time.sleep(0.15)

        m = me.MotifPWM.from_jaspar_json(
            raw=raw,
            tf_label=entry["tf_label"],
            group=entry["group"],
            element=entry["element"],
        )
        motifs.append(m)
        manifest.append(
            {
                "tf_label": m.tf_label,
                "matrix_id": m.matrix_id,
                "jaspar_name": m.jaspar_name,
                "group": m.group,
                "element": m.element,
                "width": m.width,
                "total_ic_bits": round(m.total_ic_bits, 3),
                "consensus": m.consensus,
            }
        )

    (JASPAR_DIR / "k562_gata1_pwm_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return motifs


def load_cached_k562_pwms() -> list[me.MotifPWM]:
    motifs: list[me.MotifPWM] = []
    for entry in K562_JASPAR_PANEL:
        jpath = JASPAR_DIR / f"{entry['matrix_id']}.json"
        if not jpath.exists():
            raise FileNotFoundError(f"Missing JASPAR PWM {jpath}; run --fetch-pwms first.")
        raw = json.loads(jpath.read_text(encoding="utf-8"))
        motifs.append(
            me.MotifPWM.from_jaspar_json(
                raw=raw,
                tf_label=entry["tf_label"],
                group=entry["group"],
                element=entry["element"],
            )
        )
    return motifs


def build_conditioning_and_panel_stats(
    n_ntc: int = 256,
    seed: int = 42,
) -> tuple[ad.AnnData, ad.AnnData, pd.DataFrame]:
    """Build raw-UMI ENSG conditioning AnnDatas (256 NTC stratified across GEM groups vs 108 GATA1 KD)
    and compute exact observed pseudobulk CPM & log2FC on all 30 panel genes.
    """
    adata = ad.read_h5ad(RAW_H5AD)
    is_ctrl = adata.obs["is_control"].to_numpy(dtype=bool)
    pert_str = adata.obs["perturbation"].astype(str).to_numpy()
    gem_str = adata.obs["gem_group"].astype(str).to_numpy()

    gata1_idx = np.where(pert_str == "GATA1")[0]
    ntc_idx = np.where(is_ctrl)[0]
    assert len(gata1_idx) <= 256, f"Expected <=256 GATA1 cells, got {len(gata1_idx)}"

    # Stratified sample of 256 NTC cells prioritizing GEM groups present in GATA1 KD
    rng = np.random.default_rng(seed)
    g1_gems = sorted(set(gem_str[gata1_idx]))
    g1_gem_counts = pd.Series(gem_str[gata1_idx]).value_counts()

    chosen_ntc: list[int] = []
    # Proportional allocation across GATA1's GEM groups, then top-up from remaining NTCs
    remaining_quota = n_ntc
    for gem in g1_gems:
        pool = ntc_idx[gem_str[ntc_idx] == gem]
        target_k = max(1, int(round(n_ntc * (g1_gem_counts[gem] / len(gata1_idx)))))
        take = min(len(pool), target_k, remaining_quota)
        if take > 0:
            picked = rng.choice(pool, size=take, replace=False).tolist()
            chosen_ntc.extend(picked)
            remaining_quota -= take

    chosen_set = set(chosen_ntc)
    if len(chosen_ntc) < n_ntc:
        leftover = np.array([i for i in ntc_idx if i not in chosen_set], dtype=np.int64)
        extra = rng.choice(leftover, size=n_ntc - len(chosen_ntc), replace=False).tolist()
        chosen_ntc.extend(extra)
    elif len(chosen_ntc) > n_ntc:
        chosen_ntc = rng.choice(np.array(chosen_ntc), size=n_ntc, replace=False).tolist()

    chosen_ntc_arr = np.sort(np.asarray(chosen_ntc, dtype=np.int64))
    cond_ntc = adata[chosen_ntc_arr].copy()
    cond_gata1 = adata[gata1_idx].copy()

    verify_anndata_contract(cond_ntc, "k562_cond_ntc", max_cells=256)
    verify_anndata_contract(cond_gata1, "k562_cond_gata1_kd", max_cells=256)

    # Observed pseudobulk CPM & log2FC across ALL NTC (1,968) vs ALL GATA1 KD (108)
    X_ntc_all = np.asarray(adata.X[ntc_idx].sum(axis=0)).ravel().astype(np.float64)
    X_g1_all = np.asarray(adata.X[gata1_idx].sum(axis=0)).ravel().astype(np.float64)
    cpm_ntc_all = X_ntc_all * (1e6 / X_ntc_all.sum())
    cpm_g1_all = X_g1_all * (1e6 / X_g1_all.sum())
    lfc_all = np.log2((cpm_g1_all + 1.0) / (cpm_ntc_all + 1.0))

    ens_to_idx = {str(e): i for i, e in enumerate(adata.var_names)}
    panel_rows = []
    for item in K562_GATA1_PANEL:
        e_id = item["ensembl_id"]
        if e_id not in ens_to_idx:
            raise KeyError(f"Panel gene {item['gene_symbol']} ({e_id}) missing from {RAW_H5AD}")
        vi = ens_to_idx[e_id]
        panel_rows.append(
            {
                **item,
                "chr": str(adata.var["chr"].iloc[vi]) if "chr" in adata.var.columns else "",
                "obs_ntc_cpm": float(cpm_ntc_all[vi]),
                "obs_gata1_kd_cpm": float(cpm_g1_all[vi]),
                "obs_log2fc": float(lfc_all[vi]),
            }
        )
    panel_df = pd.DataFrame(panel_rows)
    return cond_ntc, cond_gata1, panel_df


def run_api_gradients(
    cond_ntc: ad.AnnData,
    cond_gata1: ad.AnnData,
    panel_df: pd.DataFrame,
    batch_size: int = 20,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Run 60 resumable predict_interval_gradients_batch calls, caching atomically in RAW_GRAD_DIR."""
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / ".env")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHAGENOME_API_KEY not found in environment or .env")

    RAW_GRAD_DIR.mkdir(parents=True, exist_ok=True)
    panel_df.to_csv(RAW_GRAD_DIR / "k562_gata1_panel.csv", index=False)

    pending: list[tuple[pd.Series, str]] = []
    n_cached = 0
    for _, row in panel_df.iterrows():
        for cond in ("ntc", "gata1_kd"):
            npz_p, meta_p = cache_paths(str(row["gene_symbol"]), cond)
            if npz_p.exists() and meta_p.exists() and npz_p.stat().st_size > 0:
                n_cached += 1
            else:
                pending.append((row, cond))

    print(
        f"[K562 GATA1 API] genes={len(panel_df)}, total_calls={len(panel_df)*2}, "
        f"cached={n_cached}, pending={len(pending)}, "
        f"cond_ntc={cond_ntc.shape}, cond_gata1={cond_gata1.shape}"
    )

    if len(pending) == 0:
        return {"status": "all_cached", "n_cached": n_cached, "n_executed": 0}

    from alphagenome.models.v2 import dna_client

    client = dna_client.create(api_key)
    t_total = time.perf_counter()
    n_done = 0
    api_log_path = RAW_GRAD_DIR / "api_log.jsonl"

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        gene_ids_req = [str(r["ensembl_id"]) for r, _ in chunk]
        conds_req = [cond_ntc if c == "ntc" else cond_gata1 for _, c in chunk]
        names_req = ["k562_ntc" if c == "ntc" else "k562_gata1_kd" for _, c in chunk]

        t0 = time.perf_counter()
        outputs = client.predict_interval_gradients_batch(
            gene_ids=gene_ids_req,
            requested_output=dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED,
            sequence_length=dna_client.SEQUENCE_LENGTH_100KB,
            cell_conditionings=conds_req,
            cell_condition_names=names_req,
            max_workers=max_workers,
            progress_bar=True,
        )
        dt = time.perf_counter() - t0

        for (row, cond), grad_out in zip(chunk, outputs):
            sym = str(row["gene_symbol"])
            npz_p, meta_p = cache_paths(sym, cond)
            arr = np.asarray(grad_out.gradients, dtype=np.float32)
            tmp_npz = npz_p.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_npz, grad4=arr)
            tmp_npz.replace(npz_p)

            iv = grad_out.interval
            tg = grad_out.target_gene
            meta = {
                "gene_symbol": sym,
                "ensembl_id_requested": str(row["ensembl_id"]),
                "panel_group": str(row["panel_group"]),
                "condition": cond,
                "biosample_name": "k562_ntc" if cond == "ntc" else "k562_gata1_kd",
                "output_type": str(getattr(grad_out.output_type, "name", grad_out.output_type)),
                "scalar_score": float(grad_out.scalar_score),
                "gradients_shape": list(arr.shape),
                "interval_chromosome": str(iv.chromosome),
                "interval_start": int(iv.start),
                "interval_end": int(iv.end),
                "interval_width": int(iv.width),
                "gene_id_returned": str(tg.gene_id) if tg is not None else "",
                "gene_name_returned": str(tg.gene_name) if tg is not None else "",
                "target_gene_start": int(tg.interval.start) if (tg is not None and tg.interval is not None) else None,
                "target_gene_end": int(tg.interval.end) if (tg is not None and tg.interval is not None) else None,
                "target_gene_strand": str(tg.interval.strand) if (tg is not None and tg.interval is not None) else "",
                "n_cond_cells": int(cond_ntc.n_obs if cond == "ntc" else cond_gata1.n_obs),
                "n_cond_genes": int(cond_ntc.n_vars),
                "obs_ntc_cpm": float(row["obs_ntc_cpm"]),
                "obs_gata1_kd_cpm": float(row["obs_gata1_kd_cpm"]),
                "obs_log2fc": float(row["obs_log2fc"]),
            }
            tmp_meta = meta_p.with_suffix(".tmp.json")
            tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_p)
            n_done += 1

        rec = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "batch_start": start,
            "batch_size": len(chunk),
            "latency_sec": round(dt, 3),
        }
        with open(api_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  Completed batch {start}..{start + len(chunk)} in {dt:.2f}s ({n_done}/{len(pending)})")

    total_dt = time.perf_counter() - t_total
    return {
        "status": "ok",
        "n_cached": n_cached,
        "n_executed": n_done,
        "total_latency_sec": round(total_dt, 3),
    }


def compute_tss_offset(meta: dict[str, Any]) -> int:
    """Compute exact 0-based TSS offset inside the 131,072 bp gradient window."""
    iv_start = int(meta["interval_start"])
    iv_width = int(meta["interval_width"])
    tg_start = meta.get("target_gene_start")
    tg_end = meta.get("target_gene_end")
    strand = str(meta.get("target_gene_strand", "+"))
    if tg_start is None or tg_end is None:
        return iv_width // 2
    tss_coord = int(tg_start) if strand != "-" else int(tg_end) - 1
    offset = tss_coord - iv_start
    if 0 <= offset < iv_width:
        return offset
    return iv_width // 2


def evaluate_pooled_region_motifs(
    gene_items: list[dict[str, Any]],
    motifs: list[me.MotifPWM],
    region_name: str,
    proximal_radius: int = 2000,
    p_threshold: float = 1e-4,
    n_permutations: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Pooled training-free TF motif enrichment on kd - ntc differential gradients.

    Computes both:
      - auroc_kd_gain = U(hits > bg) / (n_hits * n_bg) on `kd - ntc` (>0.5 = GAIN in GATA1 KD)
      - auroc_kd_loss = 1.0 - auroc_kd_gain                           (>0.5 = LOSS in GATA1 KD)
      - mwu_p_gain, mwu_p_loss, mwu_p_twosided
      - perm_p_gain, perm_p_loss, perm_z_score (exact per-gene circular-shift null)
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for motif in motifs:
        W = motif.width
        gene_hit_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for item in gene_items:
            codes = item["codes"]
            diff_raw = item["diff_raw"]
            diff_norm = item["diff_norm"]
            tss_pos = item["tss_pos"]
            L = len(codes)

            best_score, best_strand, _, _ = me.scan_pwm_vectorized(codes, motif)
            n_win = len(best_score)
            hits_df = me.call_motif_hits(best_score, best_strand, motif, p_threshold=p_threshold)
            all_hits = hits_df["start"].to_numpy(dtype=np.int64)

            # Region mask over window starts (by window center distance to TSS)
            centers = np.arange(n_win, dtype=np.int64) + W // 2
            if region_name == "full":
                reg_mask = np.ones(n_win, dtype=bool)
            elif region_name == "proximal_2kb":
                reg_mask = np.abs(centers - tss_pos) <= proximal_radius
            elif region_name == "distal_gt2kb":
                reg_mask = np.abs(centers - tss_pos) > proximal_radius
            else:
                raise ValueError(f"Unknown region_name: {region_name}")

            hit_starts = all_hits[reg_mask[all_hits]] if len(all_hits) > 0 else np.empty(0, dtype=np.int64)

            # Non-overlapping background windows within the SAME region excluding +/-W of hits
            near_hit = np.zeros(n_win, dtype=bool)
            for p in all_hits:
                near_hit[max(0, int(p) - W) : min(n_win, int(p) + W + 1)] = True
            bg_idx = np.arange(0, n_win, W, dtype=np.int64)
            bg_idx = bg_idx[reg_mask[bg_idx] & (~near_hit[bg_idx])]

            ws_raw = me.window_mean_track(diff_raw, W)
            ws_norm = me.window_mean_track(diff_norm, W)
            reg_indices = np.where(reg_mask)[0]
            gene_hit_blocks.append((hit_starts, bg_idx, ws_raw, ws_norm, reg_indices))

        for mode_name, ws_idx in [("norm_diff", 3), ("raw_diff", 2)]:
            hit_chunks = [b[ws_idx][b[0]] for b in gene_hit_blocks if len(b[0]) > 0]
            bg_chunks = [b[ws_idx][b[1]] for b in gene_hit_blocks if len(b[1]) > 0]
            all_hit_vals = np.concatenate(hit_chunks) if hit_chunks else np.empty(0)
            all_bg_vals = np.concatenate(bg_chunks) if bg_chunks else np.empty(0)
            n_hits = int(len(all_hit_vals))
            n_bg = int(len(all_bg_vals))

            if n_hits == 0 or n_bg == 0:
                rows.append(
                    {
                        "region": region_name,
                        "diff_mode": mode_name,
                        "tf_label": motif.tf_label,
                        "matrix_id": motif.matrix_id,
                        "tf_group": motif.group,
                        "n_genes": len(gene_items),
                        "n_hits": n_hits,
                        "n_bg_windows": n_bg,
                        "hit_mean": float("nan"),
                        "bg_mean": float("nan"),
                        "auroc_kd_gain": float("nan"),
                        "auroc_kd_loss": float("nan"),
                        "mwu_p_gain": float("nan"),
                        "mwu_p_loss": float("nan"),
                        "mwu_p_twosided": float("nan"),
                        "perm_p_gain": float("nan"),
                        "perm_p_loss": float("nan"),
                        "perm_z_score": float("nan"),
                    }
                )
                continue

            mwu_gain = stats.mannwhitneyu(all_hit_vals, all_bg_vals, alternative="greater")
            mwu_loss = stats.mannwhitneyu(all_hit_vals, all_bg_vals, alternative="less")
            mwu_two = stats.mannwhitneyu(all_hit_vals, all_bg_vals, alternative="two-sided")
            auroc_gain = float(mwu_gain.statistic / (float(n_hits) * float(n_bg)))
            auroc_loss = float(1.0 - auroc_gain)

            # Exact circular-shift permutation within each gene's region indices
            obs_sum = float(all_hit_vals.sum())
            perm_sums = np.zeros(n_permutations, dtype=np.float64)
            for b in gene_hit_blocks:
                hs = b[0]
                if len(hs) == 0:
                    continue
                ws = b[ws_idx]
                reg_idx = b[4]
                n_reg = len(reg_idx)
                if n_reg <= 2 * W:
                    perm_sums += ws[hs].sum()
                    continue
                # Map hit positions into contiguous region index space for autocorrelation-preserving circular shift
                local_pos = np.searchsorted(reg_idx, hs)
                shifts = rng.integers(W, max(W + 1, n_reg - W), size=n_permutations)
                shifted_reg = reg_idx[(local_pos[None, :] + shifts[:, None]) % n_reg]
                perm_sums += ws[shifted_reg].sum(axis=1)

            perm_p_gain = float((1 + np.sum(perm_sums >= obs_sum - 1e-12)) / (n_permutations + 1))
            perm_p_loss = float((1 + np.sum(perm_sums <= obs_sum + 1e-12)) / (n_permutations + 1))
            perm_sd = float(perm_sums.std(ddof=1)) if n_permutations > 1 else 0.0
            perm_z = float((obs_sum - float(perm_sums.mean())) / perm_sd) if perm_sd > 1e-12 else 0.0

            rows.append(
                {
                    "region": region_name,
                    "diff_mode": mode_name,
                    "tf_label": motif.tf_label,
                    "matrix_id": motif.matrix_id,
                    "tf_group": motif.group,
                    "n_genes": len(gene_items),
                    "n_hits": n_hits,
                    "n_bg_windows": n_bg,
                    "hit_mean": float(all_hit_vals.mean()),
                    "bg_mean": float(all_bg_vals.mean()),
                    "auroc_kd_gain": round(auroc_gain, 6),
                    "auroc_kd_loss": round(auroc_loss, 6),
                    "mwu_p_gain": float(mwu_gain.pvalue),
                    "mwu_p_loss": float(mwu_loss.pvalue),
                    "mwu_p_twosided": float(mwu_two.pvalue),
                    "perm_p_gain": round(perm_p_gain, 6),
                    "perm_p_loss": round(perm_p_loss, 6),
                    "perm_z_score": round(perm_z, 4),
                }
            )

    return rows


def generate_fig5(
    per_gene_df: pd.DataFrame,
    motif_df: pd.DataFrame,
    locus_item: dict[str, Any],
    motifs: list[me.MotifPWM],
    mirror_stats: dict[str, Any],
    out_path: Path,
) -> None:
    """Generate publication-ready 3-panel Figure 5 (fig5_k562_gata1_cross_modality.png)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.subplots_adjust(wspace=0.30, left=0.055, right=0.985, top=0.87, bottom=0.14)

    colors = {
        "erythroid_down": "#0072B2",     # Okabe-Ito blue
        "constitutive_ctrl": "#888888",  # Neutral gray
        "myeloid_up": "#D55E00",         # Okabe-Ito vermillion
    }
    labels = {
        "erythroid_down": "Erythroid down (n=15)",
        "constitutive_ctrl": "Constitutive ctrl (n=5)",
        "myeloid_up": "Myeloid up (n=10)",
    }

    # --- Panel A: Mirror Log-Compression Law ---
    ax = axes[0]
    for grp in ("erythroid_down", "constitutive_ctrl", "myeloid_up"):
        sub = per_gene_df[per_gene_df["panel_group"] == grp]
        ax.scatter(
            sub["delta_scalar_score"],
            sub["full_l2_ratio"],
            c=colors[grp],
            label=labels[grp],
            s=52,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.axvline(0.0, color="#333333", linestyle=":", linewidth=0.8, alpha=0.6)

    # Label standout biological genes cleanly without overlapping legend or stats box
    annotate_offsets = {
        "KLF1": (6, -3),
        "GYPA": (6, 2),
        "HBA1": (5, 4),
        "HBZ": (6, 4),
        "HBG2": (6, -8),
        "LTB": (5, 5),
        "LST1": (5, -8),
        "AIF1": (-28, 5),
        "CTSC": (-28, -10),
        "UBE2L3": (5, -10),
    }
    for _, r in per_gene_df.iterrows():
        sym = r["gene_symbol"]
        if sym in annotate_offsets:
            dx, dy = annotate_offsets[sym]
            ax.annotate(
                sym,
                (r["delta_scalar_score"], r["full_l2_ratio"]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.6,
                color="#222222",
            )

    rho = mirror_stats["log2_l2_vs_delta_scalar_spearman_r"]
    p_rho = mirror_stats["log2_l2_vs_delta_scalar_spearman_p"]
    p_ery = mirror_stats["erythroid_down_l2_gt_1_wilcoxon_p"]
    p_mye = mirror_stats["myeloid_up_l2_lt_1_wilcoxon_p"]
    obs_rho = mirror_stats["delta_scalar_vs_obs_log2fc_spearman_r"]
    ax.text(
        0.97,
        0.97,
        f"Mirror log-compression:\n"
        f"Spearman ρ = {rho:.3f} (p = {p_rho:.1e})\n"
        f"Erythroid L2>1: p = {p_ery:.1e}\n"
        f"Myeloid L2<1: p = {p_mye:.1e}\n"
        f"AG2 vs Obs LFC: ρ = {obs_rho:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )
    ax.set_xlabel(r"$\Delta$ AG2 scalar score ($\mathrm{GATA1\_KD} - \mathrm{NTC}$)")
    ax.set_ylabel(r"Gradient L2 ratio ($\|g_{\mathrm{GATA1\_KD}}\|_2 / \|g_{\mathrm{NTC}}\|_2$)")
    ax.set_ylim(0.35, max(4.65, float(per_gene_df["full_l2_ratio"].max()) + 0.35))
    ax.set_title("A. Mirror Log-Compression Law (K562 GATA1 KD)", fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right", bbox_to_anchor=(0.99, 0.69))

    # --- Panel B: TF Motif Rewiring AUROC (Distal >2kb Enhancers, L2-normalized norm_diff) ---
    ax = axes[1]
    tf_order = ["GATA1::TAL1", "GATA1", "GATA2", "KLF1", "SPI1", "CEBPA", "CTCF", "SP1"]
    m_ery = motif_df[
        (motif_df["panel_group"] == "erythroid_down")
        & (motif_df["region"] == "distal_gt2kb")
        & (motif_df["diff_mode"] == "norm_diff")
    ].set_index("tf_label")
    m_mye = motif_df[
        (motif_df["panel_group"] == "myeloid_up")
        & (motif_df["region"] == "distal_gt2kb")
        & (motif_df["diff_mode"] == "norm_diff")
    ].set_index("tf_label")

    x = np.arange(len(tf_order))
    w = 0.36
    ery_vals = [float(m_ery.loc[t, "auroc_kd_gain"]) - 0.5 for t in tf_order]
    mye_vals = [float(m_mye.loc[t, "auroc_kd_gain"]) - 0.5 for t in tf_order]

    ax.bar(x - w / 2, ery_vals, width=w, bottom=0.5, color="#0072B2", alpha=0.88, label="Erythroid down (n=15)")
    ax.bar(x + w / 2, mye_vals, width=w, bottom=0.5, color="#D55E00", alpha=0.88, label="Myeloid up (n=10)")
    ax.axhline(0.5, color="#222222", linestyle="--", linewidth=0.9)

    # Significance stars from autocorrelation-preserving circular-shift permutation p-values
    for i, tf in enumerate(tf_order):
        for offset, df_m, val in [(-w / 2, m_ery, ery_vals[i]), (w / 2, m_mye, mye_vals[i])]:
            p_dir = float(df_m.loc[tf, "perm_p_loss"]) if val < 0 else float(df_m.loc[tf, "perm_p_gain"])
            star = "***" if p_dir <= 0.001 else ("**" if p_dir <= 0.01 else ("*" if p_dir <= 0.05 else ""))
            if star:
                y_pos = 0.5 + val + (0.018 if val >= 0 else -0.022)
                ax.text(i + offset, y_pos, star, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#111111")

    ax.set_xticks(x)
    ax.set_xticklabels(tf_order, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel(r"Motif AUROC on L2-norm $\Delta|g|$ ($\mathrm{KD} - \mathrm{NTC}$)")
    ax.set_ylim(0.18, 0.78)
    ax.text(0.02, 0.96, "↑ >0.50: Gain in GATA1 KD\n↓ <0.50: Loss in GATA1 KD\n(* p≤0.05, ** p≤0.01, *** p≤0.001)", transform=ax.transAxes, va="top", fontsize=7.6, color="#333333")
    ax.set_title("B. Distal (>2kb) Enhancer TF Motif Rewiring", fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")

    # --- Panel C: Example Erythroid Target Locus Zoom (+/-2.5 kb around TSS) ---
    ax = axes[2]
    sym = locus_item["gene_symbol"]
    tss = locus_item["tss_pos"]
    codes = locus_item["codes"]
    diff_norm = locus_item["diff_norm"]
    win_r = 2500
    lo = max(0, tss - win_r)
    hi = min(len(diff_norm), tss + win_r)
    rel_bp = np.arange(lo, hi) - tss
    sig = diff_norm[lo:hi]
    # Smooth lightly over 15 bp for crisp visual legibility
    kernel = np.ones(15) / 15.0
    sig_sm = np.convolve(sig, kernel, mode="same")

    ax.fill_between(rel_bp, 0, np.minimum(sig_sm, 0.0), color="#0072B2", alpha=0.80, label="Loss in GATA1 KD (<0)")
    ax.fill_between(rel_bp, 0, np.maximum(sig_sm, 0.0), color="#D55E00", alpha=0.80, label="Gain in GATA1 KD (>0)")
    ax.axhline(0.0, color="#222222", linewidth=0.7)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.8)

    # Mark exact GATA1 and GATA1::TAL1 JASPAR motif hits inside window
    sub_codes = codes[lo:hi]
    y_min, y_max = float(sig_sm.min()), float(sig_sm.max())
    span = max(y_max - y_min, 1e-6)
    ax.set_ylim(y_min - 0.25 * span, y_max + 0.20 * span)
    marker_specs = [
        ("GATA1", "#000000", "v", y_min - 0.10 * span),
        ("GATA1::TAL1", "#CC79A7", "^", y_min - 0.18 * span),
    ]
    for tf_name, col, mk, y_mk in marker_specs:
        m_obj = next((m for m in motifs if m.tf_label == tf_name), None)
        if m_obj is None:
            continue
        bs, bstr, _, _ = me.scan_pwm_vectorized(sub_codes, m_obj)
        hdf = me.call_motif_hits(bs, bstr, m_obj, p_threshold=1e-4)
        if len(hdf) > 0:
            hit_rel = hdf["center"].to_numpy() + lo - tss
            ax.scatter(hit_rel, np.full(len(hit_rel), y_mk), c=col, marker=mk, s=26, label=f"{tf_name} hit (p<1e-4)", zorder=5)

    ax.set_xlabel("Distance from TSS (bp)")
    ax.set_ylabel(r"L2-normalized $\Delta|g|$ ($\mathrm{KD} - \mathrm{NTC}$)")
    ax.set_title(
        f"C. {sym} Locus (obs LFC={locus_item['obs_log2fc']:.2f}, L2={locus_item['full_l2_ratio']:.2f}x)",
        fontweight="bold",
        loc="left",
    )
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved publication figure: {out_path}")


def run_analysis(n_permutations: int = 2000) -> dict[str, Any]:
    """Run strictly training-free cross-modality analysis on cached K562 GATA1 gradients."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    motifs = load_cached_k562_pwms()

    per_gene_rows: list[dict[str, Any]] = []
    gene_items_by_group: dict[str, list[dict[str, Any]]] = {
        "erythroid_down": [],
        "myeloid_up": [],
        "constitutive_ctrl": [],
    }
    all_gene_items: list[dict[str, Any]] = []

    for item in K562_GATA1_PANEL:
        sym = item["gene_symbol"]
        grp = item["panel_group"]
        ntc_npz, ntc_json = cache_paths(sym, "ntc")
        kd_npz, kd_json = cache_paths(sym, "gata1_kd")
        if not (ntc_npz.exists() and kd_npz.exists()):
            raise FileNotFoundError(f"Missing cached gradients for {sym} in {RAW_GRAD_DIR}")

        g_ntc4 = np.load(ntc_npz)["grad4"]
        g_kd4 = np.load(kd_npz)["grad4"]
        m_ntc = json.loads(ntc_json.read_text(encoding="utf-8"))
        m_kd = json.loads(kd_json.read_text(encoding="utf-8"))

        codes = reconstruct_ref_codes_from_grad4(g_ntc4, g_kd4)
        s_ntc = signed_ref_track(g_ntc4)
        s_kd = signed_ref_track(g_kd4)
        tss_pos = compute_tss_offset(m_ntc)
        L = len(s_ntc)
        prox_lo = max(0, tss_pos - 2000)
        prox_hi = min(L, tss_pos + 2000 + 1)
        prox_mask = np.zeros(L, dtype=bool)
        prox_mask[prox_lo:prox_hi] = True
        dist_mask = ~prox_mask

        full_m = compute_region_scale_rewiring(s_ntc, s_kd, "full")
        prox_m = compute_region_scale_rewiring(s_ntc[prox_mask], s_kd[prox_mask], "prox")
        dist_m = compute_region_scale_rewiring(s_ntc[dist_mask], s_kd[dist_mask], "dist")

        diff_raw, diff_norm = me.compute_differential_gradients(g_ntc4, g_kd4, collapse_mode="l2")

        scalar_ntc = float(m_ntc["scalar_score"])
        scalar_kd = float(m_kd["scalar_score"])
        delta_scalar = scalar_kd - scalar_ntc

        row = {
            "gene_symbol": sym,
            "ensembl_id": item["ensembl_id"],
            "panel_group": grp,
            "chromosome": m_ntc["interval_chromosome"],
            "tss_pos": int(tss_pos),
            "obs_ntc_cpm": float(m_ntc["obs_ntc_cpm"]),
            "obs_gata1_kd_cpm": float(m_ntc["obs_gata1_kd_cpm"]),
            "obs_log2fc": float(m_ntc["obs_log2fc"]),
            "scalar_ntc": scalar_ntc,
            "scalar_gata1_kd": scalar_kd,
            "delta_scalar_score": delta_scalar,
            **full_m,
            **prox_m,
            **dist_m,
        }
        per_gene_rows.append(row)
        g_item = {
            "gene_symbol": sym,
            "panel_group": grp,
            "codes": codes,
            "diff_raw": diff_raw,
            "diff_norm": diff_norm,
            "tss_pos": int(tss_pos),
            "obs_log2fc": float(m_ntc["obs_log2fc"]),
            "full_l2_ratio": float(full_m["full_l2_ratio"]),
        }
        gene_items_by_group[grp].append(g_item)
        all_gene_items.append(g_item)

    per_gene_df = pd.DataFrame(per_gene_rows)
    # Keep per-gene raw metrics inside gitignored RAW_GRAD_DIR
    per_gene_df.to_csv(RAW_GRAD_DIR / "per_gene_metrics.csv", index=False)

    # --- (a) Mirror Log-Compression Law statistics ---
    ery = per_gene_df[per_gene_df["panel_group"] == "erythroid_down"]
    mye = per_gene_df[per_gene_df["panel_group"] == "myeloid_up"]
    ctl = per_gene_df[per_gene_df["panel_group"] == "constitutive_ctrl"]

    w_ery_gt1 = stats.wilcoxon(ery["full_l2_ratio"] - 1.0, alternative="greater")
    w_mye_lt1 = stats.wilcoxon(mye["full_l2_ratio"] - 1.0, alternative="less")
    mwu_ery_vs_mye = stats.mannwhitneyu(ery["full_l2_ratio"], mye["full_l2_ratio"], alternative="greater")

    sp_mirror = stats.spearmanr(per_gene_df["full_log2_l2_ratio"], per_gene_df["delta_scalar_score"])
    pr_mirror = stats.pearsonr(per_gene_df["full_log2_l2_ratio"], per_gene_df["delta_scalar_score"])
    sp_obs = stats.spearmanr(per_gene_df["delta_scalar_score"], per_gene_df["obs_log2fc"])
    pr_obs = stats.pearsonr(per_gene_df["delta_scalar_score"], per_gene_df["obs_log2fc"])

    def _grp_stats(df_g: pd.DataFrame) -> dict[str, float]:
        return {
            "n_genes": int(len(df_g)),
            "obs_log2fc_median": round(float(df_g["obs_log2fc"].median()), 4),
            "delta_scalar_median": round(float(df_g["delta_scalar_score"].median()), 5),
            "delta_scalar_mean": round(float(df_g["delta_scalar_score"].mean()), 5),
            "frac_correct_direction_scalar": round(
                float(np.mean(np.sign(df_g["delta_scalar_score"]) == np.sign(df_g["obs_log2fc"]))), 4
            ),
            "full_l2_ratio_median": round(float(df_g["full_l2_ratio"].median()), 4),
            "full_l2_ratio_mean": round(float(df_g["full_l2_ratio"].mean()), 4),
            "full_l2_ratio_iqr": [
                round(float(df_g["full_l2_ratio"].quantile(0.25)), 4),
                round(float(df_g["full_l2_ratio"].quantile(0.75)), 4),
            ],
            "full_cos_signed_median": round(float(df_g["full_cos_signed"].median()), 5),
            "prox_cos_signed_median": round(float(df_g["prox_cos_signed"].median()), 5),
            "dist_cos_signed_median": round(float(df_g["dist_cos_signed"].median()), 5),
            "full_rewire_energy_median": round(float(df_g["full_rewire_energy_frac"].median()), 5),
            "prox_rewire_energy_median": round(float(df_g["prox_rewire_energy_frac"].median()), 5),
            "dist_rewire_energy_median": round(float(df_g["dist_rewire_energy_frac"].median()), 5),
        }

    mirror_stats = {
        "by_group": {
            "erythroid_down": _grp_stats(ery),
            "myeloid_up": _grp_stats(mye),
            "constitutive_ctrl": _grp_stats(ctl),
        },
        "erythroid_down_l2_gt_1_wilcoxon_stat": float(w_ery_gt1.statistic),
        "erythroid_down_l2_gt_1_wilcoxon_p": float(w_ery_gt1.pvalue),
        "erythroid_down_frac_l2_gt_1": round(float((ery["full_l2_ratio"] > 1.0).mean()), 4),
        "myeloid_up_l2_lt_1_wilcoxon_stat": float(w_mye_lt1.statistic),
        "myeloid_up_l2_lt_1_wilcoxon_p": float(w_mye_lt1.pvalue),
        "myeloid_up_frac_l2_lt_1": round(float((mye["full_l2_ratio"] < 1.0).mean()), 4),
        "erythroid_vs_myeloid_l2_mwu_p": float(mwu_ery_vs_mye.pvalue),
        "log2_l2_vs_delta_scalar_spearman_r": round(float(sp_mirror.statistic), 5),
        "log2_l2_vs_delta_scalar_spearman_p": float(sp_mirror.pvalue),
        "log2_l2_vs_delta_scalar_pearson_r": round(float(pr_mirror.statistic), 5),
        "log2_l2_vs_delta_scalar_pearson_p": float(pr_mirror.pvalue),
        "delta_scalar_vs_obs_log2fc_spearman_r": round(float(sp_obs.statistic), 5),
        "delta_scalar_vs_obs_log2fc_spearman_p": float(sp_obs.pvalue),
        "delta_scalar_vs_obs_log2fc_pearson_r": round(float(pr_obs.statistic), 5),
        "delta_scalar_vs_obs_log2fc_pearson_p": float(pr_obs.pvalue),
    }

    # --- (b) Erythroid-vs-Myeloid TF Motif Rewiring ---
    motif_rows: list[dict[str, Any]] = []
    for grp_name, g_items in gene_items_by_group.items():
        for reg_idx, region_name in enumerate(("full", "proximal_2kb", "distal_gt2kb")):
            res_rows = evaluate_pooled_region_motifs(
                gene_items=g_items,
                motifs=motifs,
                region_name=region_name,
                proximal_radius=2000,
                p_threshold=1e-4,
                n_permutations=n_permutations,
                seed=42 + 100 * reg_idx + len(grp_name),
            )
            for rr in res_rows:
                rr["panel_group"] = grp_name
                motif_rows.append(rr)

    motif_df = pd.DataFrame(motif_rows)
    motif_csv = OUT_DIR / "k562_gata1_motif_enrichment.csv"
    motif_df.to_csv(motif_csv, index=False)

    # Extract concise headline motif summaries for JSON
    def _extract_motif_block(grp_name: str, region_name: str, diff_mode: str = "norm_diff") -> dict[str, Any]:
        sub = motif_df[
            (motif_df["panel_group"] == grp_name)
            & (motif_df["region"] == region_name)
            & (motif_df["diff_mode"] == diff_mode)
        ]
        return {
            str(r["tf_label"]): {
                "matrix_id": str(r["matrix_id"]),
                "tf_group": str(r["tf_group"]),
                "n_hits": int(r["n_hits"]),
                "auroc_kd_gain": float(r["auroc_kd_gain"]),
                "auroc_kd_loss": float(r["auroc_kd_loss"]),
                "mwu_p_gain": float(r["mwu_p_gain"]),
                "mwu_p_loss": float(r["mwu_p_loss"]),
                "perm_p_gain": float(r["perm_p_gain"]),
                "perm_p_loss": float(r["perm_p_loss"]),
                "perm_z_score": float(r["perm_z_score"]),
            }
            for _, r in sub.iterrows()
        }

    # Pick the best illustrative erythroid locus for Panel C (canonical erythroid gene with >=1 proximal GATA1 hit
    # and strongest negative differential gradient on proximal GATA1 hits)
    gata1_pwm = next(m for m in motifs if m.tf_label == "GATA1")
    best_locus = gene_items_by_group["erythroid_down"][0]
    best_score_locus = np.inf
    priority_syms = {"GYPA", "HBG2", "HBZ", "GYPB", "KLF1", "HBA1", "HBD", "RHAG", "HEMGN"}
    for gi in gene_items_by_group["erythroid_down"]:
        if gi["gene_symbol"] not in priority_syms:
            continue
        tss = gi["tss_pos"]
        lo = max(0, tss - 2500)
        hi = min(len(gi["codes"]), tss + 2500)
        bs, bstr, _, _ = me.scan_pwm_vectorized(gi["codes"][lo:hi], gata1_pwm)
        hdf = me.call_motif_hits(bs, bstr, gata1_pwm, p_threshold=1e-4)
        if len(hdf) == 0:
            continue
        ws = me.window_mean_track(gi["diff_norm"][lo:hi], gata1_pwm.width)
        mean_hit = float(ws[hdf["start"].to_numpy()].mean())
        if mean_hit < best_score_locus:
            best_score_locus = mean_hit
            best_locus = gi

    fig_path = FIG_DIR / "fig5_k562_gata1_cross_modality.png"
    generate_fig5(per_gene_df, motif_df, best_locus, motifs, mirror_stats, fig_path)

    summary = {
        "experiment": "Pilot 1 Reviewer #2 Stress-Test #2: K562 GATA1 CRISPRi Cross-Modality Generalization",
        "dataset": "ReplogleWeissman2022_K562_essential (k562_encode_cells_subset.h5ad)",
        "conditioning": {
            "ntc_cells": 256,
            "gata1_kd_cells": 108,
            "sampling_seed": 42,
            "sequence_length": 131072,
            "output_type": "SC_GENE_EXPRESSION_DENOISED",
            "n_genes": len(K562_GATA1_PANEL),
            "n_api_calls": len(K562_GATA1_PANEL) * 2,
        },
        "mirror_log_compression": mirror_stats,
        "motif_rewiring_norm_diff": {
            "erythroid_down_proximal_2kb": _extract_motif_block("erythroid_down", "proximal_2kb", "norm_diff"),
            "erythroid_down_distal_gt2kb": _extract_motif_block("erythroid_down", "distal_gt2kb", "norm_diff"),
            "erythroid_down_full": _extract_motif_block("erythroid_down", "full", "norm_diff"),
            "myeloid_up_proximal_2kb": _extract_motif_block("myeloid_up", "proximal_2kb", "norm_diff"),
            "myeloid_up_distal_gt2kb": _extract_motif_block("myeloid_up", "distal_gt2kb", "norm_diff"),
            "myeloid_up_full": _extract_motif_block("myeloid_up", "full", "norm_diff"),
            "constitutive_ctrl_proximal_2kb": _extract_motif_block("constitutive_ctrl", "proximal_2kb", "norm_diff"),
        },
        "panel_c_locus": best_locus["gene_symbol"],
        "outputs": {
            "summary_json": str(OUT_DIR / "k562_gata1_cross_modality_summary.json"),
            "motif_csv": str(motif_csv),
            "figure_png": str(fig_path),
            "raw_gradients_dir_gitignored": str(RAW_GRAD_DIR),
        },
    }

    out_json = OUT_DIR / "k562_gata1_cross_modality_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print clean executive summary
    print("\n=== K562 GATA1 CRISPRi Cross-Modality Summary ===")
    for g_name, g_st in mirror_stats["by_group"].items():
        print(
            f"  {g_name:18s} (n={g_st['n_genes']:2d}): obs_LFC_med={g_st['obs_log2fc_median']:+.2f}, "
            f"dScalar_med={g_st['delta_scalar_median']:+.4f} (dir_acc={100*g_st['frac_correct_direction_scalar']:.1f}%), "
            f"L2_ratio_med={g_st['full_l2_ratio_median']:.4f}, "
            f"cos_full={g_st['full_cos_signed_median']:.4f}, cos_prox={g_st['prox_cos_signed_median']:.4f}, "
            f"rewire_prox={100*g_st['prox_rewire_energy_median']:.2f}%"
        )
    print(
        f"  Mirror law: log2(L2_ratio) vs dScalar: Spearman rho={mirror_stats['log2_l2_vs_delta_scalar_spearman_r']:.4f} "
        f"(p={mirror_stats['log2_l2_vs_delta_scalar_spearman_p']:.2e}), "
        f"Pearson r={mirror_stats['log2_l2_vs_delta_scalar_pearson_r']:.4f}"
    )
    print(
        f"  Erythroid L2>1 Wilcoxon p={mirror_stats['erythroid_down_l2_gt_1_wilcoxon_p']:.2e} "
        f"({100*mirror_stats['erythroid_down_frac_l2_gt_1']:.0f}% > 1); "
        f"Myeloid L2<1 Wilcoxon p={mirror_stats['myeloid_up_l2_lt_1_wilcoxon_p']:.2e} "
        f"({100*mirror_stats['myeloid_up_frac_l2_lt_1']:.0f}% < 1)"
    )
    print(
        f"  AG2 dScalar vs Obs K562 GATA1 KD log2FC: Spearman rho={mirror_stats['delta_scalar_vs_obs_log2fc_spearman_r']:.4f} "
        f"(p={mirror_stats['delta_scalar_vs_obs_log2fc_spearman_p']:.2e})"
    )

    for blk_name in ("erythroid_down_proximal_2kb", "erythroid_down_distal_gt2kb", "myeloid_up_proximal_2kb", "myeloid_up_distal_gt2kb"):
        print(f"\n  Motif rewiring [{blk_name}] (norm_diff = kd - ntc):")
        for tf, st in summary["motif_rewiring_norm_diff"][blk_name].items():
            print(
                f"    {tf:12s} ({st['tf_group']:9s}, hits={st['n_hits']:4d}): "
                f"AUROC_gain={st['auroc_kd_gain']:.4f} (loss={st['auroc_kd_loss']:.4f}), "
                f"mwu_p_loss={st['mwu_p_loss']:.2e}, mwu_p_gain={st['mwu_p_gain']:.2e}, "
                f"perm_p_loss={st['perm_p_loss']:.4f}, perm_p_gain={st['perm_p_gain']:.4f}, z={st['perm_z_score']:+.2f}"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-pwms", action="store_true", help="Fetch missing JASPAR PWMs.")
    parser.add_argument("--run-api", action="store_true", help="Run 60 AlphaGenome 2 API calls.")
    parser.add_argument("--analyze", action="store_true", help="Run local analysis & generate Fig 5.")
    parser.add_argument("--n-permutations", type=int, default=2000)
    args = parser.parse_args()

    run_all = not (args.fetch_pwms or args.run_api or args.analyze)
    if run_all or args.fetch_pwms:
        fetch_k562_jaspar_pwms()
    if run_all or args.run_api:
        cond_ntc, cond_gata1, panel_df = build_conditioning_and_panel_stats()
        run_api_gradients(cond_ntc, cond_gata1, panel_df)
    if run_all or args.analyze:
        run_analysis(n_permutations=args.n_permutations)


if __name__ == "__main__":
    main()

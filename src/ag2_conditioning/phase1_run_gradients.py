"""Pilot 1 Phase 1: Resumable AlphaGenome 2 Gradient Acquisition Across Experimental Arms.

Supports:
  - Arm A (`A`): Matched Full — all Arm A genes (155), 256-cell cross-donor ctrl vs. stim
    conditioning (`cd14_cond_ctrl_256.h5ad` vs `cd14_cond_stim_256.h5ad`), ALL_FOLDS.
  - Arm B (`B`): Target-Gene Holdout (mirroring He et al.) — drops ALL Arm A analysis gene
    columns from both `cond_ctrl` and `cond_stim` AnnData before conditioning, ALL_FOLDS.
  - Arm C (`C`): Leakage Control — deterministic 30-gene stratified subset (15 ISGs incl.
    canonical 5 + 10 constitutive + 5 downregulated) under `ModelVersion.FOLD_1`.
  - Arm D (`D_donor`): Single-Donor Conditioning Sensitivity — deterministic 15-gene subset
    (5 canonical ISGs + 5 constitutive + 5 downregulated) conditioned on 256 ctrl vs. 256 stim
    cells from single donors `1015` and `1256` (`D_donor_1015`, `D_donor_1256`), ALL_FOLDS.

Each gradient call is atomically cached to:
  results/cache/phase1_gradients/{arm}/{gene_symbol}_{cond}.npz   (key: `grad4`, float32 [131072, 4])
  results/cache/phase1_gradients/{arm}/{gene_symbol}_{cond}.json  (scalar_score, interval, metadata)
API batch latency and error logs are appended to:
  results/raw/phase1_gradients_api_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
DATA_DIR = ROOT / "data" / "gse96583"
ASSETS_DIR = ROOT / "data" / "ag2_phase1_assets"
ARM_A_PANEL = ASSETS_DIR / "arm_a_gene_panel.parquet"
DONOR_COND_DIR = ASSETS_DIR / "donor_conditioning"
CACHE_ROOT = ROOT / "results" / "cache" / "phase1_gradients"
API_LOG_PATH = ROOT / "results" / "raw" / "phase1_gradients_api_log.jsonl"

SINGLE_DONORS = ("1015", "1256")


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def verify_anndata_contract(adata: ad.AnnData, label: str, max_cells: int = 256) -> None:
    if adata.n_obs > max_cells:
        raise ValueError(f"{label} has {adata.n_obs} cells > {max_cells}")
    if not all(str(v).startswith("ENSG") for v in adata.var_names):
        raise ValueError(f"{label}.var_names must all start with ENSG")
    X = adata.X
    vals = X.data if hasattr(X, "data") else np.asarray(X).ravel()
    if not (np.all(vals == np.floor(vals)) and np.all(vals >= 0)):
        raise ValueError(f"{label}.X must contain non-negative integer UMI counts")


def build_or_load_single_donor_conditioning(donor_id: str, n_cells: int = 256) -> tuple[ad.AnnData, ad.AnnData]:
    """Deterministically sample 256 ctrl and 256 stim cells from a single donor and cache as h5ad."""
    DONOR_COND_DIR.mkdir(parents=True, exist_ok=True)
    ctrl_path = DONOR_COND_DIR / f"cd14_donor_{donor_id}_ctrl_{n_cells}.h5ad"
    stim_path = DONOR_COND_DIR / f"cd14_donor_{donor_id}_stim_{n_cells}.h5ad"

    if ctrl_path.exists() and stim_path.exists():
        c_ad = ad.read_h5ad(ctrl_path)
        s_ad = ad.read_h5ad(stim_path)
        verify_anndata_contract(c_ad, f"donor_{donor_id}_ctrl", max_cells=n_cells)
        verify_anndata_contract(s_ad, f"donor_{donor_id}_stim", max_cells=n_cells)
        return c_ad, s_ad

    all_cd14 = ad.read_h5ad(DATA_DIR / "cd14_monocytes_singlets_all.h5ad")
    ind_str = all_cd14.obs["ind"].astype(str).values
    stim_str = all_cd14.obs["stim"].astype(str).values

    seed_base = int(donor_id)
    rng_c = np.random.default_rng(seed_base * 10 + 1)
    rng_s = np.random.default_rng(seed_base * 10 + 2)

    c_pool = np.where((ind_str == donor_id) & (stim_str == "ctrl"))[0]
    s_pool = np.where((ind_str == donor_id) & (stim_str == "stim"))[0]
    if len(c_pool) < n_cells or len(s_pool) < n_cells:
        raise ValueError(
            f"Donor {donor_id} has insufficient cells for n={n_cells}: ctrl={len(c_pool)}, stim={len(s_pool)}"
        )

    c_idx = np.sort(rng_c.choice(c_pool, size=n_cells, replace=False))
    s_idx = np.sort(rng_s.choice(s_pool, size=n_cells, replace=False))

    c_ad = all_cd14[c_idx].copy()
    s_ad = all_cd14[s_idx].copy()
    verify_anndata_contract(c_ad, f"donor_{donor_id}_ctrl", max_cells=n_cells)
    verify_anndata_contract(s_ad, f"donor_{donor_id}_stim", max_cells=n_cells)

    c_ad.write_h5ad(ctrl_path)
    s_ad.write_h5ad(stim_path)
    return c_ad, s_ad


def build_holdout_conditioning(
    cond_ctrl: ad.AnnData,
    cond_stim: ad.AnnData,
    drop_ensembl_ids: set[str],
) -> tuple[ad.AnnData, ad.AnnData]:
    """Drop all Arm A analysis gene columns from both ctrl and stim conditioning AnnData."""
    keep_c = ~cond_ctrl.var_names.astype(str).isin(drop_ensembl_ids)
    keep_s = ~cond_stim.var_names.astype(str).isin(drop_ensembl_ids)
    c_hold = cond_ctrl[:, keep_c].copy()
    s_hold = cond_stim[:, keep_s].copy()
    assert len(set(c_hold.var_names) & drop_ensembl_ids) == 0
    assert len(set(s_hold.var_names) & drop_ensembl_ids) == 0
    verify_anndata_contract(c_hold, "cond_ctrl_holdout", max_cells=256)
    verify_anndata_contract(s_hold, "cond_stim_holdout", max_cells=256)
    return c_hold, s_hold


def append_log(record: dict[str, Any]) -> None:
    API_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record_with_ts = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}
    with open(API_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record_with_ts) + "\n")


def cache_paths(arm_name: str, gene_symbol: str, cond: str) -> tuple[Path, Path]:
    arm_dir = CACHE_ROOT / arm_name
    safe_sym = sanitize_name(gene_symbol)
    return arm_dir / f"{safe_sym}_{cond}.npz", arm_dir / f"{safe_sym}_{cond}.json"


def save_gradient_item(
    arm_name: str,
    gene_row: pd.Series,
    cond: str,
    biosample_name: str,
    model_version_name: str,
    n_cond_cells: int,
    n_cond_genes: int,
    donor_subset: str | None,
    grad_out: Any,
) -> None:
    npz_path, meta_path = cache_paths(arm_name, str(gene_row["gene_symbol"]), cond)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(grad_out.gradients, dtype=np.float32)
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, grad4=arr)
    tmp_npz.replace(npz_path)

    iv = grad_out.interval
    tg = grad_out.target_gene
    meta = {
        "arm": arm_name,
        "gene_symbol": str(gene_row["gene_symbol"]),
        "ensembl_id_requested": str(gene_row["ensembl_id"]),
        "panel_group": str(gene_row["panel_group"]),
        "condition": cond,
        "biosample_name": biosample_name,
        "model_version": model_version_name,
        "output_type": str(getattr(grad_out.output_type, "name", grad_out.output_type)),
        "scalar_score": float(grad_out.scalar_score),
        "gradients_shape": list(arr.shape),
        "gradients_dtype": str(arr.dtype),
        "interval_chromosome": str(iv.chromosome),
        "interval_start": int(iv.start),
        "interval_end": int(iv.end),
        "interval_width": int(iv.width),
        "gene_id_returned": str(tg.gene_id) if tg is not None else "",
        "gene_name_returned": str(tg.gene_name) if tg is not None else "",
        "target_gene_start": int(tg.interval.start) if (tg is not None and tg.interval is not None) else None,
        "target_gene_end": int(tg.interval.end) if (tg is not None and tg.interval is not None) else None,
        "target_gene_strand": str(tg.interval.strand) if (tg is not None and tg.interval is not None) else "",
        "target_gene_type": str(tg.gene_type) if tg is not None else "",
        "n_cond_cells": int(n_cond_cells),
        "n_cond_genes": int(n_cond_genes),
        "donor_subset": donor_subset,
    }
    tmp_meta = meta_path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)


def run_arm_spec(
    arm_name: str,
    genes_df: pd.DataFrame,
    cond_ctrl: ad.AnnData,
    cond_stim: ad.AnnData,
    ctrl_label: str,
    stim_label: str,
    model_version_name: str,
    donor_subset: str | None,
    batch_size: int,
    max_workers: int,
    dry_run: bool,
    api_key: str | None,
) -> dict[str, Any]:
    """Execute or dry-run one experimental arm with per-call caching and batch checkpointing."""
    pending: list[tuple[pd.Series, str]] = []
    n_cached = 0
    for _, row in genes_df.iterrows():
        for cond in ("ctrl", "stim"):
            npz_p, meta_p = cache_paths(arm_name, str(row["gene_symbol"]), cond)
            if npz_p.exists() and meta_p.exists() and npz_p.stat().st_size > 0:
                n_cached += 1
            else:
                pending.append((row, cond))

    total_calls = len(genes_df) * 2
    print(
        f"[Arm {arm_name}] genes={len(genes_df)}, total_calls={total_calls}, "
        f"cached={n_cached}, pending={len(pending)}, model={model_version_name}, "
        f"cond_ctrl={cond_ctrl.shape}, cond_stim={cond_stim.shape}"
    )

    if dry_run or len(pending) == 0:
        return {
            "arm": arm_name,
            "n_genes": int(len(genes_df)),
            "total_calls": int(total_calls),
            "cached": int(n_cached),
            "pending": int(len(pending)),
            "executed": 0,
            "failed": 0,
        }

    if not api_key:
        raise RuntimeError("ALPHAGENOME_API_KEY is not set in environment or .env")

    from alphagenome.models.v2 import dna_client

    mv = getattr(dna_client.ModelVersion, model_version_name)
    client = dna_client.create(api_key, model_version=mv)

    executed = 0
    failed = 0
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        gene_ids_req = [str(r["ensembl_id"]) for r, _ in chunk]
        conds_req = [cond_ctrl if c == "ctrl" else cond_stim for _, c in chunk]
        names_req = [ctrl_label if c == "ctrl" else stim_label for _, c in chunk]

        t0 = time.perf_counter()
        try:
            outputs = client.predict_interval_gradients_batch(
                gene_ids=gene_ids_req,
                requested_output=dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED,
                sequence_length=dna_client.SEQUENCE_LENGTH_100KB,
                cell_conditionings=conds_req,
                cell_condition_names=names_req,
                progress_bar=True,
                max_workers=max_workers,
            )
            elapsed = time.perf_counter() - t0
            for (row, cond), out in zip(chunk, outputs):
                cond_ad = cond_ctrl if cond == "ctrl" else cond_stim
                bname = ctrl_label if cond == "ctrl" else stim_label
                save_gradient_item(
                    arm_name=arm_name,
                    gene_row=row,
                    cond=cond,
                    biosample_name=bname,
                    model_version_name=model_version_name,
                    n_cond_cells=cond_ad.n_obs,
                    n_cond_genes=cond_ad.n_vars,
                    donor_subset=donor_subset,
                    grad_out=out,
                )
                executed += 1
            append_log(
                {
                    "arm": arm_name,
                    "model_version": model_version_name,
                    "status": "ok",
                    "batch_start": start,
                    "n_requests": len(chunk),
                    "latency_sec": round(elapsed, 3),
                    "genes": [f"{r['gene_symbol']}:{c}" for r, c in chunk],
                }
            )
        except Exception as batch_exc:
            elapsed = time.perf_counter() - t0
            print(f"  [WARN] Batch failed ({batch_exc}); falling back to per-request calls for chunk of {len(chunk)}")
            append_log(
                {
                    "arm": arm_name,
                    "model_version": model_version_name,
                    "status": "batch_error_fallback",
                    "batch_start": start,
                    "n_requests": len(chunk),
                    "latency_sec": round(elapsed, 3),
                    "error": repr(batch_exc),
                }
            )
            for row, cond in chunk:
                cond_ad = cond_ctrl if cond == "ctrl" else cond_stim
                bname = ctrl_label if cond == "ctrl" else stim_label
                t1 = time.perf_counter()
                try:
                    out_list = client.predict_interval_gradients_batch(
                        gene_ids=[str(row["ensembl_id"])],
                        requested_output=dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED,
                        sequence_length=dna_client.SEQUENCE_LENGTH_100KB,
                        cell_conditionings=[cond_ad],
                        cell_condition_names=[bname],
                        progress_bar=False,
                        max_workers=1,
                    )
                    save_gradient_item(
                        arm_name=arm_name,
                        gene_row=row,
                        cond=cond,
                        biosample_name=bname,
                        model_version_name=model_version_name,
                        n_cond_cells=cond_ad.n_obs,
                        n_cond_genes=cond_ad.n_vars,
                        donor_subset=donor_subset,
                        grad_out=out_list[0],
                    )
                    executed += 1
                except Exception as item_exc:
                    failed += 1
                    print(f"  [ERROR] {arm_name} {row['gene_symbol']} ({row['ensembl_id']}) {cond}: {item_exc}")
                    append_log(
                        {
                            "arm": arm_name,
                            "model_version": model_version_name,
                            "status": "item_error",
                            "gene_symbol": str(row["gene_symbol"]),
                            "ensembl_id": str(row["ensembl_id"]),
                            "condition": cond,
                            "latency_sec": round(time.perf_counter() - t1, 3),
                            "error": repr(item_exc),
                        }
                    )

    return {
        "arm": arm_name,
        "n_genes": int(len(genes_df)),
        "total_calls": int(total_calls),
        "cached": int(n_cached),
        "pending": int(len(pending)),
        "executed": int(executed),
        "failed": int(failed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pilot 1 Phase 1 AlphaGenome 2 gradient arms.")
    parser.add_argument(
        "--arm",
        choices=["A", "B", "C", "D_donor", "all"],
        required=True,
        help="Experimental arm to run.",
    )
    parser.add_argument("--batch-size", type=int, default=20, help="Requests per batch checkpoint (default 20).")
    parser.add_argument("--max-workers", type=int, default=5, help="Parallel gRPC workers (default 5).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of genes (for smoke tests).")
    parser.add_argument("--dry-run", action="store_true", help="Plan and check cache without calling AlphaGenome API.")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / ".env")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")

    panel = pd.read_parquet(ARM_A_PANEL)
    if panel["gene_symbol"].nunique() != len(panel):
        raise ValueError("Arm A panel contains duplicate gene_symbol entries; cannot key cache solely by symbol")

    cond_ctrl = ad.read_h5ad(DATA_DIR / "cd14_cond_ctrl_256.h5ad")
    cond_stim = ad.read_h5ad(DATA_DIR / "cd14_cond_stim_256.h5ad")
    verify_anndata_contract(cond_ctrl, "cd14_cond_ctrl_256", max_cells=256)
    verify_anndata_contract(cond_stim, "cd14_cond_stim_256", max_cells=256)

    arms_to_run = ["A", "B", "C", "D_donor"] if args.arm == "all" else [args.arm]
    summaries: list[dict[str, Any]] = []

    for arm in arms_to_run:
        if arm == "A":
            gdf = panel.head(args.limit) if args.limit else panel
            summaries.append(
                run_arm_spec(
                    arm_name="A",
                    genes_df=gdf,
                    cond_ctrl=cond_ctrl,
                    cond_stim=cond_stim,
                    ctrl_label="cd14_ctrl",
                    stim_label="cd14_stim",
                    model_version_name="ALL_FOLDS",
                    donor_subset=None,
                    batch_size=args.batch_size,
                    max_workers=args.max_workers,
                    dry_run=args.dry_run,
                    api_key=api_key,
                )
            )
        elif arm == "B":
            gdf = panel.head(args.limit) if args.limit else panel
            arm_a_ids = set(panel["ensembl_id"].astype(str).tolist())
            c_hold, s_hold = build_holdout_conditioning(cond_ctrl, cond_stim, arm_a_ids)
            summaries.append(
                run_arm_spec(
                    arm_name="B",
                    genes_df=gdf,
                    cond_ctrl=c_hold,
                    cond_stim=s_hold,
                    ctrl_label="cd14_ctrl_holdout",
                    stim_label="cd14_stim_holdout",
                    model_version_name="ALL_FOLDS",
                    donor_subset=None,
                    batch_size=args.batch_size,
                    max_workers=args.max_workers,
                    dry_run=args.dry_run,
                    api_key=api_key,
                )
            )
        elif arm == "C":
            gdf = panel[panel["in_arm_c_30"]].reset_index(drop=True)
            if args.limit:
                gdf = gdf.head(args.limit)
            summaries.append(
                run_arm_spec(
                    arm_name="C",
                    genes_df=gdf,
                    cond_ctrl=cond_ctrl,
                    cond_stim=cond_stim,
                    ctrl_label="cd14_ctrl_fold1",
                    stim_label="cd14_stim_fold1",
                    model_version_name="FOLD_1",
                    donor_subset=None,
                    batch_size=args.batch_size,
                    max_workers=args.max_workers,
                    dry_run=args.dry_run,
                    api_key=api_key,
                )
            )
        elif arm == "D_donor":
            gdf = panel[panel["in_arm_d_15"]].reset_index(drop=True)
            if args.limit:
                gdf = gdf.head(args.limit)
            for donor_id in SINGLE_DONORS:
                d_ctrl, d_stim = build_or_load_single_donor_conditioning(donor_id, n_cells=256)
                summaries.append(
                    run_arm_spec(
                        arm_name=f"D_donor_{donor_id}",
                        genes_df=gdf,
                        cond_ctrl=d_ctrl,
                        cond_stim=d_stim,
                        ctrl_label=f"cd14_d{donor_id}_ctrl",
                        stim_label=f"cd14_d{donor_id}_stim",
                        model_version_name="ALL_FOLDS",
                        donor_subset=donor_id,
                        batch_size=args.batch_size,
                        max_workers=args.max_workers,
                        dry_run=args.dry_run,
                        api_key=api_key,
                    )
                )

    print("\n=== Phase 1 Gradient Runner Summary ===")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

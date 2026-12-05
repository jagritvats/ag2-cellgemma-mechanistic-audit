"""Pilot 1 Phase 1: Paired ctrl vs. stim AlphaGenome 2 `score_variant` Runner for Monocyte reQTLs.

Runs paired `score_variants` (`cd14_cond_ctrl_256.h5ad` vs `cd14_cond_stim_256.h5ad`)
using `GeneMaskLFCScorer(requested_output=OutputType.SC_GENE_EXPRESSION_DENOISED,
aggregation_type=AggregationType.DIFF_SUM)` across every `PIP >= 0.5` monocyte
response-eQTL (default `--mode reqtl`: 70 unique targets; or `--mode all_pip50`:
134 unique targets) overlapping our Arm A 131,072-bp gene windows.

Caching & Resumability:
  - Per-variant paired raw outputs (all genes in interval + target gene extracted) are
    atomically cached under:
      results/raw/phase1_score_variant/{arm}/{ensembl_id}__{variant}.json
  - Aggregated paired table is written to:
      results/raw/phase1_score_variant/{arm}_{mode}_paired_scores.parquet
  - Batch latency/error log is appended to:
      results/raw/phase1_score_variant_api_log.jsonl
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
TARGETS_PARQUET = ASSETS_DIR / "arm_a_score_variant_targets.parquet"
GRAD_CACHE_ROOT = ROOT / "results" / "cache" / "phase1_gradients"
OUT_ROOT = ROOT / "results" / "raw" / "phase1_score_variant"
API_LOG_PATH = ROOT / "results" / "raw" / "phase1_score_variant_api_log.jsonl"

WINDOW_SIZE = 131_072


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def append_log(record: dict[str, Any]) -> None:
    API_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(API_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}) + "\n")


def variant_cache_path(arm_name: str, ensembl_id: str, variant_str: str) -> Path:
    return OUT_ROOT / arm_name / f"{sanitize_name(ensembl_id)}__{sanitize_name(variant_str)}.json"


def resolve_scoring_interval(
    row: pd.Series,
    panel_by_id: dict[str, pd.Series],
    arm_name: str,
) -> tuple[str, int, int, str]:
    """Select an exact 131,072-bp interval containing both target gene and variant.

    Prefers the exact interval returned by AG2 in `phase1_gradients/{arm}` if already cached
    (so gradients and score_variant use identical coordinates), then the Arm A gene panel
    TSS-centered window, and falls back to variant-centered 131,072-bp window if the variant
    sits outside or too close to the edge.
    """
    chrom = str(row["var_chromosome"])
    pos_0 = int(row["var_pos"]) - 1
    ref_len = len(str(row["ref_allele"]))
    alt_len = len(str(row["alt_allele"]))
    margin = max(ref_len, alt_len) + 8

    # 1. Prefer cached AG2 gradient interval if available
    gene_sym = sanitize_name(str(row["gene_symbol"]))
    grad_meta_p = GRAD_CACHE_ROOT / arm_name / f"{gene_sym}_ctrl.json"
    if grad_meta_p.exists():
        gm = json.loads(grad_meta_p.read_text(encoding="utf-8"))
        g_chr = str(gm["interval_chromosome"])
        g_start = int(gm["interval_start"])
        g_end = int(gm["interval_end"])
        if g_chr == chrom and (g_end - g_start) == WINDOW_SIZE and (g_start + margin <= pos_0 < g_end - margin):
            return g_chr, g_start, g_end, "ag2_gradient_interval"

    # 2. Next prefer Arm A gene TSS-centered window
    ensg = str(row["ensembl_id"])
    if ensg in panel_by_id:
        prow = panel_by_id[ensg]
        w_start = int(prow["window_start"])
        w_end = int(prow["window_end"])
        if str(prow["chromosome"]) == chrom and (w_end - w_start) == WINDOW_SIZE and (w_start + margin <= pos_0 < w_end - margin):
            return chrom, w_start, w_end, "panel_tss_window"

    # 3. Fallback: variant-centered 131,072-bp window
    v_start = max(0, pos_0 - WINDOW_SIZE // 2)
    return chrom, v_start, v_start + WINDOW_SIZE, "variant_centered_fallback"


def extract_target_gene_score(
    tidy_df: pd.DataFrame | None,
    ensembl_id: str,
    gene_symbol: str,
) -> dict[str, Any]:
    """Extract target gene raw_score (and quantile_score if present) from tidy_scores output."""
    if tidy_df is None or tidy_df.empty:
        return {
            "found": False,
            "raw_score": float("nan"),
            "quantile_score": float("nan"),
            "gene_id_matched": "",
            "gene_name_matched": "",
            "n_genes_in_interval": 0,
        }

    ensg_clean = tidy_df["gene_id"].astype(str).str.split(".").str[0]
    match = tidy_df[ensg_clean == ensembl_id]
    if match.empty and "gene_name" in tidy_df.columns:
        match = tidy_df[tidy_df["gene_name"].astype(str) == gene_symbol]

    if match.empty:
        return {
            "found": False,
            "raw_score": float("nan"),
            "quantile_score": float("nan"),
            "gene_id_matched": "",
            "gene_name_matched": "",
            "n_genes_in_interval": int(len(tidy_df)),
        }

    # If multiple rows match (rare), take first or mean; verify consistent
    r0 = match.iloc[0]
    raw_val = float(r0["raw_score"]) if "raw_score" in match.columns else float("nan")
    q_val = (
        float(r0["quantile_score"])
        if ("quantile_score" in match.columns and pd.notna(r0["quantile_score"]))
        else float("nan")
    )
    return {
        "found": True,
        "raw_score": raw_val,
        "quantile_score": q_val,
        "gene_id_matched": str(r0.get("gene_id", "")),
        "gene_name_matched": str(r0.get("gene_name", "")),
        "n_genes_in_interval": int(len(tidy_df)),
    }


def rebuild_paired_parquet(arm_name: str, mode: str, targets_df: pd.DataFrame) -> Path | None:
    """Aggregate all cached per-variant JSON results for `targets_df` into a clean Parquet table."""
    rows: list[dict[str, Any]] = []
    for _, row in targets_df.iterrows():
        cpath = variant_cache_path(arm_name, str(row["ensembl_id"]), str(row["variant"]))
        if not cpath.exists():
            continue
        rec = json.loads(cpath.read_text(encoding="utf-8"))
        ctrl_s = rec["ctrl"]["raw_score"]
        stim_s = rec["stim"]["raw_score"]
        delta_s = (
            float(stim_s - ctrl_s)
            if (ctrl_s is not None and stim_s is not None and np.isfinite(ctrl_s) and np.isfinite(stim_s))
            else float("nan")
        )
        rows.append(
            {
                **row.to_dict(),
                "arm": arm_name,
                "scored_interval_chr": rec["interval"]["chromosome"],
                "scored_interval_start": rec["interval"]["start"],
                "scored_interval_end": rec["interval"]["end"],
                "interval_source": rec["interval"]["source"],
                "ctrl_found": bool(rec["ctrl"]["found"]),
                "stim_found": bool(rec["stim"]["found"]),
                "score_ctrl": ctrl_s,
                "score_stim": stim_s,
                "delta_score_variant": delta_s,
                "abs_score_ctrl": abs(ctrl_s) if np.isfinite(ctrl_s) else float("nan"),
                "abs_score_stim": abs(stim_s) if np.isfinite(stim_s) else float("nan"),
                "ratio_abs_score_stim_to_ctrl": (
                    float(abs(stim_s) / abs(ctrl_s))
                    if (np.isfinite(ctrl_s) and np.isfinite(stim_s) and abs(ctrl_s) > 1e-12)
                    else float("nan")
                ),
                "quantile_ctrl": rec["ctrl"]["quantile_score"],
                "quantile_stim": rec["stim"]["quantile_score"],
                "n_genes_in_interval": rec["ctrl"]["n_genes_in_interval"],
            }
        )

    if not rows:
        return None
    out_df = pd.DataFrame(rows)
    out_path = OUT_ROOT / f"{arm_name}_{mode}_paired_scores.parquet"
    out_df.to_parquet(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired ctrl vs stim AG2 score_variant on monocyte reQTLs.")
    parser.add_argument("--arm", choices=["A", "B"], default="A", help="Conditioning arm (A=full, B=target-gene holdout).")
    parser.add_argument(
        "--mode",
        choices=["reqtl", "all_pip50"],
        default="reqtl",
        help="Target set: reqtl (70 IFN/viral PIP>=0.5 reQTLs) or all_pip50 (134 all PIP>=0.5 eQTLs).",
    )
    parser.add_argument("--snv-only", action="store_true", help="Restrict to single-nucleotide variants only.")
    parser.add_argument("--batch-size", type=int, default=16, help="Paired variants per batch checkpoint (default 16 = 32 calls).")
    parser.add_argument("--max-workers", type=int, default=5, help="Parallel gRPC workers (default 5).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of targets (smoke test).")
    parser.add_argument("--dry-run", action="store_true", help="Report cached vs pending calls without calling API.")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / ".env")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")

    panel = pd.read_parquet(ARM_A_PANEL)
    panel_by_id = {str(r["ensembl_id"]): r for _, r in panel.iterrows()}
    targets = pd.read_parquet(TARGETS_PARQUET)

    if args.mode == "reqtl":
        targets = targets[targets["is_ifn_viral_reqtl_pip50"]].reset_index(drop=True)
    if args.snv_only:
        targets = targets[targets["is_snv"]].reset_index(drop=True)
    if args.limit is not None:
        targets = targets.head(args.limit).reset_index(drop=True)

    pending_rows: list[pd.Series] = []
    n_cached = 0
    for _, row in targets.iterrows():
        cpath = variant_cache_path(args.arm, str(row["ensembl_id"]), str(row["variant"]))
        if cpath.exists() and cpath.stat().st_size > 0:
            n_cached += 1
        else:
            pending_rows.append(row)

    print(
        f"[score_variant Arm {args.arm} | mode={args.mode}] targets={len(targets)} "
        f"(total_calls={len(targets) * 2}), cached={n_cached}, pending={len(pending_rows)} "
        f"({len(pending_rows) * 2} API calls)"
    )

    if args.dry_run or len(pending_rows) == 0:
        out_p = rebuild_paired_parquet(args.arm, args.mode, targets)
        if out_p:
            print(f"Aggregated cached scores -> {out_p}")
        return

    if not api_key:
        raise RuntimeError("ALPHAGENOME_API_KEY is not set in environment or .env")

    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    cond_ctrl = ad.read_h5ad(DATA_DIR / "cd14_cond_ctrl_256.h5ad")
    cond_stim = ad.read_h5ad(DATA_DIR / "cd14_cond_stim_256.h5ad")
    ctrl_name, stim_name = "cd14_ctrl", "cd14_stim"

    if args.arm == "B":
        arm_a_ids = set(panel["ensembl_id"].astype(str).tolist())
        cond_ctrl = cond_ctrl[:, ~cond_ctrl.var_names.astype(str).isin(arm_a_ids)].copy()
        cond_stim = cond_stim[:, ~cond_stim.var_names.astype(str).isin(arm_a_ids)].copy()
        ctrl_name, stim_name = "cd14_ctrl_holdout", "cd14_stim_holdout"

    client = dna_client.create(api_key)
    scorer = variant_scorers.RECOMMENDED_VARIANT_SCORERS["SC_GENE_EXPRESSION_DENOISED"]

    executed = 0
    failed = 0
    (OUT_ROOT / args.arm).mkdir(parents=True, exist_ok=True)

    for start in range(0, len(pending_rows), args.batch_size):
        chunk = pending_rows[start : start + args.batch_size]
        intervals_req = []
        variants_req = []
        conds_req = []
        names_req = []
        meta_per_pair: list[tuple[pd.Series, tuple[str, int, int, str]]] = []

        for row in chunk:
            iv_tuple = resolve_scoring_interval(row, panel_by_id, args.arm)
            iv = genome.Interval(chromosome=iv_tuple[0], start=iv_tuple[1], end=iv_tuple[2])
            var = genome.Variant(
                chromosome=str(row["var_chromosome"]),
                position=int(row["var_pos"]),
                reference_bases=str(row["ref_allele"]),
                alternate_bases=str(row["alt_allele"]),
                name=str(row.get("rsid") or row["variant"]),
            )
            meta_per_pair.append((row, iv_tuple))
            intervals_req.extend([iv, iv])
            variants_req.extend([var, var])
            conds_req.extend([cond_ctrl, cond_stim])
            names_req.extend([ctrl_name, stim_name])

        t0 = time.perf_counter()
        try:
            batch_res = client.score_variants(
                intervals=intervals_req,
                variants=variants_req,
                variant_scorers=[scorer],
                cell_conditionings=conds_req,
                cell_condition_names=names_req,
                progress_bar=True,
                max_workers=args.max_workers,
            )
            elapsed = time.perf_counter() - t0
            for idx_pair, (row, iv_tuple) in enumerate(meta_per_pair):
                res_ctrl = batch_res[2 * idx_pair]
                res_stim = batch_res[2 * idx_pair + 1]
                tidy_c = variant_scorers.tidy_scores(res_ctrl, match_gene_strand=False)
                tidy_s = variant_scorers.tidy_scores(res_stim, match_gene_strand=False)

                ensg = str(row["ensembl_id"])
                sym = str(row["gene_symbol"])
                rec = {
                    "arm": args.arm,
                    "ensembl_id": ensg,
                    "gene_symbol": sym,
                    "variant": str(row["variant"]),
                    "rsid": str(row.get("rsid") or ""),
                    "scorer": str(scorer),
                    "interval": {
                        "chromosome": iv_tuple[0],
                        "start": iv_tuple[1],
                        "end": iv_tuple[2],
                        "source": iv_tuple[3],
                    },
                    "ctrl": extract_target_gene_score(tidy_c, ensg, sym),
                    "stim": extract_target_gene_score(tidy_s, ensg, sym),
                    "all_interval_genes_ctrl": (
                        tidy_c[["gene_id", "gene_name", "raw_score"]].to_dict(orient="records")
                        if (tidy_c is not None and not tidy_c.empty)
                        else []
                    ),
                    "all_interval_genes_stim": (
                        tidy_s[["gene_id", "gene_name", "raw_score"]].to_dict(orient="records")
                        if (tidy_s is not None and not tidy_s.empty)
                        else []
                    ),
                }
                cpath = variant_cache_path(args.arm, ensg, str(row["variant"]))
                tmp = cpath.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                tmp.replace(cpath)
                executed += 1

            append_log(
                {
                    "arm": args.arm,
                    "mode": args.mode,
                    "status": "ok",
                    "n_pairs": len(chunk),
                    "n_calls": len(chunk) * 2,
                    "latency_sec": round(elapsed, 3),
                }
            )
        except Exception as batch_exc:
            elapsed = time.perf_counter() - t0
            print(f"  [WARN] score_variants batch failed ({batch_exc}); retrying pair-by-pair")
            append_log(
                {
                    "arm": args.arm,
                    "mode": args.mode,
                    "status": "batch_error_fallback",
                    "n_pairs": len(chunk),
                    "latency_sec": round(elapsed, 3),
                    "error": repr(batch_exc),
                }
            )
            for row, iv_tuple in meta_per_pair:
                t1 = time.perf_counter()
                try:
                    iv = genome.Interval(chromosome=iv_tuple[0], start=iv_tuple[1], end=iv_tuple[2])
                    var = genome.Variant(
                        chromosome=str(row["var_chromosome"]),
                        position=int(row["var_pos"]),
                        reference_bases=str(row["ref_allele"]),
                        alternate_bases=str(row["alt_allele"]),
                        name=str(row.get("rsid") or row["variant"]),
                    )
                    res_c = client.score_variant(
                        interval=iv,
                        variant=var,
                        variant_scorers=[scorer],
                        cell_conditioning=cond_ctrl,
                        cell_condition_name=ctrl_name,
                    )
                    res_s = client.score_variant(
                        interval=iv,
                        variant=var,
                        variant_scorers=[scorer],
                        cell_conditioning=cond_stim,
                        cell_condition_name=stim_name,
                    )
                    tidy_c = variant_scorers.tidy_scores(res_c, match_gene_strand=False)
                    tidy_s = variant_scorers.tidy_scores(res_s, match_gene_strand=False)
                    ensg = str(row["ensembl_id"])
                    sym = str(row["gene_symbol"])
                    rec = {
                        "arm": args.arm,
                        "ensembl_id": ensg,
                        "gene_symbol": sym,
                        "variant": str(row["variant"]),
                        "rsid": str(row.get("rsid") or ""),
                        "scorer": str(scorer),
                        "interval": {
                            "chromosome": iv_tuple[0],
                            "start": iv_tuple[1],
                            "end": iv_tuple[2],
                            "source": iv_tuple[3],
                        },
                        "ctrl": extract_target_gene_score(tidy_c, ensg, sym),
                        "stim": extract_target_gene_score(tidy_s, ensg, sym),
                        "all_interval_genes_ctrl": (
                            tidy_c[["gene_id", "gene_name", "raw_score"]].to_dict(orient="records")
                            if (tidy_c is not None and not tidy_c.empty)
                            else []
                        ),
                        "all_interval_genes_stim": (
                            tidy_s[["gene_id", "gene_name", "raw_score"]].to_dict(orient="records")
                            if (tidy_s is not None and not tidy_s.empty)
                            else []
                        ),
                    }
                    cpath = variant_cache_path(args.arm, ensg, str(row["variant"]))
                    tmp = cpath.with_suffix(".tmp.json")
                    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    tmp.replace(cpath)
                    executed += 1
                except Exception as item_exc:
                    failed += 1
                    print(f"  [ERROR] {row['gene_symbol']} {row['variant']}: {item_exc}")
                    append_log(
                        {
                            "arm": args.arm,
                            "mode": args.mode,
                            "status": "item_error",
                            "ensembl_id": str(row["ensembl_id"]),
                            "variant": str(row["variant"]),
                            "latency_sec": round(time.perf_counter() - t1, 3),
                            "error": repr(item_exc),
                        }
                    )

    out_p = rebuild_paired_parquet(args.arm, args.mode, targets)
    print(f"\nCompleted score_variant: executed={executed}, failed={failed}, output={out_p}")


if __name__ == "__main__":
    main()

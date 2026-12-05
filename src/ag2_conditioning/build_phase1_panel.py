"""Phase 1 Preparation Step 1: Build the 135-gene IFN-beta monocyte analysis panel.

Selects from held-out Kang et al. (2018) GSE96583 CD14+ monocyte evaluation splits:
  - 80 strongly induced ISGs (including canonical ISG15, IFIT1, MX1, OAS1, CXCL10),
    ranked by held-out eval_log2fc_cpm1 with eval_stim_cpm >= 20 and eval_stim_umi >= 50.
  - 35 constitutive/housekeeping monocyte null-control genes with eval_ctrl_cpm >= 100,
    eval_stim_cpm >= 100, |eval_log2fc_cpm1| < 0.12, ranked by low donor-level variance
    across the 8 held-out eval donors.
  - 20 strongly downregulated monocyte genes with eval_ctrl_cpm >= 50 and
    eval_ctrl_umi >= 100, ranked by most negative eval_log2fc_cpm1.

Fetches canonical GRCh38 coordinates (chromosome, strand, canonical TSS, median TSS)
via the Ensembl REST API (POST /lookup/id with expand=1), filters to primary nuclear
chromosomes (chr1-22, chrX, chrY) with valid Ensembl GRCh38 records, and computes exact
131,072-bp (TSS +/- 65,536 bp) windows matching AlphaGenome 2 SEQUENCE_LENGTH_100KB.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import requests

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
LFC_PARQUET = ROOT / "results" / "ag2_phase0" / "cd14_eval_pseudobulk_lfc.parquet"
ALL_SINGLETS_H5AD = ROOT / "data" / "gse96583" / "cd14_monocytes_singlets_all.h5ad"
EVAL_CTRL_H5AD = ROOT / "data" / "gse96583" / "cd14_eval_ctrl.h5ad"
EVAL_STIM_H5AD = ROOT / "data" / "gse96583" / "cd14_eval_stim.h5ad"
OUT_DIR = ROOT / "data" / "ag2_phase1_assets"

CANONICAL_5_ISGS = ["ISG15", "IFIT1", "MX1", "OAS1", "CXCL10"]
N_ISG = 80
N_CONSTITUTIVE = 35
N_DOWNREGULATED = 20

WINDOW_SIZE = 131_072
HALF_WINDOW = WINDOW_SIZE // 2  # 65,536 bp

PRIMARY_NUCLEAR_CHROMS = {str(i) for i in range(1, 23)} | {"X", "Y"}
ENSEMBL_LOOKUP_URL = "https://rest.ensembl.org/lookup/id"


def compute_donor_eval_stats(
    eval_ctrl: ad.AnnData,
    eval_stim: ad.AnnData,
    all_singlets: ad.AnnData,
) -> pd.DataFrame:
    """Compute per-gene donor-level expression and stability stats across the 8 eval donors."""
    assert list(eval_ctrl.var_names) == list(eval_stim.var_names) == list(all_singlets.var_names)
    assert set(eval_ctrl.obs_names).issubset(set(all_singlets.obs_names))
    assert set(eval_stim.obs_names).issubset(set(all_singlets.obs_names))

    donors_ctrl = sorted(eval_ctrl.obs["ind"].astype(str).unique().tolist())
    donors_stim = sorted(eval_stim.obs["ind"].astype(str).unique().tolist())
    assert donors_ctrl == donors_stim, f"Donor mismatch: {donors_ctrl} vs {donors_stim}"
    donors = donors_ctrl
    n_genes = eval_ctrl.n_vars

    ctrl_cpm_mat = np.zeros((len(donors), n_genes), dtype=np.float64)
    stim_cpm_mat = np.zeros((len(donors), n_genes), dtype=np.float64)

    for i, donor in enumerate(donors):
        c_mask = eval_ctrl.obs["ind"].astype(str).values == donor
        s_mask = eval_stim.obs["ind"].astype(str).values == donor
        c_sum = np.asarray(eval_ctrl.X[c_mask].sum(axis=0)).ravel().astype(np.float64)
        s_sum = np.asarray(eval_stim.X[s_mask].sum(axis=0)).ravel().astype(np.float64)
        ctrl_cpm_mat[i] = c_sum / max(c_sum.sum(), 1.0) * 1e6
        stim_cpm_mat[i] = s_sum / max(s_sum.sum(), 1.0) * 1e6

    ctrl_log2cpm = np.log2(ctrl_cpm_mat + 1.0)
    stim_log2cpm = np.log2(stim_cpm_mat + 1.0)
    donor_lfc = stim_log2cpm - ctrl_log2cpm

    ctrl_sd = ctrl_log2cpm.std(axis=0, ddof=1)
    stim_sd = stim_log2cpm.std(axis=0, ddof=1)
    lfc_mean = donor_lfc.mean(axis=0)
    lfc_sd = donor_lfc.std(axis=0, ddof=1)
    donor_var_rms = np.sqrt((ctrl_sd**2 + stim_sd**2 + lfc_sd**2) / 3.0)

    # Also compute overall fraction of cells expressing the gene in all_singlets (ctrl vs stim)
    all_ctrl_mask = all_singlets.obs["stim"].astype(str).values == "ctrl"
    all_stim_mask = all_singlets.obs["stim"].astype(str).values == "stim"
    pct_ctrl = np.asarray((all_singlets.X[all_ctrl_mask] > 0).mean(axis=0)).ravel().astype(np.float64)
    pct_stim = np.asarray((all_singlets.X[all_stim_mask] > 0).mean(axis=0)).ravel().astype(np.float64)

    return pd.DataFrame(
        {
            "ensembl_id": eval_ctrl.var_names.astype(str).values,
            "n_eval_donors": len(donors),
            "donor_ctrl_log2cpm_sd": ctrl_sd,
            "donor_stim_log2cpm_sd": stim_sd,
            "donor_lfc_mean": lfc_mean,
            "donor_lfc_sd": lfc_sd,
            "donor_var_rms": donor_var_rms,
            "pct_cells_ctrl": pct_ctrl,
            "pct_cells_stim": pct_stim,
        }
    )


def fetch_ensembl_grch38_batch(
    ensembl_ids: list[str],
    cache_path: Path,
    batch_size: int = 200,
    expand: int = 0,
) -> dict[str, Any]:
    """Fetch GRCh38 gene or transcript metadata via Ensembl REST POST /lookup/id."""
    cached: dict[str, Any] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    missing = [gid for gid in ensembl_ids if gid not in cached]
    if missing:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "ag2-cellgemma-phase1/0.1",
        }
        session = requests.Session()

        def _fetch_chunk(chunk: list[str]) -> dict[str, Any]:
            payload: dict[str, Any] = {"ids": chunk}
            if expand:
                payload["expand"] = 1
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    resp = session.post(
                        ENSEMBL_LOOKUP_URL,
                        headers=headers,
                        json=payload,
                        timeout=60,
                    )
                    if resp.status_code == 429:
                        wait = float(resp.headers.get("Retry-After", "2"))
                        time.sleep(wait)
                        continue
                    if resp.status_code >= 500 and len(chunk) > 1:
                        mid = len(chunk) // 2
                        out = _fetch_chunk(chunk[:mid])
                        out.update(_fetch_chunk(chunk[mid:]))
                        return out
                    resp.raise_for_status()
                    data = resp.json()
                    return {gid: data.get(gid) for gid in chunk}
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"Ensembl REST API lookup failed after retries: {last_err}")

        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            res = _fetch_chunk(chunk)
            cached.update(res)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            if start + batch_size < len(missing):
                time.sleep(0.25)

    return {gid: cached.get(gid) for gid in ensembl_ids}


def parse_ensembl_record(
    record: dict[str, Any] | None,
    canonical_tx_record: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Extract canonical GRCh38 primary-nuclear coordinates and TSS from Ensembl gene + transcript records."""
    if not record or not isinstance(record, dict):
        return None
    if record.get("object_type") != "Gene":
        return None
    if record.get("assembly_name") != "GRCh38":
        return None

    seq_region = str(record.get("seq_region_name", ""))
    if seq_region not in PRIMARY_NUCLEAR_CHROMS:
        return None

    gene_start = int(record["start"])
    gene_end = int(record["end"])
    strand_int = int(record["strand"])
    if strand_int not in (1, -1):
        return None

    canonical_tx_id = str(record.get("canonical_transcript") or "")
    gene_tss = gene_start if strand_int == 1 else gene_end

    if canonical_tx_record and isinstance(canonical_tx_record, dict):
        tx_strand = int(canonical_tx_record.get("strand", strand_int))
        canonical_tss = int(canonical_tx_record["start"]) if tx_strand == 1 else int(canonical_tx_record["end"])
        tss_source = "canonical_transcript"
    else:
        canonical_tss = gene_tss
        tss_source = "gene_boundary_fallback"

    # 131,072-bp window centered at canonical TSS (TSS +/- 65,536 bp)
    win_start = max(0, canonical_tss - HALF_WINDOW)
    win_end = win_start + WINDOW_SIZE

    return {
        "chromosome": f"chr{seq_region}",
        "seq_region_name": seq_region,
        "strand": "+" if strand_int == 1 else "-",
        "strand_int": strand_int,
        "gene_start": gene_start,
        "gene_end": gene_end,
        "canonical_transcript": canonical_tx_id,
        "gene_boundary_tss": gene_tss,
        "canonical_tss": canonical_tss,
        "tss": canonical_tss,
        "tss_source": tss_source,
        "window_start": win_start,
        "window_end": win_end,
        "window_size": win_end - win_start,
        "biotype": str(record.get("biotype", "")),
        "ensembl_display_name": str(record.get("display_name", "")),
        "assembly_name": str(record.get("assembly_name", "")),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lfc_df = pd.read_parquet(LFC_PARQUET)
    all_singlets = ad.read_h5ad(ALL_SINGLETS_H5AD)
    eval_ctrl = ad.read_h5ad(EVAL_CTRL_H5AD)
    eval_stim = ad.read_h5ad(EVAL_STIM_H5AD)

    donor_stats = compute_donor_eval_stats(eval_ctrl, eval_stim, all_singlets)
    merged = lfc_df.merge(donor_stats, on="ensembl_id", how="inner")
    assert len(merged) == len(lfc_df), "Row count mismatch after merging donor stats"

    # Valid unique ENSG IDs
    merged = merged[merged["ensembl_id"].astype(str).str.startswith("ENSG")].drop_duplicates(
        subset=["ensembl_id"], keep="first"
    )

    # Candidate pools (oversampled before GRCh38 primary-assembly validation)
    isg_pool = (
        merged[(merged["eval_stim_cpm"] >= 20.0) & (merged["eval_stim_umi"] >= 50.0)]
        .sort_values(["eval_log2fc_cpm1", "eval_stim_cpm"], ascending=[False, False])
        .head(140)
        .copy()
    )
    const_pool = (
        merged[
            (merged["eval_ctrl_cpm"] >= 100.0)
            & (merged["eval_stim_cpm"] >= 100.0)
            & (merged["eval_log2fc_cpm1"].abs() < 0.12)
        ]
        .sort_values(["donor_var_rms", "donor_lfc_sd"], ascending=[True, True])
        .copy()
    )
    down_pool = (
        merged[(merged["eval_ctrl_cpm"] >= 50.0) & (merged["eval_ctrl_umi"] >= 100.0)]
        .sort_values(["eval_log2fc_cpm1", "eval_ctrl_cpm"], ascending=[True, False])
        .head(60)
        .copy()
    )

    candidate_ids = list(
        dict.fromkeys(
            isg_pool["ensembl_id"].tolist()
            + const_pool["ensembl_id"].tolist()
            + down_pool["ensembl_id"].tolist()
        )
    )
    print(
        f"Candidate pools: ISG={len(isg_pool)}, constitutive={len(const_pool)}, "
        f"downregulated={len(down_pool)}, unique_total={len(candidate_ids)}"
    )

    gene_cache_path = OUT_DIR / "ensembl_grch38_gene_lookup_cache.json"
    tx_cache_path = OUT_DIR / "ensembl_grch38_tx_lookup_cache.json"
    raw_ensembl = fetch_ensembl_grch38_batch(candidate_ids, cache_path=gene_cache_path, batch_size=200, expand=0)

    # First pass: validate GRCh38 primary nuclear assembly genes
    prelim_valid: dict[str, dict[str, Any]] = {}
    dropped_reasons: dict[str, str] = {}
    for gid, rec in raw_ensembl.items():
        parsed = parse_ensembl_record(rec, canonical_tx_record=None)
        if parsed is None:
            if not rec:
                dropped_reasons[gid] = "not_found_in_ensembl_grch38"
            else:
                dropped_reasons[gid] = f"excluded_region_or_type:{rec.get('seq_region_name')}/{rec.get('object_type')}"
        else:
            prelim_valid[gid] = parsed

    print(f"Resolved to GRCh38 primary nuclear assembly: {len(prelim_valid)} / {len(candidate_ids)}")
    if dropped_reasons:
        print(f"Excluded {len(dropped_reasons)} candidate IDs (e.g. retired/MT/patch): {list(dropped_reasons.items())[:10]}")

    # Select exact target counts with strict non-overlap
    selected_ids: set[str] = set()

    def pick_group(pool: pd.DataFrame, target_n: int, group_name: str, must_include_symbols: list[str] | None = None) -> pd.DataFrame:
        valid = pool[pool["ensembl_id"].isin(prelim_valid) & ~pool["ensembl_id"].isin(selected_ids)].copy()
        chosen = valid.head(target_n).copy()
        if must_include_symbols:
            for sym in must_include_symbols:
                if sym not in set(chosen["gene_symbol"]):
                    match = valid[valid["gene_symbol"] == sym]
                    if match.empty:
                        raise RuntimeError(f"Mandatory gene {sym} missing from valid {group_name} pool!")
                    chosen = pd.concat([chosen.iloc[:-1], match.head(1)], axis=0)
        if len(chosen) != target_n:
            raise RuntimeError(f"Expected {target_n} genes for {group_name}, got {len(chosen)}")
        chosen["panel_group"] = group_name
        chosen["group_rank"] = np.arange(1, len(chosen) + 1, dtype=int)
        selected_ids.update(chosen["ensembl_id"].tolist())
        return chosen

    isg_sel = pick_group(isg_pool, N_ISG, "isg_up", must_include_symbols=CANONICAL_5_ISGS)
    const_sel = pick_group(const_pool, N_CONSTITUTIVE, "constitutive_ctrl")
    down_sel = pick_group(down_pool, N_DOWNREGULATED, "downregulated")

    panel = pd.concat([isg_sel, const_sel, down_sel], axis=0, ignore_index=True)
    panel["is_canonical_5_isg"] = panel["gene_symbol"].isin(CANONICAL_5_ISGS)

    # Step 2: Fetch exact canonical transcript coordinates (TSS) for all 135 selected genes
    tx_id_by_gene: dict[str, str] = {}
    for gid in panel["ensembl_id"]:
        tx_full = str(raw_ensembl[gid].get("canonical_transcript") or "")
        if tx_full:
            tx_id_by_gene[gid] = tx_full.split(".")[0]
    tx_ids = list(dict.fromkeys(tx_id_by_gene.values()))
    raw_tx = fetch_ensembl_grch38_batch(tx_ids, cache_path=tx_cache_path, batch_size=75, expand=0)

    coord_rows = []
    for gid in panel["ensembl_id"]:
        tx_rec = raw_tx.get(tx_id_by_gene.get(gid, ""))
        parsed = parse_ensembl_record(raw_ensembl[gid], canonical_tx_record=tx_rec)
        assert parsed is not None
        coord_rows.append({"ensembl_id": gid, **parsed})

    coord_df = pd.DataFrame(coord_rows)
    panel = panel.merge(coord_df, on="ensembl_id", how="left")

    # Sanity checks
    assert len(panel) == N_ISG + N_CONSTITUTIVE + N_DOWNREGULATED == 135
    assert panel["ensembl_id"].nunique() == 135
    assert panel["is_canonical_5_isg"].sum() == 5
    assert (panel["window_size"] == WINDOW_SIZE).all()
    assert panel["chromosome"].str.startswith("chr").all()

    parquet_path = OUT_DIR / "phase1_gene_panel.parquet"
    csv_path = OUT_DIR / "phase1_gene_panel.csv"
    summary_path = OUT_DIR / "phase1_gene_panel_summary.json"

    panel.to_parquet(parquet_path, index=False)
    panel.to_csv(csv_path, index=False)

    summary = {
        "n_total_genes": int(len(panel)),
        "group_counts": panel["panel_group"].value_counts().to_dict(),
        "window_size_bp": WINDOW_SIZE,
        "half_window_bp": HALF_WINDOW,
        "assembly": "GRCh38",
        "tss_definition": "ensembl_canonical_transcript_tss (with gene_boundary_tss stored alongside)",
        "tss_source_counts": panel["tss_source"].value_counts().to_dict(),
        "canonical_5_isgs": panel[panel["is_canonical_5_isg"]][
            [
                "ensembl_id",
                "gene_symbol",
                "ensembl_display_name",
                "chromosome",
                "strand",
                "canonical_transcript",
                "canonical_tss",
                "gene_boundary_tss",
                "window_start",
                "window_end",
                "eval_log2fc_cpm1",
                "group_rank",
            ]
        ].to_dict(orient="records"),
        "group_stats": {
            grp: {
                "n": int(len(sub)),
                "eval_log2fc_min": float(sub["eval_log2fc_cpm1"].min()),
                "eval_log2fc_median": float(sub["eval_log2fc_cpm1"].median()),
                "eval_log2fc_max": float(sub["eval_log2fc_cpm1"].max()),
                "eval_ctrl_cpm_median": float(sub["eval_ctrl_cpm"].median()),
                "eval_stim_cpm_median": float(sub["eval_stim_cpm"].median()),
                "donor_var_rms_median": float(sub["donor_var_rms"].median()),
                "donor_var_rms_max": float(sub["donor_var_rms"].max()),
                "biotypes": sub["biotype"].value_counts().to_dict(),
            }
            for grp, sub in panel.groupby("panel_group", sort=False)
        },
        "n_candidates_queried_ensembl": len(candidate_ids),
        "n_candidates_excluded_ensembl": len(dropped_reasons),
        "excluded_candidate_examples": dict(list(dropped_reasons.items())[:25]),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 1 Gene Panel Summary ===")
    print(json.dumps(summary["group_stats"], indent=2))
    print("\nCanonical 5 ISGs:")
    for row in summary["canonical_5_isgs"]:
        print(
            f"  {row['gene_symbol']:6s} ({row['ensembl_id']}) {row['chromosome']}:{row['window_start']}-{row['window_end']} "
            f"({row['strand']}) TSS={row['canonical_tss']} LFC={row['eval_log2fc_cpm1']:.3f} rank={row['group_rank']}"
        )
    print(f"\nSaved:\n  {parquet_path}\n  {csv_path}\n  {summary_path}")


if __name__ == "__main__":
    main()

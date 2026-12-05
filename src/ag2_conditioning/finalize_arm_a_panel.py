"""Pilot 1 Phase 1: Response-eQTL coverage audit & finalized Arm A gene + reQTL panels.

Scans all 17 eQTL Catalogue SuSiE fine-mapped monocyte/macrophage datasets on
E:\\research\\ag2_cellgemma_data\\eqtl_catalogue_susie\\ for high-confidence
(PIP >= 0.5) IFN/viral stimulus-specific response-eQTLs (paired naive PIP < 0.1)
overlapping expressed CD14+ monocyte genes (eval_ctrl_cpm >= 5 or eval_stim_cpm >= 5):
  1. Verifies exact coverage of our existing 135-gene Phase 1 panel.
  2. Identifies top missing expressed monocyte IFN response-eQTL target genes whose
     PIP >= 0.5 IFN/viral reQTL falls strictly within +/-65,536 bp of canonical GRCh38 TSS,
     and appends up to 20 genes as a clearly tagged `reqtl_extra` stratum -> 155 Arm A genes.
  3. Tags deterministic Arm C (30-gene stratified FOLD_1 leakage-control subset:
     15 ISGs including canonical 5 + 10 constitutive + 5 downregulated) and
     Arm D_donor (15-gene single-donor sensitivity subset: 5 canonical ISGs +
     5 constitutive + 5 downregulated).
  4. Saves:
       - data/ag2_phase1_assets/arm_a_gene_panel.parquet (+ .csv + _summary.json)
       - data/ag2_phase1_assets/arm_a_reqtls.parquet (+ _summary.json)
       - data/ag2_phase1_assets/arm_a_score_variant_targets.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ag2_conditioning.build_phase1_panel import (
    ALL_SINGLETS_H5AD,
    CANONICAL_5_ISGS,
    EVAL_CTRL_H5AD,
    EVAL_STIM_H5AD,
    LFC_PARQUET,
    WINDOW_SIZE,
    compute_donor_eval_stats,
    fetch_ensembl_grch38_batch,
    parse_ensembl_record,
)
from ag2_conditioning.fetch_monocyte_eqtls import parse_variant_coords

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
ASSETS_DIR = ROOT / "data" / "ag2_phase1_assets"
PHASE1_PANEL_PARQUET = ASSETS_DIR / "phase1_gene_panel.parquet"
SELECTED_META_TSV = ASSETS_DIR / "eqtl_catalogue_selected_datasets.tsv"
RAW_EQTL_DIR = Path(r"E:\research\ag2_cellgemma_data\eqtl_catalogue_susie")

N_EXTRA_REQTL_GENES = 20
IFN_VIRAL_CLASSES = ("ifn_stim", "ifn_viral_stim")


def main() -> None:
    panel_135 = pd.read_parquet(PHASE1_PANEL_PARQUET)
    lfc_df = pd.read_parquet(LFC_PARQUET)
    sel_meta = pd.read_csv(SELECTED_META_TSV, sep="\t")

    existing_ids = set(panel_135["ensembl_id"].astype(str).tolist())
    expr_df = lfc_df[(lfc_df["eval_ctrl_cpm"] >= 5.0) | (lfc_df["eval_stim_cpm"] >= 5.0)].copy()
    expr_ids = set(expr_df["ensembl_id"].astype(str).tolist())

    print(f"Existing Phase 1 panel: {len(panel_135)} genes")
    print(f"Expressed CD14+ monocyte genes (ctrl or stim CPM >= 5): {len(expr_ids)}")

    # 1. Scan all 17 datasets for paired naive max PIP/beta and IFN/viral PIP>=0.5 hits
    naive_var_max: dict[tuple[str, str, str], tuple[float, float]] = {}  # (study, gene, var) -> (max_pip, beta)
    stim_pip50_chunks: list[pd.DataFrame] = []

    for _, m in sel_meta.iterrows():
        ds_id = str(m["dataset_id"])
        st = str(m["study_label"])
        cc = str(m["condition_class"])
        p_file = RAW_EQTL_DIR / f"{ds_id}.credible_sets.tsv.gz"
        df = pd.read_csv(
            p_file,
            sep="\t",
            usecols=["gene_id", "variant", "rsid", "pip", "beta", "se", "pvalue", "cs_id", "cs_size"],
            low_memory=False,
        )
        df["ensembl_id"] = df["gene_id"].astype(str).str.split(".").str[0]
        df = df[df["ensembl_id"].isin(expr_ids)]
        if cc == "naive":
            for g, v, p, b in zip(df["ensembl_id"], df["variant"], df["pip"], df["beta"]):
                k = (st, str(g), str(v))
                pf = float(p)
                if k not in naive_var_max or pf > naive_var_max[k][0]:
                    naive_var_max[k] = (pf, float(b))
        elif cc in IFN_VIRAL_CLASSES:
            sub = df[pd.to_numeric(df["pip"], errors="coerce") >= 0.5].copy()
            if len(sub):
                sub["study_label"] = st
                sub["dataset_id"] = ds_id
                sub["sample_group"] = str(m["sample_group"])
                sub["condition_class"] = cc
                stim_pip50_chunks.append(sub)

    all_stim_pip50 = pd.concat(stim_pip50_chunks, ignore_index=True)
    all_stim_pip50["paired_naive_pip"] = [
        naive_var_max.get((s, g, v), (0.0, np.nan))[0]
        for s, g, v in zip(all_stim_pip50["study_label"], all_stim_pip50["ensembl_id"], all_stim_pip50["variant"])
    ]
    req_1mb = all_stim_pip50[all_stim_pip50["paired_naive_pip"] < 0.1].copy()
    req_1mb = req_1mb.merge(lfc_df, on="ensembl_id", how="left")

    # Candidates NOT already in the 135-gene panel, strongly expressed & IFN-induced (or strong monocyte expression)
    miss = req_1mb[~req_1mb["ensembl_id"].isin(existing_ids)].copy()
    miss_genes = (
        miss.groupby(["ensembl_id", "gene_symbol", "eval_ctrl_cpm", "eval_stim_cpm", "eval_log2fc_cpm1"])
        .agg(
            n_reqtl_rows=("variant", "size"),
            n_unique_vars=("variant", "nunique"),
            n_studies=("study_label", "nunique"),
            max_pip=("pip", "max"),
            studies=("study_label", lambda s: ",".join(sorted(set(s)))),
        )
        .reset_index()
    )
    # Prioritize IFN-induced monocyte genes (eval_stim_cpm >= 20, eval_log2fc_cpm1 >= 1.5) ranked by LFC then PIP
    cand_pool = (
        miss_genes[(miss_genes["eval_stim_cpm"] >= 20.0) & (miss_genes["eval_log2fc_cpm1"] >= 1.5)]
        .sort_values(["eval_log2fc_cpm1", "n_studies", "max_pip"], ascending=[False, False, False])
        .head(60)
        .copy()
    )
    print(f"Missing IFN-induced (LFC>=1.5, stim_cpm>=20) reQTL candidate pool: {len(cand_pool)} genes")

    # 2. Fetch GRCh38 gene + canonical transcript TSS via Ensembl REST API (reusing caches)
    gene_cache_path = ASSETS_DIR / "ensembl_grch38_gene_lookup_cache.json"
    tx_cache_path = ASSETS_DIR / "ensembl_grch38_tx_lookup_cache.json"
    cand_ids = cand_pool["ensembl_id"].tolist()
    raw_genes = fetch_ensembl_grch38_batch(cand_ids, cache_path=gene_cache_path, batch_size=100, expand=0)

    tx_id_by_gene: dict[str, str] = {}
    for gid in cand_ids:
        rec = raw_genes.get(gid)
        if rec and rec.get("canonical_transcript"):
            tx_id_by_gene[gid] = str(rec["canonical_transcript"]).split(".")[0]
    raw_tx = fetch_ensembl_grch38_batch(
        list(dict.fromkeys(tx_id_by_gene.values())),
        cache_path=tx_cache_path,
        batch_size=75,
        expand=0,
    )

    parsed_extra: dict[str, dict[str, Any]] = {}
    for gid in cand_ids:
        parsed = parse_ensembl_record(raw_genes.get(gid), canonical_tx_record=raw_tx.get(tx_id_by_gene.get(gid, "")))
        if parsed is not None and parsed["biotype"] == "protein_coding":
            parsed_extra[gid] = parsed

    # Verify which candidate genes actually have >= 1 PIP>=0.5 IFN/viral reQTL strictly inside +/-65,536 bp!
    miss_cand = miss[miss["ensembl_id"].isin(parsed_extra)].copy()
    coords_c = parse_variant_coords(miss_cand["variant"])
    miss_cand = pd.concat([miss_cand, coords_c], axis=1)
    extra_coord_df = pd.DataFrame([{"ensembl_id": gid, **parsed_extra[gid]} for gid in parsed_extra])
    miss_cand = miss_cand.merge(
        extra_coord_df[["ensembl_id", "chromosome", "window_start", "window_end", "canonical_tss"]],
        on="ensembl_id",
        how="inner",
    )
    in_win_c = (
        (miss_cand["var_chromosome"] == miss_cand["chromosome"])
        & miss_cand["var_pos"].notna()
        & (miss_cand["var_pos"] >= miss_cand["window_start"])
        & (miss_cand["var_pos"] <= miss_cand["window_end"])
    )
    miss_in_win = miss_cand[in_win_c].copy()
    valid_extra_ids = set(miss_in_win["ensembl_id"].unique().tolist())
    print(f"Candidates with >=1 PIP>=0.5 IFN/viral reQTL strictly within +/-65.5kb: {len(valid_extra_ids)} / {len(cand_pool)}")

    chosen_extra = (
        cand_pool[cand_pool["ensembl_id"].isin(valid_extra_ids)]
        .head(N_EXTRA_REQTL_GENES)
        .copy()
    )
    print(f"Selected {len(chosen_extra)} reqtl_extra genes:")
    for _, r in chosen_extra.iterrows():
        print(
            f"  {r['gene_symbol']:10s} ({r['ensembl_id']}) LFC={r['eval_log2fc_cpm1']:5.2f} "
            f"stim_cpm={r['eval_stim_cpm']:7.1f} max_pip={r['max_pip']:.3f} [{r['studies']}]"
        )

    # Compute donor eval stats for chosen_extra so schema matches panel_135 100%
    all_singlets = ad.read_h5ad(ALL_SINGLETS_H5AD)
    eval_ctrl = ad.read_h5ad(EVAL_CTRL_H5AD)
    eval_stim = ad.read_h5ad(EVAL_STIM_H5AD)
    donor_stats = compute_donor_eval_stats(eval_ctrl, eval_stim, all_singlets)

    extra_rows = lfc_df[lfc_df["ensembl_id"].isin(chosen_extra["ensembl_id"])].merge(
        donor_stats, on="ensembl_id", how="inner"
    )
    # Preserve chosen_extra ranking order
    order_map = {gid: i + 1 for i, gid in enumerate(chosen_extra["ensembl_id"].tolist())}
    extra_rows["group_rank"] = extra_rows["ensembl_id"].map(order_map).astype(int)
    extra_rows = extra_rows.sort_values("group_rank").reset_index(drop=True)
    extra_rows["panel_group"] = "reqtl_extra"
    extra_rows["is_canonical_5_isg"] = False
    extra_rows = extra_rows.merge(extra_coord_df, on="ensembl_id", how="left")

    # Align columns identically with panel_135
    extra_rows = extra_rows[panel_135.columns]
    arm_a_panel = pd.concat([panel_135, extra_rows], axis=0, ignore_index=True)
    assert arm_a_panel["ensembl_id"].nunique() == len(arm_a_panel)
    assert (arm_a_panel["window_size"] == WINDOW_SIZE).all()

    # 3. Deterministic Arm C (30 genes: 15 ISGs incl. canonical 5 + 10 constitutive + 5 downregulated)
    isg_df = arm_a_panel[arm_a_panel["panel_group"] == "isg_up"].sort_values("group_rank")
    arm_c_isg = list(isg_df[isg_df["is_canonical_5_isg"]]["ensembl_id"].tolist())
    for gid in isg_df["ensembl_id"].tolist():
        if len(arm_c_isg) >= 15:
            break
        if gid not in arm_c_isg:
            arm_c_isg.append(gid)
    arm_c_const = (
        arm_a_panel[arm_a_panel["panel_group"] == "constitutive_ctrl"]
        .sort_values("group_rank")["ensembl_id"]
        .head(10)
        .tolist()
    )
    arm_c_down = (
        arm_a_panel[arm_a_panel["panel_group"] == "downregulated"]
        .sort_values("group_rank")["ensembl_id"]
        .head(5)
        .tolist()
    )
    arm_c_ids = set(arm_c_isg + arm_c_const + arm_c_down)
    assert len(arm_c_ids) == 30

    # Deterministic Arm D_donor (15 genes: 5 canonical ISGs + 5 constitutive + 5 downregulated)
    arm_d_ids = set(
        arm_a_panel[arm_a_panel["is_canonical_5_isg"]]["ensembl_id"].tolist()
        + arm_c_const[:5]
        + arm_c_down[:5]
    )
    assert len(arm_d_ids) == 15

    arm_a_panel["in_arm_c_30"] = arm_a_panel["ensembl_id"].isin(arm_c_ids)
    arm_a_panel["in_arm_d_15"] = arm_a_panel["ensembl_id"].isin(arm_d_ids)

    # 4. Build full overlapping eQTL table for ALL Arm A genes (strictly inside +/-65,536 bp windows)
    arm_a_ids = set(arm_a_panel["ensembl_id"].tolist())
    panel_lookup = arm_a_panel[
        [
            "ensembl_id",
            "gene_symbol",
            "panel_group",
            "is_canonical_5_isg",
            "eval_log2fc_cpm1",
            "chromosome",
            "strand",
            "strand_int",
            "canonical_tss",
            "window_start",
            "window_end",
        ]
    ].copy()

    eqtl_chunks: list[pd.DataFrame] = []
    for _, meta_row in sel_meta.iterrows():
        ds_id = str(meta_row["dataset_id"])
        dest = RAW_EQTL_DIR / f"{ds_id}.credible_sets.tsv.gz"
        raw_df = pd.read_csv(dest, sep="\t", low_memory=False)
        raw_df["ensembl_id"] = raw_df["gene_id"].astype(str).str.split(".").str[0]
        sub = raw_df[raw_df["ensembl_id"].isin(arm_a_ids)].copy()
        if sub.empty:
            continue
        coords = parse_variant_coords(sub["variant"])
        sub = pd.concat([sub, coords], axis=1)
        sub = sub.merge(panel_lookup, on="ensembl_id", how="inner")
        in_win = (
            (sub["var_chromosome"] == sub["chromosome"])
            & sub["var_pos"].notna()
            & (sub["var_pos"] >= sub["window_start"])
            & (sub["var_pos"] <= sub["window_end"])
        )
        sub = sub[in_win].copy()
        if sub.empty:
            continue

        sub["var_pos"] = sub["var_pos"].astype(np.int64)
        for col in ("pip", "pvalue", "beta", "se", "z"):
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub["cs_size"] = pd.to_numeric(sub["cs_size"], errors="coerce").astype("Int64")
        sub["signed_dist_to_tss"] = (sub["var_pos"] - sub["canonical_tss"]) * sub["strand_int"]
        sub["abs_dist_to_tss"] = (sub["var_pos"] - sub["canonical_tss"]).abs()
        sub["distance_bin"] = np.where(sub["abs_dist_to_tss"] <= 2000, "proximal_le_2kb", "distal_gt_2kb")
        sub["is_pip_ge_0_5"] = sub["pip"] >= 0.5
        sub["is_pip_ge_0_1"] = sub["pip"] >= 0.1

        sub["study_id"] = str(meta_row["study_id"])
        sub["dataset_id"] = ds_id
        sub["study_label"] = str(meta_row["study_label"])
        sub["sample_group"] = str(meta_row["sample_group"])
        sub["tissue_label"] = str(meta_row["tissue_label"])
        sub["condition_label"] = str(meta_row["condition_label"])
        sub["condition_class"] = str(meta_row["condition_class"])
        sub["sample_size"] = int(meta_row["sample_size"])
        sub["quant_method"] = str(meta_row["quant_method"])
        eqtl_chunks.append(sub)

    arm_a_eqtls = pd.concat(eqtl_chunks, axis=0, ignore_index=True)

    # Paired naive PIP and paired naive beta (from full study naive credible sets)
    arm_a_eqtls["paired_naive_variant_max_pip"] = [
        naive_var_max.get((s, g, v), (0.0, np.nan))[0]
        for s, g, v in zip(arm_a_eqtls["study_label"], arm_a_eqtls["ensembl_id"], arm_a_eqtls["variant"])
    ]
    arm_a_eqtls["paired_naive_variant_beta"] = [
        naive_var_max.get((s, g, v), (0.0, np.nan))[1]
        for s, g, v in zip(arm_a_eqtls["study_label"], arm_a_eqtls["ensembl_id"], arm_a_eqtls["variant"])
    ]
    arm_a_eqtls["is_stim_specific_pip50"] = (
        (arm_a_eqtls["condition_class"] != "naive")
        & arm_a_eqtls["is_pip_ge_0_5"]
        & (arm_a_eqtls["paired_naive_variant_max_pip"] < 0.1)
    )
    arm_a_eqtls["is_ifn_viral_reqtl_pip50"] = (
        arm_a_eqtls["condition_class"].isin(IFN_VIRAL_CLASSES) & arm_a_eqtls["is_stim_specific_pip50"]
    )
    arm_a_eqtls["is_snv"] = (
        (arm_a_eqtls["ref_allele"].str.len() == 1) & (arm_a_eqtls["alt_allele"].str.len() == 1)
    )

    # Deduplicated score_variant target table: every unique (ensembl_id, variant) with PIP >= 0.5
    # (flagged by whether it's an IFN/viral reQTL vs shared/naive/LPS eQTL)
    pip50_df = arm_a_eqtls[arm_a_eqtls["is_pip_ge_0_5"]].copy()
    # Sort so highest PIP (and IFN/viral reQTL first) wins representative metadata
    pip50_df = pip50_df.sort_values(
        ["is_ifn_viral_reqtl_pip50", "pip"], ascending=[False, False]
    )
    targets = (
        pip50_df.groupby(["ensembl_id", "variant"], as_index=False)
        .agg(
            gene_symbol=("gene_symbol", "first"),
            panel_group=("panel_group", "first"),
            is_canonical_5_isg=("is_canonical_5_isg", "first"),
            eval_log2fc_cpm1=("eval_log2fc_cpm1", "first"),
            var_chromosome=("var_chromosome", "first"),
            var_pos=("var_pos", "first"),
            ref_allele=("ref_allele", "first"),
            alt_allele=("alt_allele", "first"),
            rsid=("rsid", "first"),
            is_snv=("is_snv", "first"),
            canonical_tss=("canonical_tss", "first"),
            signed_dist_to_tss=("signed_dist_to_tss", "first"),
            abs_dist_to_tss=("abs_dist_to_tss", "first"),
            distance_bin=("distance_bin", "first"),
            is_ifn_viral_reqtl_pip50=("is_ifn_viral_reqtl_pip50", "any"),
            is_stim_specific_pip50=("is_stim_specific_pip50", "any"),
            max_pip=("pip", "max"),
            rep_study=("study_label", "first"),
            rep_dataset_id=("dataset_id", "first"),
            rep_sample_group=("sample_group", "first"),
            rep_condition_class=("condition_class", "first"),
            rep_beta=("beta", "first"),
            rep_se=("se", "first"),
            rep_pvalue=("pvalue", "first"),
            paired_naive_max_pip=("paired_naive_variant_max_pip", "max"),
            paired_naive_beta=("paired_naive_variant_beta", "first"),
            n_datasets_pip50=("dataset_id", "nunique"),
            datasets_pip50=("dataset_id", lambda s: ",".join(sorted(set(s)))),
            condition_classes_pip50=("condition_class", lambda s: ",".join(sorted(set(s)))),
        )
        .sort_values(["is_ifn_viral_reqtl_pip50", "panel_group", "max_pip"], ascending=[False, True, False])
        .reset_index(drop=True)
    )

    # Save finalized Arm A outputs
    arm_a_parquet = ASSETS_DIR / "arm_a_gene_panel.parquet"
    arm_a_csv = ASSETS_DIR / "arm_a_gene_panel.csv"
    arm_a_summary_json = ASSETS_DIR / "arm_a_gene_panel_summary.json"
    reqtls_parquet = ASSETS_DIR / "arm_a_reqtls.parquet"
    reqtls_summary_json = ASSETS_DIR / "arm_a_reqtls_summary.json"
    targets_parquet = ASSETS_DIR / "arm_a_score_variant_targets.parquet"

    arm_a_panel.to_parquet(arm_a_parquet, index=False)
    arm_a_panel.to_csv(arm_a_csv, index=False)
    arm_a_eqtls.to_parquet(reqtls_parquet, index=False)
    targets.to_parquet(targets_parquet, index=False)

    reqtl_only = arm_a_eqtls[arm_a_eqtls["is_ifn_viral_reqtl_pip50"]]
    reqtl_targets = targets[targets["is_ifn_viral_reqtl_pip50"]]
    orig_135_reqtl = reqtl_only[reqtl_only["panel_group"] != "reqtl_extra"]
    extra_reqtl = reqtl_only[reqtl_only["panel_group"] == "reqtl_extra"]

    panel_summary = {
        "n_total_arm_a_genes": int(len(arm_a_panel)),
        "group_counts": arm_a_panel["panel_group"].value_counts().to_dict(),
        "n_arm_c_30": int(arm_a_panel["in_arm_c_30"].sum()),
        "arm_c_group_counts": arm_a_panel[arm_a_panel["in_arm_c_30"]]["panel_group"].value_counts().to_dict(),
        "n_arm_d_15": int(arm_a_panel["in_arm_d_15"].sum()),
        "arm_d_group_counts": arm_a_panel[arm_a_panel["in_arm_d_15"]]["panel_group"].value_counts().to_dict(),
        "reqtl_extra_genes": arm_a_panel[arm_a_panel["panel_group"] == "reqtl_extra"][
            [
                "ensembl_id",
                "gene_symbol",
                "chromosome",
                "strand",
                "canonical_tss",
                "eval_ctrl_cpm",
                "eval_stim_cpm",
                "eval_log2fc_cpm1",
            ]
        ].to_dict(orient="records"),
    }
    arm_a_summary_json.write_text(json.dumps(panel_summary, indent=2), encoding="utf-8")

    reqtl_summary = {
        "n_arm_a_genes": int(len(arm_a_panel)),
        "all_in_131kb_rows": int(len(arm_a_eqtls)),
        "all_pip50_rows": int(arm_a_eqtls["is_pip_ge_0_5"].sum()),
        "all_pip50_unique_gene_variant_targets": int(len(targets)),
        "all_pip50_unique_genes": int(targets["ensembl_id"].nunique()),
        "ifn_viral_reqtl_pip50_rows": int(len(reqtl_only)),
        "ifn_viral_reqtl_pip50_unique_gene_variant_targets": int(len(reqtl_targets)),
        "ifn_viral_reqtl_pip50_unique_genes": int(reqtl_targets["ensembl_id"].nunique()),
        "ifn_viral_reqtl_pip50_distance_bins": reqtl_targets["distance_bin"].value_counts().to_dict(),
        "ifn_viral_reqtl_pip50_by_panel_group_targets": reqtl_targets["panel_group"].value_counts().to_dict(),
        "ifn_viral_reqtl_pip50_by_panel_group_genes": reqtl_targets.groupby("panel_group")["ensembl_id"].nunique().to_dict(),
        "orig_135_ifn_viral_reqtl_rows": int(len(orig_135_reqtl)),
        "orig_135_ifn_viral_reqtl_unique_targets": int(orig_135_reqtl[["ensembl_id", "variant"]].drop_duplicates().shape[0]),
        "orig_135_ifn_viral_reqtl_unique_genes": int(orig_135_reqtl["ensembl_id"].nunique()),
        "extra_20_ifn_viral_reqtl_rows": int(len(extra_reqtl)),
        "extra_20_ifn_viral_reqtl_unique_targets": int(extra_reqtl[["ensembl_id", "variant"]].drop_duplicates().shape[0]),
        "extra_20_ifn_viral_reqtl_unique_genes": int(extra_reqtl["ensembl_id"].nunique()),
        "n_snv_among_reqtl_targets": int(reqtl_targets["is_snv"].sum()),
        "n_indel_among_reqtl_targets": int((~reqtl_targets["is_snv"]).sum()),
    }
    reqtls_summary_json.write_text(json.dumps(reqtl_summary, indent=2), encoding="utf-8")

    print("\n=== Finalized Arm A Panel & reQTL Coverage Summary ===")
    print(json.dumps(reqtl_summary, indent=2))
    print(f"\nSaved:\n  {arm_a_parquet}\n  {reqtls_parquet}\n  {targets_parquet}")


if __name__ == "__main__":
    main()

"""Phase 1 Preparation Step 3: Fetch Real SuSiE Fine-Mapped Monocyte/IFN eQTLs.

Downloads real SuSiE fine-mapped credible sets from the eQTL Catalogue FTP
(https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/) using the official
eQTL-Catalogue-resources metadata manifest (tabix_ftp_paths.tsv) for primary
human monocyte and macrophage naive & IFN/viral/LPS-stimulated studies:
  - Fairfax_2014: monocyte_naive (QTD000081), monocyte_IFN24 (QTD000082),
    monocyte_LPS2 (QTD000083), monocyte_LPS24 (QTD000084)
  - Quach_2016: monocyte_naive (QTD000409), monocyte_IAV (QTD000429),
    monocyte_R848 (QTD000424), monocyte_LPS (QTD000414)
  - Alasoo_2018: macrophage_naive (QTD000001), macrophage_IFNg (QTD000006)
  - BLUEPRINT: monocyte naive (QTD000021)
  - Kim-Hellmuth_2017: monocyte_naive (QTD000752), monocyte_IVT_6h (QTD000753),
    monocyte_IVT_90min (QTD000754), monocyte_LPS_6h (QTD000755)
  - Randolph_2021: monocytes_NI / monocytes_flu (if available)

Filters to cis-eQTLs whose target gene_id is in our 135-gene Phase 1 panel AND
whose GRCh38 variant position falls strictly within each gene's 131,072-bp
AlphaGenome 2 window (canonical TSS +/- 65,536 bp).

Raw downloaded .credible_sets.tsv.gz archives are cached under
E:\\research\\ag2_cellgemma_data\\eqtl_catalogue_susie\\.
Filtered outputs and metadata are saved under
D:\\dev\\research\\ag2_cellgemma\\data\\ag2_phase1_assets\\.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
ASSETS_DIR = ROOT / "data" / "ag2_phase1_assets"
PANEL_PARQUET = ASSETS_DIR / "phase1_gene_panel.parquet"
RAW_EQTL_DIR = Path(r"E:\research\ag2_cellgemma_data\eqtl_catalogue_susie")

TABIX_MANIFEST_URL = (
    "https://raw.githubusercontent.com/eQTL-Catalogue/eQTL-Catalogue-resources/"
    "master/tabix/tabix_ftp_paths.tsv"
)

# Curated primary monocyte/macrophage naive + IFN/viral/LPS datasets (verified in tabix_ftp_paths.tsv)
TARGET_DATASET_IDS: dict[str, str] = {
    # Fairfax_2014 (primary human monocytes, n=256-420)
    "QTD000081": "naive",
    "QTD000082": "ifn_stim",        # IFNg_24h
    "QTD000083": "lps_stim",        # LPS_2h
    "QTD000084": "lps_stim",        # LPS_24h
    # Quach_2016 (RNA-seq CD14+ monocytes, n=184-200)
    "QTD000409": "naive",
    "QTD000429": "ifn_viral_stim",  # Influenza_6h (strong type I IFN)
    "QTD000424": "ifn_viral_stim",  # R848_6h (TLR7/8 viral RNA mimic)
    "QTD000414": "lps_stim",        # LPS_6h
    # Alasoo_2018 (RNA-seq macrophages, n=84)
    "QTD000001": "naive",
    "QTD000006": "ifn_stim",        # IFNg_18h
    # BLUEPRINT (RNA-seq primary CD14+ monocytes, n=191)
    "QTD000021": "naive",
    # Kim-Hellmuth_2017 (primary monocytes, n=96; IVT = 5'-ppp-dsRNA RIG-I -> IFN-beta)
    "QTD000752": "naive",
    "QTD000753": "ifn_viral_stim",  # IVT_6h
    "QTD000754": "ifn_viral_stim",  # IVT_90min
    "QTD000755": "lps_stim",        # LPS_6h
    # Randolph_2021 (scRNA-seq monocytes, n=89)
    "QTD000596": "ifn_viral_stim",  # monocytes_flu (Influenza_6h)
}


def download_with_retry(session: requests.Session, url: str, dest: Path, max_attempts: int = 5) -> Path:
    """Download a file over HTTPS with retries and atomic rename."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    https_url = url.replace("ftp://ftp.ebi.ac.uk", "https://ftp.ebi.ac.uk")
    http_url = url.replace("ftp://ftp.ebi.ac.uk", "http://ftp.ebi.ac.uk")

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        # Alternate HTTPS and HTTP fallback if HTTPS connect times out
        try_url = https_url if attempt < 3 else http_url
        try:
            with session.get(try_url, stream=True, timeout=(25, 120)) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            print(f"  [saved] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            return dest
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            wait = 2.0 * (attempt + 1)
            print(f"  [retry {attempt + 1}/{max_attempts}] {dest.name}: {exc} (sleeping {wait:.0f}s)")
            time.sleep(wait)

    raise RuntimeError(f"Failed to download {https_url} after {max_attempts} attempts: {last_err}")


def parse_variant_coords(variant_series: pd.Series) -> pd.DataFrame:
    """Parse eQTL Catalogue GRCh38 variant IDs ('chr1_10000044_A_T') into chr, pos, ref, alt."""
    parts = variant_series.astype(str).str.split("_", n=3, expand=True)
    out = pd.DataFrame(
        {
            "var_chromosome": parts[0].astype(str),
            "var_pos": pd.to_numeric(parts[1], errors="coerce").astype("Int64"),
            "ref_allele": parts[2].astype(str),
            "alt_allele": parts[3].astype(str),
        },
        index=variant_series.index,
    )
    # Normalize chr prefix just in case
    no_chr = ~out["var_chromosome"].str.startswith("chr")
    out.loc[no_chr, "var_chromosome"] = "chr" + out.loc[no_chr, "var_chromosome"]
    return out


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_EQTL_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(PANEL_PARQUET)
    panel_ids = set(panel["ensembl_id"].astype(str).tolist())
    panel_lookup = panel[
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
    print(f"Loaded Phase 1 panel: {len(panel_ids)} genes")

    session = requests.Session()
    session.headers.update({"User-Agent": "ag2-cellgemma-phase1/0.1"})

    # 1. Download and cache official eQTL Catalogue manifest
    manifest_local = ASSETS_DIR / "eqtl_catalogue_tabix_ftp_paths.tsv"
    download_with_retry(session, TABIX_MANIFEST_URL, manifest_local)
    manifest = pd.read_csv(manifest_local, sep="\t")

    # Also grab Randolph_2021 naive monocyte dataset if present in manifest
    target_map = dict(TARGET_DATASET_IDS)
    randolph_ni = manifest[
        (manifest["study_label"] == "Randolph_2021")
        & (manifest["sample_group"].astype(str).str.contains("monocyte", case=False, na=False))
        & (manifest["condition_label"].astype(str).str.contains("naive|NI", case=False, na=False))
        & (manifest["quant_method"] == "ge")
    ]
    for dsid in randolph_ni["dataset_id"].tolist():
        target_map[dsid] = "naive"

    selected_meta = manifest[manifest["dataset_id"].isin(target_map.keys())].copy()
    selected_meta["condition_class"] = selected_meta["dataset_id"].map(target_map)
    selected_meta = selected_meta.sort_values(["study_label", "dataset_id"]).reset_index(drop=True)

    selected_meta_path = ASSETS_DIR / "eqtl_catalogue_selected_datasets.tsv"
    selected_meta.to_csv(selected_meta_path, sep="\t", index=False)
    print(f"Selected {len(selected_meta)} monocyte/macrophage SuSiE datasets:")
    for _, row in selected_meta.iterrows():
        print(
            f"  {row['dataset_id']} | {row['study_label']:17s} | {row['sample_group']:22s} | "
            f"{row['condition_label']:14s} | {row['condition_class']:14s} | n={row['sample_size']}"
        )

    # 2. Download each SuSiE credible sets TSV.gz to E:\research\ag2_cellgemma_data\eqtl_catalogue_susie
    filtered_chunks: list[pd.DataFrame] = []
    dataset_download_stats: list[dict[str, Any]] = []

    for _, meta_row in selected_meta.iterrows():
        ds_id = str(meta_row["dataset_id"])
        ftp_cs = str(meta_row["ftp_cs_path"])
        dest = RAW_EQTL_DIR / f"{ds_id}.credible_sets.tsv.gz"
        download_with_retry(session, ftp_cs, dest)

        raw_df = pd.read_csv(dest, sep="\t", low_memory=False)
        n_raw = int(len(raw_df))

        # Clean Ensembl ID version if any and filter to our 135 panel genes
        raw_df["ensembl_id"] = raw_df["gene_id"].astype(str).str.split(".").str[0]
        sub = raw_df[raw_df["ensembl_id"].isin(panel_ids)].copy()
        n_gene_match = int(len(sub))

        if n_gene_match == 0:
            dataset_download_stats.append(
                {
                    "dataset_id": ds_id,
                    "study_label": str(meta_row["study_label"]),
                    "sample_group": str(meta_row["sample_group"]),
                    "condition_label": str(meta_row["condition_label"]),
                    "condition_class": str(meta_row["condition_class"]),
                    "sample_size": int(meta_row["sample_size"]),
                    "raw_file_bytes": int(dest.stat().st_size),
                    "n_raw_rows": n_raw,
                    "n_panel_gene_rows": 0,
                    "n_in_131kb_window": 0,
                    "n_pip_ge_0_5": 0,
                }
            )
            continue

        coords = parse_variant_coords(sub["variant"])
        sub = pd.concat([sub, coords], axis=1)
        sub = sub.merge(panel_lookup, on="ensembl_id", how="inner")

        # Strict GRCh38 chromosome + 131,072-bp window overlap
        in_win = (
            (sub["var_chromosome"] == sub["chromosome"])
            & sub["var_pos"].notna()
            & (sub["var_pos"] >= sub["window_start"])
            & (sub["var_pos"] <= sub["window_end"])
        )
        sub = sub[in_win].copy()
        sub["var_pos"] = sub["var_pos"].astype(np.int64)
        sub["pip"] = pd.to_numeric(sub["pip"], errors="coerce")
        sub["pvalue"] = pd.to_numeric(sub["pvalue"], errors="coerce")
        sub["beta"] = pd.to_numeric(sub["beta"], errors="coerce")
        sub["se"] = pd.to_numeric(sub["se"], errors="coerce")
        sub["z"] = pd.to_numeric(sub["z"], errors="coerce")
        sub["cs_size"] = pd.to_numeric(sub["cs_size"], errors="coerce").astype("Int64")

        # Signed distance to canonical TSS (negative = upstream, positive = downstream)
        sub["signed_dist_to_tss"] = (sub["var_pos"] - sub["canonical_tss"]) * sub["strand_int"]
        sub["abs_dist_to_tss"] = (sub["var_pos"] - sub["canonical_tss"]).abs()
        sub["distance_bin"] = np.where(sub["abs_dist_to_tss"] <= 2000, "proximal_le_2kb", "distal_gt_2kb")
        sub["is_pip_ge_0_5"] = sub["pip"] >= 0.5
        sub["is_pip_ge_0_1"] = sub["pip"] >= 0.1

        # Attach dataset metadata
        sub["study_id"] = str(meta_row["study_id"])
        sub["dataset_id"] = ds_id
        sub["study_label"] = str(meta_row["study_label"])
        sub["sample_group"] = str(meta_row["sample_group"])
        sub["tissue_label"] = str(meta_row["tissue_label"])
        sub["condition_label"] = str(meta_row["condition_label"])
        sub["condition_class"] = str(meta_row["condition_class"])
        sub["sample_size"] = int(meta_row["sample_size"])
        sub["quant_method"] = str(meta_row["quant_method"])

        n_in_win = int(len(sub))
        n_pip50 = int(sub["is_pip_ge_0_5"].sum())
        dataset_download_stats.append(
            {
                "dataset_id": ds_id,
                "study_label": str(meta_row["study_label"]),
                "sample_group": str(meta_row["sample_group"]),
                "condition_label": str(meta_row["condition_label"]),
                "condition_class": str(meta_row["condition_class"]),
                "sample_size": int(meta_row["sample_size"]),
                "raw_file_bytes": int(dest.stat().st_size),
                "n_raw_rows": n_raw,
                "n_panel_gene_rows": n_gene_match,
                "n_in_131kb_window": n_in_win,
                "n_pip_ge_0_5": n_pip50,
            }
        )
        print(f"    -> panel_gene_rows={n_gene_match}, in_131kb={n_in_win}, PIP>=0.5={n_pip50}")
        filtered_chunks.append(sub)

    if not filtered_chunks:
        raise RuntimeError("No overlapping monocyte eQTLs found!")

    eqtls = pd.concat(filtered_chunks, axis=0, ignore_index=True)

    # Annotate paired naive presence per (study_label, ensembl_id, variant) and per (study_label, ensembl_id)
    naive_rows = eqtls[eqtls["condition_class"] == "naive"]
    naive_var_pip = (
        naive_rows.groupby(["study_label", "ensembl_id", "variant"])["pip"]
        .max()
        .rename("paired_naive_variant_max_pip")
        .reset_index()
    )
    naive_gene_pip = (
        naive_rows.groupby(["study_label", "ensembl_id"])["pip"]
        .max()
        .rename("paired_naive_gene_max_pip")
        .reset_index()
    )
    eqtls = eqtls.merge(naive_var_pip, on=["study_label", "ensembl_id", "variant"], how="left")
    eqtls = eqtls.merge(naive_gene_pip, on=["study_label", "ensembl_id"], how="left")
    eqtls["paired_naive_variant_max_pip"] = eqtls["paired_naive_variant_max_pip"].fillna(0.0)
    eqtls["paired_naive_gene_max_pip"] = eqtls["paired_naive_gene_max_pip"].fillna(0.0)

    # Stimulus-specific fine-mapped candidate: stimulated condition with PIP>=0.5 and low PIP (<0.1) in paired naive
    eqtls["is_stim_specific_pip50"] = (
        (eqtls["condition_class"] != "naive")
        & eqtls["is_pip_ge_0_5"]
        & (eqtls["paired_naive_variant_max_pip"] < 0.1)
    )

    out_parquet = ASSETS_DIR / "monocyte_eqtls.parquet"
    eqtls.to_parquet(out_parquet, index=False)

    # Compute rich exact summary counts
    pip50 = eqtls[eqtls["is_pip_ge_0_5"]]
    ifn_mask = eqtls["condition_class"].isin(["ifn_stim", "ifn_viral_stim"])
    ifn_pip50 = eqtls[ifn_mask & eqtls["is_pip_ge_0_5"]]
    naive_pip50 = eqtls[(eqtls["condition_class"] == "naive") & eqtls["is_pip_ge_0_5"]]

    def _dist_counts(df_sub: pd.DataFrame) -> dict[str, int]:
        vc = df_sub["distance_bin"].value_counts().to_dict()
        return {
            "total": int(len(df_sub)),
            "unique_gene_variant_pairs": int(df_sub[["ensembl_id", "variant"]].drop_duplicates().shape[0]),
            "unique_genes": int(df_sub["ensembl_id"].nunique()),
            "proximal_le_2kb": int(vc.get("proximal_le_2kb", 0)),
            "distal_gt_2kb": int(vc.get("distal_gt_2kb", 0)),
        }

    summary = {
        "n_datasets_queried": int(len(selected_meta)),
        "raw_download_dir": str(RAW_EQTL_DIR),
        "total_raw_download_mb": round(sum(d["raw_file_bytes"] for d in dataset_download_stats) / 1e6, 2),
        "all_in_131kb_window": _dist_counts(eqtls),
        "all_pip_ge_0_5": _dist_counts(pip50),
        "by_condition_class_all": {
            k: _dist_counts(sub) for k, sub in eqtls.groupby("condition_class")
        },
        "by_condition_class_pip_ge_0_5": {
            k: _dist_counts(sub) for k, sub in pip50.groupby("condition_class")
        },
        "naive_pip_ge_0_5": _dist_counts(naive_pip50),
        "ifn_and_viral_stim_pip_ge_0_5": _dist_counts(ifn_pip50),
        "stim_specific_pip_ge_0_5": _dist_counts(eqtls[eqtls["is_stim_specific_pip50"]]),
        "ifn_viral_stim_specific_pip_ge_0_5": _dist_counts(eqtls[ifn_mask & eqtls["is_stim_specific_pip50"]]),
        "by_panel_group_pip_ge_0_5": {
            k: _dist_counts(sub) for k, sub in pip50.groupby("panel_group")
        },
        "by_panel_group_ifn_viral_pip_ge_0_5": {
            k: _dist_counts(sub) for k, sub in ifn_pip50.groupby("panel_group")
        },
        "canonical_5_isg_pip_ge_0_5_examples": (
            pip50[pip50["is_canonical_5_isg"]][
                [
                    "gene_symbol",
                    "ensembl_id",
                    "study_label",
                    "sample_group",
                    "condition_class",
                    "variant",
                    "rsid",
                    "pip",
                    "beta",
                    "signed_dist_to_tss",
                    "distance_bin",
                    "is_stim_specific_pip50",
                ]
            ]
            .sort_values(["gene_symbol", "pip"], ascending=[True, False])
            .head(20)
            .to_dict(orient="records")
        ),
        "per_dataset_stats": dataset_download_stats,
    }

    summary_path = ASSETS_DIR / "monocyte_eqtls_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Monocyte Fine-Mapped eQTL Summary (131 kb Phase 1 Windows) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset_stats"}, indent=2))
    print(f"\nSaved:\n  {out_parquet}\n  {summary_path}\n  {selected_meta_path}")


if __name__ == "__main__":
    main()

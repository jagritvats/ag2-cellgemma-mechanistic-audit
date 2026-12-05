"""Pilot 1 Phase 0 Steps 1-2: Download and preprocess Kang et al. 2018 GSE96583 batch 2.

Downloads raw GEO supplementary files for GSE96583 batch 2 (GSM2560248 ctrl, GSM2560249 stim,
batch2 genes.tsv.gz, batch2.total.tsne.df.tsv.gz), filters to CD14+ Monocytes singlets,
verifies raw integer UMI counts, audits Ensembl ENSG ID mapping, and builds disjoint
conditioning (256 ctrl, 256 stim stratified across donors) and held-out evaluation splits.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests
import scipy.io
import scipy.sparse as sp

DATA_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\gse96583")
OUT_DIR = Path(r"D:\dev\research\ag2_cellgemma\results\ag2_phase0")

GEO_FILES = {
    "batch2_tsne": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.total.tsne.df.tsv.gz",
    "batch2_genes": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.genes.tsv.gz",
    "ctrl_barcodes": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_barcodes.tsv.gz",
    "ctrl_mtx": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_2.1.mtx.gz",
    "stim_barcodes": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_barcodes.tsv.gz",
    "stim_mtx": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_2.2.mtx.gz",
}

CANONICAL_5_ISGS = ["ISG15", "IFIT1", "MX1", "OAS1", "CXCL10"]


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"  [downloading] {url}")
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    print(f"  [saved] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")


def download_all() -> dict[str, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, url in GEO_FILES.items():
        fname = url.rsplit("/", 1)[-1]
        dest = DATA_DIR / fname
        download_file(url, dest)
        paths[key] = dest
    return paths


def read_mtx_gz(path: Path) -> sp.csr_matrix:
    with gzip.open(path, "rb") as f:
        mat = scipy.io.mmread(f)
    # GEO 10x mtx is genes x cells -> transpose to cells x genes
    return mat.T.tocsr()


def stratified_sample_indices(
    donors: pd.Series, n_target: int, seed: int
) -> np.ndarray:
    """Proportional stratified sample without replacement across donors."""
    rng = np.random.default_rng(seed)
    counts = donors.value_counts().sort_index()
    total = int(counts.sum())
    if n_target > total:
        raise ValueError(f"Requested {n_target} cells but only {total} available")

    # Exact largest-remainder proportional allocation
    raw_alloc = counts / total * n_target
    alloc = np.floor(raw_alloc).astype(int)
    remainder = n_target - int(alloc.sum())
    if remainder > 0:
        frac = (raw_alloc - alloc).sort_values(ascending=False)
        for d in frac.index[:remainder]:
            alloc[d] += 1

    chosen = []
    for donor_id, k in alloc.items():
        pool = np.where(donors.values == donor_id)[0]
        pick = rng.choice(pool, size=int(k), replace=False)
        chosen.append(np.sort(pick))
    return np.sort(np.concatenate(chosen))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = download_all()

    # Load genes table (10x format: col0=ENSG..., col1=symbol)
    genes_df = pd.read_csv(paths["batch2_genes"], sep="\t", header=None)
    print(f"Loaded genes table: shape={genes_df.shape}")
    print(genes_df.head(5))
    genes_df.columns = ["ensembl_id", "gene_symbol"][: genes_df.shape[1]]

    # Load metadata tsne table
    meta_df = pd.read_csv(paths["batch2_tsne"], sep="\t")
    print(f"Loaded batch2 metadata: shape={meta_df.shape}, columns={list(meta_df.columns)}")
    print(meta_df.head(3))

    # Load ctrl & stim matrices + barcodes
    ctrl_bc = pd.read_csv(paths["ctrl_barcodes"], sep="\t", header=None)[0].astype(str).tolist()
    stim_bc = pd.read_csv(paths["stim_barcodes"], sep="\t", header=None)[0].astype(str).tolist()
    X_ctrl = read_mtx_gz(paths["ctrl_mtx"])
    X_stim = read_mtx_gz(paths["stim_mtx"])
    print(f"X_ctrl: {X_ctrl.shape}, nnz={X_ctrl.nnz}, dtype={X_ctrl.dtype}")
    print(f"X_stim: {X_stim.shape}, nnz={X_stim.nnz}, dtype={X_stim.dtype}")

    assert X_ctrl.shape[0] == len(ctrl_bc)
    assert X_stim.shape[0] == len(stim_bc)
    assert X_ctrl.shape[1] == len(genes_df) == X_stim.shape[1]

    # Verify raw integer UMI counts
    ctrl_is_int = bool(np.all(X_ctrl.data == np.floor(X_ctrl.data)) and (X_ctrl.data >= 0).all())
    stim_is_int = bool(np.all(X_stim.data == np.floor(X_stim.data)) and (X_stim.data >= 0).all())
    assert ctrl_is_int and stim_is_int, "Matrix contains non-integer or negative values!"

    # Match barcodes to metadata index (GSE96583 tsne df uses barcode as index with '-1' and stim column)
    # Inspect index/columns of meta_df
    print("Meta index sample:", meta_df.index[:5].tolist())
    print("Ctrl barcode sample:", ctrl_bc[:5])
    print("Stim barcode sample:", stim_bc[:5])
    print("stim value_counts:\n", meta_df["stim"].value_counts(dropna=False))
    print("multiplets value_counts:\n", meta_df["multiplets"].value_counts(dropna=False))
    print("cell value_counts:\n", meta_df["cell"].value_counts(dropna=False))

    # In GSE96583_batch2.total.tsne.df.tsv.gz, R appended '1' to duplicate barcodes
    # across ctrl & stim (e.g. 'AAACGCTGTGTCAG-1' -> 'AAACGCTGTGTCAG-11').
    meta_ctrl = meta_df[meta_df["stim"] == "ctrl"].copy()
    meta_stim = meta_df[meta_df["stim"] == "stim"].copy()

    def normalize_bc(idx_series: pd.Index) -> list[str]:
        return [bc[:-1] if bc.endswith("-11") else bc for bc in idx_series.astype(str)]

    meta_ctrl_norm = normalize_bc(meta_ctrl.index)
    meta_stim_norm = normalize_bc(meta_stim.index)
    assert meta_ctrl_norm == ctrl_bc, "ctrl metadata barcodes do not match GSM2560248_barcodes exactly!"
    assert meta_stim_norm == stim_bc, "stim metadata barcodes do not match GSM2560249_barcodes exactly!"
    print(f"EXACT 100% positional barcode match verified: ctrl={len(ctrl_bc)}, stim={len(stim_bc)}")

    X_ctrl_aligned = X_ctrl
    X_stim_aligned = X_stim
    obs_ctrl = meta_ctrl.copy()
    obs_stim = meta_stim.copy()
    obs_ctrl.index = [f"ctrl_{bc}" for bc in ctrl_bc]
    obs_stim.index = [f"stim_{bc}" for bc in stim_bc]

    X_all = sp.vstack([X_ctrl_aligned, X_stim_aligned], format="csr").astype(np.int32)
    obs_all = pd.concat([obs_ctrl, obs_stim], axis=0)
    obs_all["ind"] = obs_all["ind"].astype(str)

    # Audit Ensembl ENSG gene ID mapping
    ensg_raw = genes_df["ensembl_id"].astype(str)
    sym_raw = genes_df["gene_symbol"].astype(str)
    valid_ensg_mask = ensg_raw.str.startswith("ENSG")
    dup_ensg_mask = ensg_raw.duplicated(keep=False)
    dup_sym_mask = sym_raw.duplicated(keep=False)

    # Strip any Ensembl version suffix if present
    ensg_clean = ensg_raw.str.split(".").str[0]
    unique_valid_mask = valid_ensg_mask & ~ensg_clean.duplicated(keep="first")

    gene_audit = {
        "n_raw_genes": int(len(genes_df)),
        "n_valid_ensg_prefix": int(valid_ensg_mask.sum()),
        "n_duplicate_ensg_rows": int(dup_ensg_mask.sum()),
        "n_duplicate_symbol_rows": int(dup_sym_mask.sum()),
        "n_kept_unique_ensg": int(unique_valid_mask.sum()),
        "canonical_5_isgs": {},
    }

    var_df = pd.DataFrame(
        {
            "gene_symbol": sym_raw[unique_valid_mask].values,
            "ensembl_id_raw": ensg_raw[unique_valid_mask].values,
        },
        index=ensg_clean[unique_valid_mask].values,
    )
    var_df.index.name = "ensembl_id"
    X_all = X_all[:, unique_valid_mask.values].tocsr()

    # Check canonical 5 ISGs
    for sym in CANONICAL_5_ISGS:
        matches = var_df[var_df["gene_symbol"] == sym]
        gene_audit["canonical_5_isgs"][sym] = matches.index.tolist()

    adata = ad.AnnData(X=X_all, obs=obs_all, var=var_df)

    # Filter to singlets only AND CD14+ Monocytes
    singlet_mask = adata.obs["multiplets"] == "singlet"
    cd14_mask = singlet_mask & (adata.obs["cell"] == "CD14+ Monocytes")
    adata_cd14 = adata[cd14_mask].copy()

    # Verify integer UMI counts in filtered AnnData
    assert adata_cd14.X.dtype in (np.int32, np.int64, np.uint32)
    assert (adata_cd14.X.data >= 0).all()

    ctrl_idx_all = np.where(adata_cd14.obs["stim"].values == "ctrl")[0]
    stim_idx_all = np.where(adata_cd14.obs["stim"].values == "stim")[0]

    adata_ctrl = adata_cd14[ctrl_idx_all].copy()
    adata_stim = adata_cd14[stim_idx_all].copy()

    # Disjoint conditioning (256 ctrl, 256 stim stratified across donors) vs held-out evaluation
    cond_ctrl_rel = stratified_sample_indices(adata_ctrl.obs["ind"], n_target=256, seed=42)
    cond_stim_rel = stratified_sample_indices(adata_stim.obs["ind"], n_target=256, seed=43)

    eval_ctrl_rel = np.setdiff1d(np.arange(adata_ctrl.n_obs), cond_ctrl_rel)
    eval_stim_rel = np.setdiff1d(np.arange(adata_stim.n_obs), cond_stim_rel)

    cond_ctrl = adata_ctrl[cond_ctrl_rel].copy()
    cond_stim = adata_stim[cond_stim_rel].copy()
    eval_ctrl = adata_ctrl[eval_ctrl_rel].copy()
    eval_stim = adata_stim[eval_stim_rel].copy()

    # Strict disjointness check
    assert len(set(cond_ctrl.obs_names) & set(eval_ctrl.obs_names)) == 0
    assert len(set(cond_stim.obs_names) & set(eval_stim.obs_names)) == 0
    assert cond_ctrl.n_obs == 256 and cond_stim.n_obs == 256

    # Save h5ad splits
    adata_cd14.write_h5ad(DATA_DIR / "cd14_monocytes_singlets_all.h5ad")
    cond_ctrl.write_h5ad(DATA_DIR / "cd14_cond_ctrl_256.h5ad")
    cond_stim.write_h5ad(DATA_DIR / "cd14_cond_stim_256.h5ad")
    eval_ctrl.write_h5ad(DATA_DIR / "cd14_eval_ctrl.h5ad")
    eval_stim.write_h5ad(DATA_DIR / "cd14_eval_stim.h5ad")

    # Compute held-out observed log2FC (pseudobulk CPM) for canonical 5 ISGs + full gene table
    pb_ctrl = np.asarray(eval_ctrl.X.sum(axis=0)).ravel().astype(np.float64)
    pb_stim = np.asarray(eval_stim.X.sum(axis=0)).ravel().astype(np.float64)
    cpm_ctrl = pb_ctrl / pb_ctrl.sum() * 1e6
    cpm_stim = pb_stim / pb_stim.sum() * 1e6
    lfc = np.log2((cpm_stim + 1.0) / (cpm_ctrl + 1.0))

    obs_expr_df = pd.DataFrame(
        {
            "ensembl_id": adata_cd14.var_names.values,
            "gene_symbol": adata_cd14.var["gene_symbol"].values,
            "eval_ctrl_umi": pb_ctrl,
            "eval_stim_umi": pb_stim,
            "eval_ctrl_cpm": cpm_ctrl,
            "eval_stim_cpm": cpm_stim,
            "eval_log2fc_cpm1": lfc,
        }
    )
    obs_expr_df.to_parquet(OUT_DIR / "cd14_eval_pseudobulk_lfc.parquet", index=False)

    split_audit = {
        "n_total_aligned_cells": int(adata.n_obs),
        "n_total_singlets": int(singlet_mask.sum()),
        "n_cd14_singlets_total": int(adata_cd14.n_obs),
        "n_cd14_ctrl_total": int(adata_ctrl.n_obs),
        "n_cd14_stim_total": int(adata_stim.n_obs),
        "n_cond_ctrl": int(cond_ctrl.n_obs),
        "n_cond_stim": int(cond_stim.n_obs),
        "n_eval_ctrl": int(eval_ctrl.n_obs),
        "n_eval_stim": int(eval_stim.n_obs),
        "donors_cond_ctrl": cond_ctrl.obs["ind"].value_counts().sort_index().to_dict(),
        "donors_cond_stim": cond_stim.obs["ind"].value_counts().sort_index().to_dict(),
        "donors_eval_ctrl": eval_ctrl.obs["ind"].value_counts().sort_index().to_dict(),
        "donors_eval_stim": eval_stim.obs["ind"].value_counts().sort_index().to_dict(),
        "raw_umi_integer_verified": True,
        "gene_mapping_audit": gene_audit,
        "canonical_5_eval_lfc": obs_expr_df[obs_expr_df["gene_symbol"].isin(CANONICAL_5_ISGS)].to_dict(orient="records"),
    }
    (OUT_DIR / "gse96583_split_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")

    print("\n=== GSE96583 CD14+ Monocyte Split Audit ===")
    print(json.dumps(split_audit, indent=2))


if __name__ == "__main__":
    main()

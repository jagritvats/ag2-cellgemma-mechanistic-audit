r"""Build real ground-truth validation triplets for CellGemma (K562 CRISPRi & Tahoe-100M)
and the raw-UMI K562 single-cell AnnData subset for AlphaGenome 2 `encode_cells`.

Inputs (stored on E:\research\ag2_cellgemma_data\):
  - ReplogleWeissman2022_K562_essential.h5ad (Zenodo scPerturb 13350497; 310,385 cells)
  - tahoe/{drug,gene,sample,cell_line}_metadata.parquet
  - tahoe_plate3/train-*.parquet (Tahoe-100M plate3, 5.0 uM oncology panel)

Outputs:
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\k562_triplets.npz
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\k562_metadata.json
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\tahoe_triplets.npz
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\tahoe_metadata.json
  - E:\research\ag2_cellgemma_data\k562_encode_cells_subset.h5ad
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.stats import pearsonr

from cellgemma_audit.prompt_builder import extract_kg_partners

ASSETS_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")
OUT_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\validation_triplets")
RAW_DIR = Path(r"E:\research\ag2_cellgemma_data")

K562_TARGET_SUM = 12142.0
TAHOE_TARGET_SUM = 1543.0

# Canonical K562 CRISPRi regulators to prioritize when >= min_cells
CANONICAL_K562_PRIORITY = [
    "MYC", "GATA1", "STAT5A", "MAX", "BRD4", "MED12", "POLR2A", "RPL5", "RPS6",
    "HSPA5", "ATF4", "BCR", "RPL3", "KIF11", "BUB1", "PSMB5", "MED1", "CDK9",
    "SF3B1", "SMC3", "RAD21", "CTCF",
]


def normalize_pseudobulk_log1p(raw_counts: np.ndarray, target_sum: float) -> np.ndarray:
    """Exact CellGemma library-size normalization + log1p on raw summed UMI counts."""
    counts = np.asarray(raw_counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return np.zeros(counts.shape, dtype=np.float32)
    return np.log1p(counts * (target_sum / total)).astype(np.float32)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    r, _ = pearsonr(a64, b64)
    return float(r)


def parse_tahoe_drugconc(raw_str: str) -> tuple[str, str]:
    """Parse Tahoe `drugname_drugconc` like \"[('Trametinib', 5.0, 'uM')]\" -> ('5.0 uM', '5 uM')."""
    parsed = ast.literal_eval(raw_str)
    tup = parsed[0]
    val = float(tup[1])
    unit = str(tup[2]).strip()
    # Clean formatting matching README (e.g. '0.5 uM', '5 uM', '0.05 uM')
    val_str = f"{val:g}"
    return f"{val_str} {unit}", unit


# ---------------------------------------------------------------------------
# 1. K562 CRISPRi (Replogle 2022 K562 essential)
# ---------------------------------------------------------------------------


def build_k562_triplets_and_subset(
    n_triplets: int = 40,
    n_encode_perts: int = 20,
    min_cells: int = 50,
    max_cells_per_pert_h5ad: int = 250,
    max_ctrl_cells_h5ad: int = 2000,
    seed: int = 42,
) -> dict:
    print("\n=== Building K562 CRISPRi Validation Triplets & Raw-UMI H5AD Subset ===")
    h5ad_path = RAW_DIR / "ReplogleWeissman2022_K562_essential.h5ad"
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Missing {h5ad_path}")

    cs = json.loads((ASSETS_DIR / "controls_sample.json").read_text(encoding="utf-8"))
    md_k562 = json.loads(
        (ASSETS_DIR / "decoders" / "k562" / "mean_delta_global.json").read_text(encoding="utf-8")
    )
    kg = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    tahoe_gm = pd.read_parquet(RAW_DIR / "tahoe" / "gene_metadata.parquet")
    ens_to_modern = dict(
        zip(
            tahoe_gm["ensembl_id"].astype(str).str.split(".").str[0],
            tahoe_gm["gene_symbol"].astype(str).str.upper(),
        )
    )

    k562_genes = [g.upper() for g in cs["k562"]["genes"]]
    g2i = {g: i for i, g in enumerate(k562_genes)}
    mean_delta_vec = np.array([float(md_k562[g]) for g in k562_genes], dtype=np.float32)

    print(f"Opening {h5ad_path} in backed='r' streaming mode...")
    adata = ad.read_h5ad(h5ad_path, backed="r")

    # Map Replogle var indices -> CellGemma k562 vocab indices (direct symbol + Ensembl rescue)
    n_var = adata.n_vars
    var_to_k562 = np.full(n_var, -1, dtype=np.int32)
    modern_symbols: list[str] = []
    direct_count = 0
    rescued_count = 0
    used_k562: set[int] = set()

    ens_ids_clean = adata.var["ensembl_id"].astype(str).str.split(".").str[0].tolist()
    for v_idx, (sym, ens) in enumerate(zip(adata.var_names, ens_ids_clean)):
        sym_up = str(sym).upper()
        modern = ens_to_modern.get(ens, sym_up)
        modern_symbols.append(modern)
        if sym_up in g2i and g2i[sym_up] not in used_k562:
            var_to_k562[v_idx] = g2i[sym_up]
            used_k562.add(g2i[sym_up])
            direct_count += 1
        elif modern in g2i and g2i[modern] not in used_k562:
            var_to_k562[v_idx] = g2i[modern]
            used_k562.add(g2i[modern])
            rescued_count += 1

    measured_mask = np.zeros(len(k562_genes), dtype=bool)
    measured_mask[list(used_k562)] = True
    src_cols = np.where(var_to_k562 >= 0)[0]
    dst_cols = var_to_k562[src_cols]
    # Sparse projection matrix (n_var x 18238) so projecting summed count vectors is O(nnz)
    proj = sp.csr_matrix(
        (np.ones(len(src_cols), dtype=np.float64), (src_cols, dst_cols)),
        shape=(n_var, len(k562_genes)),
    )

    # Verify top-1000 & UMI coverage against controls_sample.json
    cs_expr = np.array([c["expression"] for c in cs["k562"]["cells"]], dtype=np.float64)
    cs_mean_umi = np.expm1(cs_expr).mean(axis=0)
    top1000_idx = np.argsort(cs_expr.mean(axis=0))[::-1][:1000]
    umi_mass_cov = float(cs_mean_umi[measured_mask].sum() / cs_mean_umi.sum())
    top1000_cov = float(measured_mask[top1000_idx].mean())
    md_energy_cov = float(
        (mean_delta_vec[measured_mask].astype(np.float64) ** 2).sum()
        / (mean_delta_vec.astype(np.float64) ** 2).sum()
    )
    print(
        f"Gene alignment: {len(used_k562)}/{len(k562_genes)} ({100*len(used_k562)/len(k562_genes):.2f}% vocab, "
        f"{direct_count} direct + {rescued_count} Ensembl-rescued; "
        f"{100*umi_mass_cov:.2f}% UMI mass, {100*top1000_cov:.2f}% top-1000, {100*md_energy_cov:.2f}% mean_delta L2)"
    )

    obs_pert = adata.obs["perturbation"].astype(str).to_numpy()
    obs_gene = adata.obs["gene"].astype(str).to_numpy()
    is_ctrl_mask = (obs_pert == "control") | (obs_gene == "non-targeting")
    ctrl_idx = np.where(is_ctrl_mask)[0]
    print(f"Non-targeting control cells: {len(ctrl_idx)}")

    # Scan all candidate perturbations with >= min_cells and in kg_sentences with >= 5 partners
    pert_counts = pd.Series(obs_pert).value_counts()
    candidates = []
    for p_name, cnt in pert_counts.items():
        p_up = str(p_name).upper()
        if p_name == "control" or p_up == "NON-TARGETING":
            continue
        if int(cnt) < min_cells:
            continue
        if p_up not in kg:
            continue
        partners = extract_kg_partners(kg[p_up], target_gene=p_up)
        if len(partners) < 5:
            continue
        candidates.append((str(p_name), p_up, int(cnt), len(partners)))

    print(f"Eligible K562 perturbations (>= {min_cells} cells, >= 5 STRING partners): {len(candidates)}")

    # Single sequential chunked pass over backed HDF5 X to accumulate raw UMI sums (peak RAM ~300 MB)
    cand_to_id = {c[0]: idx for idx, c in enumerate(candidates)}
    n_cands = len(candidates)
    row_group = np.full(adata.n_obs, -1, dtype=np.int32)
    row_group[ctrl_idx] = n_cands  # special control bucket
    pert_to_rows: dict[str, list[int]] = {}
    for row_i, p_val in enumerate(obs_pert):
        cid = cand_to_id.get(p_val)
        if cid is not None:
            row_group[row_i] = cid
            pert_to_rows.setdefault(p_val, []).append(row_i)

    sum_by_group = np.zeros((n_cands + 1, n_var), dtype=np.float64)
    chunk_size = 8192
    for start in range(0, adata.n_obs, chunk_size):
        end = min(adata.n_obs, start + chunk_size)
        g_chunk = row_group[start:end]
        active = g_chunk >= 0
        if not np.any(active):
            continue
        block = adata.X[start:end, :]
        if sp.issparse(block):
            block = block.toarray()
        block = np.asarray(block, dtype=np.float64)
        # Accumulate per active group inside this chunk
        act_g = g_chunk[active]
        act_x = block[active]
        for gid in np.unique(act_g):
            sum_by_group[gid] += act_x[act_g == gid].sum(axis=0)

    ctrl_raw_var = sum_by_group[n_cands]
    ctrl_raw_k562 = np.asarray(ctrl_raw_var @ proj).ravel()
    ctrl_pb = normalize_pseudobulk_log1p(ctrl_raw_k562, K562_TARGET_SUM)
    baseline_pb = np.maximum(np.float32(0.0), ctrl_pb + mean_delta_vec).astype(np.float32)

    scored = []
    for cid, (p_raw, p_up, cnt, n_part) in enumerate(candidates):
        rows = np.asarray(pert_to_rows[p_raw], dtype=np.int64)
        raw_var = sum_by_group[cid]
        raw_k562 = np.asarray(raw_var @ proj).ravel()
        pb = normalize_pseudobulk_log1p(raw_k562, K562_TARGET_SUM)
        delta = pb - ctrl_pb
        l2_full = float(np.linalg.norm(delta))
        r_full = safe_pearson(delta, mean_delta_vec)
        r_meas = safe_pearson(delta[measured_mask], mean_delta_vec[measured_mask])
        target_delta = float(delta[g2i[p_up]]) if p_up in g2i else None
        n_gem = int(adata.obs["batch"].iloc[rows].nunique())
        scored.append(
            {
                "pert_raw": p_raw,
                "gene": p_up,
                "n_cells": cnt,
                "n_gem_groups": n_gem,
                "n_string_partners": n_part,
                "delta_l2_norm": l2_full,
                "mean_delta_pearson_full": r_full,
                "mean_delta_pearson_measured": r_meas,
                "target_gene_delta": target_delta,
                "is_canonical": p_up in CANONICAL_K562_PRIORITY,
                "pb": pb,
                "delta": delta,
            }
        )

    # Select n_triplets: all canonical K562 regulators first, then top active knockdowns by L2 norm (>=80 cells, >=10 partners)
    canonical_sel = [s for s in scored if s["is_canonical"]]
    canonical_sel.sort(key=lambda s: CANONICAL_K562_PRIORITY.index(s["gene"]))
    chosen_genes = {s["gene"] for s in canonical_sel}

    extra_pool = [
        s
        for s in scored
        if s["gene"] not in chosen_genes
        and s["n_cells"] >= 80
        and s["n_string_partners"] >= 10
        and (s["target_gene_delta"] is None or s["target_gene_delta"] < -0.1)
    ]
    extra_pool.sort(key=lambda s: s["delta_l2_norm"], reverse=True)
    needed = max(0, n_triplets - len(canonical_sel))
    selected = canonical_sel + extra_pool[:needed]
    print(
        f"Selected {len(selected)} K562 perturbations "
        f"({len(canonical_sel)} canonical + {len(selected) - len(canonical_sel)} top active essential knockdowns)"
    )

    # Save k562_triplets.npz
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_DIR / "k562_triplets.npz"
    pert_names = np.array([s["gene"] for s in selected], dtype="<U32")
    pert_pbs = np.stack([s["pb"] for s in selected], axis=0).astype(np.float32)
    true_deltas = np.stack([s["delta"] for s in selected], axis=0).astype(np.float32)
    n_cells_arr = np.array([s["n_cells"] for s in selected], dtype=np.int32)

    np.savez_compressed(
        npz_path,
        genes=np.array(k562_genes, dtype="<U32"),
        measured_gene_mask=measured_mask,
        control_pseudobulk=ctrl_pb,
        mean_delta_global=mean_delta_vec,
        mean_shift_baseline=baseline_pb,
        perturbation_names=pert_names,
        perturbed_pseudobulk=pert_pbs,
        true_delta=true_deltas,
        n_cells=n_cells_arr,
    )

    r_full_vals = [s["mean_delta_pearson_full"] for s in selected]
    r_meas_vals = [s["mean_delta_pearson_measured"] for s in selected]
    k562_meta = {
        "dataset": "ReplogleWeissman2022_K562_essential",
        "source_file": str(h5ad_path),
        "source_doi": "10.5281/zenodo.13350497 (scPerturb) / Replogle et al. Cell 2022",
        "cell_line": "K562",
        "normalization": f"sum_raw_umi -> align_to_18238_k562_vocab -> target_sum={K562_TARGET_SUM} -> log1p",
        "target_sum": K562_TARGET_SUM,
        "control_expm1_sum": round(float(np.expm1(ctrl_pb.astype(np.float64)).sum()), 3),
        "n_genes_vocab": len(k562_genes),
        "n_genes_measured_overlap": int(measured_mask.sum()),
        "n_genes_direct_symbol": direct_count,
        "n_genes_ensembl_rescued": rescued_count,
        "gene_overlap_pct_of_vocab": round(100.0 * float(measured_mask.mean()), 2),
        "gene_overlap_pct_of_replogle_expressed": round(100.0 * len(used_k562) / n_var, 2),
        "umi_mass_coverage_pct": round(100.0 * umi_mass_cov, 2),
        "top1000_source_gene_coverage_pct": round(100.0 * top1000_cov, 2),
        "mean_delta_global_l2_coverage_pct": round(100.0 * md_energy_cov, 2),
        "n_control_cells": int(len(ctrl_idx)),
        "n_perturbations": len(selected),
        "mean_delta_global_baseline_summary": {
            "pearson_full_18238_mean": round(float(np.mean(r_full_vals)), 4),
            "pearson_full_18238_median": round(float(np.median(r_full_vals)), 4),
            "pearson_full_18238_min": round(float(np.min(r_full_vals)), 4),
            "pearson_full_18238_max": round(float(np.max(r_full_vals)), 4),
            "pearson_measured_7753_mean": round(float(np.mean(r_meas_vals)), 4),
            "pearson_measured_7753_median": round(float(np.median(r_meas_vals)), 4),
        },
        "perturbations": [
            {
                "index": idx,
                "gene": s["gene"],
                "perturbation_raw": s["pert_raw"],
                "n_cells": s["n_cells"],
                "n_gem_groups": s["n_gem_groups"],
                "n_string_partners": s["n_string_partners"],
                "is_canonical": s["is_canonical"],
                "delta_l2_norm": round(s["delta_l2_norm"], 4),
                "target_gene_delta": round(s["target_gene_delta"], 4)
                if s["target_gene_delta"] is not None
                else None,
                "mean_delta_pearson_full": round(s["mean_delta_pearson_full"], 4),
                "mean_delta_pearson_measured": round(s["mean_delta_pearson_measured"], 4),
            }
            for idx, s in enumerate(selected)
        ],
    }
    meta_path = OUT_DIR / "k562_metadata.json"
    meta_path.write_text(json.dumps(k562_meta, indent=2), encoding="utf-8")
    print(f"Saved {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB) and {meta_path}")
    print(
        f"K562 mean_delta_global baseline Pearson delta: "
        f"full-18238 mean={k562_meta['mean_delta_global_baseline_summary']['pearson_full_18238_mean']:.4f} "
        f"(median={k562_meta['mean_delta_global_baseline_summary']['pearson_full_18238_median']:.4f}), "
        f"measured-7753 mean={k562_meta['mean_delta_global_baseline_summary']['pearson_measured_7753_mean']:.4f}"
    )

    # -----------------------------------------------------------------------
    # Build raw-UMI K562 AnnData subset for Pilot 2 Phase 2 (`encode_cells`)
    # Top 20 active knockdowns (by delta_l2_norm among selected) + stratified non-targeting controls
    # -----------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    top20 = sorted(selected, key=lambda s: s["delta_l2_norm"], reverse=True)[:n_encode_perts]
    keep_rows: list[int] = []

    # Stratified sample of non-targeting controls across GEM groups (batches)
    ctrl_batches = adata.obs["batch"].iloc[ctrl_idx].to_numpy()
    unique_batches = np.unique(ctrl_batches)
    per_batch_quota = max(1, max_ctrl_cells_h5ad // len(unique_batches))
    sampled_ctrl = []
    for b in unique_batches:
        b_rows = ctrl_idx[ctrl_batches == b]
        if len(b_rows) > per_batch_quota:
            chosen = rng.choice(b_rows, size=per_batch_quota, replace=False)
        else:
            chosen = b_rows
        sampled_ctrl.extend(chosen.tolist())
    keep_rows.extend(sampled_ctrl)

    # Cells for top 20 active knockdowns (up to max_cells_per_pert_h5ad each, stratified across batches)
    top20_summary = []
    for s in top20:
        p_rows = np.asarray(pert_to_rows[s["pert_raw"]], dtype=np.int64)
        if len(p_rows) > max_cells_per_pert_h5ad:
            chosen = np.sort(rng.choice(p_rows, size=max_cells_per_pert_h5ad, replace=False))
        else:
            chosen = np.sort(p_rows)
        keep_rows.extend(chosen.tolist())
        top20_summary.append({"gene": s["gene"], "n_cells_in_subset": int(len(chosen)), "delta_l2_norm": round(s["delta_l2_norm"], 4)})

    keep_rows_arr = np.asarray(sorted(set(keep_rows)), dtype=np.int64)
    # Read only the selected rows (~6,000 cells) from backed HDF5 and store as sparse CSR
    print(f"Materializing {len(keep_rows_arr)} cells for k562_encode_cells_subset.h5ad...")
    sub_obs = adata.obs.iloc[keep_rows_arr].copy()
    sub_var = adata.var.copy()
    sub_chunks = []
    for pos in range(0, len(keep_rows_arr), 1024):
        idx_slice = keep_rows_arr[pos : pos + 1024]
        blk = adata.X[idx_slice, :]
        if sp.issparse(blk):
            sub_chunks.append(blk.tocsr().astype(np.float32))
        else:
            sub_chunks.append(sp.csr_matrix(np.asarray(blk, dtype=np.float32)))
    sub_X = sp.vstack(sub_chunks, format="csr")
    adata.file.close()
    sub = ad.AnnData(X=sub_X, obs=sub_obs, var=sub_var)

    # Ensure unique ENSG .var_names for AlphaGenome 2 encode_cells
    sub_ens = sub.var["ensembl_id"].astype(str).str.split(".").str[0]
    valid_ens_mask = sub_ens.str.startswith("ENSG") & (~sub_ens.duplicated(keep="first"))
    sub = sub[:, valid_ens_mask.to_numpy()].copy()
    sub.var["gene_symbol"] = sub.var_names.astype(str)
    sub.var["modern_gene_symbol"] = [
        ens_to_modern.get(e, sym.upper())
        for sym, e in zip(sub.var["gene_symbol"], sub.var["ensembl_id"].astype(str).str.split(".").str[0])
    ]
    sub.var["in_cellgemma_k562"] = [
        (sym.upper() in g2i) or (mod in g2i)
        for sym, mod in zip(sub.var["gene_symbol"], sub.var["modern_gene_symbol"])
    ]
    sub.var_names = sub.var["ensembl_id"].astype(str).str.split(".").str[0]
    sub.var_names.name = "ensembl_id"

    sub.obs["gem_group"] = sub.obs["batch"].astype(str)
    sub.obs["is_control"] = (
        (sub.obs["perturbation"].astype(str) == "control")
        | (sub.obs["gene"].astype(str) == "non-targeting")
    )
    sub.X = sub.X.tocsr().astype(np.float32)
    sub.uns["provenance"] = {
        "source": str(h5ad_path),
        "n_top_knockdowns": n_encode_perts,
        "n_control_cells": int(sub.obs["is_control"].sum()),
        "n_gem_groups": int(sub.obs["gem_group"].nunique()),
        "top_knockdowns": [x["gene"] for x in top20_summary],
    }

    subset_path = RAW_DIR / "k562_encode_cells_subset.h5ad"
    sub.write_h5ad(subset_path, compression="gzip")
    print(
        f"Saved {subset_path} ({subset_path.stat().st_size / 1e6:.2f} MB): "
        f"shape={sub.shape}, n_ctrl={int(sub.obs['is_control'].sum())}, "
        f"n_perts={n_encode_perts}, n_gem_groups={int(sub.obs['gem_group'].nunique())}, "
        f"var_names_sample={list(sub.var_names[:5])}"
    )

    k562_meta["encode_cells_subset"] = {
        "path": str(subset_path),
        "n_cells": int(sub.n_obs),
        "n_genes_ensg": int(sub.n_vars),
        "n_control_cells": int(sub.obs["is_control"].sum()),
        "n_knockdowns": n_encode_perts,
        "n_gem_groups": int(sub.obs["gem_group"].nunique()),
        "knockdowns": top20_summary,
    }
    meta_path.write_text(json.dumps(k562_meta, indent=2), encoding="utf-8")
    return k562_meta


# ---------------------------------------------------------------------------
# 2. Small-Molecule Drugs (Tahoe-100M plate3, 5.0 uM oncology panel)
# ---------------------------------------------------------------------------


def build_tahoe_triplets(
    cell_line_id: str = "CVCL_0546",
    n_triplets: int = 40,
    min_cells: int = 40,
) -> dict:
    print("\n=== Building Tahoe-100M Small-Molecule Validation Triplets ===")
    meta_dir = RAW_DIR / "tahoe"
    p3_dir = RAW_DIR / "tahoe_plate3"
    shard_paths = sorted(p3_dir.glob("train-*-of-03388.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"No parquet shards found in {p3_dir}")
    print(f"Using {len(shard_paths)} Tahoe plate3 shards: {[p.name for p in shard_paths]}")

    gm = pd.read_parquet(meta_dir / "gene_metadata.parquet")
    sm = pd.read_parquet(meta_dir / "sample_metadata.parquet")
    dm = pd.read_parquet(meta_dir / "drug_metadata.parquet")
    clm = pd.read_parquet(meta_dir / "cell_line_metadata.parquet")

    cl_row = clm[clm["Cell_ID_Cellosaur"] == cell_line_id].iloc[0]
    cell_line_name = str(cl_row["cell_name"])
    cell_line_organ = str(cl_row["Organ"])

    cs = json.loads((ASSETS_DIR / "controls_sample.json").read_text(encoding="utf-8"))
    md_tahoe = json.loads(
        (ASSETS_DIR / "decoders" / "tahoe" / "mean_delta_global.json").read_text(encoding="utf-8")
    )
    tahoe_genes = [g.upper() for g in cs["tahoe"]["genes"]]
    g2i = {g: i for i, g in enumerate(tahoe_genes)}
    mean_delta_vec = np.array([float(md_tahoe[g]) for g in tahoe_genes], dtype=np.float32)

    # Map Tahoe token_id -> CellGemma tahoe vocab index
    gm["sym_up"] = gm["gene_symbol"].astype(str).str.upper()
    max_tid = int(gm["token_id"].max()) + 1
    lut = np.full(max_tid, -1, dtype=np.int32)
    matched_genes: set[int] = set()
    for tid, sym in zip(gm["token_id"].to_numpy(), gm["sym_up"].to_numpy()):
        if sym in g2i:
            idx = g2i[sym]
            lut[int(tid)] = idx
            matched_genes.add(idx)

    print(
        f"Gene alignment: {len(matched_genes)}/{len(tahoe_genes)} "
        f"({100.0 * len(matched_genes) / len(tahoe_genes):.2f}%)"
    )

    # Accumulate raw integer UMI counts per drug for the target cell line
    sum_by_drug: dict[str, np.ndarray] = {}
    cnt_by_drug: dict[str, int] = {}
    sample_by_drug: dict[str, str] = {}
    smiles_by_drug: dict[str, str] = {}

    for spath in shard_paths:
        df = pq.read_table(
            spath,
            columns=["genes", "expressions", "drug", "sample", "cell_line_id", "canonical_smiles"],
        ).to_pandas()
        sub = df[df["cell_line_id"] == cell_line_id]
        for drug, sample_id, smi, g_arr, e_arr in zip(
            sub["drug"], sub["sample"], sub["canonical_smiles"], sub["genes"], sub["expressions"]
        ):
            d_str = str(drug)
            if d_str not in sum_by_drug:
                sum_by_drug[d_str] = np.zeros(len(tahoe_genes), dtype=np.float64)
                cnt_by_drug[d_str] = 0
                sample_by_drug[d_str] = str(sample_id)
                smiles_by_drug[d_str] = str(smi) if pd.notna(smi) else ""
            cnt_by_drug[d_str] += 1
            g_np = np.asarray(g_arr, dtype=np.int64)
            e_np = np.asarray(e_arr, dtype=np.float64)
            # Exclude <cls> token (token_id=1, expression=-2.0) and non-positive entries
            valid = (g_np >= 0) & (g_np < max_tid) & (e_np > 0.0)
            mapped = lut[g_np[valid]]
            keep = mapped >= 0
            np.add.at(sum_by_drug[d_str], mapped[keep], e_np[valid][keep])

    if "DMSO_TF" not in sum_by_drug:
        raise RuntimeError(f"No DMSO_TF control cells found for {cell_line_id} in {p3_dir}")

    ctrl_pb = normalize_pseudobulk_log1p(sum_by_drug["DMSO_TF"], TAHOE_TARGET_SUM)
    baseline_pb = np.maximum(np.float32(0.0), ctrl_pb + mean_delta_vec).astype(np.float32)
    n_ctrl_cells = cnt_by_drug["DMSO_TF"]
    print(f"Cell line {cell_line_id} ({cell_line_name}, {cell_line_organ}): {n_ctrl_cells} DMSO_TF cells")

    sample_conc_map = dict(zip(sm["sample"].astype(str), sm["drugname_drugconc"].astype(str)))
    dm_indexed = dm.drop_duplicates("drug").set_index("drug")

    scored = []
    for d_str, raw_vec in sum_by_drug.items():
        if d_str == "DMSO_TF":
            continue
        cnt = cnt_by_drug[d_str]
        if cnt < min_cells:
            continue
        smi = smiles_by_drug.get(d_str, "").strip()
        if (not smi or smi.lower() == "nan") and d_str in dm_indexed.index:
            smi = str(dm_indexed.loc[d_str, "canonical_smiles"]).strip()
        if not smi or smi.lower() == "nan":
            continue

        sample_id = sample_by_drug[d_str]
        conc_str, _unit = parse_tahoe_drugconc(sample_conc_map[sample_id])
        moa_fine = (
            str(dm_indexed.loc[d_str, "moa-fine"])
            if d_str in dm_indexed.index and pd.notna(dm_indexed.loc[d_str, "moa-fine"])
            else "unclear"
        )
        moa_broad = (
            str(dm_indexed.loc[d_str, "moa-broad"])
            if d_str in dm_indexed.index and pd.notna(dm_indexed.loc[d_str, "moa-broad"])
            else "unclear"
        )
        targets = (
            str(dm_indexed.loc[d_str, "targets"])
            if d_str in dm_indexed.index and pd.notna(dm_indexed.loc[d_str, "targets"])
            else ""
        )
        pubchem_cid = (
            str(dm_indexed.loc[d_str, "pubchem_cid"])
            if d_str in dm_indexed.index and pd.notna(dm_indexed.loc[d_str, "pubchem_cid"])
            else ""
        )

        pb = normalize_pseudobulk_log1p(raw_vec, TAHOE_TARGET_SUM)
        delta = pb - ctrl_pb
        l2 = float(np.linalg.norm(delta))
        r_md = safe_pearson(delta, mean_delta_vec)
        scored.append(
            {
                "drug_name": d_str,
                "canonical_smiles": smi,
                "concentration": conc_str,
                "sample_id": sample_id,
                "moa_fine": moa_fine,
                "moa_broad": moa_broad,
                "targets": targets,
                "pubchem_cid": pubchem_cid,
                "n_cells": cnt,
                "delta_l2_norm": l2,
                "mean_delta_pearson": r_md,
                "has_known_moa": moa_fine.lower() not in ("", "unclear", "nan"),
                "pb": pb,
                "delta": delta,
            }
        )

    print(f"Eligible Tahoe drugs (>= {min_cells} cells, valid SMILES): {len(scored)}")

    # Prioritize known-MOA drugs with strong L2 norm (at least 30 known-MOA), then top overall by L2 norm
    known_moa = sorted([s for s in scored if s["has_known_moa"]], key=lambda s: s["delta_l2_norm"], reverse=True)
    other_moa = sorted([s for s in scored if not s["has_known_moa"]], key=lambda s: s["delta_l2_norm"], reverse=True)
    n_known_take = min(len(known_moa), max(30, n_triplets - 5))
    selected = known_moa[:n_known_take] + other_moa[: max(0, n_triplets - n_known_take)]
    selected.sort(key=lambda s: s["delta_l2_norm"], reverse=True)

    npz_path = OUT_DIR / "tahoe_triplets.npz"
    np.savez_compressed(
        npz_path,
        genes=np.array(tahoe_genes, dtype="<U32"),
        control_pseudobulk=ctrl_pb,
        mean_delta_global=mean_delta_vec,
        mean_shift_baseline=baseline_pb,
        perturbation_names=np.array([s["drug_name"] for s in selected], dtype="<U64"),
        perturbed_pseudobulk=np.stack([s["pb"] for s in selected], axis=0).astype(np.float32),
        true_delta=np.stack([s["delta"] for s in selected], axis=0).astype(np.float32),
        n_cells=np.array([s["n_cells"] for s in selected], dtype=np.int32),
    )

    r_vals = [s["mean_delta_pearson"] for s in selected]
    avg_delta = np.mean([s["delta"] for s in selected], axis=0)
    avg_r = safe_pearson(avg_delta, mean_delta_vec)

    tahoe_meta = {
        "dataset": "tahoebio/Tahoe-100M (plate3)",
        "source_shards": [p.name for p in shard_paths],
        "plate": "plate3",
        "cell_line_id": cell_line_id,
        "cell_line_name": cell_line_name,
        "cell_line_organ": cell_line_organ,
        "normalization": f"sum_raw_umi -> align_to_19720_tahoe_vocab -> target_sum={TAHOE_TARGET_SUM} -> log1p",
        "target_sum": TAHOE_TARGET_SUM,
        "control_expm1_sum": round(float(np.expm1(ctrl_pb.astype(np.float64)).sum()), 3),
        "n_genes_vocab": len(tahoe_genes),
        "n_genes_measured_overlap": len(matched_genes),
        "gene_overlap_pct": round(100.0 * len(matched_genes) / len(tahoe_genes), 2),
        "n_control_cells": int(n_ctrl_cells),
        "n_perturbations": len(selected),
        "n_known_moa": int(sum(1 for s in selected if s["has_known_moa"])),
        "mean_delta_global_baseline_summary": {
            "pearson_mean": round(float(np.mean(r_vals)), 4),
            "pearson_median": round(float(np.median(r_vals)), 4),
            "pearson_min": round(float(np.min(r_vals)), 4),
            "pearson_max": round(float(np.max(r_vals)), 4),
            "pearson_of_avg_delta": round(avg_r, 4),
        },
        "perturbations": [
            {
                "index": idx,
                "drug_name": s["drug_name"],
                "canonical_smiles": s["canonical_smiles"],
                "concentration": s["concentration"],
                "sample_id": s["sample_id"],
                "moa_fine": s["moa_fine"],
                "moa_broad": s["moa_broad"],
                "targets": s["targets"],
                "pubchem_cid": s["pubchem_cid"],
                "n_cells": s["n_cells"],
                "delta_l2_norm": round(s["delta_l2_norm"], 4),
                "mean_delta_pearson": round(s["mean_delta_pearson"], 4),
            }
            for idx, s in enumerate(selected)
        ],
    }
    meta_path = OUT_DIR / "tahoe_metadata.json"
    meta_path.write_text(json.dumps(tahoe_meta, indent=2), encoding="utf-8")
    print(f"Saved {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB) and {meta_path}")
    print(
        f"Tahoe mean_delta_global baseline Pearson delta: "
        f"mean={tahoe_meta['mean_delta_global_baseline_summary']['pearson_mean']:.4f} "
        f"(median={tahoe_meta['mean_delta_global_baseline_summary']['pearson_median']:.4f}, "
        f"avg_delta_r={avg_r:.4f})"
    )
    return tahoe_meta


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=["all", "k562", "tahoe"],
        default="all",
        help="Build only k562, only tahoe, or both (default: all).",
    )
    args = parser.parse_args()
    if args.only in ("all", "k562"):
        build_k562_triplets_and_subset()
    if args.only in ("all", "tahoe"):
        build_tahoe_triplets()


if __name__ == "__main__":
    main()

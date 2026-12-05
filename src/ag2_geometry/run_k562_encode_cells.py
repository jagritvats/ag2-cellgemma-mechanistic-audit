"""Pilot 2 Phase 2 Steps 1-2: AlphaGenome 2 encode_cells() Perturbation-vs-Batch SNR
on Replogle/Nadig K562 CRISPRi (top 20 active knockdowns + non-targeting controls across 48 GEM groups).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from alphagenome.models.v2 import dna_client

from ag2_geometry.donor_stimulus_geometry import analyze_donor_stimulus_geometry

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
H5AD_PATH = Path(r"E:\research\ag2_cellgemma_data\k562_encode_cells_subset.h5ad")
RAW_DIR = ROOT / "results" / "raw"
OUT_DIR = ROOT / "results" / "ag2_geometry"


def main() -> None:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHAGENOME_API_KEY not found in environment or .env")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    emb_path = RAW_DIR / "ag2_k562_encode_cells_embeddings.npz"
    if emb_path.exists():
        print(f"Loading cached embeddings from {emb_path}")
        cached = np.load(emb_path, allow_pickle=False)
        embeddings = cached["embeddings"]
        pert = cached["perturbation"].astype(str)
        gem = cached["gem_group"].astype(str)
        is_ctrl = cached["is_control"].astype(bool)
        elapsed = 0.0
    else:
        adata = ad.read_h5ad(H5AD_PATH)
        print(f"Loaded {H5AD_PATH}: shape={adata.shape}, obs_cols={list(adata.obs.columns)}")
        assert all(str(v).startswith("ENSG") for v in adata.var_names), "var_names must be ENSG IDs"
        vals = adata.X.data if hasattr(adata.X, "data") else np.asarray(adata.X).ravel()
        assert np.all(vals == np.floor(vals)) and np.all(vals >= 0), "X must be non-negative integer UMIs"

        client = dna_client.create(api_key)
        t0 = time.perf_counter()
        embeddings = client.encode_cells(adata, progress_bar=True)
        elapsed = time.perf_counter() - t0
        pert = adata.obs["perturbation"].astype(str).to_numpy()
        gem = adata.obs["gem_group"].astype(str).to_numpy()
        is_ctrl = adata.obs["is_control"].astype(bool).to_numpy()
        np.savez_compressed(
            emb_path,
            embeddings=embeddings.astype(np.float32),
            obs_names=adata.obs_names.to_numpy(dtype=str),
            perturbation=pert,
            gem_group=gem,
            is_control=is_ctrl,
        )
        (RAW_DIR / "ag2_k562_encode_cells_log.json").write_text(
            json.dumps(
                {
                    "endpoint": "encode_cells",
                    "dataset": "ReplogleWeissman2022_K562_essential_top20_plus_ntc",
                    "n_cells": int(embeddings.shape[0]),
                    "latent_dim": int(embeddings.shape[1]),
                    "latency_sec": round(elapsed, 3),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Encoded {embeddings.shape[0]} cells into {embeddings.shape[1]}-dim in {elapsed:.2f}s")

    # Global 21-class perturbation vs 48-class GEM-group geometry
    geom_all = analyze_donor_stimulus_geometry(
        embeddings,
        pert,
        gem,
        n_permutations=200,
        seed=42,
    )

    # Compute mean non-targeting control centroid & per-perturbation delta_z vectors
    # (kept strictly local in results/raw/ for training-free RSA / Debiased CKA / mKNN)
    z_ctrl = embeddings[is_ctrl].mean(axis=0)

    # Mean pairwise GEM-group centroid distance within non-targeting controls
    ctrl_gems = sorted(np.unique(gem[is_ctrl]))
    gem_centroids = [embeddings[is_ctrl & (gem == g)].mean(axis=0) for g in ctrl_gems if (is_ctrl & (gem == g)).sum() >= 10]
    gem_dists = []
    for i in range(len(gem_centroids)):
        for j in range(i + 1, len(gem_centroids)):
            gem_dists.append(float(np.linalg.norm(gem_centroids[i] - gem_centroids[j])))
    mean_gem_dist = float(np.mean(gem_dists))

    per_pert_rows = []
    delta_z_dict = {}
    for p in sorted(np.unique(pert[~is_ctrl])):
        mask = pert == p
        z_p = embeddings[mask].mean(axis=0)
        dz = z_p - z_ctrl
        delta_z_dict[p] = dz.astype(np.float32)
        dz_norm = float(np.linalg.norm(dz))
        per_pert_rows.append(
            {
                "perturbation": p,
                "n_cells": int(mask.sum()),
                "delta_z_l2": dz_norm,
                "snr_vs_ntc_gem_dist": float(dz_norm / max(mean_gem_dist, 1e-12)),
            }
        )
    df_perts = pd.DataFrame(per_pert_rows).sort_values("delta_z_l2", ascending=False)
    df_perts.to_csv(OUT_DIR / "k562_per_perturbation_snr.csv", index=False)

    np.savez_compressed(
        RAW_DIR / "k562_perturbation_delta_z.npz",
        z_ctrl=z_ctrl.astype(np.float32),
        perturbation_names=np.array(sorted(delta_z_dict.keys()), dtype=str),
        delta_z=np.stack([delta_z_dict[k] for k in sorted(delta_z_dict.keys())], axis=0),
    )

    summary = {
        "n_cells": int(embeddings.shape[0]),
        "latent_dim": int(embeddings.shape[1]),
        "n_perturbations_active": len(delta_z_dict),
        "n_gem_groups": int(len(np.unique(gem))),
        "ntc_mean_pairwise_gem_centroid_l2": mean_gem_dist,
        "mean_active_pert_delta_z_l2": float(df_perts["delta_z_l2"].mean()),
        "median_active_pert_delta_z_l2": float(df_perts["delta_z_l2"].median()),
        "mean_pert_to_gem_snr": float(df_perts["snr_vs_ntc_gem_dist"].mean()),
        "median_pert_to_gem_snr": float(df_perts["snr_vs_ntc_gem_dist"].median()),
        "global_geometry": geom_all,
    }
    (OUT_DIR / "k562_encode_cells_geometry.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== K562 encode_cells Global Perturbation vs GEM-Group Geometry ===")
    print(json.dumps(summary, indent=2))
    print("\n=== Top 20 Active K562 Knockdowns SNR vs NTC GEM-Group Shift ===")
    print(df_perts.to_string(index=False))


if __name__ == "__main__":
    main()

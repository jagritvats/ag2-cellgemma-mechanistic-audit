"""Pilot 1 Phase 0 Steps 3-4: 5-Gene AlphaGenome 2 Kill-Gate Smoke Test.

Requires ALPHAGENOME_API_KEY in the environment (or .env).
Runs:
  1. predict_interval_gradients_batch() on ISG15, IFIT1, MX1, OAS1, CXCL10 under
     disjoint 256-cell CD14+ monocyte ctrl vs. stim conditioning (10 gradient calls).
  2. encode_cells() on all CD14+ monocyte singlets (ctrl + stim across all 8 donors).
  3. Hard kill-gate diagnostics: API acceptance, InputGradientsOutput schema/metadata,
     max|g_stim - g_ctrl|, raw & L2-normalized cosine similarity (full / proximal / distal),
     and scalar-multiple flatness test.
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

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
DATA_DIR = ROOT / "data" / "gse96583"
RAW_DIR = ROOT / "results" / "raw"
OUT_DIR = ROOT / "results" / "ag2_phase0"

CANONICAL_5 = [
    ("ISG15", "ENSG00000187608"),
    ("IFIT1", "ENSG00000185745"),
    ("MX1", "ENSG00000157601"),
    ("OAS1", "ENSG00000089127"),
    ("CXCL10", "ENSG00000169245"),
]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def check_anndata_contract(adata: ad.AnnData, name: str, max_cells: int | None = None) -> None:
    if max_cells is not None and adata.n_obs > max_cells:
        raise ValueError(f"{name} has {adata.n_obs} cells > max_cells={max_cells}")
    if not all(str(v).startswith("ENSG") for v in adata.var_names):
        raise ValueError(f"{name}.var_names must all be Ensembl ENSG IDs")
    X = adata.X
    data = X.data if hasattr(X, "data") else np.asarray(X).ravel()
    if not (np.all(data == np.floor(data)) and np.all(data >= 0)):
        raise ValueError(f"{name}.X must contain non-negative integer UMI counts")


def main() -> None:
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / ".env")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ALPHAGENOME_API_KEY is not set in environment or .env. "
            "Set ALPHAGENOME_API_KEY before running Pilot 1 Phase 0."
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cond_ctrl = ad.read_h5ad(DATA_DIR / "cd14_cond_ctrl_256.h5ad")
    cond_stim = ad.read_h5ad(DATA_DIR / "cd14_cond_stim_256.h5ad")
    all_cd14 = ad.read_h5ad(DATA_DIR / "cd14_monocytes_singlets_all.h5ad")

    check_anndata_contract(cond_ctrl, "cond_ctrl", max_cells=256)
    check_anndata_contract(cond_stim, "cond_stim", max_cells=256)
    check_anndata_contract(all_cd14, "all_cd14", max_cells=None)

    client = dna_client.create(api_key)
    api_log: list[dict] = []

    # --- 1. 5-Gene Gradient Smoke Test (10 calls) ---
    gene_ids_req = []
    conds_req = []
    names_req = []
    for sym, ensg in CANONICAL_5:
        gene_ids_req.extend([ensg, ensg])
        conds_req.extend([cond_ctrl, cond_stim])
        names_req.extend(["cd14_ctrl", "cd14_stim"])

    print(
        f"Calling predict_interval_gradients_batch for {len(gene_ids_req)} requests "
        f"(sequence_length={dna_client.SEQUENCE_LENGTH_100KB}, "
        f"requested_output={dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED})..."
    )
    t0 = time.perf_counter()
    try:
        grad_outputs = client.predict_interval_gradients_batch(
            gene_ids=gene_ids_req,
            requested_output=dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED,
            sequence_length=dna_client.SEQUENCE_LENGTH_100KB,
            cell_conditionings=conds_req,
            cell_condition_names=names_req,
            progress_bar=True,
        )
        elapsed_grad = time.perf_counter() - t0
        api_log.append(
            {
                "endpoint": "predict_interval_gradients_batch",
                "status": "ok",
                "n_requests": len(gene_ids_req),
                "latency_sec": round(elapsed_grad, 3),
                "sequence_length": dna_client.SEQUENCE_LENGTH_100KB,
                "requested_output": dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED.name,
            }
        )
    except Exception as exc:
        elapsed_grad = time.perf_counter() - t0
        api_log.append(
            {
                "endpoint": "predict_interval_gradients_batch",
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "latency_sec": round(elapsed_grad, 3),
            }
        )
        (RAW_DIR / "ag2_phase0_api_log.json").write_text(json.dumps(api_log, indent=2), encoding="utf-8")
        raise

    # Save raw gradients & response schema
    npz_payload: dict[str, np.ndarray] = {}
    schema_records = []
    metrics_rows = []

    for i, (sym, ensg) in enumerate(CANONICAL_5):
        out_ctrl = grad_outputs[2 * i]
        out_stim = grad_outputs[2 * i + 1]

        for label, out in [("ctrl", out_ctrl), ("stim", out_stim)]:
            npz_payload[f"{sym}_{label}_grad4"] = out.gradients.astype(np.float32)
            tm_df = out.track_metadata
            schema_records.append(
                {
                    "gene_symbol": sym,
                    "gene_id": out.gene_id,
                    "gene_name_returned": out.gene_name,
                    "condition": label,
                    "biosample_name": out.biosample_name,
                    "output_type": out.output_type.name,
                    "gradients_shape": list(out.gradients.shape),
                    "gradients_dtype": str(out.gradients.dtype),
                    "scalar_score": float(out.scalar_score),
                    "interval": str(out.interval),
                    "interval_width": int(out.interval.width),
                    "target_gene_repr": repr(out.target_gene),
                    "track_metadata_columns": list(tm_df.columns),
                    "track_metadata_rows": tm_df.to_dict(orient="records"),
                }
            )

        # Signed 1-bp gradient-times-input track (summing over 4 base channels; only ref base is nonzero)
        g_ctrl_4 = out_ctrl.gradients.astype(np.float64)
        g_stim_4 = out_stim.gradients.astype(np.float64)
        g_ctrl_1d = g_ctrl_4.sum(axis=-1)
        g_stim_1d = g_stim_4.sum(axis=-1)

        L = g_ctrl_1d.shape[0]
        mid = L // 2
        prox_mask = np.zeros(L, dtype=bool)
        prox_mask[mid - 2000 : mid + 2000] = True
        dist_mask = ~prox_mask

        # Binned local L2 ratio across 128 x 1024-bp bins to detect flat scalar multiples
        n_bins = L // 1024
        b_ctrl = np.linalg.norm(g_ctrl_1d[: n_bins * 1024].reshape(n_bins, 1024), axis=1)
        b_stim = np.linalg.norm(g_stim_1d[: n_bins * 1024].reshape(n_bins, 1024), axis=1)
        active_bins = b_ctrl > np.percentile(b_ctrl, 50)
        bin_ratios = b_stim[active_bins] / np.maximum(b_ctrl[active_bins], 1e-12)
        bin_ratio_cv = float(np.std(bin_ratios) / np.maximum(np.mean(bin_ratios), 1e-12))

        l2_ctrl = float(np.linalg.norm(g_ctrl_1d))
        l2_stim = float(np.linalg.norm(g_stim_1d))
        g_ctrl_unit = g_ctrl_1d / max(l2_ctrl, 1e-12)
        g_stim_unit = g_stim_1d / max(l2_stim, 1e-12)

        metrics_rows.append(
            {
                "gene_symbol": sym,
                "ensembl_id": ensg,
                "scalar_score_ctrl": float(out_ctrl.scalar_score),
                "scalar_score_stim": float(out_stim.scalar_score),
                "delta_scalar_score": float(out_stim.scalar_score - out_ctrl.scalar_score),
                "max_abs_diff_4ch": float(np.max(np.abs(g_stim_4 - g_ctrl_4))),
                "max_abs_diff_1d": float(np.max(np.abs(g_stim_1d - g_ctrl_1d))),
                "max_abs_diff_l2norm": float(np.max(np.abs(g_stim_unit - g_ctrl_unit))),
                "l2_norm_ctrl": l2_ctrl,
                "l2_norm_stim": l2_stim,
                "l2_ratio_stim_over_ctrl": float(l2_stim / max(l2_ctrl, 1e-12)),
                "l1_ratio_stim_over_ctrl": float(np.sum(np.abs(g_stim_1d)) / max(np.sum(np.abs(g_ctrl_1d)), 1e-12)),
                "cos_full_signed": cosine_sim(g_stim_1d, g_ctrl_1d),
                "cos_full_abs": cosine_sim(np.abs(g_stim_1d), np.abs(g_ctrl_1d)),
                "cos_prox_2kb_signed": cosine_sim(g_stim_1d[prox_mask], g_ctrl_1d[prox_mask]),
                "cos_dist_gt2kb_signed": cosine_sim(g_stim_1d[dist_mask], g_ctrl_1d[dist_mask]),
                "l2_ratio_prox_2kb": float(np.linalg.norm(g_stim_1d[prox_mask]) / max(np.linalg.norm(g_ctrl_1d[prox_mask]), 1e-12)),
                "l2_ratio_dist_gt2kb": float(np.linalg.norm(g_stim_1d[dist_mask]) / max(np.linalg.norm(g_ctrl_1d[dist_mask]), 1e-12)),
                "bin_1kb_ratio_cv": bin_ratio_cv,
                "bit_identical": bool(np.array_equal(g_stim_4, g_ctrl_4)),
            }
        )

    np.savez_compressed(RAW_DIR / "ag2_phase0_gradients.npz", **npz_payload)
    (RAW_DIR / "ag2_phase0_response_schema.json").write_text(json.dumps(schema_records, indent=2), encoding="utf-8")
    df_metrics = pd.DataFrame(metrics_rows)
    df_metrics.to_csv(OUT_DIR / "phase0_5gene_gradient_metrics.csv", index=False)

    # --- 2. encode_cells() on all CD14+ monocyte singlets ---
    print(f"\nCalling encode_cells on all {all_cd14.n_obs} CD14+ monocyte singlets...")
    t1 = time.perf_counter()
    embeddings = client.encode_cells(all_cd14, progress_bar=True)
    elapsed_enc = time.perf_counter() - t1
    api_log.append(
        {
            "endpoint": "encode_cells",
            "status": "ok",
            "n_cells": int(all_cd14.n_obs),
            "embedding_shape": list(embeddings.shape),
            "embedding_dtype": str(embeddings.dtype),
            "latency_sec": round(elapsed_enc, 3),
        }
    )
    np.savez_compressed(
        RAW_DIR / "ag2_phase0_cd14_embeddings.npz",
        embeddings=embeddings.astype(np.float32),
        obs_names=all_cd14.obs_names.to_numpy(dtype=str),
        stim=all_cd14.obs["stim"].to_numpy(dtype=str),
        donor=all_cd14.obs["ind"].to_numpy(dtype=str),
    )

    # Quick donor vs stimulus centroid geometry summary
    stim_labels = all_cd14.obs["stim"].to_numpy(dtype=str)
    donor_labels = all_cd14.obs["ind"].to_numpy(dtype=str)
    c_ctrl = embeddings[stim_labels == "ctrl"].mean(axis=0)
    c_stim = embeddings[stim_labels == "stim"].mean(axis=0)
    delta_ifn = float(np.linalg.norm(c_stim - c_ctrl))

    # Mean pairwise donor centroid distance within each condition
    donor_dists = []
    for cond in ["ctrl", "stim"]:
        donors_u = sorted(np.unique(donor_labels))
        centroids = [
            embeddings[(stim_labels == cond) & (donor_labels == d)].mean(axis=0)
            for d in donors_u
        ]
        for a_i in range(len(centroids)):
            for b_i in range(a_i + 1, len(centroids)):
                donor_dists.append(float(np.linalg.norm(centroids[a_i] - centroids[b_i])))
    mean_donor_dist = float(np.mean(donor_dists))

    encode_summary = {
        "n_cells": int(embeddings.shape[0]),
        "latent_dim": int(embeddings.shape[1]),
        "delta_ifn_centroid_l2": delta_ifn,
        "mean_within_cond_donor_centroid_l2": mean_donor_dist,
        "snr_ifn_over_donor": float(delta_ifn / max(mean_donor_dist, 1e-12)),
    }
    (OUT_DIR / "phase0_encode_cells_summary.json").write_text(json.dumps(encode_summary, indent=2), encoding="utf-8")
    (RAW_DIR / "ag2_phase0_api_log.json").write_text(json.dumps(api_log, indent=2), encoding="utf-8")

    print("\n=== Phase 0 5-Gene Gradient Kill-Gate Table ===")
    print(df_metrics.to_string(index=False))
    print("\n=== Phase 0 encode_cells Summary ===")
    print(json.dumps(encode_summary, indent=2))

    # Evaluate Kill-Gate
    any_identical = bool(df_metrics["bit_identical"].any())
    all_flat_scalar = bool(((df_metrics["cos_full_signed"] > 0.999) & (df_metrics["bin_1kb_ratio_cv"] < 0.02)).all())
    verdict = "KILL_STOP" if (any_identical or all_flat_scalar) else "PASS_PROCEED_PENDING_USER_REVIEW"
    print(f"\nKILL-GATE VERDICT: {verdict}")


if __name__ == "__main__":
    main()

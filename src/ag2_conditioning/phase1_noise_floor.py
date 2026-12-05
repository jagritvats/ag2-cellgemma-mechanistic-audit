"""Pilot 1 Phase 1 Addition #1 & #2a:
1. Within-condition 256-cell resampling noise floor (ctrl_A vs ctrl_B, stim_A vs stim_B)
   on the 5 canonical ISGs using strictly disjoint donor-stratified 256-cell draws.
2. Exact gradient gauge verification & DNA base-channel order check ([A,C,G,T]?) on
   InputGradientsOutput.gradients (131072, 4).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from alphagenome.models.v2 import dna_client

from ag2_conditioning.prepare_gse96583 import stratified_sample_indices

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
DATA_DIR = ROOT / "data" / "gse96583"
RAW_DIR = ROOT / "results" / "raw"
OUT_DIR = ROOT / "results" / "ag2_phase1"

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


def compute_pair_metrics(g_a: np.ndarray, g_b: np.ndarray) -> dict[str, float]:
    """g_a, g_b: (131072, 4) float arrays."""
    a1 = g_a.astype(np.float64).sum(axis=-1)
    b1 = g_b.astype(np.float64).sum(axis=-1)
    L = a1.shape[0]
    mid = L // 2
    prox = np.zeros(L, dtype=bool)
    prox[mid - 2000 : mid + 2000] = True
    dist = ~prox

    n_bins = L // 1024
    ba = np.linalg.norm(a1[: n_bins * 1024].reshape(n_bins, 1024), axis=1)
    bb = np.linalg.norm(b1[: n_bins * 1024].reshape(n_bins, 1024), axis=1)
    active = ba > np.percentile(ba, 50)
    ratios = bb[active] / np.maximum(ba[active], 1e-12)

    return {
        "max_abs_diff": float(np.max(np.abs(b1 - a1))),
        "l2_ratio": float(np.linalg.norm(b1) / max(np.linalg.norm(a1), 1e-12)),
        "cos_full_signed": cosine_sim(a1, b1),
        "cos_full_abs": cosine_sim(np.abs(a1), np.abs(b1)),
        "cos_prox_2kb": cosine_sim(a1[prox], b1[prox]),
        "cos_dist_gt2kb": cosine_sim(a1[dist], b1[dist]),
        "bin_1kb_ratio_cv": float(np.std(ratios) / max(np.mean(ratios), 1e-12)),
    }


def verify_base_channel_order(grad4: np.ndarray, chrom: str, start_0based: int) -> dict:
    """Verify exact [A,C,G,T] channel order of (131072, 4) gradients against Ensembl GRCh38 DNA."""
    # Fetch 200 bp around the center of the interval from Ensembl REST (1-based inclusive)
    mid = grad4.shape[0] // 2
    g_slice = grad4[mid - 100 : mid + 100]
    s1 = start_0based + (mid - 100) + 1
    e1 = start_0based + (mid + 100)
    chrom_clean = chrom.replace("chr", "")
    url = f"https://rest.ensembl.org/sequence/region/human/{chrom_clean}:{s1}..{e1}:1?content-type=text/plain"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    seq = resp.text.strip().upper()
    assert len(seq) == 200, f"Expected 200 bp, got {len(seq)}"

    nnz_mask = (np.abs(g_slice) > 0).sum(axis=-1) == 1
    ch_idx = np.argmax(np.abs(g_slice), axis=-1)
    mapping_counts = {}
    for order_name, bases in [("ACGT", "ACGT"), ("ACGT_test_TGCA", "TGCA")]:
        matches = sum(
            1 for i in range(200) if nnz_mask[i] and bases[int(ch_idx[i])] == seq[i]
        )
        mapping_counts[order_name] = f"{matches}/{int(nnz_mask.sum())}"

    # Build empirical confusion matrix channel -> base
    confusion = {c: {b: 0 for b in "ACGT"} for c in range(4)}
    for i in range(200):
        if nnz_mask[i] and seq[i] in "ACGT":
            confusion[int(ch_idx[i])][seq[i]] += 1

    return {
        "region": f"{chrom}:{s1}-{e1}",
        "n_single_nnz_in_200bp": int(nnz_mask.sum()),
        "mapping_matches": mapping_counts,
        "channel_to_base_counts": confusion,
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHAGENOME_API_KEY missing")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing Draw A gradients (from Phase 0)
    draw_a = np.load(RAW_DIR / "ag2_phase0_gradients.npz")
    schema_a = json.loads((RAW_DIR / "ag2_phase0_response_schema.json").read_text(encoding="utf-8"))
    scalar_a = {(r["gene_symbol"], r["condition"]): r["scalar_score"] for r in schema_a}

    # Verify gradient gauge & channel order on ISG15_stim from Phase 0
    isg15_interval_str = next(r["interval"] for r in schema_a if r["gene_symbol"] == "ISG15")
    chrom, coords, _ = isg15_interval_str.split(":")
    start_0 = int(coords.split("-")[0])
    g_isg15 = draw_a["ISG15_stim_grad4"]
    nnz_counts = dict(zip(*[x.tolist() for x in np.unique((np.abs(g_isg15) > 0).sum(axis=-1), return_counts=True)]))
    channel_check = verify_base_channel_order(g_isg15, chrom, start_0)
    gauge_report = {
        "api_tensor_shape": list(g_isg15.shape),
        "nnz_channels_per_bp_counts": nnz_counts,
        "already_masked_to_reference_base": set(nnz_counts.keys()).issubset({0, 1}),
        "doc_gauge_note": (
            "AlphaGenome 2 InputGradientsOutput.gradients is returned server-side as "
            "(mean-centered input gradient) * (one-hot reference sequence): only the 1 reference "
            "base channel is non-zero per bp (alt base channels are 0.0). Exact non-linear alt-vs-ref "
            "variant effects therefore come from paired score_variant(ctrl vs stim)."
        ),
        "channel_order_verification": channel_check,
    }
    (OUT_DIR / "gradient_gauge_audit.json").write_text(json.dumps(gauge_report, indent=2), encoding="utf-8")
    print("=== Gradient Gauge & Channel Order Verification ===")
    print(json.dumps(gauge_report, indent=2))

    # Build Draw B: strictly disjoint 256-cell donor-stratified draws from eval_ctrl & eval_stim
    cond_ctrl_a = ad.read_h5ad(DATA_DIR / "cd14_cond_ctrl_256.h5ad")
    cond_stim_a = ad.read_h5ad(DATA_DIR / "cd14_cond_stim_256.h5ad")
    eval_ctrl = ad.read_h5ad(DATA_DIR / "cd14_eval_ctrl.h5ad")
    eval_stim = ad.read_h5ad(DATA_DIR / "cd14_eval_stim.h5ad")

    idx_ctrl_b = stratified_sample_indices(eval_ctrl.obs["ind"], n_target=256, seed=142)
    idx_stim_b = stratified_sample_indices(eval_stim.obs["ind"], n_target=256, seed=143)
    cond_ctrl_b = eval_ctrl[idx_ctrl_b].copy()
    cond_stim_b = eval_stim[idx_stim_b].copy()

    # Verify strict zero-cell overlap between Draw A and Draw B
    assert len(set(cond_ctrl_a.obs_names) & set(cond_ctrl_b.obs_names)) == 0
    assert len(set(cond_stim_a.obs_names) & set(cond_stim_b.obs_names)) == 0
    cond_ctrl_b.write_h5ad(DATA_DIR / "cd14_cond_ctrl_drawB_256.h5ad")
    cond_stim_b.write_h5ad(DATA_DIR / "cd14_cond_stim_drawB_256.h5ad")

    cache_b_path = RAW_DIR / "ag2_phase1_noise_floor_drawB.npz"
    scalar_b_path = RAW_DIR / "ag2_phase1_noise_floor_drawB_meta.json"
    if cache_b_path.exists() and scalar_b_path.exists():
        draw_b = np.load(cache_b_path)
        scalar_b = json.loads(scalar_b_path.read_text(encoding="utf-8"))
        print("Loaded cached Draw B gradients.")
    else:
        client = dna_client.create(api_key)
        gene_ids_req = []
        conds_req = []
        names_req = []
        for sym, ensg in CANONICAL_5:
            gene_ids_req.extend([ensg, ensg])
            conds_req.extend([cond_ctrl_b, cond_stim_b])
            names_req.extend(["cd14_ctrl_B", "cd14_stim_B"])

        print("Calling predict_interval_gradients_batch for Draw B noise floor (10 calls)...")
        t0 = time.perf_counter()
        outs_b = client.predict_interval_gradients_batch(
            gene_ids=gene_ids_req,
            requested_output=dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED,
            sequence_length=dna_client.SEQUENCE_LENGTH_100KB,
            cell_conditionings=conds_req,
            cell_condition_names=names_req,
            progress_bar=True,
        )
        elapsed = time.perf_counter() - t0
        payload_b = {}
        scalar_b = {"latency_sec": round(elapsed, 3), "scalars": {}}
        for i, (sym, ensg) in enumerate(CANONICAL_5):
            payload_b[f"{sym}_ctrl_grad4"] = outs_b[2 * i].gradients.astype(np.float32)
            payload_b[f"{sym}_stim_grad4"] = outs_b[2 * i + 1].gradients.astype(np.float32)
            scalar_b["scalars"][f"{sym}_ctrl"] = float(outs_b[2 * i].scalar_score)
            scalar_b["scalars"][f"{sym}_stim"] = float(outs_b[2 * i + 1].scalar_score)
        np.savez_compressed(cache_b_path, **payload_b)
        scalar_b_path.write_text(json.dumps(scalar_b, indent=2), encoding="utf-8")
        draw_b = payload_b
        print(f"Completed Draw B 10 calls in {elapsed:.1f}s")

    rows = []
    for sym, ensg in CANONICAL_5:
        gc_a = draw_a[f"{sym}_ctrl_grad4"]
        gc_b = draw_b[f"{sym}_ctrl_grad4"]
        gs_a = draw_a[f"{sym}_stim_grad4"]
        gs_b = draw_b[f"{sym}_stim_grad4"]

        for pair_name, ga, gb, sa, sb in [
            ("ctrl_A_vs_ctrl_B", gc_a, gc_b, scalar_a[(sym, "ctrl")], scalar_b["scalars"][f"{sym}_ctrl"]),
            ("stim_A_vs_stim_B", gs_a, gs_b, scalar_a[(sym, "stim")], scalar_b["scalars"][f"{sym}_stim"]),
            ("ctrl_A_vs_stim_A", gc_a, gs_a, scalar_a[(sym, "ctrl")], scalar_a[(sym, "stim")]),
            ("ctrl_B_vs_stim_B", gc_b, gs_b, scalar_b["scalars"][f"{sym}_ctrl"], scalar_b["scalars"][f"{sym}_stim"]),
        ]:
            m = compute_pair_metrics(ga, gb)
            rows.append(
                {
                    "gene_symbol": sym,
                    "comparison": pair_name,
                    "delta_scalar_score": float(sb - sa),
                    **m,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "noise_floor_5isgs.csv", index=False)

    summary_by_comp = (
        df.groupby("comparison")[
            ["cos_full_signed", "cos_prox_2kb", "cos_dist_gt2kb", "l2_ratio", "bin_1kb_ratio_cv", "delta_scalar_score"]
        ]
        .agg(["mean", "min", "max"])
    )
    print("\n=== 256-Cell Disjoint Resampling Noise Floor vs True IFN-beta Signal ===")
    print(df.to_string(index=False))
    print("\n=== Summary by Comparison ===")
    print(summary_by_comp.to_string())


if __name__ == "__main__":
    main()

r"""Stage A Task #3: Pilot 1 Cross-Model Check — CellGemma `parse` + `IFNB1` on Kang CD14+ Monocytes.

Builds the baseline CD14+ monocyte pseudobulk from `data/gse96583/cd14_eval_ctrl.h5ad` aligned
to `decoders/parse/mean_delta_global.json` (18,330 uppercase HGNC genes), calibrates library-size
normalization against `decoders/parse/model.safetensors` `bn0.running_mean[12]` (1.4302),
builds the exact README.md cytokine prompt for `IFNB1`, generates ONCE (`max_new_tokens=512`,
`temperature=0.0` greedy, `nf4_4bit_auto_offload` with `ple_cpu_resident` + `skip_ple_projections=True`),
and reconstructs continuous `pred_lfc` & `pred_resid` via `ExpressionDecoderNumpy`.

Computes strictly training-free Spearman correlations (with two-sided p-values) comparing
CellGemma's predicted IFN-beta regulon (decoded `pred_lfc`, decoded `pred_resid`, and
decoder-free signed reciprocal-rank score) against:
  1. Observed held-out Kang CD14+ monocyte `eval_log2fc_cpm1` (all overlapping genes + 155 Arm A genes)
  2. AlphaGenome 2 Arm A `delta_scalar_score` across 155 genes
  3. AlphaGenome 2 Arm A distal `>2kb` rewiring energy (`dist_rewire_energy_frac`) & full rewiring
     energy (`full_rewire_energy_frac`) across 155 genes AND within the 80 `isg_up` genes.

Outputs:
  - D:\dev\research\ag2_cellgemma\results\cellgemma_phase0\parse_ifnb1_cross_model.json
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_phase0\parse_ifnb1_raw.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", r"E:\research\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\research\hf_cache\hub")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import anndata as ad
import numpy as np
import pandas as pd
from safetensors.numpy import load_file as load_safetensors_numpy
from scipy.stats import pearsonr, spearmanr

from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, reconstruct_numpy
from cellgemma_audit.eval_metrics import (
    compute_decoder_free_metrics,
    compute_token_diagnostics,
    dedup_preserve_order,
)
from cellgemma_audit.inference_runtime import CellGemmaRuntime, DEFAULT_HF_CACHE
from cellgemma_audit.prompt_builder import (
    build_prompt,
    compute_mean_shift_baseline,
    extract_kg_partners,
    parse_genes,
)

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
ASSETS_DIR = PROJECT_ROOT / "data" / "cellgemma_assets"
CTRL_H5AD = PROJECT_ROOT / "data" / "gse96583" / "cd14_eval_ctrl.h5ad"
CD14_LFC_PARQUET = PROJECT_ROOT / "results" / "ag2_phase0" / "cd14_eval_pseudobulk_lfc.parquet"
ARM_A_PARQUET = PROJECT_ROOT / "results" / "raw" / "phase1_tables" / "arm_A_gradient_metrics.parquet"

RAW_OUT_PATH = PROJECT_ROOT / "results" / "raw" / "cellgemma_phase0" / "parse_ifnb1_raw.json"
SUMMARY_OUT_PATH = PROJECT_ROOT / "results" / "cellgemma_phase0" / "parse_ifnb1_cross_model.json"

# Calibrated to match decoders/parse/model.safetensors bn0.running_mean[12] = 1.4302
# (at target_sum=250_000, CD14+ ctrl mean_nz = 1.3415; Source top-1000 rank is scale-invariant)
PARSE_TARGET_SUM = 250_000.0


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x64) & np.isfinite(y64)
    x64 = x64[valid]
    y64 = y64[valid]
    n = int(x64.size)
    if n < 3 or x64.std() < 1e-12 or y64.std() < 1e-12:
        return {
            "n": n,
            "spearman_r": 0.0,
            "spearman_p": 1.0,
            "pearson_r": 0.0,
            "pearson_p": 1.0,
        }
    sr, sp = spearmanr(x64, y64)
    pr, pp = pearsonr(x64, y64)
    return {
        "n": n,
        "spearman_r": round(float(sr), 6) if np.isfinite(sr) else 0.0,
        "spearman_p": float(f"{sp:.4e}") if np.isfinite(sp) else 1.0,
        "pearson_r": round(float(pr), 6) if np.isfinite(pr) else 0.0,
        "pearson_p": float(f"{pp:.4e}") if np.isfinite(pp) else 1.0,
    }


def _find_parse_decoder_safetensors() -> Path:
    dest = ASSETS_DIR / "decoders" / "parse" / "model.safetensors"
    if dest.exists():
        return dest
    snap_root = DEFAULT_HF_CACHE / "models--google--cellgemma-e4b" / "snapshots"
    if snap_root.exists():
        for snap in sorted(snap_root.iterdir()):
            cand = snap / "decoders" / "parse" / "model.safetensors"
            if cand.exists():
                return cand
    raise FileNotFoundError("Could not find decoders/parse/model.safetensors.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--target-sum", type=float, default=PARSE_TARGET_SUM)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 1. Load parse decoder (ExpressionDecoderNumpy) & mean_delta_global (18,330 genes)
    parse_cfg = json.loads((ASSETS_DIR / "decoders" / "parse" / "config.json").read_text(encoding="utf-8"))
    parse_md = json.loads(
        (ASSETS_DIR / "decoders" / "parse" / "mean_delta_global.json").read_text(encoding="utf-8")
    )
    parse_weights_path = _find_parse_decoder_safetensors()
    parse_sd = load_safetensors_numpy(str(parse_weights_path))
    decoder_np = ExpressionDecoderNumpy(
        parse_sd, input_dim=parse_cfg["input_dim"], hidden_dims=parse_cfg["hidden_dims"]
    )
    bn0_ctrl_mean = float(decoder_np.bn_mean[12])
    bn0_ctrl_std = float(np.sqrt(decoder_np.bn_var[12] + decoder_np.bn_eps))

    genes = sorted({k.upper() for k in parse_md.keys()})
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # 2. Build baseline CD14+ monocyte pseudobulk from cd14_eval_ctrl.h5ad
    ctrl_ad = ad.read_h5ad(str(CTRL_H5AD))
    raw_sums = np.asarray(ctrl_ad.X.sum(axis=0)).ravel().astype(np.float64)
    var_syms = [str(s).upper() for s in ctrl_ad.var["gene_symbol"].tolist()]
    sym_to_umi: dict[str, float] = {}
    for sym, umi in zip(var_syms, raw_sums):
        sym_to_umi[sym] = sym_to_umi.get(sym, 0.0) + float(umi)

    ctrl_umi_vec = np.array([sym_to_umi.get(g, 0.0) for g in genes], dtype=np.float64)
    measured_mask = np.array([g in sym_to_umi for g in genes], dtype=bool)
    total_umi = float(ctrl_umi_vec.sum())
    ctrl_expr = np.log1p(ctrl_umi_vec * (args.target_sum / total_umi)).astype(np.float32)
    expm1_sum = float(np.expm1(ctrl_expr.astype(np.float64)).sum())
    nz = ctrl_expr[ctrl_expr > 0]
    norm_diag = {
        "n_ctrl_cells": int(ctrl_ad.shape[0]),
        "n_parse_vocab_genes": len(genes),
        "n_genes_present_in_kang": int(measured_mask.sum()),
        "n_genes_nonzero_in_ctrl": int(nz.size),
        "total_aligned_umi": round(total_umi, 1),
        "target_sum": float(args.target_sum),
        "control_expm1_sum": round(expm1_sum, 3),
        "control_mean_all": round(float(ctrl_expr.mean()), 5),
        "control_mean_nonzero": round(float(nz.mean()), 5),
        "parse_bn0_control_expr_running_mean": round(bn0_ctrl_mean, 5),
        "parse_bn0_control_expr_running_std": round(bn0_ctrl_std, 5),
        "calibration_note": (
            "Source top-1000 gene ordering is strictly invariant to target_sum; "
            f"target_sum={args.target_sum:.0f} calibrates CD14+ ctrl mean_nonzero ({float(nz.mean()):.4f}) "
            f"directly to parse ExpressionDecoder bn0.running_mean[12] ({bn0_ctrl_mean:.4f})."
        ),
    }

    baseline = compute_mean_shift_baseline(ctrl_expr, genes, parse_md)

    # 3. Build exact README.md cytokine prompt for IFNB1
    # README.md line 343: "Write the cytokine as its gene name followed by that gene's knowledge-graph
    # sentence from `kg_sentences.json`. For example, write IFN-gamma as `IFNG` plus its sentence."
    # Since kg_sentences['IFNB1'] already begins with line 0 == 'IFNB1\nIFNB1 functional IFNAR1...',
    # using kg_sentences['IFNB1'].strip() starts directly with 'IFNB1\n...' without duplicating 'IFNB1'.
    kg = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    ifnb1_kg = kg["IFNB1"].strip()
    ifnb1_partners = extract_kg_partners(ifnb1_kg, target_gene="IFNB1")
    pert_text = ifnb1_kg
    prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)

    # 4. Run CellGemma-E4B ONCE (greedy temperature=0.0, max_new_tokens=512)
    rt = CellGemmaRuntime(
        precision_mode="nf4_4bit_auto_offload",
        offload_strategy="ple_cpu_resident",
        skip_ple_projections=True,
    )
    load_rep = rt.load()
    print(
        f"[IFNB1] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )
    try:
        gen = rt.generate(
            prompt,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
    finally:
        rt.unload()

    print(
        f"[IFNB1] Generated {gen.generated_n_tokens} tok in {gen.elapsed_s}s ({gen.tok_per_s} tok/s), "
        f"eos={gen.stopped_by_eos}",
        flush=True,
    )

    # Save raw generation JSON immediately before post-processing
    up_genes, down_genes = parse_genes(gen.raw_text, gene_to_idx)
    RAW_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_OUT_PATH.write_text(
        json.dumps(
            {
                "load_report": load_rep.to_dict(),
                "normalization": norm_diag,
                "perturbation_text": pert_text,
                "prompt": prompt,
                "generation": gen.to_dict(),
                "up_genes": up_genes,
                "down_genes": down_genes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 5. Reconstruct via ExpressionDecoderNumpy (pure NumPy exact match)
    pred_expr, pred_lfc = reconstruct_numpy(
        up_genes, down_genes, genes, ctrl_expr, baseline, decoder_np
    )
    pred_resid = (pred_expr - baseline).astype(np.float32)

    # Decoder-free signed reciprocal-rank score across all 18,330 parse genes
    rr_scores = np.zeros(len(genes), dtype=np.float64)
    for rank, g in enumerate(dedup_preserve_order(up_genes)):
        rr_scores[gene_to_idx[g]] += 1.0 / float(rank + 1)
    for rank, g in enumerate(dedup_preserve_order(down_genes)):
        rr_scores[gene_to_idx[g]] -= 1.0 / float(rank + 1)

    # 6. Align against observed Kang CD14+ LFC and AlphaGenome 2 Arm A metrics
    cd14_df = pd.read_parquet(str(CD14_LFC_PARQUET))
    cd14_df["sym_up"] = cd14_df["gene_symbol"].astype(str).str.upper()
    # Aggregate duplicate symbols if any by keeping highest stim+ctrl UMI row
    cd14_df["_tot"] = cd14_df["eval_ctrl_umi"] + cd14_df["eval_stim_umi"]
    cd14_dedup = cd14_df.sort_values("_tot", ascending=False).drop_duplicates("sym_up")
    obs_lfc_map = dict(zip(cd14_dedup["sym_up"], cd14_dedup["eval_log2fc_cpm1"]))
    obs_ctrl_cpm_map = dict(zip(cd14_dedup["sym_up"], cd14_dedup["eval_ctrl_cpm"]))
    obs_stim_cpm_map = dict(zip(cd14_dedup["sym_up"], cd14_dedup["eval_stim_cpm"]))

    obs_lfc_vec = np.array([obs_lfc_map.get(g, np.nan) for g in genes], dtype=np.float64)
    overlap_mask = np.isfinite(obs_lfc_vec)
    expressed_overlap_mask = overlap_mask & np.array(
        [(obs_ctrl_cpm_map.get(g, 0.0) + obs_stim_cpm_map.get(g, 0.0)) > 0.0 for g in genes],
        dtype=bool,
    )

    # Token diagnostics & decoder-free metrics vs observed Kang CD14+ LFC
    token_diag = compute_token_diagnostics(
        gen.raw_text,
        gene_to_idx,
        kg_partners=ifnb1_partners,
        target_gene="IFNB1",
        true_resid=np.where(overlap_mask, obs_lfc_vec, 0.0),
        measured_mask=expressed_overlap_mask,
    )
    decoder_free_obs = compute_decoder_free_metrics(
        up_genes,
        down_genes,
        gene_to_idx,
        np.where(overlap_mask, obs_lfc_vec, 0.0),
        measured_mask=expressed_overlap_mask,
    )

    # Compare on all overlapping Kang genes (and expressed overlapping genes)
    corr_all_overlap = {
        "pred_lfc_vs_obs_log2fc": _corr_pair(pred_lfc[overlap_mask], obs_lfc_vec[overlap_mask]),
        "pred_resid_vs_obs_log2fc": _corr_pair(pred_resid[overlap_mask], obs_lfc_vec[overlap_mask]),
        "rr_score_vs_obs_log2fc": _corr_pair(rr_scores[overlap_mask], obs_lfc_vec[overlap_mask]),
    }
    corr_expressed_overlap = {
        "pred_lfc_vs_obs_log2fc": _corr_pair(
            pred_lfc[expressed_overlap_mask], obs_lfc_vec[expressed_overlap_mask]
        ),
        "pred_resid_vs_obs_log2fc": _corr_pair(
            pred_resid[expressed_overlap_mask], obs_lfc_vec[expressed_overlap_mask]
        ),
        "rr_score_vs_obs_log2fc": _corr_pair(
            rr_scores[expressed_overlap_mask], obs_lfc_vec[expressed_overlap_mask]
        ),
    }

    # Compare on AlphaGenome 2 Arm A 155 genes (and within the 80 isg_up genes)
    arm_a = pd.read_parquet(str(ARM_A_PARQUET))
    arm_a["sym_up"] = arm_a["gene_symbol"].astype(str).str.upper()
    arm_a["in_parse_vocab"] = arm_a["sym_up"].isin(gene_to_idx)
    arm_a_matched = arm_a[arm_a["in_parse_vocab"]].copy()
    arm_idxs = np.array([gene_to_idx[g] for g in arm_a_matched["sym_up"]], dtype=np.int64)

    arm_a_matched["cg_pred_lfc"] = pred_lfc[arm_idxs]
    arm_a_matched["cg_pred_resid"] = pred_resid[arm_idxs]
    arm_a_matched["cg_rr_score"] = rr_scores[arm_idxs]
    arm_a_matched["cg_in_up"] = arm_a_matched["sym_up"].isin(set(up_genes))
    arm_a_matched["cg_in_down"] = arm_a_matched["sym_up"].isin(set(down_genes))

    def _arm_corrs(df_sub: pd.DataFrame) -> dict[str, Any]:
        targets = {
            "obs_eval_log2fc_cpm1": df_sub["eval_log2fc_cpm1"].to_numpy(),
            "ag2_delta_scalar_score": df_sub["delta_scalar_score"].to_numpy(),
            "ag2_dist_rewire_energy_frac": df_sub["dist_rewire_energy_frac"].to_numpy(),
            "ag2_full_rewire_energy_frac": df_sub["full_rewire_energy_frac"].to_numpy(),
        }
        cg_sigs = {
            "cg_pred_lfc": df_sub["cg_pred_lfc"].to_numpy(),
            "cg_pred_resid": df_sub["cg_pred_resid"].to_numpy(),
            "cg_rr_score": df_sub["cg_rr_score"].to_numpy(),
        }
        out: dict[str, Any] = {
            "n_genes": int(len(df_sub)),
            "n_predicted_up": int(df_sub["cg_in_up"].sum()),
            "n_predicted_down": int(df_sub["cg_in_down"].sum()),
        }
        for s_name, s_vec in cg_sigs.items():
            out[s_name] = {t_name: _corr_pair(s_vec, t_vec) for t_name, t_vec in targets.items()}
        return out

    arm_a_all_corrs = _arm_corrs(arm_a_matched)
    arm_a_isg_corrs = _arm_corrs(arm_a_matched[arm_a_matched["panel_group"] == "isg_up"])

    # Breakdown of CellGemma predicted up/down hit rates by Arm A panel_group
    panel_hit_rates: dict[str, Any] = {}
    for grp, gdf in arm_a_matched.groupby("panel_group"):
        panel_hit_rates[str(grp)] = {
            "n_genes": int(len(gdf)),
            "n_pred_up": int(gdf["cg_in_up"].sum()),
            "n_pred_down": int(gdf["cg_in_down"].sum()),
            "mean_cg_pred_lfc": round(float(gdf["cg_pred_lfc"].mean()), 5),
            "mean_cg_pred_resid": round(float(gdf["cg_pred_resid"].mean()), 5),
            "mean_obs_log2fc": round(float(gdf["eval_log2fc_cpm1"].mean()), 5),
            "mean_ag2_delta_scalar": round(float(gdf["delta_scalar_score"].mean()), 5),
        }

    # Save raw generation JSON
    RAW_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_OUT_PATH.write_text(
        json.dumps(
            {
                "load_report": load_rep.to_dict(),
                "normalization": norm_diag,
                "perturbation_text": pert_text,
                "prompt": prompt,
                "generation": gen.to_dict(),
                "up_genes": up_genes,
                "down_genes": down_genes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "task": "Stage A Task #3: CellGemma parse + IFNB1 Cross-Model Check on Kang CD14+ Monocytes",
        "strictly_training_free": True,
        "load_report": load_rep.to_dict(),
        "normalization": norm_diag,
        "generation_summary": {
            "prompt_n_tokens": gen.prompt_n_tokens,
            "generated_n_tokens": gen.generated_n_tokens,
            "elapsed_s": gen.elapsed_s,
            "tok_per_s": gen.tok_per_s,
            "stopped_by_eos": gen.stopped_by_eos,
            "temperature": gen.temperature,
            "max_new_tokens": gen.max_new_tokens,
            "seed": gen.seed,
        },
        "token_diagnostics": token_diag,
        "top25_up_genes": up_genes[:25],
        "top25_down_genes": down_genes[:25],
        "decoder_free_vs_obs_cd14_lfc": decoder_free_obs,
        "correlations_all_overlapping_kang_genes": corr_all_overlap,
        "correlations_expressed_overlapping_kang_genes": corr_expressed_overlap,
        "arm_a_matched_count": f"{len(arm_a_matched)}/{len(arm_a)}",
        "arm_a_missing_genes": sorted(set(arm_a["sym_up"]) - set(arm_a_matched["sym_up"])),
        "arm_a_panel_group_summary": panel_hit_rates,
        "correlations_arm_a_all_155": arm_a_all_corrs,
        "correlations_arm_a_isg_up_80": arm_a_isg_corrs,
    }
    SUMMARY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STAGE A TASK #3: CELLGEMMA parse + IFNB1 CROSS-MODEL SUMMARY ===", flush=True)
    print(f"len_up={token_diag['len_up']}, len_down={token_diag['len_down']}, valid_vocab_frac={token_diag['valid_vocab_frac']}", flush=True)
    print(f"Top 25 +GENEs: {' '.join(up_genes[:25])}", flush=True)
    print(f"Top 25 -GENEs: {' '.join(down_genes[:25])}", flush=True)
    print(f"IFNB1 STRING-copy: {token_diag['string_copy_stats']}", flush=True)
    print(f"Decoder-free vs obs CD14+ LFC: P@50={decoder_free_obs['precision_at_50']:.3f}, R@50={decoder_free_obs['recall_at_50']:.3f}, NDCG@100={decoder_free_obs['ndcg_at_100']:.3f}, pred_Sp={decoder_free_obs['signed_rank_spearman_pred_only']:+.3f}", flush=True)
    print("Arm A (155) correlations:", json.dumps(arm_a_all_corrs, indent=2), flush=True)
    print("Arm A ISG-up (80) correlations:", json.dumps(arm_a_isg_corrs, indent=2), flush=True)
    print("Arm A panel_group breakdown:", json.dumps(panel_hit_rates, indent=2), flush=True)
    print(f"Saved summary to {SUMMARY_OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

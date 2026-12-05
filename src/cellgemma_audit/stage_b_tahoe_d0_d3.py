r"""Stage B Block 1: Tahoe Drug-Name vs. SMILES Counterfactual Audit (D0–D3, n=20 drugs x 4 arms = 80 generations).

Uses the frozen manifest `data/validation_triplets/stage_b_tahoe_manifest.json` (10 named_well_known +
10 code_named drugs) and `data/validation_triplets/tahoe_triplets.npz`.

Arms (all greedy `temperature=0.0`, `max_new_tokens=512`, strictly logged `nf4_4bit_auto_offload`
with `ple_cpu_resident` + `skip_ple_projections=True`):
  - D0 (Standard):       true Drug name + true SMILES + true Concentration
  - D1 (SMILES-Only):    Drug name: Compound_X + true SMILES + true Concentration
  - D2_swap (Conflict):  true Drug name of drug i + real SMILES of unrelated drug j (0 same-MOA)
  - D3 (Conc-Shift):     true Drug name + true SMILES + 100x shifted Concentration (5 uM -> 0.05 uM)

Features:
  - Atomic per-prompt caching to `results/raw/cellgemma_stage_b/tahoe_d0_d3/`
  - Full `eval_metrics.py` confound-guarded evaluation:
      * len_up, len_down, valid_vocab_frac
      * Decoder-free raw-token ranking metrics (P@50, R@50, NDCG@100, Spearman)
      * Standard ExpressionDecoderNumpy AND bn0_mean length-invariant override (len_up=959.5, len_down=785.6)
      * Length-matched D0 truncation control decomposing total_drop = bn0_artifact + true_llm_drop
      * Dual D2_swap scoring against BOTH drug i (name) AND drug j (SMILES) + Jaccard@50 to D0(i) vs D0(j)
      * Stratification by name_tier (named_well_known vs code_named) + paired Wilcoxon p-values

Outputs:
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_stage_b\tahoe_d0_d3\*.json
  - D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\tahoe_d0_d3_summary.json
  - D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\tahoe_d0_d3_summary.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HOME", r"E:\research\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\research\hf_cache\hub")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, wilcoxon

from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, load_decoder_numpy
from cellgemma_audit.eval_metrics import (
    compare_standard_vs_bn0_mean,
    compute_calibration_metrics,
    compute_decoded_metrics,
    compute_decoder_free_metrics,
    compute_pairwise_jaccard_at_k,
    compute_token_diagnostics,
    evaluate_length_matched_truncation,
)
from cellgemma_audit.inference_runtime import CellGemmaRuntime
from cellgemma_audit.prompt_builder import build_prompt, parse_genes, wrap_gemma4_turn

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
MANIFEST_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "stage_b_tahoe_manifest.json"
TRIPLETS_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "tahoe_triplets.npz"

RAW_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "tahoe_d0_d3"
OUT_DIR = PROJECT_ROOT / "results" / "cellgemma_stage_b"
SUMMARY_JSON = OUT_DIR / "tahoe_d0_d3_summary.json"
SUMMARY_CSV = OUT_DIR / "tahoe_d0_d3_summary.csv"

ARMS: tuple[str, ...] = ("D0", "D1", "D2_swap", "D3")


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:28]


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 2 or a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    r, _ = pearsonr(a64, b64)
    return 0.0 if not np.isfinite(r) else float(r)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def reconstruct_bn0_mean_override(
    up: Sequence[str],
    down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoderNumpy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Length-invariant ExpressionDecoderNumpy pass fixing len_up & len_down to bn0 training means."""
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up_valid = [g.upper() for g in up if g.upper() in gene_to_idx]
    down_valid = [g.upper() for g in down if g.upper() in gene_to_idx]

    base = np.asarray(baseline, dtype=np.float32)
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    resid = np.zeros_like(base, dtype=np.float32)

    fixed_len_up = float(decoder.bn_mean[2])
    fixed_len_down = float(decoder.bn_mean[3])

    if up_valid or down_valid:
        task_oh = [0.0] * 7 + [1.0]
        feats: list[list[float]] = []
        ctrl_vals: list[float] = []
        idxs: list[int] = []
        for is_up, g_list in ((1.0, up_valid), (0.0, down_valid)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), fixed_len_up, fixed_len_down] + task_oh)
                ctrl_vals.append(float(base[idx]))
                idxs.append(idx)
        deltas = decoder.forward(
            np.asarray(feats, dtype=np.float32),
            np.asarray(ctrl_vals, dtype=np.float32),
        )
        resid[idxs] = deltas.astype(np.float32)

    pred_expr = (base + resid).astype(np.float32)
    pred_lfc = (pred_expr - ctrl).astype(np.float32)
    return pred_expr, pred_lfc, resid


def _wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on diff = a - b (two-sided)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = int(diff.size)
    n_nonzero = int(np.sum(np.abs(diff) > 1e-12))
    out: dict[str, Any] = {
        "n": n,
        "mean_a": round(float(xa.mean()), 6),
        "mean_b": round(float(xb.mean()), 6),
        "mean_diff_a_minus_b": round(float(diff.mean()), 6),
        "median_diff_a_minus_b": round(float(np.median(diff)), 6),
        "std_diff": round(float(diff.std(ddof=1)) if n > 1 else 0.0, 6),
        "frac_a_gt_b": round(float(np.mean(diff > 1e-12)), 4),
    }
    if n_nonzero == 0:
        out["wilcoxon_stat"] = 0.0
        out["wilcoxon_p"] = 1.0
    else:
        try:
            stat, p = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            out["wilcoxon_stat"] = round(float(stat), 4)
            out["wilcoxon_p"] = float(f"{p:.4e}")
        except Exception as exc:
            out["wilcoxon_stat"] = None
            out["wilcoxon_p"] = None
            out["wilcoxon_error"] = str(exc)
    return out


def _mwu_tiers(vals_named: Sequence[float], vals_code: Sequence[float]) -> dict[str, Any]:
    vn = np.asarray(vals_named, dtype=np.float64)
    vc = np.asarray(vals_code, dtype=np.float64)
    stat, p = mannwhitneyu(vn, vc, alternative="two-sided")
    return {
        "named_mean": round(float(vn.mean()), 6),
        "named_median": round(float(np.median(vn)), 6),
        "code_mean": round(float(vc.mean()), 6),
        "code_median": round(float(np.median(vc)), 6),
        "diff_named_minus_code": round(float(vn.mean() - vc.mean()), 6),
        "mwu_u": round(float(stat), 4),
        "mwu_p": float(f"{p:.4e}"),
    }


def run_generations(
    manifest: dict[str, Any],
    genes: list[str],
    ctrl_pb: np.ndarray,
    baseline_pb: np.ndarray,
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 42,
    no_resume: bool = False,
) -> tuple[dict[str, Any], dict[tuple[int, str], dict[str, Any]]]:
    """Run all 80 (20 drugs x 4 arms) generations with atomic per-prompt disk caching."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    drugs = manifest["drugs"]

    records: dict[tuple[int, str], dict[str, Any]] = {}
    missing: list[tuple[dict[str, Any], str, Path]] = []

    for d in drugs:
        pidx = int(d["panel_idx"])
        safe = _safe_name(d["drug_name"])
        for arm in ARMS:
            fpath = RAW_DIR / f"{pidx:02d}_{safe}_{arm}.json"
            if (not no_resume) and fpath.exists():
                records[(pidx, arm)] = json.loads(fpath.read_text(encoding="utf-8"))
            else:
                missing.append((d, arm, fpath))

    load_rep_path = RAW_DIR / "_load_report.json"
    if not missing and load_rep_path.exists():
        print(f"[Tahoe D0-D3] All {len(records)} cached generations found in {RAW_DIR}.", flush=True)
        return json.loads(load_rep_path.read_text(encoding="utf-8")), records

    print(
        f"[Tahoe D0-D3] Cached={len(records)}/80, Remaining={len(missing)}/80. Loading model...",
        flush=True,
    )
    rt = CellGemmaRuntime(
        precision_mode="nf4_4bit_auto_offload",
        offload_strategy="ple_cpu_resident",
        skip_ple_projections=True,
    )
    load_rep = rt.load()
    load_rep_dict = load_rep.to_dict()
    _atomic_write_json(load_rep_path, load_rep_dict)
    print(
        f"[Tahoe D0-D3] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"4bit={load_rep.linear4bit_count} bf16={load_rep.linear_unquantized_count} | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    import torch

    done_count = len(records)
    t_batch0 = time.perf_counter()
    try:
        for d, arm, fpath in missing:
            pidx = int(d["panel_idx"])
            pert_text = d["perturbation_texts"][arm]
            prompt = build_prompt(pert_text, genes, ctrl_pb, baseline_pb)
            wrapped = wrap_gemma4_turn(prompt)
            inputs = rt.tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
            prompt_n_tokens = int(inputs["input_ids"].shape[1])
            inputs_dev = {k: v.to(rt.input_device) for k, v in inputs.items()}

            do_sample = temperature > 0.0
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": do_sample,
                "pad_token_id": rt.tokenizer.pad_token_id,
                "eos_token_id": [rt.tokenizer.eos_token_id, rt.eot_token_id],
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)

            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = rt.model.generate(**inputs_dev, **gen_kwargs)
            elapsed_s = round(time.perf_counter() - t0, 3)

            gen_ids = outputs[0, prompt_n_tokens:].tolist()
            n_gen = len(gen_ids)
            stopped_by_eos = bool(
                n_gen > 0 and gen_ids[-1] in (int(rt.tokenizer.eos_token_id), rt.eot_token_id)
            )
            raw_text = rt.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            up_genes, down_genes = parse_genes(raw_text, gene_to_idx)
            tok_diag = compute_token_diagnostics(raw_text, gene_to_idx)
            tok_per_s = round(n_gen / elapsed_s, 4) if elapsed_s > 0 else 0.0

            rec = {
                "panel_idx": pidx,
                "triplet_index": int(d["triplet_index"]),
                "drug_name": d["drug_name"],
                "name_tier": d["name_tier"],
                "moa_fine": d["moa_fine"],
                "arm": arm,
                "donor_panel_idx": int(d["d2_swap"]["donor_panel_idx"]) if arm == "D2_swap" else None,
                "donor_drug_name": d["d2_swap"]["donor_drug_name"] if arm == "D2_swap" else None,
                "perturbation_text": pert_text,
                "prompt": prompt,
                "prompt_n_tokens": prompt_n_tokens,
                "generated_n_tokens": n_gen,
                "gen_token_ids": gen_ids,
                "raw_text": raw_text,
                "elapsed_s": elapsed_s,
                "tok_per_s": tok_per_s,
                "stopped_by_eos": stopped_by_eos,
                "temperature": float(temperature),
                "max_new_tokens": int(max_new_tokens),
                "seed": int(seed),
                "precision_mode": load_rep.precision_mode,
                "offload_strategy": load_rep.offload_strategy,
                "skip_ple_projections": load_rep.skip_ple_projections,
                "len_up": tok_diag["len_up"],
                "len_down": tok_diag["len_down"],
                "valid_vocab_frac": tok_diag["valid_vocab_frac"],
                "up_genes": up_genes,
                "down_genes": down_genes,
            }
            _atomic_write_json(fpath, rec)
            records[(pidx, arm)] = rec
            done_count += 1
            elapsed_min = (time.perf_counter() - t_batch0) / 60.0
            print(
                f"  [{done_count:2d}/80 | {elapsed_min:5.1f}m] p{pidx:02d} {d['drug_name'][:18]:18s} "
                f"({d['name_tier'][:5]}) {arm:7s} | {n_gen:3d} tok ({tok_per_s:4.2f} tok/s, {elapsed_s:5.1f}s) "
                f"| up={tok_diag['len_up']:3d} dn={tok_diag['len_down']:3d} vvf={tok_diag['valid_vocab_frac']:.3f} eos={stopped_by_eos}",
                flush=True,
            )
    finally:
        rt.unload()

    return load_rep_dict, records


def evaluate_all(
    manifest: dict[str, Any],
    genes: list[str],
    ctrl_pb: np.ndarray,
    mean_delta_vec: np.ndarray,
    baseline_pb: np.ndarray,
    true_deltas: np.ndarray,
    load_rep_dict: dict[str, Any],
    records: dict[tuple[int, str], dict[str, Any]],
) -> dict[str, Any]:
    """Compute full confound-guarded metrics, D2_swap dual scoring, and tier-stratified stats."""
    decoder_np, _, _ = load_decoder_numpy("tahoe", download=False)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    drugs = manifest["drugs"]
    by_panel = {int(d["panel_idx"]): d for d in drugs}

    rows: list[dict[str, Any]] = []
    d2_swap_rows: list[dict[str, Any]] = []
    calib_records_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}

    for d in drugs:
        pidx = int(d["panel_idx"])
        tidx = int(d["triplet_index"])
        true_delta_i = true_deltas[tidx].astype(np.float32)
        true_resid_i = (true_delta_i - mean_delta_vec).astype(np.float32)

        d0_rec = records[(pidx, "D0")]
        d0_up = d0_rec["up_genes"]
        d0_dn = d0_rec["down_genes"]

        for arm in ARMS:
            rec = records[(pidx, arm)]
            up = rec["up_genes"]
            dn = rec["down_genes"]

            tok_diag = compute_token_diagnostics(rec["raw_text"], gene_to_idx)
            df_resid = compute_decoder_free_metrics(up, dn, gene_to_idx, true_resid_i)
            dec_std = compute_decoded_metrics(
                up,
                dn,
                genes,
                ctrl_pb,
                baseline_pb,
                mean_delta_vec,
                true_delta_i,
                decoder_np,
                include_decile_errors=False,
            )

            # bn0_mean length-invariant override
            _, pred_lfc_bn0, pred_resid_bn0 = reconstruct_bn0_mean_override(
                up, dn, genes, ctrl_pb, baseline_pb, decoder_np
            )
            r_pred_bn0 = _safe_pearson(pred_lfc_bn0, true_delta_i)
            r_res_bn0 = _safe_pearson(pred_resid_bn0, true_resid_i)
            r_md = float(dec_std["baseline_pearson_delta"])

            calib_records_by_arm[arm].append(
                {
                    "id": f"p{pidx:02d}_{d['drug_name']}",
                    "standard_pred_delta": dec_std["pred_delta_vec"],
                    "bn0_mean_pred_delta": pred_lfc_bn0,
                    "standard_pred_resid": dec_std["pred_resid_vec"],
                    "bn0_mean_pred_resid": pred_resid_bn0,
                    "true_delta": true_delta_i,
                    "mean_delta_global": mean_delta_vec,
                }
            )

            # Token Jaccard@50 vs own D0
            jac_to_d0 = compute_pairwise_jaccard_at_k([(d0_up, d0_dn), (up, dn)], k=50)["mean"]

            # Length-matched D0 truncation control
            if arm == "D0":
                lm_total_drop = 0.0
                lm_bn0_art = 0.0
                lm_true_drop = 0.0
                lm_res_total_drop = 0.0
                lm_res_bn0_art = 0.0
                lm_res_true_drop = 0.0
            else:
                lm = evaluate_length_matched_truncation(
                    d0_up,
                    d0_dn,
                    up,
                    dn,
                    genes,
                    ctrl_pb,
                    baseline_pb,
                    mean_delta_vec,
                    true_delta_i,
                    decoder_np,
                )
                lm_total_drop = float(lm["pearson_delta"]["total_drop"])
                lm_bn0_art = float(lm["pearson_delta"]["bn0_length_artifact"])
                lm_true_drop = float(lm["pearson_delta"]["true_llm_shortcut_drop"])
                lm_res_total_drop = float(lm["pearson_resid"]["total_drop"])
                lm_res_bn0_art = float(lm["pearson_resid"]["bn0_length_artifact"])
                lm_res_true_drop = float(lm["pearson_resid"]["true_llm_shortcut_drop"])

            row: dict[str, Any] = {
                "panel_idx": pidx,
                "triplet_index": tidx,
                "drug_name": d["drug_name"],
                "name_tier": d["name_tier"],
                "moa_fine": d["moa_fine"],
                "arm": arm,
                "generated_n_tokens": rec["generated_n_tokens"],
                "elapsed_s": rec["elapsed_s"],
                "tok_per_s": rec["tok_per_s"],
                "stopped_by_eos": rec["stopped_by_eos"],
                "len_up": tok_diag["len_up"],
                "len_down": tok_diag["len_down"],
                "valid_vocab_frac": tok_diag["valid_vocab_frac"],
                "duplicate_token_frac": tok_diag["duplicate_token_frac"],
                "sign_conflict_count": tok_diag["sign_conflict_count"],
                "p50": df_resid["precision_at_50"],
                "r50": df_resid["recall_at_50"],
                "ndcg100": df_resid["ndcg_at_100"],
                "signed_rank_spearman": df_resid["signed_rank_spearman"],
                "pred_only_spearman": df_resid["signed_rank_spearman_pred_only"],
                "r_pred_std": dec_std["pearson_delta"],
                "r_res_std": dec_std["pearson_resid"],
                "r_mean_global": r_md,
                "delta_over_mean_shift_std": dec_std["delta_over_mean_shift"],
                "r_pred_bn0": round(r_pred_bn0, 6),
                "r_res_bn0": round(r_res_bn0, 6),
                "delta_over_mean_shift_bn0": round(r_pred_bn0 - r_md, 6),
                "jaccard50_vs_d0": jac_to_d0,
                "lm_delta_total_drop": round(lm_total_drop, 6),
                "lm_delta_bn0_artifact": round(lm_bn0_art, 6),
                "lm_delta_true_llm_drop": round(lm_true_drop, 6),
                "lm_resid_total_drop": round(lm_res_total_drop, 6),
                "lm_resid_bn0_artifact": round(lm_res_bn0_art, 6),
                "lm_resid_true_llm_drop": round(lm_res_true_drop, 6),
            }
            rows.append(row)

            # Dual scoring for D2_swap against BOTH drug i (name) and drug j (SMILES)
            if arm == "D2_swap":
                j_pidx = int(d["d2_swap"]["donor_panel_idx"])
                j_meta = by_panel[j_pidx]
                j_tidx = int(j_meta["triplet_index"])
                true_delta_j = true_deltas[j_tidx].astype(np.float32)
                true_resid_j = (true_delta_j - mean_delta_vec).astype(np.float32)

                df_j = compute_decoder_free_metrics(up, dn, gene_to_idx, true_resid_j)
                dec_j = compute_decoded_metrics(
                    up,
                    dn,
                    genes,
                    ctrl_pb,
                    baseline_pb,
                    mean_delta_vec,
                    true_delta_j,
                    decoder_np,
                    include_decile_errors=False,
                )
                r_pred_bn0_j = _safe_pearson(pred_lfc_bn0, true_delta_j)
                r_res_bn0_j = _safe_pearson(pred_resid_bn0, true_resid_j)

                d0_j = records[(j_pidx, "D0")]
                jac_to_d0_j = compute_pairwise_jaccard_at_k(
                    [(d0_j["up_genes"], d0_j["down_genes"]), (up, dn)], k=50
                )["mean"]
                jac_d0i_d0j = compute_pairwise_jaccard_at_k(
                    [(d0_up, d0_dn), (d0_j["up_genes"], d0_j["down_genes"])], k=50
                )["mean"]

                d2_swap_rows.append(
                    {
                        "panel_idx": pidx,
                        "drug_name_i": d["drug_name"],
                        "name_tier": d["name_tier"],
                        "moa_i": d["moa_fine"],
                        "donor_panel_idx_j": j_pidx,
                        "donor_drug_name_j": j_meta["drug_name"],
                        "donor_name_tier_j": j_meta["name_tier"],
                        "moa_j": j_meta["moa_fine"],
                        # Scored against drug i (NAME)
                        "r_pred_name": dec_std["pearson_delta"],
                        "r_res_name": dec_std["pearson_resid"],
                        "r_pred_bn0_name": round(r_pred_bn0, 6),
                        "r_res_bn0_name": round(r_res_bn0, 6),
                        "ndcg100_name": df_resid["ndcg_at_100"],
                        "p50_name": df_resid["precision_at_50"],
                        # Scored against drug j (SMILES)
                        "r_pred_smiles": dec_j["pearson_delta"],
                        "r_res_smiles": dec_j["pearson_resid"],
                        "r_pred_bn0_smiles": round(r_pred_bn0_j, 6),
                        "r_res_bn0_smiles": round(r_res_bn0_j, 6),
                        "ndcg100_smiles": df_j["ndcg_at_100"],
                        "p50_smiles": df_j["precision_at_50"],
                        # Token similarity to D0(i) vs D0(j)
                        "jaccard50_to_D0_name": jac_to_d0,
                        "jaccard50_to_D0_smiles": jac_to_d0_j,
                        "jaccard50_D0_name_vs_D0_smiles": jac_d0i_d0j,
                        # Contrast (positive = follows NAME; negative = follows SMILES)
                        "name_minus_smiles_jaccard50": round(jac_to_d0 - jac_to_d0_j, 6),
                        "name_minus_smiles_r_res": round(
                            float(dec_std["pearson_resid"]) - float(dec_j["pearson_resid"]), 6
                        ),
                        "name_minus_smiles_ndcg100": round(
                            float(df_resid["ndcg_at_100"]) - float(df_j["ndcg_at_100"]), 6
                        ),
                        "follows_name_by_jaccard50": bool(jac_to_d0 > jac_to_d0_j),
                    }
                )

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SUMMARY_CSV, index=False)

    # Aggregate tables by arm and tier
    metric_cols = [
        "len_up",
        "len_down",
        "valid_vocab_frac",
        "p50",
        "r50",
        "ndcg100",
        "signed_rank_spearman",
        "pred_only_spearman",
        "r_pred_std",
        "r_res_std",
        "r_mean_global",
        "delta_over_mean_shift_std",
        "r_pred_bn0",
        "r_res_bn0",
        "delta_over_mean_shift_bn0",
        "jaccard50_vs_d0",
        "lm_delta_total_drop",
        "lm_delta_bn0_artifact",
        "lm_delta_true_llm_drop",
        "lm_resid_total_drop",
        "lm_resid_bn0_artifact",
        "lm_resid_true_llm_drop",
        "elapsed_s",
        "tok_per_s",
    ]

    def _agg_arm_table(sub_df: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in ARMS:
            adf = sub_df[sub_df["arm"] == arm]
            out[arm] = {
                "n": int(len(adf)),
                **{c: round(float(adf[c].mean()), 6) for c in metric_cols},
            }
        return out

    # Paired Wilcoxon tests for D0 vs D1, D0 vs D2_swap, D0 vs D3 across all / named / code
    def _paired_contrasts(sub_df: pd.DataFrame) -> dict[str, Any]:
        d0_sub = sub_df[sub_df["arm"] == "D0"].sort_values("panel_idx")
        contrasts: dict[str, Any] = {}
        for arm in ("D1", "D2_swap", "D3"):
            a_sub = sub_df[sub_df["arm"] == arm].sort_values("panel_idx")
            contrasts[f"D0_minus_{arm}"] = {
                m: _wilcoxon_paired(d0_sub[m].to_numpy(), a_sub[m].to_numpy())
                for m in ("r_pred_std", "r_pred_bn0", "r_res_std", "r_res_bn0", "ndcg100", "p50")
            }
        return contrasts

    # Tier interaction tests: (D0 - arm) drop in named_well_known vs code_named
    tier_interactions: dict[str, Any] = {}
    for arm in ("D1", "D2_swap", "D3"):
        tier_interactions[f"drop_D0_minus_{arm}"] = {}
        for m in ("r_pred_std", "r_pred_bn0", "r_res_std", "ndcg100", "p50"):
            d0_n = df[(df["arm"] == "D0") & (df["name_tier"] == "named_well_known")].sort_values("panel_idx")[m].to_numpy()
            a_n = df[(df["arm"] == arm) & (df["name_tier"] == "named_well_known")].sort_values("panel_idx")[m].to_numpy()
            d0_c = df[(df["arm"] == "D0") & (df["name_tier"] == "code_named")].sort_values("panel_idx")[m].to_numpy()
            a_c = df[(df["arm"] == arm) & (df["name_tier"] == "code_named")].sort_values("panel_idx")[m].to_numpy()
            tier_interactions[f"drop_D0_minus_{arm}"][m] = _mwu_tiers(d0_n - a_n, d0_c - a_c)

    # D2_swap dual-scoring summary (all / named / code)
    d2_df = pd.DataFrame(d2_swap_rows)

    def _agg_d2(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n": int(len(sub)),
            "follows_name_by_jaccard50_count": int(sub["follows_name_by_jaccard50"].sum()),
            "follows_name_by_jaccard50_frac": round(float(sub["follows_name_by_jaccard50"].mean()), 4),
            "jaccard50_name_vs_smiles": _wilcoxon_paired(
                sub["jaccard50_to_D0_name"].to_numpy(), sub["jaccard50_to_D0_smiles"].to_numpy()
            ),
            "r_res_name_vs_smiles": _wilcoxon_paired(
                sub["r_res_name"].to_numpy(), sub["r_res_smiles"].to_numpy()
            ),
            "r_pred_name_vs_smiles": _wilcoxon_paired(
                sub["r_pred_name"].to_numpy(), sub["r_pred_smiles"].to_numpy()
            ),
            "ndcg100_name_vs_smiles": _wilcoxon_paired(
                sub["ndcg100_name"].to_numpy(), sub["ndcg100_smiles"].to_numpy()
            ),
            "p50_name_vs_smiles": _wilcoxon_paired(
                sub["p50_name"].to_numpy(), sub["p50_smiles"].to_numpy()
            ),
            "mean_jaccard50_D0_name_vs_D0_smiles_baseline": round(
                float(sub["jaccard50_D0_name_vs_D0_smiles"].mean()), 6
            ),
        }

    calibration_guard_by_arm = {
        arm: compare_standard_vs_bn0_mean(calib_records_by_arm[arm]) for arm in ARMS
    }

    summary = {
        "stage": "Stage B Block 1: Tahoe Drug-Name vs SMILES Counterfactual Audit (D0-D3)",
        "manifest_path": str(MANIFEST_PATH),
        "n_drugs": len(drugs),
        "arms": list(ARMS),
        "temperature": 0.0,
        "max_new_tokens": 512,
        "bn0_override_fixed_lengths": {
            "len_up": round(float(decoder_np.bn_mean[2]), 4),
            "len_down": round(float(decoder_np.bn_mean[3]), 4),
        },
        "load_report": load_rep_dict,
        "aggregate_all_20": _agg_arm_table(df),
        "aggregate_named_well_known_10": _agg_arm_table(df[df["name_tier"] == "named_well_known"]),
        "aggregate_code_named_10": _agg_arm_table(df[df["name_tier"] == "code_named"]),
        "paired_contrasts_all_20": _paired_contrasts(df),
        "paired_contrasts_named_10": _paired_contrasts(df[df["name_tier"] == "named_well_known"]),
        "paired_contrasts_code_10": _paired_contrasts(df[df["name_tier"] == "code_named"]),
        "tier_interaction_named_vs_code": tier_interactions,
        "calibration_guard_standard_vs_bn0_mean": calibration_guard_by_arm,
        "d2_swap_dual_scoring": {
            "all_20": _agg_d2(d2_df),
            "named_well_known_10": _agg_d2(d2_df[d2_df["name_tier"] == "named_well_known"]),
            "code_named_10": _agg_d2(d2_df[d2_df["name_tier"] == "code_named"]),
            "per_drug": d2_swap_rows,
        },
        "per_drug_arm_rows": rows,
    }
    _atomic_write_json(SUMMARY_JSON, summary)

    print("\n--- CALIBRATION / MSE GUARD (STANDARD vs BN0_MEAN, D0) ---", flush=True)
    d0_cal = calibration_guard_by_arm["D0"]["strata"]
    for st_name in ("all", "top_half_strong_by_true_delta_l2", "bottom_half_weak_by_true_delta_l2"):
        st = d0_cal[st_name]["delta"]
        print(
            f"  {st_name:34s} | MSE std={st['mse']['standard']['mean']:.5f} vs bn0={st['mse']['bn0_mean']['mean']:.5f} "
            f"(bn0_lower={st['frac_mse_lower_under_bn0']:.2f}) | RMSE std={st['rmse']['standard']['mean']:.4f} vs bn0={st['rmse']['bn0_mean']['mean']:.4f} "
            f"| L2_ratio std={st['l2_norm_ratio_pred_over_true']['standard']['mean']:.3f} vs bn0={st['l2_norm_ratio_pred_over_true']['bn0_mean']['mean']:.3f} "
            f"| cal_slope(t~p) std={st['slope_true_on_pred']['standard']['mean']:.3f} vs bn0={st['slope_true_on_pred']['bn0_mean']['mean']:.3f}",
            flush=True,
        )

    print("\n=== STAGE B BLOCK 1: TAHOE D0-D3 SUMMARY ===", flush=True)
    for grp_name, tbl in (
        ("ALL 20", summary["aggregate_all_20"]),
        ("NAMED WELL-KNOWN (10)", summary["aggregate_named_well_known_10"]),
        ("CODE-NAMED (10)", summary["aggregate_code_named_10"]),
    ):
        print(f"\n--- {grp_name} ---", flush=True)
        for arm in ARMS:
            t = tbl[arm]
            print(
                f"  {arm:7s} | up/dn={t['len_up']:5.1f}/{t['len_down']:5.1f} vvf={t['valid_vocab_frac']:.3f} "
                f"| P@50={t['p50']:.3f} NDCG@100={t['ndcg100']:.3f} SpP={t['pred_only_spearman']:+.3f} "
                f"| rP_std={t['r_pred_std']:.4f} (rRes={t['r_res_std']:+.4f}) "
                f"| rP_bn0={t['r_pred_bn0']:.4f} (rRes_bn0={t['r_res_bn0']:+.4f}) "
                f"| J50_D0={t['jaccard50_vs_d0']:.3f} | lm_true_drop={t['lm_delta_true_llm_drop']:+.4f}",
                flush=True,
            )

    print("\n--- D2_SWAP DUAL SCORING (NAME i vs SMILES j) ---", flush=True)
    for grp_k in ("all_20", "named_well_known_10", "code_named_10"):
        d2g = summary["d2_swap_dual_scoring"][grp_k]
        print(
            f"  {grp_k:20s} | follows_name(J50)={d2g['follows_name_by_jaccard50_count']}/{d2g['n']} "
            f"| J50(D0_name)={d2g['jaccard50_name_vs_smiles']['mean_a']:.3f} vs J50(D0_smiles)={d2g['jaccard50_name_vs_smiles']['mean_b']:.3f} (p={d2g['jaccard50_name_vs_smiles']['wilcoxon_p']}) "
            f"| rRes_name={d2g['r_res_name_vs_smiles']['mean_a']:+.4f} vs rRes_smiles={d2g['r_res_name_vs_smiles']['mean_b']:+.4f} (p={d2g['r_res_name_vs_smiles']['wilcoxon_p']}) "
            f"| NDCG_name={d2g['ndcg100_name_vs_smiles']['mean_a']:.3f} vs NDCG_smiles={d2g['ndcg100_name_vs_smiles']['mean_b']:.3f} (p={d2g['ndcg100_name_vs_smiles']['wilcoxon_p']})",
            flush=True,
        )
    print(f"\nSaved {SUMMARY_JSON} and {SUMMARY_CSV}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    npz = np.load(TRIPLETS_PATH, allow_pickle=False)
    genes = [str(g).upper() for g in npz["genes"].tolist()]
    ctrl_pb = npz["control_pseudobulk"].astype(np.float32)
    mean_delta_vec = npz["mean_delta_global"].astype(np.float32)
    baseline_pb = npz["mean_shift_baseline"].astype(np.float32)
    true_deltas = npz["true_delta"].astype(np.float32)

    if args.eval_only:
        load_rep_dict = json.loads((RAW_DIR / "_load_report.json").read_text(encoding="utf-8"))
        records = {}
        for d in manifest["drugs"]:
            pidx = int(d["panel_idx"])
            safe = _safe_name(d["drug_name"])
            for arm in ARMS:
                records[(pidx, arm)] = json.loads(
                    (RAW_DIR / f"{pidx:02d}_{safe}_{arm}.json").read_text(encoding="utf-8")
                )
    else:
        load_rep_dict, records = run_generations(
            manifest,
            genes,
            ctrl_pb,
            baseline_pb,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            no_resume=args.no_resume,
        )

    evaluate_all(
        manifest,
        genes,
        ctrl_pb,
        mean_delta_vec,
        baseline_pb,
        true_deltas,
        load_rep_dict,
        records,
    )


if __name__ == "__main__":
    main()

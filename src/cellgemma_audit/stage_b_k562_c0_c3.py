r"""Stage B Block 2: K562 CRISPRi STRING-Context Ablation (C0–C3_swap, n=20 KDs x 4 arms = 80 generations).

Uses the frozen manifest `data/validation_triplets/stage_b_k562_manifest.json` (exact 20
encode_cells KDs) and `data/validation_triplets/k562_20kd_triplets.npz`.

Arms (all greedy `temperature=0.0`, `max_new_tokens=512`, strictly logged `nf4_4bit_auto_offload`
with `ple_cpu_resident` + `skip_ple_projections=True`):
  - C0 (Standard):       Gene knockdown: {kg_sentences[gene_i].strip()}
  - C1 (Bare Symbol):    Gene knockdown: {gene_i}
  - C2 (Masked Partners):Exact graph-isomorphic masked STRING text (PARTNER_01..20)
  - C3_swap (Conflict):  Gene knockdown: {gene_i}\n{kg_sentences[gene_j].strip()} (0 partner overlap)

Features:
  - Atomic per-prompt caching to `results/raw/cellgemma_stage_b/k562_c0_c3/`
  - Full `eval_metrics.py` confound-guarded evaluation on measured genes (7,753) + full vocab (18,238):
      * len_up, len_down, valid_vocab_frac
      * STRING-copy rate (true DEGs vs FPs + self_predicted) vs partners(i) on all arms AND vs partners(j) on C3_swap
      * Decoder-free raw-token ranking metrics (P@50, R@50, NDCG@100, Spearman)
      * Standard ExpressionDecoderNumpy AND bn0_mean length-invariant override (len_up=1021.9, len_down=624.7)
      * Full calibration guard (`compare_standard_vs_bn0_mean`, stratified by strong vs weak KDs)
      * Length-matched C0 truncation control decomposing total_drop = bn0_artifact + true_llm_drop
      * Dual C3_swap scoring against BOTH gene_i (target symbol) AND gene_j (swapped STRING KG) + J50 to C0(i) vs C0(j)
      * Paired Wilcoxon signed-rank p-values for C0->C1, C0->C2, C0->C3_swap, and C1->C2

Outputs:
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_stage_b\k562_c0_c3\*.json
  - D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\k562_c0_c3_summary.json
  - D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\k562_c0_c3_summary.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HOME", r"E:\research\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\research\hf_cache\hub")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon

from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, load_decoder_numpy
from cellgemma_audit.eval_metrics import (
    compare_standard_vs_bn0_mean,
    compute_decoded_metrics,
    compute_decoder_free_metrics,
    compute_pairwise_jaccard_at_k,
    compute_token_diagnostics,
    evaluate_length_matched_truncation,
)
from cellgemma_audit.inference_runtime import CellGemmaRuntime
from cellgemma_audit.prompt_builder import build_prompt, parse_genes, wrap_gemma4_turn

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
MANIFEST_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "stage_b_k562_manifest.json"
TRIPLETS_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "k562_20kd_triplets.npz"

RAW_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "k562_c0_c3"
OUT_DIR = PROJECT_ROOT / "results" / "cellgemma_stage_b"
SUMMARY_JSON = OUT_DIR / "k562_c0_c3_summary.json"
SUMMARY_CSV = OUT_DIR / "k562_c0_c3_summary.csv"

ARMS: tuple[str, ...] = ("C0", "C1", "C2", "C3_swap")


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
    """Run all 80 (20 KDs x 4 arms) generations with atomic per-prompt disk caching."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    kds = manifest["knockdowns"]

    records: dict[tuple[int, str], dict[str, Any]] = {}
    missing: list[tuple[dict[str, Any], str, Path]] = []

    for kd in kds:
        pidx = int(kd["panel_idx"])
        gene = str(kd["gene"]).upper()
        for arm in ARMS:
            fpath = RAW_DIR / f"{pidx:02d}_{gene}_{arm}.json"
            if (not no_resume) and fpath.exists():
                records[(pidx, arm)] = json.loads(fpath.read_text(encoding="utf-8"))
            else:
                missing.append((kd, arm, fpath))

    load_rep_path = RAW_DIR / "_load_report.json"
    if not missing and load_rep_path.exists():
        print(f"[K562 C0-C3] All {len(records)} cached generations found in {RAW_DIR}.", flush=True)
        return json.loads(load_rep_path.read_text(encoding="utf-8")), records

    print(
        f"[K562 C0-C3] Cached={len(records)}/80, Remaining={len(missing)}/80. Loading model...",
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
        f"[K562 C0-C3] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"4bit={load_rep.linear4bit_count} bf16={load_rep.linear_unquantized_count} | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    import torch

    done_count = len(records)
    t_batch0 = time.perf_counter()
    try:
        for kd, arm, fpath in missing:
            pidx = int(kd["panel_idx"])
            gene = str(kd["gene"]).upper()
            pert_text = kd["perturbation_texts"][arm]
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
                "gene": gene,
                "arm": arm,
                "donor_panel_idx": int(kd["c3_swap"]["donor_panel_idx"]) if arm == "C3_swap" else None,
                "donor_gene": kd["c3_swap"]["donor_gene"] if arm == "C3_swap" else None,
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
                f"  [{done_count:2d}/80 | {elapsed_min:5.1f}m] p{pidx:02d} {gene:8s} {arm:7s} "
                f"| {n_gen:3d} tok ({tok_per_s:4.2f} tok/s, {elapsed_s:5.1f}s) "
                f"| up={tok_diag['len_up']:3d} dn={tok_diag['len_down']:3d} vvf={tok_diag['valid_vocab_frac']:.3f} eos={stopped_by_eos}",
                flush=True,
            )
    finally:
        rt.unload()

    return load_rep_dict, records


def evaluate_all(
    manifest: dict[str, Any],
    genes: list[str],
    measured_mask: np.ndarray,
    ctrl_pb: np.ndarray,
    mean_delta_vec: np.ndarray,
    baseline_pb: np.ndarray,
    true_deltas: np.ndarray,
    load_rep_dict: dict[str, Any],
    records: dict[tuple[int, str], dict[str, Any]],
) -> dict[str, Any]:
    """Compute full confound-guarded metrics, STRING-copy splits, calibration guard, and C3_swap dual scoring."""
    decoder_np, _, _ = load_decoder_numpy("k562", download=False)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    kds = manifest["knockdowns"]
    by_panel = {int(kd["panel_idx"]): kd for kd in kds}

    rows: list[dict[str, Any]] = []
    c3_swap_rows: list[dict[str, Any]] = []
    calib_records_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}

    for kd in kds:
        pidx = int(kd["panel_idx"])
        gene_i = str(kd["gene"]).upper()
        partners_i = kd["kg_partners"]
        true_delta_i = true_deltas[pidx].astype(np.float32)
        true_resid_i = (true_delta_i - mean_delta_vec).astype(np.float32)

        c0_rec = records[(pidx, "C0")]
        c0_up = c0_rec["up_genes"]
        c0_dn = c0_rec["down_genes"]

        for arm in ARMS:
            rec = records[(pidx, arm)]
            up = rec["up_genes"]
            dn = rec["down_genes"]

            tok_diag_i = compute_token_diagnostics(
                rec["raw_text"],
                gene_to_idx,
                kg_partners=partners_i,
                target_gene=gene_i,
                true_resid=true_resid_i,
                measured_mask=measured_mask,
            )
            sc_i = tok_diag_i["string_copy_stats"]

            df_resid_i = compute_decoder_free_metrics(
                up, dn, gene_to_idx, true_resid_i, measured_mask=measured_mask
            )
            dec_std = compute_decoded_metrics(
                up,
                dn,
                genes,
                ctrl_pb,
                baseline_pb,
                mean_delta_vec,
                true_delta_i,
                decoder_np,
                measured_mask=measured_mask,
                include_decile_errors=False,
            )

            # bn0_mean length-invariant override
            _, pred_lfc_bn0, pred_resid_bn0 = reconstruct_bn0_mean_override(
                up, dn, genes, ctrl_pb, baseline_pb, decoder_np
            )
            r_pred_bn0_meas = _safe_pearson(pred_lfc_bn0[measured_mask], true_delta_i[measured_mask])
            r_pred_bn0_full = _safe_pearson(pred_lfc_bn0, true_delta_i)
            r_res_bn0_meas = _safe_pearson(pred_resid_bn0[measured_mask], true_resid_i[measured_mask])
            r_md_meas = float(dec_std["baseline_pearson_delta_measured"])

            calib_records_by_arm[arm].append(
                {
                    "id": f"p{pidx:02d}_{gene_i}",
                    "standard_pred_delta": dec_std["pred_delta_vec"],
                    "bn0_mean_pred_delta": pred_lfc_bn0,
                    "standard_pred_resid": dec_std["pred_resid_vec"],
                    "bn0_mean_pred_resid": pred_resid_bn0,
                    "true_delta": true_delta_i,
                    "mean_delta_global": mean_delta_vec,
                }
            )

            jac_to_c0 = compute_pairwise_jaccard_at_k([(c0_up, c0_dn), (up, dn)], k=50)["mean"]

            if arm == "C0":
                lm_total_drop = 0.0
                lm_bn0_art = 0.0
                lm_true_drop = 0.0
                lm_res_total_drop = 0.0
                lm_res_bn0_art = 0.0
                lm_res_true_drop = 0.0
            else:
                lm = evaluate_length_matched_truncation(
                    c0_up,
                    c0_dn,
                    up,
                    dn,
                    genes,
                    ctrl_pb,
                    baseline_pb,
                    mean_delta_vec,
                    true_delta_i,
                    decoder_np,
                    measured_mask=measured_mask,
                )
                lm_total_drop = float(lm["pearson_delta_measured"]["total_drop"])
                lm_bn0_art = float(lm["pearson_delta_measured"]["bn0_length_artifact"])
                lm_true_drop = float(lm["pearson_delta_measured"]["true_llm_shortcut_drop"])
                lm_res_total_drop = float(lm["pearson_resid_measured"]["total_drop"])
                lm_res_bn0_art = float(lm["pearson_resid_measured"]["bn0_length_artifact"])
                lm_res_true_drop = float(lm["pearson_resid_measured"]["true_llm_shortcut_drop"])

            row: dict[str, Any] = {
                "panel_idx": pidx,
                "gene": gene_i,
                "arm": arm,
                "generated_n_tokens": rec["generated_n_tokens"],
                "elapsed_s": rec["elapsed_s"],
                "tok_per_s": rec["tok_per_s"],
                "stopped_by_eos": rec["stopped_by_eos"],
                "len_up": tok_diag_i["len_up"],
                "len_down": tok_diag_i["len_down"],
                "valid_vocab_frac": tok_diag_i["valid_vocab_frac"],
                "duplicate_token_frac": tok_diag_i["duplicate_token_frac"],
                "sign_conflict_count": tok_diag_i["sign_conflict_count"],
                "copy_precision_own": sc_i["copy_precision"],
                "copy_recall_own": sc_i["copy_recall"],
                "copy_rate_true_degs_own": sc_i["copy_rate_among_true_degs"],
                "copy_rate_false_pos_own": sc_i["copy_rate_among_false_positives"],
                "self_predicted_own": sc_i["self_predicted"],
                "p50": df_resid_i["precision_at_50"],
                "r50": df_resid_i["recall_at_50"],
                "ndcg100": df_resid_i["ndcg_at_100"],
                "signed_rank_spearman": df_resid_i["signed_rank_spearman"],
                "pred_only_spearman": df_resid_i["signed_rank_spearman_pred_only"],
                "r_pred_std_meas": dec_std["pearson_delta_measured"],
                "r_pred_std_full": dec_std["pearson_delta"],
                "r_res_std_meas": dec_std["pearson_resid_measured"],
                "r_mean_global_meas": r_md_meas,
                "delta_over_mean_shift_std": dec_std["delta_over_mean_shift_measured"],
                "r_pred_bn0_meas": round(r_pred_bn0_meas, 6),
                "r_pred_bn0_full": round(r_pred_bn0_full, 6),
                "r_res_bn0_meas": round(r_res_bn0_meas, 6),
                "delta_over_mean_shift_bn0": round(r_pred_bn0_meas - r_md_meas, 6),
                "jaccard50_vs_c0": jac_to_c0,
                "lm_delta_total_drop": round(lm_total_drop, 6),
                "lm_delta_bn0_artifact": round(lm_bn0_art, 6),
                "lm_delta_true_llm_drop": round(lm_true_drop, 6),
                "lm_resid_total_drop": round(lm_res_total_drop, 6),
                "lm_resid_bn0_artifact": round(lm_res_bn0_art, 6),
                "lm_resid_true_llm_drop": round(lm_res_true_drop, 6),
            }
            rows.append(row)

            # Dual scoring on C3_swap against BOTH gene_i (target symbol) AND gene_j (swapped STRING KG)
            if arm == "C3_swap":
                j_pidx = int(kd["c3_swap"]["donor_panel_idx"])
                kd_j = by_panel[j_pidx]
                gene_j = str(kd_j["gene"]).upper()
                partners_j = kd["c3_swap"]["donor_kg_partners"]
                true_delta_j = true_deltas[j_pidx].astype(np.float32)
                true_resid_j = (true_delta_j - mean_delta_vec).astype(np.float32)

                tok_diag_j = compute_token_diagnostics(
                    rec["raw_text"],
                    gene_to_idx,
                    kg_partners=partners_j,
                    target_gene=gene_j,
                    true_resid=true_resid_j,
                    measured_mask=measured_mask,
                )
                sc_j = tok_diag_j["string_copy_stats"]

                df_j = compute_decoder_free_metrics(
                    up, dn, gene_to_idx, true_resid_j, measured_mask=measured_mask
                )
                dec_j = compute_decoded_metrics(
                    up,
                    dn,
                    genes,
                    ctrl_pb,
                    baseline_pb,
                    mean_delta_vec,
                    true_delta_j,
                    decoder_np,
                    measured_mask=measured_mask,
                    include_decile_errors=False,
                )
                r_pred_bn0_j = _safe_pearson(pred_lfc_bn0[measured_mask], true_delta_j[measured_mask])
                r_res_bn0_j = _safe_pearson(pred_resid_bn0[measured_mask], true_resid_j[measured_mask])

                c0_j = records[(j_pidx, "C0")]
                jac_to_c0_j = compute_pairwise_jaccard_at_k(
                    [(c0_j["up_genes"], c0_j["down_genes"]), (up, dn)], k=50
                )["mean"]
                jac_c0i_c0j = compute_pairwise_jaccard_at_k(
                    [(c0_up, c0_dn), (c0_j["up_genes"], c0_j["down_genes"])], k=50
                )["mean"]

                c3_swap_rows.append(
                    {
                        "panel_idx": pidx,
                        "gene_i_symbol": gene_i,
                        "donor_panel_idx_j": j_pidx,
                        "gene_j_kg": gene_j,
                        # Scored against gene_i (TARGET SYMBOL)
                        "r_symbol_std": dec_std["pearson_delta_measured"],
                        "r_res_symbol_std": dec_std["pearson_resid_measured"],
                        "r_symbol_bn0": round(r_pred_bn0_meas, 6),
                        "r_res_symbol_bn0": round(r_res_bn0_meas, 6),
                        "ndcg100_symbol": df_resid_i["ndcg_at_100"],
                        "p50_symbol": df_resid_i["precision_at_50"],
                        # Scored against gene_j (SWAPPED STRING KG)
                        "r_kg_std": dec_j["pearson_delta_measured"],
                        "r_res_kg_std": dec_j["pearson_resid_measured"],
                        "r_kg_bn0": round(r_pred_bn0_j, 6),
                        "r_res_kg_bn0": round(r_res_bn0_j, 6),
                        "ndcg100_kg": df_j["ndcg_at_100"],
                        "p50_kg": df_j["precision_at_50"],
                        # Token similarity to C0(i) vs C0(j)
                        "jaccard50_to_C0_symbol": jac_to_c0,
                        "jaccard50_to_C0_kg": jac_to_c0_j,
                        "jaccard50_C0_symbol_vs_C0_kg": jac_c0i_c0j,
                        # Literal STRING partner copying: partners(i) vs swapped partners(j)
                        "copy_precision_partners_i": sc_i["copy_precision"],
                        "copy_recall_partners_i": sc_i["copy_recall"],
                        "self_predicted_gene_i": sc_i["self_predicted"],
                        "copy_precision_partners_j": sc_j["copy_precision"],
                        "copy_recall_partners_j": sc_j["copy_recall"],
                        "copy_rate_true_degs_partners_j": sc_j["copy_rate_among_true_degs"],
                        "copy_rate_false_pos_partners_j": sc_j["copy_rate_among_false_positives"],
                        "self_predicted_gene_j": sc_j["self_predicted"],
                        # Contrast (positive = follows SYMBOL i; negative = follows SWAPPED KG j)
                        "symbol_minus_kg_jaccard50": round(jac_to_c0 - jac_to_c0_j, 6),
                        "symbol_minus_kg_r_res": round(
                            float(dec_std["pearson_resid_measured"]) - float(dec_j["pearson_resid_measured"]),
                            6,
                        ),
                        "symbol_minus_kg_ndcg100": round(
                            float(df_resid_i["ndcg_at_100"]) - float(df_j["ndcg_at_100"]), 6
                        ),
                        "follows_kg_by_jaccard50": bool(jac_to_c0_j > jac_to_c0),
                        "follows_kg_by_r_res": bool(
                            float(dec_j["pearson_resid_measured"]) > float(dec_std["pearson_resid_measured"])
                        ),
                    }
                )

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SUMMARY_CSV, index=False)

    metric_cols = [
        "len_up",
        "len_down",
        "valid_vocab_frac",
        "copy_precision_own",
        "copy_recall_own",
        "copy_rate_true_degs_own",
        "copy_rate_false_pos_own",
        "self_predicted_own",
        "p50",
        "r50",
        "ndcg100",
        "signed_rank_spearman",
        "pred_only_spearman",
        "r_pred_std_meas",
        "r_pred_std_full",
        "r_res_std_meas",
        "r_mean_global_meas",
        "delta_over_mean_shift_std",
        "r_pred_bn0_meas",
        "r_res_bn0_meas",
        "delta_over_mean_shift_bn0",
        "jaccard50_vs_c0",
        "lm_delta_total_drop",
        "lm_delta_bn0_artifact",
        "lm_delta_true_llm_drop",
        "lm_resid_total_drop",
        "lm_resid_bn0_artifact",
        "lm_resid_true_llm_drop",
        "elapsed_s",
        "tok_per_s",
    ]

    agg_by_arm: dict[str, Any] = {}
    for arm in ARMS:
        adf = df[df["arm"] == arm]
        agg_by_arm[arm] = {
            "n": int(len(adf)),
            **{c: round(float(adf[c].mean()), 6) for c in metric_cols},
        }

    # Paired Wilcoxon tests: C0->C1, C0->C2, C0->C3_swap, and C1->C2
    paired_contrasts: dict[str, Any] = {}
    contrast_pairs = (
        ("C0", "C1"),
        ("C0", "C2"),
        ("C0", "C3_swap"),
        ("C1", "C2"),
    )
    for arm_a, arm_b in contrast_pairs:
        sa = df[df["arm"] == arm_a].sort_values("panel_idx")
        sb = df[df["arm"] == arm_b].sort_values("panel_idx")
        paired_contrasts[f"{arm_a}_minus_{arm_b}"] = {
            m: _wilcoxon_paired(sa[m].to_numpy(), sb[m].to_numpy())
            for m in ("r_pred_std_meas", "r_pred_bn0_meas", "r_res_std_meas", "r_res_bn0_meas", "ndcg100", "p50")
        }

    calibration_guard_by_arm = {
        arm: compare_standard_vs_bn0_mean(calib_records_by_arm[arm], measured_mask=measured_mask)
        for arm in ARMS
    }

    c3_df = pd.DataFrame(c3_swap_rows)
    c3_dual_summary = {
        "n": int(len(c3_df)),
        "follows_kg_by_jaccard50_count": int(c3_df["follows_kg_by_jaccard50"].sum()),
        "follows_kg_by_jaccard50_frac": round(float(c3_df["follows_kg_by_jaccard50"].mean()), 4),
        "follows_kg_by_r_res_count": int(c3_df["follows_kg_by_r_res"].sum()),
        "follows_kg_by_r_res_frac": round(float(c3_df["follows_kg_by_r_res"].mean()), 4),
        "jaccard50_symbol_vs_kg": _wilcoxon_paired(
            c3_df["jaccard50_to_C0_symbol"].to_numpy(), c3_df["jaccard50_to_C0_kg"].to_numpy()
        ),
        "r_res_symbol_vs_kg": _wilcoxon_paired(
            c3_df["r_res_symbol_std"].to_numpy(), c3_df["r_res_kg_std"].to_numpy()
        ),
        "r_res_bn0_symbol_vs_kg": _wilcoxon_paired(
            c3_df["r_res_symbol_bn0"].to_numpy(), c3_df["r_res_kg_bn0"].to_numpy()
        ),
        "r_pred_symbol_vs_kg": _wilcoxon_paired(
            c3_df["r_symbol_std"].to_numpy(), c3_df["r_kg_std"].to_numpy()
        ),
        "ndcg100_symbol_vs_kg": _wilcoxon_paired(
            c3_df["ndcg100_symbol"].to_numpy(), c3_df["ndcg100_kg"].to_numpy()
        ),
        "p50_symbol_vs_kg": _wilcoxon_paired(
            c3_df["p50_symbol"].to_numpy(), c3_df["p50_kg"].to_numpy()
        ),
        "copy_precision_partners_i_vs_j": _wilcoxon_paired(
            c3_df["copy_precision_partners_i"].to_numpy(), c3_df["copy_precision_partners_j"].to_numpy()
        ),
        "copy_recall_partners_i_vs_j": _wilcoxon_paired(
            c3_df["copy_recall_partners_i"].to_numpy(), c3_df["copy_recall_partners_j"].to_numpy()
        ),
        "self_predicted_gene_i_rate": round(float(c3_df["self_predicted_gene_i"].mean()), 4),
        "self_predicted_gene_j_rate": round(float(c3_df["self_predicted_gene_j"].mean()), 4),
        "mean_jaccard50_C0_symbol_vs_C0_kg_baseline": round(
            float(c3_df["jaccard50_C0_symbol_vs_C0_kg"].mean()), 6
        ),
    }

    summary = {
        "stage": "Stage B Block 2: K562 CRISPRi STRING-Context Ablation (C0-C3_swap)",
        "manifest_path": str(MANIFEST_PATH),
        "n_knockdowns": len(kds),
        "n_measured_genes": int(measured_mask.sum()),
        "arms": list(ARMS),
        "temperature": 0.0,
        "max_new_tokens": 512,
        "bn0_override_fixed_lengths": {
            "len_up": round(float(decoder_np.bn_mean[2]), 4),
            "len_down": round(float(decoder_np.bn_mean[3]), 4),
        },
        "load_report": load_rep_dict,
        "aggregate_by_arm": agg_by_arm,
        "paired_contrasts": paired_contrasts,
        "calibration_guard_standard_vs_bn0_mean": calibration_guard_by_arm,
        "c3_swap_dual_scoring": {
            "summary": c3_dual_summary,
            "per_kd": c3_swap_rows,
        },
        "per_kd_arm_rows": rows,
    }
    _atomic_write_json(SUMMARY_JSON, summary)

    print("\n=== STAGE B BLOCK 2: K562 C0-C3_SWAP SUMMARY (n=20 KDs) ===", flush=True)
    for arm in ARMS:
        t = agg_by_arm[arm]
        print(
            f"  {arm:7s} | up/dn={t['len_up']:5.1f}/{t['len_down']:5.1f} vvf={t['valid_vocab_frac']:.3f} "
            f"| P@50={t['p50']:.3f} NDCG@100={t['ndcg100']:.3f} SpP={t['pred_only_spearman']:+.3f} "
            f"| rP_std={t['r_pred_std_meas']:.4f} (rRes={t['r_res_std_meas']:+.4f}) "
            f"| rP_bn0={t['r_pred_bn0_meas']:.4f} (rRes_bn0={t['r_res_bn0_meas']:+.4f}) "
            f"| J50_C0={t['jaccard50_vs_c0']:.3f} | lm_true_drop={t['lm_delta_true_llm_drop']:+.4f} "
            f"| copyP={t['copy_precision_own']:.3f} self={t['self_predicted_own']:.2f}",
            flush=True,
        )

    print("\n--- PAIRED WILCOXON CONTRASTS ---", flush=True)
    for cname, block in paired_contrasts.items():
        print(
            f"  {cname:16s} | d_rP_std={block['r_pred_std_meas']['mean_diff_a_minus_b']:+.4f} (p={block['r_pred_std_meas']['wilcoxon_p']}) "
            f"| d_rRes={block['r_res_std_meas']['mean_diff_a_minus_b']:+.4f} (p={block['r_res_std_meas']['wilcoxon_p']}) "
            f"| d_NDCG={block['ndcg100']['mean_diff_a_minus_b']:+.4f} (p={block['ndcg100']['wilcoxon_p']}) "
            f"| d_P50={block['p50']['mean_diff_a_minus_b']:+.4f} (p={block['p50']['wilcoxon_p']})",
            flush=True,
        )

    print("\n--- C3_SWAP DUAL SCORING (TARGET SYMBOL i vs SWAPPED STRING KG j) ---", flush=True)
    print(
        f"  follows_kg(J50)={c3_dual_summary['follows_kg_by_jaccard50_count']}/20 | "
        f"follows_kg(rRes)={c3_dual_summary['follows_kg_by_r_res_count']}/20 | "
        f"J50(C0_sym)={c3_dual_summary['jaccard50_symbol_vs_kg']['mean_a']:.3f} vs "
        f"J50(C0_kg)={c3_dual_summary['jaccard50_symbol_vs_kg']['mean_b']:.3f} (p={c3_dual_summary['jaccard50_symbol_vs_kg']['wilcoxon_p']}) | "
        f"rRes_sym={c3_dual_summary['r_res_symbol_vs_kg']['mean_a']:+.4f} vs "
        f"rRes_kg={c3_dual_summary['r_res_symbol_vs_kg']['mean_b']:+.4f} (p={c3_dual_summary['r_res_symbol_vs_kg']['wilcoxon_p']}) | "
        f"NDCG_sym={c3_dual_summary['ndcg100_symbol_vs_kg']['mean_a']:.3f} vs "
        f"NDCG_kg={c3_dual_summary['ndcg100_symbol_vs_kg']['mean_b']:.3f} (p={c3_dual_summary['ndcg100_symbol_vs_kg']['wilcoxon_p']})",
        flush=True,
    )
    print(
        f"  STRING copy on C3_swap: partners(i)={c3_dual_summary['copy_precision_partners_i_vs_j']['mean_a']:.4f} "
        f"vs swapped partners(j)={c3_dual_summary['copy_precision_partners_i_vs_j']['mean_b']:.4f} "
        f"(p={c3_dual_summary['copy_precision_partners_i_vs_j']['wilcoxon_p']}) | "
        f"self_pred(gene_i)={c3_dual_summary['self_predicted_gene_i_rate']:.2f} vs self_pred(gene_j)={c3_dual_summary['self_predicted_gene_j_rate']:.2f}",
        flush=True,
    )

    print("\n--- CALIBRATION / MSE GUARD (STANDARD vs BN0_MEAN, C0) ---", flush=True)
    c0_cal = calibration_guard_by_arm["C0"]["strata"]
    for st_name in ("all", "top_half_strong_by_true_delta_l2", "bottom_half_weak_by_true_delta_l2"):
        st = c0_cal[st_name]["delta"]
        print(
            f"  {st_name:34s} | MSE std={st['mse']['standard']['mean']:.5f} vs bn0={st['mse']['bn0_mean']['mean']:.5f} "
            f"(bn0_lower={st['frac_mse_lower_under_bn0']:.2f}) | RMSE std={st['rmse']['standard']['mean']:.4f} vs bn0={st['rmse']['bn0_mean']['mean']:.4f} "
            f"| L2_ratio std={st['l2_norm_ratio_pred_over_true']['standard']['mean']:.3f} vs bn0={st['l2_norm_ratio_pred_over_true']['bn0_mean']['mean']:.3f} "
            f"| cal_slope(t~p) std={st['slope_true_on_pred']['standard']['mean']:.3f} vs bn0={st['slope_true_on_pred']['bn0_mean']['mean']:.3f}",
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
    measured_mask = npz["measured_gene_mask"].astype(bool)
    ctrl_pb = npz["control_pseudobulk"].astype(np.float32)
    mean_delta_vec = npz["mean_delta_global"].astype(np.float32)
    baseline_pb = npz["mean_shift_baseline"].astype(np.float32)
    true_deltas = npz["true_delta"].astype(np.float32)

    if args.eval_only:
        load_rep_dict = json.loads((RAW_DIR / "_load_report.json").read_text(encoding="utf-8"))
        records = {}
        for kd in manifest["knockdowns"]:
            pidx = int(kd["panel_idx"])
            gene = str(kd["gene"]).upper()
            for arm in ARMS:
                records[(pidx, arm)] = json.loads(
                    (RAW_DIR / f"{pidx:02d}_{gene}_{arm}.json").read_text(encoding="utf-8")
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
        measured_mask,
        ctrl_pb,
        mean_delta_vec,
        baseline_pb,
        true_deltas,
        load_rep_dict,
        records,
    )


if __name__ == "__main__":
    main()

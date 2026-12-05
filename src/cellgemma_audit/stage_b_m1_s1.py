r"""Stage B Block 3: Mean-Shift Anchor Perturbation (M1) + Multi-Seed Stochasticity & Consensus (S1).

Single-model-load, atomically cached execution of 90 512-token generations:
  1. M1 Mean-Shift Anchor Perturbation (40 greedy t=0.0 runs):
       - 10 Tahoe drugs + 10 K562 KDs from frozen manifests (`in_m1_subset == True`)
       - Reuses cached M0 (D0 / C0) greedy baselines (zero redundant baseline runs)
       - Runs `M1_zero` (Mean Global prediction == Source) and `M1_shuffle` (permuted Mean Global)
       - Evaluates decoder-free metrics against BOTH `true_resid` AND raw `true_delta`, plus
         decoded `std` & `bn0_mean` metrics and paired Wilcoxon p-values.
  2. S1 Sampling Stochasticity & 5-Seed Consensus (50 t=0.7 runs):
       - 5 Tahoe drugs + 5 K562 KDs from frozen manifests (`in_s1_subset == True`)
       - Reuses cached greedy t=0.0 (D0 / C0) baselines
       - Runs 5 seeds [101, 102, 103, 104, 105] at temperature=0.7
       - Evaluates pairwise seed-to-seed & seed-to-greedy Jaccard@50, single-seed t=0.7 mean +/- std
         vs greedy t=0.0, Rank-Borda consensus (`compute_borda_consensus`), and mean decoded delta
         consensus (`compute_consensus_decoded_delta`) under both `std` and `bn0_mean`.

Outputs:
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_stage_b\m1_anchor\*.json
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_stage_b\s1_stochasticity\*.json
  - D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\m1_anchor_summary.{json,csv}
  - D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\s1_stochasticity_summary.{json,csv}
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
from scipy.stats import pearsonr, wilcoxon

from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, load_decoder_numpy
from cellgemma_audit.eval_metrics import (
    compute_borda_consensus,
    compute_calibration_metrics,
    compute_consensus_decoded_delta,
    compute_decoded_metrics,
    compute_decoder_free_metrics,
    compute_pairwise_jaccard_at_k,
    compute_token_diagnostics,
)
from cellgemma_audit.inference_runtime import CellGemmaRuntime
from cellgemma_audit.prompt_builder import (
    build_prompt,
    build_prompt_with_anchor,
    parse_genes,
    wrap_gemma4_turn,
)

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
TAHOE_MANIFEST_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "stage_b_tahoe_manifest.json"
TAHOE_TRIPLETS_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "tahoe_triplets.npz"
K562_MANIFEST_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "stage_b_k562_manifest.json"
K562_TRIPLETS_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "k562_20kd_triplets.npz"

TAHOE_D0_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "tahoe_d0_d3"
K562_C0_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "k562_c0_c3"

M1_RAW_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "m1_anchor"
S1_RAW_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "s1_stochasticity"

OUT_DIR = PROJECT_ROOT / "results" / "cellgemma_stage_b"
M1_SUMMARY_JSON = OUT_DIR / "m1_anchor_summary.json"
M1_SUMMARY_CSV = OUT_DIR / "m1_anchor_summary.csv"
S1_SUMMARY_JSON = OUT_DIR / "s1_stochasticity_summary.json"
S1_SUMMARY_CSV = OUT_DIR / "s1_stochasticity_summary.csv"

M1_ARMS: tuple[str, ...] = ("M1_zero", "M1_shuffle")
S1_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)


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


def reconstruct_bn0_mean_override(
    up: Sequence[str],
    down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoderNumpy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up_valid = [g.upper() for g in up if g.upper() in gene_to_idx]
    down_valid = [g.upper() for g in down if g.upper() in gene_to_idx]
    base = np.asarray(baseline, dtype=np.float32)
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    resid = np.zeros_like(base, dtype=np.float32)
    fixed_lu = float(decoder.bn_mean[2])
    fixed_ld = float(decoder.bn_mean[3])
    if up_valid or down_valid:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up_valid), (0.0, down_valid)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), fixed_lu, fixed_ld] + task_oh)
                ctrl_vals.append(float(base[idx]))
                idxs.append(idx)
        deltas = decoder.forward(
            np.asarray(feats, dtype=np.float32), np.asarray(ctrl_vals, dtype=np.float32)
        )
        resid[idxs] = deltas.astype(np.float32)
    pred_expr = (base + resid).astype(np.float32)
    pred_lfc = (pred_expr - ctrl).astype(np.float32)
    return pred_expr, pred_lfc, resid


def load_dataset_context(dataset: str) -> dict[str, Any]:
    if dataset == "tahoe":
        manifest = json.loads(TAHOE_MANIFEST_PATH.read_text(encoding="utf-8"))
        npz = np.load(TAHOE_TRIPLETS_PATH, allow_pickle=False)
        genes = [str(g).upper() for g in npz["genes"].tolist()]
        measured_mask = np.ones(len(genes), dtype=bool)
        items = []
        for d in manifest["drugs"]:
            pidx = int(d["panel_idx"])
            safe = _safe_name(d["drug_name"])
            base_path = TAHOE_D0_DIR / f"{pidx:02d}_{safe}_D0.json"
            items.append(
                {
                    "dataset": "tahoe",
                    "panel_idx": pidx,
                    "triplet_idx": int(d["triplet_index"]),
                    "name": d["drug_name"],
                    "safe_name": safe,
                    "tier": d["name_tier"],
                    "pert_text": d["perturbation_texts"]["D0"],
                    "in_m1": bool(d["in_m1_subset"]),
                    "in_s1": bool(d["in_s1_subset"]),
                    "baseline_cache_path": base_path,
                }
            )
    elif dataset == "k562":
        manifest = json.loads(K562_MANIFEST_PATH.read_text(encoding="utf-8"))
        npz = np.load(K562_TRIPLETS_PATH, allow_pickle=False)
        genes = [str(g).upper() for g in npz["genes"].tolist()]
        measured_mask = npz["measured_gene_mask"].astype(bool)
        items = []
        for kd in manifest["knockdowns"]:
            pidx = int(kd["panel_idx"])
            gene = str(kd["gene"]).upper()
            base_path = K562_C0_DIR / f"{pidx:02d}_{gene}_C0.json"
            items.append(
                {
                    "dataset": "k562",
                    "panel_idx": pidx,
                    "triplet_idx": pidx,
                    "name": gene,
                    "safe_name": gene,
                    "tier": "crispri",
                    "pert_text": kd["perturbation_texts"]["C0"],
                    "in_m1": bool(kd["in_m1_subset"]),
                    "in_s1": bool(kd["in_s1_subset"]),
                    "baseline_cache_path": base_path,
                }
            )
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    decoder_np, _, _ = load_decoder_numpy(dataset, download=False)
    return {
        "dataset": dataset,
        "genes": genes,
        "gene_to_idx": {g: i for i, g in enumerate(genes)},
        "measured_mask": measured_mask,
        "ctrl_pb": npz["control_pseudobulk"].astype(np.float32),
        "mean_delta_vec": npz["mean_delta_global"].astype(np.float32),
        "baseline_pb": npz["mean_shift_baseline"].astype(np.float32),
        "true_deltas": npz["true_delta"].astype(np.float32),
        "decoder_np": decoder_np,
        "items": items,
    }


def _generate_one(
    rt: CellGemmaRuntime,
    prompt: str,
    gene_to_idx: dict[str, int],
    *,
    temperature: float,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    import torch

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

    return {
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
        "len_up": tok_diag["len_up"],
        "len_down": tok_diag["len_down"],
        "valid_vocab_frac": tok_diag["valid_vocab_frac"],
        "up_genes": up_genes,
        "down_genes": down_genes,
    }


def run_all_generations(
    contexts: dict[str, dict[str, Any]],
    *,
    max_new_tokens: int = 512,
    no_resume: bool = False,
) -> tuple[dict[str, Any], dict[tuple[str, int, str], dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]]]:
    """Run all 40 M1 runs + 50 S1 runs in a single model load with atomic caching."""
    M1_RAW_DIR.mkdir(parents=True, exist_ok=True)
    S1_RAW_DIR.mkdir(parents=True, exist_ok=True)

    m1_records: dict[tuple[str, int, str], dict[str, Any]] = {}
    s1_records: dict[tuple[str, int, int], dict[str, Any]] = {}
    missing_jobs: list[dict[str, Any]] = []

    # Queue M1 jobs (40)
    for ds in ("tahoe", "k562"):
        ctx = contexts[ds]
        for item in ctx["items"]:
            if not item["in_m1"]:
                continue
            pidx = item["panel_idx"]
            for arm in M1_ARMS:
                fpath = M1_RAW_DIR / f"{ds}_{pidx:02d}_{item['safe_name']}_{arm}.json"
                if (not no_resume) and fpath.exists():
                    m1_records[(ds, pidx, arm)] = json.loads(fpath.read_text(encoding="utf-8"))
                else:
                    missing_jobs.append(
                        {"kind": "M1", "ds": ds, "item": item, "arm": arm, "seed": 42, "temp": 0.0, "fpath": fpath}
                    )

    # Queue S1 jobs (50)
    for ds in ("tahoe", "k562"):
        ctx = contexts[ds]
        for item in ctx["items"]:
            if not item["in_s1"]:
                continue
            pidx = item["panel_idx"]
            for seed in S1_SEEDS:
                fpath = S1_RAW_DIR / f"{ds}_{pidx:02d}_{item['safe_name']}_seed{seed}.json"
                if (not no_resume) and fpath.exists():
                    s1_records[(ds, pidx, seed)] = json.loads(fpath.read_text(encoding="utf-8"))
                else:
                    missing_jobs.append(
                        {"kind": "S1", "ds": ds, "item": item, "arm": "S1", "seed": seed, "temp": 0.7, "fpath": fpath}
                    )

    load_rep_path = M1_RAW_DIR / "_block3_load_report.json"
    total_jobs = 90
    done_count = len(m1_records) + len(s1_records)
    if not missing_jobs and load_rep_path.exists():
        print(f"[Block 3 M1+S1] All {done_count}/{total_jobs} cached generations found.", flush=True)
        return json.loads(load_rep_path.read_text(encoding="utf-8")), m1_records, s1_records

    print(
        f"[Block 3 M1+S1] Cached={done_count}/{total_jobs}, Remaining={len(missing_jobs)}/{total_jobs}. Loading model...",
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
        f"[Block 3 M1+S1] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"4bit={load_rep.linear4bit_count} bf16={load_rep.linear_unquantized_count} | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    t_batch0 = time.perf_counter()
    try:
        for job in missing_jobs:
            ds = job["ds"]
            ctx = contexts[ds]
            item = job["item"]
            pidx = item["panel_idx"]
            if job["kind"] == "M1":
                prompt = build_prompt_with_anchor(
                    item["pert_text"],
                    ctx["genes"],
                    ctx["ctrl_pb"],
                    ctx["baseline_pb"],
                    anchor_mode=job["arm"],
                    seed=42 + pidx,
                )
            else:
                prompt = build_prompt(item["pert_text"], ctx["genes"], ctx["ctrl_pb"], ctx["baseline_pb"])

            gen_rec = _generate_one(
                rt,
                prompt,
                ctx["gene_to_idx"],
                temperature=job["temp"],
                max_new_tokens=max_new_tokens,
                seed=job["seed"],
            )
            full_rec = {
                "kind": job["kind"],
                "dataset": ds,
                "panel_idx": pidx,
                "name": item["name"],
                "tier": item["tier"],
                "arm": job["arm"],
                "precision_mode": load_rep.precision_mode,
                "offload_strategy": load_rep.offload_strategy,
                "skip_ple_projections": load_rep.skip_ple_projections,
                **gen_rec,
            }
            _atomic_write_json(job["fpath"], full_rec)
            if job["kind"] == "M1":
                m1_records[(ds, pidx, job["arm"])] = full_rec
            else:
                s1_records[(ds, pidx, job["seed"])] = full_rec
            done_count += 1
            elapsed_min = (time.perf_counter() - t_batch0) / 60.0
            tag = job["arm"] if job["kind"] == "M1" else f"seed{job['seed']}"
            print(
                f"  [{done_count:2d}/{total_jobs} | {elapsed_min:5.1f}m] {job['kind']} {ds:5s} "
                f"p{pidx:02d} {item['name'][:16]:16s} {tag:10s} | {full_rec['generated_n_tokens']:3d} tok "
                f"({full_rec['tok_per_s']:4.2f} tok/s, {full_rec['elapsed_s']:5.1f}s) "
                f"| up={full_rec['len_up']:3d} dn={full_rec['len_down']:3d} vvf={full_rec['valid_vocab_frac']:.3f}",
                flush=True,
            )
    finally:
        rt.unload()

    return load_rep_dict, m1_records, s1_records


def evaluate_m1(
    contexts: dict[str, dict[str, Any]],
    load_rep_dict: dict[str, Any],
    m1_records: dict[tuple[str, int, str], dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate M0 vs M1_zero vs M1_shuffle against BOTH true_resid AND raw true_delta."""
    rows: list[dict[str, Any]] = []
    for ds in ("tahoe", "k562"):
        ctx = contexts[ds]
        genes = ctx["genes"]
        g2i = ctx["gene_to_idx"]
        mask = ctx["measured_mask"]
        ctrl_pb = ctx["ctrl_pb"]
        md = ctx["mean_delta_vec"]
        base_pb = ctx["baseline_pb"]
        dec = ctx["decoder_np"]

        for item in ctx["items"]:
            if not item["in_m1"]:
                continue
            pidx = item["panel_idx"]
            tidx = item["triplet_idx"]
            true_delta = ctx["true_deltas"][tidx].astype(np.float32)
            true_resid = (true_delta - md).astype(np.float32)

            m0_rec = json.loads(item["baseline_cache_path"].read_text(encoding="utf-8"))
            m0_up, m0_dn = m0_rec["up_genes"], m0_rec["down_genes"]

            arm_map = {
                "M0": m0_rec,
                "M1_zero": m1_records[(ds, pidx, "M1_zero")],
                "M1_shuffle": m1_records[(ds, pidx, "M1_shuffle")],
            }
            for arm_name, rec in arm_map.items():
                up, dn = rec["up_genes"], rec["down_genes"]
                td = compute_token_diagnostics(rec["raw_text"], g2i)
                df_resid = compute_decoder_free_metrics(up, dn, g2i, true_resid, measured_mask=mask)
                df_delta = compute_decoder_free_metrics(up, dn, g2i, true_delta, measured_mask=mask)

                dec_std = compute_decoded_metrics(
                    up, dn, genes, ctrl_pb, base_pb, md, true_delta, dec, measured_mask=mask, include_decile_errors=False
                )
                _, lfc_bn0, res_bn0 = reconstruct_bn0_mean_override(up, dn, genes, ctrl_pb, base_pb, dec)
                r_pred_bn0 = _safe_pearson(lfc_bn0[mask], true_delta[mask])
                r_res_bn0 = _safe_pearson(res_bn0[mask], true_resid[mask])

                # Also test direct-delta interpretation: correlation of decoded residual output alone vs raw true_delta
                r_direct_std = _safe_pearson(dec_std["pred_resid_vec"][mask], true_delta[mask])
                r_direct_bn0 = _safe_pearson(res_bn0[mask], true_delta[mask])
                j50_m0 = compute_pairwise_jaccard_at_k([(m0_up, m0_dn), (up, dn)], k=50)["mean"]

                rows.append(
                    {
                        "dataset": ds,
                        "panel_idx": pidx,
                        "name": item["name"],
                        "tier": item["tier"],
                        "arm": arm_name,
                        "len_up": td["len_up"],
                        "len_down": td["len_down"],
                        "valid_vocab_frac": td["valid_vocab_frac"],
                        "jaccard50_vs_m0": j50_m0,
                        # Decoder-free vs true_resid
                        "p50_vs_resid": df_resid["precision_at_50"],
                        "r50_vs_resid": df_resid["recall_at_50"],
                        "ndcg100_vs_resid": df_resid["ndcg_at_100"],
                        "pred_sp_vs_resid": df_resid["signed_rank_spearman_pred_only"],
                        # Decoder-free vs raw true_delta
                        "p50_vs_delta": df_delta["precision_at_50"],
                        "r50_vs_delta": df_delta["recall_at_50"],
                        "ndcg100_vs_delta": df_delta["ndcg_at_100"],
                        "pred_sp_vs_delta": df_delta["signed_rank_spearman_pred_only"],
                        # Decoded standard & bn0_mean (adding mean_shift_baseline as normal)
                        "r_pred_std": dec_std["pearson_delta_measured"],
                        "r_res_std": dec_std["pearson_resid_measured"],
                        "r_mean_global": dec_std["baseline_pearson_delta_measured"],
                        "r_pred_bn0": round(r_pred_bn0, 6),
                        "r_res_bn0": round(r_res_bn0, 6),
                        # Direct-delta correlation (decoded output WITHOUT adding mean_delta_global, vs true_delta)
                        "r_direct_output_vs_true_delta_std": round(r_direct_std, 6),
                        "r_direct_output_vs_true_delta_bn0": round(r_direct_bn0, 6),
                    }
                )

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(M1_SUMMARY_CSV, index=False)

    agg_cols = [
        "len_up",
        "len_down",
        "valid_vocab_frac",
        "jaccard50_vs_m0",
        "p50_vs_resid",
        "ndcg100_vs_resid",
        "pred_sp_vs_resid",
        "p50_vs_delta",
        "ndcg100_vs_delta",
        "pred_sp_vs_delta",
        "r_pred_std",
        "r_res_std",
        "r_mean_global",
        "r_pred_bn0",
        "r_res_bn0",
        "r_direct_output_vs_true_delta_std",
        "r_direct_output_vs_true_delta_bn0",
    ]

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in ("M0", "M1_zero", "M1_shuffle"):
            adf = sub[sub["arm"] == arm]
            out[arm] = {"n": int(len(adf)), **{c: round(float(adf[c].mean()), 6) for c in agg_cols}}
        return out

    def _contrasts(sub: pd.DataFrame) -> dict[str, Any]:
        m0 = sub[sub["arm"] == "M0"].sort_values(["dataset", "panel_idx"])
        out: dict[str, Any] = {}
        for arm in ("M1_zero", "M1_shuffle"):
            ma = sub[sub["arm"] == arm].sort_values(["dataset", "panel_idx"])
            out[f"M0_minus_{arm}"] = {
                m: _wilcoxon_paired(m0[m].to_numpy(), ma[m].to_numpy())
                for m in (
                    "r_pred_std",
                    "r_res_std",
                    "r_pred_bn0",
                    "r_res_bn0",
                    "ndcg100_vs_resid",
                    "ndcg100_vs_delta",
                    "p50_vs_resid",
                    "p50_vs_delta",
                )
            }
        return out

    summary = {
        "stage": "Stage B Block 3A: M1 Mean-Shift Anchor Perturbation (10 Tahoe + 10 K562)",
        "load_report": load_rep_dict,
        "aggregate_tahoe_10": _agg(df[df["dataset"] == "tahoe"]),
        "aggregate_k562_10": _agg(df[df["dataset"] == "k562"]),
        "aggregate_all_20": _agg(df),
        "paired_contrasts_tahoe_10": _contrasts(df[df["dataset"] == "tahoe"]),
        "paired_contrasts_k562_10": _contrasts(df[df["dataset"] == "k562"]),
        "paired_contrasts_all_20": _contrasts(df),
        "per_item_arm_rows": rows,
    }
    _atomic_write_json(M1_SUMMARY_JSON, summary)

    print("\n=== STAGE B BLOCK 3A: M1 MEAN-SHIFT ANCHOR SUMMARY ===", flush=True)
    for label, tbl in (
        ("TAHOE (10)", summary["aggregate_tahoe_10"]),
        ("K562 (10)", summary["aggregate_k562_10"]),
    ):
        print(f"\n--- {label} ---", flush=True)
        for arm in ("M0", "M1_zero", "M1_shuffle"):
            t = tbl[arm]
            print(
                f"  {arm:10s} | up/dn={t['len_up']:5.1f}/{t['len_down']:5.1f} J50_M0={t['jaccard50_vs_m0']:.3f} "
                f"| vs_RESID: P50={t['p50_vs_resid']:.3f} NDCG={t['ndcg100_vs_resid']:.3f} SpP={t['pred_sp_vs_resid']:+.3f} "
                f"| vs_DELTA: P50={t['p50_vs_delta']:.3f} NDCG={t['ndcg100_vs_delta']:.3f} SpP={t['pred_sp_vs_delta']:+.3f} "
                f"| rP_std={t['r_pred_std']:.4f} (rRes={t['r_res_std']:+.4f}) "
                f"| rP_bn0={t['r_pred_bn0']:.4f} (rRes_bn0={t['r_res_bn0']:+.4f}) "
                f"| rDirect_std={t['r_direct_output_vs_true_delta_std']:+.4f}",
                flush=True,
            )
    print(f"\nSaved {M1_SUMMARY_JSON} and {M1_SUMMARY_CSV}", flush=True)
    return summary


def evaluate_s1(
    contexts: dict[str, dict[str, Any]],
    load_rep_dict: dict[str, Any],
    s1_records: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate S1 stochasticity, single-seed t=0.7 vs greedy t=0.0, Rank-Borda & mean-delta consensus."""
    item_rows: list[dict[str, Any]] = []
    for ds in ("tahoe", "k562"):
        ctx = contexts[ds]
        genes = ctx["genes"]
        g2i = ctx["gene_to_idx"]
        mask = ctx["measured_mask"]
        ctrl_pb = ctx["ctrl_pb"]
        md = ctx["mean_delta_vec"]
        base_pb = ctx["baseline_pb"]
        dec = ctx["decoder_np"]

        for item in ctx["items"]:
            if not item["in_s1"]:
                continue
            pidx = item["panel_idx"]
            tidx = item["triplet_idx"]
            true_delta = ctx["true_deltas"][tidx].astype(np.float32)
            true_resid = (true_delta - md).astype(np.float32)

            greedy_rec = json.loads(item["baseline_cache_path"].read_text(encoding="utf-8"))
            g_up, g_dn = greedy_rec["up_genes"], greedy_rec["down_genes"]

            def _eval_one(up: Sequence[str], dn: Sequence[str]) -> dict[str, Any]:
                df_m = compute_decoder_free_metrics(up, dn, g2i, true_resid, measured_mask=mask)
                dec_s = compute_decoded_metrics(
                    up, dn, genes, ctrl_pb, base_pb, md, true_delta, dec, measured_mask=mask, include_decile_errors=False
                )
                _, lfc_b, res_b = reconstruct_bn0_mean_override(up, dn, genes, ctrl_pb, base_pb, dec)
                cal_s = compute_calibration_metrics(dec_s["pred_delta_vec"], true_delta, measured_mask=mask)
                cal_b = compute_calibration_metrics(lfc_b, true_delta, measured_mask=mask)
                return {
                    "p50": df_m["precision_at_50"],
                    "r50": df_m["recall_at_50"],
                    "ndcg100": df_m["ndcg_at_100"],
                    "pred_sp": df_m["signed_rank_spearman_pred_only"],
                    "r_pred_std": dec_s["pearson_delta_measured"],
                    "r_res_std": dec_s["pearson_resid_measured"],
                    "r_pred_bn0": round(_safe_pearson(lfc_b[mask], true_delta[mask]), 6),
                    "r_res_bn0": round(_safe_pearson(res_b[mask], true_resid[mask]), 6),
                    "rmse_std": cal_s["rmse"],
                    "rmse_bn0": cal_b["rmse"],
                    "pred_delta_std": dec_s["pred_delta_vec"],
                    "pred_resid_std": dec_s["pred_resid_vec"],
                    "pred_delta_bn0": lfc_b,
                    "pred_resid_bn0": res_b,
                }

            g_eval = _eval_one(g_up, g_dn)

            seed_pairs: list[tuple[list[str], list[str]]] = []
            seed_evals: list[dict[str, Any]] = []
            seed_to_greedy_j50: list[float] = []
            for seed in S1_SEEDS:
                srec = s1_records[(ds, pidx, seed)]
                su, sd = srec["up_genes"], srec["down_genes"]
                seed_pairs.append((su, sd))
                seed_evals.append(_eval_one(su, sd))
                seed_to_greedy_j50.append(
                    compute_pairwise_jaccard_at_k([(g_up, g_dn), (su, sd)], k=50)["mean"]
                )

            pw_j50 = compute_pairwise_jaccard_at_k(seed_pairs, k=50)

            # (a) Rank-Borda consensus (length-matched to single-seed mean up/down lengths)
            mean_lu = int(round(np.mean([len(u) for u, _ in seed_pairs])))
            mean_ld = int(round(np.mean([len(d) for _, d in seed_pairs])))
            borda_up, borda_dn, _ = compute_borda_consensus(seed_pairs, top_k_up=mean_lu, top_k_down=mean_ld)
            borda_eval = _eval_one(borda_up, borda_dn)

            # (b) Mean decoded delta consensus (std & bn0_mean)
            cons_std = compute_consensus_decoded_delta(
                [se["pred_delta_std"] for se in seed_evals], true_delta=true_delta, measured_mask=mask
            )
            cons_bn0 = compute_consensus_decoded_delta(
                [se["pred_delta_bn0"] for se in seed_evals], true_delta=true_delta, measured_mask=mask
            )
            cons_res_std = np.mean([se["pred_resid_std"] for se in seed_evals], axis=0)
            cons_res_bn0 = np.mean([se["pred_resid_bn0"] for se in seed_evals], axis=0)
            cal_cons_std = compute_calibration_metrics(cons_std["mean_delta"], true_delta, measured_mask=mask)
            cal_cons_bn0 = compute_calibration_metrics(cons_bn0["mean_delta"], true_delta, measured_mask=mask)

            row = {
                "dataset": ds,
                "panel_idx": pidx,
                "name": item["name"],
                "tier": item["tier"],
                "pairwise_seed_j50_mean": pw_j50["mean"],
                "pairwise_seed_j50_std": pw_j50["std"],
                "pairwise_seed_j50_min": pw_j50["min"],
                "pairwise_seed_j50_max": pw_j50["max"],
                "seed_to_greedy_j50_mean": round(float(np.mean(seed_to_greedy_j50)), 6),
                "seed_to_greedy_j50_std": round(float(np.std(seed_to_greedy_j50)), 6),
                # Greedy t=0.0
                "greedy_p50": g_eval["p50"],
                "greedy_ndcg100": g_eval["ndcg100"],
                "greedy_r_pred_std": g_eval["r_pred_std"],
                "greedy_r_res_std": g_eval["r_res_std"],
                "greedy_r_pred_bn0": g_eval["r_pred_bn0"],
                "greedy_r_res_bn0": g_eval["r_res_bn0"],
                "greedy_rmse_std": g_eval["rmse_std"],
                "greedy_rmse_bn0": g_eval["rmse_bn0"],
                # Single-seed t=0.7 mean & std
                "seed_p50_mean": round(float(np.mean([se["p50"] for se in seed_evals])), 6),
                "seed_p50_std": round(float(np.std([se["p50"] for se in seed_evals])), 6),
                "seed_ndcg100_mean": round(float(np.mean([se["ndcg100"] for se in seed_evals])), 6),
                "seed_ndcg100_std": round(float(np.std([se["ndcg100"] for se in seed_evals])), 6),
                "seed_r_pred_std_mean": round(float(np.mean([se["r_pred_std"] for se in seed_evals])), 6),
                "seed_r_pred_std_sd": round(float(np.std([se["r_pred_std"] for se in seed_evals])), 6),
                "seed_r_res_std_mean": round(float(np.mean([se["r_res_std"] for se in seed_evals])), 6),
                "seed_r_res_std_sd": round(float(np.std([se["r_res_std"] for se in seed_evals])), 6),
                "seed_r_pred_bn0_mean": round(float(np.mean([se["r_pred_bn0"] for se in seed_evals])), 6),
                "seed_r_pred_bn0_sd": round(float(np.std([se["r_pred_bn0"] for se in seed_evals])), 6),
                "seed_r_res_bn0_mean": round(float(np.mean([se["r_res_bn0"] for se in seed_evals])), 6),
                "seed_r_res_bn0_sd": round(float(np.std([se["r_res_bn0"] for se in seed_evals])), 6),
                "seed_rmse_std_mean": round(float(np.mean([se["rmse_std"] for se in seed_evals])), 6),
                "seed_rmse_bn0_mean": round(float(np.mean([se["rmse_bn0"] for se in seed_evals])), 6),
                # Rank-Borda 5-seed consensus
                "borda_p50": borda_eval["p50"],
                "borda_ndcg100": borda_eval["ndcg100"],
                "borda_r_pred_std": borda_eval["r_pred_std"],
                "borda_r_res_std": borda_eval["r_res_std"],
                "borda_r_pred_bn0": borda_eval["r_pred_bn0"],
                "borda_r_res_bn0": borda_eval["r_res_bn0"],
                "borda_rmse_std": borda_eval["rmse_std"],
                "borda_rmse_bn0": borda_eval["rmse_bn0"],
                # Mean decoded delta 5-seed consensus
                "mean_delta_cons_r_pred_std": cons_std["consensus_pearson_delta_measured"],
                "mean_delta_cons_r_res_std": round(_safe_pearson(cons_res_std[mask], true_resid[mask]), 6),
                "mean_delta_cons_rmse_std": cal_cons_std["rmse"],
                "mean_delta_cons_r_pred_bn0": cons_bn0["consensus_pearson_delta_measured"],
                "mean_delta_cons_r_res_bn0": round(_safe_pearson(cons_res_bn0[mask], true_resid[mask]), 6),
                "mean_delta_cons_rmse_bn0": cal_cons_bn0["rmse"],
            }
            item_rows.append(row)

    df = pd.DataFrame(item_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(S1_SUMMARY_CSV, index=False)

    num_cols = [c for c in df.columns if c not in ("dataset", "panel_idx", "name", "tier")]

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        return {"n": int(len(sub)), **{c: round(float(sub[c].mean()), 6) for c in num_cols}}

    summary = {
        "stage": "Stage B Block 3B: S1 Sampling Stochasticity & 5-Seed Consensus (5 Tahoe + 5 K562)",
        "seeds": list(S1_SEEDS),
        "temperature": 0.7,
        "load_report": load_rep_dict,
        "aggregate_tahoe_5": _agg(df[df["dataset"] == "tahoe"]),
        "aggregate_k562_5": _agg(df[df["dataset"] == "k562"]),
        "aggregate_all_10": _agg(df),
        "per_item_rows": item_rows,
    }
    _atomic_write_json(S1_SUMMARY_JSON, summary)

    print("\n=== STAGE B BLOCK 3B: S1 STOCHASTICITY & 5-SEED CONSENSUS SUMMARY ===", flush=True)
    for label, d in (
        ("TAHOE (5)", summary["aggregate_tahoe_5"]),
        ("K562 (5)", summary["aggregate_k562_5"]),
        ("ALL (10)", summary["aggregate_all_10"]),
    ):
        print(
            f"\n--- {label} ---\n"
            f"  Seed-to-Seed J50={d['pairwise_seed_j50_mean']:.3f} (sd={d['pairwise_seed_j50_std']:.3f}, "
            f"range=[{d['pairwise_seed_j50_min']:.3f},{d['pairwise_seed_j50_max']:.3f}]) | "
            f"Seed-to-Greedy J50={d['seed_to_greedy_j50_mean']:.3f}\n"
            f"  Greedy t=0.0:    P50={d['greedy_p50']:.3f} NDCG={d['greedy_ndcg100']:.3f} | "
            f"rP_std={d['greedy_r_pred_std']:.4f} (rRes={d['greedy_r_res_std']:+.4f}) | "
            f"rP_bn0={d['greedy_r_pred_bn0']:.4f} (rRes_bn0={d['greedy_r_res_bn0']:+.4f}) | RMSE_std={d['greedy_rmse_std']:.4f}\n"
            f"  Single t=0.7:    P50={d['seed_p50_mean']:.3f}±{d['seed_p50_std']:.3f} NDCG={d['seed_ndcg100_mean']:.3f}±{d['seed_ndcg100_std']:.3f} | "
            f"rP_std={d['seed_r_pred_std_mean']:.4f}±{d['seed_r_pred_std_sd']:.4f} (rRes={d['seed_r_res_std_mean']:+.4f}) | "
            f"rP_bn0={d['seed_r_pred_bn0_mean']:.4f} (rRes_bn0={d['seed_r_res_bn0_mean']:+.4f}) | RMSE_std={d['seed_rmse_std_mean']:.4f}\n"
            f"  Borda 5-seed:    P50={d['borda_p50']:.3f} NDCG={d['borda_ndcg100']:.3f} | "
            f"rP_std={d['borda_r_pred_std']:.4f} (rRes={d['borda_r_res_std']:+.4f}) | "
            f"rP_bn0={d['borda_r_pred_bn0']:.4f} (rRes_bn0={d['borda_r_res_bn0']:+.4f}) | RMSE_std={d['borda_rmse_std']:.4f}\n"
            f"  MeanDelta 5-sd:  rP_std={d['mean_delta_cons_r_pred_std']:.4f} (rRes={d['mean_delta_cons_r_res_std']:+.4f}, RMSE={d['mean_delta_cons_rmse_std']:.4f}) | "
            f"rP_bn0={d['mean_delta_cons_r_pred_bn0']:.4f} (rRes_bn0={d['mean_delta_cons_r_res_bn0']:+.4f}, RMSE={d['mean_delta_cons_rmse_bn0']:.4f})",
            flush=True,
        )
    print(f"\nSaved {S1_SUMMARY_JSON} and {S1_SUMMARY_CSV}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    contexts = {
        "tahoe": load_dataset_context("tahoe"),
        "k562": load_dataset_context("k562"),
    }

    if args.eval_only:
        load_rep_dict = json.loads((M1_RAW_DIR / "_block3_load_report.json").read_text(encoding="utf-8"))
        m1_records = {}
        s1_records = {}
        for ds in ("tahoe", "k562"):
            for item in contexts[ds]["items"]:
                pidx = item["panel_idx"]
                if item["in_m1"]:
                    for arm in M1_ARMS:
                        m1_records[(ds, pidx, arm)] = json.loads(
                            (M1_RAW_DIR / f"{ds}_{pidx:02d}_{item['safe_name']}_{arm}.json").read_text(encoding="utf-8")
                        )
                if item["in_s1"]:
                    for seed in S1_SEEDS:
                        s1_records[(ds, pidx, seed)] = json.loads(
                            (S1_RAW_DIR / f"{ds}_{pidx:02d}_{item['safe_name']}_seed{seed}.json").read_text(encoding="utf-8")
                        )
    else:
        load_rep_dict, m1_records, s1_records = run_all_generations(
            contexts, max_new_tokens=args.max_new_tokens, no_resume=args.no_resume
        )

    evaluate_m1(contexts, load_rep_dict, m1_records)
    evaluate_s1(contexts, load_rep_dict, s1_records)


if __name__ == "__main__":
    main()

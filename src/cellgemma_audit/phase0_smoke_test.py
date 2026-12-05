r"""Phase 0 Step 2 Smoke Test & BF16 vs NF4 Parity Check for CellGemma-E4B.

Supports two reproducible CLI modes:
  1. `--mode parity` (10-prompt bf16 vs 4-bit NF4 quantization parity check):
       Runs 5 K562 CRISPRi knockdowns + 5 Tahoe drugs with deterministic greedy decoding
       (`temperature=0.0`) under both unquantized `bf16_auto_offload (cpu_resident)` and
       `nf4_4bit_auto_offload (ple_cpu_resident)`. Measures:
         - Signed token Jaccard@50 / @20 / @all
         - Sign agreement on shared genes
         - Spearman rank correlation on shared signed genes
         - Decoded residual vector correlation `r(res_bf16, res_nf4)`
         - Decoded Pearson delta (`r_bf16`, `r_nf4`, `diff = r_nf4 - r_bf16`)
       Writes raw artifacts to `results/raw/cellgemma_phase0/parity/` and summary to
       `results/cellgemma_phase0/bf16_vs_nf4_parity.json`.

  2. `--mode smoke` (Phase 0 Step 2: 10 K562 + 10 Tahoe validation smoke test):
       Runs 10 K562 CRISPRi knockdowns + 10 Tahoe drugs through `CellGemmaRuntime` +
       `ExpressionDecoder`, logs every raw prompt, raw generation, decoded vector,
       quantization state, and latency to `results/raw/cellgemma_phase0/smoke/`, and
       computes Pearson delta and residual correlation vs `mean_delta_global` baseline
       with the hard STOP check if CellGemma fails to beat `mean_delta_global`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HOME", r"E:\research\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\research\hf_cache\hub")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from scipy.stats import pearsonr, spearmanr

from cellgemma_audit.eval_metrics import (
    compare_quantization_parity,
    compute_decoder_free_metrics,
    compute_token_diagnostics,
)
from cellgemma_audit.inference_runtime import (
    CellGemmaRuntime,
    load_decoder,
    reconstruct_expression,
)
from cellgemma_audit.prompt_builder import (
    build_crispr_perturbation,
    build_drug_perturbation,
    build_prompt,
    compute_string_copy_rate,
    extract_kg_partners,
)

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
ASSETS_DIR = PROJECT_ROOT / "data" / "cellgemma_assets"
TRIPLETS_DIR = PROJECT_ROOT / "data" / "validation_triplets"
RAW_OUT_ROOT = PROJECT_ROOT / "results" / "raw" / "cellgemma_phase0"
SUMMARY_OUT_ROOT = PROJECT_ROOT / "results" / "cellgemma_phase0"


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 2 or a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    r, _ = pearsonr(a64, b64)
    return float(r) if np.isfinite(r) else 0.0


def load_triplet_cases(
    dataset: str,
    n_items: int,
    *,
    kg_sentences: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Load `n_items` ground-truth perturbation cases from validation_triplets."""
    npz_path = TRIPLETS_DIR / f"{dataset}_triplets.npz"
    meta_path = TRIPLETS_DIR / f"{dataset}_metadata.json"
    npz = np.load(npz_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    genes = [str(g).upper() for g in npz["genes"].tolist()]
    ctrl_pb = npz["control_pseudobulk"].astype(np.float32)
    mean_delta_global = npz["mean_delta_global"].astype(np.float32)
    mean_shift_baseline = npz["mean_shift_baseline"].astype(np.float32)
    measured_mask = (
        npz["measured_gene_mask"].astype(bool)
        if "measured_gene_mask" in npz.files
        else np.ones(len(genes), dtype=bool)
    )

    if dataset == "k562" and kg_sentences is None:
        kg_sentences = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))

    cases: list[dict[str, Any]] = []
    n_avail = min(n_items, len(meta["perturbations"]))
    for idx in range(n_avail):
        p_meta = meta["perturbations"][idx]
        true_delta = npz["true_delta"][idx].astype(np.float32)
        pert_pb = npz["perturbed_pseudobulk"][idx].astype(np.float32)

        if dataset == "k562":
            gene = str(p_meta["gene"]).upper()
            cf = build_crispr_perturbation(gene, kg_sentences, condition="C0")  # type: ignore[arg-type]
            pert_text = cf.perturbation_text
            case_id = f"k562_{idx:02d}_{gene}"
            label = gene
            kg_partners = list(cf.mentioned_partners)
        elif dataset == "tahoe":
            drug = str(p_meta["drug_name"])
            smi = str(p_meta["canonical_smiles"])
            conc = str(p_meta["concentration"])
            cf = build_drug_perturbation(drug, smi, conc, condition="D0")
            pert_text = cf.perturbation_text
            safe_name = "".join(c if c.isalnum() else "_" for c in drug)[:24]
            case_id = f"tahoe_{idx:02d}_{safe_name}"
            label = drug
            kg_partners = []
        else:
            raise ValueError(f"Unsupported dataset: {dataset!r}")

        prompt = build_prompt(pert_text, genes, ctrl_pb, mean_shift_baseline)
        # Effective baseline delta (accounts for clamping at 0 in mean_shift_baseline)
        baseline_delta = (mean_shift_baseline - ctrl_pb).astype(np.float32)
        true_residual = (true_delta - baseline_delta).astype(np.float32)

        cases.append(
            {
                "dataset": dataset,
                "index": idx,
                "case_id": case_id,
                "label": label,
                "perturbation_meta": p_meta,
                "perturbation_text": pert_text,
                "prompt": prompt,
                "true_delta": true_delta,
                "perturbed_pseudobulk": pert_pb,
                "baseline_delta": baseline_delta,
                "true_residual": true_residual,
                "kg_partners": kg_partners,
            }
        )

    return {
        "dataset": dataset,
        "genes": genes,
        "measured_mask": measured_mask,
        "ctrl_pb": ctrl_pb,
        "mean_delta_global": mean_delta_global,
        "mean_shift_baseline": mean_shift_baseline,
        "metadata": meta,
        "cases": cases,
    }


def evaluate_decoded_prediction(
    raw_text: str,
    decoded: dict[str, Any],
    case: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Compute token diagnostics, decoder-free ranking metrics, and decoded continuous metrics."""
    pred_lfc = decoded["predicted_lfc"]
    pred_res = decoded["residual_vec"]
    true_delta = case["true_delta"]
    true_res = case["true_residual"]
    md_global = bundle["mean_delta_global"]
    base_delta = case["baseline_delta"]
    mask = bundle["measured_mask"]
    gene_to_idx = {g.upper(): i for i, g in enumerate(bundle["genes"])}

    token_diag = compute_token_diagnostics(
        raw_text,
        gene_to_idx,
        kg_partners=case["kg_partners"] if case["dataset"] == "k562" else None,
        target_gene=case["label"] if case["dataset"] == "k562" else None,
        true_resid=true_res,
        measured_mask=mask,
    )
    decoder_free = compute_decoder_free_metrics(
        decoded["up_genes"],
        decoded["down_genes"],
        gene_to_idx,
        true_res,
        measured_mask=mask,
    )

    r_pred_full = safe_pearson(pred_lfc, true_delta)
    r_md_full = safe_pearson(md_global, true_delta)
    r_base_full = safe_pearson(base_delta, true_delta)
    r_res_full = safe_pearson(pred_res, true_res)

    r_pred_meas = safe_pearson(pred_lfc[mask], true_delta[mask])
    r_md_meas = safe_pearson(md_global[mask], true_delta[mask])
    r_base_meas = safe_pearson(base_delta[mask], true_delta[mask])
    r_res_meas = safe_pearson(pred_res[mask], true_res[mask])

    metrics: dict[str, Any] = {
        "len_up": token_diag["len_up"],
        "len_down": token_diag["len_down"],
        "n_up": decoded["n_up"],
        "n_down": decoded["n_down"],
        "n_total_genes": decoded["n_up"] + decoded["n_down"],
        "valid_vocab_frac": token_diag["valid_vocab_frac"],
        "duplicate_token_frac": token_diag["duplicate_token_frac"],
        "sign_conflict_count": token_diag["sign_conflict_count"],
        "token_diagnostics": token_diag,
        "decoder_free": decoder_free,
        "pearson_delta_full": round(r_pred_full, 5),
        "pearson_mean_delta_global_full": round(r_md_full, 5),
        "pearson_baseline_clamped_full": round(r_base_full, 5),
        "delta_gain_over_mean_global_full": round(r_pred_full - r_md_full, 5),
        "residual_pearson_full": round(r_res_full, 5),
        "pearson_delta_measured": round(r_pred_meas, 5),
        "pearson_mean_delta_global_measured": round(r_md_meas, 5),
        "pearson_baseline_clamped_measured": round(r_base_meas, 5),
        "delta_gain_over_mean_global_measured": round(r_pred_meas - r_md_meas, 5),
        "residual_pearson_measured": round(r_res_meas, 5),
        "pred_residual_l2": round(float(np.linalg.norm(pred_res)), 5),
        "true_residual_l2": round(float(np.linalg.norm(true_res)), 5),
    }

    if case["dataset"] == "k562":
        all_pred_genes = decoded["up_genes"] + decoded["down_genes"]
        metrics["string_copy"] = compute_string_copy_rate(
            all_pred_genes, case["kg_partners"], target_gene=case["label"]
        )
    return metrics


def _signed_tokens(up_genes: Sequence[str], down_genes: Sequence[str], raw_text: str, valid_set: set[str]) -> list[str]:
    """Return ordered list of valid signed tokens `+GENE` / `-GENE` in exact generation order."""
    out: list[str] = []
    for tok in raw_text.split():
        if len(tok) > 1 and tok[0] in ("+", "-"):
            g = tok[1:].upper()
            if g in valid_set:
                out.append(f"{tok[0]}{g}")
    return out


def compute_token_parity(
    raw_a: str,
    raw_b: str,
    valid_genes: Sequence[str],
    dec_a: dict[str, Any],
    dec_b: dict[str, Any],
    true_delta: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute signed token Jaccard@k, Spearman rank correlation, and decoded delta parity."""
    valid_set = {g.upper() for g in valid_genes}
    toks_a = _signed_tokens(dec_a["up_genes"], dec_a["down_genes"], raw_a, valid_set)
    toks_b = _signed_tokens(dec_b["up_genes"], dec_b["down_genes"], raw_b, valid_set)

    def _jaccard_at_k(k: int | None) -> float:
        sa = set(toks_a[:k] if k is not None else toks_a)
        sb = set(toks_b[:k] if k is not None else toks_b)
        union = sa | sb
        return round(len(sa & sb) / len(union), 5) if union else 1.0

    # Unsigned gene overlap & sign agreement
    sign_a: dict[str, str] = {}
    for t in toks_a:
        sign_a.setdefault(t[1:], t[0])
    sign_b: dict[str, str] = {}
    for t in toks_b:
        sign_b.setdefault(t[1:], t[0])
    shared_unsigned = set(sign_a.keys()) & set(sign_b.keys())
    sign_agree = (
        round(sum(1 for g in shared_unsigned if sign_a[g] == sign_b[g]) / len(shared_unsigned), 5)
        if shared_unsigned
        else 0.0
    )

    # First-appearance rank correlation on shared signed tokens
    rank_a: dict[str, int] = {}
    for i, t in enumerate(toks_a):
        rank_a.setdefault(t, i)
    rank_b: dict[str, int] = {}
    for i, t in enumerate(toks_b):
        rank_b.setdefault(t, i)
    shared_signed = sorted(set(rank_a.keys()) & set(rank_b.keys()))
    if len(shared_signed) >= 3:
        rho, _ = spearmanr([rank_a[t] for t in shared_signed], [rank_b[t] for t in shared_signed])
        spearman_rho = round(float(rho), 5) if np.isfinite(rho) else 0.0
    else:
        spearman_rho = 0.0

    r_res_ab = safe_pearson(dec_a["residual_vec"], dec_b["residual_vec"])
    r_lfc_ab = safe_pearson(dec_a["predicted_lfc"], dec_b["predicted_lfc"])
    r_a_full = safe_pearson(dec_a["predicted_lfc"], true_delta)
    r_b_full = safe_pearson(dec_b["predicted_lfc"], true_delta)
    r_a_meas = safe_pearson(dec_a["predicted_lfc"][mask], true_delta[mask])
    r_b_meas = safe_pearson(dec_b["predicted_lfc"][mask], true_delta[mask])

    return {
        "n_signed_a": len(toks_a),
        "n_signed_b": len(toks_b),
        "n_shared_signed": len(shared_signed),
        "n_shared_unsigned": len(shared_unsigned),
        "signed_jaccard_at_20": _jaccard_at_k(20),
        "signed_jaccard_at_50": _jaccard_at_k(50),
        "signed_jaccard_all": _jaccard_at_k(None),
        "sign_agreement_on_shared": sign_agree,
        "rank_spearman_shared_signed": spearman_rho,
        "decoded_residual_pearson_ab": round(r_res_ab, 5),
        "decoded_lfc_pearson_ab": round(r_lfc_ab, 5),
        "pearson_delta_bf16_full": round(r_a_full, 5),
        "pearson_delta_nf4_full": round(r_b_full, 5),
        "pearson_delta_diff_nf4_minus_bf16_full": round(r_b_full - r_a_full, 5),
        "pearson_delta_bf16_measured": round(r_a_meas, 5),
        "pearson_delta_nf4_measured": round(r_b_meas, 5),
        "pearson_delta_diff_nf4_minus_bf16_measured": round(r_b_meas - r_a_meas, 5),
    }


def _run_batch_for_mode(
    bundles: dict[str, dict[str, Any]],
    *,
    precision_mode: str,
    offload_strategy: str,
    skip_ple_projections: bool,
    temperature: float,
    max_new_tokens: int,
    seed: int,
    raw_dir: Path,
    run_tag: str,
    resume: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all prompts in `bundles` under a single precision_mode, caching raw outputs to disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    decoders = {ds: load_decoder(ds)[0] for ds in bundles}

    # Check if all cached when resume=True
    all_case_ids = [c["case_id"] for b in bundles.values() for c in b["cases"]]
    cached_results: dict[str, dict[str, Any]] = {}
    missing_ids: set[str] = set()
    for cid in all_case_ids:
        jp = raw_dir / f"{run_tag}__{cid}.json"
        npzp = raw_dir / f"{run_tag}__{cid}.npz"
        if resume and jp.exists() and npzp.exists():
            cached_results[cid] = json.loads(jp.read_text(encoding="utf-8"))
        else:
            missing_ids.add(cid)

    load_rep_path = raw_dir / f"{run_tag}__load_report.json"
    load_report_dict: dict[str, Any]
    if not missing_ids and load_rep_path.exists():
        print(f"[{run_tag}] All {len(all_case_ids)} cases already cached in {raw_dir}.", flush=True)
        load_report_dict = json.loads(load_rep_path.read_text(encoding="utf-8"))
        return load_report_dict, cached_results

    rt = CellGemmaRuntime(
        precision_mode=precision_mode,  # type: ignore[arg-type]
        offload_strategy=offload_strategy,  # type: ignore[arg-type]
        skip_ple_projections=skip_ple_projections,
    )
    load_rep = rt.load()
    load_report_dict = load_rep.to_dict()
    load_rep_path.write_text(json.dumps(load_report_dict, indent=2), encoding="utf-8")
    print(
        f"[{run_tag}] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"4bit={load_rep.linear4bit_count} bf16={load_rep.linear_unquantized_count} | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    try:
        for ds, bundle in bundles.items():
            decoder = decoders[ds]
            for case in bundle["cases"]:
                cid = case["case_id"]
                if cid in cached_results:
                    continue
                gen = rt.generate(
                    case["prompt"],
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                )
                decoded = reconstruct_expression(
                    gen.raw_text,
                    bundle["genes"],
                    bundle["ctrl_pb"],
                    bundle["mean_shift_baseline"],
                    decoder,
                )
                metrics = evaluate_decoded_prediction(gen.raw_text, decoded, case, bundle)

                # Save continuous decoded vectors to .npz
                np.savez_compressed(
                    raw_dir / f"{run_tag}__{cid}.npz",
                    residual_vec=decoded["residual_vec"],
                    predicted_expr=decoded["predicted_expr"],
                    predicted_lfc=decoded["predicted_lfc"],
                )
                record = {
                    "run_tag": run_tag,
                    "dataset": ds,
                    "index": case["index"],
                    "case_id": cid,
                    "label": case["label"],
                    "perturbation_meta": case["perturbation_meta"],
                    "perturbation_text": case["perturbation_text"],
                    "prompt": case["prompt"],
                    "generation": gen.to_dict(),
                    "up_genes": decoded["up_genes"],
                    "down_genes": decoded["down_genes"],
                    "metrics": metrics,
                    "quantization_state": {
                        "precision_mode": load_rep.precision_mode,
                        "offload_strategy": load_rep.offload_strategy,
                        "skip_ple_projections": load_rep.skip_ple_projections,
                        "linear4bit_count": load_rep.linear4bit_count,
                        "linear_unquantized_count": load_rep.linear_unquantized_count,
                    },
                }
                (raw_dir / f"{run_tag}__{cid}.json").write_text(
                    json.dumps(record, indent=2), encoding="utf-8"
                )
                cached_results[cid] = record
                print(
                    f"  [{run_tag}] {cid:26s} | {gen.generated_n_tokens:3d} tok ({gen.tok_per_s:5.2f} tok/s) "
                    f"| r_pred={metrics['pearson_delta_measured']:.4f} vs r_md={metrics['pearson_mean_delta_global_measured']:.4f} "
                    f"(gain={metrics['delta_gain_over_mean_global_measured']:+.4f}) | r_res={metrics['residual_pearson_measured']:.4f}",
                    flush=True,
                )
    finally:
        rt.unload()

    return load_report_dict, cached_results


def run_parity_check(args: argparse.Namespace) -> dict[str, Any]:
    """Run 10-prompt (5 K562 + 5 Tahoe) deterministic greedy bf16 vs 4-bit NF4 parity check."""
    kg = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    bundles = {
        "k562": load_triplet_cases("k562", args.n_per_dataset, kg_sentences=kg),
        "tahoe": load_triplet_cases("tahoe", args.n_per_dataset),
    }
    raw_dir = RAW_OUT_ROOT / "parity"

    nf4_load, nf4_recs = _run_batch_for_mode(
        bundles,
        precision_mode="nf4_4bit_auto_offload",
        offload_strategy="ple_cpu_resident",
        skip_ple_projections=not args.no_skip_ple_proj,
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        raw_dir=raw_dir,
        run_tag="nf4_ple_cpu",
        resume=not args.no_resume,
    )

    bf16_load, bf16_recs = _run_batch_for_mode(
        bundles,
        precision_mode="bf16_auto_offload",
        offload_strategy="cpu_resident",
        skip_ple_projections=True,
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        raw_dir=raw_dir,
        run_tag="bf16_cpu_ref",
        resume=not args.no_resume,
    )

    per_case_parity: list[dict[str, Any]] = []
    q1_bf16_records: list[dict[str, Any]] = []
    q1_nf4_records: list[dict[str, Any]] = []
    for ds, bundle in bundles.items():
        for case in bundle["cases"]:
            cid = case["case_id"]
            rec_a = bf16_recs[cid]
            rec_b = nf4_recs[cid]
            q1_bf16_records.append(
                {
                    "id": cid,
                    "up": rec_a["up_genes"],
                    "down": rec_a["down_genes"],
                    "pearson_delta": rec_a["metrics"]["pearson_delta_measured"],
                    "pearson_resid": rec_a["metrics"]["residual_pearson_measured"],
                }
            )
            q1_nf4_records.append(
                {
                    "id": cid,
                    "up": rec_b["up_genes"],
                    "down": rec_b["down_genes"],
                    "pearson_delta": rec_b["metrics"]["pearson_delta_measured"],
                    "pearson_resid": rec_b["metrics"]["residual_pearson_measured"],
                }
            )
            vec_a = np.load(raw_dir / f"bf16_cpu_ref__{cid}.npz")
            vec_b = np.load(raw_dir / f"nf4_ple_cpu__{cid}.npz")
            dec_a = {
                "up_genes": rec_a["up_genes"],
                "down_genes": rec_a["down_genes"],
                "residual_vec": vec_a["residual_vec"],
                "predicted_lfc": vec_a["predicted_lfc"],
            }
            dec_b = {
                "up_genes": rec_b["up_genes"],
                "down_genes": rec_b["down_genes"],
                "residual_vec": vec_b["residual_vec"],
                "predicted_lfc": vec_b["predicted_lfc"],
            }
            par = compute_token_parity(
                rec_a["generation"]["raw_text"],
                rec_b["generation"]["raw_text"],
                bundle["genes"],
                dec_a,
                dec_b,
                case["true_delta"],
                bundle["measured_mask"],
            )
            par["dataset"] = ds
            par["case_id"] = cid
            par["label"] = case["label"]
            par["bf16_tok_per_s"] = rec_a["generation"]["tok_per_s"]
            par["nf4_tok_per_s"] = rec_b["generation"]["tok_per_s"]
            par["bf16_len_up"] = rec_a["metrics"]["len_up"]
            par["bf16_len_down"] = rec_a["metrics"]["len_down"]
            par["bf16_valid_vocab_frac"] = rec_a["metrics"]["valid_vocab_frac"]
            par["nf4_len_up"] = rec_b["metrics"]["len_up"]
            par["nf4_len_down"] = rec_b["metrics"]["len_down"]
            par["nf4_valid_vocab_frac"] = rec_b["metrics"]["valid_vocab_frac"]
            par["bf16_decoder_free"] = rec_a["metrics"]["decoder_free"]
            par["nf4_decoder_free"] = rec_b["metrics"]["decoder_free"]
            per_case_parity.append(par)

    q1_eval_metrics = compare_quantization_parity(q1_bf16_records, q1_nf4_records, k_jaccard=50)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        keys = [
            "signed_jaccard_at_20",
            "signed_jaccard_at_50",
            "signed_jaccard_all",
            "sign_agreement_on_shared",
            "rank_spearman_shared_signed",
            "decoded_residual_pearson_ab",
            "decoded_lfc_pearson_ab",
            "pearson_delta_bf16_full",
            "pearson_delta_nf4_full",
            "pearson_delta_diff_nf4_minus_bf16_full",
            "pearson_delta_bf16_measured",
            "pearson_delta_nf4_measured",
            "pearson_delta_diff_nf4_minus_bf16_measured",
            "bf16_tok_per_s",
            "nf4_tok_per_s",
        ]
        return {k: round(float(np.mean([r[k] for r in rows])), 5) for k in keys}

    summary = {
        "n_prompts_total": len(per_case_parity),
        "n_per_dataset": args.n_per_dataset,
        "temperature": 0.0,
        "max_new_tokens": args.max_new_tokens,
        "bf16_load_report": bf16_load,
        "nf4_load_report": nf4_load,
        "eval_metrics_q1_parity": q1_eval_metrics,
        "aggregate_all": _agg(per_case_parity),
        "aggregate_by_dataset": {
            ds: _agg([r for r in per_case_parity if r["dataset"] == ds]) for ds in bundles
        },
        "per_case": per_case_parity,
    }
    SUMMARY_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = SUMMARY_OUT_ROOT / "bf16_vs_nf4_parity.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== BF16 vs NF4 PARITY SUMMARY ({len(per_case_parity)} prompts) ===", flush=True)
    print(json.dumps(summary["aggregate_all"], indent=2), flush=True)
    print("By dataset:", json.dumps(summary["aggregate_by_dataset"], indent=2), flush=True)
    print(f"Saved parity report to {out_path}", flush=True)
    return summary


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    """Run Phase 0 Step 2 smoke test (10 K562 + 10 Tahoe) with hard STOP check."""
    kg = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    bundles = {
        "k562": load_triplet_cases("k562", args.n_per_dataset, kg_sentences=kg),
        "tahoe": load_triplet_cases("tahoe", args.n_per_dataset),
    }
    raw_dir = RAW_OUT_ROOT / "smoke"
    run_tag = f"{args.precision_mode}_t{str(args.temperature).replace('.', 'p')}_max{args.max_new_tokens}"

    load_rep, recs = _run_batch_for_mode(
        bundles,
        precision_mode=args.precision_mode,
        offload_strategy=args.offload_strategy,
        skip_ple_projections=not args.no_skip_ple_proj,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        raw_dir=raw_dir,
        run_tag=run_tag,
        resume=not args.no_resume,
    )

    dataset_summaries: dict[str, Any] = {}
    stop_reasons: list[str] = []

    for ds, bundle in bundles.items():
        rows = [recs[c["case_id"]]["metrics"] for c in bundle["cases"]]
        gens = [recs[c["case_id"]]["generation"] for c in bundle["cases"]]
        mean_r_pred_full = float(np.mean([r["pearson_delta_full"] for r in rows]))
        mean_r_md_full = float(np.mean([r["pearson_mean_delta_global_full"] for r in rows]))
        mean_r_pred_meas = float(np.mean([r["pearson_delta_measured"] for r in rows]))
        mean_r_md_meas = float(np.mean([r["pearson_mean_delta_global_measured"] for r in rows]))
        mean_r_res_meas = float(np.mean([r["residual_pearson_measured"] for r in rows]))
        win_rate = float(np.mean([r["pearson_delta_measured"] > r["pearson_mean_delta_global_measured"] for r in rows]))
        beats_baseline = mean_r_pred_meas > mean_r_md_meas

        ds_sum: dict[str, Any] = {
            "n_perturbations": len(rows),
            "mean_pearson_delta_full": round(mean_r_pred_full, 5),
            "mean_pearson_mean_delta_global_full": round(mean_r_md_full, 5),
            "mean_gain_full": round(mean_r_pred_full - mean_r_md_full, 5),
            "mean_pearson_delta_measured": round(mean_r_pred_meas, 5),
            "mean_pearson_mean_delta_global_measured": round(mean_r_md_meas, 5),
            "mean_gain_measured": round(mean_r_pred_meas - mean_r_md_meas, 5),
            "mean_residual_pearson_measured": round(mean_r_res_meas, 5),
            "win_rate_vs_mean_global": round(win_rate, 4),
            "beats_mean_delta_global": beats_baseline,
            "mean_len_up": round(float(np.mean([r["len_up"] for r in rows])), 2),
            "mean_len_down": round(float(np.mean([r["len_down"] for r in rows])), 2),
            "mean_valid_vocab_frac": round(float(np.mean([r["valid_vocab_frac"] for r in rows])), 5),
            "mean_precision_at_50": round(float(np.mean([r["decoder_free"]["precision_at_50"] for r in rows])), 5),
            "mean_recall_at_50": round(float(np.mean([r["decoder_free"]["recall_at_50"] for r in rows])), 5),
            "mean_ndcg_at_100": round(float(np.mean([r["decoder_free"]["ndcg_at_100"] for r in rows])), 5),
            "mean_signed_rank_spearman": round(
                float(np.mean([r["decoder_free"]["signed_rank_spearman"] for r in rows])), 5
            ),
            "mean_signed_rank_spearman_pred_only": round(
                float(np.mean([r["decoder_free"]["signed_rank_spearman_pred_only"] for r in rows])), 5
            ),
            "mean_generated_tokens": round(float(np.mean([g["generated_n_tokens"] for g in gens])), 2),
            "mean_tok_per_s": round(float(np.mean([g["tok_per_s"] for g in gens])), 3),
            "mean_latency_s": round(float(np.mean([g["elapsed_s"] for g in gens])), 3),
            "eos_stop_rate": round(float(np.mean([g["stopped_by_eos"] for g in gens])), 4),
        }
        if ds == "k562":
            ds_sum["mean_string_copy_precision"] = round(
                float(np.mean([r["string_copy"]["copy_precision"] for r in rows])), 5
            )
            ds_sum["mean_string_copy_recall"] = round(
                float(np.mean([r["string_copy"]["copy_recall"] for r in rows])), 5
            )
            ds_sum["mean_copy_rate_among_true_degs"] = round(
                float(
                    np.mean(
                        [r["token_diagnostics"]["string_copy_stats"]["copy_rate_among_true_degs"] for r in rows]
                    )
                ),
                5,
            )
            ds_sum["mean_copy_rate_among_false_positives"] = round(
                float(
                    np.mean(
                        [
                            r["token_diagnostics"]["string_copy_stats"]["copy_rate_among_false_positives"]
                            for r in rows
                        ]
                    )
                ),
                5,
            )
            ds_sum["self_predicted_rate"] = round(
                float(np.mean([r["string_copy"]["self_predicted"] for r in rows])), 4
            )
        dataset_summaries[ds] = ds_sum

        if not beats_baseline:
            stop_reasons.append(
                f"{ds}: CellGemma mean Pearson delta ({mean_r_pred_meas:.4f}) failed to beat "
                f"mean_delta_global baseline ({mean_r_md_meas:.4f})."
            )

    summary = {
        "run_tag": run_tag,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "load_report": load_rep,
        "dataset_summaries": dataset_summaries,
        "hard_stop_triggered": len(stop_reasons) > 0,
        "hard_stop_reasons": stop_reasons,
        "per_case": [
            {
                "case_id": c["case_id"],
                "dataset": c["dataset"],
                "label": c["label"],
                "generation_summary": {
                    k: recs[c["case_id"]]["generation"][k]
                    for k in ("prompt_n_tokens", "generated_n_tokens", "elapsed_s", "tok_per_s", "stopped_by_eos")
                },
                "metrics": recs[c["case_id"]]["metrics"],
            }
            for b in bundles.values()
            for c in b["cases"]
        ],
    }

    SUMMARY_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = SUMMARY_OUT_ROOT / "phase0_smoke_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PHASE 0 STEP 2 SMOKE TEST SUMMARY ===", flush=True)
    print(json.dumps(dataset_summaries, indent=2), flush=True)
    if summary["hard_stop_triggered"]:
        print("!!! HARD STOP TRIGGERED !!!", flush=True)
        for reason in stop_reasons:
            print(f"  - {reason}", flush=True)
    else:
        print("PASS: CellGemma beat mean_delta_global on both K562 and Tahoe!", flush=True)
    print(f"Saved smoke test summary to {out_path}", flush=True)
    return summary


def run_plateau_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Generate ONCE up to `max_new_tokens=2048` (or EOS) on 3 K562 + 3 Tahoe prompts,
    then slice generated token IDs at [128, 256, 512, 1024, 2048] (+ EOS if earlier)
    and evaluate every prefix via eval_metrics.py & ExpressionDecoder.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from cellgemma_audit.prompt_builder import wrap_gemma4_turn

    budgets = [128, 256, 512, 1024, 2048]
    max_budget = max(budgets)
    if args.max_new_tokens is not None and args.max_new_tokens != max_budget:
        max_budget = int(args.max_new_tokens)
        budgets = sorted({b for b in budgets if b <= max_budget} | {max_budget})

    kg = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    k562_full = load_triplet_cases("k562", 10, kg_sentences=kg)
    tahoe_full = load_triplet_cases("tahoe", 10)

    # Select 3 K562 (GATA1, MYC, BRD4) + 3 Tahoe (TAK-901, Bortezomib, Trametinib)
    k562_targets = {"GATA1", "MYC", "BRD4"}
    tahoe_targets = {"TAK-901", "Bortezomib", "Trametinib"}
    k562_cases = [c for c in k562_full["cases"] if c["label"] in k562_targets]
    tahoe_cases = [c for c in tahoe_full["cases"] if c["label"] in tahoe_targets]
    # Keep canonical order
    k562_order = ["GATA1", "MYC", "BRD4"]
    tahoe_order = ["TAK-901", "Bortezomib", "Trametinib"]
    k562_cases.sort(key=lambda c: k562_order.index(c["label"]))
    tahoe_cases.sort(key=lambda c: tahoe_order.index(c["label"]))

    bundles = {
        "k562": {**k562_full, "cases": k562_cases},
        "tahoe": {**tahoe_full, "cases": tahoe_cases},
    }
    decoders = {ds: load_decoder(ds)[0] for ds in bundles}
    raw_dir = RAW_OUT_ROOT / "plateau"
    raw_dir.mkdir(parents=True, exist_ok=True)

    class _PrefixTimer(StoppingCriteria):
        def __init__(self, prompt_len: int, targets: Sequence[int], t_start: float) -> None:
            self.prompt_len = prompt_len
            self.targets = set(targets)
            self.t_start = t_start
            self.times: dict[int, float] = {}

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            gen_len = int(input_ids.shape[1] - self.prompt_len)
            if gen_len in self.targets and gen_len not in self.times:
                self.times[gen_len] = round(time.perf_counter() - self.t_start, 3)
            return False

    rt = CellGemmaRuntime(
        precision_mode=args.precision_mode,  # type: ignore[arg-type]
        offload_strategy=args.offload_strategy,  # type: ignore[arg-type]
        skip_ple_projections=not args.no_skip_ple_proj,
    )
    load_rep = rt.load()
    load_rep_dict = load_rep.to_dict()
    (raw_dir / "plateau__load_report.json").write_text(json.dumps(load_rep_dict, indent=2), encoding="utf-8")
    print(
        f"[plateau] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    per_case_out: list[dict[str, Any]] = []
    try:
        for ds, bundle in bundles.items():
            decoder = decoders[ds]
            for case in bundle["cases"]:
                cid = case["case_id"]
                cache_path = raw_dir / f"plateau__{cid}.json"
                if (not args.no_resume) and cache_path.exists():
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    gen_ids_list = cached["gen_token_ids"]
                    prompt_n_tokens = cached["prompt_n_tokens"]
                    stopped_by_eos = cached["stopped_by_eos"]
                    total_elapsed_s = cached["total_elapsed_s"]
                    step_times = {int(k): float(v) for k, v in cached["step_times_s"].items()}
                else:
                    wrapped = wrap_gemma4_turn(case["prompt"])
                    inputs = rt.tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
                    prompt_n_tokens = int(inputs["input_ids"].shape[1])
                    inputs_dev = {k: v.to(rt.input_device) for k, v in inputs.items()}

                    do_sample = args.temperature > 0.0
                    torch.manual_seed(args.seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(args.seed)

                    t0 = time.perf_counter()
                    timer_cb = _PrefixTimer(prompt_n_tokens, budgets, t0)
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": max_budget,
                        "do_sample": do_sample,
                        "pad_token_id": rt.tokenizer.pad_token_id,
                        "eos_token_id": [rt.tokenizer.eos_token_id, rt.eot_token_id],
                        "stopping_criteria": StoppingCriteriaList([timer_cb]),
                    }
                    if do_sample:
                        gen_kwargs["temperature"] = float(args.temperature)

                    with torch.no_grad():
                        outputs = rt.model.generate(**inputs_dev, **gen_kwargs)
                    total_elapsed_s = round(time.perf_counter() - t0, 3)

                    gen_ids = outputs[0, prompt_n_tokens:]
                    gen_ids_list = [int(x) for x in gen_ids.tolist()]
                    last_id = gen_ids_list[-1] if gen_ids_list else -1
                    stopped_by_eos = last_id in (int(rt.tokenizer.eos_token_id), rt.eot_token_id)
                    step_times = dict(timer_cb.times)
                    step_times[len(gen_ids_list)] = total_elapsed_s

                    raw_full_text = rt.tokenizer.decode(gen_ids_list, skip_special_tokens=True).strip()
                    cache_path.write_text(
                        json.dumps(
                            {
                                "case_id": cid,
                                "dataset": ds,
                                "label": case["label"],
                                "prompt_n_tokens": prompt_n_tokens,
                                "generated_n_tokens": len(gen_ids_list),
                                "stopped_by_eos": stopped_by_eos,
                                "total_elapsed_s": total_elapsed_s,
                                "tok_per_s": round(len(gen_ids_list) / total_elapsed_s, 4)
                                if total_elapsed_s > 0
                                else 0.0,
                                "step_times_s": {str(k): v for k, v in sorted(step_times.items())},
                                "gen_token_ids": gen_ids_list,
                                "raw_full_text": raw_full_text,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                n_gen = len(gen_ids_list)
                eval_points: list[tuple[str, int]] = [(str(b), min(b, n_gen)) for b in budgets]
                if stopped_by_eos and n_gen < max_budget:
                    eval_points.append(("EOS", n_gen))

                prefix_results: dict[str, Any] = {}
                print(
                    f"\n[plateau] {cid} (total={n_gen} tok, eos={stopped_by_eos}, time={total_elapsed_s}s, "
                    f"{n_gen / total_elapsed_s:.2f} tok/s):",
                    flush=True,
                )
                for tag, cut in eval_points:
                    sub_ids = gen_ids_list[:cut]
                    sub_text = rt.tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
                    decoded = reconstruct_expression(
                        sub_text,
                        bundle["genes"],
                        bundle["ctrl_pb"],
                        bundle["mean_shift_baseline"],
                        decoder,
                    )
                    metrics = evaluate_decoded_prediction(sub_text, decoded, case, bundle)
                    wall_s = step_times.get(cut, total_elapsed_s)
                    entry = {
                        "budget_tag": tag,
                        "actual_tokens": cut,
                        "hit_eos_at_or_before": bool(stopped_by_eos and cut >= n_gen),
                        "wall_clock_s": wall_s,
                        "len_up": metrics["len_up"],
                        "len_down": metrics["len_down"],
                        "valid_vocab_frac": metrics["valid_vocab_frac"],
                        "precision_at_50": metrics["decoder_free"]["precision_at_50"],
                        "recall_at_50": metrics["decoder_free"]["recall_at_50"],
                        "ndcg_at_100": metrics["decoder_free"]["ndcg_at_100"],
                        "signed_rank_spearman": metrics["decoder_free"]["signed_rank_spearman"],
                        "signed_rank_spearman_pred_only": metrics["decoder_free"][
                            "signed_rank_spearman_pred_only"
                        ],
                        "pearson_delta_measured": metrics["pearson_delta_measured"],
                        "pearson_delta_full": metrics["pearson_delta_full"],
                        "pearson_mean_delta_global_measured": metrics["pearson_mean_delta_global_measured"],
                        "delta_over_mean_shift": metrics["delta_gain_over_mean_global_measured"],
                        "residual_pearson_measured": metrics["residual_pearson_measured"],
                        "pred_residual_l2": metrics["pred_residual_l2"],
                    }
                    prefix_results[tag] = entry
                    print(
                        f"  budget={tag:4s} (tok={cut:4d}, {wall_s:6.1f}s) | up={entry['len_up']:3d} dn={entry['len_down']:3d} "
                        f"| P@50={entry['precision_at_50']:.3f} NDCG@100={entry['ndcg_at_100']:.3f} "
                        f"| r_pred={entry['pearson_delta_measured']:.4f} vs r_md={entry['pearson_mean_delta_global_measured']:.4f} "
                        f"(gain={entry['delta_over_mean_shift']:+.4f}) | r_res={entry['residual_pearson_measured']:+.4f}",
                        flush=True,
                    )

                per_case_out.append(
                    {
                        "case_id": cid,
                        "dataset": ds,
                        "label": case["label"],
                        "prompt_n_tokens": prompt_n_tokens,
                        "total_generated_tokens": n_gen,
                        "stopped_by_eos": stopped_by_eos,
                        "total_elapsed_s": total_elapsed_s,
                        "tok_per_s": round(n_gen / total_elapsed_s, 4) if total_elapsed_s > 0 else 0.0,
                        "prefixes": prefix_results,
                    }
                )
    finally:
        rt.unload()

    # Aggregate by dataset and prefix budget
    agg_by_dataset: dict[str, dict[str, Any]] = {}
    agg_keys = [
        "actual_tokens",
        "wall_clock_s",
        "len_up",
        "len_down",
        "valid_vocab_frac",
        "precision_at_50",
        "recall_at_50",
        "ndcg_at_100",
        "signed_rank_spearman",
        "signed_rank_spearman_pred_only",
        "pearson_delta_measured",
        "pearson_mean_delta_global_measured",
        "delta_over_mean_shift",
        "residual_pearson_measured",
    ]
    for ds in ("k562", "tahoe"):
        ds_cases = [c for c in per_case_out if c["dataset"] == ds]
        agg_by_dataset[ds] = {}
        for b in budgets:
            tag = str(b)
            rows = [c["prefixes"][tag] for c in ds_cases if tag in c["prefixes"]]
            if rows:
                agg_by_dataset[ds][tag] = {
                    k: round(float(np.mean([r[k] for r in rows])), 5) for k in agg_keys
                }

    summary = {
        "temperature": args.temperature,
        "seed": args.seed,
        "budgets": budgets,
        "load_report": load_rep_dict,
        "aggregate_by_dataset_and_budget": agg_by_dataset,
        "per_case": per_case_out,
    }
    SUMMARY_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = SUMMARY_OUT_ROOT / "token_plateau_sweep.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TOKEN PLATEAU SWEEP SUMMARY ===", flush=True)
    print(json.dumps(agg_by_dataset, indent=2), flush=True)
    print(f"Saved plateau sweep to {out_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["parity", "smoke", "plateau"], required=True)
    parser.add_argument("--n-per-dataset", type=int, default=None)
    parser.add_argument(
        "--precision-mode",
        choices=["bf16_cuda", "bf16_auto_offload", "nf4_4bit_cuda", "nf4_4bit_auto_offload"],
        default="nf4_4bit_auto_offload",
    )
    parser.add_argument(
        "--offload-strategy",
        choices=["auto_default", "ple_cpu_resident", "cpu_resident", "hf_auto"],
        default="auto_default",
    )
    parser.add_argument("--no-skip-ple-proj", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.mode == "parity":
        if args.n_per_dataset is None:
            args.n_per_dataset = 5
        if args.max_new_tokens is None:
            args.max_new_tokens = 128
        run_parity_check(args)
    elif args.mode == "plateau":
        if args.max_new_tokens is None:
            args.max_new_tokens = 2048
        run_plateau_sweep(args)
    else:
        if args.n_per_dataset is None:
            args.n_per_dataset = 10
        if args.max_new_tokens is None:
            args.max_new_tokens = 512
        res = run_smoke_test(args)
        if res["hard_stop_triggered"]:
            sys.exit(2)


if __name__ == "__main__":
    main()

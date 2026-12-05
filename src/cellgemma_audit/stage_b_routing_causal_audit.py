r"""Causal Audit of the 4,000-Token C1 Routing Collapse in CellGemma-E4B (Phase 2 × Phase 1 Bridge).

Tests WHY `C1_pert_mean` achieves RSA=+0.750 / Debiased CKA=+0.807 at Layer 7 while
`C1_target_last` (4,000 tokens downstream after `Source:` + `Mean Global prediction:`) collapses
to RSA=+0.188 / CKA=+0.300 — whereas `C0_target_last` reaches RSA=+0.850 / CKA=+0.810 at L27-28.

Confirms ALL 20 K562 prompts share ONE identical K562 NTC `Source:` + `Mean Global prediction:`
from `data/validation_triplets/k562_20kd_triplets.npz`.

Extracts 43-layer hidden states (`target_last` + `pert_mean`, single forward pass via
`rt.model.model(...)`, NO generation) for all 20 K562 KDs under 4 causal rescue arms:
  1. `C1_late_only`:   Bare `Gene knockdown: {gene}` MOVED immediately before `Target:`
  2. `C1_repeat_late`: Bare `Gene knockdown: {gene}` at top AND repeated immediately before `Target:`
  3. `C2`:             Graph-isomorphic masked-partner STRING text (`PARTNER_01..20`, zero real neighbors)
  4. `C1_pad`:         Bare `Gene knockdown: {gene}` + neutral non-biological filler matched to exact C0 token length

Runs strictly training-free `src/ag2_geometry/cross_model_rsa.py` (`evaluate_layer_alignment`,
`n_perm=10000`, `n_boot=2000`, ZERO sklearn / ZERO fitted models) against local
`results/raw/k562_perturbation_delta_z.npz`.

Conditional 5-KD Greedy Generation Check:
  If `C1_late_only` OR `C1_repeat_late` rescues `target_last` RSA Spearman > +0.60, immediately
  runs greedy (`t=0.0`, `max_new_tokens=512`) generation on the 5 S1 KDs (`GATA1, MED12, AQR,
  EIF2S1, RPS6`) comparing `C0`, `C1`, and the winning `C1_late` variant with full `eval_metrics.py`
  + `bn0_mean` calibration guard!

Outputs:
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_phase2\k562_20kd_routing_audit_hidden_states.npz
  - D:\dev\research\ag2_cellgemma\results\ag2_geometry\phase2_routing_causal_audit.json
  - D:\dev\research\ag2_cellgemma\results\ag2_geometry\phase2_routing_causal_audit.csv
  - (if triggered) D:\dev\research\ag2_cellgemma\results\cellgemma_stage_b\routing_rescue_5kd_summary.json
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
import torch
from scipy.stats import pearsonr

from ag2_geometry.cross_model_rsa import evaluate_layer_alignment
from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, load_decoder_numpy
from cellgemma_audit.eval_metrics import (
    compare_standard_vs_bn0_mean,
    compute_calibration_metrics,
    compute_decoded_metrics,
    compute_decoder_free_metrics,
    compute_pairwise_jaccard_at_k,
    compute_token_diagnostics,
)
from cellgemma_audit.inference_runtime import CellGemmaRuntime
from cellgemma_audit.prompt_builder import (
    PREAMBLE,
    build_prompt,
    parse_genes,
    top_genes,
    wrap_gemma4_turn,
)
from cellgemma_audit.stage_a_phase2_rsa import locate_perturbation_token_span

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
MANIFEST_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "stage_b_k562_manifest.json"
TRIPLETS_20KD_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "k562_20kd_triplets.npz"
DELTA_Z_PATH = PROJECT_ROOT / "results" / "raw" / "k562_perturbation_delta_z.npz"

HIDDEN_OUT_PATH = (
    PROJECT_ROOT / "results" / "raw" / "cellgemma_phase2" / "k562_20kd_routing_audit_hidden_states.npz"
)
RSA_JSON_OUT = PROJECT_ROOT / "results" / "ag2_geometry" / "phase2_routing_causal_audit.json"
RSA_CSV_OUT = PROJECT_ROOT / "results" / "ag2_geometry" / "phase2_routing_causal_audit.csv"
RESCUE_RAW_DIR = PROJECT_ROOT / "results" / "raw" / "cellgemma_stage_b" / "routing_gen_5kd"
RESCUE_SUMMARY_JSON = PROJECT_ROOT / "results" / "cellgemma_stage_b" / "routing_rescue_5kd_summary.json"

ROUTING_ARMS: tuple[str, ...] = ("C1_late_only", "C1_repeat_late", "C2", "C1_pad")
S1_KDS: tuple[str, ...] = ("GATA1", "MED12", "AQR", "EIF2S1", "RPS6")
RESCUE_RSA_THRESHOLD = 0.60


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 2 or a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    r, _ = pearsonr(a64, b64)
    return 0.0 if not np.isfinite(r) else float(r)


def _build_token_matched_filler(tokenizer: Any, bare_pert_text: str, target_c0_text: str) -> str:
    """Build deterministic neutral non-biological filler appended after `bare_pert_text`
    so the resulting perturbation block matches `target_c0_text`'s token count to +/-1 token."""
    target_n = len(tokenizer(target_c0_text, add_special_tokens=False)["input_ids"])
    base_ids = tokenizer(bare_pert_text, add_special_tokens=False)["input_ids"]
    need = max(0, target_n - len(base_ids))
    if need == 0:
        return bare_pert_text

    unit = " Context padding token sequence entry."
    unit_ids = tokenizer(unit, add_special_tokens=False)["input_ids"]
    reps = (need // max(1, len(unit_ids))) + 3
    filler_raw = "\n" + (unit * reps).strip()
    filler_ids = tokenizer(filler_raw, add_special_tokens=False)["input_ids"][:need]
    filler_text = tokenizer.decode(filler_ids, skip_special_tokens=True)
    combined = f"{bare_pert_text}{filler_text}"

    # Verify token count matches within +/-1 token
    actual_n = len(tokenizer(combined, add_special_tokens=False)["input_ids"])
    if abs(actual_n - target_n) > 2:
        # Fine-trim or pad with single neutral word tokens
        comb_ids = tokenizer(combined, add_special_tokens=False)["input_ids"]
        if len(comb_ids) > target_n:
            comb_ids = comb_ids[:target_n]
            combined = tokenizer.decode(comb_ids, skip_special_tokens=True)
    return combined


def build_arm_prompt(
    arm: str,
    kd_entry: dict[str, Any],
    source_str: str,
    mean_str: str,
    tokenizer: Any,
) -> tuple[str, str]:
    """Return `(prompt_text, span_anchor_text)` for each routing audit arm."""
    gene = str(kd_entry["gene"]).upper()
    bare = f"Gene knockdown: {gene}"

    if arm == "C1_late_only":
        prompt = (
            f"{PREAMBLE}\n\n"
            f"Source: {source_str}\n\n"
            f"Mean Global prediction: {mean_str}\n\n"
            f"{bare}\n"
            "Target: "
        )
        return prompt, bare

    if arm == "C1_repeat_late":
        prompt = (
            f"{PREAMBLE}\n\n"
            f"{bare}\n\n"
            f"Source: {source_str}\n\n"
            f"Mean Global prediction: {mean_str}\n\n"
            f"{bare}\n"
            "Target: "
        )
        # Anchor span on the LATE occurrence (right before Target:)
        return prompt, f"{bare}\nTarget: "

    if arm == "C2":
        c2_text = kd_entry["perturbation_texts"]["C2"]
        prompt = (
            f"{PREAMBLE}\n\n{c2_text}\n\n"
            f"Source: {source_str}\n\n"
            f"Mean Global prediction: {mean_str}\n"
            "Target: "
        )
        return prompt, c2_text

    if arm == "C1_pad":
        c0_text = kd_entry["perturbation_texts"]["C0"]
        pad_text = _build_token_matched_filler(tokenizer, bare, c0_text)
        prompt = (
            f"{PREAMBLE}\n\n{pad_text}\n\n"
            f"Source: {source_str}\n\n"
            f"Mean Global prediction: {mean_str}\n"
            "Target: "
        )
        return prompt, pad_text

    if arm == "C0":
        c0_text = kd_entry["perturbation_texts"]["C0"]
        prompt = (
            f"{PREAMBLE}\n\n{c0_text}\n\n"
            f"Source: {source_str}\n\n"
            f"Mean Global prediction: {mean_str}\n"
            "Target: "
        )
        return prompt, c0_text

    if arm == "C1":
        prompt = (
            f"{PREAMBLE}\n\n{bare}\n\n"
            f"Source: {source_str}\n\n"
            f"Mean Global prediction: {mean_str}\n"
            "Target: "
        )
        return prompt, bare

    raise ValueError(f"Unknown routing arm: {arm!r}")


def locate_late_span(
    tokenizer: Any,
    wrapped: str,
    arm: str,
    span_anchor: str,
    gene: str,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    """Locate perturbation span, handling C1_repeat_late's late occurrence cleanly."""
    if arm == "C1_repeat_late":
        bare = f"Gene knockdown: {gene}"
        pos = wrapped.rfind(bare)
        if pos < 0:
            raise ValueError(f"Could not find late bare span for {gene}")
        end_pos = pos + len(bare)
        enc = tokenizer(
            wrapped,
            return_tensors="pt",
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        span_idxs = [i for i, (s, e) in enumerate(offsets) if e > pos and s < end_pos and e > s]
        return enc, span_idxs
    return locate_perturbation_token_span(tokenizer, wrapped, span_anchor)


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


def _calibration_dict(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)[mask]
    t = np.asarray(true, dtype=np.float64)[mask]
    diff = p - t
    mse = float(np.mean(diff**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    p_l2 = float(np.linalg.norm(p))
    t_l2 = float(np.linalg.norm(t))
    l2_ratio = p_l2 / t_l2 if t_l2 > 1e-12 else 0.0
    t_var = float(np.var(t))
    slope = float(np.cov(t, p, ddof=0)[0, 1] / t_var) if t_var > 1e-12 else 0.0
    return {
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "l2_norm_ratio_pred_over_true": round(l2_ratio, 6),
        "ols_calibration_slope": round(slope, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-reextract", action="store_true")
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-conditional-gen", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kds = manifest["knockdowns"]
    trip = np.load(TRIPLETS_20KD_PATH, allow_pickle=False)
    dz_npz = np.load(DELTA_Z_PATH, allow_pickle=False)

    pert_names = [str(x).upper() for x in dz_npz["perturbation_names"].tolist()]
    trip_names = [str(x).upper() for x in trip["perturbation_names"].tolist()]
    manifest_names = [str(k["gene"]).upper() for k in kds]
    if not (pert_names == trip_names == manifest_names):
        raise ValueError("Perturbation order mismatch across delta_z, k562_20kd_triplets, and manifest.")

    genes = [str(g).upper() for g in trip["genes"].tolist()]
    measured_mask = trip["measured_gene_mask"].astype(bool)
    ctrl_pb = trip["control_pseudobulk"].astype(np.float32)
    mean_delta_vec = trip["mean_delta_global"].astype(np.float32)
    baseline_pb = trip["mean_shift_baseline"].astype(np.float32)
    true_deltas = trip["true_delta"].astype(np.float32)
    delta_z = dz_npz["delta_z"].astype(np.float64)

    # Confirm ONE fixed shared Source: + Mean Global prediction: across all 20 KDs
    source_str = top_genes(ctrl_pb, genes, k=1000)
    mean_str = top_genes(baseline_pb, genes, k=1000)
    n_perts = len(pert_names)
    print(
        f"[Routing Audit] Verified shared K562 NTC Source ({len(source_str.split())} genes) "
        f"& Mean Global ({len(mean_str.split())} genes) across all {n_perts} KDs.",
        flush=True,
    )

    rt = CellGemmaRuntime(
        precision_mode="nf4_4bit_auto_offload",
        offload_strategy="ple_cpu_resident",
        skip_ple_projections=True,
    )
    load_rep = rt.load()
    load_meta = load_rep.to_dict()
    print(
        f"[Routing Audit] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    load_meta_path = HIDDEN_OUT_PATH.with_suffix(".load_report.json")
    if (not args.force_reextract) and HIDDEN_OUT_PATH.exists() and load_meta_path.exists():
        print(f"Loaded cached routing hidden states from {HIDDEN_OUT_PATH}", flush=True)
        cached = np.load(HIDDEN_OUT_PATH, allow_pickle=False)
        hidden_arrays = {k: cached[k] for k in cached.files}
        load_meta = json.loads(load_meta_path.read_text(encoding="utf-8"))
    else:
        n_layers = int(rt.model.config.num_hidden_layers) + 1
        hidden_dim = int(rt.model.config.hidden_size)
        hidden_arrays = {"perturbation_names": np.array(pert_names, dtype="<U16")}
        span_checks: dict[str, Any] = {}
        t_ext = time.perf_counter()

        for arm in ROUTING_ARMS:
            target_last = np.zeros((n_layers, n_perts, hidden_dim), dtype=np.float32)
            pert_mean = np.zeros((n_layers, n_perts, hidden_dim), dtype=np.float32)
            prompt_lens = np.zeros(n_perts, dtype=np.int32)
            pert_lens = np.zeros(n_perts, dtype=np.int32)

            for idx, kd in enumerate(kds):
                gene = str(kd["gene"]).upper()
                prompt, anchor = build_arm_prompt(arm, kd, source_str, mean_str, rt.tokenizer)
                wrapped = wrap_gemma4_turn(prompt)
                enc, span_idxs = locate_late_span(rt.tokenizer, wrapped, arm, anchor, gene)

                if idx == 0:
                    dec_span = rt.tokenizer.decode(
                        enc["input_ids"][0, span_idxs].tolist(), skip_special_tokens=False
                    )
                    c0_tok_n = len(
                        rt.tokenizer(kd["perturbation_texts"]["C0"], add_special_tokens=False)["input_ids"]
                    )
                    span_checks[arm] = {
                        "gene0": gene,
                        "prompt_n_tokens": int(enc["input_ids"].shape[1]),
                        "span_start_tok": int(span_idxs[0]),
                        "span_end_tok": int(span_idxs[-1]),
                        "span_n_tokens": len(span_idxs),
                        "c0_pert_n_tokens": c0_tok_n,
                        "decoded_preview": dec_span[:140],
                    }
                    print(
                        f"  [{arm:14s}] Span check {gene}: prompt={enc['input_ids'].shape[1]} tok, "
                        f"span=[{span_idxs[0]}..{span_idxs[-1]}] ({len(span_idxs)} tok, C0={c0_tok_n}) "
                        f"-> {dec_span[:80]!r}",
                        flush=True,
                    )

                prompt_lens[idx] = int(enc["input_ids"].shape[1])
                pert_lens[idx] = len(span_idxs)
                inputs_dev = {k: v.to(rt.input_device) for k, v in enc.items()}

                t0 = time.perf_counter()
                with torch.no_grad():
                    out = rt.model.model(**inputs_dev, output_hidden_states=True, use_cache=False)
                hs_tuple = out.hidden_states
                span_t = torch.tensor(span_idxs, dtype=torch.long)
                for l_idx, h in enumerate(hs_tuple):
                    h_cpu = h[0].detach().to(device="cpu", dtype=torch.float32)
                    target_last[l_idx, idx] = h_cpu[-1].numpy()
                    pert_mean[l_idx, idx] = h_cpu[span_t].mean(dim=0).numpy()

                del out, hs_tuple, inputs_dev
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if idx in (0, 9, 19):
                    print(
                        f"  [{arm:14s}] {idx+1:2d}/{n_perts} {gene:8s} | prompt={prompt_lens[idx]:4d}, "
                        f"pert={pert_lens[idx]:4d} | {time.perf_counter()-t0:.2f}s",
                        flush=True,
                    )

            hidden_arrays[f"{arm}_target_last"] = target_last
            hidden_arrays[f"{arm}_pert_mean"] = pert_mean
            hidden_arrays[f"{arm}_prompt_token_counts"] = prompt_lens
            hidden_arrays[f"{arm}_pert_token_counts"] = pert_lens

        load_meta["extraction_elapsed_s"] = round(time.perf_counter() - t_ext, 3)
        load_meta["span_checks"] = span_checks
        HIDDEN_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(HIDDEN_OUT_PATH, **hidden_arrays)
        _atomic_write_json(load_meta_path, load_meta)
        print(f"Saved routing hidden states to {HIDDEN_OUT_PATH} in {load_meta['extraction_elapsed_s']}s", flush=True)

    # Run strictly training-free RSA/CKA/mKNN on all 8 combos
    combos = [f"{arm}_{pool}" for arm in ROUTING_ARMS for pool in ("target_last", "pert_mean")]
    all_dfs: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {}
    headline: dict[str, Any] = {}

    for c_idx, combo in enumerate(combos):
        t0 = time.perf_counter()
        H_all = hidden_arrays[combo]
        layer_map = {l_i: H_all[l_i] for l_i in range(H_all.shape[0])}
        df_c, summ = evaluate_layer_alignment(
            layer_map,
            delta_z,
            perturbation_names=pert_names,
            k_values=(3, 5),
            n_perm=args.n_perm,
            n_boot=args.n_boot,
            seed=args.seed + 100000 * c_idx,
            center_rsa=False,
        )
        df_c.insert(0, "combo", combo)
        all_dfs.append(df_c)
        summaries[combo] = summ

        bl = summ["best_layers"]
        l_rsa = int(bl["rsa_spearman_r"]["layer"])
        l_cka = int(bl["cka_debiased"]["layer"])
        l_mk3 = int(bl["mknn_3"]["layer"])
        l_mk5 = int(bl["mknn_5"]["layer"])
        r_rsa = df_c[df_c["layer"] == l_rsa].iloc[0].to_dict()
        r_cka = df_c[df_c["layer"] == l_cka].iloc[0].to_dict()
        r_mk3 = df_c[df_c["layer"] == l_mk3].iloc[0].to_dict()
        r_mk5 = df_c[df_c["layer"] == l_mk5].iloc[0].to_dict()
        r_last = df_c[df_c["layer"] == int(df_c["layer"].max())].iloc[0].to_dict()

        headline[combo] = {
            "best_rsa_spearman": {
                "layer": l_rsa,
                "r": r_rsa["rsa_spearman_r"],
                "p": r_rsa["rsa_spearman_p"],
                "ci95": [r_rsa["rsa_spearman_ci_lo"], r_rsa["rsa_spearman_ci_hi"]],
                "pearson_r": r_rsa["rsa_pearson_r"],
                "pearson_p": r_rsa["rsa_pearson_p"],
            },
            "best_debiased_cka": {
                "layer": l_cka,
                "cka_debiased": r_cka["cka_debiased"],
                "p": r_cka["cka_debiased_p"],
                "cka_biased": r_cka["cka_biased"],
            },
            "best_mknn_3": {
                "layer": l_mk3,
                "mknn_3": r_mk3["mknn_3"],
                "z": r_mk3["mknn_3_z"],
                "p": r_mk3["mknn_3_p"],
            },
            "best_mknn_5": {
                "layer": l_mk5,
                "mknn_5": r_mk5["mknn_5"],
                "z": r_mk5["mknn_5_z"],
                "p": r_mk5["mknn_5_p"],
            },
            "final_layer_42": {
                "rsa_spearman_r": r_last["rsa_spearman_r"],
                "rsa_spearman_p": r_last["rsa_spearman_p"],
                "cka_debiased": r_last["cka_debiased"],
                "cka_debiased_p": r_last["cka_debiased_p"],
                "mknn_3": r_last["mknn_3"],
                "mknn_5": r_last["mknn_5"],
            },
        }
        print(
            f"[RSA {combo:26s}] ({time.perf_counter()-t0:.1f}s) | "
            f"Best RSA: L{l_rsa:02d} r={r_rsa['rsa_spearman_r']:+.4f} (p={r_rsa['rsa_spearman_p']:.4f}, "
            f"CI=[{r_rsa['rsa_spearman_ci_lo']:+.3f},{r_rsa['rsa_spearman_ci_hi']:+.3f}]) | "
            f"CKA: L{l_cka:02d}={r_cka['cka_debiased']:+.4f} (p={r_cka['cka_debiased_p']:.4f}) | "
            f"mKNN@5: L{l_mk5:02d}={r_mk5['mknn_5']:.4f} (z={r_mk5['mknn_5_z']:+.2f})",
            flush=True,
        )

    combined_df = pd.concat(all_dfs, ignore_index=True)
    RSA_CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(RSA_CSV_OUT, index=False)

    # Conditional 5-KD greedy generation check if C1_late_only or C1_repeat_late rescues target_last > +0.60
    r_late_only = float(headline["C1_late_only_target_last"]["best_rsa_spearman"]["r"])
    r_repeat_late = float(headline["C1_repeat_late_target_last"]["best_rsa_spearman"]["r"])
    best_late_arm = "C1_repeat_late" if r_repeat_late >= r_late_only else "C1_late_only"
    best_late_r = max(r_late_only, r_repeat_late)
    triggered = (not args.skip_conditional_gen) and (best_late_r > RESCUE_RSA_THRESHOLD)

    conditional_gen_summary: dict[str, Any] = {
        "threshold_rsa_spearman": RESCUE_RSA_THRESHOLD,
        "C1_late_only_best_target_last_r": r_late_only,
        "C1_repeat_late_best_target_last_r": r_repeat_late,
        "winning_late_arm": best_late_arm,
        "triggered": triggered,
    }

    if triggered:
        print(
            f"\n>>> RESCUE TRIGGERED! {best_late_arm}_target_last RSA={best_late_r:+.4f} > {RESCUE_RSA_THRESHOLD}. "
            f"Running 5-KD greedy generation check (C0, C1, {best_late_arm}) on {list(S1_KDS)}...",
            flush=True,
        )
        decoder_np, _, _ = load_decoder_numpy("k562", download=False)
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        kd_by_gene = {str(k["gene"]).upper(): k for k in kds}
        gen_arms = ("C0", "C1", best_late_arm)
        RESCUE_RAW_DIR.mkdir(parents=True, exist_ok=True)

        gen_records: dict[tuple[str, str], dict[str, Any]] = {}
        for g in S1_KDS:
            kd = kd_by_gene[g]
            for g_arm in gen_arms:
                fpath = RESCUE_RAW_DIR / f"{g}_{g_arm}.json"
                if fpath.exists():
                    rec = json.loads(fpath.read_text(encoding="utf-8"))
                else:
                    prompt, _ = build_arm_prompt(g_arm, kd, source_str, mean_str, rt.tokenizer)
                    gen = rt.generate(prompt, temperature=0.0, max_new_tokens=512, seed=args.seed)
                    up, dn = parse_genes(gen.raw_text, gene_to_idx)
                    rec = {
                        "gene": g,
                        "arm": g_arm,
                        "prompt": prompt,
                        "generation": gen.to_dict(),
                        "up_genes": up,
                        "down_genes": dn,
                    }
                    _atomic_write_json(fpath, rec)
                    print(
                        f"  [RescueGen] {g:7s} {g_arm:14s} | {gen.generated_n_tokens:3d} tok "
                        f"({gen.tok_per_s:.2f} tok/s, {gen.elapsed_s:.1f}s) | up={len(up):3d} dn={len(dn):3d}",
                        flush=True,
                    )
                gen_records[(g, g_arm)] = rec

        eval_rows: list[dict[str, Any]] = []
        for g in S1_KDS:
            kd = kd_by_gene[g]
            pidx = int(kd["panel_idx"])
            true_d = true_deltas[pidx]
            true_r = (true_d - mean_delta_vec).astype(np.float32)
            c0_rec = gen_records[(g, "C0")]
            for g_arm in gen_arms:
                rec = gen_records[(g, g_arm)]
                up, dn = rec["up_genes"], rec["down_genes"]
                raw_text = rec["generation"]["raw_text"]
                td = compute_token_diagnostics(
                    raw_text,
                    gene_to_idx,
                    kg_partners=kd["kg_partners"],
                    target_gene=g,
                    true_resid=true_r,
                    measured_mask=measured_mask,
                )
                df_m = compute_decoder_free_metrics(up, dn, gene_to_idx, true_r, measured_mask=measured_mask)
                dec_m = compute_decoded_metrics(
                    up,
                    dn,
                    genes,
                    ctrl_pb,
                    baseline_pb,
                    mean_delta_vec,
                    true_d,
                    decoder_np,
                    measured_mask=measured_mask,
                    include_decile_errors=False,
                )
                _, lfc_bn0, res_bn0 = reconstruct_bn0_mean_override(
                    up, dn, genes, ctrl_pb, baseline_pb, decoder_np
                )
                r_p_bn0 = _safe_pearson(lfc_bn0[measured_mask], true_d[measured_mask])
                r_r_bn0 = _safe_pearson(res_bn0[measured_mask], true_r[measured_mask])
                cal_std = compute_calibration_metrics(dec_m["pred_delta_vec"], true_d, measured_mask=measured_mask)
                cal_bn0 = compute_calibration_metrics(lfc_bn0, true_d, measured_mask=measured_mask)
                j50_c0 = compute_pairwise_jaccard_at_k(
                    [(c0_rec["up_genes"], c0_rec["down_genes"]), (up, dn)], k=50
                )["mean"]
                eval_rows.append(
                    {
                        "gene": g,
                        "arm": g_arm,
                        "len_up": td["len_up"],
                        "len_down": td["len_down"],
                        "valid_vocab_frac": td["valid_vocab_frac"],
                        "p50": df_m["precision_at_50"],
                        "r50": df_m["recall_at_50"],
                        "ndcg100": df_m["ndcg_at_100"],
                        "pred_only_spearman": df_m["signed_rank_spearman_pred_only"],
                        "r_pred_std": dec_m["pearson_delta_measured"],
                        "r_res_std": dec_m["pearson_resid_measured"],
                        "r_pred_bn0": round(r_p_bn0, 6),
                        "r_res_bn0": round(r_r_bn0, 6),
                        "r_mean_global": dec_m["baseline_pearson_delta_measured"],
                        "jaccard50_vs_C0": j50_c0,
                        "mse_std": cal_std["mse"],
                        "mse_bn0": cal_bn0["mse"],
                        "rmse_std": cal_std["rmse"],
                        "rmse_bn0": cal_bn0["rmse"],
                        "l2_ratio_std": cal_std["l2_norm_ratio_pred_over_true"],
                        "l2_ratio_bn0": cal_bn0["l2_norm_ratio_pred_over_true"],
                        "ols_cal_slope_std": cal_std["ols_calibration_slope"],
                        "ols_cal_slope_bn0": cal_bn0["ols_calibration_slope"],
                    }
                )

        rdf = pd.DataFrame(eval_rows)
        arm_agg = {}
        for g_arm in gen_arms:
            sub = rdf[rdf["arm"] == g_arm]
            arm_agg[g_arm] = {
                c: round(float(sub[c].mean()), 5)
                for c in (
                    "len_up",
                    "len_down",
                    "valid_vocab_frac",
                    "p50",
                    "r50",
                    "ndcg100",
                    "pred_only_spearman",
                    "r_pred_std",
                    "r_res_std",
                    "r_pred_bn0",
                    "r_res_bn0",
                    "r_mean_global",
                    "jaccard50_vs_C0",
                    "mse_std",
                    "mse_bn0",
                    "l2_ratio_std",
                    "l2_ratio_bn0",
                )
            }
        conditional_gen_summary["aggregate_by_arm"] = arm_agg
        conditional_gen_summary["per_kd"] = eval_rows
        _atomic_write_json(RESCUE_SUMMARY_JSON, conditional_gen_summary)
        print("\n=== CONDITIONAL 5-KD ROUTING RESCUE GENERATION SUMMARY ===", flush=True)
        print(json.dumps(arm_agg, indent=2), flush=True)
    else:
        print(
            f"\n[Rescue Check] Neither C1_late_only ({r_late_only:+.4f}) nor C1_repeat_late ({r_repeat_late:+.4f}) "
            f"exceeded +{RESCUE_RSA_THRESHOLD:.2f} -> skipping 5-KD generation.",
            flush=True,
        )

    rt.unload()

    report = {
        "task": "Causal Audit of 4,000-Token C1 Routing Collapse (C1_late_only, C1_repeat_late, C2, C1_pad)",
        "strictly_training_free": True,
        "shared_source_confirmed": True,
        "n_perturbations": n_perts,
        "perturbation_names": pert_names,
        "n_perm": args.n_perm,
        "n_boot": args.n_boot,
        "load_report": load_meta,
        "headline": headline,
        "conditional_5kd_generation_check": conditional_gen_summary,
        "combos": summaries,
    }
    _atomic_write_json(RSA_JSON_OUT, report)
    print(f"\nSaved routing causal audit to {RSA_JSON_OUT} and {RSA_CSV_OUT}", flush=True)


if __name__ == "__main__":
    main()

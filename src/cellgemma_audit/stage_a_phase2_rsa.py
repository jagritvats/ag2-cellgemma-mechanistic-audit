r"""Stage A Task #2: CellGemma-E4B Phase 2 Hidden-State Extraction & Training-Free Cross-Model RSA.

Extracts all 43 hidden-state layers (0 = embeddings through 42 = final decoder layer)
from google/cellgemma-e4b (`nf4_4bit_auto_offload`, `ple_cpu_resident`, `skip_ple_projections=True`)
on the exact 20 K562 CRISPRi knockdowns in `results/raw/k562_perturbation_delta_z.npz`
under two prompt conditions:
  - C0 (Standard):    Gene knockdown: {kg_sentences[gene].strip()}
  - C1 (Bare Symbol): Gene knockdown: {gene}

For each prompt, performs a single `torch.no_grad()` forward pass (`output_hidden_states=True`,
`use_cache=False`, NO generation) and pools:
  - `target_last`: hidden state at the final prompt token (`(43, 20, 2560)` float32)
  - `pert_mean`:   mean-pooled hidden state over the exact token span of the
                   `Gene knockdown: ...` perturbation section (`(43, 20, 2560)` float32)

Evaluates strictly training-free cross-model alignment via `src/ag2_geometry/cross_model_rsa.py`
(`evaluate_layer_alignment`, `n_perm=10000`, `n_boot=2000`, ZERO fitted models / ZERO sklearn):
  - C0_target_last vs encode_cells delta_z
  - C0_pert_mean   vs encode_cells delta_z
  - C1_target_last vs encode_cells delta_z
  - C1_pert_mean   vs encode_cells delta_z

Outputs:
  - D:\dev\research\ag2_cellgemma\results\raw\cellgemma_phase2\k562_20kd_hidden_states.npz
  - D:\dev\research\ag2_cellgemma\results\ag2_geometry\phase2_cellgemma_ag2_rsa.json
  - D:\dev\research\ag2_cellgemma\results\ag2_geometry\phase2_cellgemma_ag2_rsa.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", r"E:\research\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\research\hf_cache\hub")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
import torch

from ag2_geometry.cross_model_rsa import evaluate_layer_alignment
from cellgemma_audit.inference_runtime import CellGemmaRuntime
from cellgemma_audit.prompt_builder import (
    PREAMBLE,
    build_crispr_perturbation,
    build_prompt,
    wrap_gemma4_turn,
)

PROJECT_ROOT = Path(r"D:\dev\research\ag2_cellgemma")
DELTA_Z_PATH = PROJECT_ROOT / "results" / "raw" / "k562_perturbation_delta_z.npz"
TRIPLETS_PATH = PROJECT_ROOT / "data" / "validation_triplets" / "k562_triplets.npz"
KG_PATH = PROJECT_ROOT / "data" / "cellgemma_assets" / "kg_sentences.json"

HIDDEN_OUT_PATH = (
    PROJECT_ROOT / "results" / "raw" / "cellgemma_phase2" / "k562_20kd_hidden_states.npz"
)
RSA_JSON_OUT = PROJECT_ROOT / "results" / "ag2_geometry" / "phase2_cellgemma_ag2_rsa.json"
RSA_CSV_OUT = PROJECT_ROOT / "results" / "ag2_geometry" / "phase2_cellgemma_ag2_rsa.csv"


def locate_perturbation_token_span(
    tokenizer: Any,
    wrapped_prompt: str,
    pert_text: str,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    """Tokenize `wrapped_prompt` with `add_special_tokens=False` and return exact token indices
    overlapping `pert_text` inside the prompt."""
    start_char = wrapped_prompt.find(pert_text)
    if start_char < 0:
        raise ValueError("Could not locate perturbation text inside wrapped prompt.")
    end_char = start_char + len(pert_text)

    try:
        enc = tokenizer(
            wrapped_prompt,
            return_tensors="pt",
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        span_idxs = [
            i for i, (s, e) in enumerate(offsets) if e > start_char and s < end_char and e > s
        ]
        if span_idxs:
            return enc, span_idxs
    except Exception:
        enc = tokenizer(wrapped_prompt, return_tensors="pt", add_special_tokens=False)

    # Fallback via exact prefix tokenization
    prefix_before = wrapped_prompt[:start_char]
    prefix_end = wrapped_prompt[:end_char]
    n0 = len(tokenizer(prefix_before, add_special_tokens=False)["input_ids"])
    n1 = len(tokenizer(prefix_end, add_special_tokens=False)["input_ids"])
    n_tot = int(enc["input_ids"].shape[1])
    span_idxs = list(range(max(0, n0), min(n_tot, max(n0 + 1, n1))))
    return enc, span_idxs


def extract_hidden_states(
    *,
    precision_mode: str = "nf4_4bit_auto_offload",
    offload_strategy: str = "ple_cpu_resident",
    skip_ple_projections: bool = True,
    force_reextract: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 40 single-pass forward passes (20 KDs x {C0, C1}) and save hidden states."""
    dz_npz = np.load(DELTA_Z_PATH, allow_pickle=False)
    pert_names = [str(x).upper() for x in dz_npz["perturbation_names"].tolist()]
    n_perts = len(pert_names)

    load_meta_path = HIDDEN_OUT_PATH.with_suffix(".load_report.json")
    if (not force_reextract) and HIDDEN_OUT_PATH.exists() and load_meta_path.exists():
        print(f"Loaded cached hidden states from {HIDDEN_OUT_PATH}", flush=True)
        cached_npz = np.load(HIDDEN_OUT_PATH, allow_pickle=False)
        arrays = {k: cached_npz[k] for k in cached_npz.files}
        load_meta = json.loads(load_meta_path.read_text(encoding="utf-8"))
        return arrays, load_meta

    trip = np.load(TRIPLETS_PATH, allow_pickle=False)
    genes = [str(g).upper() for g in trip["genes"].tolist()]
    ctrl_pb = trip["control_pseudobulk"].astype(np.float32)
    baseline_pb = trip["mean_shift_baseline"].astype(np.float32)
    kg_sentences = json.loads(KG_PATH.read_text(encoding="utf-8"))

    rt = CellGemmaRuntime(
        precision_mode=precision_mode,  # type: ignore[arg-type]
        offload_strategy=offload_strategy,  # type: ignore[arg-type]
        skip_ple_projections=skip_ple_projections,
    )
    load_rep = rt.load()
    load_meta = load_rep.to_dict()
    print(
        f"[Phase2] Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"4bit={load_rep.linear4bit_count} bf16={load_rep.linear_unquantized_count} | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    n_layers = int(rt.model.config.num_hidden_layers) + 1  # 43 (0=embed .. 42=final)
    hidden_dim = int(rt.model.config.hidden_size)  # 2560

    results: dict[str, np.ndarray] = {
        "perturbation_names": np.array(pert_names, dtype="<U16"),
    }
    span_verification: dict[str, str] = {}

    t_all = time.perf_counter()
    try:
        for cond in ("C0", "C1"):
            target_last = np.zeros((n_layers, n_perts, hidden_dim), dtype=np.float32)
            pert_mean = np.zeros((n_layers, n_perts, hidden_dim), dtype=np.float32)
            prompt_lens = np.zeros(n_perts, dtype=np.int32)
            pert_lens = np.zeros(n_perts, dtype=np.int32)

            for idx, gene in enumerate(pert_names):
                cf = build_crispr_perturbation(gene, kg_sentences, condition=cond)  # type: ignore[arg-type]
                prompt = build_prompt(cf.perturbation_text, genes, ctrl_pb, baseline_pb)
                wrapped = wrap_gemma4_turn(prompt)
                enc, span_idxs = locate_perturbation_token_span(rt.tokenizer, wrapped, cf.perturbation_text)

                if idx == 0:
                    span_ids = enc["input_ids"][0, span_idxs].tolist()
                    decoded_span = rt.tokenizer.decode(span_ids, skip_special_tokens=False)
                    span_verification[cond] = decoded_span[:160]
                    print(
                        f"  [{cond}] Span check on {gene}: n_prompt={enc['input_ids'].shape[1]}, "
                        f"span=[{span_idxs[0]}..{span_idxs[-1]}] ({len(span_idxs)} tok) -> {decoded_span[:90]!r}",
                        flush=True,
                    )

                prompt_lens[idx] = int(enc["input_ids"].shape[1])
                pert_lens[idx] = len(span_idxs)
                inputs_dev = {k: v.to(rt.input_device) for k, v in enc.items()}

                t0 = time.perf_counter()
                with torch.no_grad():
                    # Call base Gemma4TextModel directly to skip the massive [1, ~4900, 282240] CPU lm_head matmul!
                    out = rt.model.model(
                        **inputs_dev,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                hs_tuple = out.hidden_states
                if len(hs_tuple) != n_layers:
                    raise RuntimeError(f"Expected {n_layers} hidden states, got {len(hs_tuple)}")

                span_t = torch.tensor(span_idxs, dtype=torch.long)
                for l_idx, h in enumerate(hs_tuple):
                    # h shape: (1, seq_len, 2560)
                    h_cpu = h[0].detach().to(device="cpu", dtype=torch.float32)
                    target_last[l_idx, idx] = h_cpu[-1].numpy()
                    pert_mean[l_idx, idx] = h_cpu[span_t].mean(dim=0).numpy()

                del out, hs_tuple, inputs_dev
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                dt = time.perf_counter() - t0
                print(
                    f"  [{cond}] {idx+1:2d}/{n_perts} {gene:8s} | prompt={prompt_lens[idx]:4d} tok, "
                    f"pert={pert_lens[idx]:4d} tok | {dt:.2f}s",
                    flush=True,
                )

            results[f"{cond}_target_last"] = target_last
            results[f"{cond}_pert_mean"] = pert_mean
            results[f"{cond}_prompt_token_counts"] = prompt_lens
            results[f"{cond}_pert_token_counts"] = pert_lens
    finally:
        rt.unload()

    total_s = round(time.perf_counter() - t_all, 3)
    load_meta["extraction_elapsed_s"] = total_s
    load_meta["span_verification_gene0"] = span_verification

    HIDDEN_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(HIDDEN_OUT_PATH, **results)
    load_meta_path.write_text(json.dumps(load_meta, indent=2), encoding="utf-8")
    print(f"Saved hidden states to {HIDDEN_OUT_PATH} in {total_s}s", flush=True)
    return results, load_meta


def run_cross_model_rsa(
    hidden_arrays: dict[str, np.ndarray],
    load_meta: dict[str, Any],
    *,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly training-free RSA, Debiased CKA, and mKNN@{3,5} across all 43 layers x 4 combos."""
    dz_npz = np.load(DELTA_Z_PATH, allow_pickle=False)
    pert_names = [str(x).upper() for x in dz_npz["perturbation_names"].tolist()]
    delta_z = dz_npz["delta_z"].astype(np.float64)

    saved_names = [str(x).upper() for x in hidden_arrays["perturbation_names"].tolist()]
    if saved_names != pert_names:
        raise ValueError(f"Perturbation order mismatch: {saved_names} vs {pert_names}")

    combos = ("C0_target_last", "C0_pert_mean", "C1_target_last", "C1_pert_mean")
    all_dfs: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {}

    for c_idx, combo in enumerate(combos):
        t0 = time.perf_counter()
        H_all = hidden_arrays[combo]  # (43, 20, 2560)
        layer_map = {layer_i: H_all[layer_i] for layer_i in range(H_all.shape[0])}
        df, summ = evaluate_layer_alignment(
            layer_map,
            delta_z,
            perturbation_names=pert_names,
            k_values=(3, 5),
            n_perm=n_perm,
            n_boot=n_boot,
            seed=seed + 100000 * c_idx,
            center_rsa=False,
        )
        df.insert(0, "combo", combo)
        all_dfs.append(df)
        summaries[combo] = summ
        bl = summ["best_layers"]
        best_rsa_l = int(bl["rsa_spearman_r"]["layer"])
        best_cka_l = int(bl["cka_debiased"]["layer"])
        best_row_rsa = df.loc[df["layer"] == best_rsa_l].iloc[0]
        best_row_cka = df.loc[df["layer"] == best_cka_l].iloc[0]
        print(
            f"[RSA {combo:14s}] ({time.perf_counter()-t0:.1f}s) | "
            f"Best RSA Spearman: L{best_rsa_l:02d} r={best_row_rsa['rsa_spearman_r']:+.4f} "
            f"(p={best_row_rsa['rsa_spearman_p']:.4f}, 95%CI=[{best_row_rsa['rsa_spearman_ci_lo']:+.3f}, {best_row_rsa['rsa_spearman_ci_hi']:+.3f}]) | "
            f"Best Debiased CKA: L{best_cka_l:02d} cka={best_row_cka['cka_debiased']:+.4f} (p={best_row_cka['cka_debiased_p']:.4f}) | "
            f"Best mKNN@3: L{int(bl['mknn_3']['layer']):02d}={bl['mknn_3']['value']:.4f} | "
            f"Best mKNN@5: L{int(bl['mknn_5']['layer']):02d}={bl['mknn_5']['value']:.4f}",
            flush=True,
        )

    combined_df = pd.concat(all_dfs, ignore_index=True)
    RSA_CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(RSA_CSV_OUT, index=False)

    # Compact headline summary per combo (including peak + final layer 42 + mid layer 21)
    headline: dict[str, Any] = {}
    for combo in combos:
        sub = combined_df[combined_df["combo"] == combo]
        bl = summaries[combo]["best_layers"]
        l_rsa = int(bl["rsa_spearman_r"]["layer"])
        l_cka = int(bl["cka_debiased"]["layer"])
        l_mk3 = int(bl["mknn_3"]["layer"])
        l_mk5 = int(bl["mknn_5"]["layer"])
        row_rsa = sub[sub["layer"] == l_rsa].iloc[0].to_dict()
        row_cka = sub[sub["layer"] == l_cka].iloc[0].to_dict()
        row_mk3 = sub[sub["layer"] == l_mk3].iloc[0].to_dict()
        row_mk5 = sub[sub["layer"] == l_mk5].iloc[0].to_dict()
        row_last = sub[sub["layer"] == int(sub["layer"].max())].iloc[0].to_dict()
        headline[combo] = {
            "best_rsa_spearman": {
                "layer": l_rsa,
                "r": row_rsa["rsa_spearman_r"],
                "p": row_rsa["rsa_spearman_p"],
                "ci95": [row_rsa["rsa_spearman_ci_lo"], row_rsa["rsa_spearman_ci_hi"]],
                "pearson_r": row_rsa["rsa_pearson_r"],
                "pearson_p": row_rsa["rsa_pearson_p"],
            },
            "best_debiased_cka": {
                "layer": l_cka,
                "cka_debiased": row_cka["cka_debiased"],
                "p": row_cka["cka_debiased_p"],
                "cka_biased": row_cka["cka_biased"],
            },
            "best_mknn_3": {
                "layer": l_mk3,
                "mknn_3": row_mk3["mknn_3"],
                "z": row_mk3["mknn_3_z"],
                "p": row_mk3["mknn_3_p"],
            },
            "best_mknn_5": {
                "layer": l_mk5,
                "mknn_5": row_mk5["mknn_5"],
                "z": row_mk5["mknn_5_z"],
                "p": row_mk5["mknn_5_p"],
            },
            "final_layer_42": {
                "rsa_spearman_r": row_last["rsa_spearman_r"],
                "rsa_spearman_p": row_last["rsa_spearman_p"],
                "cka_debiased": row_last["cka_debiased"],
                "cka_debiased_p": row_last["cka_debiased_p"],
                "mknn_3": row_last["mknn_3"],
                "mknn_5": row_last["mknn_5"],
            },
        }

    report = {
        "task": "Stage A Task #2: Phase 2 CellGemma-E4B vs AlphaGenome 2 encode_cells Training-Free Cross-Model RSA",
        "strictly_training_free": True,
        "n_perturbations": len(pert_names),
        "perturbation_names": pert_names,
        "n_layers": int(hidden_arrays["C0_target_last"].shape[0]),
        "n_perm": n_perm,
        "n_boot": n_boot,
        "load_report": load_meta,
        "headline": headline,
        "combos": summaries,
    }
    RSA_JSON_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 RSA report to {RSA_JSON_OUT} and {RSA_CSV_OUT}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-reextract", action="store_true")
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    arrays, load_meta = extract_hidden_states(force_reextract=args.force_reextract)
    run_cross_model_rsa(arrays, load_meta, n_perm=args.n_perm, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()

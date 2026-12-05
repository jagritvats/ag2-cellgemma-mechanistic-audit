r"""Task A1: Exact 256->2048 Token Plateau Decomposition (0 GPU, pure NumPy/SciPy).

Decomposes the decoded `r_pred` (`pearson_delta_measured`) and `r_res`
(`residual_pearson_measured`) gain between 256 tokens and 2048 tokens across the
6 cached Phase 0 plateau runs (3 Tahoe drugs + 3 K562 knockdowns) into an EXACT
additive identity:

  total_gain (256 -> 2048)
    = bn0_amplitude_gain      [M(prefix_256, len_2048) - M(prefix_256, len_256)]
    + genuine_tail_gene_gain  [M(full_2048,  len_2048) - M(prefix_256, len_2048)]

Also evaluates the practical length-invariant decoder fix (`override_bn0_mean`, setting
`len_up, len_down` to each decoder's exact `bn0.running_mean[2:4]` at 128/256/512-token
latency) and standalone tail-gene signal (tokens 257..2048 and interleaved ranks 101..500).

Saves: `D:\dev\research\ag2_cellgemma\results\cellgemma_phase0\plateau_decomposition.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, load_decoder_numpy
from cellgemma_audit.eval_metrics import dedup_preserve_order, interleave_signed_ranks
from cellgemma_audit.prompt_builder import parse_genes

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
VAL_DIR = ROOT / "data" / "validation_triplets"
PLATEAU_DIR = ROOT / "results" / "raw" / "cellgemma_phase0" / "plateau"
SWEEP_JSON = ROOT / "results" / "cellgemma_phase0" / "token_plateau_sweep.json"
OUT_JSON = ROOT / "results" / "cellgemma_phase0" / "plateau_decomposition.json"

BUDGETS = (128, 256, 512, 1024, 2048)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 2 or a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    r, _ = pearsonr(a64, b64)
    return 0.0 if not np.isfinite(r) else float(r)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 3 or np.all(a64 == a64[0]) or np.all(b64 == b64[0]):
        return 0.0
    r, _ = spearmanr(a64, b64)
    return 0.0 if not np.isfinite(r) else float(r)


def reconstruct_with_len_override(
    up: Sequence[str],
    down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoderNumpy,
    *,
    override_len_up: float | None = None,
    override_len_down: float | None = None,
    up_ranks: Sequence[int] | None = None,
    down_ranks: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ExpressionDecoderNumpy with optional `len_up`/`len_down` feature overrides
    and optional explicit rank indices (for standalone tail-gene decoding).
    Returns (pred_expr, pred_delta, pred_resid).
    """
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up_valid = [g.upper() for g in up if g.upper() in gene_to_idx]
    down_valid = [g.upper() for g in down if g.upper() in gene_to_idx]
    lu_feat = float(len(up_valid)) if override_len_up is None else float(override_len_up)
    ld_feat = float(len(down_valid)) if override_len_down is None else float(override_len_down)

    u_r = list(range(len(up_valid))) if up_ranks is None else list(up_ranks)
    d_r = list(range(len(down_valid))) if down_ranks is None else list(down_ranks)
    assert len(u_r) == len(up_valid) and len(d_r) == len(down_valid)

    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up_valid or down_valid:
        task_oh = [0.0] * 7 + [1.0]
        feats = []
        ctrl_vals = []
        idxs = []
        for is_up, g_list, r_list in ((1.0, up_valid, u_r), (0.0, down_valid, d_r)):
            for rank, g in zip(r_list, g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), lu_feat, ld_feat] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        deltas = decoder.forward(
            np.asarray(feats, dtype=np.float32),
            np.asarray(ctrl_vals, dtype=np.float32),
        )
        residual_vec[idxs] = deltas

    pred_expr = np.asarray(baseline, dtype=np.float32) + residual_vec
    pred_delta = pred_expr - np.asarray(ctrl_expr, dtype=np.float32)
    return pred_expr, pred_delta, residual_vec


def eval_decoded_vec(
    pred_delta: np.ndarray,
    pred_resid: np.ndarray,
    true_delta: np.ndarray,
    true_resid: np.ndarray,
    mean_delta_global: np.ndarray,
    measured_mask: np.ndarray,
) -> dict[str, float]:
    r_pred = safe_pearson(pred_delta[measured_mask], true_delta[measured_mask])
    r_pred_full = safe_pearson(pred_delta, true_delta)
    r_res = safe_pearson(pred_resid[measured_mask], true_resid[measured_mask])
    r_base = safe_pearson(mean_delta_global[measured_mask], true_delta[measured_mask])
    return {
        "r_pred_measured": round(r_pred, 6),
        "r_pred_full": round(r_pred_full, 6),
        "r_res_measured": round(r_res, 6),
        "r_mean_shift_measured": round(r_base, 6),
        "delta_over_mean_shift": round(r_pred - r_base, 6),
        "pred_resid_l2": round(float(np.linalg.norm(pred_resid)), 6),
    }


def evaluate_tail_standalone(
    tail_up: Sequence[str],
    tail_down: Sequence[str],
    tail_up_ranks: Sequence[int],
    tail_down_ranks: Sequence[int],
    genes: Sequence[str],
    gene_to_idx: dict[str, int],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    mean_delta_global: np.ndarray,
    true_delta: np.ndarray,
    true_resid: np.ndarray,
    measured_mask: np.ndarray,
    decoder: ExpressionDecoderNumpy,
    len_up_2048: float,
    len_down_2048: float,
    bn0_lu: float,
    bn0_ld: float,
) -> dict[str, Any]:
    """Evaluate standalone decoder-free and decoded quality of tail genes only."""
    meas_idxs = np.where(measured_mask)[0]
    y = true_resid.astype(np.float64)

    # Deduplicated measured tail predictions preserving rank order
    u_meas = [g for g in dedup_preserve_order(tail_up) if g in gene_to_idx and measured_mask[gene_to_idx[g]]]
    d_meas = [g for g in dedup_preserve_order(tail_down) if g in gene_to_idx and measured_mask[gene_to_idx[g]]]
    comb = interleave_signed_ranks(u_meas, d_meas)

    # Top-200 and Top-500 ground-truth residual DEG sets on measured genes
    abs_ord = np.argsort(np.abs(y[meas_idxs]))[::-1]
    top200_signs = {int(meas_idxs[i]): (1 if y[meas_idxs[i]] > 0 else -1) for i in abs_ord[:200]}
    top500_signs = {int(meas_idxs[i]): (1 if y[meas_idxs[i]] > 0 else -1) for i in abs_ord[:500]}

    sign_correct = sum(1 for g, s in comb if y[gene_to_idx[g]] * s > 0.0)
    hits_top200 = sum(1 for g, s in comb if gene_to_idx[g] in top200_signs and top200_signs[gene_to_idx[g]] == s)
    hits_top500 = sum(1 for g, s in comb if gene_to_idx[g] in top500_signs and top500_signs[gene_to_idx[g]] == s)

    # Pred-only signed reciprocal-rank Spearman on tail genes
    rr_scores = np.zeros(len(genes), dtype=np.float64)
    for r_i, g in enumerate(u_meas):
        rr_scores[gene_to_idx[g]] += 1.0 / float(r_i + 1)
    for r_i, g in enumerate(d_meas):
        rr_scores[gene_to_idx[g]] -= 1.0 / float(r_i + 1)
    pred_idxs = np.array([gene_to_idx[g] for g, _ in comb], dtype=np.int64)
    sp_pred_only = safe_spearman(rr_scores[pred_idxs], y[pred_idxs]) if len(pred_idxs) >= 3 else 0.0
    sp_all = safe_spearman(rr_scores[meas_idxs], y[meas_idxs])

    # Decoded standalone (passing ONLY tail genes at their original ranks!)
    _, pd_2048, pr_2048 = reconstruct_with_len_override(
        tail_up,
        tail_down,
        genes,
        ctrl_expr,
        baseline,
        decoder,
        override_len_up=len_up_2048,
        override_len_down=len_down_2048,
        up_ranks=tail_up_ranks,
        down_ranks=tail_down_ranks,
    )
    _, pd_bn0, pr_bn0 = reconstruct_with_len_override(
        tail_up,
        tail_down,
        genes,
        ctrl_expr,
        baseline,
        decoder,
        override_len_up=bn0_lu,
        override_len_down=bn0_ld,
        up_ranks=tail_up_ranks,
        down_ranks=tail_down_ranks,
    )

    return {
        "n_tail_up_raw": len(tail_up),
        "n_tail_down_raw": len(tail_down),
        "n_tail_unique_measured": len(comb),
        "tail_sign_accuracy": round(float(sign_correct / len(comb)), 6) if comb else 0.0,
        "tail_precision_in_true_top200": round(float(hits_top200 / len(comb)), 6) if comb else 0.0,
        "tail_precision_in_true_top500": round(float(hits_top500 / len(comb)), 6) if comb else 0.0,
        "tail_hits_in_true_top200": int(hits_top200),
        "tail_hits_in_true_top500": int(hits_top500),
        "tail_spearman_pred_only": round(sp_pred_only, 6),
        "tail_spearman_all_measured": round(sp_all, 6),
        "decoded_tail_only_len2048": eval_decoded_vec(
            pd_2048, pr_2048, true_delta, true_resid, mean_delta_global, measured_mask
        ),
        "decoded_tail_only_bn0_mean": eval_decoded_vec(
            pd_bn0, pr_bn0, true_delta, true_resid, mean_delta_global, measured_mask
        ),
    }


def main() -> None:
    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))

    # Load ground-truth datasets and pure-NumPy decoders
    datasets: dict[str, dict[str, Any]] = {}
    for ds_name in ("k562", "tahoe"):
        npz = np.load(VAL_DIR / f"{ds_name}_triplets.npz")
        dec, _md, _cfg = load_decoder_numpy(ds_name)
        genes = [str(g).upper() for g in npz["genes"]]
        g2i = {g: i for i, g in enumerate(genes)}
        meas = (
            npz["measured_gene_mask"].astype(bool)
            if "measured_gene_mask" in npz
            else np.ones(len(genes), dtype=bool)
        )
        pnames = [str(x) for x in npz["perturbation_names"]]
        datasets[ds_name] = {
            "genes": genes,
            "gene_to_idx": g2i,
            "measured_mask": meas,
            "ctrl": npz["control_pseudobulk"].astype(np.float32),
            "base": npz["mean_shift_baseline"].astype(np.float32),
            "md": npz["mean_delta_global"].astype(np.float32),
            "true_delta_by_name": {pnames[i]: npz["true_delta"][i].astype(np.float32) for i in range(len(pnames))},
            "decoder": dec,
            "bn0_mean_len_up": float(dec.bn_mean[2]),
            "bn0_mean_len_down": float(dec.bn_mean[3]),
        }

    per_case_out: list[dict[str, Any]] = []
    by_ds: dict[str, list[dict[str, Any]]] = {"k562": [], "tahoe": []}

    for case_rec in sweep["per_case"]:
        case_id = case_rec["case_id"]
        ds_name = case_rec["dataset"]
        label = case_rec["label"]
        ds = datasets[ds_name]
        dec: ExpressionDecoderNumpy = ds["decoder"]
        bn0_lu = ds["bn0_mean_len_up"]
        bn0_ld = ds["bn0_mean_len_down"]

        raw_cache = json.loads((PLATEAU_DIR / f"plateau__{case_id}.json").read_text(encoding="utf-8"))
        full_up, full_dn = parse_genes(raw_cache["raw_full_text"], ds["gene_to_idx"])
        true_delta = ds["true_delta_by_name"][label]
        true_resid = (true_delta.astype(np.float64) - ds["md"].astype(np.float64)).astype(np.float32)

        # Verify exact slicing parity with token_plateau_sweep.json at every budget
        len_up_2048 = int(case_rec["prefixes"]["2048"]["len_up"])
        len_dn_2048 = int(case_rec["prefixes"]["2048"]["len_down"])

        budget_results: dict[str, Any] = {}
        max_parity_err = 0.0
        for b in BUDGETS:
            b_str = str(b)
            p_info = case_rec["prefixes"][b_str]
            lu_b = int(p_info["len_up"])
            ld_b = int(p_info["len_down"])
            up_b = full_up[:lu_b]
            dn_b = full_dn[:ld_b]

            # 1. Standard decoder (actual len_up_b, len_down_b)
            _, pd_act, pr_act = reconstruct_with_len_override(
                up_b, dn_b, ds["genes"], ds["ctrl"], ds["base"], dec
            )
            m_act = eval_decoded_vec(pd_act, pr_act, true_delta, true_resid, ds["md"], ds["measured_mask"])
            parity_err = abs(m_act["r_pred_measured"] - float(p_info["pearson_delta_measured"]))
            max_parity_err = max(max_parity_err, parity_err)

            # 2. Override len_up/len_down -> 2048-tok lengths
            _, pd_o2048, pr_o2048 = reconstruct_with_len_override(
                up_b,
                dn_b,
                ds["genes"],
                ds["ctrl"],
                ds["base"],
                dec,
                override_len_up=float(len_up_2048),
                override_len_down=float(len_dn_2048),
            )
            m_o2048 = eval_decoded_vec(pd_o2048, pr_o2048, true_delta, true_resid, ds["md"], ds["measured_mask"])

            # 3. Override len_up/len_down -> exact bn0 training mean (length-invariant fix!)
            _, pd_bn0, pr_bn0 = reconstruct_with_len_override(
                up_b,
                dn_b,
                ds["genes"],
                ds["ctrl"],
                ds["base"],
                dec,
                override_len_up=bn0_lu,
                override_len_down=bn0_ld,
            )
            m_bn0 = eval_decoded_vec(pd_bn0, pr_bn0, true_delta, true_resid, ds["md"], ds["measured_mask"])

            budget_results[b_str] = {
                "len_up": lu_b,
                "len_down": ld_b,
                "parity_abs_err_vs_sweep": round(parity_err, 6),
                "actual_len": m_act,
                "override_2048_len": m_o2048,
                "override_bn0_mean": m_bn0,
            }

        # Exact additive decomposition of 256 -> 2048 gain:
        #   total_gain = [M(256, len_2048) - M(256, len_256)] + [M(2048, len_2048) - M(256, len_2048)]
        b256 = budget_results["256"]
        b2048 = budget_results["2048"]

        def _decomp(metric: str) -> dict[str, float]:
            v256_act = float(b256["actual_len"][metric])
            v256_o2048 = float(b256["override_2048_len"][metric])
            v256_bn0 = float(b256["override_bn0_mean"][metric])
            v2048_act = float(b2048["actual_len"][metric])
            v2048_bn0 = float(b2048["override_bn0_mean"][metric])
            total_gain = v2048_act - v256_act
            bn0_amp_gain = v256_o2048 - v256_act
            tail_gene_gain = v2048_act - v256_o2048
            bn0_mean_gain_over_256 = v256_bn0 - v256_act
            tail_gain_at_bn0_mean = v2048_bn0 - v256_bn0
            return {
                "val_256_actual": round(v256_act, 6),
                "val_256_override_2048_len": round(v256_o2048, 6),
                "val_256_override_bn0_mean": round(v256_bn0, 6),
                "val_2048_actual": round(v2048_act, 6),
                "val_2048_override_bn0_mean": round(v2048_bn0, 6),
                "total_gain_256_to_2048": round(total_gain, 6),
                "bn0_amplitude_gain": round(bn0_amp_gain, 6),
                "genuine_tail_gene_gain": round(tail_gene_gain, 6),
                "bn0_amplitude_frac_of_total": round(bn0_amp_gain / total_gain, 4) if abs(total_gain) > 1e-6 else None,
                "tail_gene_frac_of_total": round(tail_gene_gain / total_gain, 4) if abs(total_gain) > 1e-6 else None,
                "bn0_mean_fix_gain_at_256": round(bn0_mean_gain_over_256, 6),
                "bn0_mean_fix_recovery_frac_of_2048": round(bn0_mean_gain_over_256 / total_gain, 4)
                if abs(total_gain) > 1e-6
                else None,
                "tail_gain_under_fixed_bn0_mean": round(tail_gain_at_bn0_mean, 6),
            }

        # (b) Standalone tail genes: tokens 257..2048 (strictly disjoint from 256-tok prefix)
        lu_256 = int(b256["len_up"])
        ld_256 = int(b256["len_down"])
        prefix_genes = set(full_up[:lu_256]) | set(full_dn[:ld_256])

        tail_up_257 = [g for g in full_up[lu_256:len_up_2048] if g not in prefix_genes]
        tail_up_257_ranks = [r for r, g in enumerate(full_up[:len_up_2048]) if r >= lu_256 and g not in prefix_genes]
        tail_dn_257 = [g for g in full_dn[ld_256:len_dn_2048] if g not in prefix_genes]
        tail_dn_257_ranks = [r for r, g in enumerate(full_dn[:len_dn_2048]) if r >= ld_256 and g not in prefix_genes]

        tail_257_stats = evaluate_tail_standalone(
            tail_up_257,
            tail_dn_257,
            tail_up_257_ranks,
            tail_dn_257_ranks,
            ds["genes"],
            ds["gene_to_idx"],
            ds["ctrl"],
            ds["base"],
            ds["md"],
            true_delta,
            true_resid,
            ds["measured_mask"],
            dec,
            float(len_up_2048),
            float(len_dn_2048),
            bn0_lu,
            bn0_ld,
        )

        # Also evaluate interleaved ranks 101..500 (i.e. up ranks 50..249 and down ranks 50..249, disjoint from top-50)
        top100_genes = set(full_up[:50]) | set(full_dn[:50])
        tail_up_101 = [g for r, g in enumerate(full_up[: min(250, len_up_2048)]) if r >= 50 and g not in top100_genes]
        tail_up_101_r = [r for r, g in enumerate(full_up[: min(250, len_up_2048)]) if r >= 50 and g not in top100_genes]
        tail_dn_101 = [g for r, g in enumerate(full_dn[: min(250, len_dn_2048)]) if r >= 50 and g not in top100_genes]
        tail_dn_101_r = [r for r, g in enumerate(full_dn[: min(250, len_dn_2048)]) if r >= 50 and g not in top100_genes]
        tail_101_500_stats = evaluate_tail_standalone(
            tail_up_101,
            tail_dn_101,
            tail_up_101_r,
            tail_dn_101_r,
            ds["genes"],
            ds["gene_to_idx"],
            ds["ctrl"],
            ds["base"],
            ds["md"],
            true_delta,
            true_resid,
            ds["measured_mask"],
            dec,
            float(len_up_2048),
            float(len_dn_2048),
            bn0_lu,
            bn0_ld,
        )

        case_summary = {
            "case_id": case_id,
            "dataset": ds_name,
            "label": label,
            "max_parity_err_vs_sweep": round(max_parity_err, 6),
            "bn0_training_mean_len": {"len_up": round(bn0_lu, 2), "len_down": round(bn0_ld, 2)},
            "budgets": budget_results,
            "decomposition_256_to_2048": {
                "r_pred_measured": _decomp("r_pred_measured"),
                "r_res_measured": _decomp("r_res_measured"),
            },
            "tail_257_to_2048_standalone": tail_257_stats,
            "tail_ranks_101_to_500_standalone": tail_101_500_stats,
        }
        per_case_out.append(case_summary)
        by_ds[ds_name].append(case_summary)

    # Aggregate means per dataset
    agg_out: dict[str, Any] = {}
    for ds_name, items in by_ds.items():
        agg_budgets: dict[str, Any] = {}
        for b in BUDGETS:
            b_str = str(b)
            agg_budgets[b_str] = {}
            for mode in ("actual_len", "override_2048_len", "override_bn0_mean"):
                agg_budgets[b_str][mode] = {
                    "r_pred_measured": round(float(np.mean([it["budgets"][b_str][mode]["r_pred_measured"] for it in items])), 6),
                    "r_res_measured": round(float(np.mean([it["budgets"][b_str][mode]["r_res_measured"] for it in items])), 6),
                    "delta_over_mean_shift": round(float(np.mean([it["budgets"][b_str][mode]["delta_over_mean_shift"] for it in items])), 6),
                    "pred_resid_l2": round(float(np.mean([it["budgets"][b_str][mode]["pred_resid_l2"] for it in items])), 6),
                }

        def _agg_decomp(metric: str) -> dict[str, float]:
            v256_act = float(np.mean([it["decomposition_256_to_2048"][metric]["val_256_actual"] for it in items]))
            v256_o2048 = float(np.mean([it["decomposition_256_to_2048"][metric]["val_256_override_2048_len"] for it in items]))
            v256_bn0 = float(np.mean([it["decomposition_256_to_2048"][metric]["val_256_override_bn0_mean"] for it in items]))
            v2048_act = float(np.mean([it["decomposition_256_to_2048"][metric]["val_2048_actual"] for it in items]))
            v2048_bn0 = float(np.mean([it["decomposition_256_to_2048"][metric]["val_2048_override_bn0_mean"] for it in items]))
            tot = v2048_act - v256_act
            bn0_g = v256_o2048 - v256_act
            tail_g = v2048_act - v256_o2048
            bn0_m_g = v256_bn0 - v256_act
            return {
                "mean_256_actual": round(v256_act, 6),
                "mean_256_override_2048_len": round(v256_o2048, 6),
                "mean_256_override_bn0_mean": round(v256_bn0, 6),
                "mean_2048_actual": round(v2048_act, 6),
                "mean_2048_override_bn0_mean": round(v2048_bn0, 6),
                "total_gain_256_to_2048": round(tot, 6),
                "bn0_amplitude_gain": round(bn0_g, 6),
                "genuine_tail_gene_gain": round(tail_g, 6),
                "bn0_amplitude_pct_of_total": round(100.0 * bn0_g / tot, 2) if abs(tot) > 1e-6 else None,
                "tail_gene_pct_of_total": round(100.0 * tail_g / tot, 2) if abs(tot) > 1e-6 else None,
                "bn0_mean_fix_gain_at_256": round(bn0_m_g, 6),
                "bn0_mean_fix_pct_of_2048_gain": round(100.0 * bn0_m_g / tot, 2) if abs(tot) > 1e-6 else None,
            }

        agg_tail_257 = {
            "mean_n_tail_unique_measured": round(float(np.mean([it["tail_257_to_2048_standalone"]["n_tail_unique_measured"] for it in items])), 2),
            "mean_tail_sign_accuracy": round(float(np.mean([it["tail_257_to_2048_standalone"]["tail_sign_accuracy"] for it in items])), 4),
            "mean_tail_precision_in_true_top200": round(float(np.mean([it["tail_257_to_2048_standalone"]["tail_precision_in_true_top200"] for it in items])), 4),
            "mean_tail_spearman_pred_only": round(float(np.mean([it["tail_257_to_2048_standalone"]["tail_spearman_pred_only"] for it in items])), 4),
            "mean_decoded_tail_only_r_res_len2048": round(float(np.mean([it["tail_257_to_2048_standalone"]["decoded_tail_only_len2048"]["r_res_measured"] for it in items])), 4),
            "mean_decoded_tail_only_r_res_bn0_mean": round(float(np.mean([it["tail_257_to_2048_standalone"]["decoded_tail_only_bn0_mean"]["r_res_measured"] for it in items])), 4),
        }
        agg_tail_101 = {
            "mean_n_tail_unique_measured": round(float(np.mean([it["tail_ranks_101_to_500_standalone"]["n_tail_unique_measured"] for it in items])), 2),
            "mean_tail_sign_accuracy": round(float(np.mean([it["tail_ranks_101_to_500_standalone"]["tail_sign_accuracy"] for it in items])), 4),
            "mean_tail_spearman_pred_only": round(float(np.mean([it["tail_ranks_101_to_500_standalone"]["tail_spearman_pred_only"] for it in items])), 4),
            "mean_decoded_tail_only_r_res_len2048": round(float(np.mean([it["tail_ranks_101_to_500_standalone"]["decoded_tail_only_len2048"]["r_res_measured"] for it in items])), 4),
        }

        agg_out[ds_name] = {
            "n_cases": len(items),
            "labels": [it["label"] for it in items],
            "bn0_training_mean_len": items[0]["bn0_training_mean_len"],
            "budgets": agg_budgets,
            "decomposition_256_to_2048": {
                "r_pred_measured": _agg_decomp("r_pred_measured"),
                "r_res_measured": _agg_decomp("r_res_measured"),
            },
            "tail_257_to_2048_standalone": agg_tail_257,
            "tail_ranks_101_to_500_standalone": agg_tail_101,
        }

    payload = {
        "source_sweep_json": str(SWEEP_JSON),
        "aggregate_by_dataset": agg_out,
        "per_case": per_case_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")

    for ds_name, info in agg_out.items():
        print(f"\n=== {ds_name.upper()} ({info['labels']}) ===")
        for m in ("r_pred_measured", "r_res_measured"):
            d = info["decomposition_256_to_2048"][m]
            print(
                f"  {m:16s}: 256_act={d['mean_256_actual']:+.4f} -> 256_len2048={d['mean_256_override_2048_len']:+.4f} "
                f"-> 256_bn0mean={d['mean_256_override_bn0_mean']:+.4f} | 2048_act={d['mean_2048_actual']:+.4f} "
                f"(2048_bn0mean={d['mean_2048_override_bn0_mean']:+.4f})"
            )
            print(
                f"    Total gain={d['total_gain_256_to_2048']:+.4f} = bn0_amp({d['bn0_amplitude_gain']:+.4f}, {d['bn0_amplitude_pct_of_total']}%) "
                f"+ tail_genes({d['genuine_tail_gene_gain']:+.4f}, {d['tail_gene_pct_of_total']}%) | "
                f"bn0_mean_fix@256 recovers {d['bn0_mean_fix_pct_of_2048_gain']}%"
            )
        t257 = info["tail_257_to_2048_standalone"]
        t101 = info["tail_ranks_101_to_500_standalone"]
        print(
            f"  Tail (tok 257..2048, n={t257['mean_n_tail_unique_measured']:.0f} uniq): "
            f"sign_acc={100*t257['mean_tail_sign_accuracy']:.1f}%, pred_only_spearman={t257['mean_tail_spearman_pred_only']:+.4f}, "
            f"standalone_r_res(len2048)={t257['mean_decoded_tail_only_r_res_len2048']:+.4f}, "
            f"standalone_r_res(bn0)={t257['mean_decoded_tail_only_r_res_bn0_mean']:+.4f}"
        )
        print(
            f"  Tail (ranks 101..500, n={t101['mean_n_tail_unique_measured']:.0f} uniq): "
            f"sign_acc={100*t101['mean_tail_sign_accuracy']:.1f}%, pred_only_spearman={t101['mean_tail_spearman_pred_only']:+.4f}, "
            f"standalone_r_res(len2048)={t101['mean_decoded_tail_only_r_res_len2048']:+.4f}"
        )


if __name__ == "__main__":
    main()

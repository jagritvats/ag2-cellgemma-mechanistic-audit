"""Reusable CellGemma Phase 0 & Phase 1 evaluation metrics with bn0 short-list confound guard.

Pure NumPy/SciPy/Pandas implementation (no GPU required) used across all audit arms
(C0-C3, D0-D3, M1, S1, Q1):
  1. Token & length diagnostics (including STRING-copy rate split by true DEGs vs FPs)
  2. Decoder-free raw-token ranking metrics (immune to ExpressionDecoder bn0 collapse)
  3. Decoded continuous metrics (via ExpressionDecoderNumpy) + E1 baseline-decile error
  4. Length-matched C0/D0 truncation control decomposing:
       total_drop = bn0_length_artifact + true_llm_shortcut_drop
  5. Multi-seed consensus (S1: pairwise Jaccard@50, Borda consensus, mean decoded delta)
     & quantization parity (Q1: bf16 vs nf4 token/rank/decoded/length agreement)
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

from cellgemma_audit.decoder_static_audit import ExpressionDecoderNumpy, reconstruct_numpy
from cellgemma_audit.prompt_builder import compute_string_copy_rate, parse_genes


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 2 or a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    r, _ = pearsonr(a64, b64)
    return 0.0 if not np.isfinite(r) else float(r)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.size < 3 or np.all(a64 == a64[0]) or np.all(b64 == b64[0]):
        return 0.0
    r, _ = spearmanr(a64, b64)
    return 0.0 if not np.isfinite(r) else float(r)


def dedup_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        xu = x.upper()
        if xu not in seen:
            seen.add(xu)
            out.append(xu)
    return out


def interleave_signed_ranks(
    up: Sequence[str],
    down: Sequence[str],
) -> list[tuple[str, int]]:
    """Rank-interleave deduplicated up (+1) and down (-1) gene lists: (u0, d0, u1, d1, ...).

    Guarantees balanced top-K coverage of both directions regardless of whether the LLM
    emitted all `+` tokens before `-` tokens or interleaved them in the raw text stream.
    If the same gene appears in both `up` and `down`, the higher-ranked (earlier) occurrence
    is kept; ties favor `up`.
    """
    u_clean = dedup_preserve_order(up)
    d_clean = dedup_preserve_order(down)
    out: list[tuple[str, int]] = []
    seen_genes: set[str] = set()
    max_len = max(len(u_clean), len(d_clean))
    for i in range(max_len):
        if i < len(u_clean):
            g = u_clean[i]
            if g not in seen_genes:
                seen_genes.add(g)
                out.append((g, 1))
        if i < len(d_clean):
            g = d_clean[i]
            if g not in seen_genes:
                seen_genes.add(g)
                out.append((g, -1))
    return out


def _as_signed_strings(signed_pairs: Sequence[tuple[str, int]]) -> list[str]:
    return [f"+{g}" if s > 0 else f"-{g}" for g, s in signed_pairs]


# ---------------------------------------------------------------------------
# 1. Token & Length Diagnostics (+ STRING-copy split by true DEGs vs FPs)
# ---------------------------------------------------------------------------


def compute_token_diagnostics(
    raw_text: str,
    gene_to_idx: Mapping[str, int],
    *,
    kg_partners: Iterable[str] | None = None,
    target_gene: str | None = None,
    true_resid: np.ndarray | None = None,
    measured_mask: np.ndarray | None = None,
    deg_top_k: int = 100,
) -> dict[str, Any]:
    """Compute token, length, vocabulary validity, duplication, and STRING-copy diagnostics."""
    raw_tokens = raw_text.split()
    n_raw = len(raw_tokens)
    up_raw, down_raw = parse_genes(raw_text, gene_to_idx)
    len_up = len(up_raw)
    len_down = len(down_raw)
    n_valid = len_up + len_down

    signed_valid = [f"+{g}" for g in up_raw] + [f"-{g}" for g in down_raw]
    n_unique_signed = len(set(signed_valid))
    valid_vocab_frac = float(n_valid / n_raw) if n_raw > 0 else 0.0
    duplicate_token_frac = float(1.0 - n_unique_signed / n_valid) if n_valid > 0 else 0.0
    sign_conflict_count = len(set(up_raw) & set(down_raw))

    diag: dict[str, Any] = {
        "len_up": int(len_up),
        "len_down": int(len_down),
        "n_raw_tokens": int(n_raw),
        "n_valid_vocab_tokens": int(n_valid),
        "n_unique_signed_tokens": int(n_unique_signed),
        "valid_vocab_frac": round(valid_vocab_frac, 6),
        "duplicate_token_frac": round(duplicate_token_frac, 6),
        "sign_conflict_count": int(sign_conflict_count),
    }

    if kg_partners is not None:
        partner_set = {p.upper() for p in kg_partners}
        target_up = target_gene.upper() if target_gene is not None else None
        if target_up is not None:
            partner_set.discard(target_up)

        pred_combined = interleave_signed_ranks(up_raw, down_raw)
        all_pred_genes = [g for g, _ in pred_combined]
        overall = compute_string_copy_rate(all_pred_genes, partner_set, target_gene=target_up)

        copy_stats: dict[str, Any] = dict(overall)

        # Split STRING-copy rate by true residual DEGs vs false positives
        if true_resid is not None:
            y = np.asarray(true_resid, dtype=np.float64)
            n_g = len(y)
            mask = (
                np.ones(n_g, dtype=bool)
                if measured_mask is None
                else np.asarray(measured_mask, dtype=bool)
            )
            meas_idxs = np.where(mask)[0]
            k_eff = min(deg_top_k, len(meas_idxs))
            top_local = np.argsort(np.abs(y[meas_idxs]))[::-1][:k_eff]
            true_deg_signs = {
                int(meas_idxs[i]): (1 if y[meas_idxs[i]] > 0 else -1)
                for i in top_local
                if abs(y[meas_idxs[i]]) > 0.0
            }

            true_deg_preds: list[str] = []
            false_pos_preds: list[str] = []
            for g, s in pred_combined:
                if target_up is not None and g == target_up:
                    continue
                idx = gene_to_idx[g]
                if not mask[idx]:
                    continue
                if idx in true_deg_signs and true_deg_signs[idx] == s:
                    true_deg_preds.append(g)
                else:
                    false_pos_preds.append(g)

            td_set = set(true_deg_preds)
            fp_set = set(false_pos_preds)
            td_copied = len(td_set & partner_set)
            fp_copied = len(fp_set & partner_set)
            copy_stats.update(
                {
                    "deg_top_k": int(deg_top_k),
                    "n_pred_true_degs": len(td_set),
                    "n_copied_among_true_degs": td_copied,
                    "copy_rate_among_true_degs": float(td_copied / len(td_set))
                    if len(td_set) > 0
                    else 0.0,
                    "n_pred_false_positives": len(fp_set),
                    "n_copied_among_false_positives": fp_copied,
                    "copy_rate_among_false_positives": float(fp_copied / len(fp_set))
                    if len(fp_set) > 0
                    else 0.0,
                }
            )
        diag["string_copy_stats"] = copy_stats
    else:
        diag["string_copy_stats"] = None

    return diag


# ---------------------------------------------------------------------------
# 2. Decoder-Free Raw-Token Ranking Metrics (immune to bn0 short-list collapse)
# ---------------------------------------------------------------------------


def _compute_ndcg_at_k(gains: Sequence[float], ideal_gains: Sequence[float], k: int) -> float:
    if k <= 0 or len(ideal_gains) == 0:
        return 0.0
    id_arr = np.asarray(ideal_gains[:k], dtype=np.float64)
    id_arr = np.maximum(0.0, id_arr)
    discounts_id = np.log2(np.arange(2, len(id_arr) + 2, dtype=np.float64))
    idcg = float(np.sum(id_arr / discounts_id))
    if idcg <= 1e-12:
        return 0.0
    g_arr = np.asarray(gains[:k], dtype=np.float64)
    if len(g_arr) == 0:
        return 0.0
    discounts_g = np.log2(np.arange(2, len(g_arr) + 2, dtype=np.float64))
    dcg = float(np.sum(np.maximum(0.0, g_arr) / discounts_g))
    return float(dcg / idcg)


def compute_decoder_free_metrics(
    up: Sequence[str],
    down: Sequence[str],
    gene_to_idx: Mapping[str, int],
    target_vec: np.ndarray,
    measured_mask: np.ndarray | None = None,
    *,
    k_prec: int = 50,
    k_ndcg: int = 100,
    k_ndcg_dir: int = 50,
) -> dict[str, float | int]:
    """Compute decoder-free raw-token ranking metrics against `target_vec` (e.g. true_resid or true_delta)."""
    y = np.asarray(target_vec, dtype=np.float64)
    n_genes = len(y)
    mask = (
        np.ones(n_genes, dtype=bool)
        if measured_mask is None
        else np.asarray(measured_mask, dtype=bool)
    )
    meas_idxs = np.where(mask)[0]
    y_meas = y[meas_idxs]

    # Filter predicted up/down lists to valid, measured, deduplicated genes preserving rank order
    up_meas = [
        g for g in dedup_preserve_order(up) if g in gene_to_idx and mask[gene_to_idx[g]]
    ]
    down_meas = [
        g for g in dedup_preserve_order(down) if g in gene_to_idx and mask[gene_to_idx[g]]
    ]
    combined = interleave_signed_ranks(up_meas, down_meas)

    # Ground-truth top-k_prec sets on measured genes
    k_eff = min(k_prec, len(meas_idxs))
    abs_order = np.argsort(np.abs(y_meas))[::-1][:k_eff]
    true_top_abs_sign = {
        int(meas_idxs[i]): (1 if y_meas[i] > 0 else -1)
        for i in abs_order
        if abs(y_meas[i]) > 0.0
    }
    true_top_abs_genes = set(true_top_abs_sign.keys())

    pos_local = np.where(y_meas > 0.0)[0]
    pos_order = pos_local[np.argsort(y_meas[pos_local])[::-1][:k_prec]]
    true_top_up = {int(meas_idxs[i]) for i in pos_order}

    neg_local = np.where(y_meas < 0.0)[0]
    neg_order = neg_local[np.argsort(y_meas[neg_local])[:k_prec]]
    true_top_down = {int(meas_idxs[i]) for i in neg_order}

    # Precision@50 (combined signed, unsigned, up-only, down-only)
    top_pred_comb = combined[:k_prec]
    hits_signed_50 = sum(
        1
        for g, s in top_pred_comb
        if gene_to_idx[g] in true_top_abs_sign and true_top_abs_sign[gene_to_idx[g]] == s
    )
    hits_unsigned_50 = sum(
        1 for g, _s in top_pred_comb if gene_to_idx[g] in true_top_abs_genes
    )
    hits_up_50 = sum(1 for g in up_meas[:k_prec] if gene_to_idx[g] in true_top_up)
    hits_down_50 = sum(1 for g in down_meas[:k_prec] if gene_to_idx[g] in true_top_down)

    denom_comb = max(1, len(true_top_abs_sign))
    denom_up = max(1, len(true_top_up))
    denom_down = max(1, len(true_top_down))

    precision_at_50 = float(hits_signed_50 / k_prec)
    precision_at_50_unsigned = float(hits_unsigned_50 / k_prec)
    precision_at_50_up = float(hits_up_50 / k_prec)
    precision_at_50_down = float(hits_down_50 / k_prec)

    # Recall@50: full predicted list vs top-50 predicted list
    hits_signed_full = sum(
        1
        for g, s in combined
        if gene_to_idx[g] in true_top_abs_sign and true_top_abs_sign[gene_to_idx[g]] == s
    )
    recall_at_50 = float(hits_signed_full / denom_comb)
    recall_at_50_in_top50 = float(hits_signed_50 / denom_comb)
    recall_at_50_up = float(
        sum(1 for g in up_meas if gene_to_idx[g] in true_top_up) / denom_up
    )
    recall_at_50_down = float(
        sum(1 for g in down_meas if gene_to_idx[g] in true_top_down) / denom_down
    )

    # NDCG@100 (combined signed), NDCG_up@50, NDCG_down@50
    comb_gains = [
        float(abs(y[gene_to_idx[g]])) if (y[gene_to_idx[g]] * s > 0.0) else 0.0
        for g, s in combined[:k_ndcg]
    ]
    ideal_comb = np.sort(np.abs(y_meas))[::-1][:k_ndcg]
    ndcg_at_100 = _compute_ndcg_at_k(comb_gains, ideal_comb, k_ndcg)

    up_gains = [
        float(y[gene_to_idx[g]]) if y[gene_to_idx[g]] > 0.0 else 0.0
        for g in up_meas[:k_ndcg_dir]
    ]
    ideal_up = np.sort(y_meas[pos_local])[::-1][:k_ndcg_dir] if len(pos_local) > 0 else []
    ndcg_up_50 = _compute_ndcg_at_k(up_gains, ideal_up, k_ndcg_dir)

    down_gains = [
        float(-y[gene_to_idx[g]]) if y[gene_to_idx[g]] < 0.0 else 0.0
        for g in down_meas[:k_ndcg_dir]
    ]
    ideal_down = np.sort(-y_meas[neg_local])[::-1][:k_ndcg_dir] if len(neg_local) > 0 else []
    ndcg_down_50 = _compute_ndcg_at_k(down_gains, ideal_down, k_ndcg_dir)

    # Signed reciprocal-rank Spearman across all measured genes & restricted to predicted genes
    rr_scores = np.zeros(n_genes, dtype=np.float64)
    for rank, g in enumerate(up_meas):
        rr_scores[gene_to_idx[g]] += 1.0 / float(rank + 1)
    for rank, g in enumerate(down_meas):
        rr_scores[gene_to_idx[g]] -= 1.0 / float(rank + 1)

    spearman_all = _safe_spearman(rr_scores[meas_idxs], y_meas)
    pred_meas_idxs = np.array([gene_to_idx[g] for g, _ in combined], dtype=np.int64)
    spearman_pred_only = (
        _safe_spearman(rr_scores[pred_meas_idxs], y[pred_meas_idxs])
        if len(pred_meas_idxs) >= 3
        else 0.0
    )

    return {
        "n_up_measured_unique": len(up_meas),
        "n_down_measured_unique": len(down_meas),
        "hits_at_50_signed": int(hits_signed_50),
        "precision_at_50": round(precision_at_50, 6),
        "precision_at_50_unsigned": round(precision_at_50_unsigned, 6),
        "precision_at_50_up": round(precision_at_50_up, 6),
        "precision_at_50_down": round(precision_at_50_down, 6),
        "recall_at_50": round(recall_at_50, 6),
        "recall_at_50_in_top50": round(recall_at_50_in_top50, 6),
        "recall_at_50_up": round(recall_at_50_up, 6),
        "recall_at_50_down": round(recall_at_50_down, 6),
        "ndcg_at_100": round(ndcg_at_100, 6),
        "ndcg_up_50": round(ndcg_up_50, 6),
        "ndcg_down_50": round(ndcg_down_50, 6),
        "signed_rank_spearman": round(spearman_all, 6),
        "signed_rank_spearman_pred_only": round(spearman_pred_only, 6),
    }


# ---------------------------------------------------------------------------
# 3. Decoded Continuous Metrics (+ E1 Baseline-Decile Stratified Error)
# ---------------------------------------------------------------------------


def compute_baseline_decile_errors(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    ctrl_expr: np.ndarray,
    measured_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Stratify decoded prediction error and directional bias by baseline expression deciles."""
    p = np.asarray(pred_delta, dtype=np.float64)
    t = np.asarray(true_delta, dtype=np.float64)
    c = np.asarray(ctrl_expr, dtype=np.float64)
    mask = (
        np.ones(len(c), dtype=bool)
        if measured_mask is None
        else np.asarray(measured_mask, dtype=bool)
    )

    strata: list[tuple[str, np.ndarray]] = []
    silent = np.where(mask & (c <= 0.0))[0]
    if len(silent) > 0:
        strata.append(("S0_silent_ctrl0", silent))

    pos_idx = np.where(mask & (c > 0.0))[0]
    if len(pos_idx) > 0:
        pos_vals = c[pos_idx]
        edges = np.quantile(pos_vals, np.linspace(0.0, 1.0, 11))
        for d_i in range(10):
            lo, hi = edges[d_i], edges[d_i + 1]
            if d_i < 9:
                sel = pos_idx[(pos_vals >= lo) & (pos_vals < hi)]
            else:
                sel = pos_idx[(pos_vals >= lo) & (pos_vals <= hi)]
            if len(sel) > 0:
                strata.append((f"D{d_i+1:02d}", sel))

    rows: list[dict[str, Any]] = []
    for label, idxs in strata:
        p_s = p[idxs]
        t_s = t[idxs]
        err = p_s - t_s
        pos_true = t_s > 0.05
        neg_true = t_s < -0.05
        rows.append(
            {
                "stratum": label,
                "n_genes": int(len(idxs)),
                "ctrl_median": round(float(np.median(c[idxs])), 5),
                "pearson_delta": round(_safe_pearson(p_s, t_s), 6),
                "mae": round(float(np.mean(np.abs(err))), 6),
                "rmse": round(float(np.sqrt(np.mean(err**2))), 6),
                "mean_signed_bias": round(float(np.mean(err)), 6),
                "mean_bias_on_true_up_gt_0.05": round(float(np.mean(err[pos_true])), 6)
                if np.any(pos_true)
                else None,
                "mean_bias_on_true_down_lt_-0.05": round(float(np.mean(err[neg_true])), 6)
                if np.any(neg_true)
                else None,
            }
        )
    return rows


def compute_decoded_metrics(
    up: Sequence[str],
    down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    mean_delta_global: np.ndarray,
    true_delta: np.ndarray,
    decoder: ExpressionDecoderNumpy,
    measured_mask: np.ndarray | None = None,
    *,
    include_decile_errors: bool = True,
) -> dict[str, Any]:
    """Run pure-NumPy ExpressionDecoder reconstruction and compute continuous metrics."""
    pred_expr, pred_delta = reconstruct_numpy(up, down, genes, ctrl_expr, baseline, decoder)
    pred_delta64 = pred_delta.astype(np.float64)
    true_delta64 = np.asarray(true_delta, dtype=np.float64)
    md64 = np.asarray(mean_delta_global, dtype=np.float64)
    pred_resid = (pred_expr - np.asarray(baseline, dtype=np.float32)).astype(np.float64)
    true_resid = true_delta64 - md64

    mask = (
        np.ones(len(genes), dtype=bool)
        if measured_mask is None
        else np.asarray(measured_mask, dtype=bool)
    )

    p_delta = _safe_pearson(pred_delta64, true_delta64)
    p_delta_meas = _safe_pearson(pred_delta64[mask], true_delta64[mask])
    p_resid = _safe_pearson(pred_resid, true_resid)
    p_resid_meas = _safe_pearson(pred_resid[mask], true_resid[mask])
    base_p_delta = _safe_pearson(md64, true_delta64)
    base_p_delta_meas = _safe_pearson(md64[mask], true_delta64[mask])

    out: dict[str, Any] = {
        "pearson_delta": round(p_delta, 6),
        "pearson_delta_measured": round(p_delta_meas, 6),
        "pearson_resid": round(p_resid, 6),
        "pearson_resid_measured": round(p_resid_meas, 6),
        "baseline_pearson_delta": round(base_p_delta, 6),
        "baseline_pearson_delta_measured": round(base_p_delta_meas, 6),
        "delta_over_mean_shift": round(p_delta - base_p_delta, 6),
        "delta_over_mean_shift_measured": round(p_delta_meas - base_p_delta_meas, 6),
        "pred_delta_l2": round(float(np.linalg.norm(pred_delta64)), 6),
        "pred_resid_l2": round(float(np.linalg.norm(pred_resid)), 6),
        "true_delta_l2": round(float(np.linalg.norm(true_delta64)), 6),
        "true_resid_l2": round(float(np.linalg.norm(true_resid)), 6),
        "pred_delta_vec": pred_delta.astype(np.float32),
        "pred_resid_vec": pred_resid.astype(np.float32),
    }
    if include_decile_errors:
        out["baseline_decile_errors"] = compute_baseline_decile_errors(
            pred_delta64, true_delta64, ctrl_expr, measured_mask=mask
        )
    return out


def evaluate_prediction(
    raw_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    mean_delta_global: np.ndarray,
    true_delta: np.ndarray,
    decoder: ExpressionDecoderNumpy,
    *,
    measured_mask: np.ndarray | None = None,
    kg_partners: Iterable[str] | None = None,
    target_gene: str | None = None,
    include_decile_errors: bool = True,
    return_vectors: bool = False,
) -> dict[str, Any]:
    """Single-call comprehensive evaluation for any CellGemma generation across all arms."""
    genes_up = [g.upper() for g in genes]
    gene_to_idx = {g: i for i, g in enumerate(genes_up)}
    up, down = parse_genes(raw_text, gene_to_idx)
    true_delta64 = np.asarray(true_delta, dtype=np.float64)
    true_resid64 = true_delta64 - np.asarray(mean_delta_global, dtype=np.float64)

    tok_diag = compute_token_diagnostics(
        raw_text,
        gene_to_idx,
        kg_partners=kg_partners,
        target_gene=target_gene,
        true_resid=true_resid64,
        measured_mask=measured_mask,
    )
    df_resid = compute_decoder_free_metrics(
        up, down, gene_to_idx, true_resid64, measured_mask=measured_mask
    )
    df_delta = compute_decoder_free_metrics(
        up, down, gene_to_idx, true_delta64, measured_mask=measured_mask
    )
    decoded = compute_decoded_metrics(
        up,
        down,
        genes_up,
        ctrl_expr,
        baseline,
        mean_delta_global,
        true_delta64,
        decoder,
        measured_mask=measured_mask,
        include_decile_errors=include_decile_errors,
    )
    if not return_vectors:
        decoded.pop("pred_delta_vec", None)
        decoded.pop("pred_resid_vec", None)

    return {
        "token_diagnostics": tok_diag,
        "decoder_free_vs_true_resid": df_resid,
        "decoder_free_vs_true_delta": df_delta,
        "decoded": decoded,
        "parsed_up": up,
        "parsed_down": down,
    }


# ---------------------------------------------------------------------------
# 4. Length-Matched C0/D0 Truncation Control (bn0 Short-List Confound Guard)
# ---------------------------------------------------------------------------


def evaluate_length_matched_truncation(
    base_up: Sequence[str],
    base_down: Sequence[str],
    ablation_up: Sequence[str],
    ablation_down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    mean_delta_global: np.ndarray,
    true_delta: np.ndarray,
    decoder: ExpressionDecoderNumpy,
    *,
    measured_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decompose an ablation arm's decoded drop into bn0 list-length artifact vs true LLM drop.

    Truncates `base_up` to `base_up[:len(ablation_up)]` and `base_down` to
    `base_down[:len(ablation_down)]` (preserving exact rank order), passes the
    length-matched list into `ExpressionDecoderNumpy`, and computes:
      - total_drop            = metric(base) - metric(ablation)
      - bn0_length_artifact   = metric(base) - metric(base_truncated_to_ablation_len)
      - true_llm_shortcut_drop = metric(base_truncated_to_ablation_len) - metric(ablation)
    """
    target_len_up = len(ablation_up)
    target_len_down = len(ablation_down)
    trunc_up = list(base_up[:target_len_up])
    trunc_down = list(base_down[:target_len_down])

    m_base = compute_decoded_metrics(
        base_up,
        base_down,
        genes,
        ctrl_expr,
        baseline,
        mean_delta_global,
        true_delta,
        decoder,
        measured_mask=measured_mask,
        include_decile_errors=False,
    )
    m_trunc = compute_decoded_metrics(
        trunc_up,
        trunc_down,
        genes,
        ctrl_expr,
        baseline,
        mean_delta_global,
        true_delta,
        decoder,
        measured_mask=measured_mask,
        include_decile_errors=False,
    )
    m_ablat = compute_decoded_metrics(
        ablation_up,
        ablation_down,
        genes,
        ctrl_expr,
        baseline,
        mean_delta_global,
        true_delta,
        decoder,
        measured_mask=measured_mask,
        include_decile_errors=False,
    )

    def _decomp(metric_key: str) -> dict[str, float]:
        v_b = float(m_base[metric_key])
        v_t = float(m_trunc[metric_key])
        v_a = float(m_ablat[metric_key])
        total = v_b - v_a
        bn0_art = v_b - v_t
        true_drop = v_t - v_a
        return {
            "base": round(v_b, 6),
            "base_truncated": round(v_t, 6),
            "ablation": round(v_a, 6),
            "total_drop": round(total, 6),
            "bn0_length_artifact": round(bn0_art, 6),
            "true_llm_shortcut_drop": round(true_drop, 6),
            "bn0_artifact_frac_of_total": round(bn0_art / total, 6)
            if abs(total) > 1e-9
            else 0.0,
        }

    return {
        "base_len_up": len(base_up),
        "base_len_down": len(base_down),
        "ablation_len_up": target_len_up,
        "ablation_len_down": target_len_down,
        "truncated_len_up": len(trunc_up),
        "truncated_len_down": len(trunc_down),
        "length_matched_exact": (len(trunc_up) == target_len_up)
        and (len(trunc_down) == target_len_down),
        "pearson_delta": _decomp("pearson_delta"),
        "pearson_delta_measured": _decomp("pearson_delta_measured"),
        "pearson_resid": _decomp("pearson_resid"),
        "pearson_resid_measured": _decomp("pearson_resid_measured"),
    }


# ---------------------------------------------------------------------------
# 5. Multi-Seed / Consensus (S1) & Quantization Parity (Q1) Helpers
# ---------------------------------------------------------------------------


def _normalize_signed_list(
    entry: tuple[Sequence[str], Sequence[str]] | Sequence[str],
) -> list[str]:
    """Accept either `(up_list, down_list)` or a flat list of `'+GENE'/'-GENE'` strings."""
    if (
        isinstance(entry, tuple)
        and len(entry) == 2
        and not isinstance(entry[0], str)
        and not isinstance(entry[1], str)
    ):
        up, down = entry
        return _as_signed_strings(interleave_signed_ranks(up, down))
    # Flat sequence of signed strings
    seen: set[str] = set()
    out: list[str] = []
    for tok in entry:
        t = str(tok).strip().upper()
        if t and t[0] in ("+", "-") and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def compute_pairwise_jaccard_at_k(
    token_lists: Sequence[tuple[Sequence[str], Sequence[str]] | Sequence[str]],
    k: int = 50,
) -> dict[str, Any]:
    """Compute signed `+GENE`/`-GENE` pairwise Jaccard@k across a list of generations (e.g. seeds)."""
    sets = [set(_normalize_signed_list(tl)[:k]) for tl in token_lists]
    n = len(sets)
    if n < 2:
        return {
            "k": int(k),
            "n_runs": n,
            "n_pairs": 0,
            "mean": 1.0 if n == 1 else 0.0,
            "std": 0.0,
            "min": 1.0 if n == 1 else 0.0,
            "max": 1.0 if n == 1 else 0.0,
            "pairwise": [],
        }
    vals: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            union = sets[i] | sets[j]
            inter = sets[i] & sets[j]
            vals.append(float(len(inter) / len(union)) if len(union) > 0 else 1.0)
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "k": int(k),
        "n_runs": n,
        "n_pairs": len(vals),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std()), 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
        "pairwise": [round(v, 6) for v in vals],
    }


def compute_borda_consensus(
    token_lists: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    top_k_up: int | None = None,
    top_k_down: int | None = None,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Aggregate multiple `(up, down)` seed generations via signed Reciprocal-Rank Borda fusion.

    Each seed contributes `+1 / (rank + 1)` for genes in `up` and `-1 / (rank + 1)`
    for genes in `down`. Genes with net positive score go to `consensus_up` (sorted
    descending), and genes with net negative score go to `consensus_down` (sorted by
    descending magnitude). Ties are broken deterministically by gene symbol.
    """
    scores: dict[str, float] = defaultdict(float)
    n_runs = len(token_lists)
    if n_runs == 0:
        return [], [], {}

    for up, down in token_lists:
        for rank, g in enumerate(dedup_preserve_order(up)):
            scores[g] += 1.0 / float(rank + 1)
        for rank, g in enumerate(dedup_preserve_order(down)):
            scores[g] -= 1.0 / float(rank + 1)

    mean_scores = {g: float(s / n_runs) for g, s in scores.items() if abs(s) > 1e-12}
    up_items = sorted(
        [(g, s) for g, s in mean_scores.items() if s > 0.0],
        key=lambda kv: (-kv[1], kv[0]),
    )
    down_items = sorted(
        [(g, -s) for g, s in mean_scores.items() if s < 0.0],
        key=lambda kv: (-kv[1], kv[0]),
    )

    c_up = [g for g, _ in up_items]
    c_down = [g for g, _ in down_items]
    if top_k_up is not None:
        c_up = c_up[:top_k_up]
    if top_k_down is not None:
        c_down = c_down[:top_k_down]
    return c_up, c_down, mean_scores


def compute_consensus_decoded_delta(
    decoded_deltas: Sequence[np.ndarray],
    true_delta: np.ndarray | None = None,
    measured_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Average continuous decoded delta vectors across multiple seeds and evaluate consensus."""
    mat = np.stack([np.asarray(v, dtype=np.float64) for v in decoded_deltas], axis=0)
    mean_delta = mat.mean(axis=0)
    std_delta = mat.std(axis=0)
    out: dict[str, Any] = {
        "n_seeds": int(mat.shape[0]),
        "mean_delta": mean_delta.astype(np.float32),
        "mean_gene_std": round(float(std_delta.mean()), 6),
        "max_gene_std": round(float(std_delta.max()), 6),
    }
    if true_delta is not None:
        t = np.asarray(true_delta, dtype=np.float64)
        mask = (
            np.ones(len(t), dtype=bool)
            if measured_mask is None
            else np.asarray(measured_mask, dtype=bool)
        )
        per_seed_r = [_safe_pearson(mat[i], t) for i in range(mat.shape[0])]
        per_seed_r_meas = [_safe_pearson(mat[i, mask], t[mask]) for i in range(mat.shape[0])]
        cons_r = _safe_pearson(mean_delta, t)
        cons_r_meas = _safe_pearson(mean_delta[mask], t[mask])
        out.update(
            {
                "per_seed_pearson_delta_mean": round(float(np.mean(per_seed_r)), 6),
                "per_seed_pearson_delta_std": round(float(np.std(per_seed_r)), 6),
                "consensus_pearson_delta": round(cons_r, 6),
                "consensus_gain_over_seed_mean": round(cons_r - float(np.mean(per_seed_r)), 6),
                "per_seed_pearson_delta_measured_mean": round(float(np.mean(per_seed_r_meas)), 6),
                "consensus_pearson_delta_measured": round(cons_r_meas, 6),
            }
        )
    return out


def compare_quantization_parity(
    bf16_records: Sequence[Mapping[str, Any]],
    nf4_records: Sequence[Mapping[str, Any]],
    *,
    k_jaccard: int = 50,
) -> dict[str, Any]:
    """Compare paired BF16 vs NF4 generation records (Q1 quantization parity check).

    Each record should contain:
      - `up`: Sequence[str] (or `parsed_up`)
      - `down`: Sequence[str] (or `parsed_down`)
      - `pearson_delta`: float (or nested under `decoded['pearson_delta']`)
      - optionally `pearson_resid` (or nested under `decoded['pearson_resid']`)
      - optionally `perturbation` / `id`
    """
    if len(bf16_records) != len(nf4_records):
        raise ValueError(
            f"Record length mismatch: bf16={len(bf16_records)} vs nf4={len(nf4_records)}"
        )

    def _extract_lists(rec: Mapping[str, Any]) -> tuple[list[str], list[str]]:
        up = rec.get("up", rec.get("parsed_up", []))
        down = rec.get("down", rec.get("parsed_down", []))
        return list(up), list(down)

    def _extract_metric(rec: Mapping[str, Any], key: str) -> float:
        if key in rec:
            return float(rec[key])
        if "decoded" in rec and key in rec["decoded"]:
            return float(rec["decoded"][key])
        return float("nan")

    pair_rows: list[dict[str, Any]] = []
    for idx, (rb, rn) in enumerate(zip(bf16_records, nf4_records)):
        up_b, dn_b = _extract_lists(rb)
        up_n, dn_n = _extract_lists(rn)

        jac = compute_pairwise_jaccard_at_k([(up_b, dn_b), (up_n, dn_n)], k=k_jaccard)["mean"]

        # Signed reciprocal-rank Spearman on the union of predicted genes
        score_b: dict[str, float] = defaultdict(float)
        score_n: dict[str, float] = defaultdict(float)
        for r, g in enumerate(dedup_preserve_order(up_b)):
            score_b[g] += 1.0 / float(r + 1)
        for r, g in enumerate(dedup_preserve_order(dn_b)):
            score_b[g] -= 1.0 / float(r + 1)
        for r, g in enumerate(dedup_preserve_order(up_n)):
            score_n[g] += 1.0 / float(r + 1)
        for r, g in enumerate(dedup_preserve_order(dn_n)):
            score_n[g] -= 1.0 / float(r + 1)

        union_genes = sorted(set(score_b.keys()) | set(score_n.keys()))
        if len(union_genes) >= 3:
            vb = np.array([score_b[g] for g in union_genes], dtype=np.float64)
            vn = np.array([score_n[g] for g in union_genes], dtype=np.float64)
            sp_r = _safe_spearman(vb, vn)
        else:
            sp_r = 1.0 if score_b == score_n else 0.0

        pd_b = _extract_metric(rb, "pearson_delta")
        pd_n = _extract_metric(rn, "pearson_delta")
        pr_b = _extract_metric(rb, "pearson_resid")
        pr_n = _extract_metric(rn, "pearson_resid")

        pair_rows.append(
            {
                "index": idx,
                "id": rb.get("id", rb.get("perturbation", str(idx))),
                f"signed_jaccard_at_{k_jaccard}": round(float(jac), 6),
                "signed_rank_spearman": round(float(sp_r), 6),
                "bf16_pearson_delta": round(pd_b, 6) if np.isfinite(pd_b) else None,
                "nf4_pearson_delta": round(pd_n, 6) if np.isfinite(pd_n) else None,
                "pearson_delta_drop_bf16_minus_nf4": round(pd_b - pd_n, 6)
                if (np.isfinite(pd_b) and np.isfinite(pd_n))
                else None,
                "pearson_resid_drop_bf16_minus_nf4": round(pr_b - pr_n, 6)
                if (np.isfinite(pr_b) and np.isfinite(pr_n))
                else None,
                "bf16_len_up": len(up_b),
                "nf4_len_up": len(up_n),
                "len_up_shift_nf4_minus_bf16": len(up_n) - len(up_b),
                "bf16_len_down": len(dn_b),
                "nf4_len_down": len(dn_n),
                "len_down_shift_nf4_minus_bf16": len(dn_n) - len(dn_b),
            }
        )

    def _agg(field: str) -> dict[str, float | None]:
        vals = [r[field] for r in pair_rows if r[field] is not None]
        if not vals:
            return {"mean": None, "median": None, "min": None, "max": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), 6),
            "median": round(float(np.median(a)), 6),
            "min": round(float(a.min()), 6),
            "max": round(float(a.max()), 6),
        }

    return {
        "n_pairs": len(pair_rows),
        "k_jaccard": int(k_jaccard),
        "summary": {
            f"signed_jaccard_at_{k_jaccard}": _agg(f"signed_jaccard_at_{k_jaccard}"),
            "signed_rank_spearman": _agg("signed_rank_spearman"),
            "pearson_delta_drop_bf16_minus_nf4": _agg("pearson_delta_drop_bf16_minus_nf4"),
            "pearson_resid_drop_bf16_minus_nf4": _agg("pearson_resid_drop_bf16_minus_nf4"),
            "len_up_shift_nf4_minus_bf16": _agg("len_up_shift_nf4_minus_bf16"),
            "len_down_shift_nf4_minus_bf16": _agg("len_down_shift_nf4_minus_bf16"),
        },
        "per_item": pair_rows,
    }


# ---------------------------------------------------------------------------
# 6. Calibration / MSE Guard on bn0_mean Override (Scale-Sensitive Audit)
# ---------------------------------------------------------------------------


def compute_calibration_metrics(
    pred_vec: np.ndarray,
    true_vec: np.ndarray,
    measured_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute scale-sensitive error and calibration metrics on pred_vec vs true_vec.

    Reports both OLS slopes cleanly:
      - `slope_pred_on_true = cov(pred, true) / var(true)` (amplitude gain; <1 blunted, >1 amplified)
      - `slope_true_on_pred = cov(true, pred) / var(pred)` (classical calibration slope;
        1.0 = calibrated, <1.0 = overconfident/overshooting, >1.0 = conservative/under-amplified)
    `ols_calibration_slope` / `ols_intercept` alias `slope_true_on_pred` / `intercept_true_on_pred`.
    """
    p = np.asarray(pred_vec, dtype=np.float64)
    t = np.asarray(true_vec, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape} vs true={t.shape}")
    if measured_mask is not None:
        mask = np.asarray(measured_mask, dtype=bool)
        p = p[mask]
        t = t[mask]

    err = p - t
    mse = float(np.mean(err * err)) if p.size > 0 else 0.0
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err))) if p.size > 0 else 0.0
    pred_l2 = float(np.linalg.norm(p))
    true_l2 = float(np.linalg.norm(t))
    l2_ratio = float(pred_l2 / true_l2) if true_l2 > 1e-12 else 0.0

    p_mean = float(p.mean()) if p.size > 0 else 0.0
    t_mean = float(t.mean()) if t.size > 0 else 0.0
    pc = p - p_mean
    tc = t - t_mean
    cov_pt = float(np.mean(pc * tc)) if p.size > 0 else 0.0
    var_t = float(np.mean(tc * tc)) if p.size > 0 else 0.0
    var_p = float(np.mean(pc * pc)) if p.size > 0 else 0.0

    slope_p_on_t = float(cov_pt / var_t) if var_t > 1e-15 else 0.0
    intercept_p_on_t = float(p_mean - slope_p_on_t * t_mean)
    slope_t_on_p = float(cov_pt / var_p) if var_p > 1e-15 else 0.0
    intercept_t_on_p = float(t_mean - slope_t_on_p * p_mean)
    r = _safe_pearson(p, t)

    return {
        "mse": round(mse, 8),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "pred_l2_norm": round(pred_l2, 6),
        "true_l2_norm": round(true_l2, 6),
        "l2_norm_ratio_pred_over_true": round(l2_ratio, 6),
        "slope_pred_on_true": round(slope_p_on_t, 6),
        "intercept_pred_on_true": round(intercept_p_on_t, 6),
        "slope_true_on_pred": round(slope_t_on_p, 6),
        "intercept_true_on_pred": round(intercept_t_on_p, 6),
        "ols_calibration_slope": round(slope_t_on_p, 6),
        "ols_intercept": round(intercept_t_on_p, 6),
        "pearson_r": round(r, 6),
    }


def compare_standard_vs_bn0_mean(
    records: Sequence[Mapping[str, Any]],
    *,
    measured_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare standard vs bn0_mean decoding on paired perturbations, stratified by effect strength.

    Each record requires:
      - `standard_pred_delta`, `bn0_mean_pred_delta`, `true_delta`, `mean_delta_global`
      - optional `standard_pred_resid`, `bn0_mean_pred_resid` (defaults to `pred_delta - mean_delta_global`)
      - optional `id` / `label` and per-record `measured_mask`.

    Stratifies paired metrics (`bn0_mean - standard`) into `all`, `top_half_strong` vs
    `bottom_half_weak` by BOTH `||true_delta||_2` and `||true_resid||_2` on measured genes.
    """
    if not records:
        raise ValueError("records must be non-empty.")

    per_item: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        mask = rec.get("measured_mask", measured_mask)
        std_d = np.asarray(rec["standard_pred_delta"], dtype=np.float64)
        bn0_d = np.asarray(rec["bn0_mean_pred_delta"], dtype=np.float64)
        true_d = np.asarray(rec["true_delta"], dtype=np.float64)
        md = np.asarray(rec["mean_delta_global"], dtype=np.float64)

        std_r = (
            np.asarray(rec["standard_pred_resid"], dtype=np.float64)
            if "standard_pred_resid" in rec
            else (std_d - md)
        )
        bn0_r = (
            np.asarray(rec["bn0_mean_pred_resid"], dtype=np.float64)
            if "bn0_mean_pred_resid" in rec
            else (bn0_d - md)
        )
        true_r = true_d - md

        m_std_d = compute_calibration_metrics(std_d, true_d, measured_mask=mask)
        m_bn0_d = compute_calibration_metrics(bn0_d, true_d, measured_mask=mask)
        m_std_r = compute_calibration_metrics(std_r, true_r, measured_mask=mask)
        m_bn0_r = compute_calibration_metrics(bn0_r, true_r, measured_mask=mask)

        per_item.append(
            {
                "index": idx,
                "id": str(rec.get("id", rec.get("label", idx))),
                "true_delta_l2": m_std_d["true_l2_norm"],
                "true_resid_l2": m_std_r["true_l2_norm"],
                "delta_standard": m_std_d,
                "delta_bn0_mean": m_bn0_d,
                "resid_standard": m_std_r,
                "resid_bn0_mean": m_bn0_r,
                "paired_diff_bn0_minus_std": {
                    "r_pred": round(m_bn0_d["pearson_r"] - m_std_d["pearson_r"], 6),
                    "r_res": round(m_bn0_r["pearson_r"] - m_std_r["pearson_r"], 6),
                    "delta_mse": round(m_bn0_d["mse"] - m_std_d["mse"], 8),
                    "delta_rmse": round(m_bn0_d["rmse"] - m_std_d["rmse"], 6),
                    "delta_mae": round(m_bn0_d["mae"] - m_std_d["mae"], 6),
                    "delta_l2_norm_ratio": round(
                        m_bn0_d["l2_norm_ratio_pred_over_true"]
                        - m_std_d["l2_norm_ratio_pred_over_true"],
                        6,
                    ),
                    "delta_slope_pred_on_true": round(
                        m_bn0_d["slope_pred_on_true"] - m_std_d["slope_pred_on_true"], 6
                    ),
                    "delta_slope_true_on_pred": round(
                        m_bn0_d["slope_true_on_pred"] - m_std_d["slope_true_on_pred"], 6
                    ),
                    "resid_mse": round(m_bn0_r["mse"] - m_std_r["mse"], 8),
                    "resid_rmse": round(m_bn0_r["rmse"] - m_std_r["rmse"], 6),
                    "resid_l2_norm_ratio": round(
                        m_bn0_r["l2_norm_ratio_pred_over_true"]
                        - m_std_r["l2_norm_ratio_pred_over_true"],
                        6,
                    ),
                    "resid_slope_pred_on_true": round(
                        m_bn0_r["slope_pred_on_true"] - m_std_r["slope_pred_on_true"], 6
                    ),
                    "resid_slope_true_on_pred": round(
                        m_bn0_r["slope_true_on_pred"] - m_std_r["slope_true_on_pred"], 6
                    ),
                },
            }
        )

    def _summarize_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0}

        def _mean_med(vals: list[float], digits: int = 6) -> dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(arr.mean()), digits),
                "median": round(float(np.median(arr)), digits),
            }

        def _block(prefix: str) -> dict[str, Any]:
            keys = [
                "pearson_r",
                "mse",
                "rmse",
                "mae",
                "l2_norm_ratio_pred_over_true",
                "slope_pred_on_true",
                "slope_true_on_pred",
            ]
            out_b: dict[str, Any] = {}
            for k in keys:
                digits = 8 if k == "mse" else 6
                std_vals = [it[f"{prefix}_standard"][k] for it in items]
                bn0_vals = [it[f"{prefix}_bn0_mean"][k] for it in items]
                diff_vals = [b - s for s, b in zip(std_vals, bn0_vals)]
                out_b[k] = {
                    "standard": _mean_med(std_vals, digits),
                    "bn0_mean": _mean_med(bn0_vals, digits),
                    "diff_bn0_minus_std": _mean_med(diff_vals, digits),
                }
            out_b["frac_mse_lower_under_bn0"] = round(
                float(
                    np.mean(
                        [
                            it[f"{prefix}_bn0_mean"]["mse"] < it[f"{prefix}_standard"]["mse"]
                            for it in items
                        ]
                    )
                ),
                4,
            )
            out_b["frac_pearson_higher_under_bn0"] = round(
                float(
                    np.mean(
                        [
                            it[f"{prefix}_bn0_mean"]["pearson_r"]
                            > it[f"{prefix}_standard"]["pearson_r"]
                            for it in items
                        ]
                    )
                ),
                4,
            )
            out_b["frac_overshooting_l2_gt_1_bn0"] = round(
                float(
                    np.mean(
                        [
                            it[f"{prefix}_bn0_mean"]["l2_norm_ratio_pred_over_true"] > 1.0
                            for it in items
                        ]
                    )
                ),
                4,
            )
            return out_b

        return {
            "n": len(items),
            "ids": [it["id"] for it in items],
            "true_delta_l2_range": [
                round(min(it["true_delta_l2"] for it in items), 4),
                round(max(it["true_delta_l2"] for it in items), 4),
            ],
            "true_resid_l2_range": [
                round(min(it["true_resid_l2"] for it in items), 4),
                round(max(it["true_resid_l2"] for it in items), 4),
            ],
            "delta": _block("delta"),
            "resid": _block("resid"),
        }

    def _median_split(field: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
        ordered = sorted(per_item, key=lambda it: (it[field], it["id"]))
        half = len(ordered) // 2
        weak = ordered[:half]
        strong = ordered[half:]
        med = float(np.median([it[field] for it in per_item]))
        return strong, weak, round(med, 5)

    strong_d, weak_d, med_d = _median_split("true_delta_l2")
    strong_r, weak_r, med_r = _median_split("true_resid_l2")

    return {
        "n_records": len(per_item),
        "median_true_delta_l2": med_d,
        "median_true_resid_l2": med_r,
        "strata": {
            "all": _summarize_subset(per_item),
            "top_half_strong_by_true_delta_l2": _summarize_subset(strong_d),
            "bottom_half_weak_by_true_delta_l2": _summarize_subset(weak_d),
            "top_half_strong_by_true_resid_l2": _summarize_subset(strong_r),
            "bottom_half_weak_by_true_resid_l2": _summarize_subset(weak_r),
        },
        "per_item": per_item,
    }

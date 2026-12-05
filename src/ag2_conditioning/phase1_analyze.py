"""Pilot 1 Phase 1: Comprehensive Analysis Pipeline.

Runs four mechanistic evaluations on cached Phase 1 AlphaGenome 2 gradients & variant scores:
  1. Scale vs. Rewiring Decomposition (full / proximal +/-2kb / distal >2kb) across
     Arm A (Matched Full), Arm B (Target-Gene Holdout), Arm C (FOLD_1 Leakage Control),
     and Arm D_donor (Single-Donor 1015 & 1256 Sensitivity).
  2. Log-Space Compression Test: tests whether L2(stim)/L2(ctrl) tracks 1/(y_stim+c)/(1/(y_ctrl+c))
     and delta_scalar_score across isg_up, reqtl_extra, constitutive_ctrl, and downregulated genes.
  3. Vectorized JASPAR Motif Enrichment: reconstructs exact GRCh38 reference DNA from the
     verified [A, C, G, T] non-zero gradient channel and tests raw (g_stim - g_ctrl) and
     L2-normalized (g_stim/||g_stim|| - g_ctrl/||g_ctrl||) differential gradients across
     IFN-beta TFs vs. negative-control myeloid/constitutive TFs.
  4. Response-eQTL Propagation Test: compares single-bp reference gradient delta
     (`delta_grad_ref = g_stim[pos, ref] - g_ctrl[pos, ref]`) and local +/-10bp & +/-50bp
     summed signed/unsigned differential gradients (raw & L2-normalized) against paired
     `score_variant` (`delta_score_variant = score_stim - score_ctrl`) and observed eQTL
     effect sizes (`rep_beta`, `delta_beta_obs`).

Includes `--self-test` verifying all 4 analysis modules on real Phase 0 5-gene gradients +
synthetic multi-group / eQTL data without calling any external API.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ag2_conditioning import motif_enrichment as me

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
ASSETS_DIR = ROOT / "data" / "ag2_phase1_assets"
ARM_A_PANEL = ASSETS_DIR / "arm_a_gene_panel.parquet"
TARGETS_PARQUET = ASSETS_DIR / "arm_a_score_variant_targets.parquet"
GRAD_CACHE_ROOT = ROOT / "results" / "cache" / "phase1_gradients"
SV_ROOT = ROOT / "results" / "raw" / "phase1_score_variant"
RAW_TABLES_DIR = ROOT / "results" / "raw" / "phase1_tables"
OUT_DIR = ROOT / "results" / "ag2_phase1"

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
IDX_TO_BASE = ("A", "C", "G", "T", "N")


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def reconstruct_ref_codes_from_grad4(g_ctrl4: np.ndarray, g_stim4: np.ndarray) -> np.ndarray:
    """Reconstruct exact uint8 DNA sequence codes (0=A,1=C,2=G,3=T,4=N) from verified [A,C,G,T] grad4 arrays."""
    comb = np.abs(g_ctrl4) + np.abs(g_stim4)
    max_val = comb.max(axis=1)
    codes = np.argmax(comb, axis=1).astype(np.uint8)
    codes[max_val == 0.0] = 4
    return codes


def signed_ref_track(grad4: np.ndarray) -> np.ndarray:
    """Extract 1D signed per-bp reference gradient from (L, 4) one-hot-masked gradient array."""
    return np.sum(grad4.astype(np.float64), axis=1)


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(stats.pearsonr(a, b).statistic)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 4:
        return float("nan"), float("nan")
    if np.std(a[mask]) == 0.0 or np.std(b[mask]) == 0.0:
        return float("nan"), float("nan")
    res = stats.spearmanr(a[mask], b[mask])
    return float(res.statistic), float(res.pvalue)


def compute_region_scale_rewiring(g_ctrl: np.ndarray, g_stim: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute exact Scale vs. Rewiring decomposition for a 1D signed gradient region."""
    c_s = np.asarray(g_ctrl, dtype=np.float64)
    s_s = np.asarray(g_stim, dtype=np.float64)
    c_a = np.abs(c_s)
    s_a = np.abs(s_s)

    l2_c = float(np.linalg.norm(c_s))
    l2_s = float(np.linalg.norm(s_s))
    l2_ratio = float(l2_s / l2_c) if l2_c > 0.0 else float("nan")
    log2_l2_ratio = float(np.log2(l2_ratio)) if (np.isfinite(l2_ratio) and l2_ratio > 0.0) else float("nan")

    cos_signed = _safe_cosine(s_s, c_s)
    cos_abs = _safe_cosine(s_a, c_a)
    pearson_signed = _safe_pearson(s_s, c_s)

    # Optimal scalar-multiple projection: g_stim = alpha * g_ctrl + residual
    alpha_opt = float(np.dot(s_s, c_s) / (l2_c * l2_c)) if l2_c > 0.0 else float("nan")
    if l2_s > 0.0 and np.isfinite(alpha_opt):
        resid = s_s - alpha_opt * c_s
        rewire_energy_frac = float(np.dot(resid, resid) / (l2_s * l2_s))
    else:
        rewire_energy_frac = float("nan")

    max_abs_diff = float(np.max(np.abs(s_s - c_s))) if len(s_s) else float("nan")
    if l2_c > 0.0 and l2_s > 0.0:
        norm_diff_l2 = float(np.linalg.norm((s_s / l2_s) - (c_s / l2_c)))
    else:
        norm_diff_l2 = float("nan")

    return {
        f"{prefix}_l2_ctrl": l2_c,
        f"{prefix}_l2_stim": l2_s,
        f"{prefix}_l2_ratio": l2_ratio,
        f"{prefix}_log2_l2_ratio": log2_l2_ratio,
        f"{prefix}_cos_signed": cos_signed,
        f"{prefix}_cos_abs": cos_abs,
        f"{prefix}_pearson_signed": pearson_signed,
        f"{prefix}_alpha_opt": alpha_opt,
        f"{prefix}_rewire_energy_frac": rewire_energy_frac,
        f"{prefix}_norm_diff_l2": norm_diff_l2,
        f"{prefix}_max_abs_diff": max_abs_diff,
    }


def load_arm_gene_pair(arm_name: str, gene_symbol: str, cache_root: Path = GRAD_CACHE_ROOT) -> tuple[np.ndarray, np.ndarray, dict, dict] | None:
    """Load cached (grad4_ctrl, grad4_stim, meta_ctrl, meta_stim) for one arm & gene."""
    safe = sanitize_name(gene_symbol)
    arm_dir = cache_root / arm_name
    c_npz, c_json = arm_dir / f"{safe}_ctrl.npz", arm_dir / f"{safe}_ctrl.json"
    s_npz, s_json = arm_dir / f"{safe}_stim.npz", arm_dir / f"{safe}_stim.json"
    if not (c_npz.exists() and c_json.exists() and s_npz.exists() and s_json.exists()):
        return None
    g_c = np.load(c_npz)["grad4"]
    g_s = np.load(s_npz)["grad4"]
    m_c = json.loads(c_json.read_text(encoding="utf-8"))
    m_s = json.loads(s_json.read_text(encoding="utf-8"))
    return g_c, g_s, m_c, m_s


def compute_arm_gradient_metrics(
    arm_name: str,
    panel_df: pd.DataFrame,
    cache_root: Path = GRAD_CACHE_ROOT,
    proximal_radius_bp: int = 2000,
) -> pd.DataFrame:
    """Compute per-gene Scale vs. Rewiring metrics (full, proximal +/-2kb, distal >2kb) for an arm."""
    rows: list[dict[str, Any]] = []
    for _, prow in panel_df.iterrows():
        sym = str(prow["gene_symbol"])
        loaded = load_arm_gene_pair(arm_name, sym, cache_root=cache_root)
        if loaded is None:
            continue
        g_c4, g_s4, m_c, m_s = loaded
        g_c = signed_ref_track(g_c4)
        g_s = signed_ref_track(g_s4)
        L = len(g_c)

        iv_start = int(m_c["interval_start"])
        iv_end = int(m_c["interval_end"])
        assert iv_end - iv_start == L

        # Determine TSS index inside interval (prefer canonical_tss from panel; fallback to AG2 target_gene TSS)
        tss_1based = int(prow["canonical_tss"])
        tss_idx = (tss_1based - 1) - iv_start
        if not (0 <= tss_idx < L):
            tg_s = m_c.get("target_gene_start")
            tg_e = m_c.get("target_gene_end")
            tg_st = m_c.get("target_gene_strand", "+")
            if tg_s is not None and tg_e is not None:
                tss_idx = (int(tg_s) if tg_st == "+" else int(tg_e) - 1) - iv_start
            else:
                tss_idx = L // 2

        pos_idx = np.arange(L, dtype=np.int64)
        prox_mask = np.abs(pos_idx - tss_idx) <= proximal_radius_bp
        dist_mask = ~prox_mask

        sc_c = float(m_c["scalar_score"])
        sc_s = float(m_s["scalar_score"])
        rec: dict[str, Any] = {
            "arm": arm_name,
            "ensembl_id": str(prow["ensembl_id"]),
            "gene_symbol": sym,
            "panel_group": str(prow["panel_group"]),
            "is_canonical_5_isg": bool(prow["is_canonical_5_isg"]),
            "eval_ctrl_cpm": float(prow["eval_ctrl_cpm"]),
            "eval_stim_cpm": float(prow["eval_stim_cpm"]),
            "eval_log2fc_cpm1": float(prow["eval_log2fc_cpm1"]),
            "interval_chromosome": str(m_c["interval_chromosome"]),
            "interval_start": iv_start,
            "interval_end": iv_end,
            "tss_idx_in_interval": int(tss_idx),
            "scalar_score_ctrl": sc_c,
            "scalar_score_stim": sc_s,
            "delta_scalar_score": float(sc_s - sc_c),
            "model_version": str(m_c.get("model_version", "")),
            "n_cond_genes": int(m_c.get("n_cond_genes", 0)),
        }
        rec.update(compute_region_scale_rewiring(g_c, g_s, "full"))
        rec.update(compute_region_scale_rewiring(g_c[prox_mask], g_s[prox_mask], "prox"))
        rec.update(compute_region_scale_rewiring(g_c[dist_mask], g_s[dist_mask], "dist"))
        rows.append(rec)

    return pd.DataFrame(rows)


def run_log_space_compression_analysis(metrics_df: pd.DataFrame) -> dict[str, Any]:
    """Quantitatively test the log-space compression hypothesis across gene strata."""
    if metrics_df.empty:
        return {"status": "no_data"}

    df = metrics_df.copy()
    # Theoretical log-space gradient norm ratio predictions: log2((y_ctrl + c) / (y_stim + c))
    df["pred_log2_ratio_cpm_c1"] = np.log2((df["eval_ctrl_cpm"] + 1.0) / (df["eval_stim_cpm"] + 1.0))
    df["pred_log2_ratio_cpm_c10"] = np.log2((df["eval_ctrl_cpm"] + 10.0) / (df["eval_stim_cpm"] + 10.0))

    group_summaries: dict[str, Any] = {}
    for grp, sub in df.groupby("panel_group"):
        group_summaries[str(grp)] = {
            "n": int(len(sub)),
            "delta_scalar_score_median": float(sub["delta_scalar_score"].median()),
            "full_l2_ratio_median": float(sub["full_l2_ratio"].median()),
            "full_l2_ratio_iqr": [
                float(sub["full_l2_ratio"].quantile(0.25)),
                float(sub["full_l2_ratio"].quantile(0.75)),
            ],
            "prox_l2_ratio_median": float(sub["prox_l2_ratio"].median()),
            "dist_l2_ratio_median": float(sub["dist_l2_ratio"].median()),
            "full_cos_signed_median": float(sub["full_cos_signed"].median()),
            "prox_cos_signed_median": float(sub["prox_cos_signed"].median()),
            "dist_cos_signed_median": float(sub["dist_cos_signed"].median()),
            "full_rewire_energy_frac_median": float(sub["full_rewire_energy_frac"].median()),
            "prox_rewire_energy_frac_median": float(sub["prox_rewire_energy_frac"].median()),
            "dist_rewire_energy_frac_median": float(sub["dist_rewire_energy_frac"].median()),
        }

    # Global correlations of log2(L2_stim / L2_ctrl) against expression change & predicted compression
    y = df["full_log2_l2_ratio"].to_numpy(dtype=np.float64)
    corrs: dict[str, Any] = {}
    for col in ("delta_scalar_score", "eval_log2fc_cpm1", "pred_log2_ratio_cpm_c1", "pred_log2_ratio_cpm_c10"):
        x = df[col].to_numpy(dtype=np.float64)
        rho, p_s = _safe_spearman(x, y)
        mask = np.isfinite(x) & np.isfinite(y)
        r_p = float(stats.pearsonr(x[mask], y[mask]).statistic) if mask.sum() >= 4 and np.std(x[mask]) > 0 and np.std(y[mask]) > 0 else float("nan")
        slope = float(np.polyfit(x[mask], y[mask], 1)[0]) if mask.sum() >= 4 and np.std(x[mask]) > 0 else float("nan")
        corrs[col] = {
            "spearman_rho": rho,
            "spearman_p": p_s,
            "pearson_r": r_p,
            "ols_slope": slope,
            "n": int(mask.sum()),
        }

    # Pairwise Mann-Whitney U contrasts vs constitutive_ctrl + downregulated > 1.0 symmetry test
    contrasts: dict[str, Any] = {}
    ctrl_sub = df[df["panel_group"] == "constitutive_ctrl"]
    if not ctrl_sub.empty:
        for grp in ("isg_up", "reqtl_extra", "downregulated"):
            sub = df[df["panel_group"] == grp]
            if sub.empty:
                continue
            c_out: dict[str, Any] = {}
            for metric in ("full_l2_ratio", "full_rewire_energy_frac", "prox_rewire_energy_frac", "dist_rewire_energy_frac", "delta_scalar_score"):
                a = sub[metric].dropna().to_numpy()
                b = ctrl_sub[metric].dropna().to_numpy()
                if len(a) >= 2 and len(b) >= 2:
                    u = stats.mannwhitneyu(a, b, alternative="two-sided")
                    c_out[metric] = {
                        "grp_median": float(np.median(a)),
                        "ctrl_median": float(np.median(b)),
                        "mwu_p_twosided": float(u.pvalue),
                    }
            contrasts[f"{grp}_vs_constitutive_ctrl"] = c_out

    # Exact symmetry test: isg_up < 1.0, constitutive ≈ 1.0, downregulated > 1.0
    symmetry_test: dict[str, Any] = {}
    for grp, alt in [("isg_up", "less"), ("reqtl_extra", "less"), ("constitutive_ctrl", "two-sided"), ("downregulated", "greater")]:
        vals = df[df["panel_group"] == grp]["full_l2_ratio"].dropna().to_numpy()
        if len(vals) >= 3:
            w = stats.wilcoxon(vals - 1.0, alternative=alt)
            symmetry_test[grp] = {
                "n": int(len(vals)),
                "median_l2_ratio": float(np.median(vals)),
                "frac_gt_1": float(np.mean(vals > 1.0)),
                "frac_lt_1": float(np.mean(vals < 1.0)),
                "wilcoxon_vs_1_alt": alt,
                "wilcoxon_vs_1_p": float(w.pvalue),
            }

    return {
        "n_genes": int(len(df)),
        "group_summaries": group_summaries,
        "compression_correlations": corrs,
        "group_contrasts_vs_constitutive": contrasts,
        "symmetry_test_vs_unity": symmetry_test,
    }


def run_cross_arm_comparisons(arm_tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Paired comparisons between Arm A and Arms B (holdout), C (FOLD_1), and D_donor."""
    if "A" not in arm_tables or arm_tables["A"].empty:
        return {}
    df_a = arm_tables["A"]
    out: dict[str, Any] = {}

    for other_arm, df_b in arm_tables.items():
        if other_arm == "A" or df_b.empty:
            continue
        m = df_a.merge(df_b, on=["ensembl_id", "gene_symbol", "panel_group"], suffixes=("_A", f"_{other_arm}"))
        if m.empty:
            continue
        comp: dict[str, Any] = {"n_shared_genes": int(len(m))}
        for col in ("delta_scalar_score", "full_l2_ratio", "full_cos_signed", "full_rewire_energy_frac", "prox_cos_signed", "dist_cos_signed"):
            va = m[f"{col}_A"].to_numpy(dtype=np.float64)
            vb = m[f"{col}_{other_arm}"].to_numpy(dtype=np.float64)
            mask = np.isfinite(va) & np.isfinite(vb)
            rho, p_rho = _safe_spearman(va, vb)
            w_p = float("nan")
            if mask.sum() >= 5 and np.any(va[mask] != vb[mask]):
                w_p = float(stats.wilcoxon(va[mask], vb[mask]).pvalue)
            comp[col] = {
                "median_A": float(np.nanmedian(va)),
                f"median_{other_arm}": float(np.nanmedian(vb)),
                "median_diff": float(np.nanmedian(vb - va)),
                "spearman_rho": rho,
                "spearman_p": p_rho,
                "wilcoxon_p": w_p,
            }
        out[f"A_vs_{other_arm}"] = comp

    return out


def run_motif_enrichment_for_arm(
    arm_name: str,
    panel_df: pd.DataFrame,
    motifs: list[me.MotifPWM],
    cache_root: Path = GRAD_CACHE_ROOT,
    n_permutations: int = 500,
    p_threshold: float = 1e-4,
    proximal_radius_bp: int = 2000,
) -> pd.DataFrame:
    """Fast pooled vectorized JASPAR motif enrichment (scans each gene's DNA once per motif)."""
    # 1. Load each gene once, compute signed & abs raw/norm diff tracks
    genes: list[dict[str, Any]] = []
    for _, prow in panel_df.iterrows():
        sym = str(prow["gene_symbol"])
        loaded = load_arm_gene_pair(arm_name, sym, cache_root=cache_root)
        if loaded is None:
            continue
        g_c4, g_s4, m_c, _ = loaded
        seq_codes = reconstruct_ref_codes_from_grad4(g_c4, g_s4)
        g_c_s = signed_ref_track(g_c4)
        g_s_s = signed_ref_track(g_s4)
        diff_s_raw, diff_s_norm = me.compute_differential_gradients(g_c_s, g_s_s)
        diff_a_raw, diff_a_norm = me.compute_differential_gradients(np.abs(g_c_s), np.abs(g_s_s))

        iv_start = int(m_c["interval_start"])
        L = len(seq_codes)
        tss_idx = (int(prow["canonical_tss"]) - 1) - iv_start
        if not (0 <= tss_idx < L):
            tss_idx = L // 2

        genes.append(
            {
                "gene_id": str(prow["ensembl_id"]),
                "panel_group": str(prow["panel_group"]),
                "seq": seq_codes,
                "tss_idx": int(tss_idx),
                "L": L,
                "tracks": {
                    ("signed", "raw_diff"): diff_s_raw,
                    ("signed", "norm_diff"): diff_s_norm,
                    ("abs", "raw_diff"): diff_a_raw,
                    ("abs", "norm_diff"): diff_a_norm,
                },
            }
        )

    if not genes:
        return pd.DataFrame()

    # Build index map per stratum
    strata_indices: dict[str, list[int]] = {}
    for gi, g in enumerate(genes):
        strata_indices.setdefault(g["panel_group"], []).append(gi)
    if "isg_up" in strata_indices and "reqtl_extra" in strata_indices:
        strata_indices["all_isg"] = strata_indices["isg_up"] + strata_indices["reqtl_extra"]

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []

    # 2. Scan each motif ONCE per gene across full 131 kb, then partition hits/bg by region
    for motif in motifs:
        W = motif.width
        per_gene_hits_bg: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        per_gene_wtracks: list[dict[tuple[str, str], np.ndarray]] = []

        for g in genes:
            L = g["L"]
            best_score, best_strand, _, _ = me.scan_pwm_vectorized(g["seq"], motif)
            n_win = len(best_score)
            hits_df = me.call_motif_hits(best_score, best_strand, motif, p_threshold=p_threshold)
            hit_starts = hits_df["start"].to_numpy(dtype=np.int64)
            hit_centers = hit_starts + W // 2

            near_hit = np.zeros(n_win, dtype=bool)
            for p in hit_starts:
                near_hit[max(0, int(p) - W) : min(n_win, int(p) + W + 1)] = True
            bg_all = np.arange(0, n_win, W, dtype=np.int64)
            bg_all = bg_all[~near_hit[bg_all]]
            bg_centers = bg_all + W // 2

            lo_p = max(0, g["tss_idx"] - proximal_radius_bp)
            hi_p = min(L, g["tss_idx"] + proximal_radius_bp)
            hit_prox = (hit_centers >= lo_p) & (hit_centers <= hi_p)
            bg_prox = (bg_centers >= lo_p) & (bg_centers <= hi_p)

            per_gene_hits_bg.append(
                {
                    "full_131kb": (hit_starts, bg_all),
                    "proximal_2kb": (hit_starts[hit_prox], bg_all[bg_prox]),
                    "distal_gt_2kb": (hit_starts[~hit_prox], bg_all[~bg_prox]),
                }
            )
            per_gene_wtracks.append(
                {k: me.window_mean_track(tr, W) for k, tr in g["tracks"].items()}
            )

        # 3. Aggregate per stratum x region x signal_kind x diff_mode with circular-shift permutations
        for stratum_name, g_idxs in strata_indices.items():
            for region_name in ("full_131kb", "proximal_2kb", "distal_gt_2kb"):
                for signal_kind in ("signed", "abs"):
                    for diff_mode in ("raw_diff", "norm_diff"):
                        tkey = (signal_kind, diff_mode)
                        hit_parts = []
                        bg_parts = []
                        for gi in g_idxs:
                            hs, bg = per_gene_hits_bg[gi][region_name]
                            wt = per_gene_wtracks[gi][tkey]
                            if len(hs):
                                hit_parts.append(wt[hs])
                            if len(bg):
                                bg_parts.append(wt[bg])

                        if not hit_parts or not bg_parts:
                            rows.append(
                                {
                                    "arm": arm_name,
                                    "stratum": stratum_name,
                                    "region": region_name,
                                    "signal_kind": signal_kind,
                                    "diff_mode": diff_mode,
                                    "tf_label": motif.tf_label,
                                    "matrix_id": motif.matrix_id,
                                    "group": motif.group,
                                    "element": motif.element,
                                    "n_genes": len(g_idxs),
                                    "n_hits": 0,
                                    "n_bg_windows": 0,
                                    "hit_mean": float("nan"),
                                    "bg_mean": float("nan"),
                                    "mwu_p_greater": float("nan"),
                                    "auroc_grad_on_hits": float("nan"),
                                    "perm_p_circular": float("nan"),
                                }
                            )
                            continue

                        all_hits = np.concatenate(hit_parts)
                        all_bg = np.concatenate(bg_parts)
                        n_h = len(all_hits)
                        n_b = len(all_bg)
                        # Training-free analytic rank-sum AUROC = U / (n_h * n_b)
                        mwu = stats.mannwhitneyu(all_hits, all_bg, alternative="greater")
                        auroc = float(mwu.statistic / (float(n_h) * float(n_b)))

                        obs_sum = float(all_hits.sum())
                        perm_sums = np.zeros(n_permutations, dtype=np.float64)
                        for gi in g_idxs:
                            hs, _ = per_gene_hits_bg[gi][region_name]
                            if len(hs) == 0:
                                continue
                            wt = per_gene_wtracks[gi][tkey]
                            nw = len(wt)
                            if region_name == "proximal_2kb":
                                # Circular shift within the proximal window [lo_p, hi_p - W]
                                lo_p = max(0, genes[gi]["tss_idx"] - proximal_radius_bp)
                                hi_p = min(nw, genes[gi]["tss_idx"] + proximal_radius_bp)
                                span = max(hi_p - lo_p, 1)
                                sh = rng.integers(W, max(W + 1, span - W), size=n_permutations) if span > 2 * W else rng.integers(0, span, size=n_permutations)
                                rel = np.clip(hs - lo_p, 0, span - 1)
                                idx_sh = lo_p + ((rel[None, :] + sh[:, None]) % span)
                                perm_sums += wt[np.clip(idx_sh, 0, nw - 1)].sum(axis=1)
                            else:
                                sh = rng.integers(W, max(W + 1, nw - W), size=n_permutations)
                                perm_sums += wt[(hs[None, :] + sh[:, None]) % nw].sum(axis=1)
                        perm_p = float((1 + np.sum(perm_sums >= obs_sum - 1e-12)) / (n_permutations + 1))

                        rows.append(
                            {
                                "arm": arm_name,
                                "stratum": stratum_name,
                                "region": region_name,
                                "signal_kind": signal_kind,
                                "diff_mode": diff_mode,
                                "tf_label": motif.tf_label,
                                "matrix_id": motif.matrix_id,
                                "group": motif.group,
                                "element": motif.element,
                                "n_genes": len(g_idxs),
                                "n_hits": int(n_h),
                                "n_bg_windows": int(n_b),
                                "hit_mean": float(all_hits.mean()),
                                "bg_mean": float(all_bg.mean()),
                                "mwu_p_greater": float(mwu.pvalue),
                                "auroc_grad_on_hits": auroc,
                                "perm_p_circular": perm_p,
                            }
                        )

    return pd.DataFrame(rows)


def run_reqtl_propagation_analysis(
    arm_name: str,
    targets_df: pd.DataFrame,
    grad_cache_root: Path = GRAD_CACHE_ROOT,
    sv_parquet_path: Path | None = None,
    arm_metrics_df: pd.DataFrame | None = None,
    ifn_motifs: list[me.MotifPWM] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract local gradient deltas, IFN motif overlap, linear-space delta, and 2x2 reQTL stratification."""
    rows: list[dict[str, Any]] = []
    loaded_cache: dict[str, tuple[np.ndarray, np.ndarray, dict, dict] | None] = {}
    if ifn_motifs is None:
        ifn_motifs = [m for m in me.load_cached_jaspar_pwms() if m.group == "ifn_beta"]

    for _, row in targets_df.iterrows():
        sym = str(row["gene_symbol"])
        if sym not in loaded_cache:
            loaded_cache[sym] = load_arm_gene_pair(arm_name, sym, cache_root=grad_cache_root)
        loaded = loaded_cache[sym]
        if loaded is None:
            continue

        g_c4, g_s4, m_c, m_s = loaded
        iv_start = int(m_c["interval_start"])
        L = g_c4.shape[0]
        var_pos = int(row["var_pos"])
        idx = (var_pos - 1) - iv_start
        if not (0 <= idx < L):
            continue

        ref_base = str(row["ref_allele"])[0].upper()
        ref_ch = BASE_TO_IDX.get(ref_base, -1)
        codes = reconstruct_ref_codes_from_grad4(g_c4, g_s4)
        recon_base = IDX_TO_BASE[int(codes[idx])]
        ref_matches_recon = bool(recon_base == ref_base)

        # Scan local +/-80 bp around variant with all 7 IFN-beta JASPAR PWMs (overlapping or within +/-10 bp)
        win_lo = max(0, idx - 80)
        win_hi = min(L, idx + 81)
        local_codes = codes[win_lo:win_hi]
        var_rel = idx - win_lo
        var_len = max(len(str(row["ref_allele"])), 1)
        ov_p1e4: list[str] = []
        ov_p1e3: list[str] = []
        for m in ifn_motifs:
            sc, st, _, _ = me.scan_pwm_vectorized(local_codes, m)
            for p_thr, bucket in [(1e-4, ov_p1e4), (1e-3, ov_p1e3)]:
                hits = me.call_motif_hits(sc, st, m, p_threshold=p_thr)
                if not hits.empty:
                    # Overlap or within +/-10 bp of variant span [var_rel, var_rel + var_len)
                    near = (hits["start"] <= var_rel + var_len + 10) & (hits["end"] >= var_rel - 10)
                    if bool(near.any()):
                        bucket.append(m.tf_label)

        g_c_signed = signed_ref_track(g_c4)
        g_s_signed = signed_ref_track(g_s4)
        l2_c = max(float(np.linalg.norm(g_c_signed)), 1e-12)
        l2_s = max(float(np.linalg.norm(g_s_signed)), 1e-12)
        g_c_norm = g_c_signed / l2_c
        g_s_norm = g_s_signed / l2_s

        diff_signed_raw = g_s_signed - g_c_signed
        diff_signed_norm = g_s_norm - g_c_norm
        diff_abs_raw = np.abs(g_s_signed) - np.abs(g_c_signed)
        diff_abs_norm = np.abs(g_s_norm) - np.abs(g_c_norm)

        g_ctrl_ref = float(g_c4[idx, ref_ch]) if ref_ch >= 0 else float(g_c_signed[idx])
        g_stim_ref = float(g_s4[idx, ref_ch]) if ref_ch >= 0 else float(g_s_signed[idx])

        sc_ctrl = float(m_c["scalar_score"])
        sc_stim = float(m_s["scalar_score"])

        rec: dict[str, Any] = {
            **row.to_dict(),
            "arm": arm_name,
            "idx_in_grad_interval": int(idx),
            "recon_ref_base": recon_base,
            "ref_matches_recon": ref_matches_recon,
            "scalar_score_ctrl": sc_ctrl,
            "scalar_score_stim": sc_stim,
            "delta_scalar_score": float(sc_stim - sc_ctrl),
            "y_ref_ctrl_cpm": float(np.exp(sc_ctrl)),
            "y_ref_stim_cpm": float(np.exp(sc_stim)),
            "y_ref_ratio_stim_to_ctrl": float(np.exp(sc_stim - sc_ctrl)),
            "in_ifn_motif_p1e4": bool(len(ov_p1e4) > 0),
            "in_ifn_motif_p1e3": bool(len(ov_p1e3) > 0),
            "overlapping_ifn_tfs_p1e4": ",".join(ov_p1e4),
            "overlapping_ifn_tfs_p1e3": ",".join(ov_p1e3),
            "g_ctrl_ref": g_ctrl_ref,
            "g_stim_ref": g_stim_ref,
            "delta_grad_ref": float(g_stim_ref - g_ctrl_ref),
            "delta_grad_ref_norm": float(diff_signed_norm[idx]),
            "delta_abs_grad_ref": float(diff_abs_raw[idx]),
            "delta_abs_grad_ref_norm": float(diff_abs_norm[idx]),
        }

        for radius in (10, 50):
            lo = max(0, idx - radius)
            hi = min(L, idx + radius + 1)
            rec[f"sum_signed_diff_raw_pm{radius}"] = float(diff_signed_raw[lo:hi].sum())
            rec[f"sum_signed_diff_norm_pm{radius}"] = float(diff_signed_norm[lo:hi].sum())
            rec[f"sum_abs_diff_raw_pm{radius}"] = float(diff_abs_raw[lo:hi].sum())
            rec[f"sum_abs_diff_norm_pm{radius}"] = float(diff_abs_norm[lo:hi].sum())
            rec[f"l2_diff_raw_pm{radius}"] = float(np.linalg.norm(diff_signed_raw[lo:hi]))
            rec[f"l2_diff_norm_pm{radius}"] = float(np.linalg.norm(diff_signed_norm[lo:hi]))

        rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {"status": "no_overlapping_gradients"}

    if arm_metrics_df is not None and not arm_metrics_df.empty:
        df = df.merge(
            arm_metrics_df[["ensembl_id", "full_l2_ratio", "full_log2_l2_ratio", "full_cos_signed"]],
            on="ensembl_id",
            how="left",
        )

    # Merge paired score_variant if present
    has_sv = False
    if sv_parquet_path is not None and sv_parquet_path.exists():
        sv_df = pd.read_parquet(sv_parquet_path)
        sv_cols = [
            "ensembl_id",
            "variant",
            "score_ctrl",
            "score_stim",
            "delta_score_variant",
            "abs_score_ctrl",
            "abs_score_stim",
            "ratio_abs_score_stim_to_ctrl",
        ]
        sv_cols = [c for c in sv_cols if c in sv_df.columns]
        df = df.merge(sv_df[sv_cols], on=["ensembl_id", "variant"], how="left")
        has_sv = df["delta_score_variant"].notna().any()

    # Exact natural-log -> linear CPM delta conversion (verified to 6e-8 on MX1 rs464138):
    #   scalar_score = ln(y_ref_cpm); raw_score = ln(y_alt_cpm / y_ref_cpm)
    #   delta_linear_cpm = exp(scalar_score) * (exp(raw_score) - 1.0)
    if has_sv:
        df["delta_linear_ctrl"] = df["y_ref_ctrl_cpm"] * (np.exp(df["score_ctrl"]) - 1.0)
        df["delta_linear_stim"] = df["y_ref_stim_cpm"] * (np.exp(df["score_stim"]) - 1.0)
        df["delta_linear_diff"] = df["delta_linear_stim"] - df["delta_linear_ctrl"]
        df["abs_delta_linear_ctrl"] = df["delta_linear_ctrl"].abs()
        df["abs_delta_linear_stim"] = df["delta_linear_stim"].abs()
        df["ratio_abs_delta_linear"] = np.where(
            df["abs_delta_linear_ctrl"] > 1e-12,
            df["abs_delta_linear_stim"] / df["abs_delta_linear_ctrl"],
            np.nan,
        )
        df["log2_abs_score_ratio"] = np.log2(
            np.clip(df["abs_score_stim"], 1e-12, None) / np.clip(df["abs_score_ctrl"], 1e-12, None)
        )
        df["log2_abs_delta_linear_ratio"] = np.log2(
            np.clip(df["abs_delta_linear_stim"], 1e-12, None) / np.clip(df["abs_delta_linear_ctrl"], 1e-12, None)
        )

    # Observed delta beta where paired naive beta exists (and fallback naive_beta=0 for stim-specific reQTLs)
    df["delta_beta_obs"] = df["rep_beta"] - df["paired_naive_beta"]
    df["delta_beta_obs_imp0"] = np.where(
        df["paired_naive_beta"].notna(),
        df["rep_beta"] - df["paired_naive_beta"],
        np.where(df["is_ifn_viral_reqtl_pip50"], df["rep_beta"], np.nan),
    )

    snv_sub = df[df["is_snv"]]
    summary: dict[str, Any] = {
        "n_eqtl_loci_evaluated": int(len(df)),
        "n_ifn_viral_reqtl_loci": int(df["is_ifn_viral_reqtl_pip50"].sum()),
        "n_snv_loci": int(len(snv_sub)),
        "snv_ref_base_exact_match_rate": float(snv_sub["ref_matches_recon"].mean()) if len(snv_sub) else float("nan"),
        "has_score_variant": bool(has_sv),
    }

    if has_sv:
        sv_ok = df[df["delta_score_variant"].notna()].copy()
        summary["n_with_score_variant"] = int(len(sv_ok))

        def _summarize_sv_subset(sub: pd.DataFrame) -> dict[str, Any]:
            if sub.empty:
                return {"n": 0}
            v_stim = sub["score_stim"].notna() & sub["rep_beta"].notna()
            v_delta = sub["delta_score_variant"].notna() & sub["rep_beta"].notna()
            v_dbeta = sub["delta_score_variant"].notna() & sub["delta_beta_obs"].notna()
            v_dbeta_imp = sub["delta_score_variant"].notna() & sub["delta_beta_obs_imp0"].notna()
            rho_grad_sv, p_grad_sv = _safe_spearman(
                sub["delta_grad_ref"].to_numpy(float), sub["delta_score_variant"].to_numpy(float)
            )
            rho_abs_pm10_sv, p_abs_pm10_sv = _safe_spearman(
                sub["l2_diff_raw_pm10"].to_numpy(float), np.abs(sub["delta_score_variant"].to_numpy(float))
            )
            rho_norm_pm10_sv, p_norm_pm10_sv = _safe_spearman(
                sub["l2_diff_norm_pm10"].to_numpy(float), np.abs(sub["delta_score_variant"].to_numpy(float))
            )
            rho_sv_beta, p_sv_beta = _safe_spearman(
                sub["score_stim"].to_numpy(float), sub["rep_beta"].to_numpy(float)
            )
            rho_dsv_beta, p_dsv_beta = _safe_spearman(
                sub["delta_score_variant"].to_numpy(float), sub["rep_beta"].to_numpy(float)
            )
            rho_ratio_lfc, p_ratio_lfc = _safe_spearman(
                sub["eval_log2fc_cpm1"].to_numpy(float), sub["log2_abs_score_ratio"].to_numpy(float)
            )
            rho_ratio_dsc, p_ratio_dsc = _safe_spearman(
                sub["delta_scalar_score"].to_numpy(float), sub["log2_abs_score_ratio"].to_numpy(float)
            )
            compressed = sub["abs_score_stim"] < sub["abs_score_ctrl"]
            lin_grew = sub["abs_delta_linear_stim"] > sub["abs_delta_linear_ctrl"]
            diluted = compressed & lin_grew
            truly_shrunk = compressed & (~lin_grew)
            sign_flip = (np.sign(sub["score_stim"]) != np.sign(sub["score_ctrl"])) & (sub["abs_score_ctrl"] > 1e-6)
            return {
                "n": int(len(sub)),
                "median_abs_score_ctrl": float(sub["abs_score_ctrl"].median()),
                "median_abs_score_stim": float(sub["abs_score_stim"].median()),
                "median_ratio_abs_stim_to_ctrl": float(sub["ratio_abs_score_stim_to_ctrl"].median()),
                "median_ratio_abs_delta_linear": float(sub["ratio_abs_delta_linear"].median()),
                "frac_abs_score_increased_in_stim": float((sub["abs_score_stim"] > sub["abs_score_ctrl"]).mean()),
                "frac_abs_score_compressed_in_stim": float(compressed.mean()),
                "frac_linear_delta_increased_in_stim": float(lin_grew.mean()),
                "frac_submultiplicative_diluted": float(diluted.mean()),
                "frac_truly_shrunk_even_in_linear": float(truly_shrunk.mean()),
                "frac_of_compressed_that_grew_in_linear": float(diluted.sum() / max(int(compressed.sum()), 1)),
                "frac_score_sign_flipped": float(sign_flip.mean()),
                "median_abs_delta_grad_ref": float(sub["delta_grad_ref"].abs().median()),
                "median_l2_diff_raw_pm10": float(sub["l2_diff_raw_pm10"].median()),
                "median_l2_diff_norm_pm10": float(sub["l2_diff_norm_pm10"].median()),
                "score_stim_sign_agree_rep_beta": float((np.sign(sub.loc[v_stim, "score_stim"]) == np.sign(sub.loc[v_stim, "rep_beta"])).mean()) if v_stim.any() else float("nan"),
                "delta_score_sign_agree_rep_beta": float((np.sign(sub.loc[v_delta, "delta_score_variant"]) == np.sign(sub.loc[v_delta, "rep_beta"])).mean()) if v_delta.any() else float("nan"),
                "delta_score_sign_agree_delta_beta_obs_paired": float((np.sign(sub.loc[v_dbeta, "delta_score_variant"]) == np.sign(sub.loc[v_dbeta, "delta_beta_obs"])).mean()) if v_dbeta.any() else float("nan"),
                "delta_score_sign_agree_delta_beta_obs_imp0": float((np.sign(sub.loc[v_dbeta_imp, "delta_score_variant"]) == np.sign(sub.loc[v_dbeta_imp, "delta_beta_obs_imp0"])).mean()) if v_dbeta_imp.any() else float("nan"),
                "delta_linear_sign_agree_delta_beta_obs_imp0": float((np.sign(sub.loc[v_dbeta_imp, "delta_linear_diff"]) == np.sign(sub.loc[v_dbeta_imp, "delta_beta_obs_imp0"])).mean()) if v_dbeta_imp.any() else float("nan"),
                "n_with_paired_delta_beta_obs": int(v_dbeta.sum()),
                "spearman_delta_grad_ref_vs_delta_sv": {"rho": rho_grad_sv, "p": p_grad_sv},
                "spearman_l2_diff_raw_pm10_vs_abs_delta_sv": {"rho": rho_abs_pm10_sv, "p": p_abs_pm10_sv},
                "spearman_l2_diff_norm_pm10_vs_abs_delta_sv": {"rho": rho_norm_pm10_sv, "p": p_norm_pm10_sv},
                "spearman_score_stim_vs_rep_beta": {"rho": rho_sv_beta, "p": p_sv_beta},
                "spearman_delta_sv_vs_rep_beta": {"rho": rho_dsv_beta, "p": p_dsv_beta},
                "spearman_eval_lfc_vs_log2_sv_ratio": {"rho": rho_ratio_lfc, "p": p_ratio_lfc},
                "spearman_delta_scalar_vs_log2_sv_ratio": {"rho": rho_ratio_dsc, "p": p_ratio_dsc},
            }

        reqtl_sub = sv_ok[sv_ok["is_ifn_viral_reqtl_pip50"]]
        ctrl_eqtl_sub = sv_ok[~sv_ok["is_ifn_viral_reqtl_pip50"]]
        summary["subset_all_pip50"] = _summarize_sv_subset(sv_ok)
        summary["subset_ifn_viral_reqtl_70"] = _summarize_sv_subset(reqtl_sub)
        summary["subset_naive_lps_ctrl_64"] = _summarize_sv_subset(ctrl_eqtl_sub)
        summary["subset_reqtl_proximal_le_2kb"] = _summarize_sv_subset(reqtl_sub[reqtl_sub["distance_bin"] == "proximal_le_2kb"])
        summary["subset_reqtl_distal_gt_2kb"] = _summarize_sv_subset(reqtl_sub[reqtl_sub["distance_bin"] == "distal_gt_2kb"])

        # Stratify |score_variant(stim)| / |score_variant(ctrl)| and |delta_linear_stim|/|delta_linear_ctrl| by gene class
        summary["score_variant_by_panel_group"] = {
            str(grp): _summarize_sv_subset(sub) for grp, sub in sv_ok.groupby("panel_group")
        }

        # 2x2 Stratification of the 70 IFN/viral PIP>=0.5 response-eQTLs:
        # (proximal <=2kb vs distal >2kb) x (inside IFN motif vs outside IFN motif) at p<1e-4 and p<1e-3
        strat_2x2: dict[str, Any] = {}
        for p_label, mcol in [("p1e4", "in_ifn_motif_p1e4"), ("p1e3", "in_ifn_motif_p1e3")]:
            cells: dict[str, Any] = {}
            for dbin in ("proximal_le_2kb", "distal_gt_2kb"):
                for in_m, m_name in [(True, "inside_ifn_motif"), (False, "outside_ifn_motif")]:
                    cell_df = reqtl_sub[(reqtl_sub["distance_bin"] == dbin) & (reqtl_sub[mcol] == in_m)]
                    cells[f"{dbin}__{m_name}"] = _summarize_sv_subset(cell_df)
            strat_2x2[p_label] = cells
        summary["reqtl_2x2_distance_by_ifn_motif"] = strat_2x2

        # Direct MWU comparing IFN/viral reQTLs vs naive/LPS control eQTLs
        mwu_cmp: dict[str, Any] = {}
        if len(reqtl_sub) >= 2 and len(ctrl_eqtl_sub) >= 2:
            for col in ("ratio_abs_score_stim_to_ctrl", "l2_diff_raw_pm10", "l2_diff_norm_pm10", "abs_score_stim", "abs_score_ctrl"):
                a = reqtl_sub[col].dropna().to_numpy()
                b = ctrl_eqtl_sub[col].dropna().to_numpy()
                if len(a) >= 2 and len(b) >= 2:
                    u = stats.mannwhitneyu(a, b, alternative="two-sided")
                    mwu_cmp[col] = {
                        "reqtl_median": float(np.median(a)),
                        "ctrl_eqtl_median": float(np.median(b)),
                        "mwu_p_twosided": float(u.pvalue),
                    }
        summary["mwu_reqtl_vs_ctrl_eqtl"] = mwu_cmp

        corrs_sv: dict[str, Any] = {}
        for gcol in (
            "delta_grad_ref",
            "delta_grad_ref_norm",
            "sum_signed_diff_raw_pm10",
            "sum_abs_diff_raw_pm10",
            "sum_abs_diff_norm_pm10",
            "sum_abs_diff_norm_pm50",
            "l2_diff_raw_pm10",
            "l2_diff_norm_pm10",
            "l2_diff_raw_pm50",
            "l2_diff_norm_pm50",
        ):
            rho, p = _safe_spearman(sv_ok[gcol].to_numpy(float), sv_ok["delta_score_variant"].to_numpy(float))
            rho_abs, p_abs = _safe_spearman(np.abs(sv_ok[gcol].to_numpy(float)), np.abs(sv_ok["delta_score_variant"].to_numpy(float)))
            corrs_sv[gcol] = {
                "spearman_signed_rho": rho,
                "spearman_signed_p": p,
                "spearman_abs_rho": rho_abs,
                "spearman_abs_p": p_abs,
            }
        for ocol in ("rep_beta", "delta_beta_obs"):
            rho_s, p_s = _safe_spearman(sv_ok["score_stim"].to_numpy(float), sv_ok[ocol].to_numpy(float))
            rho_d, p_d = _safe_spearman(sv_ok["delta_score_variant"].to_numpy(float), sv_ok[ocol].to_numpy(float))
            valid_sign = sv_ok["score_stim"].notna() & sv_ok[ocol].notna()
            sign_agree = (
                float((np.sign(sv_ok.loc[valid_sign, "score_stim"]) == np.sign(sv_ok.loc[valid_sign, ocol])).mean())
                if valid_sign.sum() > 0
                else float("nan")
            )
            corrs_sv[f"score_vs_{ocol}"] = {
                "score_stim_spearman_rho": rho_s,
                "score_stim_spearman_p": p_s,
                "delta_score_spearman_rho": rho_d,
                "delta_score_spearman_p": p_d,
                "score_stim_sign_agreement": sign_agree,
                "n_valid": int(valid_sign.sum()),
            }
        summary["propagation_correlations"] = corrs_sv

    return df, summary


def run_self_test() -> dict[str, Any]:
    """Verify all 4 Phase 1 analysis components on Phase 0 real gradients + synthetic fixtures."""
    import tempfile

    phase0_npz = ROOT / "results" / "raw" / "ag2_phase0_gradients.npz"
    phase0_schema = ROOT / "results" / "raw" / "ag2_phase0_response_schema.json"
    panel = pd.read_parquet(ARM_A_PANEL)
    targets = pd.read_parquet(TARGETS_PARQUET)
    motifs = me.load_cached_jaspar_pwms()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cache = Path(tmpdir) / "grad_cache"
        arm_dir = tmp_cache / "A"
        arm_dir.mkdir(parents=True, exist_ok=True)

        # Populate temporary Arm A cache from real Phase 0 5-gene gradients
        z = np.load(phase0_npz)
        schema_rows = json.loads(phase0_schema.read_text(encoding="utf-8"))
        for rec in schema_rows:
            sym = rec["gene_symbol"]
            cond = rec["condition"]
            iv_str = rec["interval"]  # e.g. "chr1:935608-1066680:."
            chrom, span = iv_str.split(":")[:2]
            iv_s, iv_e = [int(x) for x in span.split("-")]
            np.savez_compressed(arm_dir / f"{sym}_{cond}.npz", grad4=z[f"{sym}_{cond}_grad4"])
            meta = {
                "arm": "A",
                "gene_symbol": sym,
                "condition": cond,
                "scalar_score": rec["scalar_score"],
                "interval_chromosome": chrom,
                "interval_start": iv_s,
                "interval_end": iv_e,
                "interval_width": iv_e - iv_s,
                "model_version": "ALL_FOLDS",
                "n_cond_genes": 35635,
            }
            (arm_dir / f"{sym}_{cond}.json").write_text(json.dumps(meta), encoding="utf-8")

        sub_panel = panel[panel["is_canonical_5_isg"]].reset_index(drop=True)
        m_df = compute_arm_gradient_metrics("A", sub_panel, cache_root=tmp_cache)
        assert len(m_df) == 5, f"Expected 5 canonical ISGs, got {len(m_df)}"
        assert np.all(np.isfinite(m_df["full_l2_ratio"])) and (m_df["full_l2_ratio"] > 0).all()
        # Exact mathematical identity: rewire_energy_frac == 1 - cos_signed^2
        assert np.allclose(
            m_df["full_rewire_energy_frac"],
            1.0 - m_df["full_cos_signed"] ** 2,
            atol=1e-10,
        )

        comp = run_log_space_compression_analysis(m_df)
        assert comp["n_genes"] == 5

        # Test motif enrichment on real Phase 0 5-gene reconstructed GRCh38 DNA!
        motif_df = run_motif_enrichment_for_arm(
            "A", sub_panel, motifs, cache_root=tmp_cache, n_permutations=100, p_threshold=1e-4
        )
        assert not motif_df.empty
        assert set(motif_df["tf_label"].unique()) == {m.tf_label for m in motifs}

        # Test eQTL propagation on canonical 5 ISG targets (MX1 rs464138, OAS1 rs10774671)
        sub_targets = targets[targets["is_canonical_5_isg"]].reset_index(drop=True)
        # Create a synthetic paired score_variant parquet matching our MX1 smoke test + OAS1
        sv_tmp = Path(tmpdir) / "sv_test.parquet"
        sv_rows = sub_targets[["ensembl_id", "variant"]].copy()
        sv_rows["score_ctrl"] = [-0.164204] * len(sv_rows)
        sv_rows["score_stim"] = [-0.054777] * len(sv_rows)
        sv_rows["delta_score_variant"] = sv_rows["score_stim"] - sv_rows["score_ctrl"]
        sv_rows["abs_score_ctrl"] = sv_rows["score_ctrl"].abs()
        sv_rows["abs_score_stim"] = sv_rows["score_stim"].abs()
        sv_rows["ratio_abs_score_stim_to_ctrl"] = sv_rows["abs_score_stim"] / sv_rows["abs_score_ctrl"]
        sv_rows.to_parquet(sv_tmp, index=False)

        eq_df, eq_sum = run_reqtl_propagation_analysis("A", sub_targets, grad_cache_root=tmp_cache, sv_parquet_path=sv_tmp)
        assert len(eq_df) >= 2
        assert eq_sum["snv_ref_base_exact_match_rate"] == 1.0, (
            f"Expected 100% GRCh38 ref-base match on canonical ISG eQTLs, got {eq_sum['snv_ref_base_exact_match_rate']}"
        )

        # Quick check of top norm_diff motif on proximal +/-2kb of canonical 5 ISGs!
        prox_norm = motif_df[
            (motif_df["region"] == "proximal_2kb")
            & (motif_df["signal_kind"] == "abs")
            & (motif_df["diff_mode"] == "norm_diff")
        ].sort_values("auroc_grad_on_hits", ascending=False)

        return {
            "status": "PASSED",
            "n_phase0_genes_verified": int(len(m_df)),
            "canonical_5_l2_ratios": dict(zip(m_df["gene_symbol"], m_df["full_l2_ratio"].round(4))),
            "canonical_5_cos_signed": dict(zip(m_df["gene_symbol"], m_df["full_cos_signed"].round(4))),
            "canonical_5_eqtl_ref_match_rate": eq_sum["snv_ref_base_exact_match_rate"],
            "n_canonical_5_eqtls_mapped": int(len(eq_df)),
            "phase0_5gene_prox2kb_norm_diff_top_motifs": prox_norm[
                ["tf_label", "group", "n_hits", "auroc_grad_on_hits", "mwu_p_greater", "perm_p_circular"]
            ]
            .head(5)
            .to_dict(orient="records"),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Pilot 1 Phase 1 gradients, motifs, and response-eQTLs.")
    parser.add_argument("--self-test", action="store_true", help="Run self-test on Phase 0 real 5-gene gradients.")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["A", "B", "C", "D_donor_1015", "D_donor_1256"],
        help="Arms to analyze from results/cache/phase1_gradients/.",
    )
    parser.add_argument("--n-perm-motifs", type=int, default=500, help="Circular-shift permutations for motif tests.")
    parser.add_argument("--sv-mode", default="reqtl", choices=["reqtl", "all_pip50"], help="score_variant table mode.")
    args = parser.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, default=str))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(ARM_A_PANEL)
    targets = pd.read_parquet(TARGETS_PARQUET)
    motifs = me.load_cached_jaspar_pwms()

    arm_tables: dict[str, pd.DataFrame] = {}
    compression_by_arm: dict[str, Any] = {}
    for arm in args.arms:
        df_arm = compute_arm_gradient_metrics(arm, panel, cache_root=GRAD_CACHE_ROOT)
        if df_arm.empty:
            print(f"[skip] Arm {arm}: no cached gene pairs found")
            continue
        arm_tables[arm] = df_arm
        # Keep per-gene raw/derived AG2 tables strictly under gitignored results/raw/phase1_tables/
        df_arm.to_parquet(RAW_TABLES_DIR / f"arm_{arm}_gradient_metrics.parquet", index=False)
        df_arm.to_csv(RAW_TABLES_DIR / f"arm_{arm}_gradient_metrics.csv", index=False)
        compression_by_arm[arm] = run_log_space_compression_analysis(df_arm)
        print(f"[done] Arm {arm}: {len(df_arm)} genes analyzed")

    cross_arm = run_cross_arm_comparisons(arm_tables)

    motif_tables: list[pd.DataFrame] = []
    for arm in ("A", "B", "C"):
        if arm in arm_tables:
            mdf = run_motif_enrichment_for_arm(
                arm, panel, motifs, cache_root=GRAD_CACHE_ROOT, n_permutations=args.n_perm_motifs
            )
            if not mdf.empty:
                motif_tables.append(mdf)
                print(f"[done] Arm {arm} motif enrichment: {len(mdf)} rows")
    if motif_tables:
        all_motifs = pd.concat(motif_tables, axis=0, ignore_index=True)
        all_motifs.to_parquet(OUT_DIR / "phase1_motif_enrichment.parquet", index=False)
        all_motifs.to_csv(OUT_DIR / "phase1_motif_enrichment.csv", index=False)

    reqtl_summaries: dict[str, Any] = {}
    ifn_motifs = [m for m in motifs if m.group == "ifn_beta"]
    for arm in ("A", "B"):
        if arm in arm_tables:
            sv_p = SV_ROOT / f"{arm}_{args.sv_mode}_paired_scores.parquet"
            if not sv_p.exists() and (SV_ROOT / f"{arm}_all_pip50_paired_scores.parquet").exists():
                sv_p = SV_ROOT / f"{arm}_all_pip50_paired_scores.parquet"
            eq_df, eq_sum = run_reqtl_propagation_analysis(
                arm,
                targets,
                grad_cache_root=GRAD_CACHE_ROOT,
                sv_parquet_path=sv_p,
                arm_metrics_df=arm_tables[arm],
                ifn_motifs=ifn_motifs,
            )
            if not eq_df.empty:
                # Keep per-variant score_variant + gradient dumps strictly under gitignored results/raw/phase1_score_variant/
                eq_df.to_parquet(SV_ROOT / f"arm_{arm}_reqtl_propagation.parquet", index=False)
                eq_df.to_csv(SV_ROOT / f"arm_{arm}_reqtl_propagation.csv", index=False)
            reqtl_summaries[arm] = eq_sum

    master_summary = {
        "arms_analyzed": {k: int(len(v)) for k, v in arm_tables.items()},
        "tos_compliance": {
            "training_free_statistics_only": True,
            "zero_fitted_ml_models_on_ag2_outputs": True,
            "raw_per_gene_tables_path": str(RAW_TABLES_DIR),
            "raw_per_variant_tables_path": str(SV_ROOT),
        },
        "log_space_compression": compression_by_arm,
        "cross_arm_comparisons": cross_arm,
        "reqtl_propagation": reqtl_summaries,
    }
    for fname in ("phase1_analysis_summary.json", "phase1_summary.json"):
        summary_path = OUT_DIR / fname
        summary_path.write_text(json.dumps(master_summary, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved Phase 1 aggregate summary -> {OUT_DIR / 'phase1_summary.json'}")


if __name__ == "__main__":
    main()

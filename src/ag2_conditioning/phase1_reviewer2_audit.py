"""Pilot 1 Phase 1: Reviewer #2 Stress-Test #1 (Zero API Calls, 100% Training-Free).

Performs four targeted statistical stress tests on cached Arm A gradients & paired
`score_variant` outputs (strictly training-free, zero sklearn):
  1. Row-by-row audit table of all 15 proximal (<= 2 kb) IFN/viral PIP >= 0.5 reQTLs.
  2. Exact Fisher's exact tests (two-sided & one-sided) + PWM threshold sensitivity sweep
     across p < 1e-4, p < 5e-4, and p < 1e-3 on the 67 scored IFN/viral reQTLs.
  3. Audit of the 64 non-IFN-reQTL PIP >= 0.5 control eQTLs (naive/shared vs. LPS-only),
     stratified by gene class (isg_up, reqtl_extra, constitutive_ctrl, downregulated) to
     verify whether naive/shared eQTLs on ISGs undergo identical log-space baseline dilution.
  4. Distance-decay quantification (Spearman vs. log10(|dist_to_TSS|+1) and binned medians
     across 0-2 kb, 2-10 kb, 10-30 kb, 30-65.5 kb) across all 67 IFN/viral reQTLs and
     all 131 scored PIP >= 0.5 variants.

Saves aggregate summary JSON and proximal audit markdown table to:
  D:\\dev\\research\\ag2_cellgemma\\results\\ag2_phase1\\reviewer2_stress_tests.json
  D:\\dev\\research\\ag2_cellgemma\\results\\ag2_phase1\\reviewer2_proximal_table.md
"""
from __future__ import annotations

import json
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
from ag2_conditioning.phase1_analyze import (
    GRAD_CACHE_ROOT,
    load_arm_gene_pair,
    reconstruct_ref_codes_from_grad4,
)

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
RAW_SV_PARQUET = ROOT / "results" / "raw" / "phase1_score_variant" / "arm_A_reqtl_propagation.parquet"
OUT_DIR = ROOT / "results" / "ag2_phase1"

PWM_THRESHOLDS = [
    ("p1e4", 1e-4),
    ("p5e4", 5e-4),
    ("p1e3", 1e-3),
]

DIST_BINS = [
    ("0-2 kb", 0, 2_000),
    ("2-10 kb", 2_001, 10_000),
    ("10-30 kb", 10_001, 30_000),
    ("30-65.5 kb", 30_001, 70_000),
]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 4 or np.std(x[mask]) == 0.0 or np.std(y[mask]) == 0.0:
        return {"n": n, "rho": float("nan"), "p": float("nan")}
    res = stats.spearmanr(x[mask], y[mask])
    return {"n": n, "rho": float(res.statistic), "p": float(res.pvalue)}


def _fisher_contrast(a_bool: pd.Series, b_bool: pd.Series) -> dict[str, Any]:
    """Exact 2x2 Fisher's test comparing True rate in group A vs group B."""
    a = a_bool.dropna().astype(bool)
    b = b_bool.dropna().astype(bool)
    a_t, a_f = int(a.sum()), int((~a).sum())
    b_t, b_f = int(b.sum()), int((~b).sum())
    table = [[a_t, a_f], [b_t, b_f]]
    or_two, p_two = stats.fisher_exact(table, alternative="two-sided")
    _, p_gt = stats.fisher_exact(table, alternative="greater")
    return {
        "n_a": int(len(a)),
        "a_true": a_t,
        "a_rate": float(a_t / len(a)) if len(a) else float("nan"),
        "n_b": int(len(b)),
        "b_true": b_t,
        "b_rate": float(b_t / len(b)) if len(b) else float("nan"),
        "table_2x2": table,
        "odds_ratio": float(or_two) if np.isfinite(or_two) else "inf",
        "p_twosided": float(p_two),
        "p_onesided_greater": float(p_gt),
    }


def annotate_exact_motif_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """Re-scan local +/-80 bp reconstructed GRCh38 DNA at p<1e-4, p<5e-4, and p<1e-3."""
    ifn_motifs = [m for m in me.load_cached_jaspar_pwms() if m.group == "ifn_beta"]
    loaded_cache: dict[str, tuple[np.ndarray, int] | None] = {}

    out = df.copy()
    for lbl, _ in PWM_THRESHOLDS:
        out[f"in_ifn_{lbl}"] = False
        out[f"tfs_ifn_{lbl}"] = ""

    for ridx, row in out.iterrows():
        sym = str(row["gene_symbol"])
        if sym not in loaded_cache:
            loaded = load_arm_gene_pair("A", sym, cache_root=GRAD_CACHE_ROOT)
            if loaded is None:
                loaded_cache[sym] = None
            else:
                g_c4, g_s4, m_c, _ = loaded
                loaded_cache[sym] = (reconstruct_ref_codes_from_grad4(g_c4, g_s4), int(m_c["interval_start"]))
        item = loaded_cache[sym]
        if item is None:
            continue

        codes, iv_start = item
        L = len(codes)
        idx = (int(row["var_pos"]) - 1) - iv_start
        if not (0 <= idx < L):
            continue

        win_lo = max(0, idx - 80)
        win_hi = min(L, idx + 81)
        local_codes = codes[win_lo:win_hi]
        var_rel = idx - win_lo
        var_len = max(len(str(row["ref_allele"])), 1)

        matched: dict[str, list[str]] = {lbl: [] for lbl, _ in PWM_THRESHOLDS}
        for m in ifn_motifs:
            sc, st, _, _ = me.scan_pwm_vectorized(local_codes, m)
            for lbl, p_thr in PWM_THRESHOLDS:
                hits = me.call_motif_hits(sc, st, m, p_threshold=p_thr)
                if not hits.empty:
                    near = (hits["start"] <= var_rel + var_len + 10) & (hits["end"] >= var_rel - 10)
                    if bool(near.any()):
                        matched[lbl].append(m.tf_label)

        for lbl, _ in PWM_THRESHOLDS:
            out.at[ridx, f"in_ifn_{lbl}"] = len(matched[lbl]) > 0
            out.at[ridx, f"tfs_ifn_{lbl}"] = ",".join(matched[lbl])

    return out


def summarize_control_group(sub: pd.DataFrame) -> dict[str, Any]:
    if sub.empty:
        return {"n": 0}
    comp = sub["abs_score_stim"] < sub["abs_score_ctrl"]
    lin_grew = sub["abs_delta_linear_stim"] > sub["abs_delta_linear_ctrl"]
    diluted = comp & lin_grew
    return {
        "n": int(len(sub)),
        "median_delta_scalar_score": float(sub["delta_scalar_score"].median()),
        "median_abs_score_ctrl": float(sub["abs_score_ctrl"].median()),
        "median_abs_score_stim": float(sub["abs_score_stim"].median()),
        "median_ratio_abs_raw_score": float(sub["ratio_abs_score_stim_to_ctrl"].median()),
        "median_ratio_abs_delta_linear": float(sub["ratio_abs_delta_linear"].median()),
        "frac_compressed": float(comp.mean()),
        "n_compressed": int(comp.sum()),
        "frac_linear_grew": float(lin_grew.mean()),
        "frac_submultiplicative_diluted": float(diluted.mean()),
        "n_diluted": int(diluted.sum()),
        "frac_of_compressed_that_grew_in_linear": float(diluted.sum() / max(int(comp.sum()), 1)),
    }


def summarize_distance_bins(sub: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, lo, hi in DIST_BINS:
        b = sub[(sub["abs_dist_to_tss"] >= lo) & (sub["abs_dist_to_tss"] <= hi)]
        if b.empty:
            rows.append({"bin": label, "n": 0})
            continue
        rows.append(
            {
                "bin": label,
                "n": int(len(b)),
                "median_abs_score_ctrl": float(b["abs_score_ctrl"].median()),
                "median_abs_score_stim": float(b["abs_score_stim"].median()),
                "median_abs_delta_score": float(b["delta_score_variant"].abs().median()),
                "median_abs_delta_grad_ref": float(b["delta_grad_ref"].abs().median()),
                "median_l2_diff_raw_pm10": float(b["l2_diff_raw_pm10"].median()),
                "median_ratio_abs_raw_score": float(b["ratio_abs_score_stim_to_ctrl"].median()),
                "median_ratio_abs_delta_linear": float(b["ratio_abs_delta_linear"].median()),
                "frac_sign_agree_log": float(b["sign_agree_log"].mean()),
                "frac_sign_agree_lin": float(b["sign_agree_lin"].mean()),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(RAW_SV_PARQUET)
    sv = df[df["delta_score_variant"].notna()].copy().reset_index(drop=True)
    assert len(sv) == 131, f"Expected 131 scored PIP>=0.5 eQTLs, got {len(sv)}"

    # Re-scan exact PWM thresholds (1e-4, 5e-4, 1e-3)
    sv = annotate_exact_motif_thresholds(sv)

    # Exact interaction reference delta beta: paired (beta_stim - beta_naive) if paired naive present,
    # otherwise rep_beta (since stim-specific reQTL has paired_naive_max_pip < 0.1 -> ~0 baseline)
    sv["obs_beta_ctrl"] = sv["paired_naive_beta"]
    sv["obs_beta_stim"] = sv["rep_beta"]
    sv["obs_delta_beta"] = np.where(
        sv["obs_beta_ctrl"].notna(),
        sv["obs_beta_stim"] - sv["obs_beta_ctrl"],
        sv["obs_beta_stim"],
    )
    sv["obs_delta_beta_is_paired"] = sv["obs_beta_ctrl"].notna()
    sv["sign_agree_log"] = np.sign(sv["delta_score_variant"]) == np.sign(sv["obs_delta_beta"])
    sv["sign_agree_lin"] = np.sign(sv["delta_linear_diff"]) == np.sign(sv["obs_delta_beta"])
    sv["is_amplified_log"] = sv["abs_score_stim"] > sv["abs_score_ctrl"]

    reqtl = sv[sv["is_ifn_viral_reqtl_pip50"]].copy().reset_index(drop=True)
    ctrl_64 = sv[~sv["is_ifn_viral_reqtl_pip50"]].copy().reset_index(drop=True)
    assert len(reqtl) == 67 and len(ctrl_64) == 64

    # ------------------------------------------------------------------
    # 1. Row-by-row audit table of all 15 proximal (<= 2 kb) IFN/viral reQTLs
    # ------------------------------------------------------------------
    prox_15 = (
        reqtl[reqtl["distance_bin"] == "proximal_le_2kb"]
        .sort_values(["in_ifn_p1e4", "in_ifn_p1e3", "abs_dist_to_tss"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    assert len(prox_15) == 15

    prox_records: list[dict[str, Any]] = []
    md_lines = [
        "| Gene | rsID | Dist TSS (bp) | Motif `p<1e-4` (TFs) | Motif `p<1e-3` | Study / Cond | `naive_pip` | `beta_ctrl` | `beta_stim` | `Δbeta_obs` | `score_ctrl` | `score_stim` | `Δscore` | `|s|/|c|` | `|Δlin_s|/|Δlin_c|` | Log Sign | Lin Sign |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for _, r in prox_15.iterrows():
        m4 = f"YES ({r['tfs_ifn_p1e4']})" if r["in_ifn_p1e4"] else "no"
        m3 = f"YES ({r['tfs_ifn_p1e3']})" if r["in_ifn_p1e3"] else "no"
        b_ctrl_str = f"{r['obs_beta_ctrl']:+.3f}" if pd.notna(r["obs_beta_ctrl"]) else "unpaired (0)"
        rec = {
            "gene": str(r["gene_symbol"]),
            "ensembl_id": str(r["ensembl_id"]),
            "panel_group": str(r["panel_group"]),
            "rsid": str(r["rsid"]),
            "variant": str(r["variant"]),
            "dist_tss": int(r["signed_dist_to_tss"]),
            "abs_dist_tss": int(r["abs_dist_to_tss"]),
            "motif_inside_1e4": bool(r["in_ifn_p1e4"]),
            "motif_tfs_1e4": str(r["tfs_ifn_p1e4"]),
            "motif_inside_5e4": bool(r["in_ifn_p5e4"]),
            "motif_tfs_5e4": str(r["tfs_ifn_p5e4"]),
            "motif_inside_1e3": bool(r["in_ifn_p1e3"]),
            "motif_tfs_1e3": str(r["tfs_ifn_p1e3"]),
            "study": str(r["rep_study"]),
            "sample_group": str(r["rep_sample_group"]),
            "max_pip": float(r["max_pip"]),
            "paired_naive_max_pip": float(r["paired_naive_max_pip"]),
            "obs_beta_ctrl": float(r["obs_beta_ctrl"]) if pd.notna(r["obs_beta_ctrl"]) else None,
            "obs_beta_stim": float(r["obs_beta_stim"]),
            "obs_delta_beta": float(r["obs_delta_beta"]),
            "obs_delta_beta_is_paired": bool(r["obs_delta_beta_is_paired"]),
            "score_ctrl": float(r["score_ctrl"]),
            "score_stim": float(r["score_stim"]),
            "delta_score": float(r["delta_score_variant"]),
            "log_ratio_abs": float(r["ratio_abs_score_stim_to_ctrl"]),
            "delta_lin_ctrl": float(r["delta_linear_ctrl"]),
            "delta_lin_stim": float(r["delta_linear_stim"]),
            "delta_lin_ratio": float(r["ratio_abs_delta_linear"]),
            "sign_agree_log": bool(r["sign_agree_log"]),
            "sign_agree_lin": bool(r["sign_agree_lin"]),
        }
        prox_records.append(rec)
        md_lines.append(
            f"| {rec['gene']} | {rec['rsid']} | {rec['dist_tss']:+d} | {m4} | {m3} | "
            f"{rec['study']}:{rec['sample_group']} | {rec['paired_naive_max_pip']:.3f} | {b_ctrl_str} | "
            f"{rec['obs_beta_stim']:+.3f} | {rec['obs_delta_beta']:+.3f} | "
            f"{rec['score_ctrl']:+.4f} | {rec['score_stim']:+.4f} | {rec['delta_score']:+.4f} | "
            f"{rec['log_ratio_abs']:.2f}x | {rec['delta_lin_ratio']:.2f}x | "
            f"{'YES' if rec['sign_agree_log'] else 'no'} | {'YES' if rec['sign_agree_lin'] else 'no'} |"
        )

    md_path = OUT_DIR / "reviewer2_proximal_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Exact Fisher's Exact Tests & PWM Threshold Sensitivity Sweep
    # ------------------------------------------------------------------
    pwm_sweep: dict[str, Any] = {}
    for lbl, p_thr in PWM_THRESHOLDS:
        col = f"in_ifn_{lbl}"
        prox_in = reqtl[(reqtl["distance_bin"] == "proximal_le_2kb") & reqtl[col]]
        prox_out = reqtl[(reqtl["distance_bin"] == "proximal_le_2kb") & (~reqtl[col])]
        dist_in = reqtl[(reqtl["distance_bin"] == "distal_gt_2kb") & reqtl[col]]
        dist_out = reqtl[(reqtl["distance_bin"] == "distal_gt_2kb") & (~reqtl[col])]
        all_in = reqtl[reqtl[col]]
        all_out = reqtl[~reqtl[col]]

        def _cell_brief(sub: pd.DataFrame) -> dict[str, Any]:
            if sub.empty:
                return {"n": 0}
            return {
                "n": int(len(sub)),
                "median_log_ratio_abs": float(sub["ratio_abs_score_stim_to_ctrl"].median()),
                "median_delta_lin_ratio": float(sub["ratio_abs_delta_linear"].median()),
                "frac_amplified_log": float(sub["is_amplified_log"].mean()),
                "frac_compressed_log": float((~sub["is_amplified_log"]).mean()),
                "sign_agree_log_count": int(sub["sign_agree_log"].sum()),
                "sign_agree_log_rate": float(sub["sign_agree_log"].mean()),
                "sign_agree_lin_count": int(sub["sign_agree_lin"].sum()),
                "sign_agree_lin_rate": float(sub["sign_agree_lin"].mean()),
            }

        pwm_sweep[lbl] = {
            "p_threshold": p_thr,
            "cells_2x2": {
                "proximal_inside": _cell_brief(prox_in),
                "proximal_outside": _cell_brief(prox_out),
                "distal_inside": _cell_brief(dist_in),
                "distal_outside": _cell_brief(dist_out),
                "all_inside": _cell_brief(all_in),
                "all_outside": _cell_brief(all_out),
            },
            "fisher_exact": {
                "prox_in_vs_prox_out": {
                    "sign_agree_log": _fisher_contrast(prox_in["sign_agree_log"], prox_out["sign_agree_log"]),
                    "sign_agree_lin": _fisher_contrast(prox_in["sign_agree_lin"], prox_out["sign_agree_lin"]),
                    "amplified_log": _fisher_contrast(prox_in["is_amplified_log"], prox_out["is_amplified_log"]),
                },
                "all_in_vs_prox_out": {
                    "sign_agree_log": _fisher_contrast(all_in["sign_agree_log"], prox_out["sign_agree_log"]),
                    "sign_agree_lin": _fisher_contrast(all_in["sign_agree_lin"], prox_out["sign_agree_lin"]),
                    "amplified_log": _fisher_contrast(all_in["is_amplified_log"], prox_out["is_amplified_log"]),
                },
                "all_in_vs_all_out": {
                    "sign_agree_log": _fisher_contrast(all_in["sign_agree_log"], all_out["sign_agree_log"]),
                    "sign_agree_lin": _fisher_contrast(all_in["sign_agree_lin"], all_out["sign_agree_lin"]),
                    "amplified_log": _fisher_contrast(all_in["is_amplified_log"], all_out["is_amplified_log"]),
                },
            },
        }

    # ------------------------------------------------------------------
    # 3. Audit of the 64 Naive/LPS Control eQTLs
    # ------------------------------------------------------------------
    # Classify the 64 non-IFN-reQTL controls cleanly:
    # - naive_or_shared: active in naive (paired_naive_max_pip >= 0.1 or condition_classes includes 'naive')
    # - lps_only: LPS-stimulated only (paired_naive_max_pip < 0.1 and no naive)
    has_naive = (
        (ctrl_64["paired_naive_max_pip"] >= 0.1)
        | ctrl_64["condition_classes_pip50"].astype(str).str.contains("naive")
    )
    ctrl_64["ctrl_subtype"] = np.where(has_naive, "naive_or_shared_constitutive", "lps_only_reqtl")
    ctrl_64["is_isg_target"] = ctrl_64["panel_group"].isin(["isg_up", "reqtl_extra"])

    naive_shared = ctrl_64[ctrl_64["ctrl_subtype"] == "naive_or_shared_constitutive"]
    lps_only = ctrl_64[ctrl_64["ctrl_subtype"] == "lps_only_reqtl"]

    # Direct MWU comparing naive/shared eQTLs on ISGs vs on constitutive_ctrl genes
    ns_isg = naive_shared[naive_shared["is_isg_target"]]["ratio_abs_score_stim_to_ctrl"].dropna().to_numpy()
    ns_const = naive_shared[naive_shared["panel_group"] == "constitutive_ctrl"]["ratio_abs_score_stim_to_ctrl"].dropna().to_numpy()
    c64_isg = ctrl_64[ctrl_64["is_isg_target"]]["ratio_abs_score_stim_to_ctrl"].dropna().to_numpy()
    c64_const = ctrl_64[ctrl_64["panel_group"] == "constitutive_ctrl"]["ratio_abs_score_stim_to_ctrl"].dropna().to_numpy()

    def _mwu_less(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        if len(a) < 2 or len(b) < 2:
            return {"n_a": int(len(a)), "n_b": int(len(b)), "p_twosided": float("nan"), "p_less": float("nan")}
        u2 = stats.mannwhitneyu(a, b, alternative="two-sided")
        u1 = stats.mannwhitneyu(a, b, alternative="less")
        return {
            "n_a": int(len(a)),
            "median_a": float(np.median(a)),
            "n_b": int(len(b)),
            "median_b": float(np.median(b)),
            "p_twosided": float(u2.pvalue),
            "p_onesided_a_less_b": float(u1.pvalue),
        }

    # Also test Wilcoxon vs 1.0 for naive/shared on ISGs vs constitutive_ctrl
    def _wilcox_vs_1(arr: np.ndarray, alt: str) -> dict[str, Any]:
        if len(arr) < 3:
            return {"n": int(len(arr)), "p": float("nan")}
        w = stats.wilcoxon(arr - 1.0, alternative=alt)
        return {"n": int(len(arr)), "median": float(np.median(arr)), "alt": alt, "p": float(w.pvalue)}

    ctrl_64_audit = {
        "overall_64": summarize_control_group(ctrl_64),
        "by_subtype": {
            "naive_or_shared_constitutive": summarize_control_group(naive_shared),
            "lps_only_reqtl": summarize_control_group(lps_only),
        },
        "all_64_by_panel_group": {
            str(grp): summarize_control_group(sub) for grp, sub in ctrl_64.groupby("panel_group")
        },
        "all_64_isg_combined_vs_constitutive": {
            "isg_combined": summarize_control_group(ctrl_64[ctrl_64["is_isg_target"]]),
            "constitutive_ctrl": summarize_control_group(ctrl_64[ctrl_64["panel_group"] == "constitutive_ctrl"]),
            "mwu_ratio_isg_vs_const": _mwu_less(c64_isg, c64_const),
            "wilcoxon_isg_lt_1": _wilcox_vs_1(c64_isg, "less"),
            "wilcoxon_const_vs_1": _wilcox_vs_1(c64_const, "two-sided"),
        },
        "naive_shared_by_panel_group": {
            str(grp): summarize_control_group(sub) for grp, sub in naive_shared.groupby("panel_group")
        },
        "naive_shared_isg_combined_vs_constitutive": {
            "isg_combined": summarize_control_group(naive_shared[naive_shared["is_isg_target"]]),
            "constitutive_ctrl": summarize_control_group(naive_shared[naive_shared["panel_group"] == "constitutive_ctrl"]),
            "mwu_ratio_isg_vs_const": _mwu_less(ns_isg, ns_const),
            "wilcoxon_isg_lt_1": _wilcox_vs_1(ns_isg, "less"),
            "wilcoxon_const_vs_1": _wilcox_vs_1(ns_const, "two-sided"),
        },
    }

    # ------------------------------------------------------------------
    # 4. Distance Decay Quantification
    # ------------------------------------------------------------------
    def _decay_corrs(sub: pd.DataFrame) -> dict[str, Any]:
        log_d = np.log10(sub["abs_dist_to_tss"].to_numpy(dtype=np.float64) + 1.0)
        return {
            "n": int(len(sub)),
            "abs_score_ctrl_vs_log10_dist": _safe_spearman(log_d, sub["abs_score_ctrl"].to_numpy(float)),
            "abs_score_stim_vs_log10_dist": _safe_spearman(log_d, sub["abs_score_stim"].to_numpy(float)),
            "abs_delta_score_vs_log10_dist": _safe_spearman(log_d, sub["delta_score_variant"].abs().to_numpy(float)),
            "abs_delta_grad_ref_vs_log10_dist": _safe_spearman(log_d, sub["delta_grad_ref"].abs().to_numpy(float)),
            "l2_diff_raw_pm10_vs_log10_dist": _safe_spearman(log_d, sub["l2_diff_raw_pm10"].to_numpy(float)),
        }

    distance_decay = {
        "spearman_all_131_pip50": _decay_corrs(sv),
        "spearman_67_ifn_viral_reqtl": _decay_corrs(reqtl),
        "binned_all_131_pip50": summarize_distance_bins(sv),
        "binned_67_ifn_viral_reqtl": summarize_distance_bins(reqtl),
        "binned_reqtl_inside_ifn_p1e4": summarize_distance_bins(reqtl[reqtl["in_ifn_p1e4"]]),
        "binned_reqtl_outside_ifn_p1e4": summarize_distance_bins(reqtl[~reqtl["in_ifn_p1e4"]]),
        "binned_reqtl_inside_ifn_p1e3": summarize_distance_bins(reqtl[reqtl["in_ifn_p1e3"]]),
        "binned_reqtl_outside_ifn_p1e3": summarize_distance_bins(reqtl[~reqtl["in_ifn_p1e3"]]),
    }

    report = {
        "tos_compliance": {
            "zero_api_calls": True,
            "training_free_only": True,
            "zero_sklearn": True,
        },
        "proximal_15_reqtl_audit": prox_records,
        "pwm_threshold_sweep_and_fisher": pwm_sweep,
        "control_64_eqtl_audit": ctrl_64_audit,
        "distance_decay": distance_decay,
    }

    out_json = OUT_DIR / "reviewer2_stress_tests.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== 1. Proximal 15 IFN/Viral reQTL Audit Table ===")
    print("\n".join(md_lines))
    print("\n=== 2. Fisher's Exact Tests & PWM Threshold Sensitivity Sweep ===")
    for lbl in ("p1e4", "p5e4", "p1e3"):
        sw = pwm_sweep[lbl]
        print(f"\n--- Threshold {lbl} (p < {sw['p_threshold']}) ---")
        for cname, cval in sw["cells_2x2"].items():
            if cval.get("n", 0) > 0:
                print(
                    f"  {cname:18s} n={cval['n']:2d} | |s|/|c|={cval['median_log_ratio_abs']:.2f}x | "
                    f"|Δlin|={cval['median_delta_lin_ratio']:.2f}x | log_sign={cval['sign_agree_log_count']}/{cval['n']} ({cval['sign_agree_log_rate']:.1%}) | "
                    f"lin_sign={cval['sign_agree_lin_count']}/{cval['n']} ({cval['sign_agree_lin_rate']:.1%})"
                )
        for fkey, fval in sw["fisher_exact"].items():
            fl = fval["sign_agree_log"]
            flin = fval["sign_agree_lin"]
            fa = fval["amplified_log"]
            print(
                f"  Fisher {fkey:20s}: "
                f"log_sign OR={fl['odds_ratio']} p2={fl['p_twosided']:.4g} p1={fl['p_onesided_greater']:.4g} | "
                f"lin_sign OR={flin['odds_ratio']} p2={flin['p_twosided']:.4g} p1={flin['p_onesided_greater']:.4g} | "
                f"amp OR={fa['odds_ratio']} p2={fa['p_twosided']:.4g}"
            )

    print("\n=== 3. Audit of 64 Naive/LPS Control eQTLs ===")
    print(json.dumps(ctrl_64_audit, indent=2))

    print("\n=== 4. Distance Decay Quantification ===")
    print("Spearman (67 IFN/viral reQTLs):", json.dumps(distance_decay["spearman_67_ifn_viral_reqtl"], indent=2))
    print("Spearman (all 131 PIP>=0.5):", json.dumps(distance_decay["spearman_all_131_pip50"], indent=2))
    print("Binned (67 IFN/viral reQTLs):")
    print(pd.DataFrame(distance_decay["binned_67_ifn_viral_reqtl"]).to_string(index=False))
    print(f"\nSaved:\n  {out_json}\n  {md_path}")


if __name__ == "__main__":
    main()

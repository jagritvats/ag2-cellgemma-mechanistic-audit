"""Pilot 1 Phase 1: Publication-Ready Figures Generator.

Generates four 300-DPI figures in D:\\dev\\research\\ag2_cellgemma\\results\\figures\\:
  1. fig1_scale_vs_rewiring_and_log_compression.png
  2. fig2_motif_enrichment_isre_tracks.png
  3. fig3_reqtl_gradient_vs_score_variant.png
  4. fig4_encode_cells_geometry_kang_k562.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    signed_ref_track,
)

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
PHASE1_DIR = ROOT / "results" / "ag2_phase1"
RAW_TABLES_DIR = ROOT / "results" / "raw" / "phase1_tables"
RAW_SV_DIR = ROOT / "results" / "raw" / "phase1_score_variant"
PHASE0_DIR = ROOT / "results" / "ag2_phase0"
GEOM_DIR = ROOT / "results" / "ag2_geometry"
RAW_DIR = ROOT / "results" / "raw"
FIG_DIR = ROOT / "results" / "figures"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

GROUP_ORDER = ["isg_up", "reqtl_extra", "constitutive_ctrl", "downregulated"]
GROUP_LABELS = {
    "isg_up": "ISG Up\n(n=80)",
    "reqtl_extra": "ISG reQTL\nExtra (n=20)",
    "constitutive_ctrl": "Constitutive\nCtrl (n=35)",
    "downregulated": "Downreg.\n(n=20)",
}
GROUP_COLORS = {
    "isg_up": "#D55E00",
    "reqtl_extra": "#E69F00",
    "constitutive_ctrl": "#0072B2",
    "downregulated": "#009E73",
}


def make_fig1() -> Path:
    df_a = pd.read_parquet(RAW_TABLES_DIR / "arm_A_gradient_metrics.parquet")
    df_b = pd.read_parquet(RAW_TABLES_DIR / "arm_B_gradient_metrics.parquet")
    df_c = pd.read_parquet(RAW_TABLES_DIR / "arm_C_gradient_metrics.parquet")
    df_d1 = pd.read_parquet(RAW_TABLES_DIR / "arm_D_donor_1015_gradient_metrics.parquet")
    df_d2 = pd.read_parquet(RAW_TABLES_DIR / "arm_D_donor_1256_gradient_metrics.parquet")
    summary = json.loads((PHASE1_DIR / "phase1_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    # Panel A: Proximal (+/-2kb) vs Distal (>2kb) signed cosine similarity by gene stratum
    ax = axes[0, 0]
    positions_prox = np.arange(len(GROUP_ORDER)) * 2.4
    positions_dist = positions_prox + 0.85
    for i, grp in enumerate(GROUP_ORDER):
        sub = df_a[df_a["panel_group"] == grp]
        col = GROUP_COLORS[grp]
        bp1 = ax.boxplot(
            sub["prox_cos_signed"].dropna(),
            positions=[positions_prox[i]],
            widths=0.65,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "lw": 1.6},
        )
        bp1["boxes"][0].set_facecolor(col)
        bp1["boxes"][0].set_alpha(0.85)
        bp2 = ax.boxplot(
            sub["dist_cos_signed"].dropna(),
            positions=[positions_dist[i]],
            widths=0.65,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "lw": 1.6},
        )
        bp2["boxes"][0].set_facecolor(col)
        bp2["boxes"][0].set_alpha(0.35)
        bp2["boxes"][0].set_hatch("//")

    ax.set_xticks(positions_prox + 0.425)
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUP_ORDER])
    ax.set_ylabel("Signed Cosine Similarity (g_stim, g_ctrl)")
    ax.set_title("A. Proximal (±2 kb, solid) vs. Distal (>2 kb, hatched) Rewiring (Arm A)")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(1.0, color="gray", ls=":", lw=0.8)
    # Custom legend for solid vs hatched
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="gray", alpha=0.85, label="Proximal (±2 kb)"),
            Patch(facecolor="gray", alpha=0.35, hatch="//", label="Distal (>2 kb)"),
        ],
        frameon=False,
        loc="lower right",
    )

    # Panel B: Cross-Arm Robustness (Arm A vs B holdout, C FOLD_1, D single-donor)
    ax = axes[0, 1]
    arm_pairs = [
        ("B (Target Holdout\nn=155)", df_b, "#CC79A7"),
        ("C (FOLD_1\nn=30)", df_c, "#56B4E9"),
        ("D (Donor 1015\nn=15)", df_d1, "#009E73"),
        ("D (Donor 1256\nn=15)", df_d2, "#E69F00"),
    ]
    for label, df_o, color in arm_pairs:
        m = df_a.merge(df_o, on="ensembl_id", suffixes=("_A", "_O"))
        rho = stats.spearmanr(m["delta_scalar_score_A"], m["delta_scalar_score_O"]).statistic
        ax.scatter(
            m["delta_scalar_score_A"],
            m["delta_scalar_score_O"],
            s=28,
            alpha=0.72,
            color=color,
            label=f"{label}: ρ={rho:.3f}",
        )
    lims = [
        min(df_a["delta_scalar_score"].min(), df_b["delta_scalar_score"].min()) - 0.3,
        max(df_a["delta_scalar_score"].max(), df_b["delta_scalar_score"].max()) + 0.3,
    ]
    ax.plot(lims, lims, "k--", lw=1.0, alpha=0.6)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.axvline(0, color="gray", ls=":", lw=0.8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Arm A Δ Scalar Score (stim − ctrl)")
    ax.set_ylabel("Comparison Arm Δ Scalar Score")
    ax.set_title("B. Cross-Arm Replication (Holdout B, FOLD_1 C, Single-Donor D)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel C: Log-Space Compression Test (log2(L2_stim/L2_ctrl) vs delta_scalar_score)
    ax = axes[1, 0]
    for grp in GROUP_ORDER:
        sub = df_a[df_a["panel_group"] == grp]
        ax.scatter(
            sub["delta_scalar_score"],
            sub["full_log2_l2_ratio"],
            s=32,
            alpha=0.8,
            color=GROUP_COLORS[grp],
            label=GROUP_LABELS[grp].replace("\n", " "),
        )
    x_all = df_a["delta_scalar_score"].to_numpy(float)
    y_all = df_a["full_log2_l2_ratio"].to_numpy(float)
    mask = np.isfinite(x_all) & np.isfinite(y_all)
    slope, intercept = np.polyfit(x_all[mask], y_all[mask], 1)
    xs = np.linspace(x_all[mask].min(), x_all[mask].max(), 100)
    ax.plot(xs, slope * xs + intercept, "k-", lw=1.6, alpha=0.85)
    rho_c = summary["log_space_compression"]["A"]["compression_correlations"]["delta_scalar_score"]
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax.set_xlabel("AG2 Δ Scalar Score (stim − ctrl)")
    ax.set_ylabel("log2( ||g_stim||₂ / ||g_ctrl||₂ )")
    ax.set_title("C. Log-Space Gradient Compression Across Expression Strata")
    ax.text(
        0.04,
        0.06,
        f"Spearman ρ = {rho_c['spearman_rho']:.3f} (p = {rho_c['spearman_p']:.2e})\n"
        f"Pearson r = {rho_c['pearson_r']:.3f}, OLS slope = {slope:.3f}",
        transform=ax.transAxes,
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.legend(frameon=False, fontsize=8.3, loc="upper right")

    # Panel D: L2(stim)/L2(ctrl) ratio across strata (testing ISG < 1, Const ≈ 1, Down > 1)
    ax = axes[1, 1]
    data_d = [df_a[df_a["panel_group"] == g]["full_l2_ratio"].dropna().to_numpy() for g in GROUP_ORDER]
    sym_stats = summary["log_space_compression"]["A"].get("symmetry_test_vs_unity", {})
    bp = ax.boxplot(
        data_d,
        positions=np.arange(len(GROUP_ORDER)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "lw": 1.8},
    )
    rng = np.random.default_rng(7)
    for i, (grp, vals) in enumerate(zip(GROUP_ORDER, data_d)):
        bp["boxes"][i].set_facecolor(GROUP_COLORS[grp])
        bp["boxes"][i].set_alpha(0.65)
        jitter = rng.normal(0, 0.08, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=16, alpha=0.65, color=GROUP_COLORS[grp], edgecolor="none")
        med = float(np.median(vals))
        p_txt = ""
        if grp in sym_stats:
            pv = sym_stats[grp]["wilcoxon_vs_1_p"]
            p_txt = f"\np={pv:.1e}" if pv < 0.01 else f"\np={pv:.2f}"
        ax.text(i, np.quantile(vals, 0.85) + 0.04, f"med={med:.2f}{p_txt}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(1.0, color="black", ls="--", lw=1.1, label="Ratio = 1.0 (no scaling)")
    ax.set_xticks(np.arange(len(GROUP_ORDER)))
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUP_ORDER])
    ax.set_ylabel("Gradient Norm Ratio  ||g_stim||₂ / ||g_ctrl||₂")
    ax.set_title("D. Downregulated Symmetry Test: ISG < 1, Const ≈ 1, Down > 1")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)

    fig.suptitle("Pilot 1 Phase 1: AlphaGenome 2 Cell-Conditioning Scale vs. Rewiring & Log-Space Compression", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = FIG_DIR / "fig1_scale_vs_rewiring_and_log_compression.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_gene_motif_track(ax: plt.Axes, gene_symbol: str, panel_df: pd.DataFrame, isre_motifs: list[me.MotifPWM], radius: int = 2000) -> None:
    loaded = load_arm_gene_pair("A", gene_symbol, cache_root=GRAD_CACHE_ROOT)
    assert loaded is not None, f"Missing Arm A cache for {gene_symbol}"
    g_c4, g_s4, m_c, _ = loaded
    prow = panel_df[panel_df["gene_symbol"] == gene_symbol].iloc[0]
    iv_start = int(m_c["interval_start"])
    tss_idx = (int(prow["canonical_tss"]) - 1) - iv_start
    L = g_c4.shape[0]
    lo = max(0, tss_idx - radius)
    hi = min(L, tss_idx + radius + 1)

    g_c = np.abs(signed_ref_track(g_c4))
    g_s = np.abs(signed_ref_track(g_s4))
    g_c_n = g_c / max(float(np.linalg.norm(g_c)), 1e-12)
    g_s_n = g_s / max(float(np.linalg.norm(g_s)), 1e-12)
    diff_n = g_s_n[lo:hi] - g_c_n[lo:hi]
    rel_bp = np.arange(lo, hi) - tss_idx

    # Smooth 21-bp display envelope for readability while also plotting sharp raw peaks
    ax.fill_between(rel_bp, 0, np.maximum(diff_n, 0), color="#D55E00", alpha=0.75, lw=0.4, label="Stim > Ctrl (norm diff)")
    ax.fill_between(rel_bp, 0, np.minimum(diff_n, 0), color="#0072B2", alpha=0.55, lw=0.4, label="Ctrl > Stim (norm diff)")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(0, color="black", ls="--", lw=0.9, label="Canonical TSS")

    # Overlay real JASPAR STAT1::STAT2 (ISRE) & IRF hits on reconstructed GRCh38 DNA
    codes = reconstruct_ref_codes_from_grad4(g_c4, g_s4)[lo:hi]
    hit_labeled = False
    for m in isre_motifs:
        sc, st, _, _ = me.scan_pwm_vectorized(codes, m)
        hits = me.call_motif_hits(sc, st, m, p_threshold=1e-4)
        for _, h in hits.iterrows():
            c_rel = int(h["center"]) + lo - tss_idx
            ax.axvspan(
                c_rel - m.width / 2,
                c_rel + m.width / 2,
                color="#F0E442",
                alpha=0.55,
                zorder=0,
                label="JASPAR ISRE/IRF hit (p<1e-4)" if not hit_labeled else None,
            )
            hit_labeled = True

    ax.set_xlabel("Distance from Canonical TSS (bp)")
    ax.set_ylabel("L2-Norm |g_stim| − |g_ctrl|")
    ax.set_title(f"{gene_symbol} (±2 kb): L2-Normalized Differential Saliency & JASPAR ISRE/IRF Hits")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")


def make_fig2() -> Path:
    mdf = pd.read_parquet(PHASE1_DIR / "phase1_motif_enrichment.parquet")
    panel = pd.read_parquet(ROOT / "data" / "ag2_phase1_assets" / "arm_a_gene_panel.parquet")
    motifs = me.load_cached_jaspar_pwms()
    isre_motifs = [m for m in motifs if m.tf_label in ("STAT1::STAT2", "IRF1", "IRF7", "IRF9", "IRF3")]

    sub_a = mdf[(mdf["arm"] == "A") & (mdf["signal_kind"] == "abs") & (mdf["diff_mode"] == "norm_diff")].copy()

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.5))

    # Panel A: Horizontal dot plot of AUROC on isg_up (proximal vs distal) vs constitutive_ctrl
    ax = axes[0, 0]
    tf_order = [m.tf_label for m in motifs]
    y_pos = np.arange(len(tf_order))

    isg_prox = sub_a[(sub_a["stratum"] == "isg_up") & (sub_a["region"] == "proximal_2kb")].set_index("tf_label")
    isg_dist = sub_a[(sub_a["stratum"] == "isg_up") & (sub_a["region"] == "distal_gt_2kb")].set_index("tf_label")
    ctrl_prox = sub_a[(sub_a["stratum"] == "constitutive_ctrl") & (sub_a["region"] == "proximal_2kb")].set_index("tf_label")

    ax.axvline(0.5, color="black", ls="--", lw=1.0, alpha=0.7)
    ax.axhspan(6.5, 10.5, color="#f0f0f0", alpha=0.6, zorder=0)
    for i, tf in enumerate(tf_order):
        if tf in isg_prox.index:
            v = float(isg_prox.loc[tf, "auroc_grad_on_hits"])
            p_perm = float(isg_prox.loc[tf, "perm_p_circular"])
            marker = "o" if p_perm < 0.05 else "o"
            ax.scatter(v, i - 0.16, s=75, color="#D55E00", zorder=3, label="ISG Up Proximal ±2kb" if i == 0 else None)
            if p_perm < 0.05:
                ax.text(v + 0.008, i - 0.16, f"* (p={p_perm:.3f})", va="center", fontsize=7.8, color="#D55E00")
        if tf in isg_dist.index:
            v = float(isg_dist.loc[tf, "auroc_grad_on_hits"])
            ax.scatter(v, i + 0.02, s=55, marker="s", color="#E69F00", zorder=3, label="ISG Up Distal >2kb" if i == 0 else None)
        if tf in ctrl_prox.index:
            v = float(ctrl_prox.loc[tf, "auroc_grad_on_hits"])
            ax.scatter(v, i + 0.18, s=50, marker="^", color="#0072B2", zorder=3, label="Constitutive Proximal ±2kb" if i == 0 else None)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{tf} ({'IFN' if i < 7 else 'Ctrl'})" for i, tf in enumerate(tf_order)])
    ax.invert_yaxis()
    ax.set_xlabel("Motif Differential-Gradient AUROC (L2-Normalized Saliency)")
    ax.set_title("A. JASPAR Motif Enrichment: IFN-β TFs vs. Negative Controls (Arm A)")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")

    # Panel B: Heatmap of AUROC across (stratum x region x raw/norm) for all 11 PWMs
    ax = axes[0, 1]
    combos = [
        ("ISG\nProx\nRaw", "isg_up", "proximal_2kb", "raw_diff"),
        ("ISG\nProx\nNorm", "isg_up", "proximal_2kb", "norm_diff"),
        ("ISG\nDist\nNorm", "isg_up", "distal_gt_2kb", "norm_diff"),
        ("Const\nProx\nNorm", "constitutive_ctrl", "proximal_2kb", "norm_diff"),
        ("Down\nProx\nNorm", "downregulated", "proximal_2kb", "norm_diff"),
    ]
    mat = np.full((len(tf_order), len(combos)), np.nan)
    sub_all = mdf[(mdf["arm"] == "A") & (mdf["signal_kind"] == "abs")]
    for ci, (_, st_name, reg_name, dm) in enumerate(combos):
        s = sub_all[(sub_all["stratum"] == st_name) & (sub_all["region"] == reg_name) & (sub_all["diff_mode"] == dm)].set_index("tf_label")
        for ri, tf in enumerate(tf_order):
            if tf in s.index:
                mat[ri, ci] = float(s.loc[tf, "auroc_grad_on_hits"])

    im = ax.imshow(mat, cmap="RdBu_r", vmin=0.35, vmax=0.75, aspect="auto")
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            if np.isfinite(mat[ri, ci]):
                ax.text(ci, ri, f"{mat[ri, ci]:.2f}", ha="center", va="center", fontsize=8.2, color="black")
    ax.axhline(6.5, color="black", lw=1.4)
    ax.set_xticks(np.arange(len(combos)))
    ax.set_xticklabels([c[0] for c in combos], fontsize=8.5)
    ax.set_yticks(np.arange(len(tf_order)))
    ax.set_yticklabels(tf_order)
    ax.set_title("B. Raw vs. L2-Normalized Motif AUROC Across Strata & Regions")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("AUROC")

    # Panel C & D: Real reconstructed DNA + differential gradient tracks on ISG15 & IFIT1
    _plot_gene_motif_track(axes[1, 0], "ISG15", panel, isre_motifs, radius=2000)
    _plot_gene_motif_track(axes[1, 1], "IFIT1", panel, isre_motifs, radius=2000)

    fig.suptitle("Pilot 1 Phase 1: JASPAR IFN-β / ISRE Motif Enrichment in Differential Input Gradients", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = FIG_DIR / "fig2_motif_enrichment_isre_tracks.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig3() -> Path:
    eq = pd.read_parquet(RAW_SV_DIR / "arm_A_reqtl_propagation.parquet")
    sv = eq[eq["delta_score_variant"].notna()].copy()
    sv["log2_abs_sv_ratio"] = sv["log2_abs_score_ratio"]

    reqtl = sv[sv["is_ifn_viral_reqtl_pip50"]]
    ctrl = sv[~sv["is_ifn_viral_reqtl_pip50"]]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    # Panel A: |score_ctrl| vs |score_stim|
    ax = axes[0, 0]
    eps = 1e-5
    ax.scatter(
        ctrl["abs_score_ctrl"] + eps,
        ctrl["abs_score_stim"] + eps,
        s=32,
        alpha=0.7,
        color="#0072B2",
        label=f"Naive/LPS PIP≥0.5 Ctrl (n={len(ctrl)})",
    )
    ax.scatter(
        reqtl["abs_score_ctrl"] + eps,
        reqtl["abs_score_stim"] + eps,
        s=42,
        alpha=0.85,
        color="#D55E00",
        label=f"IFN/Viral reQTL PIP≥0.5 (n={len(reqtl)})",
    )
    lo_lim = eps
    hi_lim = max(sv["abs_score_ctrl"].max(), sv["abs_score_stim"].max()) * 1.4 + eps
    ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], "k--", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for _, r in sv[sv["rsid"].isin(["rs464138", "rs10774671"])].iterrows():
        ax.annotate(
            f"{r['gene_symbol']}\n{r['rsid']}",
            (r["abs_score_ctrl"] + eps, r["abs_score_stim"] + eps),
            xytext=(8, -14),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    frac_comp = float((reqtl["abs_score_stim"] < reqtl["abs_score_ctrl"]).mean())
    ax.text(
        0.04,
        0.86,
        f"reQTLs compressed (|stim|<|ctrl|): {frac_comp:.1%}\n"
        f"Median |stim|/|ctrl| (reQTL): {reqtl['ratio_abs_score_stim_to_ctrl'].median():.2f}x",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.set_xlabel("|AG2 score_variant| (Control Monocytes)")
    ax.set_ylabel("|AG2 score_variant| (IFN-β Stim Monocytes)")
    ax.set_title("A. Paired score_variant Magnitude: Control vs. IFN-β Stimulated")
    ax.legend(frameon=False, fontsize=8.3, loc="lower right")

    # Panel B: Local +/-10bp differential gradient vs |delta_score_variant|
    ax = axes[0, 1]
    prox = sv[sv["distance_bin"] == "proximal_le_2kb"]
    dist = sv[sv["distance_bin"] == "distal_gt_2kb"]
    ax.scatter(
        dist["l2_diff_raw_pm10"] + 1e-6,
        np.abs(dist["delta_score_variant"]) + 1e-6,
        s=32,
        alpha=0.7,
        color="#56B4E9",
        label=f"Distal >2kb (n={len(dist)})",
    )
    ax.scatter(
        prox["l2_diff_raw_pm10"] + 1e-6,
        np.abs(prox["delta_score_variant"]) + 1e-6,
        s=46,
        alpha=0.88,
        color="#D55E00",
        label=f"Proximal ≤2kb (n={len(prox)})",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    rho_b, p_b = stats.spearmanr(sv["l2_diff_raw_pm10"], np.abs(sv["delta_score_variant"]))
    ax.text(
        0.04,
        0.86,
        f"All PIP≥0.5 (n={len(sv)}):\nSpearman ρ = {rho_b:.3f} (p = {p_b:.2e})",
        transform=ax.transAxes,
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.set_xlabel("Local ±10 bp Raw Diff-Gradient L2  ||g_stim − g_ctrl||₂")
    ax.set_ylabel("|Δ score_variant| = |score_stim − score_ctrl|")
    ax.set_title("B. Variant-to-Gradient Propagation: Local Diff-Grad vs. |Δ score_variant|")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel C: AG2 score_stim vs observed eQTL beta
    ax = axes[1, 0]
    ax.scatter(ctrl["rep_beta"], ctrl["score_stim"], s=30, alpha=0.65, color="#0072B2", label="Naive/LPS Ctrl")
    ax.scatter(reqtl["rep_beta"], reqtl["score_stim"], s=40, alpha=0.85, color="#D55E00", label="IFN/Viral reQTL")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    for _, r in sv[sv["rsid"].isin(["rs464138", "rs10774671"])].iterrows():
        xy_off = (-78, -14) if r["rsid"] == "rs464138" else (18, -12)
        ax.annotate(
            f"{r['gene_symbol']} ({r['rsid']})",
            (r["rep_beta"], r["score_stim"]),
            xytext=xy_off,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "lw": 0.75},
        )
    rho_c, p_c = stats.spearmanr(reqtl["rep_beta"].dropna(), reqtl.loc[reqtl["rep_beta"].notna(), "score_stim"])
    sign_c = float((np.sign(reqtl["rep_beta"]) == np.sign(reqtl["score_stim"])).mean())
    ax.text(
        0.04,
        0.86,
        f"IFN/Viral reQTLs (n={len(reqtl)}):\nSpearman ρ = {rho_c:.3f} (p = {p_c:.2e})\nSign agreement = {sign_c:.1%}",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.set_xlabel("Observed Monocyte eQTL Effect Size (beta)")
    ax.set_ylabel("AG2 Stimulated score_variant (raw_score)")
    ax.set_title("C. Concordance With Real Monocyte eQTL Effect Sizes")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel D: Linear-space delta ratio vs log-space raw_score ratio (sub-multiplicative dilution!)
    ax = axes[1, 1]
    valid_d = sv[np.isfinite(sv["log2_abs_sv_ratio"]) & np.isfinite(sv["log2_abs_delta_linear_ratio"])]
    for is_req, color, lbl in [(False, "#0072B2", "Naive/LPS Ctrl"), (True, "#D55E00", "IFN/Viral reQTL")]:
        sub = valid_d[valid_d["is_ifn_viral_reqtl_pip50"] == is_req]
        ax.scatter(sub["log2_abs_sv_ratio"], sub["log2_abs_delta_linear_ratio"], s=36, alpha=0.8, color=color, label=lbl)
    ax.axhline(0, color="gray", ls="--", lw=0.9)
    ax.axvline(0, color="gray", ls="--", lw=0.9)
    for _, r in valid_d[valid_d["rsid"].isin(["rs464138", "rs10774671"])].iterrows():
        xy_off = (-88, 16) if r["rsid"] == "rs464138" else (14, -18)
        ax.annotate(
            f"{r['gene_symbol']} ({r['rsid']})",
            (r["log2_abs_sv_ratio"], r["log2_abs_delta_linear_ratio"]),
            xytext=xy_off,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "lw": 0.75},
        )
    req_d = valid_d[valid_d["is_ifn_viral_reqtl_pip50"]]
    dil_n = int(((req_d["abs_score_stim"] < req_d["abs_score_ctrl"]) & (req_d["abs_delta_linear_stim"] > req_d["abs_delta_linear_ctrl"])).sum())
    comp_n = int((req_d["abs_score_stim"] < req_d["abs_score_ctrl"]).sum())
    ax.text(
        0.04,
        0.82,
        f"Upper-left = Sub-multiplicative dilution\n"
        f"(|raw_score| shrinks, |Δ_linear CPM| grows)\n"
        f"reQTLs diluted: {dil_n}/{comp_n} of compressed",
        transform=ax.transAxes,
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.set_xlabel("Log-Space Ratio  log2( |raw_score_stim| / |raw_score_ctrl| )")
    ax.set_ylabel("Linear-Space Ratio  log2( |Δ_CPM_stim| / |Δ_CPM_ctrl| )")
    ax.set_title("D. Sub-Multiplicative Dilution: Log-Space vs. Linear-Space Variant Δ")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle("Pilot 1 Phase 1: Monocyte Fine-Mapped Response-eQTL Propagation (n = 134 PIP ≥ 0.5 Variants)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = FIG_DIR / "fig3_reqtl_gradient_vs_score_variant.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig4() -> Path:
    cd14_npz = np.load(RAW_DIR / "ag2_phase0_cd14_embeddings.npz", allow_pickle=True)
    emb = cd14_npz["embeddings"].astype(np.float64)
    stim = cd14_npz["stim"].astype(str)
    donor = cd14_npz["donor"].astype(str)
    cd14_geom = json.loads((PHASE0_DIR / "phase0_cd14_geometry_full.json").read_text(encoding="utf-8"))
    k562_geom = json.loads((GEOM_DIR / "k562_encode_cells_geometry.json").read_text(encoding="utf-8"))
    k562_snr = pd.read_csv(GEOM_DIR / "k562_per_perturbation_snr.csv").sort_values("snr_vs_ntc_gem_dist", ascending=True)

    # Analytic SVD 2D projection (pure NumPy)
    emb_c = emb - emb.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(emb_c, full_matrices=False)
    coords = u[:, :2] * s[:2]
    var_exp = (s[:2] ** 2) / np.sum(s ** 2) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    # Panel A: Kang 2018 CD14+ colored by IFN-beta stimulus
    ax = axes[0]
    for s_val, color, lbl in [("ctrl", "#0072B2", "Control"), ("stim", "#D55E00", "IFN-β Stim")]:
        m = stim == s_val
        ax.scatter(coords[m, 0], coords[m, 1], s=5, alpha=0.35, color=color, label=f"{lbl} (n={m.sum()})", rasterized=True)
    vp = cd14_geom["variance_permanova"]
    sil = cd14_geom["silhouette"]
    ax.set_xlabel(f"SVD1 ({var_exp[0]:.1f}% var)")
    ax.set_ylabel(f"SVD2 ({var_exp[1]:.1f}% var)")
    ax.set_title("A. Kang 2018 CD14+ encode_cells: IFN-β Stimulus")
    ax.legend(frameon=False, markerscale=3.0, loc="upper right", fontsize=8.5)
    ax.text(
        0.04,
        0.04,
        f"PERMANOVA R² = {vp['r2_condition_marginal']:.3f} (partial {vp['partial_r2_condition_given_batch']:.3f})\n"
        f"PERMANOVA F = {vp['permanova_condition_given_batch_F']:.1f} (p={vp['permanova_condition_given_batch_p']:.3f})\n"
        f"Euclidean Silhouette = {sil['silhouette_condition_euclidean']:.3f}",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )

    # Panel B: Kang 2018 CD14+ colored by 8 human donors
    ax = axes[1]
    donors_sorted = sorted(np.unique(donor).tolist())
    cmap = plt.get_cmap("tab10")
    for idx_d, d_val in enumerate(donors_sorted):
        m = donor == d_val
        ax.scatter(coords[m, 0], coords[m, 1], s=5, alpha=0.35, color=cmap(idx_d), label=f"Donor {d_val}", rasterized=True)
    cd_snr = cd14_geom["centroid_displacement"]
    ax.set_xlabel(f"SVD1 ({var_exp[0]:.1f}% var)")
    ax.set_ylabel(f"SVD2 ({var_exp[1]:.1f}% var)")
    ax.set_title("B. Kang 2018 CD14+ encode_cells: 8 Human Donors")
    ax.legend(frameon=False, markerscale=3.0, ncol=2, loc="upper right", fontsize=7.5)
    ax.text(
        0.04,
        0.04,
        f"Donor PERMANOVA R² = {vp['r2_batch_marginal']:.3f} (partial {vp['partial_r2_batch_given_condition']:.3f})\n"
        f"Donor Silhouette = {sil['silhouette_batch_euclidean']:.3f}\n"
        f"Stim/Donor Centroid SNR = {cd_snr['centroid_displacement_snr']:.2f}x",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )

    # Panel C: Replogle K562 perturbation vs GEM-group SNR barplot
    ax = axes[2]
    colors_bar = ["#D55E00" if v >= 1.0 else "#999999" for v in k562_snr["snr_vs_ntc_gem_dist"]]
    ax.barh(k562_snr["perturbation"], k562_snr["snr_vs_ntc_gem_dist"], color=colors_bar, alpha=0.85)
    ax.axvline(1.0, color="black", ls="--", lw=1.1, label="SNR = 1.0 (batch parity)")
    ax.set_xlabel("Centroid SNR  ||Δ_perturbation||₂ / ||Δ_GEM_group||₂")
    ax.set_title("C. Replogle K562 CRISPRi: Perturbation vs. GEM-Group SNR")
    ax.text(
        0.48,
        0.10,
        f"n_cells = {k562_geom['n_cells']:,}\n"
        f"Mean SNR = {k562_geom['mean_pert_to_gem_snr']:.2f}x\n"
        f"Median SNR = {k562_geom['median_pert_to_gem_snr']:.2f}x",
        transform=ax.transAxes,
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.legend(frameon=False, fontsize=8.3, loc="lower right")

    fig.suptitle("AlphaGenome 2 Cell Encoder (encode_cells) Latent Geometry: Perturbation vs. Donor/Batch", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = FIG_DIR / "fig4_encode_cells_geometry_kang_k562.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = make_fig1()
    p2 = make_fig2()
    p3 = make_fig3()
    p4 = make_fig4()
    print("Generated all 4 Phase 1 figures:")
    for p in (p1, p2, p3, p4):
        print(f"  {p} ({p.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()

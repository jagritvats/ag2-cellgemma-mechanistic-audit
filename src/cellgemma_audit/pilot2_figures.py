r"""Publication-grade 300-DPI figure suite for Pilot 2 (CellGemma Mechanistic Audit &
Cross-Model AG2 Geometry):
  - Fig 6: results/figures/fig6_tahoe_smiles_vs_name.png
  - Fig 7: results/figures/fig7_k562_string_conflict_and_copy.png
  - Fig 8: results/figures/fig8_phase2_layerwise_rsa_cka_routing.png
  - Fig 9: results/figures/fig9_e1_decoder_bn0_calibration.png
  - Fig 10: results/figures/fig10_m1_anchor_and_s1_consensus.png

Pure matplotlib/numpy/pandas (zero sklearn, zero GPU).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
PHASE0_DIR = ROOT / "results" / "cellgemma_phase0"
STAGE_B_DIR = ROOT / "results" / "cellgemma_stage_b"
AG2_GEOM_DIR = ROOT / "results" / "ag2_geometry"
FIG_DIR = ROOT / "results" / "figures"

# Colorblind-safe Okabe-Ito palette
OKABE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "teal": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#777777",
    "dark": "#222222",
}

GLOBAL_ATTN_LAYERS = [5, 11, 17, 23, 29, 35, 41]


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# Figure 6: Tahoe SMILES vs Drug-Name Counterfactual Audit (D0-D3)
# ---------------------------------------------------------------------------


def make_fig6() -> Path:
    t_json = json.loads((STAGE_B_DIR / "tahoe_d0_d3_summary.json").read_text(encoding="utf-8"))
    t_csv = pd.read_csv(STAGE_B_DIR / "tahoe_d0_d3_summary.csv")
    dual = t_json["d2_swap_dual_scoring"]
    dual_df = pd.DataFrame(dual["per_drug"])

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.26, left=0.055, right=0.98, top=0.86, bottom=0.16)

    # --- Panel A: Grouped bar + strip plot for NDCG@100 and r_res (Named vs Code-Named) ---
    ax = axes[0]
    cats = [
        ("D0\n(Standard)", "D0", "self"),
        ("D1\n(SMILES-Only)", "D1", "self"),
        ("D2_swap\n(vs Name)", "D2_swap", "name"),
        ("D2_swap\n(vs SMILES)", "D2_swap", "smiles"),
        ("D3\n(100x Conc)", "D3", "self"),
    ]

    def _get_vals(arm: str, target_mode: str, tier: str, metric: str) -> np.ndarray:
        if target_mode == "self":
            sub = t_csv[(t_csv["arm"] == arm) & (t_csv["name_tier"] == tier)]
            col = "ndcg100" if metric == "ndcg" else "r_res_std"
            return sub[col].to_numpy(dtype=np.float64)
        sub = dual_df[dual_df["name_tier"] == tier]
        if target_mode == "name":
            col = "ndcg100_name" if metric == "ndcg" else "r_res_name"
        else:
            col = "ndcg100_smiles" if metric == "ndcg" else "r_res_smiles"
        return sub[col].to_numpy(dtype=np.float64)

    x = np.arange(len(cats))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    specs = [
        ("named_well_known", "ndcg", OKABE["blue"], 0.90, "Named (n=10): NDCG@100"),
        ("code_named", "ndcg", OKABE["sky"], 0.90, "Code-named (n=10): NDCG@100"),
        ("named_well_known", "r_res", OKABE["vermillion"], 0.88, "Named (n=10): r_res (std)"),
        ("code_named", "r_res", OKABE["orange"], 0.88, "Code-named (n=10): r_res (std)"),
    ]

    rng = np.random.default_rng(42)
    for off, (tier, metric, col, alpha, lbl) in zip(offsets, specs):
        means = []
        sems = []
        for idx_c, (_label, arm, tmode) in enumerate(cats):
            vals = _get_vals(arm, tmode, tier, metric)
            means.append(float(vals.mean()))
            sems.append(float(vals.std(ddof=1) / np.sqrt(len(vals))))
            jitter = rng.uniform(-0.04, 0.04, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx_c + off) + jitter,
                vals,
                s=11,
                color=OKABE["dark"],
                alpha=0.30,
                zorder=4,
                linewidths=0,
            )
        ax.bar(
            x + off,
            means,
            width=w * 0.92,
            yerr=sems,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            color=col,
            alpha=alpha,
            label=lbl,
            zorder=3,
        )

    ax.axhline(0.0, color="#333333", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.5)
    ax.set_ylabel("Score (mean ± SEM across drugs)")
    ax.set_ylim(-0.05, 1.06)
    ax.set_title("A. Tahoe Drug Counterfactuals: Named vs. Code-Named Tiers", fontweight="bold", loc="left")
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=7.4, columnspacing=0.9, handlelength=1.4)

    # Concise summary callout in Panel A (wide gap from legend)
    d0_d1_p = t_json["paired_contrasts_all_20"]["D0_minus_D1"]["ndcg100"]["wilcoxon_p"]
    d0_d3_p = t_json["paired_contrasts_all_20"]["D0_minus_D3"]["ndcg100"]["wilcoxon_p"]
    ax.text(
        0.015,
        0.97,
        f"D0 vs D1 (no name): NS (p={d0_d1_p:.2f})\n"
        f"D0 vs D3 (100× conc): p={d0_d3_p:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )

    # --- Panel B: D2_swap Per-Drug Conflict Scatter ---
    ax = axes[1]
    for tier, col, mk, lbl in [
        ("named_well_known", OKABE["blue"], "o", "Named clinical (10/10 SMILES)"),
        ("code_named", OKABE["vermillion"], "s", "Code-named (9/10 SMILES)"),
    ]:
        sub = dual_df[dual_df["name_tier"] == tier]
        ax.scatter(
            sub["jaccard50_to_D0_name"],
            sub["jaccard50_to_D0_smiles"],
            c=col,
            marker=mk,
            s=56,
            alpha=0.90,
            edgecolors="white",
            linewidths=0.6,
            label=lbl,
            zorder=4,
        )

    ax.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=0.9, zorder=2)
    ax.fill_between([0, 1], [0, 1], [1, 1], color=OKABE["blue"], alpha=0.05, zorder=1)

    # Non-overlapping callouts with clean leader lines where points cluster
    callout_specs = {
        "Bortezomib": ((0.08, 0.96), False),
        "Afatinib": ((0.16, 0.69), True),
        "Trametinib": ((0.09, 0.54), True),
        "Paclitaxel": ((0.46, 0.77), True),
        "BAY1125976": ((0.48, 0.93), True),
        "RMC-6236": ((0.48, 0.34), True),
    }
    for _, r in dual_df.iterrows():
        nm = str(r["drug_name_i"])
        if nm in callout_specs:
            (tx, ty), use_arrow = callout_specs[nm]
            px, py = float(r["jaccard50_to_D0_name"]), float(r["jaccard50_to_D0_smiles"])
            ax.annotate(
                nm,
                xy=(px, py),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7) if use_arrow else None,
                fontsize=7.6,
                color="#111111",
            )

    j_all = dual["all_20"]["jaccard50_name_vs_smiles"]
    n_sm = int(dual["all_20"]["n"] - dual["all_20"]["follows_name_by_jaccard50_count"])
    ax.text(
        0.97,
        0.04,
        f"SMILES dominates: {n_sm}/20 drugs\n"
        f"  (10/10 named clinical)\n"
        f"Mean J@50 vs SMILES: {j_all['mean_b']:.3f}\n"
        f"Mean J@50 vs Name:   {j_all['mean_a']:.3f}\n"
        f"Wilcoxon p = {j_all['wilcoxon_p']:.2e}",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.04)
    ax.set_xlabel(r"Signed Jaccard@50 to $D_0(\mathrm{Name}_i)$")
    ax.set_ylabel(r"Signed Jaccard@50 to $D_0(\mathrm{SMILES}_j)$")
    ax.set_title("B. In-Set Conflict Swap (D2_swap): SMILES Dominance", fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=7.6)

    out_path = FIG_DIR / "fig6_tahoe_smiles_vs_name.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Figure 7: K562 STRING-Context Conflict & Literal Copy-Rate Audit (C0-C3_swap)
# ---------------------------------------------------------------------------


def make_fig7() -> Path:
    k_json = json.loads((STAGE_B_DIR / "k562_c0_c3_summary.json").read_text(encoding="utf-8"))
    k_csv = pd.read_csv(STAGE_B_DIR / "k562_c0_c3_summary.csv")
    dual = k_json["c3_swap_dual_scoring"]
    dual_df = pd.DataFrame(dual["per_kd"])

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.30, 1.0, 0.92]})
    fig.subplots_adjust(wspace=0.28, left=0.05, right=0.985, top=0.87, bottom=0.17)

    # --- Panel A: K562 C0 / C1 / C2 / C3_swap (vs gene_i & vs swapped KG_j) ---
    ax = axes[0]
    cats = [
        ("C0\n(Full KG)", "C0", "self"),
        ("C1\n(Bare Sym)", "C1", "self"),
        ("C2\n(Masked)", "C2", "self"),
        ("C3_swap\n(vs Gene i)", "C3_swap", "sym"),
        ("C3_swap\n(vs KG j)", "C3_swap", "kg"),
    ]

    def _kvals(arm: str, mode: str, col_key: str) -> np.ndarray:
        if mode == "self":
            sub = k_csv[k_csv["arm"] == arm]
            return sub[col_key].to_numpy(dtype=np.float64)
        map_sym = {"ndcg100": "ndcg100_symbol", "p50": "p50_symbol", "r_res_bn0_meas": "r_res_symbol_bn0", "r_res_std_meas": "r_res_symbol_std"}
        map_kg = {"ndcg100": "ndcg100_kg", "p50": "p50_kg", "r_res_bn0_meas": "r_res_kg_bn0", "r_res_std_meas": "r_res_kg_std"}
        return dual_df[map_sym[col_key] if mode == "sym" else map_kg[col_key]].to_numpy(dtype=np.float64)

    x = np.arange(len(cats))
    w = 0.25
    metric_specs = [
        ("ndcg100", OKABE["blue"], "NDCG@100 (decoder-free)"),
        ("p50", OKABE["teal"], "Precision@50 (decoder-free)"),
        ("r_res_bn0_meas", OKABE["vermillion"], "r_res (bn0_mean decoded)"),
    ]
    for off, (mkey, col, lbl) in zip([-w, 0.0, w], metric_specs):
        means = []
        sems = []
        for _lbl, arm, mode in cats:
            v = _kvals(arm, mode, mkey)
            means.append(float(v.mean()))
            sems.append(float(v.std(ddof=1) / np.sqrt(len(v))))
        ax.bar(
            x + off,
            means,
            width=w * 0.90,
            yerr=sems,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            color=col,
            alpha=0.88,
            label=lbl,
            zorder=3,
        )

    ax.axhline(0.0, color="#333333", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.4)
    ax.set_ylabel("Score (mean ± SEM, n=20 K562 KDs)")
    ax.set_ylim(0.0, 0.98)
    ax.set_title("A. K562 STRING-Context Ablation (C0–C3_swap)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)

    p_c0_c1 = k_json["paired_contrasts"]["C0_minus_C1"]["ndcg100"]["wilcoxon_p"]
    p_c1_c2 = k_json["paired_contrasts"]["C1_minus_C2"]["r_res_std_meas"]["wilcoxon_p"]
    ax.text(
        0.02,
        0.96,
        f"C0→C1 drop: 20/20 KDs (p={p_c0_c1:.2e})\n"
        f"C1 vs C2 (masked graph): NS (r_res p={p_c1_c2:.2f})\n"
        f"C3_swap follows KG_j: 20/20 KDs",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.92),
    )

    # --- Panel B: C3_swap Per-KD Conflict Scatter ---
    ax = axes[1]
    ax.scatter(
        dual_df["jaccard50_to_C0_symbol"],
        dual_df["jaccard50_to_C0_kg"],
        c=OKABE["blue"],
        s=58,
        alpha=0.90,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )
    ax.plot([0, 0.9], [0, 0.9], color="#444444", linestyle="--", linewidth=0.9, zorder=2)
    ax.fill_between([0, 0.9], [0, 0.9], [0.9, 0.9], color=OKABE["blue"], alpha=0.05, zorder=1)

    kd_callouts = {
        "SUPT16H": (0.24, 0.80),
        "RPS6": (0.24, 0.72),
        "MED12": (0.24, 0.64),
        "EIF2S1": (0.18, 0.44),
        "AQR": (0.18, 0.36),
        "GATA1": (0.18, 0.28),
    }
    for _, r in dual_df.iterrows():
        g = str(r["gene_i_symbol"])
        if g in kd_callouts:
            tx, ty = kd_callouts[g]
            ax.annotate(
                f"{g}→{r['gene_j_kg']}",
                xy=(float(r["jaccard50_to_C0_symbol"]), float(r["jaccard50_to_C0_kg"])),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7),
                fontsize=7.3,
                color="#111111",
            )

    j_k = dual["summary"]["jaccard50_symbol_vs_kg"]
    ax.text(
        0.97,
        0.04,
        f"Swapped KG_j wins: 20/20 KDs\n"
        f"Mean J@50 vs KG_j:   {j_k['mean_b']:.3f}\n"
        f"Mean J@50 vs Gene_i: {j_k['mean_a']:.3f}\n"
        f"Wilcoxon p = {j_k['wilcoxon_p']:.2e}",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )
    ax.set_xlim(-0.02, 0.88)
    ax.set_ylim(-0.02, 0.88)
    ax.set_xlabel(r"Signed Jaccard@50 to $C_0(\mathrm{Gene}_i)$")
    ax.set_ylabel(r"Signed Jaccard@50 to $C_0(\mathrm{Swapped\ KG}_j)$")
    ax.set_title("B. Conflict Swap (C3_swap): 20/20 Follow KG", fontweight="bold", loc="left")

    # --- Panel C: Literal STRING Copy Rate vs Self-Prediction Flip ---
    ax = axes[2]
    c0_agg = k_json["aggregate_by_arm"]["C0"]
    c3_sum = dual["summary"]

    labels_c = [
        "C0 Copy\n(All Pred)",
        "C0 Copy\n(True DEGs)",
        "C0 Copy\n(False Pos)",
        "C3_swap\nSelf (Gene i)",
        "C3_swap\nSelf (KG j)",
    ]
    vals_c = [
        100.0 * float(c0_agg["copy_precision_own"]),
        100.0 * float(c0_agg["copy_rate_true_degs_own"]),
        100.0 * float(c0_agg["copy_rate_false_pos_own"]),
        100.0 * float(c3_sum["self_predicted_gene_i_rate"]),
        100.0 * float(c3_sum["self_predicted_gene_j_rate"]),
    ]
    cols_c = [OKABE["teal"], OKABE["sky"], OKABE["orange"], OKABE["gray"], OKABE["vermillion"]]

    xc = np.arange(len(labels_c))
    bars = ax.bar(xc, vals_c, width=0.62, color=cols_c, alpha=0.88, zorder=3)
    for b, v in zip(bars, vals_c):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"{v:.2f}%" if v < 10 else f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#222222",
        )
    ax.axvline(2.5, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=7.6)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 68)
    ax.text(
        0.04,
        0.95,
        "Not verbatim copying\n(STRING copy < 2.5%):\nsemantic KG identity\nflips self-target 15%→55%",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax.set_title("C. Verbatim Copy vs. Semantic Flip", fontweight="bold", loc="left")

    out_path = FIG_DIR / "fig7_k562_string_conflict_and_copy.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Figure 8: Phase 2 Layerwise Cross-Model RSA, Debiased CKA & Routing Audit
# ---------------------------------------------------------------------------


def make_fig8() -> Path:
    df_base = pd.read_csv(AG2_GEOM_DIR / "phase2_cellgemma_ag2_rsa.csv")
    df_route = pd.read_csv(AG2_GEOM_DIR / "phase2_routing_causal_audit.csv")
    df_all = pd.concat([df_base, df_route], ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.18, 1.05]})
    fig.subplots_adjust(wspace=0.27, left=0.05, right=0.985, top=0.80, bottom=0.15)

    curve_specs = [
        ("C0_target_last", "C0 target_last (Full KG)", OKABE["blue"], "-", 2.2),
        ("C1_pert_mean", "C1 pert_mean (Local sym)", OKABE["teal"], "--", 1.8),
        ("C1_late_only_target_last", "C1_late_only target_last", OKABE["vermillion"], "-", 2.1),
        ("C2_target_last", "C2 target_last (Masked)", OKABE["purple"], "-.", 1.5),
        ("C1_target_last", "C1 target_last (4k away)", OKABE["orange"], "-", 1.6),
        ("C1_pad_target_last", "C1_pad target_last", OKABE["gray"], ":", 1.6),
    ]

    # --- Panel A: Layerwise Mantel RSA Spearman ---
    ax = axes[0]
    for gl in GLOBAL_ATTN_LAYERS:
        ax.axvline(gl, color="#BBBBBB", linestyle=":", linewidth=0.9, alpha=0.85, zorder=1)
    ax.axvspan(4.5, 5.5, color="#FFD700", alpha=0.22, zorder=1)

    for combo, lbl, col, ls, lw in curve_specs:
        sub = df_all[df_all["combo"] == combo].sort_values("layer")
        ax.plot(sub["layer"], sub["rsa_spearman_r"], label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=3)

    ax.axhline(0.0, color="#333333", linewidth=0.7)
    ax.annotate(
        "Layer 5\n1st global attn",
        xy=(5, 0.55),
        xytext=(8.5, 0.87),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=7.6,
        color="#222222",
    )
    ax.set_xlim(0, 42)
    ax.set_ylim(-0.14, 0.96)
    ax.set_xlabel("CellGemma-E4B Layer (0 = embedding, 1–42 = decoder)")
    ax.set_ylabel("Mantel RSA Spearman r vs. AG2 Δz")
    ax.set_title("A. Layerwise Cross-Model RSA (Training-Free)", fontweight="bold", loc="left")

    # Shared clean horizontal legend above Panels A & B (zero overlap with curves!)
    handles_ab, labels_ab = ax.get_legend_handles_labels()
    fig.legend(
        handles_ab,
        labels_ab,
        loc="upper center",
        bbox_to_anchor=(0.36, 0.97),
        ncol=3,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.2,
    )

    # --- Panel B: Layerwise Debiased Linear CKA ---
    ax = axes[1]
    for gl in GLOBAL_ATTN_LAYERS:
        ax.axvline(gl, color="#BBBBBB", linestyle=":", linewidth=0.9, alpha=0.85, zorder=1)
    ax.axvspan(4.5, 5.5, color="#FFD700", alpha=0.22, zorder=1)

    for combo, lbl, col, ls, lw in curve_specs:
        sub = df_all[df_all["combo"] == combo].sort_values("layer")
        ax.plot(sub["layer"], sub["cka_debiased"], label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=3)

    ax.axhline(0.0, color="#333333", linewidth=0.7)
    ax.set_xlim(0, 42)
    ax.set_ylim(-0.12, 0.92)
    ax.set_xlabel("CellGemma-E4B Layer (dotted = global attn layers)")
    ax.set_ylabel("Debiased Linear CKA vs. AG2 Δz")
    ax.set_title("B. Layerwise Debiased Linear CKA", fontweight="bold", loc="left")

    # --- Panel C: 6-Condition Peak Alignment Summary + Causal Decomposition ---
    ax = axes[2]
    bar_order = [
        ("C0_target_last", "C0\n(Full KG)"),
        ("C1_pert_mean", "C1\npert_mean"),
        ("C1_late_only_target_last", "C1_late\n(Routing)"),
        ("C1_target_last", "C1\n(4k away)"),
        ("C2_target_last", "C2\n(Masked)"),
        ("C1_pad_target_last", "C1_pad\n(Length)"),
    ]

    peaks_rsa, peaks_cka, peaks_mknn = [], [], []
    for combo, _short in bar_order:
        sub = df_all[df_all["combo"] == combo]
        peaks_rsa.append(float(sub["rsa_spearman_r"].max()))
        peaks_cka.append(float(sub["cka_debiased"].max()))
        peaks_mknn.append(float(sub["mknn_5"].max()))

    xb = np.arange(len(bar_order))
    bw = 0.25
    ax.bar(xb - bw, peaks_rsa, width=bw * 0.9, color=OKABE["blue"], alpha=0.90, label="Peak RSA Spearman", zorder=3)
    ax.bar(xb, peaks_cka, width=bw * 0.9, color=OKABE["vermillion"], alpha=0.88, label="Peak Debiased CKA", zorder=3)
    ax.bar(xb + bw, peaks_mknn, width=bw * 0.9, color=OKABE["teal"], alpha=0.88, label="Peak mKNN@5", zorder=3)
    ax.axhline(5.0 / 19.0, color=OKABE["teal"], linestyle=":", linewidth=0.9, label="mKNN@5 null (0.263)")

    # Compute exact causal decomposition fractions directly from peaks
    r_c0, r_c1, r_late = peaks_rsa[0], peaks_rsa[3], peaks_rsa[2]
    c_c0, c_c1, c_late = peaks_cka[0], peaks_cka[3], peaks_cka[2]
    frac_route_rsa = 100.0 * (r_late - r_c1) / (r_c0 - r_c1)
    frac_kg_rsa = 100.0 * (r_c0 - r_late) / (r_c0 - r_c1)
    frac_route_cka = 100.0 * (c_late - c_c1) / (c_c0 - c_c1)
    frac_kg_cka = 100.0 * (c_c0 - c_late) / (c_c0 - c_c1)

    ax.text(
        0.98,
        0.96,
        f"Causal C1→C0 decomposition:\n"
        f"• Length/Topology:  ~0% (C1_pad/C2)\n"
        f"• Routing decay:    {frac_route_rsa:.0f}% RSA / {frac_route_cka:.0f}% CKA\n"
        f"• Real STRING KG:  {frac_kg_rsa:.0f}% RSA / {frac_kg_cka:.0f}% CKA",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )

    ax.set_xticks(xb)
    ax.set_xticklabels([b[1] for b in bar_order], fontsize=7.8)
    ax.set_ylabel("Peak Layer Alignment Score")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("C. Peak Alignment & 2-Factor Causal Split", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.72), fontsize=7.2)

    out_path = FIG_DIR / "fig8_phase2_layerwise_rsa_cka_routing.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Figure 9: E1 Decoder Clamp/Blunting, Plateau Decomposition & bn0 Calibration Guard
# ---------------------------------------------------------------------------


def make_fig9() -> Path:
    df_e1 = pd.read_csv(PHASE0_DIR / "decoder_e1_positive_bias.csv")
    plat = json.loads((PHASE0_DIR / "plateau_decomposition.json").read_text(encoding="utf-8"))
    cal_p0 = json.loads((PHASE0_DIR / "bn0_calibration_guard_phase0.json").read_text(encoding="utf-8"))
    t_sb = json.loads((STAGE_B_DIR / "tahoe_d0_d3_summary.json").read_text(encoding="utf-8"))
    k_sb = json.loads((STAGE_B_DIR / "k562_c0_c3_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.08, 0.95, 1.28]})
    fig.subplots_adjust(wspace=0.31, left=0.048, right=0.945, top=0.87, bottom=0.16)

    # --- Panel A: E1 Positive-Delta Baseline Curves (Rank 0: train_mean vs short_50) ---
    ax = axes[0]
    dec_specs = [
        ("tahoe", "Tahoe (41% low-ctrl blunt)", OKABE["vermillion"]),
        ("k562", "K562 (short_50 sign flip)", OKABE["blue"]),
        ("parse", "Parse (short_50 ctrl=0 drop)", OKABE["teal"]),
    ]
    for dec, lbl, col in dec_specs:
        sub_tm = df_e1[(df_e1["decoder"] == dec) & (df_e1["listlen_regime"] == "train_mean") & (df_e1["rank"] == 0)].sort_values("control_expression")
        sub_s50 = df_e1[(df_e1["decoder"] == dec) & (df_e1["listlen_regime"] == "short_50") & (df_e1["rank"] == 0)].sort_values("control_expression")
        ax.plot(sub_tm["control_expression"], sub_tm["clamped_delta"], color=col, linestyle="-", linewidth=2.0, label=f"{lbl} [train_mean]")
        ax.plot(sub_s50["control_expression"], sub_s50["clamped_delta"], color=col, linestyle="--", linewidth=1.6, alpha=0.85, label=f"{dec} [short_50]")

    ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle=":")
    ax.annotate(
        "K562 short_50\n≤0 collapse!",
        xy=(0.2, -0.005),
        xytext=(1.6, -0.35),
        arrowprops=dict(arrowstyle="->", color=OKABE["blue"], lw=1.0),
        fontsize=7.6,
        color=OKABE["blue"],
        fontweight="bold",
    )
    ax.set_xlabel("Baseline control_expression (log1p)")
    ax.set_ylabel("Predicted positive residual Δ (Rank 0, is_up=1)")
    ax.set_xlim(-0.1, 6.1)
    ax.set_ylim(-0.48, 2.95)
    ax.set_title("A. E1 Decoder Positive-Δ Baseline Bias", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.9, ncol=1)

    # --- Panel B: 256 -> 2048 Token Plateau Additive Decomposition ---
    ax = axes[1]
    k_res = plat["aggregate_by_dataset"]["k562"]["decomposition_256_to_2048"]["r_res_measured"]
    t_pred = plat["aggregate_by_dataset"]["tahoe"]["decomposition_256_to_2048"]["r_pred_measured"]
    t_res = plat["aggregate_by_dataset"]["tahoe"]["decomposition_256_to_2048"]["r_res_measured"]

    p_labels = ["K562\nr_res", "Tahoe\nr_pred", "Tahoe\nr_res"]
    bn0_pcts = [
        float(k_res["bn0_amplitude_pct_of_total"]),
        float(t_pred["bn0_amplitude_pct_of_total"]),
        float(t_res["bn0_amplitude_pct_of_total"]),
    ]
    tail_pcts = [
        float(k_res["tail_gene_pct_of_total"]),
        float(t_pred["tail_gene_pct_of_total"]),
        float(t_res["tail_gene_pct_of_total"]),
    ]
    tot_gains = [
        float(k_res["total_gain_256_to_2048"]),
        float(t_pred["total_gain_256_to_2048"]),
        float(t_res["total_gain_256_to_2048"]),
    ]

    xp = np.arange(len(p_labels))
    ax.bar(xp, bn0_pcts, width=0.55, color=OKABE["vermillion"], alpha=0.88, label="bn0 amplitude un-blunting")
    ax.bar(xp, tail_pcts, width=0.55, bottom=bn0_pcts, color=OKABE["blue"], alpha=0.88, label="Genuine tail genes (tok 257–2048)")

    for i, (bp, tp, tg) in enumerate(zip(bn0_pcts, tail_pcts, tot_gains)):
        if bp >= 15:
            ax.text(i, bp / 2, f"{bp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if tp >= 15:
            ax.text(i, bp + tp / 2, f"{tp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        ax.text(i, 102.5, f"Δ={tg:+.3f}", ha="center", va="bottom", color="#222222", fontsize=8.0, fontweight="bold")

    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels, fontsize=8.5)
    ax.set_ylabel("Share of 256→2048 Gain (%)")
    ax.set_ylim(0, 134)
    ax.set_title("B. 256→2048 Plateau Decomposition", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper center", fontsize=7.6)

    # --- Panel C: Calibration / MSE Guard (RMSE & OLS Calibration Slope, Strong vs Weak) ---
    ax = axes[2]
    groups = [
        ("P0 K562\nStrong", cal_p0["phase0_smoke_20_perturbations"]["k562"]["budgets"]["512"]["strata"]["top_half_strong_by_true_delta_l2"]),
        ("P0 K562\nWeak", cal_p0["phase0_smoke_20_perturbations"]["k562"]["budgets"]["512"]["strata"]["bottom_half_weak_by_true_delta_l2"]),
        ("SB K562\nStrong", k_sb["calibration_guard_standard_vs_bn0_mean"]["C0"]["strata"]["top_half_strong_by_true_delta_l2"]),
        ("SB K562\nWeak", k_sb["calibration_guard_standard_vs_bn0_mean"]["C0"]["strata"]["bottom_half_weak_by_true_delta_l2"]),
        ("SB Tahoe\nStrong", t_sb["calibration_guard_standard_vs_bn0_mean"]["D0"]["strata"]["top_half_strong_by_true_delta_l2"]),
        ("SB Tahoe\nWeak", t_sb["calibration_guard_standard_vs_bn0_mean"]["D0"]["strata"]["bottom_half_weak_by_true_delta_l2"]),
    ]

    xg = np.arange(len(groups))
    rmse_std = [float(g[1]["delta"]["rmse"]["standard"]["mean"]) for g in groups]
    rmse_bn0 = [float(g[1]["delta"]["rmse"]["bn0_mean"]["mean"]) for g in groups]
    slope_std = [float(g[1]["delta"]["slope_true_on_pred"]["standard"]["mean"]) for g in groups]
    slope_bn0 = [float(g[1]["delta"]["slope_true_on_pred"]["bn0_mean"]["mean"]) for g in groups]

    bw = 0.34
    ax.bar(xg - bw / 2, rmse_std, width=bw, color=OKABE["gray"], alpha=0.82, label="RMSE: standard decoder", zorder=3)
    ax.bar(xg + bw / 2, rmse_bn0, width=bw, color=OKABE["blue"], alpha=0.88, label="RMSE: bn0_mean override", zorder=3)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax.set_ylabel("Mean Δ RMSE (bars, lower = better)")
    ax.set_ylim(0.0, max(max(rmse_std), max(rmse_bn0)) * 1.48)

    # Twin axis for OLS calibration slope (1.0 = ideal)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xg - bw / 2, slope_std, "o--", color="#444444", markersize=5, linewidth=1.1, label="Cal. slope (std)")
    ax2.plot(xg + bw / 2, slope_bn0, "s-", color=OKABE["vermillion"], markersize=5.5, linewidth=1.4, label="Cal. slope (bn0_mean)")
    ax2.axhline(1.0, color=OKABE["vermillion"], linestyle=":", linewidth=0.9, alpha=0.75)
    ax2.set_ylabel("OLS Calibration Slope (1.0 = ideal)", color=OKABE["vermillion"])
    ax2.tick_params(axis="y", labelcolor=OKABE["vermillion"])
    ax2.set_ylim(0.0, max(max(slope_std), max(slope_bn0), 1.3) * 1.32)

    # Highlight weak K562 RMSE jump cleanly without overlapping dashed slope line
    ax.annotate(
        "Weak K562\n+47% RMSE",
        xy=(1 + bw / 2, rmse_bn0[1]),
        xytext=(0.70, rmse_bn0[1] + 0.052),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=OKABE["vermillion"], lw=0.9),
        fontsize=7.1,
        color=OKABE["vermillion"],
        fontweight="bold",
    )

    # Combine legends cleanly at top
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=6.9, ncol=2)
    ax.set_title("C. Calibration / MSE Guard (Strong vs. Weak)", fontweight="bold", loc="left")

    out_path = FIG_DIR / "fig9_e1_decoder_bn0_calibration.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Figure 10: M1 Mean-Shift Anchor Perturbation & S1 Multi-Seed Consensus
# ---------------------------------------------------------------------------


def make_fig10() -> Path:
    m1 = json.loads((STAGE_B_DIR / "m1_anchor_summary.json").read_text(encoding="utf-8"))
    s1 = json.loads((STAGE_B_DIR / "s1_stochasticity_summary.json").read_text(encoding="utf-8"))
    m1_df = pd.DataFrame(m1["per_item_arm_rows"])
    s1_df = pd.DataFrame(s1["per_item_rows"])

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.18, 1.0]})
    fig.subplots_adjust(wspace=0.28, left=0.05, right=0.985, top=0.86, bottom=0.16)

    # --- Panel A: M1 Mean-Shift Anchor Perturbation (Tahoe n=10 & K562 n=10) ---
    ax = axes[0]
    arms = ["M0", "M1_zero", "M1_shuffle"]
    arm_labels = ["M0\n(Standard)", "M1_zero\n(Mean=Source)", "M1_shuffle\n(Permuted)"]
    x = np.arange(len(arms))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    bar_specs = [
        ("k562", "ndcg100_vs_resid", OKABE["blue"], "K562 (n=10): vs true_resid"),
        ("k562", "ndcg100_vs_delta", OKABE["sky"], "K562 (n=10): vs raw true_delta"),
        ("tahoe", "ndcg100_vs_resid", OKABE["vermillion"], "Tahoe (n=10): vs true_resid"),
        ("tahoe", "ndcg100_vs_delta", OKABE["orange"], "Tahoe (n=10): vs raw true_delta"),
    ]
    for off, (ds, col_name, col, lbl) in zip(offsets, bar_specs):
        means = []
        sems = []
        for arm in arms:
            vals = m1_df[(m1_df["dataset"] == ds) & (m1_df["arm"] == arm)][col_name].to_numpy(dtype=np.float64)
            means.append(float(vals.mean()))
            sems.append(float(vals.std(ddof=1) / np.sqrt(len(vals))))
        ax.bar(
            x + off,
            means,
            width=w * 0.90,
            yerr=sems,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            color=col,
            alpha=0.90,
            label=lbl,
            zorder=3,
        )

    c_zero = m1["paired_contrasts_all_20"]["M0_minus_M1_zero"]
    c_zero_k = m1["paired_contrasts_k562_10"]["M0_minus_M1_zero"]
    c_shuf = m1["paired_contrasts_all_20"]["M0_minus_M1_shuffle"]
    n_shift_delta = int(round((1.0 - float(c_zero["ndcg100_vs_delta"]["frac_a_gt_b"])) * 20))
    ax.text(
        0.98,
        0.97,
        f"M1_zero → raw true_delta shift:\n"
        f"  {n_shift_delta}/20 gain (p={c_zero['ndcg100_vs_delta']['wilcoxon_p']:.4f}; K562 p={c_zero_k['ndcg100_vs_delta']['wilcoxon_p']:.4f})\n"
        f"M1_shuffle poisons subtraction:\n"
        f"  ΔNDCG = {-c_shuf['ndcg100_vs_resid']['mean_diff_a_minus_b']:+.3f} (p={c_shuf['ndcg100_vs_resid']['wilcoxon_p']:.2e})",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.4)
    ax.set_ylabel("Decoder-Free NDCG@100 (mean ± SEM)")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("A. M1 Mean-Shift Anchor Perturbation", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=7.0)

    # --- Panel B: S1 Greedy vs Single Seed vs Borda vs MeanDelta Consensus ---
    ax = axes[1]
    methods = [
        ("Greedy\n(t=0.0)", "greedy_r_pred_std", "greedy_r_pred_bn0", None, None),
        ("Single Seed\n(t=0.7)", "seed_r_pred_std_mean", "seed_r_pred_bn0_mean", "seed_r_pred_std_sd", "seed_r_pred_bn0_sd"),
        ("Borda\n5-Seed", "borda_r_pred_std", "borda_r_pred_bn0", None, None),
        ("MeanDelta\n5-Seed", "mean_delta_cons_r_pred_std", "mean_delta_cons_r_pred_bn0", None, None),
    ]
    xm = np.arange(len(methods))
    wm = 0.19
    moffs = [-1.5 * wm, -0.5 * wm, 0.5 * wm, 1.5 * wm]
    m_specs = [
        ("k562", "std", OKABE["sky"], "K562 (n=5): r_pred (std)"),
        ("k562", "bn0", OKABE["blue"], "K562 (n=5): r_pred (bn0_mean)"),
        ("tahoe", "std", OKABE["orange"], "Tahoe (n=5): r_pred (std)"),
        ("tahoe", "bn0", OKABE["vermillion"], "Tahoe (n=5): r_pred (bn0_mean)"),
    ]
    for off, (ds, mode, col, lbl) in zip(moffs, m_specs):
        sub = s1_df[s1_df["dataset"] == ds]
        vals = []
        errs = []
        for _mlbl, c_std, c_bn0, sd_std, sd_bn0 in methods:
            c_use = c_std if mode == "std" else c_bn0
            sd_use = sd_std if mode == "std" else sd_bn0
            vals.append(float(sub[c_use].mean()))
            # Show mean within-perturbation seed SD on Single Seed bar; none on deterministic methods
            errs.append(float(sub[sd_use].mean()) if sd_use is not None else 0.0)
        bars = ax.bar(
            xm + off,
            vals,
            width=wm * 0.90,
            yerr=[e if e > 0 else np.nan for e in errs] if any(e > 0 for e in errs) else None,
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#111111"},
            color=col,
            alpha=0.90,
            label=lbl,
            zorder=3,
        )
        # Annotate MeanDelta 5-Seed top values cleanly
        ax.text(
            bars[-1].get_x() + bars[-1].get_width() / 2,
            vals[-1] + 0.014,
            f"{vals[-1]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#222222",
        )

    all10 = s1["aggregate_all_10"]
    d_rp_bn0 = float(all10["mean_delta_cons_r_pred_bn0"] - all10["greedy_r_pred_bn0"])
    d_rr_bn0 = float(all10["mean_delta_cons_r_res_bn0"] - all10["greedy_r_res_bn0"])
    n_wins = int((s1_df["mean_delta_cons_r_pred_bn0"] > s1_df["greedy_r_pred_bn0"]).sum())
    ax.text(
        0.02,
        0.97,
        f"MeanDelta 5-Seed vs Greedy (t=0.0):\n"
        f"  {n_wins}/10 unanimous win\n"
        f"  +{d_rp_bn0:.3f} r_pred_bn0 | +{d_rr_bn0:.3f} r_res_bn0",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F7F7", edgecolor="#CCCCCC", alpha=0.94),
    )

    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in methods], fontsize=8.3)
    ax.set_ylabel("Decoded Pearson Δ (r_pred, mean across items)")
    ax.set_ylim(0.0, 0.94)
    ax.set_title("B. S1 Sampling Variance vs. 5-Seed Consensus", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=7.0)

    # --- Panel C: Pairwise Seed J@50 vs MeanDelta 5-Seed Gain over Greedy ---
    ax = axes[2]
    s1_df = s1_df.copy()
    s1_df["gain_vs_greedy_bn0"] = s1_df["mean_delta_cons_r_pred_bn0"] - s1_df["greedy_r_pred_bn0"]

    for ds, col, mk, lbl in [
        ("k562", OKABE["blue"], "o", f"K562 (mean J@50={s1['aggregate_k562_5']['pairwise_seed_j50_mean']:.3f})"),
        ("tahoe", OKABE["vermillion"], "s", f"Tahoe (mean J@50={s1['aggregate_tahoe_5']['pairwise_seed_j50_mean']:.3f})"),
    ]:
        sub = s1_df[s1_df["dataset"] == ds]
        ax.scatter(
            sub["pairwise_seed_j50_mean"],
            sub["gain_vs_greedy_bn0"],
            c=col,
            marker=mk,
            s=62,
            alpha=0.90,
            edgecolors="white",
            linewidths=0.6,
            label=lbl,
            zorder=4,
        )

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)

    # Clean non-overlapping callouts for headline items
    s1_callouts = {
        "MED12": (0.24, 0.096),
        "GATA1": (0.32, 0.082),
        "Bortezomib": (0.35, 0.068),
        "Afatinib": (0.47, 0.058),
        "AQR": (0.48, 0.044),
        "EIF2S1": (0.50, 0.032),
        "TAK-901": (0.48, 0.007),
    }
    for _, r in s1_df.iterrows():
        nm = str(r["name"])
        if nm in s1_callouts:
            tx, ty = s1_callouts[nm]
            px, py = float(r["pairwise_seed_j50_mean"]), float(r["gain_vs_greedy_bn0"])
            ax.annotate(
                f"{nm} ({py:+.3f})",
                xy=(px, py),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7),
                fontsize=7.2,
                color="#111111",
            )

    ax.set_xlim(0.15, 0.65)
    ax.set_ylim(-0.005, 0.112)
    ax.set_xlabel("Pairwise Seed-to-Seed Signed Jaccard@50 (t=0.7)")
    ax.set_ylabel("MeanDelta 5-Seed Gain vs. Greedy (Δr_pred_bn0)")
    ax.set_title("C. Lower Seed Stability → Larger Consensus Gain", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=7.4)

    out_path = FIG_DIR / "fig10_m1_anchor_and_s1_consensus.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    set_pub_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()


if __name__ == "__main__":
    main()

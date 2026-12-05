"""Programmatic numerical verification for Pilot 1 manuscript.

Loads all 12 ground-truth result artifacts under D:/dev/research/ag2_cellgemma/results/
and asserts that every headline metric, sample size, correlation, AUROC, ratio,
Fisher exact OR/p-value, and Supplementary Table S1 row in manuscript.tex
(and manuscript.md when present) matches the exact artifact to printed precision.

Strictly training-free; zero AlphaGenome 2 API calls.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEX_PATH = pathlib.Path(__file__).resolve().parent / "manuscript.tex"
MD_PATH = pathlib.Path(__file__).resolve().parent / "manuscript.md"


class Verifier:
    def __init__(self, tex: str, md: str | None = None) -> None:
        self.tex = tex
        self.md = md
        self.passed = 0
        self.failures: list[str] = []

    def check_substr(self, label: str, expected_tex: str, expected_md: str | None = None) -> None:
        ok_tex = expected_tex in self.tex
        ok_md = True
        if self.md is not None:
            needle_md = expected_md if expected_md is not None else expected_tex
            ok_md = needle_md in self.md
        if ok_tex and ok_md:
            self.passed += 1
        else:
            msg = f"FAIL [{label}]: expected_tex={expected_tex!r} (found={ok_tex})"
            if self.md is not None:
                needle_md = expected_md if expected_md is not None else expected_tex
                msg += f", expected_md={needle_md!r} (found={ok_md})"
            self.failures.append(msg)

    def check_val(self, label: str, val: float, fmt: str, tex_prefix: str = "", md_prefix: str | None = None) -> None:
        s = format(val, fmt)
        self.check_substr(label, f"{tex_prefix}{s}", f"{md_prefix if md_prefix is not None else tex_prefix}{s}")

    def check_sci(self, label: str, val: float, digits: int = 2) -> None:
        """Verify scientific notation like 4.52\\times 10^{-245} in TeX and 4.52×10^-245 / 4.52e-245 in MD."""
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0**exp)
        mant_s = f"{mant:.{digits}f}"
        if float(mant_s) >= 10.0:
            mant /= 10.0
            exp += 1
            mant_s = f"{mant:.{digits}f}"
        tex_s = f"{mant_s}\\times 10^{{{exp}}}"
        md_candidates = [
            f"{mant_s}×10^{exp}",
            f"{mant_s}×10^{{{exp}}}",
            f"{mant_s}e{exp}",
            f"{mant_s}×10<sup>{exp}</sup>",
        ]
        ok_tex = tex_s in self.tex
        ok_md = True if self.md is None else any(c in self.md for c in md_candidates)
        if ok_tex and ok_md:
            self.passed += 1
        else:
            self.failures.append(
                f"FAIL [{label}]: val={val:.4e}, tex={tex_s!r} (found={ok_tex}), md_found={ok_md}"
            )


def load_json(rel: str) -> Any:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def main() -> int:
    tex = TEX_PATH.read_text(encoding="utf-8")
    md = MD_PATH.read_text(encoding="utf-8") if MD_PATH.exists() else None
    v = Verifier(tex, md)

    # 1. GSE96583 split audit
    split = load_json("ag2_phase0/gse96583_split_audit.json")
    v.check_substr("n_total_aligned_cells", f"{split['n_total_aligned_cells']:,}".replace(",", "{,}"), f"{split['n_total_aligned_cells']:,}")
    v.check_substr("n_total_singlets", f"{split['n_total_singlets']:,}".replace(",", "{,}"), f"{split['n_total_singlets']:,}")
    v.check_substr("n_cd14_singlets_total", f"{split['n_cd14_singlets_total']:,}".replace(",", "{,}"), f"{split['n_cd14_singlets_total']:,}")
    v.check_substr("n_cd14_ctrl_total", f"{split['n_cd14_ctrl_total']:,}".replace(",", "{,}"), f"{split['n_cd14_ctrl_total']:,}")
    v.check_substr("n_cd14_stim_total", f"{split['n_cd14_stim_total']:,}".replace(",", "{,}"), f"{split['n_cd14_stim_total']:,}")
    v.check_substr("n_eval_ctrl", f"{split['n_eval_ctrl']:,}".replace(",", "{,}"), f"{split['n_eval_ctrl']:,}")
    v.check_substr("n_eval_stim", f"{split['n_eval_stim']:,}".replace(",", "{,}"), f"{split['n_eval_stim']:,}")
    assert split["n_cond_ctrl"] == 256 and split["n_cond_stim"] == 256

    # 2. Gradient gauge audit
    gauge = load_json("ag2_phase1/gradient_gauge_audit.json")
    assert gauge["api_tensor_shape"] == [131072, 4]
    nnz_1 = int(gauge["nnz_channels_per_bp_counts"]["1"])
    nnz_0 = int(gauge["nnz_channels_per_bp_counts"]["0"])
    v.check_substr("gauge_nnz1", f"{nnz_1:,}".replace(",", "{,}"), f"{nnz_1:,}")
    v.check_substr("gauge_nnz0", str(nnz_0))
    ch_match = gauge["channel_order_verification"]["mapping_matches"]["ACGT"]
    v.check_substr("gauge_acgt_matches", ch_match)

    # 3. 256-cell resampling noise floor
    nf = pd.read_csv(RESULTS / "ag2_phase1/noise_floor_5isgs.csv")
    same = nf[nf["comparison"].isin(["ctrl_A_vs_ctrl_B", "stim_A_vs_stim_B"])]
    cross = nf[nf["comparison"].isin(["ctrl_A_vs_stim_A", "ctrl_B_vs_stim_B"])]
    assert len(same) == 10 and len(cross) == 10
    med_cos_same = float(same["cos_full_signed"].median())
    min_cos_same = float(same["cos_full_signed"].min())
    med_1mcos_same = float((1.0 - same["cos_full_signed"]).median())
    med_cos_cross = float(cross["cos_full_signed"].median())
    med_1mcos_cross = float((1.0 - cross["cos_full_signed"]).median())
    snr_med_1mcos = med_1mcos_cross / med_1mcos_same
    snr_mean_1mcos = float((1.0 - cross["cos_full_signed"]).mean() / (1.0 - same["cos_full_signed"]).mean())
    snr_rewire = float((1.0 - cross["cos_full_signed"] ** 2).median() / (1.0 - same["cos_full_signed"] ** 2).median())
    med_dscalar_same = float(same["delta_scalar_score"].abs().median())
    med_dscalar_cross = float(cross["delta_scalar_score"].abs().median())
    snr_dscalar = med_dscalar_cross / med_dscalar_same
    v.check_val("nf_same_cos_med", med_cos_same, ".4f")
    v.check_val("nf_same_cos_min", min_cos_same, ".4f")
    v.check_val("nf_same_1mcos_med", med_1mcos_same, ".5f")
    v.check_val("nf_cross_cos_med", med_cos_cross, ".4f")
    v.check_val("nf_cross_1mcos_med", med_1mcos_cross, ".4f")
    v.check_val("nf_snr_med_1mcos", snr_med_1mcos, ".1f")
    v.check_val("nf_snr_mean_1mcos", snr_mean_1mcos, ".1f")
    v.check_val("nf_snr_rewire", snr_rewire, ".1f")
    v.check_val("nf_dscalar_same", med_dscalar_same, ".4f")
    v.check_val("nf_dscalar_cross", med_dscalar_cross, ".4f")
    v.check_val("nf_snr_dscalar", snr_dscalar, ".1f")

    # 4. Natural-log transform proof (MX1 rs464138)
    stv = load_json("ag2_phase1/score_transform_verification.json")
    c_ctrl = stv["conditions"]["ctrl"]
    c_stim = stv["conditions"]["stim"]
    v.check_val("stv_ctrl_ln_ref", c_ctrl["ln_y_ref"], ".3f")
    v.check_val("stv_stim_ln_ref", c_stim["ln_y_ref"], ".3f")
    v.check_val("stv_ctrl_sv", c_ctrl["score_variant_raw_score"], ".6f")
    v.check_val("stv_stim_sv", c_stim["score_variant_raw_score"], ".6f")
    v.check_val("stv_dlin_ratio", abs(c_stim["linear_delta_cpm"] / c_ctrl["linear_delta_cpm"]), ".2f")
    v.check_val("stv_baseline_ratio", c_stim["y_ref_cpm"] / c_ctrl["y_ref_cpm"], ".2f")

    # 5. Phase 1 summary (Arms A, B, C, D + compression + eQTL propagation)
    p1 = load_json("ag2_phase1/phase1_summary.json")
    assert p1["tos_compliance"]["training_free_statistics_only"] is True
    assert p1["tos_compliance"]["zero_fitted_ml_models_on_ag2_outputs"] is True

    lscA = p1["log_space_compression"]["A"]
    gsA = lscA["group_summaries"]
    v.check_val("armA_isg_dscalar", gsA["isg_up"]["delta_scalar_score_median"], ".3f")
    v.check_val("armA_isg_l2", gsA["isg_up"]["full_l2_ratio_median"], ".3f")
    v.check_val("armA_isg_cos", gsA["isg_up"]["full_cos_signed_median"], ".3f")
    v.check_val("armA_isg_rewire_pct", gsA["isg_up"]["full_rewire_energy_frac_median"] * 100.0, ".1f")
    v.check_val("armA_isg_prox_rewire_pct", gsA["isg_up"]["prox_rewire_energy_frac_median"] * 100.0, ".1f")
    v.check_val("armA_isg_dist_rewire_pct", gsA["isg_up"]["dist_rewire_energy_frac_median"] * 100.0, ".1f")
    v.check_val("armA_extra_l2", gsA["reqtl_extra"]["full_l2_ratio_median"], ".3f")
    v.check_val("armA_extra_rewire_pct", gsA["reqtl_extra"]["full_rewire_energy_frac_median"] * 100.0, ".1f")
    v.check_val("armA_const_l2", gsA["constitutive_ctrl"]["full_l2_ratio_median"], ".3f")
    v.check_val("armA_const_cos", gsA["constitutive_ctrl"]["full_cos_signed_median"], ".3f")
    v.check_val("armA_const_rewire_pct", gsA["constitutive_ctrl"]["full_rewire_energy_frac_median"] * 100.0, ".1f")
    v.check_val("armA_down_l2", gsA["downregulated"]["full_l2_ratio_median"], ".3f")
    v.check_val("armA_down_rewire_pct", gsA["downregulated"]["full_rewire_energy_frac_median"] * 100.0, ".1f")

    ccA = lscA["compression_correlations"]
    v.check_val("armA_comp_rho", ccA["delta_scalar_score"]["spearman_rho"], ".3f")
    v.check_sci("armA_comp_p", ccA["delta_scalar_score"]["spearman_p"], 2)
    v.check_val("armA_comp_pearson", ccA["delta_scalar_score"]["pearson_r"], ".3f")
    v.check_val("armA_comp_c10_rho", ccA["pred_log2_ratio_cpm_c10"]["spearman_rho"], ".3f")
    v.check_sci("armA_comp_c10_p", ccA["pred_log2_ratio_cpm_c10"]["spearman_p"], 2)

    symA = lscA["symmetry_test_vs_unity"]
    v.check_sci("armA_isg_wilcox_p", symA["isg_up"]["wilcoxon_vs_1_p"], 2)
    v.check_val("armA_const_wilcox_p", symA["constitutive_ctrl"]["wilcoxon_vs_1_p"], ".3f")
    v.check_val("armA_down_wilcox_p", symA["downregulated"]["wilcoxon_vs_1_p"], ".3f")

    # Arm B, C, D cross-arm comparisons
    ab = p1["cross_arm_comparisons"]["A_vs_B"]
    v.check_val("armB_dscalar_rho", ab["delta_scalar_score"]["spearman_rho"], ".3f")
    v.check_sci("armB_dscalar_p", ab["delta_scalar_score"]["spearman_p"], 2)
    v.check_val("armB_cos_rho", ab["full_cos_signed"]["spearman_rho"], ".3f")
    v.check_sci("armB_cos_p", ab["full_cos_signed"]["spearman_p"], 2)
    lscB = p1["log_space_compression"]["B"]
    v.check_val("armB_down_l2", lscB["group_summaries"]["downregulated"]["full_l2_ratio_median"], ".3f")
    v.check_val("armB_down_wilcox_p", lscB["symmetry_test_vs_unity"]["downregulated"]["wilcoxon_vs_1_p"], ".4f")
    v.check_val("armB_comp_rho", lscB["compression_correlations"]["delta_scalar_score"]["spearman_rho"], ".3f")

    ac = p1["cross_arm_comparisons"]["A_vs_C"]
    v.check_val("armC_dscalar_rho", ac["delta_scalar_score"]["spearman_rho"], ".3f")
    v.check_val("armC_cos_rho", ac["full_cos_signed"]["spearman_rho"], ".3f")
    lscC = p1["log_space_compression"]["C"]
    v.check_val("armC_isg_l2", lscC["group_summaries"]["isg_up"]["full_l2_ratio_median"], ".3f")
    v.check_val("armC_down_l2", lscC["group_summaries"]["downregulated"]["full_l2_ratio_median"], ".3f")
    v.check_val("armC_comp_rho", lscC["compression_correlations"]["delta_scalar_score"]["spearman_rho"], ".3f")

    ad1 = p1["cross_arm_comparisons"]["A_vs_D_donor_1015"]
    ad2 = p1["cross_arm_comparisons"]["A_vs_D_donor_1256"]
    v.check_val("armD1015_dscalar_rho", ad1["delta_scalar_score"]["spearman_rho"], ".3f")
    v.check_val("armD1015_cos_rho", ad1["full_cos_signed"]["spearman_rho"], ".3f")
    v.check_val("armD1256_dscalar_rho", ad2["delta_scalar_score"]["spearman_rho"], ".3f")
    v.check_val("armD1256_cos_rho", ad2["full_cos_signed"]["spearman_rho"], ".3f")

    # 6. Motif enrichment CSV (Arm A, B, C)
    mot = pd.read_csv(RESULTS / "ag2_phase1/phase1_motif_enrichment.csv")

    def get_motif(arm: str, stratum: str, region: str, diff_mode: str, tf: str) -> pd.Series:
        sub = mot[
            (mot["arm"] == arm)
            & (mot["stratum"] == stratum)
            & (mot["region"] == region)
            & (mot["signal_kind"] == "abs")
            & (mot["diff_mode"] == diff_mode)
            & (mot["tf_label"] == tf)
        ]
        assert len(sub) == 1, f"Expected 1 row for {(arm, stratum, region, diff_mode, tf)}, got {len(sub)}"
        return sub.iloc[0]

    for tf in ["IRF9", "IRF7", "STAT1::STAT2", "IRF1", "IRF3", "STAT1", "STAT2", "CEBPA", "SPI1", "CTCF", "SP1"]:
        row = get_motif("A", "isg_up", "distal_gt_2kb", "norm_diff", tf)
        v.check_val(f"armA_dist_{tf}_auroc", float(row["auroc_grad_on_hits"]), ".3f")
        if tf in ["IRF9", "IRF7", "STAT1::STAT2", "IRF1", "IRF3", "STAT1", "STAT2"]:
            v.check_sci(f"armA_dist_{tf}_p", float(row["mwu_p_greater"]), 2)
    v.check_val("armB_dist_IRF9", float(get_motif("B", "isg_up", "distal_gt_2kb", "norm_diff", "IRF9")["auroc_grad_on_hits"]), ".3f")
    v.check_val("armB_prox_IRF7", float(get_motif("B", "isg_up", "proximal_2kb", "norm_diff", "IRF7")["auroc_grad_on_hits"]), ".3f")
    v.check_val("armC_dist_IRF9", float(get_motif("C", "isg_up", "distal_gt_2kb", "norm_diff", "IRF9")["auroc_grad_on_hits"]), ".3f")

    # 7. Response-eQTL propagation & Reviewer #2 stress tests
    eqA = p1["reqtl_propagation"]["A"]
    assert eqA["n_eqtl_loci_evaluated"] == 134
    assert eqA["n_with_score_variant"] == 131
    assert eqA["n_snv_loci"] == 105
    assert abs(eqA["snv_ref_base_exact_match_rate"] - 1.0) < 1e-12
    v.check_val("prop_all131_norm_rho", eqA["propagation_correlations"]["l2_diff_norm_pm10"]["spearman_abs_rho"], ".3f")
    v.check_sci("prop_all131_norm_p", eqA["propagation_correlations"]["l2_diff_norm_pm10"]["spearman_abs_p"], 2)
    v.check_val("prop_all131_raw_rho", eqA["propagation_correlations"]["l2_diff_raw_pm10"]["spearman_abs_rho"], ".3f")
    v.check_val("prop_reqtl67_norm_rho", eqA["subset_ifn_viral_reqtl_70"]["spearman_l2_diff_norm_pm10_vs_abs_delta_sv"]["rho"], ".3f")
    v.check_val("prop_prox15_dgrad_rho", eqA["subset_reqtl_proximal_le_2kb"]["spearman_delta_grad_ref_vs_delta_sv"]["rho"], ".3f")
    v.check_val("reqtl67_stim_vs_beta_rho", eqA["subset_ifn_viral_reqtl_70"]["spearman_score_stim_vs_rep_beta"]["rho"], ".3f")
    v.check_val("reqtl67_delta_vs_beta_rho", eqA["subset_ifn_viral_reqtl_70"]["spearman_delta_sv_vs_rep_beta"]["rho"], ".3f")

    r2 = load_json("ag2_phase1/reviewer2_stress_tests.json")
    c4 = r2["pwm_threshold_sweep_and_fisher"]["p1e4"]["cells_2x2"]
    v.check_val("r2_prox_in_log_med", c4["proximal_inside"]["median_log_ratio_abs"], ".2f")
    v.check_val("r2_prox_in_lin_med", c4["proximal_inside"]["median_delta_lin_ratio"], ".2f")
    v.check_val("r2_prox_out_log_med", c4["proximal_outside"]["median_log_ratio_abs"], ".2f")
    v.check_val("r2_prox_out_comp_pct", c4["proximal_outside"]["frac_compressed_log"] * 100.0, ".1f")

    f4 = r2["pwm_threshold_sweep_and_fisher"]["p1e4"]["fisher_exact"]
    v.check_val("r2_f4_prox_log_or", f4["prox_in_vs_prox_out"]["sign_agree_log"]["odds_ratio"], ".1f")
    v.check_val("r2_f4_prox_log_p", f4["prox_in_vs_prox_out"]["sign_agree_log"]["p_twosided"], ".4f")
    v.check_val("r2_f4_prox_lin_p", f4["prox_in_vs_prox_out"]["sign_agree_lin"]["p_twosided"], ".4f")
    v.check_val("r2_f4_allin_vs_proxout_or", f4["all_in_vs_prox_out"]["sign_agree_log"]["odds_ratio"], ".1f")
    v.check_val("r2_f4_allin_vs_proxout_p", f4["all_in_vs_prox_out"]["sign_agree_log"]["p_twosided"], ".5f")
    v.check_val("r2_f4_allin_vs_allout_or", f4["all_in_vs_all_out"]["sign_agree_log"]["odds_ratio"], ".2f")
    v.check_val("r2_f4_allin_vs_allout_p", f4["all_in_vs_all_out"]["sign_agree_log"]["p_twosided"], ".4f")

    f1e3 = r2["pwm_threshold_sweep_and_fisher"]["p1e3"]["fisher_exact"]
    v.check_val("r2_f1e3_prox_or", f1e3["prox_in_vs_prox_out"]["sign_agree_log"]["odds_ratio"], ".1f")
    v.check_val("r2_f1e3_prox_p", f1e3["prox_in_vs_prox_out"]["sign_agree_log"]["p_twosided"], ".4f")
    v.check_val(
        "r2_p1e3_dist_in_med",
        r2["pwm_threshold_sweep_and_fisher"]["p1e3"]["cells_2x2"]["distal_inside"]["median_log_ratio_abs"],
        ".2f",
    )

    # Control 64 eQTL audit
    ctrl64 = r2["control_64_eqtl_audit"]
    ns_isg = ctrl64["naive_shared_isg_combined_vs_constitutive"]["isg_combined"]
    v.check_val("ctrl_ns_isg_med", ns_isg["median_ratio_abs_raw_score"], ".3f")
    v.check_val("ctrl_ns_isg_dil_pct", ns_isg["frac_submultiplicative_diluted"] * 100.0, ".1f")
    v.check_val(
        "ctrl_ns_isg_wilcox_p",
        ctrl64["naive_shared_isg_combined_vs_constitutive"]["wilcoxon_isg_lt_1"]["p"],
        ".4f",
    )
    v.check_val(
        "ctrl_all_isg_wilcox_p",
        ctrl64["all_64_isg_combined_vs_constitutive"]["wilcoxon_isg_lt_1"]["p"],
        ".4f",
    )
    assert ctrl64["all_64_by_panel_group"]["constitutive_ctrl"]["frac_submultiplicative_diluted"] == 0.0
    assert ctrl64["all_64_by_panel_group"]["downregulated"]["frac_submultiplicative_diluted"] == 0.0

    # Distance decay
    dd = r2["distance_decay"]["spearman_67_ifn_viral_reqtl"]
    v.check_val("dd_abs_sctrl_rho", dd["abs_score_ctrl_vs_log10_dist"]["rho"], ".3f")
    v.check_sci("dd_abs_sctrl_p", dd["abs_score_ctrl_vs_log10_dist"]["p"], 2)
    v.check_val("dd_abs_ds_rho", dd["abs_delta_score_vs_log10_dist"]["rho"], ".3f")
    v.check_val("dd_l2pm10_rho", dd["l2_diff_raw_pm10_vs_log10_dist"]["rho"], ".3f")

    # Verify all 15 rows of Supplementary Table S1 against proximal_15_reqtl_audit
    prox_rows = r2["proximal_15_reqtl_audit"]
    assert len(prox_rows) == 15
    for row in prox_rows:
        g = row["gene"]
        rs = row["rsid"]
        v.check_substr(f"s1_{g}_rsid", rs)
        v.check_val(f"s1_{g}_sctrl", abs(float(row["score_ctrl"])), ".4f")
        v.check_val(f"s1_{g}_sstim", abs(float(row["score_stim"])), ".4f")
        v.check_val(f"s1_{g}_lratio", float(row["log_ratio_abs"]), ".2f")
        v.check_val(f"s1_{g}_dlinratio", float(row["delta_lin_ratio"]), ".2f")

    # 8. K562 GATA1 cross-modality + SPI1 signed check
    k5 = load_json("ag2_phase1/k562_gata1_cross_modality_summary.json")
    mlc = k5["mirror_log_compression"]
    v.check_val("k562_obs_rho", mlc["delta_scalar_vs_obs_log2fc_spearman_r"], ".3f")
    v.check_sci("k562_obs_p", mlc["delta_scalar_vs_obs_log2fc_spearman_p"], 2)
    v.check_val("k562_ery_l2", mlc["by_group"]["erythroid_down"]["full_l2_ratio_median"], ".3f")
    v.check_val("k562_ery_wilcox_p", mlc["erythroid_down_l2_gt_1_wilcoxon_p"], ".4f")
    v.check_val("k562_mye_l2", mlc["by_group"]["myeloid_up"]["full_l2_ratio_median"], ".3f")
    v.check_val("k562_mye_wilcox_p", mlc["myeloid_up_l2_lt_1_wilcoxon_p"], ".4f")
    v.check_val("k562_ery_vs_mye_p", mlc["erythroid_vs_myeloid_l2_mwu_p"], ".4f")
    v.check_val("k562_comp_rho", mlc["log2_l2_vs_delta_scalar_spearman_r"], ".3f")
    v.check_val("k562_comp_p", mlc["log2_l2_vs_delta_scalar_spearman_p"], ".4f")

    mr = k5["motif_rewiring_norm_diff"]
    v.check_val("k562_dist_gata1tal1_ery", mr["erythroid_down_distal_gt2kb"]["GATA1::TAL1"]["auroc_kd_gain"], ".3f")
    v.check_sci("k562_dist_gata1tal1_ery_p", mr["erythroid_down_distal_gt2kb"]["GATA1::TAL1"]["mwu_p_loss"], 2)
    v.check_val("k562_dist_gata1_ery", mr["erythroid_down_distal_gt2kb"]["GATA1"]["auroc_kd_gain"], ".3f")
    v.check_val("k562_dist_klf1_ery", mr["erythroid_down_distal_gt2kb"]["KLF1"]["auroc_kd_gain"], ".3f")
    v.check_val("k562_dist_spi1_ery", mr["erythroid_down_distal_gt2kb"]["SPI1"]["auroc_kd_gain"], ".3f")
    v.check_val("k562_dist_spi1_mye", mr["myeloid_up_distal_gt2kb"]["SPI1"]["auroc_kd_gain"], ".3f")

    spi = load_json("ag2_phase1/k562_gata1_spi1_sign_check.json")
    by_key = {(r["stratum"], r["tf"]): r for r in spi["rows"]}
    spi_ery = by_key[("erythroid_down", "SPI1")]
    spi_mye = by_key[("myeloid_up", "SPI1")]
    v.check_val("spi1_ery_raw_ratio", spi_ery["median_raw_abs_ratio"], ".2f")
    v.check_val("spi1_ery_raw_abs_auroc", spi_ery["auroc_raw_abs_diff"], ".4f")
    v.check_val("spi1_ery_signed_auroc", spi_ery["auroc_raw_signed_diff"], ".4f")
    v.check_sci("spi1_ery_signed_p", spi_ery["p_raw_signed_diff"], 2)
    v.check_val("spi1_mye_raw_ratio", spi_mye["median_raw_abs_ratio"], ".2f")
    v.check_val("spi1_mye_raw_abs_auroc", spi_mye["auroc_raw_abs_diff"], ".4f")
    v.check_val("spi1_mye_signed_auroc", spi_mye["auroc_raw_signed_diff"], ".4f")
    v.check_sci(
        "spi1_ery_vs_mye_signed_p",
        spi["spi1_erythroid_vs_myeloid_signed_test"]["mwu_p_raw_signed_diff_erythroid_vs_myeloid"],
        2,
    )

    # 9. encode_cells() latent geometry (Kang + K562)
    g_kang = load_json("ag2_phase0/phase0_cd14_geometry_full.json")
    vp = g_kang["variance_permanova"]
    sil = g_kang["silhouette"]
    cd = g_kang["centroid_displacement"]
    v.check_val("kang_r2_cond", vp["r2_condition_marginal"], ".3f")
    v.check_val("kang_r2_batch", vp["r2_batch_marginal"], ".3f")
    v.check_val("kang_pr2_cond", vp["partial_r2_condition_given_batch"], ".3f")
    v.check_val("kang_pr2_batch", vp["partial_r2_batch_given_condition"], ".3f")
    v.check_val("kang_r2_ratio", vp["r2_ratio_condition_to_batch_marginal"], ".1f")
    v.check_val("kang_sil_cond", sil["silhouette_condition_euclidean"], ".3f")
    v.check_val("kang_sil_batch", sil["silhouette_batch_euclidean"], ".3f")
    v.check_val("kang_snr", cd["centroid_displacement_snr"], ".2f")
    v.check_val("kang_cos_cons", cd["paired_shift_cosine_consistency"], ".3f")

    g_k5 = load_json("ag2_geometry/k562_encode_cells_geometry.json")
    vpk = g_k5["global_geometry"]["variance_permanova"]
    v.check_val("k5_r2_pert", vpk["r2_condition_marginal"], ".3f")
    v.check_val("k5_r2_gem", vpk["r2_batch_marginal"], ".3f")
    v.check_val("k5_r2_ratio", vpk["r2_ratio_condition_to_batch_marginal"], ".2f")
    v.check_val("k5_mean_snr", g_k5["mean_pert_to_gem_snr"], ".2f")
    v.check_val("k5_med_snr", g_k5["median_pert_to_gem_snr"], ".2f")

    print(f"Verified assertions passed: {v.passed}")
    if v.failures:
        print(f"FAILURES ({len(v.failures)}):")
        for f in v.failures:
            print("  ", f)
        return 1
    print("ALL MANUSCRIPT NUMBERS MATCH GROUND-TRUTH ARTIFACTS TO PRINTED PRECISION.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

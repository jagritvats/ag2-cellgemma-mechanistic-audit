"""Programmatic numerical verification for Pilot 2 manuscript.

Loads all 16 ground-truth result artifacts under D:/dev/research/ag2_cellgemma/results/
and asserts that every headline metric, sample size, correlation, p-value, percentage,
and systems benchmark in BOTH manuscript.tex and manuscript.md matches the exact
artifact to printed precision.

Strictly training-free; zero GPU calls; zero AlphaGenome 2 API calls.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEX_PATH = pathlib.Path(__file__).resolve().parent / "manuscript.tex"
MD_PATH = pathlib.Path(__file__).resolve().parent / "manuscript.md"


class Verifier:
    def __init__(self, tex: str, md: str) -> None:
        self.tex = tex
        self.md = md
        self.passed = 0
        self.failures: list[str] = []

    def check_substr(self, label: str, expected_tex: str, expected_md: str | None = None) -> None:
        needle_md = expected_md if expected_md is not None else expected_tex
        ok_tex = expected_tex in self.tex
        ok_md = needle_md in self.md
        if ok_tex and ok_md:
            self.passed += 1
        else:
            self.failures.append(
                f"FAIL [{label}]: expected_tex={expected_tex!r} (found={ok_tex}), expected_md={needle_md!r} (found={ok_md})"
            )

    def check_val(self, label: str, val: float, fmt: str, tex_prefix: str = "", md_prefix: str | None = None) -> None:
        s = format(val, fmt)
        self.check_substr(label, f"{tex_prefix}{s}", f"{md_prefix if md_prefix is not None else tex_prefix}{s}")

    def check_sci(self, label: str, val: float, digits: int = 2) -> None:
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0**exp)
        mant_s = f"{mant:.{digits}f}"
        if float(mant_s) >= 10.0:
            mant /= 10.0
            exp += 1
            mant_s = f"{mant:.{digits}f}"
        tex_s = f"{mant_s}\\times 10^{{{exp}}}"
        md_candidates = [f"{mant_s}×10^{exp}", f"{mant_s}×10^{{{exp}}}", f"{mant_s}e{exp}"]
        ok_tex = tex_s in self.tex
        ok_md = any(c in self.md for c in md_candidates)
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
    md = MD_PATH.read_text(encoding="utf-8")
    v = Verifier(tex, md)

    # 1. KG audit summary
    kg = load_json("cellgemma_phase0/kg_audit_summary.json")
    v.check_substr("kg_n_entries", f"{kg['n_kg_entries']:,}".replace(",", "{,}"), f"{kg['n_kg_entries']:,}")
    v.check_substr("kg_k562_med_partners", str(int(kg["n_other_genes_k562_quantiles"]["0.5"])))
    assert abs(kg["k562_vocab_covered_by_kg"] - 1.0) < 1e-12

    # 2. Tahoe D0-D3 counterfactuals
    t = load_json("cellgemma_stage_b/tahoe_d0_d3_summary.json")
    assert t["n_drugs"] == 20
    ta = t["aggregate_all_20"]
    for arm in ["D0", "D1", "D2_swap", "D3"]:
        v.check_val(f"tahoe_{arm}_p50", ta[arm]["p50"], ".3f")
        v.check_val(f"tahoe_{arm}_ndcg", ta[arm]["ndcg100"], ".4f")
        v.check_val(f"tahoe_{arm}_rP_std", ta[arm]["r_pred_std"], ".4f")
        v.check_val(f"tahoe_{arm}_rRes_std", ta[arm]["r_res_std"], ".4f")
        v.check_val(f"tahoe_{arm}_rRes_bn0", ta[arm]["r_res_bn0"], ".4f")
    v.check_val("tahoe_r_mean", ta["D0"]["r_mean_global"], ".4f")
    v.check_val("tahoe_d1_j50", ta["D1"]["jaccard50_vs_d0"], ".3f")
    v.check_val("tahoe_d3_j50", ta["D3"]["jaccard50_vs_d0"], ".3f")
    v.check_val("tahoe_bn0_art", ta["D1"]["lm_delta_bn0_artifact"], ".4f")
    v.check_val("tahoe_named_d0", t["aggregate_named_well_known_10"]["D0"]["r_pred_std"], ".4f")
    v.check_val("tahoe_code_d0", t["aggregate_code_named_10"]["D0"]["r_pred_std"], ".4f")

    tp = t["paired_contrasts_all_20"]
    v.check_val("tahoe_d0_m_d1_rP_diff", tp["D0_minus_D1"]["r_pred_std"]["mean_diff_a_minus_b"], ".4f")
    v.check_val("tahoe_d0_m_d1_rP_p", tp["D0_minus_D1"]["r_pred_std"]["wilcoxon_p"], ".3f")
    v.check_val("tahoe_d0_m_d3_rP_diff", tp["D0_minus_D3"]["r_pred_std"]["mean_diff_a_minus_b"], ".4f")
    v.check_val("tahoe_d0_m_d3_rP_p", tp["D0_minus_D3"]["r_pred_std"]["wilcoxon_p"], ".4f")
    v.check_val("tahoe_d0_m_d3_rRes_diff", tp["D0_minus_D3"]["r_res_std"]["mean_diff_a_minus_b"], ".4f")
    v.check_val("tahoe_d0_m_d3_rRes_p", tp["D0_minus_D3"]["r_res_std"]["wilcoxon_p"], ".4f")

    d2 = t["d2_swap_dual_scoring"]
    assert d2["all_20"]["follows_name_by_jaccard50_count"] == 1
    assert d2["named_well_known_10"]["follows_name_by_jaccard50_count"] == 0
    assert d2["code_named_10"]["follows_name_by_jaccard50_count"] == 1
    v.check_val("d2_j50_name", d2["all_20"]["jaccard50_name_vs_smiles"]["mean_a"], ".3f")
    v.check_val("d2_j50_smiles", d2["all_20"]["jaccard50_name_vs_smiles"]["mean_b"], ".3f")
    v.check_sci("d2_j50_p", d2["all_20"]["jaccard50_name_vs_smiles"]["wilcoxon_p"], 2)
    v.check_val("d2_named_p", d2["named_well_known_10"]["jaccard50_name_vs_smiles"]["wilcoxon_p"], ".5f")
    v.check_val("d2_code_p", d2["code_named_10"]["jaccard50_name_vs_smiles"]["wilcoxon_p"], ".5f")
    v.check_val("d2_ndcg_smiles", d2["all_20"]["ndcg100_name_vs_smiles"]["mean_b"], ".4f")
    v.check_val("d2_rP_smiles", d2["all_20"]["r_pred_name_vs_smiles"]["mean_b"], ".4f")
    v.check_val("d2_rRes_smiles", d2["all_20"]["r_res_name_vs_smiles"]["mean_b"], ".4f")

    # 3. K562 C0-C3_swap counterfactuals
    k5 = load_json("cellgemma_stage_b/k562_c0_c3_summary.json")
    assert k5["n_knockdowns"] == 20
    ka = k5["aggregate_by_arm"]
    for arm in ["C0", "C1", "C2", "C3_swap"]:
        v.check_val(f"k562_{arm}_p50", ka[arm]["p50"], ".3f")
        v.check_val(f"k562_{arm}_ndcg", ka[arm]["ndcg100"], ".4f")
        v.check_val(f"k562_{arm}_rP_std", ka[arm]["r_pred_std_meas"], ".4f")
        v.check_val(f"k562_{arm}_rRes_std", ka[arm]["r_res_std_meas"], ".4f")
        v.check_val(f"k562_{arm}_rRes_bn0", ka[arm]["r_res_bn0_meas"], ".4f")
    v.check_val("k562_r_mean", ka["C0"]["r_mean_global_meas"], ".4f")
    v.check_val("k562_c0_copy_pct", ka["C0"]["copy_precision_own"] * 100.0, ".2f")
    v.check_val("k562_c0_copy_tp_pct", ka["C0"]["copy_rate_true_degs_own"] * 100.0, ".2f")
    v.check_val("k562_c0_copy_fp_pct", ka["C0"]["copy_rate_false_pos_own"] * 100.0, ".2f")
    v.check_val("k562_c1_bn0_art", ka["C1"]["lm_delta_bn0_artifact"], ".4f")

    kp = k5["paired_contrasts"]
    v.check_val("k562_c0_m_c1_ndcg", kp["C0_minus_C1"]["ndcg100"]["mean_diff_a_minus_b"], ".3f")
    v.check_sci("k562_c0_m_c1_p", kp["C0_minus_C1"]["ndcg100"]["wilcoxon_p"], 2)
    v.check_val("k562_c1_m_c2_rP_diff", kp["C1_minus_C2"]["r_pred_std_meas"]["mean_diff_a_minus_b"], ".4f")
    v.check_val("k562_c1_m_c2_rP_p", kp["C1_minus_C2"]["r_pred_std_meas"]["wilcoxon_p"], ".3f")

    c3 = k5["c3_swap_dual_scoring"]["summary"]
    assert c3["follows_kg_by_jaccard50_count"] == 20
    assert c3["follows_kg_by_r_res_count"] == 20
    v.check_val("c3_j50_sym", c3["jaccard50_symbol_vs_kg"]["mean_a"], ".3f")
    v.check_val("c3_j50_kg", c3["jaccard50_symbol_vs_kg"]["mean_b"], ".3f")
    v.check_sci("c3_j50_p", c3["jaccard50_symbol_vs_kg"]["wilcoxon_p"], 2)
    v.check_val("c3_ndcg_kg", c3["ndcg100_symbol_vs_kg"]["mean_b"], ".4f")
    v.check_val("c3_rP_kg", c3["r_pred_symbol_vs_kg"]["mean_b"], ".4f")
    v.check_val("c3_rRes_sym", c3["r_res_symbol_vs_kg"]["mean_a"], ".4f")
    v.check_val("c3_rRes_kg", c3["r_res_symbol_vs_kg"]["mean_b"], ".4f")
    v.check_val("c3_rRes_bn0_kg", c3["r_res_bn0_symbol_vs_kg"]["mean_b"], ".4f")
    v.check_val("c3_copy_j_pct", c3["copy_precision_partners_i_vs_j"]["mean_b"] * 100.0, ".2f")
    v.check_substr("c3_self_i", f"{int(round(c3['self_predicted_gene_i_rate'] * 100))}\\%", f"{int(round(c3['self_predicted_gene_i_rate'] * 100))}%")
    v.check_substr("c3_self_j", f"{int(round(c3['self_predicted_gene_j_rate'] * 100))}\\%", f"{int(round(c3['self_predicted_gene_j_rate'] * 100))}%")

    # 4. Phase 2 layerwise RSA, Debiased CKA, mKNN, & routing causal audit
    rsa = load_json("ag2_geometry/phase2_cellgemma_ag2_rsa.json")
    rout = load_json("ag2_geometry/phase2_routing_causal_audit.json")
    assert rsa["strictly_training_free"] is True and rout["strictly_training_free"] is True
    assert rout["shared_source_confirmed"] is True

    for name, src in [
        ("C0_target_last", rsa),
        ("C0_pert_mean", rsa),
        ("C1_pert_mean", rsa),
        ("C1_target_last", rsa),
        ("C1_late_only_target_last", rout),
        ("C1_repeat_late_target_last", rout),
        ("C2_target_last", rout),
        ("C1_pad_target_last", rout),
    ]:
        h = src["headline"][name]
        v.check_val(f"p2_{name}_rsa", h["best_rsa_spearman"]["r"], ".3f")
        v.check_val(f"p2_{name}_cka", h["best_debiased_cka"]["cka_debiased"], ".3f")
        v.check_val(f"p2_{name}_mknn5", h["best_mknn_5"]["mknn_5"], ".3f")
        v.check_val(f"p2_{name}_mknn5_z", h["best_mknn_5"]["z"], ".2f")

    # Layer-0 vs Layer-7 checks
    v.check_val("p2_c1_pm_l0", rsa["combos"]["C1_pert_mean"]["layers"]["0"]["rsa"]["spearman_r"], ".3f")
    v.check_val("p2_c1_pm_l7", rsa["combos"]["C1_pert_mean"]["layers"]["7"]["rsa"]["spearman_r"], ".3f")
    v.check_val("p2_c0_pm_l0", rsa["combos"]["C0_pert_mean"]["layers"]["0"]["rsa"]["spearman_r"], ".3f")
    v.check_val("p2_c0_tl_l7", rsa["combos"]["C0_target_last"]["layers"]["7"]["rsa"]["spearman_r"], ".3f")

    # 2-factor causal split arithmetic verification
    r_c0 = rsa["headline"]["C0_target_last"]["best_rsa_spearman"]["r"]
    r_c1 = rsa["headline"]["C1_target_last"]["best_rsa_spearman"]["r"]
    r_late = rout["headline"]["C1_late_only_target_last"]["best_rsa_spearman"]["r"]
    c_c0 = rsa["headline"]["C0_target_last"]["best_debiased_cka"]["cka_debiased"]
    c_c1 = rsa["headline"]["C1_target_last"]["best_debiased_cka"]["cka_debiased"]
    c_late = rout["headline"]["C1_late_only_target_last"]["best_debiased_cka"]["cka_debiased"]
    c_rep = rout["headline"]["C1_repeat_late_target_last"]["best_debiased_cka"]["cka_debiased"]
    v.check_val("p2_route_rsa_pct", 100.0 * (r_late - r_c1) / (r_c0 - r_c1), ".1f")
    v.check_val("p2_route_cka_pct", 100.0 * (c_late - c_c1) / (c_c0 - c_c1), ".1f")
    v.check_val("p2_rep_cka_pct", 100.0 * (c_rep - c_c1) / (c_c0 - c_c1), ".1f")

    # K562 encode_cells SNR + Parse IFNB1 cross-model check
    g_k5 = load_json("ag2_geometry/k562_encode_cells_geometry.json")
    v.check_val("ag2_k562_mean_snr", g_k5["mean_pert_to_gem_snr"], ".2f")
    ifnb = load_json("cellgemma_phase0/parse_ifnb1_cross_model.json")
    v.check_substr("ifnb_matched", ifnb["arm_a_matched_count"])
    v.check_val("ifnb_ag2_scalar_rho", ifnb["correlations_arm_a_all_155"]["cg_pred_lfc"]["ag2_delta_scalar_score"]["spearman_r"], ".3f")
    v.check_sci("ifnb_ag2_scalar_p", ifnb["correlations_arm_a_all_155"]["cg_pred_lfc"]["ag2_delta_scalar_score"]["spearman_p"], 2)
    v.check_val("ifnb_ag2_rewire_rho", ifnb["correlations_arm_a_all_155"]["cg_pred_lfc"]["ag2_dist_rewire_energy_frac"]["spearman_r"], ".3f")
    v.check_sci("ifnb_ag2_rewire_p", ifnb["correlations_arm_a_all_155"]["cg_pred_lfc"]["ag2_dist_rewire_energy_frac"]["spearman_p"], 2)

    # 5. Decoder E1, Plateau Decomposition, and Calibration Guard (Stage B + Phase 0)
    e1 = load_json("cellgemma_phase0/decoder_e1_positive_bias.json")
    v.check_val("e1_tahoe_tm_blunt", e1["decoders"]["tahoe"]["regimes"]["train_mean"]["snapshots"]["rank_0"]["pct_blunting_ctrl0_vs_ctrl4"], ".1f")
    v.check_val("e1_tahoe_s50_blunt", e1["decoders"]["tahoe"]["regimes"]["short_50"]["snapshots"]["rank_0"]["pct_blunting_ctrl0_vs_ctrl4"], ".1f")
    v.check_val("e1_k562_s50_ctrl4", e1["decoders"]["k562"]["regimes"]["short_50"]["snapshots"]["rank_0"]["ctrl_4.0"]["delta"], ".4f")

    pdec = load_json("cellgemma_phase0/plateau_decomposition.json")
    kd_res = pdec["aggregate_by_dataset"]["k562"]["decomposition_256_to_2048"]["r_res_measured"]
    td_pred = pdec["aggregate_by_dataset"]["tahoe"]["decomposition_256_to_2048"]["r_pred_measured"]
    td_res = pdec["aggregate_by_dataset"]["tahoe"]["decomposition_256_to_2048"]["r_res_measured"]
    v.check_val("plat_k562_bn0_pct", kd_res["bn0_amplitude_pct_of_total"], ".2f")
    v.check_val("plat_k562_tail_pct", kd_res["tail_gene_pct_of_total"], ".2f")
    v.check_val("plat_tahoe_bn0_pct", td_pred["bn0_amplitude_pct_of_total"], ".2f")
    v.check_val("plat_tahoe_tail_pct", td_pred["tail_gene_pct_of_total"], ".2f")
    v.check_val("plat_tahoe_res_tail_pct", td_res["tail_gene_pct_of_total"], ".2f")
    v.check_val("plat_tahoe_tail_sign", pdec["aggregate_by_dataset"]["tahoe"]["tail_257_to_2048_standalone"]["mean_tail_sign_accuracy"] * 100.0, ".1f")
    v.check_val("plat_tahoe_r101_sign", pdec["aggregate_by_dataset"]["tahoe"]["tail_ranks_101_to_500_standalone"]["mean_tail_sign_accuracy"] * 100.0, ".1f")
    v.check_val("plat_k562_tail_sign", pdec["aggregate_by_dataset"]["k562"]["tail_257_to_2048_standalone"]["mean_tail_sign_accuracy"] * 100.0, ".1f")

    g1_128 = pdec["per_case"][0]["budgets"]["128"]
    v.check_val("gata1_128_actual_rres", g1_128["actual_len"]["r_res_measured"], ".4f")
    v.check_val("gata1_128_bn0_rres", g1_128["override_bn0_mean"]["r_res_measured"], ".4f")

    # Calibration Guard: Stage B K562, Stage B Tahoe, Phase 0 K562 strong vs weak
    cg_k5_all = k5["calibration_guard_standard_vs_bn0_mean"]["C0"]["strata"]["all"]["delta"]
    v.check_val("cg_sb_k5_rmse_std", cg_k5_all["rmse"]["standard"]["mean"], ".4f")
    v.check_val("cg_sb_k5_rmse_bn0", cg_k5_all["rmse"]["bn0_mean"]["mean"], ".4f")
    v.check_val("cg_sb_k5_slope_std", cg_k5_all["slope_true_on_pred"]["standard"]["mean"], ".3f")
    v.check_val("cg_sb_k5_slope_bn0", cg_k5_all["slope_true_on_pred"]["bn0_mean"]["mean"], ".3f")
    assert abs(cg_k5_all["frac_mse_lower_under_bn0"] - 0.95) < 1e-9

    cg_t_weak = t["calibration_guard_standard_vs_bn0_mean"]["D0"]["strata"]["bottom_half_weak_by_true_delta_l2"]["delta"]
    v.check_val("cg_sb_t_weak_mse_std", cg_t_weak["mse"]["standard"]["mean"], ".5f")
    v.check_val("cg_sb_t_weak_mse_bn0", cg_t_weak["mse"]["bn0_mean"]["mean"], ".5f")
    v.check_val("cg_sb_t_weak_slope_std", cg_t_weak["slope_true_on_pred"]["standard"]["mean"], ".3f")
    v.check_val("cg_sb_t_weak_slope_bn0", cg_t_weak["slope_true_on_pred"]["bn0_mean"]["mean"], ".3f")

    g0 = load_json("cellgemma_phase0/bn0_calibration_guard_phase0.json")
    p0_k_512_s = g0["phase0_smoke_20_perturbations"]["k562"]["budgets"]["512"]["strata"]["top_half_strong_by_true_delta_l2"]["delta"]
    p0_k_512_w = g0["phase0_smoke_20_perturbations"]["k562"]["budgets"]["512"]["strata"]["bottom_half_weak_by_true_delta_l2"]["delta"]
    p0_k_256_w = g0["phase0_smoke_20_perturbations"]["k562"]["budgets"]["256"]["strata"]["bottom_half_weak_by_true_delta_l2"]["delta"]
    assert p0_k_512_s["frac_mse_lower_under_bn0"] == 1.0
    assert p0_k_512_w["frac_mse_lower_under_bn0"] == 0.0
    v.check_val("p0_k512_strong_rmse_std", p0_k_512_s["rmse"]["standard"]["mean"], ".4f")
    v.check_val("p0_k512_strong_rmse_bn0", p0_k_512_s["rmse"]["bn0_mean"]["mean"], ".4f")
    v.check_val("p0_k512_strong_slope_bn0", p0_k_512_s["slope_true_on_pred"]["bn0_mean"]["mean"], ".3f")
    v.check_val("p0_k512_weak_rmse_std", p0_k_512_w["rmse"]["standard"]["mean"], ".4f")
    v.check_val("p0_k512_weak_rmse_bn0", p0_k_512_w["rmse"]["bn0_mean"]["mean"], ".4f")
    v.check_val("p0_k512_weak_rmse_pct", 100.0 * (p0_k_512_w["rmse"]["bn0_mean"]["mean"] / p0_k_512_w["rmse"]["standard"]["mean"] - 1.0), ".1f")
    v.check_val("p0_k256_weak_rmse_pct", 100.0 * (p0_k_256_w["rmse"]["bn0_mean"]["mean"] / p0_k_256_w["rmse"]["standard"]["mean"] - 1.0), ".1f")
    v.check_val("p0_k256_weak_l2", p0_k_256_w["l2_norm_ratio_pred_over_true"]["bn0_mean"]["mean"], ".2f")
    v.check_val("p0_k512_weak_l2", p0_k_512_w["l2_norm_ratio_pred_over_true"]["bn0_mean"]["mean"], ".2f")
    v.check_val("p0_k512_weak_slope_std", p0_k_512_w["slope_true_on_pred"]["standard"]["mean"], ".3f")
    v.check_val("p0_k512_weak_slope_bn0", p0_k_512_w["slope_true_on_pred"]["bn0_mean"]["mean"], ".3f")

    # 6. M1 anchor & S1 stochasticity / 5-seed consensus
    m1 = load_json("cellgemma_stage_b/m1_anchor_summary.json")
    ma = m1["aggregate_all_20"]
    for arm in ["M0", "M1_zero", "M1_shuffle"]:
        v.check_val(f"m1_{arm}_ndcg_res", ma[arm]["ndcg100_vs_resid"], ".4f")
        v.check_val(f"m1_{arm}_ndcg_del", ma[arm]["ndcg100_vs_delta"], ".4f")
        v.check_val(f"m1_{arm}_rP_std", ma[arm]["r_pred_std"], ".4f")
        v.check_val(f"m1_{arm}_rP_bn0", ma[arm]["r_pred_bn0"], ".4f")
    v.check_val("m1_zero_del_p", m1["paired_contrasts_all_20"]["M0_minus_M1_zero"]["ndcg100_vs_delta"]["wilcoxon_p"], ".4f")
    v.check_val("m1_zero_res_p", m1["paired_contrasts_all_20"]["M0_minus_M1_zero"]["ndcg100_vs_resid"]["wilcoxon_p"], ".3f")
    v.check_val("m1_zero_k562_p", m1["paired_contrasts_k562_10"]["M0_minus_M1_zero"]["ndcg100_vs_delta"]["wilcoxon_p"], ".4f")
    v.check_val("m1_shuf_diff", m1["paired_contrasts_all_20"]["M0_minus_M1_shuffle"]["ndcg100_vs_resid"]["mean_diff_a_minus_b"], ".4f")
    v.check_sci("m1_shuf_p", m1["paired_contrasts_all_20"]["M0_minus_M1_shuffle"]["ndcg100_vs_resid"]["wilcoxon_p"], 2)

    s1 = load_json("cellgemma_stage_b/s1_stochasticity_summary.json")
    sa = s1["aggregate_all_10"]
    v.check_val("s1_j50_mean", sa["pairwise_seed_j50_mean"], ".3f")
    v.check_val("s1_j50_std", sa["pairwise_seed_j50_std"], ".3f")
    v.check_val("s1_greedy_rP_std", sa["greedy_r_pred_std"], ".4f")
    v.check_val("s1_greedy_rP_bn0", sa["greedy_r_pred_bn0"], ".4f")
    v.check_val("s1_seed_rP_std", sa["seed_r_pred_std_mean"], ".4f")
    v.check_val("s1_borda_rP_std", sa["borda_r_pred_std"], ".4f")
    v.check_val("s1_cons_rP_std", sa["mean_delta_cons_r_pred_std"], ".4f")
    v.check_val("s1_cons_rP_bn0", sa["mean_delta_cons_r_pred_bn0"], ".4f")
    v.check_val("s1_cons_rRes_std", sa["mean_delta_cons_r_res_std"], ".4f")
    v.check_val("s1_cons_rRes_bn0", sa["mean_delta_cons_r_res_bn0"], ".4f")
    v.check_val("s1_greedy_rmse_std", sa["greedy_rmse_std"], ".4f")
    v.check_val("s1_cons_rmse_std", sa["mean_delta_cons_rmse_std"], ".4f")
    v.check_val("s1_greedy_rmse_bn0", sa["greedy_rmse_bn0"], ".4f")
    v.check_val("s1_cons_rmse_bn0", sa["mean_delta_cons_rmse_bn0"], ".4f")
    by_name = {r["name"]: r for r in s1["per_item_rows"]}
    v.check_val("s1_med12_j50", by_name["MED12"]["pairwise_seed_j50_mean"], ".3f")
    v.check_val("s1_bort_j50", by_name["Bortezomib"]["pairwise_seed_j50_mean"], ".3f")

    # 7. Runtime probe & Q1 bf16 vs NF4 parity
    rp = load_json("cellgemma_phase0/runtime_probe.json")
    mb = rp["architecture_summary"]["parameter_memory_breakdown_bf16_gib"]
    v.check_val("rp_ple_gib", mb["embed_tokens_per_layer_nn_embedding"], ".2f")
    v.check_val("rp_emb_gib", mb["embed_tokens_tied_lm_head_nn_embedding"], ".2f")
    m_fast = rp["modes_benchmarked"]["nf4_4bit_auto_offload__ple_cpu_resident__skip_ple_proj"]
    v.check_val("rp_peak_vram", m_fast["greedy"]["mem_after"]["cuda_peak_alloc_gib"], ".2f")
    v.check_val("rp_fast_tps", m_fast["greedy"]["tok_per_s"], ".2f")
    v.check_val("rp_tahoe_tps", ta["D0"]["tok_per_s"], ".2f")
    v.check_val("rp_ifnb_tps", ifnb["generation_summary"]["tok_per_s"], ".2f")
    assert m_fast["load_report"]["linear4bit_count"] == 258
    assert m_fast["load_report"]["linear_unquantized_count"] == 86

    par = load_json("cellgemma_phase0/bf16_vs_nf4_parity.json")
    v.check_val("q1_sign_agree", par["aggregate_all"]["sign_agreement_on_shared"], ".3f")
    v.check_val("q1_r_lfc", par["aggregate_all"]["decoded_lfc_pearson_ab"], ".4f")
    v.check_val("q1_j50", par["eval_metrics_q1_parity"]["summary"]["signed_jaccard_at_50"]["mean"], ".4f")
    v.check_val("q1_drift", par["aggregate_all"]["pearson_delta_diff_nf4_minus_bf16_measured"], ".4f")

    print(f"Verified assertions passed: {v.passed}")
    if v.failures:
        print(f"FAILURES ({len(v.failures)}):")
        for f in v.failures:
            print("  ", f)
        return 1
    print("ALL PILOT 2 MANUSCRIPT NUMBERS MATCH GROUND-TRUTH ARTIFACTS TO PRINTED PRECISION.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

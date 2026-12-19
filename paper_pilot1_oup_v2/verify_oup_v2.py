"""Programmatic verification suite for the OUP Bioinformatics Advances Pilot 1 v2 resubmission
(linked to prior manuscript BIOADV-2026-804).

Verifies:
  1. Every ground-truth quantitative claim across manuscript.tex + supplementary_data.tex
     against primary artifacts under D:/dev/research/ag2_cellgemma/results/.
  2. Strict OUP Bioinformatics Advances formatting constraints:
     - manuscript.pdf <= 8 pages total (including References)
     - supplementary_data.pdf 2-3 pages
     - response_to_editor.pdf exists
     - 0 LaTeX errors, 0 LaTeX warnings, 0 Overfull hbox/vbox across ALL 3 .log files
     - Structured abstract (Motivation/Results/Availability) strictly <= 235 whitespace words
     - Readability/jargon lint: ZERO raw SDK/code tokens in Title, Abstract, or Section 1 (Intro)
     - Exact verbatim OUP Acknowledgements AI disclosure
     - All mandatory OUP sections, 5 main figures, 4 main tables, Box 1, Practical Guidelines,
       Supplementary Tables S1 & S2, 11 references
     - Cover letter and response_to_editor.txt reference BIOADV-2026-804
     - Zero raw AlphaGenome 2 array/score files inside paper_pilot1_oup_v2/

Strictly training-free; zero AlphaGenome 2 API calls.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from typing import Any

import pandas as pd
import pypdf

V2_DIR = pathlib.Path(__file__).resolve().parent
ROOT = V2_DIR.parent
RESULTS = ROOT / "results"
V1_TEX = ROOT / "paper_pilot1_oup" / "manuscript.tex"

MAIN_TEX = V2_DIR / "manuscript.tex"
SUPP_TEX = V2_DIR / "supplementary_data.tex"
RESP_TEX = V2_DIR / "response_to_editor.tex"
RESP_TXT = V2_DIR / "response_to_editor.txt"
COVER_TXT = V2_DIR / "cover_letter.txt"

MAIN_PDF = V2_DIR / "manuscript.pdf"
SUPP_PDF = V2_DIR / "supplementary_data.pdf"
RESP_PDF = V2_DIR / "response_to_editor.pdf"

MAIN_LOG = V2_DIR / "manuscript.log"
SUPP_LOG = V2_DIR / "supplementary_data.log"
RESP_LOG = V2_DIR / "response_to_editor.log"

EXACT_AI_DISCLOSURE = (
    r"\textbf{Use of AI tools:} Google Antigravity CLI (version~1.5.25, model: "
    "Gemini~4~Neon; Google DeepMind) was used to assist with Python analysis scripting, "
    "code debugging, figure plotting, language editing, and LaTeX formatting. No other "
    "generative AI tools were used. The author (Jagrit Vats) conceived the study, "
    "directed all experimental design and analysis decisions, reviewed and approved all "
    "code, numerical results, and final wording, and takes full responsibility for the "
    "content of the manuscript."
)

FORBIDDEN_FRONT_TOKENS = [
    "SC_GENE_EXPRESSION_DENOISED",
    "GeneMaskLFCScorer",
    "FOLD_1",
    "isg_up",
    "reqtl_extra",
    "tidy_scores",
    "Arm~A",
    "Arm~B",
    "Arm A",
    "Arm B",
    "encode_cells",
    "score_variant",
    "predict_interval_gradients",
]


def latex_to_plain_words(tex: str) -> list[str]:
    """Strip LaTeX commands from abstract block to compute realistic ScholarOne word count."""
    s = tex
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\vspace\{[^}]*\}", " ", s)
    s = re.sub(r"\\par\b", " ", s)
    s = re.sub(r"\\noindent\b", " ", s)
    s = re.sub(r"\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont", " ", s)
    s = s.replace("~", " ")
    s = s.replace(r"\%", "%").replace(r"\_", "_")
    s = re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"\\[a-zA-Z]+", "", m.group(1)), s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = s.replace("{", "").replace("}", "")
    return s.split()


def extract_abstract_block(tex: str) -> str:
    m = re.search(
        r"\\noindent\\textbf\{Motivation:\}(.*?)\\vspace\{2pt\}",
        tex,
        flags=re.DOTALL,
    )
    return m.group(0) if m else ""


def count_jargon_tokens(tex: str) -> int:
    # Strip image file paths so figure filenames are not counted as prose jargon
    cleaned = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", "", tex)
    tokens = [
        "SC_GENE_EXPRESSION_DENOISED",
        "GeneMaskLFCScorer",
        "FOLD_1",
        "ALL_FOLDS",
        "isg_up",
        "reqtl_extra",
        "constitutive_ctrl",
        "erythroid_down",
        "myeloid_up",
        "tidy_scores",
        "encode_cells",
        "score_variant",
        "predict_interval_gradients",
        "delta_scalar_score",
        "raw_score",
        "Arm~A",
        "Arm~B",
        "Arm~C",
        "Arm~D",
    ]
    total = 0
    for tok in tokens:
        escaped = tok.replace("_", r"\_")
        if escaped == tok:
            total += cleaned.count(tok)
        else:
            total += cleaned.count(tok) + cleaned.count(escaped)
    return total


class Verifier:
    def __init__(self, main_tex: str, supp_tex: str) -> None:
        self.main_tex = main_tex
        self.supp_tex = supp_tex
        self.combined = main_tex + "\n" + supp_tex
        self.passed = 0
        self.failures: list[str] = []

    def check_bool(self, label: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failures.append(f"FAIL [{label}]: {detail}")

    def check_substr(self, label: str, expected: str, target: str = "main") -> None:
        haystack = {"main": self.main_tex, "supp": self.supp_tex, "both": self.combined}[target]
        if expected in haystack:
            self.passed += 1
        else:
            self.failures.append(f"FAIL [{label}] ({target}): expected={expected!r} not found")

    def check_val(self, label: str, val: float, fmt: str, target: str = "main", prefix: str = "") -> None:
        self.check_substr(label, f"{prefix}{format(val, fmt)}", target=target)

    def check_sci(self, label: str, val: float, digits: int = 2, target: str = "main") -> None:
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0**exp)
        mant_s = f"{mant:.{digits}f}"
        if float(mant_s) >= 10.0:
            mant /= 10.0
            exp += 1
            mant_s = f"{mant:.{digits}f}"
        tex_s = f"{mant_s}\\times 10^{{{exp}}}"
        self.check_substr(label, tex_s, target=target)


def load_json(rel: str) -> Any:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def main() -> int:
    main_tex = MAIN_TEX.read_text(encoding="utf-8")
    supp_tex = SUPP_TEX.read_text(encoding="utf-8")
    resp_tex = RESP_TEX.read_text(encoding="utf-8")
    resp_txt = RESP_TXT.read_text(encoding="utf-8")
    cover_txt = COVER_TXT.read_text(encoding="utf-8")
    v = Verifier(main_tex, supp_tex)

    # =========================================================================
    # A. OUP Structural, Page-Cap, Log, Readability & ToS Checks
    # =========================================================================
    v.check_bool("main_pdf_exists", MAIN_PDF.exists(), "manuscript.pdf missing")
    v.check_bool("supp_pdf_exists", SUPP_PDF.exists(), "supplementary_data.pdf missing")
    v.check_bool("resp_pdf_exists", RESP_PDF.exists(), "response_to_editor.pdf missing")

    main_pages = len(pypdf.PdfReader(str(MAIN_PDF)).pages)
    supp_pages = len(pypdf.PdfReader(str(SUPP_PDF)).pages)
    resp_pages = len(pypdf.PdfReader(str(RESP_PDF)).pages)
    v.check_bool("main_pdf_le_8_pages", 1 <= main_pages <= 8, f"got {main_pages} pages (limit <= 8)")
    v.check_bool("supp_pdf_2_to_3_pages", 2 <= supp_pages <= 3, f"got {supp_pages} pages (expected 2-3)")
    v.check_bool("resp_pdf_1_to_3_pages", 1 <= resp_pages <= 3, f"got {resp_pages} pages (expected 1-3)")

    for tag, log_path in [("main_log", MAIN_LOG), ("supp_log", SUPP_LOG), ("resp_log", RESP_LOG)]:
        log_txt = log_path.read_text(encoding="latin-1")
        bad = [l for l in log_txt.splitlines() if re.search(r"(Warning|Overfull|Error|^! )", l)]
        v.check_bool(f"{tag}_zero_warnings_overfulls", len(bad) == 0, f"found {len(bad)}: {bad[:5]}")

    # Abstract word count check (<= 235; target 195-225 under OUP 250-word limit)
    abs_block = extract_abstract_block(main_tex)
    abs_words = latex_to_plain_words(abs_block)
    abs_wc = len(abs_words)
    v.check_bool("abstract_found", len(abs_block) > 100, "abstract block not found")
    v.check_bool("abstract_wc_le_235", 170 <= abs_wc <= 235, f"got {abs_wc} whitespace words (limit <= 235)")

    # Readability / jargon lint in Title + Abstract + Section 1 (Introduction)
    methods_idx = main_tex.find(r"\section{Methods}")
    front_matter = main_tex[:methods_idx] if methods_idx > 0 else main_tex
    found_bad_tokens = []
    for tok in FORBIDDEN_FRONT_TOKENS:
        if tok in front_matter or tok.replace("_", r"\_") in front_matter:
            found_bad_tokens.append(tok)
    v.check_bool(
        "zero_raw_sdk_tokens_in_title_abstract_intro",
        len(found_bad_tokens) == 0,
        f"forbidden tokens found in Title/Abstract/Intro: {found_bad_tokens}",
    )

    # Exact OUP AI disclosure
    v.check_substr("exact_oup_ai_disclosure", EXACT_AI_DISCLOSURE, target="main")

    # Mandatory OUP sections & order
    required_sections = [
        r"\section{Introduction}",
        r"\section{Methods}",
        r"\section{Results}",
        r"\section{Discussion}",
        r"\subsection{Practical Guidelines for Bioinformaticians}",
        r"\section*{Acknowledgements}",
        r"\section*{Conflict of interest}",
        r"\section*{Funding}",
        r"\section*{Data availability}",
        r"\begin{thebibliography}",
    ]
    positions = [main_tex.find(s) for s in required_sections]
    for s, pos in zip(required_sections, positions):
        v.check_bool(f"section_present_{s}", pos >= 0, f"missing {s}")
    v.check_bool("oup_section_order", positions == sorted(positions), f"positions={positions}")

    # Box 1 worked example & structured abstract & metadata
    v.check_substr("box1_worked_example", "Box~1.", target="main")
    v.check_substr("abstract_motivation", r"\textbf{Motivation:}", target="main")
    v.check_substr("abstract_results", r"\textbf{Results:}", target="main")
    v.check_substr("abstract_availability", r"\textbf{Availability:}", target="main")
    v.check_substr("zenodo_doi", "10.5281/zenodo.24852435", target="main")
    v.check_substr("orcid", "0009-0007-6256-031X", target="main")
    v.check_substr("github_url", "https://github.com/jagritvats/ag2-cellgemma-mechanistic-audit", target="main")

    # Cover letter & response to editor checks
    v.check_bool("cover_links_bioadv_804", "BIOADV-2026-804" in cover_txt, "BIOADV-2026-804 missing in cover_letter.txt")
    v.check_bool("cover_has_zenodo", "10.5281/zenodo.24852435" in cover_txt, "Zenodo DOI missing in cover_letter.txt")
    v.check_bool("cover_has_apc_waiver", "APC waiver" in cover_txt, "APC waiver note missing in cover_letter.txt")
    v.check_bool("resp_tex_links_804", "BIOADV-2026-804" in resp_tex, "BIOADV-2026-804 missing in response_to_editor.tex")
    v.check_bool("resp_txt_links_804", "BIOADV-2026-804" in resp_txt, "BIOADV-2026-804 missing in response_to_editor.txt")

    # References count (<= 50, exact 11)
    n_refs = len(re.findall(r"\\bibitem\{", main_tex))
    v.check_bool("ref_count_11_le_50", n_refs == 11 and n_refs <= 50, f"got {n_refs}")

    # All 5 figures & 4 main tables + Supplementary Tables S1 & S2
    for i in range(1, 6):
        v.check_substr(f"main_fig_{i}_label", f"\\label{{fig:fig{i}}}", target="main")
    for lbl in ["tab:arms", "tab:motifs", "tab:reqtl", "tab:k562"]:
        v.check_substr(f"main_table_{lbl}", f"\\label{{{lbl}}}", target="main")
    v.check_substr("supp_table_s1", r"\label{tab:s1}", target="supp")
    v.check_substr("supp_table_s2", r"\label{tab:s2}", target="supp")

    # Zero raw AlphaGenome 2 files in paper_pilot1_oup_v2/
    forbidden_exts = {".npz", ".npy", ".h5ad", ".h5", ".parquet", ".pkl"}
    bad_files = [
        str(p.relative_to(V2_DIR))
        for p in V2_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in forbidden_exts
    ]
    v.check_bool("zero_raw_ag2_files", len(bad_files) == 0, f"forbidden files: {bad_files}")

    # =========================================================================
    # B. Ground-Truth Numerical Verification Against Primary Artifacts
    # =========================================================================
    # 1. GSE96583 split audit
    split = load_json("ag2_phase0/gse96583_split_audit.json")
    for k in [
        "n_total_aligned_cells",
        "n_total_singlets",
        "n_cd14_singlets_total",
        "n_cd14_ctrl_total",
        "n_cd14_stim_total",
        "n_eval_ctrl",
        "n_eval_stim",
    ]:
        num_plain = f"{split[k]:,}"
        num_tex = num_plain.replace(",", "{,}")
        v.check_bool(k, (num_plain in main_tex) or (num_tex in main_tex), f"missing {num_plain} in main_tex")
    assert split["n_cond_ctrl"] == 256 and split["n_cond_stim"] == 256

    # 2. Gradient gauge audit
    gauge = load_json("ag2_phase1/gradient_gauge_audit.json")
    assert gauge["api_tensor_shape"] == [131072, 4]
    nnz_1 = int(gauge["nnz_channels_per_bp_counts"]["1"])
    nnz_0 = int(gauge["nnz_channels_per_bp_counts"]["0"])
    v.check_bool("gauge_nnz1", (f"{nnz_1:,}" in main_tex) or (f"{nnz_1:,}".replace(",", "{,}") in main_tex))
    v.check_substr("gauge_nnz0", str(nnz_0), target="main")
    v.check_substr("gauge_acgt_matches", gauge["channel_order_verification"]["mapping_matches"]["ACGT"], target="main")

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

    # 6. Motif enrichment CSV (Arms A, B, C — full Table 2 audit)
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
        assert len(sub) == 1
        return sub.iloc[0]

    all_tfs = ["IRF9", "IRF7", "STAT1::STAT2", "IRF1", "IRF3", "STAT1", "STAT2", "CEBPA", "SPI1", "CTCF", "SP1"]
    for tf in all_tfs:
        rowA = get_motif("A", "isg_up", "distal_gt_2kb", "norm_diff", tf)
        v.check_val(f"armA_dist_{tf}_auroc", float(rowA["auroc_grad_on_hits"]), ".3f")
        rowB_d = get_motif("B", "isg_up", "distal_gt_2kb", "norm_diff", tf)
        rowB_p = get_motif("B", "isg_up", "proximal_2kb", "norm_diff", tf)
        rowC_d = get_motif("C", "isg_up", "distal_gt_2kb", "norm_diff", tf)
        v.check_val(f"armB_dist_{tf}_auroc", float(rowB_d["auroc_grad_on_hits"]), ".3f")
        v.check_val(f"armB_prox_{tf}_auroc", float(rowB_p["auroc_grad_on_hits"]), ".3f")
        v.check_val(f"armC_dist_{tf}_auroc", float(rowC_d["auroc_grad_on_hits"]), ".3f")
    for tf in ["IRF9", "IRF7", "STAT1::STAT2"]:
        rowA = get_motif("A", "isg_up", "distal_gt_2kb", "norm_diff", tf)
        v.check_sci(f"armA_dist_{tf}_p", float(rowA["mwu_p_greater"]), 2)

    # 7. Response-eQTL propagation & stress tests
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

    ctrl64 = r2["control_64_eqtl_audit"]
    ns_isg = ctrl64["naive_shared_isg_combined_vs_constitutive"]["isg_combined"]
    v.check_val("ctrl_ns_isg_med", ns_isg["median_ratio_abs_raw_score"], ".3f")
    v.check_val("ctrl_ns_isg_dil_pct", ns_isg["frac_submultiplicative_diluted"] * 100.0, ".1f")
    v.check_val("ctrl_ns_isg_wilcox_p", ctrl64["naive_shared_isg_combined_vs_constitutive"]["wilcoxon_isg_lt_1"]["p"], ".4f")
    v.check_val("ctrl_all_isg_wilcox_p", ctrl64["all_64_isg_combined_vs_constitutive"]["wilcoxon_isg_lt_1"]["p"], ".4f")
    assert ctrl64["all_64_by_panel_group"]["constitutive_ctrl"]["frac_submultiplicative_diluted"] == 0.0
    assert ctrl64["all_64_by_panel_group"]["downregulated"]["frac_submultiplicative_diluted"] == 0.0

    dd = r2["distance_decay"]["spearman_67_ifn_viral_reqtl"]
    v.check_val("dd_abs_sctrl_rho", dd["abs_score_ctrl_vs_log10_dist"]["rho"], ".3f")
    v.check_sci("dd_abs_sctrl_p", dd["abs_score_ctrl_vs_log10_dist"]["p"], 2)
    v.check_val("dd_abs_ds_rho", dd["abs_delta_score_vs_log10_dist"]["rho"], ".3f")
    v.check_val("dd_l2pm10_rho", dd["l2_diff_raw_pm10_vs_log10_dist"]["rho"], ".3f")

    # Verify all 15 rows of Supplementary Table S1 in supplementary_data.tex
    prox_rows = r2["proximal_15_reqtl_audit"]
    assert len(prox_rows) == 15
    for row in prox_rows:
        g = row["gene"]
        v.check_substr(f"s1_{g}_rsid", row["rsid"], target="supp")
        v.check_val(f"s1_{g}_sctrl", abs(float(row["score_ctrl"])), ".4f", target="supp")
        v.check_val(f"s1_{g}_sstim", abs(float(row["score_stim"])), ".4f", target="supp")
        v.check_val(f"s1_{g}_lratio", float(row["log_ratio_abs"]), ".2f", target="supp")
        v.check_val(f"s1_{g}_dlinratio", float(row["delta_lin_ratio"]), ".2f", target="supp")

    # 8. K562 GATA1 cross-modality + SPI1 signed check (Table 4B)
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
    gt_ery = by_key[("erythroid_down", "GATA1::TAL1")]
    gt_mye = by_key[("myeloid_up", "GATA1::TAL1")]
    cebpa_ery = by_key[("erythroid_down", "CEBPA")]
    v.check_val("spi1_ery_mean_raw_ratio", spi_ery["ratio_mean_raw_abs_kd_over_ntc"], ".2f")
    v.check_val("spi1_ery_med_raw_ratio", spi_ery["median_raw_abs_ratio"], ".2f")
    v.check_val("spi1_ery_raw_abs_auroc", spi_ery["auroc_raw_abs_diff"], ".4f")
    v.check_val("spi1_ery_signed_auroc", spi_ery["auroc_raw_signed_diff"], ".4f")
    v.check_sci("spi1_ery_signed_p", spi_ery["p_raw_signed_diff"], 2)
    v.check_val("spi1_mye_mean_raw_ratio", spi_mye["ratio_mean_raw_abs_kd_over_ntc"], ".2f")
    v.check_val("spi1_mye_raw_abs_auroc", spi_mye["auroc_raw_abs_diff"], ".4f")
    v.check_val("spi1_mye_signed_auroc", spi_mye["auroc_raw_signed_diff"], ".4f")
    v.check_val("gt_ery_raw_abs_auroc", gt_ery["auroc_raw_abs_diff"], ".4f")
    v.check_sci("gt_ery_signed_p", gt_ery["p_raw_signed_diff"], 2)
    v.check_val("gt_mye_raw_abs_auroc", gt_mye["auroc_raw_abs_diff"], ".4f")
    v.check_sci("gt_mye_signed_p", gt_mye["p_raw_signed_diff"], 2)
    v.check_val("cebpa_ery_signed_auroc", cebpa_ery["auroc_raw_signed_diff"], ".4f")
    v.check_sci("cebpa_ery_signed_p", cebpa_ery["p_raw_signed_diff"], 2)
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

    # Readability comparison vs v1
    v1_jargon = count_jargon_tokens(V1_TEX.read_text(encoding="utf-8")) if V1_TEX.exists() else -1
    v2_jargon = count_jargon_tokens(main_tex)
    v1_tt = len(re.findall(r"\\texttt\{", V1_TEX.read_text(encoding="utf-8"))) if V1_TEX.exists() else -1
    v2_tt = len(re.findall(r"\\texttt\{", main_tex))
    v1_pvals = len(re.findall(r"p\s*=", V1_TEX.read_text(encoding="utf-8"))) if V1_TEX.exists() else -1
    v2_pvals = len(re.findall(r"p\s*=", main_tex))

    print(f"Main PDF pages:          {main_pages} (limit <= 8)")
    print(f"Supplementary PDF pages: {supp_pages} (target 2-3)")
    print(f"Response PDF pages:      {resp_pages}")
    print(f"Abstract word count:     {abs_wc} whitespace words (limit <= 235; OUP cap 250)")
    print(f"Readability vs v1:       jargon tokens {v1_jargon} -> {v2_jargon}; \\texttt{{}} {v1_tt} -> {v2_tt}; inline p= {v1_pvals} -> {v2_pvals}")
    print(f"Verified assertions:     {v.passed}")
    if v.failures:
        print(f"FAILURES ({len(v.failures)}):")
        for f in v.failures:
            print("  ", f)
        return 1
    print("ALL OUP V2 RESUBMISSION CHECKS AND GROUND-TRUTH NUMBERS PASSED (100%).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

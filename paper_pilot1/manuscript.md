# Cis-Regulatory Rewiring and Log-Space Baseline Dilution Resolve the AlphaGenome 2 Cell-Conditioning Paradox

**Jagrit Vats**  
Independent Researcher, Bengaluru, India  
ORCID: [0009-0007-6256-031X](https://orcid.org/0009-0007-6256-031X)  
*December 2026*

---

## Abstract

AlphaGenome 2 introduces single-cell transcriptome conditioning (`cell_conditioning`) to adapt DNA-to-expression predictions to arbitrary cellular states without fine-tuning. Yet recent benchmarking (He et al., 2026) uncovered a striking paradox: cell conditioning dramatically improves gene-expression prediction across perturbations while yielding near-null gains for context-specific response-eQTLs (reQTLs). Two competing mechanistic hypotheses could explain this gap: (1) an *amplitude shortcut*, where conditioning modulates output scale without altering sequence-level cis-regulatory logic; or (2) *genuine trans-state cis-regulatory rewiring* whose variant-level effects are masked by output-space calibration and enhancer distance decay. Using strictly training-free, zero-classifier diagnostics across 1,068 AlphaGenome 2 API evaluations in two orthogonal perturbation modalities—primary human CD14+ monocytes stimulated with IFN-β (Kang et al., 2018; 155 genes across four ablation arms and 134 fine-mapped PIP ≥ 0.5 monocyte eQTLs) and K562 erythroleukemia cells under CRISPRi *GATA1* knockdown (Replogle et al., 2022; 30 lineage genes)—we decisively falsify the amplitude-shortcut hypothesis and resolve the reQTL paradox. First, AlphaGenome 2 performs sequence-specific cis-regulatory rewiring at 184.7× above the 256-cell resampling noise floor (same-condition signed cosine 0.9984 vs. stimulated 0.7109), enriching all 7/7 canonical IFN-β transcription factor motifs in L2-normalized differential gradients (distal >2 kb `IRF9` AUROC = 0.713, Mann–Whitney p = 4.52×10^-245; `STAT1::STAT2` ISRE AUROC = 0.642, p = 1.27×10^-256; circular-shift permutation p = 0.002) while actively depleting constitutive myeloid motifs (`CEBPA` 0.328, `SPI1` 0.431). Crucially, rewiring survives full 155-gene target holdout from the conditioning AnnData (Arm B: Δscalar Spearman ρ = 0.967, p = 1.07×10^-92; distal `IRF9` AUROC = 0.681), `FOLD_1` leakage control (Arm C: ρ = 0.932; distal `IRF9` AUROC = 0.751), and single-donor conditioning (Arm D: ρ = 0.996–1.000). Second, by proving to 6×10^-8 precision that `SC_GENE_EXPRESSION_DENOISED` returns natural-log predictions (`scalar_score = ln(y_ref)`, `raw_score = ln(y_alt / y_ref)`), we expose a *log-space baseline dilution law*: ∂(ln y)/∂x = (1/y)·∂y/∂x compresses gradient L2 norms on induced genes (ISG median `||g_stim||_2 / ||g_ctrl||_2` = 0.852, Wilcoxon p = 4.78×10^-6) and inflates them on repressed genes (monocyte downregulated 1.049 in Arm A, 1.117 in Arm B, p = 0.0053; K562 *GATA1*-KD erythroid-down 1.341, p = 0.0075, vs. myeloid-up 0.910, p = 0.0322). Third, in a 2×2 stratification of 67 scored IFN/viral reQTLs, proximal variants inside IFN motifs (p < 10^-4, n = 6) escape dilution (median `|s_stim|/|s_ctrl|` = 1.32×, interaction sign concordance 83.3% log / 100.0% linear, Fisher exact p = 0.0110 vs. proximal outside-motif 11.1%; all-inside 90.0% vs. all-outside 45.6%, p = 0.0141), whereas proximal non-motif reQTLs (n = 9) suffer 88.9% log-space compression (66.7% growing in linear CPM) that inverts Δraw_score sign (ρ = -0.883, p = 0.0016), and distal variants decay 13.9× in amplitude by 30–65.5 kb (ρ = -0.425, p = 3.40×10^-4). Finally, *GATA1* knockdown reproduces a complete bidirectional motif double dissociation—losing `GATA1::TAL1` (distal AUROC = 0.255, p = 2.12×10^-55) while gaining raw unnormalized `SPI1` saliency (1.96×, p = 1.47×10^-61) with a context-specific repressive signed shift on erythroid loci versus myeloid loci (p = 6.98×10^-22). These results reconcile expression-level success with response-eQTL failure and establish concrete diagnostic guidelines for state-conditioned variant scoring.

---

## 1. Introduction

Sequence-to-function deep learning models predict gene expression and chromatin accessibility directly from kilobase-to-megabase DNA windows, yet historically remained tethered to fixed reference atlases of bulk tissues and cell lines [1]. AlphaGenome 2 introduces a zero-shot `cell_conditioning` interface that encodes up to 256 raw single-cell UMI count profiles via `encode_cells()` into a 256-dimensional latent representation and conditions DNA-to-expression predictions (`SC_GENE_EXPRESSION_DENOISED`) across arbitrary perturbation states without model fine-tuning [1].

However, recent independent evaluation by He et al. (2026) [2] identified a sharp empirical paradox: conditioning AlphaGenome 2 on perturbed single-cell transcriptomes yields substantial accuracy gains for predicting held-out gene expression changes, yet provides minimal or inconsistent improvement when scoring context-specific response-eQTLs (reQTLs) relative to unstimulated baselines. Resolving why state conditioning succeeds at the expression level while stumbling on response-eQTLs is critical both for mechanistic interpretability of foundation genomic models and for practical genetic variant prioritization.

Two starkly different mechanisms could produce this paradox:

- **Hypothesis 1 (Amplitude Shortcut / Target Memorization):** Cell conditioning could act largely as an output-layer gain or intercept shift—potentially leaking target-gene expression directly from the conditioning cell matrix—without rewiring which DNA motifs drive transcription. Under this mechanism, input gradients `g_stim(x)` would remain approximately scalar multiples of `g_ctrl(x)`, explaining why context-specific variant effects fail to emerge.
- **Hypothesis 2 (Genuine Cis-Regulatory Rewiring Masked by Output Calibration and Distance Decay):** Cell conditioning could genuinely shift sequence attribution toward stimulus-activated transcription factor (TF) motifs via trans-state inference, yet still fail standard log-fold-change reQTL benchmarks if (i) predictions and variant scores live in natural-log space where baseline induction dilutes relative variant fold-changes (`∂(ln y)/∂x = (1/y) ∂y/∂x`), and (ii) long-range enhancer attenuation suppresses distal variant amplitudes below the noise floor.

To adjudicate between these hypotheses without training any downstream classifiers or regressors on AlphaGenome 2 outputs, we designed a four-arm mechanistic audit in primary human CD14+ monocytes stimulated with interferon-β (IFN-β; Kang et al., 2018 [3]) paired with 134 fine-mapped (PIP ≥ 0.5) primary monocyte/macrophage eQTLs from the eQTL Catalogue [5], followed by an orthogonal cross-modality replication in K562 erythroleukemia cells undergoing CRISPRi *GATA1* knockdown (Replogle et al., 2022 [4]). Together, our results falsify Hypothesis 1, confirm genuine trans-state cis-regulatory rewiring across both cytokine signaling and TF-loss perturbations, and quantitatively pinpoint the two physical mechanisms—log-space baseline dilution and enhancer distance decay—that govern when state-conditioned variant scoring succeeds versus fails.

---

## 2. Results

### 2.1 Phase 0 Kill-Gate, Gradient Gauge Audit, and 256-Cell Resampling Noise Floor

Before scaling to a full gene panel, we audited the exact data contract, input-gradient gauge, and conditioning stochasticity on Kang et al. (2018) GSE96583 batch 2 [3]. After fixing the R-appended `-11` duplicate-barcode suffix across GSM2560248 (control) and GSM2560249 (IFN-β stimulated) to obtain a 100% positional barcode alignment across 29,065 cells (24,679 singlets; 5,385 CD14+ monocyte singlets: 2,785 control, 2,600 stimulated across 8 human donors), we constructed strictly disjoint conditioning (256 control and 256 stimulated cells, proportionally donor-stratified) and held-out evaluation splits (2,529 control, 2,344 stimulated cells; zero cell overlap; all 35,635 unique `ENSG` integer UMI counts verified).

Inspecting `InputGradientsOutput.gradients` on the 5 canonical interferon-stimulated genes (*ISG15*, *IFIT1*, *MX1*, *OAS1*, *CXCL10*; 131,072 bp windows) established two critical structural properties (verified in `gradient_gauge_audit.json`):

1. **Reference-masked gauge and exact channel order:** Across 131,072 positions on *ISG15*, 131,054 positions carry exactly one non-zero channel (18 carry exact zeros), confirming that the API returns server-side mean-centered gradient multiplied by the one-hot reference DNA sequence (alt channels are identically 0.0). Comparing the non-zero channel indices across a 200 bp window (`chr1:1001045-1001244`) against Ensembl GRCh38 DNA confirmed exact `[A, C, G, T]` channel ordering (200/200 exact matches; 0/200 for reverse `TGCA`) and exact 0-based coordinate alignment (`idx_0 = pos_1based - 1 - interval.start`), which subsequently matched 105/105 (100.0%) single-nucleotide eQTL reference alleles across all 155 Arm A genes.
2. **High signal-to-noise ratio over 256-cell resampling:** Drawing two independent, disjoint donor-stratified 256-cell replicates per condition (`ctrl_A/B`, `stim_A/B`) across the 5 canonical ISGs (n = 10 same-condition pairs vs. 10 stimulated-vs-control pairs) demonstrated remarkably low conditioning variance: same-condition signed gradient cosine similarity had median 0.9984 (minimum 0.9972; median `1 - cos` = 0.00157), median `|Δscalar_score|` = 0.0184, and `||g_B||_2 / ||g_A||_2 ∈ [0.976, 1.030]`. By contrast, IFN-β stimulation drove median signed cosine down to 0.7109 (median `1 - cos` = 0.2891) and median `|Δscalar_score|` = 3.0166, yielding a resampling signal-to-noise ratio of **184.7×** on median cosine distance (190.9× mean), **158.1×** on orthogonal rewiring energy (`1 - cos^2`), and **164.1×** on `|Δscalar_score|` (Table 1).

### 2.2 Genuine Trans-State Rewiring and Natural-Log Sensitivity Compression Across Four Arms

We assembled a 155-gene GRCh38 primary-nuclear protein-coding panel (Arm A) from held-out CD14+ monocyte evaluation splits: 80 strongly induced ISGs (`isg_up`, held-out log2FC ∈ [+3.75, +8.54], median +4.84, including all 5 canonical ISGs), 35 stably expressed constitutive null controls (`constitutive_ctrl`, `|log2FC| < 0.12`, median -0.012, lowest 8-donor RMS variance ≤ 0.250), 20 strongly downregulated monocyte genes (`downregulated`, log2FC ∈ [-4.98, -2.83], median -3.53), and 20 additional IFN-induced response-eQTL target genes (`reqtl_extra`, log2FC ∈ [+2.49, +3.64]) each carrying a fine-mapped (PIP ≥ 0.5) IFN/viral reQTL strictly within ±65,536 bp of the canonical TSS.

We ran 740 gradient evaluations across four experimental arms with zero failures (Figure 1, Table 1):

- **Arm A (Matched Full, n = 155 genes, 310 calls, `ALL_FOLDS`):** ISGs undergo strong orthogonal gradient rewiring far exceeding constitutive null controls across full 131 kb windows (`isg_up` median rewiring energy `1 - cos^2` = 33.7% vs. `constitutive_ctrl` 16.2%, Mann–Whitney p = 1.29×10^-6), proximal ±2 kb promoters (28.6% vs. 11.9%, p = 2.08×10^-5), and distal >2 kb enhancers (37.3% vs. 19.0%, p = 6.21×10^-6; Figure 1A).
- **Arm B (155-Gene Target-Gene Holdout, n = 155 genes, 310 calls, `ALL_FOLDS`):** Mirroring He et al. [2], we removed *all* 155 Arm A gene columns from both conditioning AnnData matrices (35,635 → 35,480 genes; zero target overlap). Predicted expression shifts correlated tightly with Arm A (Δscalar_score Spearman ρ = 0.967, p = 1.07×10^-92; Figure 1B), retaining 75.6% of the median `isg_up` shift (+1.381 vs. +1.826) and preserving both gradient cosine rank-order (ρ = 0.932, p = 1.65×10^-69) and significant ISG-over-constitutive rewiring (17.9% vs. 8.8%, p = 4.65×10^-6). Thus, conditioning does *not* rely on copying target-gene expression from the conditioning cells.
- **Arm C (`FOLD_1` Leakage Control, n = 30 stratified genes, 60 calls):** Restricting to single-fold `ModelVersion.FOLD_1` (15 ISGs, 10 constitutive, 5 downregulated) replicated Arm A (Δscalar_score ρ = 0.932, p = 6.76×10^-14; signed cosine ρ = 0.880, p = 1.51×10^-10; `isg_up` rewiring 49.7% vs. constitutive 21.4%, p = 0.0043).
- **Arm D (Single-Donor Conditioning Sensitivity, n = 15 genes × 2 donors, 60 calls):** Conditioning on 256 control vs. 256 stimulated cells drawn exclusively from single donors `1015` or `1256` yielded near-identical results to 8-donor pooled Arm A (Δscalar_score ρ = 0.996 and ρ = 1.000; signed cosine ρ = 0.996 and ρ = 0.968; Figure 1B), ruling out cross-donor pooling artifacts.

![Figure 1: Scale vs. rewiring decomposition, cross-arm replication, and log-space sensitivity compression in CD14+ monocytes](figures/fig1_scale_vs_rewiring_and_log_compression.png)

*Figure 1. Scale vs. rewiring decomposition, cross-arm replication, and log-space sensitivity compression in CD14+ monocytes. (A) Signed cosine similarity between stimulated and control input gradients in Arm A (n = 155 genes) separated into proximal (±2 kb) and distal (>2 kb) regions. (B) Cross-arm replication of Δscalar_score comparing Arm A against Arm B (ρ = 0.967), Arm C (ρ = 0.932), and Arm D (donors 1015 and 1256, ρ = 0.996–1.000). (C) Natural-log gradient compression law across all 155 genes (ρ = -0.441, p = 8.94×10^-9; Pearson r = -0.486). (D) Mirror symmetry test across strata: induced ISGs compress below 1.0 (0.852, p = 4.78×10^-6), constitutive controls sit at unity (1.002, p = 0.565), and downregulated genes inflate above 1.0 (1.049 in Arm A; 1.117, p = 0.0053 in Arm B).*

#### Exact natural-log transform and mirror-image gradient compression

Direct 2-call `predict_variant` verification on *MX1* (`rs464138`, `chr21:41426246:A>C`; `score_transform_verification.json`) proved to 6×10^-8 precision that `SC_GENE_EXPRESSION_DENOISED` outputs natural-log quantities rather than log2: `scalar_score ≈ ln(y_ref)` (ln 114.61 = 4.742 vs. 4.747 ctrl; ln 1400.21 = 7.244 vs. 7.240 stim) and `GeneMaskLFCScorer(DIFF_SUM).raw_score = ln(y_alt / y_ref)` (ctrl: -0.175064 vs. ln(96.20/114.61) = -0.175065; stim: -0.098799 vs. ln(1268.49/1400.21) = -0.098799).

By the chain rule, taking gradients of `ln(y)` scales input sensitivity inversely with baseline expression:

$$\frac{\partial \ln y}{\partial x} = \frac{1}{y}\,\frac{\partial y}{\partial x} \implies \frac{\|g_{\text{stim}}\|_2}{\|g_{\text{ctrl}}\|_2} \propto \frac{y_{\text{ctrl}}}{y_{\text{stim}}} \cdot \frac{\|\nabla_x y_{\text{stim}}\|_2}{\|\nabla_x y_{\text{ctrl}}\|_2}$$

This makes a sharp, falsifiable prediction: gradient L2 norms should *shrink* (<1.0) on induced genes, remain near 1.0 on constitutive genes, and *expand* (>1.0) on downregulated genes. All three predictions hold across arms (Figure 1C–D, Table 1). Across all 155 Arm A genes, `log2(||g_stim||_2 / ||g_ctrl||_2)` correlated negatively with `Δscalar_score` (ρ = -0.441, p = 8.94×10^-9; Pearson r = -0.486) and positively with the theoretical log-compression predictor `log2((y_ctrl + 10)/(y_stim + 10))` (ρ = +0.409, p = 1.26×10^-7). Stratified medians followed exact mirror symmetry: `isg_up` = 0.852 (72.5% < 1, one-sided Wilcoxon p = 4.78×10^-6), `reqtl_extra` = 0.923 (75.0% < 1, p = 0.0181), `constitutive_ctrl` = 1.002 (51.4% > 1, two-sided p = 0.565), and `downregulated` = 1.049 in Arm A (55.0% > 1, p = 0.174), sharpening in Arm B target holdout to 1.117 (80.0% > 1, one-sided Wilcoxon p = 0.0053; Arm B global ρ = -0.462, p = 1.49×10^-9) and in Arm C `FOLD_1` to 1.103 (ρ = -0.540, p = 0.0021).

#### Table 1. Scale vs. rewiring, log-space compression, cross-arm replication, and cross-modality validation

| Experiment / Stratum | n | Med. Δscalar | Med. L2 ratio | Med. cos | Rewire 1-cos² | Key Test / Cross-Arm ρ |
|---|---:|---:|---:|---:|---:|---|
| *Phase 0 Resampling Noise Floor (5 Canonical ISGs)* | | | | | | |
| Same-condition (`A` vs. `B`) | 10 | 0.018† | 0.992 | 0.9984 | 0.31% | Noise floor (`1-cos = 0.00157`) |
| Stim vs. Ctrl (`A` and `B`) | 10 | +3.017 | 0.728 | 0.7109 | 49.4% | **184.7× SNR** on `(1-cos)` |
| *Monocyte Arm A (Matched Full, `ALL_FOLDS`, 310 calls)* | | | | | | |
| `isg_up` | 80 | +1.826 | 0.852 | 0.814 | 33.7% | L2<1: p=4.78×10^-6; vs. ctrl p=1.29×10^-6 |
| `reqtl_extra` | 20 | +0.833 | 0.923 | 0.803 | 35.4% | L2<1: p=0.0181; vs. ctrl p=0.0062 |
| `constitutive_ctrl` | 35 | -0.143 | 1.002 | 0.915 | 16.2% | L2≈1: p=0.565 (null baseline) |
| `downregulated` | 20 | -0.376 | 1.049 | 0.897 | 19.5% | Global log2 L2 vs. Δsc.: ρ=-0.441 (p=8.94×10^-9) |
| *Monocyte Ablation Arms (Replication vs. Arm A)* | | | | | | |
| Arm B (155-Gene Holdout) | 155 | +0.436 | 1.008 | 0.928 | 13.8% | Δsc. ρ=0.967; cos ρ=0.932; Down L2=1.117 (p=0.0053) |
| Arm C (`FOLD_1` Leakage) | 30 | +0.600 | 0.889 | 0.810 | 34.3% | Δsc. ρ=0.932; cos ρ=0.880; ISG L2=0.660 |
| Arm D (Donor `1015` only) | 15 | +0.097 | 0.924 | 0.880 | 22.6% | Δsc. ρ=0.996; cos ρ=0.996 |
| Arm D (Donor `1256` only) | 15 | +0.180 | 0.880 | 0.831 | 31.0% | Δsc. ρ=1.000; cos ρ=0.968 |
| *Cross-Modality Replication: K562 GATA1 CRISPRi KD (60 calls)* | | | | | | |
| `erythroid_down` | 15 | -1.359 | **1.341** | 0.805 | 35.3% | L2>1: 73.3%, Wilcoxon p=0.0075 |
| `myeloid_up` | 10 | +0.798 | **0.910** | 0.894 | 20.1% | L2<1: 70.0%, p=0.0322; vs. ery. p=0.0042 |
| `constitutive_ctrl` | 5 | -0.070 | 0.811 | 0.873 | 23.8% | Global log2 L2 vs. Δsc.: ρ=-0.472 (p=0.0084) |

*†Absolute median `|Δscalar_score|` across same-condition pairs. K562 Δscalar vs. observed log2FC: ρ = 0.819 (p = 3.08×10^-8).*

---

### 2.3 Sequence-Specific IFN-β Motif Rewiring Across Promoters and Distal Enhancers

To test whether orthogonal gradient rewiring targets biologically correct regulatory syntax rather than diffuse noise, we reconstructed exact 131,072 bp GRCh38 DNA sequences from the reference-masked gradient channels and scanned all 11 real JASPAR CORE vertebrate PWMs [11] (7 IFN-β/JAK-STAT/IRF TFs vs. 4 negative-control myeloid/constitutive TFs: `SPI1`, `CEBPA`, `CTCF`, `SP1`) at calibrated p < 10^-4 background thresholds using analytic Mann–Whitney U rank-sum AUROC and autocorrelation-preserving circular-shift permutations (n = 500; Figure 2).

![Figure 2: JASPAR IFN-β/ISRE motif enrichment in differential input gradients](figures/fig2_motif_enrichment_isre_tracks.png)

*Figure 2. JASPAR IFN-β/ISRE motif enrichment in differential input gradients. (A) Analytic rank-sum AUROC on L2-normalized differential saliency across all 7 IFN-β TFs and 4 negative controls in Arm A; stars denote circular-shift permutation p < 0.05. (B) Raw vs. L2-normalized differential saliency across gene strata and regions. (C–D) Single-bp L2-normalized differential saliency tracks around the canonical TSS (±2 kb) of ISG15 and IFIT1 with real JASPAR ISRE/IRF hits (p < 10^-4).*

Every single one of the 7 IFN-β TFs showed strong, circular-shift-significant enrichment on L2-normalized differential saliency (`|g_stim|/||g_stim||_2 - |g_ctrl|/||g_ctrl||_2`) across `isg_up` loci, with the strongest separation in distal >2 kb enhancers (Figure 2A–B):

- **Distal >2 kb (`isg_up`, Arm A):** `IRF9` AUROC = 0.713 (n = 2,053 hits, MWU p = 4.52×10^-245, circular-shift perm p = 0.002), `IRF7` = 0.680 (p = 7.15×10^-203), `STAT1::STAT2` (ISRE) = 0.642 (n = 4,883, p = 1.27×10^-256), `IRF1` = 0.632 (p = 8.17×10^-213), `IRF3` = 0.624 (p = 1.35×10^-151), `STAT1` (GAS) = 0.601 (p = 1.27×10^-74), and `STAT2` = 0.583 (p = 7.92×10^-129), all achieving p_perm = 0.002.
- **Active depletion of baseline myeloid lineage TFs:** All 4 negative-control TFs stayed at or below 0.50 (p_perm ∈ [0.75, 1.00]). Constitutive monocyte pioneer factors `CEBPA` (distal AUROC = 0.328) and `SPI1`/PU.1 (0.431) were actively *depleted* relative to background, whereas architectural `CTCF` (0.498) and housekeeping `SP1` (0.482) remained strictly neutral.
- **Why L2-normalization matters at promoters:** Because global ISG gradient L2 norms compress by 0.852× under log-space scaling, raw unnormalized differences (`|g_stim| - |g_ctrl|`) masked proximal ±2 kb ISRE/IRF enrichment (`STAT1::STAT2` raw 0.505 vs. normalized 0.570, p_perm = 0.002; `IRF7` raw 0.496 vs. normalized 0.612, p_perm = 0.002; Figure 2B). Direct base-pair tracks on *ISG15* and *IFIT1* confirm that normalized positive peaks align tightly onto JASPAR ISRE/IRF motifs immediately upstream of the TSS (Figure 2C–D).
- **Survival under Target Holdout (Arm B) and `FOLD_1` (Arm C):** Dropping all 155 target genes from the conditioning matrix actually *sharpened* proximal `isg_up` IFN motif enrichment (`IRF7` 0.668, `IRF9` 0.631, `IRF1` 0.624, `IRF3` 0.611, `STAT1::STAT2` 0.591; all p_perm = 0.002; all 4 negative controls 0.414–0.493) and preserved distal enrichment (`IRF9` 0.681, p = 1.54×10^-176; `CEBPA` 0.339). Arm C (`FOLD_1`) replicated distal `IRF9` = 0.751 (p = 5.07×10^-74) and `IRF7` = 0.711. Even proximal ISRE hits near `constitutive_ctrl` genes received boosted attribution (`STAT1::STAT2` = 0.778, p_perm = 0.002), indicating a genome-wide trans-regulatory prior for IFN-β motifs.

---

### 2.4 Resolving the Response-eQTL Paradox: Sub-Multiplicative Dilution, Distance Decay, and Motif-Localized Escape

To directly connect cis-regulatory rewiring to He et al.'s variant-scoring paradox, we curated 17 primary human monocyte and macrophage SuSiE fine-mapped credible-set archives from the eQTL Catalogue [5] spanning naive and IFN/viral/LPS-stimulated states (Fairfax 2014 [6], Quach 2016 [7], Alasoo 2018 [8], BLUEPRINT, Kim-Hellmuth 2017 [9], and Randolph 2021 [10]). Filtering strictly to variants within our 155 Arm A 131,072 bp windows yielded 11,450 credible-set records and 134 unique PIP ≥ 0.5 gene–variant targets: 70 IFN/viral stimulus-specific response-eQTLs (paired naive PIP < 0.1) and 64 naive/shared or LPS control eQTLs. Paired `score_variant` (`GeneMaskLFCScorer`, `ctrl` vs. `stim`, 268 API calls) succeeded on all 134 variants, with 131/134 matching the target gene in `tidy_scores` (67 IFN/viral reQTLs, 64 naive/LPS controls; 3 distal targets fell outside the variant's returned gene list).

![Figure 3: Monocyte fine-mapped response-eQTL propagation and sub-multiplicative baseline dilution](figures/fig3_reqtl_gradient_vs_score_variant.png)

*Figure 3. Monocyte fine-mapped response-eQTL propagation and sub-multiplicative baseline dilution (n = 131 scored PIP ≥ 0.5 variants). (A) Paired `|s_ctrl|` vs. `|s_stim|` across 67 IFN/viral reQTLs and 64 naive/LPS controls. (B) Local ±10 bp differential gradient L2 norm predicts `|Δscore_variant|` (ρ = 0.586, p = 1.93×10^-13). (C) Stimulated `score_variant` correlates with observed monocyte eQTL β on IFN/viral reQTLs (ρ = 0.473, p = 5.23×10^-5, 67.2% sign agreement). (D) Exact natural-log vs. linear-CPM delta ratio showing sub-multiplicative dilution (upper-left quadrant).*

#### Local differential gradients faithfully propagate to `score_variant`

Across all n = 131 scored PIP ≥ 0.5 loci, local ±10 bp L2-normalized differential gradient energy strongly predicted `|Δscore_variant|` (ρ = +0.588, p = 1.57×10^-13; raw ±10 bp ρ = +0.586, p = 1.93×10^-13; Figure 3B). Among the 67 IFN/viral reQTLs, propagation reached ρ = +0.653 (p = 2.09×10^-9), and among the 15 proximal (≤2 kb) reQTLs, single-bp `Δg_ref` predicted signed `Δscore_variant` with ρ = -0.900 (p = 4.87×10^-6). Moreover, stimulated `score_variant` itself showed significant concordance with observed monocyte eQTL effect sizes (ρ = +0.473, p = 5.23×10^-5, 67.2% sign agreement across 67 reQTLs; ρ = +0.800, p = 3.42×10^-4 proximally; Figure 3C). Yet raw interaction scores (`Δscore_variant = s_stim - s_ctrl`) showed *zero* global correlation with observed β (ρ = -0.071, p = 0.566)—reproducing the He et al. paradox verbatim.

#### Mechanism 1: Sub-multiplicative log-space baseline dilution (confirmed by naive/LPS positive control)

Converting paired `raw_score` into linear-space predicted expression deltas via our verified identity `Δ_lin = exp(scalar_score) · (exp(raw_score) - 1)` exposes widespread *sub-multiplicative dilution* (Figure 3D): when IFN-β elevates a gene's baseline `y_ref` by 5–20×, any variant whose absolute linear effect `|Δ_lin|` grows by a smaller factor (e.g., 2–7×) necessarily *shrinks* in log-ratio space (`|s_stim| < |s_ctrl|`), flipping the sign of `Δraw_score = s_stim - s_ctrl` opposite to `s_stim`. On *MX1* `rs464138`, `|s|` shrank 0.56× (-0.175 → -0.099) even as `Δ_lin` grew 7.16× (-18.4 → -131.7 CPM) against a 12.22× baseline jump. Across all 57 `isg_up` eQTLs, 57.9% compressed in log-space while 75.4% grew in linear CPM (median `|Δ_lin,stim|/|Δ_lin,ctrl|` = 2.38×; 60.6% of compressed variants grew in linear space).

Our 64 non-IFN-reQTL control eQTLs (49 naive/shared constitutive + 15 LPS-only) provide a decisive positive control (Table 2): naive/shared constitutive eQTLs sitting on ISGs (n = 33; median Δscalar = +0.979) underwent the *exact same* log-space compression (median `|s_stim|/|s_ctrl|` = 0.744×, Wilcoxon <1: p = 0.0222; `isg_up` n = 18: 0.590×, 77.8% compressed) with 42.4% sub-multiplicatively diluted (63.6% of compressed grew in linear CPM). By contrast, naive/shared and LPS control eQTLs on `constitutive_ctrl` (n = 13) and `downregulated` (n = 7) genes exhibited **0.0% (0/20)** sub-multiplicative dilution. Thus, log-space compression on non-motif ISG variants is a pure baseline-elevation artifact.

#### Table 2. 2×2 Distance × IFN-Motif stratification of IFN/viral reQTLs (n = 67), Fisher's exact PWM sensitivity sweep, and naive/LPS control dilution check (n = 64)

| Stratum / Contrast | n | Med. `|s_s|/|s_c|` | Med. `|Δ_lin|` | Comp. (%) | Diluted (%) | Log Sign | Lin Sign |
|---|---:|---:|---:|---:|---:|---|---|
| *Panel A: 2×2 Stratification of 67 IFN/Viral reQTLs at p < 10^-4* | | | | | | | |
| Proximal ≤2 kb × **INSIDE IFN** | 6 | **1.32×** | **2.62×** | 33.3% | 16.7% | **83.3% (5/6)** | **100.0% (6/6)** |
| Proximal ≤2 kb × OUTSIDE IFN | 9 | **0.70×** | 1.40× | **88.9%** | **66.7%** | **11.1% (1/9)** | 44.4% (4/9) |
| Distal >2 kb × **INSIDE IFN** | 4 | 1.03× | 0.97× | 50.0% | 25.0% | **100.0% (4/4)** | 50.0% (2/4) |
| Distal >2 kb × OUTSIDE IFN | 48 | 1.12× | 1.97× | 45.8% | 20.8% | 52.1% (25/48) | 52.1% (25/48) |
| *Panel B: Exact Fisher Tests Across PWM Threshold Sensitivity Sweep* | | | | | | | |
| p < 10^-4: Prox IN (6) vs. Prox OUT (9) | 15 | Log OR = 40.0, **p_2 = 0.0110** | | | | Lin OR = ∞, p_2 = 0.0440 | |
| p < 10^-4: All IN (10) vs. Prox OUT (9) | 19 | Log OR = 72.0, **p_2 = 0.00109** | | | | Amp OR = 12.0, p_1 = 0.0399 | |
| p < 10^-4: All IN (10) vs. All OUT (57) | 67 | Log OR = 10.73, **p_2 = 0.0141** | | | | Lin OR = 3.86, p_1 = 0.0842 | |
| p < 5×10^-4: Prox IN (7) vs. Prox OUT (8) | 15 | Log 71.4% vs. 12.5%, OR = 17.5, **p_2 = 0.0406** | | | | All IN (19) vs. Prox OUT: p_2 = 0.0329 | |
| p < 10^-3: Prox IN (7) vs. Prox OUT (8) | 15 | Log 71.4% vs. 12.5%, OR = 17.5, **p_2 = 0.0406** | | | | Dist IN (19): `|s_s|/|s_c|` = **1.65×** | |
| *Panel C: Positive Control — 64 Non-IFN-reQTL PIP ≥ 0.5 Controls* | | | | | | | |
| Naive/Shared on ISGs (`isg_up+extra`) | 33 | **0.744×** | 2.06× | 66.7% | **42.4%** | Wilcoxon <1: **p = 0.0222** (`isg_up` 0.590×) | |
| All 64 Controls on ISGs | 44 | **0.779×** | 2.08× | 68.2% | **43.2%** | Wilcoxon <1: **p = 0.0176** | |
| All 64 Controls on `constitutive_ctrl` | 13 | 0.67× | 0.53× | 61.5% | **0.0%** | Wilcoxon vs. 1: p = 0.735 (0/13 diluted) | |
| All 64 Controls on `downregulated` | 7 | 1.12× | 0.94× | 42.9% | **0.0%** | 0/7 diluted | |

#### Mechanism 2: 2×2 motif-localized escape vs. 13.9× distance decay

Stratifying the 67 IFN/viral reQTLs by TSS distance (≤2 kb vs. >2 kb) and IFN-motif overlap (within ±10 bp of any of the 7 IFN-β PWMs at p < 10^-4) cleanly separates working from failing regimes (Table 2, Supplementary Table S1):

1. **Proximal + inside IFN motif (n = 6):** These variants *escape* log-space dilution, amplifying to median `|s_stim|/|s_ctrl|` = 1.32× (2.62× linear), zero sign flips, stimulated ρ = +0.943 (p = 0.0048) against observed β, and **83.3% (5/6) log-space / 100.0% (6/6) linear-space interaction sign concordance** (e.g., *IGFBP4* `rs10305283` 2.38×, *GPR141* `rs73111399` 1.72×, *PDGFRL* `rs2705051` 1.23×; even *RSAD2* `rs75460609` grew 23.51× in linear CPM).
2. **Proximal + outside IFN motif (n = 9):** Because these variants do not directly perturb an IFN motif, baseline elevation crushes them via sub-multiplicative dilution (88.9% compressed, median 0.70×, 66.7% growing in linear CPM), causing systematic sign inversion in `Δraw_score` (ρ = -0.883, p = 0.0016; only 1/9 = 11.1% log sign concordance vs. 5/6 = 83.3% inside-motif, exact Fisher OR = 40.0, two-sided p = 0.0110; linear sign concordance 6/6 vs. 4/9, p = 0.0440).
3. **Distal + inside IFN motif (n = 4 at p < 10^-4; n = 19 at p < 10^-3):** Even >2 kb from the TSS, motif-overlapping variants escape dilution (*HRASLS2* `rs34812823` at -10.3 kb flips +0.0063 → -0.0151, 2.39× log / 75.9× linear, matching β = -0.646; 4/4 = 100% log sign concordance at p < 10^-4; median `|s_s|/|s_c|` = 1.65× at p < 10^-3). Pooling all motif-overlapping reQTLs at p < 10^-4 yields 9/10 (90.0%) log sign concordance vs. 1/9 (11.1%) proximal outside (OR = 72.0, p = 0.00109) and vs. 26/57 (45.6%) all outside (OR = 10.73, p = 0.0141). Proximal inside-vs-outside remains significant across the full PWM sensitivity sweep (p < 5×10^-4 and p < 10^-3: 71.4% vs. 12.5%, OR = 17.5, p = 0.0406).
4. **Distal + outside IFN motif (n = 48 at p < 10^-4):** Across all 67 reQTLs (and all 131 PIP ≥ 0.5 variants), predicted variant effects decay steeply with `log10(|dist_TSS| + 1)`: `|s_ctrl|` ρ = -0.425 (p = 3.40×10^-4; all 131: ρ = -0.390, p = 4.13×10^-6), `|Δs|` ρ = -0.453 (p = 1.19×10^-4), and local ±10 bp Δg L2 ρ = -0.523 (p = 5.67×10^-6). Median `|s_ctrl|` drops 7.4× immediately past 2 kb (0.0507 → 0.00685 at 2–10 kb) and 13.9× by 30–65.5 kb (0.00366, while ±10 bp Δg decays 49×: 0.0455 → 0.00093). Thus 72% (48/67) of fine-mapped reQTLs sit in a distal, non-motif low-amplitude regime (~0.004) with 29%–36% sign-flip noise, drowning out global unstratified benchmarks.

---

### 2.5 Training-Free `encode_cells()` Latent Geometry Across Primary Monocytes and K562

To verify that AlphaGenome 2's upstream 256-dimensional `encode_cells()` embedding space cleanly separates biological perturbation state from donor and technical batch confounders prior to sequence conditioning, we audited both datasets using strictly training-free Euclidean PERMANOVA, silhouette scores, and centroid displacement signal-to-noise ratios (Figure 4). In primary human CD14+ monocytes (n = 5,385 cells, 8 donors), IFN-β stimulus explained 12.4× more total variance than donor identity (marginal PERMANOVA R² = 0.265 vs. 0.021; conditional partial R² = 0.270, pseudo-F = 1992.7, p = 0.002 vs. donor partial R² = 0.029, F = 23.0), with Euclidean silhouette 0.237 (cosine 0.373) for stimulus versus -0.006 (cosine -0.020) for donor, centroid SNR `||Δ_stim||_2 / ||Δ_donor||_2` = 4.40×, and near-perfect cross-donor perturbation direction alignment (mean paired shift cosine consistency = 0.991). Similarly, in Replogle 2022 K562 CRISPRi [4] (n = 5,705 cells across 20 active essential-gene perturbations + NTC and 48 GEM-group batches), perturbation identity explained 6.33× more variance than GEM batch (R² = 0.204 vs. 0.032; partial R² = 0.209, F = 74.6, p = 0.005 vs. 0.038), with every single perturbation exceeding batch parity (mean centroid SNR = 2.43×, median 2.21×, led by *GATA1* at 3.74×).

![Figure 4: Training-free latent geometry of encode_cells() embeddings](figures/fig4_encode_cells_geometry_kang_k562.png)

*Figure 4. Training-free latent geometry of `encode_cells()` embeddings (pure NumPy SVD, PERMANOVA, silhouette, centroid SNR). (A–B) 2D SVD projection of all 5,385 Kang 2018 CD14+ monocyte singlets colored by IFN-β stimulus (partial R² = 0.270, silhouette 0.237) vs. 8 human donors (partial R² = 0.029, silhouette -0.006, centroid SNR = 4.40×, paired-donor cosine consistency = 0.991). (C) Replogle 2022 K562 CRISPRi per-perturbation centroid SNR relative to NTC GEM-group batch displacement across 20 essential perturbations (mean 2.43×, median 2.21×; GATA1 top at 3.74×).*

---

### 2.6 Cross-Modality Replication: Bidirectional Double Dissociation Under K562 *GATA1* CRISPRi

Motivated by *GATA1*'s top-ranked latent separation in K562 (3.74× SNR), we tested whether both log-space compression and motif-specific cis-rewiring generalize beyond cytokine signaling to an orthogonal genetic loss-of-function perturbation in a different cell type. We profiled 30 lineage-defining genes in K562 erythroleukemia cells conditioned on 108 *GATA1* CRISPRi knockdown cells vs. 256 non-targeting control (NTC) cells from Replogle et al. (2022) [4]: 15 downregulated erythroid targets (`erythroid_down`, median observed log2FC = -1.89), 10 derepressed myeloid targets (`myeloid_up`, +3.72), and 5 constitutive controls (60 API calls; Figure 5).

![Figure 5: Cross-modality replication and bidirectional double dissociation in K562 GATA1 CRISPRi knockdown](figures/fig5_k562_gata1_cross_modality.png)

*Figure 5. Cross-modality replication and bidirectional double dissociation in K562 GATA1 CRISPRi knockdown (n = 30 genes). (A) Mirror log-compression law holds in reverse: repressed `erythroid_down` genes inflate in gradient L2 norm (1.341×, Wilcoxon p = 0.0075), while derepressed `myeloid_up` genes compress (0.910×, p = 0.0322; global ρ = -0.472, p = 0.0084; Δscalar vs. observed log2FC ρ = 0.819). (B) Distal (>2 kb) L2-normalized motif AUROC reveals complete bidirectional rewiring: loss of `GATA1::TAL1` (0.255, p = 2.12×10^-55), `GATA1` (0.352), and `KLF1` (0.452), paired with gain of `SPI1`/PU.1 (0.648 / 0.632, p < 10^-48). (C) Example HBZ locus (±2.5 kb) showing sharp gradient loss directly over distal GATA1 and GATA1::TAL1 motifs.*

Every mechanistic prediction reversed cleanly in mirror image:

1. **Expression accuracy and mirror log-compression:** AlphaGenome 2 predicted held-out K562 *GATA1*-KD expression changes with Spearman ρ = 0.819 (p = 3.08×10^-8; 93.3% directional accuracy on `erythroid_down`, 90.0% on `myeloid_up`). Because *GATA1* loss *represses* erythroid genes and *induces* myeloid genes, gradient L2 ratios flipped relative to IFN-β: `erythroid_down` inflated to median 1.341× (73.3% > 1, one-sided Wilcoxon p = 0.0075), `myeloid_up` compressed to 0.910× (70.0% < 1, p = 0.0322; erythroid vs. myeloid MWU p = 0.0042), and `log2(||g_KD||_2 / ||g_NTC||_2)` correlated negatively with `Δscalar_score` at ρ = -0.472 (p = 0.0084; Figure 5A).
2. **Bidirectional motif double dissociation:** Distal (>2 kb) L2-normalized differential saliency lost erythroid master-regulator attribution—`GATA1::TAL1` AUROC = 0.255 on `erythroid_down` (p = 2.12×10^-55, p_perm = 0.0005) and 0.263 on `myeloid_up` (p = 1.10×10^-28); `GATA1` = 0.352 (p = 5.84×10^-14); `KLF1` = 0.452 (p = 1.34×10^-12)—while simultaneously *gaining* myeloid `SPI1`/PU.1 attribution (0.648 on `erythroid_down`, p = 3.03×10^-73; 0.632 on `myeloid_up`, p = 1.42×10^-49; proximal `myeloid_up` 0.636, p_perm = 0.0005; Figure 5B–C).
3. **Context-dependent signed GATA1–PU.1 antagonism (ruling out L2-renormalization spillover):** Checking *unnormalized* raw gradients (`k562_gata1_spi1_sign_check.json`) ruled out L2-renormalization artifact: raw `|g_KD|` at `SPI1` motifs (n = 1,245 hits) genuinely rose 1.96× on `erythroid_down` (raw-abs AUROC = 0.6463 vs. norm-abs 0.6456, p = 1.47×10^-61) and 1.27× on `myeloid_up` (raw-abs AUROC = 0.5934, p = 1.21×10^-21), while `GATA1::TAL1` fell in raw `|g|` across all three strata (0.326 / 0.267 / 0.287). Crucially, signed reference-base gradients revealed classic GATA1–PU.1 cross-antagonism: on `erythroid_down`, `SPI1` shifted strongly *negative* (65.0% negative raw signed diff, `AUROC_raw_signed_diff` = 0.4040, p = 1.66×10^-27; `CEBPA` 0.4061, p = 1.81×10^-9), consistent with PU.1 acting as a repressor of erythroid enhancers upon GATA1 depletion, whereas on `myeloid_up` `SPI1` showed zero repressive shift (50.8% negative, `AUROC_raw_signed_diff` = 0.5056, p = 0.566; direct MWU `erythroid_down` vs. `myeloid_up`: **p = 6.98×10^-22**).

---

## 3. Discussion and Limitations

Our results resolve the He et al. (2026) [2] paradox with a unified mechanistic picture: AlphaGenome 2 `cell_conditioning` *does* perform genuine, sequence-specific cis-regulatory rewiring driven by trans-state representations—shifting attribution onto 7/7 IFN-β motifs under IFN-β stimulation and flipping `GATA1::TAL1` → `SPI1` under *GATA1* CRISPRi even when all target genes are removed from the conditioning input. Two distinct structural bottlenecks explain why standard reQTL benchmarks register near-null performance for `Δraw_score = s_stim - s_ctrl`:

1. **Output-space scale mismatch (natural-log baseline dilution vs. INT-standardized eQTL β):** Because `GeneMaskLFCScorer` computes `ln(y_alt / y_ref)`, massive induction of an ISG's baseline expression `y_ref` automatically compresses log-ratio effects for every cis-element whose linear contribution does not scale super-multiplicatively with `y_ref`—including constitutive eQTLs on ISGs (0.590×) and proximal non-ISRE reQTLs (0.701×, 88.9% compressed), inverting `Δraw_score` sign (ρ = -0.883). Conversely, eQTL Catalogue effect sizes are inverse-normal-transformed (INT) within each condition, removing baseline mean shifts while standardizing variance. Importantly, while converting paired `raw_score` to linear-CPM delta (`Δ_lin`) cleanly diagnoses sub-multiplicative baseline dilution (and yields 6/6 sign concordance on proximal inside-motif reQTLs), we emphasize that `Δ_lin` is *not* a drop-in replacement scorer for INT-standardized reQTL benchmarks, because multiplying by `exp(scalar_score)` amplifies linear magnitude on any strongly induced gene regardless of whether a variant is truly condition-specific (as shown by 75.8% linear-CPM growth among naive/shared eQTLs on ISGs). Developing variance-calibrated or motif-conditioned interaction scores—rather than raw uncalibrated `Δln(y_alt / y_ref)`—is therefore a concrete methodological priority.
2. **Enhancer distance decay:** Over 70% of fine-mapped monocyte reQTLs lie >2 kb from the canonical TSS, where AlphaGenome 2's predicted variant amplitudes drop 7.4×–13.9× to a ~0.004 floor (and local differential gradient L2 drops 49×). Variants hitting canonical IFN motifs inside distal enhancers still show measurable escape (1.65× at p < 10^-3; 4/4 log-sign concordance at p < 10^-4), but distal variants outside canonical motifs are dominated by sign-flip noise.

**Limitations.** First, our proximal (≤2 kb) IFN/viral reQTL cohort is modest (n = 15: 6 inside and 9 outside IFN motifs at p < 10^-4); although Fisher's exact tests remain significant across all three PWM thresholds (p = 0.0110 to 0.0406), larger primary-cell response-eQTL compendia with matched within-study naive summary statistics will tighten precision. Second, our motif catalog focused on 7 canonical IFN-β PWMs and 4 myeloid/constitutive controls (plus 4 erythroid PWMs in K562); secondary inflammatory TFs (e.g., NF-κB, AP-1, STAT3) may account for subsets of non-ISRE proximal variants. Third, all evaluations used 131,072 bp windows (`SEQUENCE_LENGTH_100KB`); testing 500 kb or 1 Mb windows will clarify whether longer receptive fields recover very distal (>65 kb) response-eQTLs.

---

## 4. Methods

- **Single-cell preprocessing and disjoint splits:** Raw GEO supplementary files for Kang et al. (2018) GSE96583 batch 2 (GSM2560248 control, GSM2560249 IFN-β stimulated) were verified to contain non-negative integer UMI counts across 35,635 unique `ENSG` features, normalized for R-appended `-11` duplicate-barcode suffixes (100% alignment across 29,065 cells), and filtered to CD14+ monocyte singlets (5,385 cells: 2,785 ctrl, 2,600 stim across 8 donors). Largest-remainder proportional donor stratification (seeds 42/43) yielded disjoint 256 ctrl / 256 stim conditioning sets and 2,529 ctrl / 2,344 stim evaluation sets. Arm D sampled 256 ctrl / 256 stim cells deterministically from single donors `1015` and `1256`. K562 validation used 5,705 cells across 20 essential perturbations + NTC and 48 GEM groups from Replogle et al. (2022) (`GATA1` KD: all 108 cells vs. 256 NTC cells, seed 42).
- **Gene panels and GRCh38 coordinates:** Canonical GRCh38 primary-nuclear coordinates and TSS positions were retrieved via two-step Ensembl REST `POST /lookup/id` queries to construct exact 131,072 bp windows (`TSS ± 65,536 bp`) for all 155 Arm A protein-coding genes (80 `isg_up`, 35 `constitutive_ctrl`, 20 `downregulated`, 20 `reqtl_extra`). Arm B dropped all 155 Arm A `ENSG` columns from both conditioning AnnData matrices (35,480 genes remaining); Arm C evaluated a 30-gene stratified subset under `ModelVersion.FOLD_1`.
- **AlphaGenome 2 API calls and gradient decomposition:** All gradients used `predict_interval_gradients_batch` (`OutputType.SC_GENE_EXPRESSION_DENOISED`, `SEQUENCE_LENGTH_100KB`). Signed 1D reference gradients (`g = sum_b G[:, b]`) were decomposed into optimal scalar projection, L2 norm ratio, signed cosine similarity, and orthogonal rewiring energy (`1 - cos^2`) across full, proximal (±2 kb), and distal (>2 kb) masks. Variant scoring used `score_variants` with `GeneMaskLFCScorer(SC_GENE_EXPRESSION_DENOISED, DIFF_SUM)` on exact cached Arm A intervals.
- **JASPAR PWM scanning and circular-shift permutations:** Latest vertebrate CORE PFMs were fetched from JASPAR [11] (`STAT1` `MA0137.4`, `STAT1::STAT2` `MA0517.2`, `IRF1` `MA0050.4`, `IRF7` `MA0772.2`, `IRF9` `MA0653.1`, `IRF3` `MA1418.2`, `STAT2` `MA1623.2`, `SPI1` `MA0080.7`, `CEBPA` `MA0102.5`, `CTCF` `MA0139.2`, `SP1` `MA0079.5`; plus `GATA1` `MA0035.5`, `GATA2` `MA0036.4`, `GATA1::TAL1` `MA0140.3`, `KLF1` `MA0493.3`), converted to Dirichlet-smoothed log2-odds PWMs (`GC = 0.42`), calibrated by exact dynamic-programming background convolution (`p < 10^-4, 5×10^-4, 10^-3`), and evaluated via analytic Mann–Whitney U AUROC and circular-shift permutations (`n = 500` monocytes, `n = 2,000` K562).
- **Fine-mapped monocyte eQTLs and strictly training-free statistics:** 17 SuSiE credible-set datasets from the eQTL Catalogue were filtered strictly to Arm A 131,072 bp windows. Every statistical analysis across the entire study is strictly training-free: zero machine-learning classifiers, regressors, or fitted estimators touch any AlphaGenome 2 output.

---

## 5. Ethics, Terms of Service Compliance, and Reproducibility

This study analyzes exclusively public, de-identified human single-cell and eQTL summary datasets (GSE96583, Replogle 2022, eQTL Catalogue, JASPAR, Ensembl). To comply strictly with the AlphaGenome 2 API Terms of Service: (i) zero machine-learning models, classifiers, or regressors were trained on any AlphaGenome 2 output; (ii) zero AlphaGenome 1 weights were used; and (iii) zero raw per-gene gradient arrays or per-variant `score_variant` dumps are redistributed in tracked repository paths (all raw API caches reside exclusively in gitignored `results/raw/` and `results/cache/`). Analysis code is released under Apache 2.0.

```bash
python src/ag2_conditioning/prepare_gse96583.py
python src/ag2_conditioning/build_phase1_panel.py
python src/ag2_conditioning/motif_enrichment.py
python src/ag2_conditioning/fetch_monocyte_eqtls.py
python src/ag2_conditioning/finalize_arm_a_panel.py
python src/ag2_conditioning/phase1_run_gradients.py --arm all
python src/ag2_conditioning/phase1_run_score_variant.py --arm A --mode all_pip50
python src/ag2_conditioning/phase1_analyze.py --sv-mode all_pip50
python src/ag2_conditioning/phase1_reviewer2_audit.py
python src/ag2_conditioning/phase1_figures.py
```

**Use of AI Tools:** AI coding and writing assistants were used for code implementation, plotting, and manuscript editing/formatting. The author directed the study design, programmatically verified all reported results against primary experimental outputs, and takes full responsibility for the content of the manuscript.

---

## References

1. Google DeepMind. AlphaGenome 2: Unified DNA sequence modeling with zero-shot single-cell conditioning. *AlphaGenome 2 SDK and API Documentation*, 2026.
2. He, Y., et al. Evaluating zero-shot single-cell conditioning in AlphaGenome 2 across gene expression and response-eQTL benchmarks. *bioRxiv*, doi:10.64898/2026.11.16.767041v3, 2026.
3. Kang, H. M., et al. Multiplexed droplet single-cell RNA-sequencing using natural genetic variation. *Nature Biotechnology*, 36(1):89–94, 2018.
4. Replogle, J. M., et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell*, 185(14):2559–2575, 2022.
5. Kerimov, N., et al. A compendium of uniformly processed human gene expression and splicing quantitative trait loci. *Nature Genetics*, 53(9):1290–1299, 2021.
6. Fairfax, B. P., et al. Innate immune activity conditions the effect of regulatory variants upon monocyte gene expression. *Science*, 343(6175):1246949, 2014.
7. Quach, H., et al. Genetic adaptation and Neandertal admixture shaped the immune system of human populations. *Cell*, 167(3):643–656, 2016.
8. Alasoo, K., et al. Shared genetic effects on chromatin and gene expression indicate a role for enhancer priming in immune response. *Nature Genetics*, 50(3):424–431, 2018.
9. Kim-Hellmuth, S., et al. Genetic regulatory effects modified by immune activation contribute to autoimmune disease associations. *Nature Communications*, 8(1):266, 2017.
10. Randolph, H. E., et al. Genetic ancestry effects on the response to viral infection are pervasive but cell type specific. *Science*, 374(6571):1127–1133, 2021.
11. Rauluseviciute, I., et al. JASPAR 2024: 20th anniversary of the open-access database of transcription factor binding profiles. *Nucleic Acids Research*, 52(D1):D174–D182, 2024.

---

## Supplementary Material

### Supplementary Table S1. Row-by-row audit of all 15 proximal (≤2 kb) IFN/viral PIP ≥ 0.5 response-eQTLs

| Gene | rsID | Dist (bp) | Motif 10^-4 (TFs) | Naive PIP | β_ctrl | β_stim | Δβ | s_ctrl | s_stim | Δs | `|s_s|/|s_c|` | `|Δ_lin|` ratio | Log / Lin Sign |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **PDGFRL** | rs2705051 | -84 | **YES** (IRF7,IRF9) | 0.000 | unp. | +0.581 | +0.581 | +0.0669 | +0.0820 | +0.0151 | 1.23× | 2.34× | **Y / Y** |
| **RSAD2** | rs75460609 | -120 | **YES** (STAT1::2,IRF9) | 0.000 | unp. | -1.369 | -1.369 | -1.0779 | -0.5515 | +0.5264 | 0.51× | 23.51× | N / **Y** |
| **GPR141** | rs73111399 | -257 | **YES** (IRF3) | 0.000 | unp. | +1.163 | +1.163 | +0.1301 | +0.2239 | +0.0938 | 1.72× | 2.85× | **Y / Y** |
| **TGM1** | rs941504 | -1084 | **YES** (IRF3) | 0.000 | unp. | +0.727 | +0.727 | -0.0134 | -0.0004 | +0.0130 | 0.03× | 0.06× | **Y / Y** |
| **APOBEC3A** | rs7292690 | +1128 | **YES** (IRF3) | 0.000 | unp. | -0.411 | -0.411 | -0.0059 | -0.0084 | -0.0025 | 1.42× | 2.38× | **Y / Y** |
| **IGFBP4** | rs10305283 | +1695 | **YES** (STAT1::2,STAT2) | 0.000 | unp. | -1.330 | -1.330 | -0.1863 | -0.4442 | -0.2579 | 2.38× | 4.02× | **Y / Y** |
| SFT2D1† | rs34430737 | +715 | no (YES at 5×10^-4) | 0.000 | unp. | +0.723 | +0.723 | +0.0287 | -0.0000 | -0.0287 | 0.00× | 0.00× | N / N |
| PLAC8 | rs17006484 | -87 | no | 0.000 | unp. | +0.828 | +0.828 | +0.1211 | +0.1138 | -0.0072 | 0.94× | 2.79× | N / **Y** |
| HES4 | rs116904365 | -194 | no | 0.000 | unp. | +0.585 | +0.585 | +0.0507 | +0.0357 | -0.0149 | 0.71× | 1.75× | N / **Y** |
| ARL5B | rs11015435 | -288 | no | 0.044 | -0.365 | -1.073 | -0.708 | -0.5652 | -0.4620 | +0.1032 | 0.82× | 1.40× | N / **Y** |
| IFITM3 | rs6421983 | +466 | no | 0.000 | unp. | -0.676 | -0.676 | +0.0064 | +0.0118 | +0.0054 | 1.85× | 13.91× | N / N |
| DEFB1 | rs2702877 | -609 | no | 0.000 | unp. | +0.054 | +0.054 | +0.0056 | -0.0039 | -0.0095 | 0.70× | 1.13× | N / N |
| ANXA5* | rs2306413 | +642 | no | 1.000* | -0.154 | -0.621 | -0.468 | -0.0302 | -0.0133 | +0.0168 | 0.44× | 0.35× | N / N |
| HAPLN3 | rs16942442 | -757 | no | 0.000 | unp. | -0.602 | -0.602 | +0.0056 | +0.0023 | -0.0033 | 0.41× | 1.04× | **Y** / N |
| FAM26F* | rs117361304 | +1081 | no | 1.000* | -0.891 | -1.396 | -0.505 | -0.8452 | -0.3734 | +0.4718 | 0.44× | 4.50× | N / **Y** |

*†Matches `IRF1,STAT2` at p < 5×10^-4 / 10^-3. *Stimulus-specific (naive PIP < 0.1) in a monocyte dataset and paired amplifying reQTL (naive PIP = 1.0) in Alasoo 2018. Linear-CPM delta ratio is shown strictly as a mechanistic diagnostic of sub-multiplicative baseline dilution, not as a direct predictor of INT-standardized eQTL Catalogue betas.*

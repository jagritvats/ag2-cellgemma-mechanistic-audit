# Asymmetric Grounding, Sliding-Window Routing, and Decoder Calibration in CellGemma: A Mechanistic Audit and Training-Free Cross-Model Comparison

**Jagrit Vats**  
Independent Researcher, Bengaluru, India  
ORCID: [0009-0007-6256-031X](https://orcid.org/0009-0007-6256-031X)  
*December 2026*

---

## Abstract

Text-native single-cell perturbation models such as CellGemma (`google/cellgemma-e4b`, built on Gemma 4 E4B) translate multi-thousand-token cell-state prompts, SMILES chemical strings, and STRING protein-interaction descriptions into signed differentially expressed gene (DEG) lists decoded via an MLP `ExpressionDecoder`. Yet little is known about whether such models rely on drug-name memorization, verbatim knowledge-graph copying, internal biological inference, or decoder artifacts—or whether their latent perturbation geometry converges with sequence-to-function models such as AlphaGenome 2. Here we present a comprehensive mechanistic, architectural, and systems audit of CellGemma across primary Tahoe-100M small-molecule (`SW480`, n = 20 drugs across named clinical and code-named tiers) and Replogle 2022 K562 CRISPRi (n = 20 knockdowns) counterfactuals, paired with strictly training-free layerwise representational geometry against AlphaGenome 2 `encode_cells()` embeddings. First, we uncover a sharp *asymmetric grounding dissociation*: on Tahoe small molecules, drug-name memorization is decisively falsified—anonymizing names to `Compound_X` (`D1`) produces zero significant drop (Δr = -0.0069, p = 0.349), and under zero-MOA-overlap conflict (`D2_swap`) CellGemma follows SMILES over drug name on 19/20 (95%) compounds including 10/10 (100%) well-known clinical drugs (J50 = 0.806 vs. 0.232, Wilcoxon p = 3.81×10^-6), while 100× dose reduction (`D3`) strongly reshapes outputs (J50 = 0.176, Δr_pred = -0.0298, p = 0.0215). Conversely, on K562 CRISPRi, removing STRING context (`C1`) collapses NDCG@100 by -0.280 (0.784 → 0.503, p = 1.91×10^-6), and under zero-partner-overlap swap (`C3_swap`), 20/20 (100%) knockdowns follow swapped STRING partner identities over the target gene symbol (J50 = 0.521 vs. 0.035, p = 1.91×10^-6)—yet literal STRING-partner copying is only 1.86% (2.7× higher on false positives than true DEGs), proving semantic neighborhood inference rather than verbatim copying. Second, layerwise training-free Mantel RSA, debiased linear CKA, and mutual k-NN across all 43 layers against AlphaGenome 2 Δz expose a two-factor causal split behind `C1`'s collapse: Gemma 4's 512-token `sliding_attention` barrier at layers 0–4 breaks at the first `full_attention` layer (Layer 5), driving `C0` alignment at `Target:` to peak RSA = 0.850 (Layer 28), debiased CKA = 0.810 (Layer 27), and mKNN@5 = 0.730 (z = +9.99, p = 10^-4); causal routing interventions show ~0% length/topology effect, ~43% RSA / 65–69% CKA from 4,000-token sliding-window routing decay, and ~57% RSA / 31–35% CKA from real STRING partner semantics. Third, we expose an `ExpressionDecoder` `BatchNorm1d` list-length potency coupling that drives 96.2% of K562's 256→2048-token residual gain (vs. 30.5% in Tahoe) and causes a stark calibration guard split: fixing `(len_up, len_down)` to training means improves 19/20 (95%) active Stage B K562 knockdowns (RMSE 0.1266 → 0.1160) but degrades 0/5 (0%) weak unselected Phase 0 K562 knockdowns (+46.8% RMSE, 1.80× L2 overshoot), proving constant list-length override is unsafe across weak or null perturbations. Finally, anchor ablations confirm genuine internal residual subtraction (18/20 collapse under `M1_shuffle`, p = 1.34×10^-5), 5-seed `MeanDelta` consensus quantifies a 5× test-time compute trade-off (r_pred,std: 0.4608 → 0.4848, r_pred,bn0: 0.5143 → 0.5630), and a CPU-resident per-layer-embedding recipe yields >60× consumer-GPU speedup (2.68 GiB peak VRAM, 5.97–8.97 tok/s) with 1.000 sign parity (r_LFC = 0.9864) against `bf16`.

---

## 1. Introduction

Foundation models for single-cell perturbation biology have recently diverged into two distinct paradigms. Sequence-to-function models such as AlphaGenome 2 [1] map genomic DNA directly to expression conditioned on compressed single-cell transcriptomic latents (`encode_cells()`). By contrast, text-native perturbation language models such as CellGemma (`google/cellgemma-e4b`) [2], built atop the 8.45B-parameter Gemma 4 E4B architecture [3], serialize a baseline cell's top-1,000 expressed genes (`Source:`), a natural-language perturbation specification (chemical name, SMILES string, and concentration for small molecules; gene symbol plus STRING protein-interaction description for CRISPRi knockdowns), and a dataset-specific mean-shift anchor into a ~4,100–4,800-token prompt, autoregressively generate signed differentially expressed gene tokens (`+GENE`/`-GENE`), and map ranked token lists to continuous log1p expression deltas through a lightweight per-assay MLP `ExpressionDecoder` [2].

This hybrid LLM-plus-decoder design raises five urgent mechanistic and systems questions that standard aggregate benchmarks leave unanswered:

1. **Grounding vs. memorization and copying:** Do small-molecule predictions reflect chemical-structure reasoning from SMILES or drug-name memorization from pretraining? Do CRISPRi predictions exploit internal gene-biology representations, verbatim copying of STRING interaction partners from the prompt, or semantic neighborhood inference?
2. **Cross-model convergence and attention routing:** Does CellGemma's internal perturbation geometry align with an orthogonal DNA-trained encoder (AlphaGenome 2 `encode_cells()`) without training any mapping, and how does Gemma 4's hybrid 512-token `sliding_attention` / periodic `full_attention` schedule govern information flow across 4,000-token prompts?
3. **Decoder calibration vs. token-budget plateaus:** How much of CellGemma's accuracy gain between 256 and 2,048 generated tokens reflects genuine tail-gene biology versus `BatchNorm1d` amplitude un-blunting inside `ExpressionDecoder`, and is overriding list lengths to training means safe across weak or null perturbations?
4. **Residual arithmetic and sampling variance:** Does CellGemma genuinely subtract the prompt's mean-shift anchor internally, and how much variance does `t = 0.7` decoding introduce across random seeds?
5. **Consumer-GPU reproducibility:** Why does naive `device_map="auto"` collapse Gemma 4 E4B to ~0.08 tok/s under <4 GiB free VRAM, and can 4-bit NF4 quantization preserve `bf16` biological fidelity?

We answer all five questions through controlled counterfactual ablations on Tahoe-100M [4] and Replogle 2022 K562 [5], strictly training-free representational geometry [8, 9, 11], exact decoder decomposition, and hardware-level profiling.

---

## 2. Results

### 2.1 Asymmetric Perturbation Grounding: Tahoe Small Molecules (`D0–D3`) vs. K562 CRISPRi (`C0–C3`)

To test how CellGemma grounds perturbation identity across modalities, we constructed matched 20-perturbation counterfactual suites on Tahoe-100M `SW480` `plate3` (10 well-known clinical drugs vs. 10 opaque code-named compounds, all paired with zero-MOA-overlap partners) and Replogle 2022 K562 CRISPRi (the exact 20 active essential-gene knockdowns profiled in AlphaGenome 2 `encode_cells()`, paired with zero-STRING-partner-overlap donors; all 160 prompts evaluated at greedy `t = 0.0`, 512 tokens; Table 1).

#### Table 1. Asymmetric perturbation grounding across Tahoe small-molecule (`D0–D3`, n = 20) and K562 CRISPRi (`C0–C3_swap`, n = 20) counterfactuals

| Dataset / Arm | Perturbation Prompt | P@50 | NDCG@100 | r_pred,std | r_res,std | r_res,bn0 | J50 vs. base | Key Paired Test / Diagnostic |
|---|---|---:|---:|---:|---:|---:|---:|---|
| *Tahoe-100M SW480 Small Molecules (n = 20; `r_mean = 0.1942`, `bn0_art = 0.0000`)* | | | | | | | | |
| `D0` (Baseline) | Name + SMILES + 5 µM | 0.202 | 0.4241 | 0.2944 | 0.2199 | 0.2369 | 1.000 | Named 0.2898, Code 0.2990 |
| `D1` (Anon. Name) | `Compound_X` + SMILES | 0.203 | 0.4184 | 0.2875 | 0.2107 | 0.2292 | 0.692 | Δr = -0.0069 (p = 0.349 NS; Code -0.0009) |
| `D2_swap` (vs. Name i) | Name i + SMILES j (0 MOA) | 0.152 | 0.3481 | 0.2509 | 0.1620 | 0.1642 | 0.232 | Follows Name: **1/20 (5%)** |
| `D2_swap` (vs. SMILES j) | *Dual-scored vs. SMILES j* | 0.197 | 0.4063 | 0.2837 | 0.2051 | — | **0.806** | **19/20 follow SMILES** (p = 3.81×10^-6; Named **10/10**) |
| `D3` (100× Low Dose) | Name + SMILES + 0.05 µM | 0.155 | 0.3506 | 0.2646 | 0.1809 | 0.1846 | **0.176** | Δr_pred = -0.0298 (p = 0.0215); Δr_res = -0.0389 (p = 0.0400) |
| *Replogle 2022 K562 CRISPRi (n = 20 Active KDs; `r_mean = 0.5564`, `bn0_art <= 0.0033`)* | | | | | | | | |
| `C0` (Full STRING KG) | Symbol i + STRING(i) | 0.494 | 0.7835 | 0.5640 | 0.1973 | 0.4949 | 1.000 | Copy rate = 1.86% (FP 2.32% vs. TP 0.85%) |
| `C1` (Bare Symbol) | Symbol i only (no KG) | 0.231 | 0.5033 | 0.5241 | 0.0883 | 0.3012 | 0.196 | ΔNDCG = -0.280 (p = 1.91×10^-6); r_pred < r_mean |
| `C2` (Masked Topology) | Symbol i + masked KG(i) | 0.194 | 0.4532 | 0.5208 | 0.0860 | 0.2793 | 0.168 | `C1 - C2`: Δr_pred = +0.0032 (p = 0.674 NS) |
| `C3_swap` (vs. Sym. i) | Symbol i + STRING(j) | 0.046 | 0.1721 | 0.4861 | 0.0009 | 0.0498 | 0.035 | Self-pred(i) = 15%; Copy(i) = 0.70% |
| `C3_swap` (vs. KG j) | *Dual-scored vs. donor j* | **0.473** | **0.7484** | **0.5570** | **0.1795** | **0.4845** | **0.521** | **20/20 follow KG j** (p = 1.91×10^-6); Self(j) = 55%, Copy = 1.99% |

**Tahoe small molecules: SMILES structure dominates over drug names.** Replacing the drug name with `Compound_X` (`D1`) caused no statistically significant accuracy loss across all 20 drugs (Δr_pred,std = -0.0069, Wilcoxon p = 0.349; code-named tier -0.0009; named tier -0.0129; NDCG@100: 0.4241 → 0.4184, p = 0.546; Figure 1A). Under direct zero-MOA-overlap conflict (`D2_swap`, pairing drug name i with SMILES string j), CellGemma followed the **SMILES string over the drug name on 19/20 (95%) compounds**, with top-50 signed Jaccard J50 = 0.806 against SMILES donor `D0(j)` versus 0.232 against name target `D0(i)` (paired Wilcoxon p = 3.81×10^-6; Figure 1B). Critically, SMILES dominance was **unanimous (10/10 = 100%, p = 0.00195)** on well-known clinical drugs (e.g., Bortezomib, Trametinib, Panobinostat) and 9/10 (p = 0.00391) on code-named compounds. Reducing prompt concentration 100× (`D3`: 5 µM → 0.05 µM) dramatically rewrote predicted gene sets (J50 = 0.176 vs. `D0`) and significantly degraded accuracy against 5 µM ground truth (Δr_pred,std = -0.0298, p = 0.0215; Δr_res,std = -0.0389, p = 0.0400). Because every Tahoe arm emitted `(len_up, len_down) = (128, 128)`, the `BatchNorm1d` length-artifact component was identically 0.0000.

![Figure 1: Tahoe-100M small-molecule counterfactual audit (D0–D3)](figures/fig1_tahoe_smiles_vs_name.png)

*Figure 1. Tahoe-100M small-molecule counterfactual audit (`D0–D3`, n = 20 drugs across named clinical and code-named tiers). (A) Performance across `D0`, `D1` (`Compound_X`, p = 0.349 NS), `D2_swap`, and `D3` (100× lower dose, p = 0.0215). (B) Dual-scored `D2_swap`: 19/20 (95%) compounds—including 10/10 (100%) named clinical drugs—follow SMILES (`J50 = 0.806`) over drug name (`J50 = 0.232`, p = 3.81×10^-6).*

**K562 CRISPRi: unanimous STRING partner-identity dependence without verbatim copying.** In stark contrast, K562 CRISPRi predictions depend overwhelmingly on the STRING protein-interaction context [6] appended to the prompt (100% coverage of K562 vocabulary across 19,881 entries, median 15 K562 partners/entry; `kg_audit_summary.json`). Stripping STRING context (`C0 → C1`) unanimously degraded 20/20 knockdowns: NDCG@100 plunged by -0.280 (0.7835 → 0.5033, p = 1.91×10^-6), residual Pearson r_res,std fell more than half (0.1973 → 0.0883, p = 1.91×10^-6), and standard total Pearson r_pred,std dropped below the constant global mean-shift baseline (0.5241 < 0.5564; Figure 2A). Preserving exact sentence structure and interaction counts while masking partner symbols (`C2`) performed indistinguishably from bare symbol `C1` (`C1 - C2`: Δr_pred,std = +0.0032, p = 0.674 NS; Δr_res,std = +0.0023, p = 0.898 NS). Under zero-partner-overlap conflict (`C3_swap`), **20/20 (100%) knockdowns followed the swapped STRING KG j over target symbol i** across every metric (J50 = 0.521 vs. 0.035; NDCG@100 = 0.7484 vs. 0.1721; r_res,std = +0.1795 vs. +0.0009; r_res,bn0 = +0.4845 vs. +0.0498; all p = 1.91×10^-6; Figure 2B), with `bn0_length_artifact <= 0.0033` (>92–99.7% true LLM drop). Crucially, **verbatim STRING partner copying is NOT the mechanism** (Figure 2C): literal copy precision in `C0` is only 1.86% (2.7× higher on false positives 2.32% than on true DEGs 0.85%) and 1.99% for swapped donor partners in `C3_swap` (vs. 0.70% for i), yet self-prediction of the unmentioned donor target gene j jumped from 15% (for named i) to 55% (for absent j), proving semantic neighborhood inference rather than token regurgitation.

![Figure 2: K562 CRISPRi STRING-context ablation, conflict swap, and verbatim copy audit (C0–C3_swap)](figures/fig2_k562_string_conflict_and_copy.png)

*Figure 2. K562 CRISPRi STRING-context ablation, conflict swap, and verbatim copy audit (`C0–C3_swap`, n = 20 knockdowns). (A) `C1` and `C2` collapse NDCG@100 by -0.280 to -0.330 (p = 1.91×10^-6); `C1` vs. `C2` is null (p = 0.674). (B) Under `C3_swap`, 20/20 follow swapped STRING KG j (`J50 = 0.521` vs. `0.035`, p = 1.91×10^-6). (C) Literal copy precision is only 1.86% in `C0` (2.32% FP vs. 0.85% TP) and 1.99% in `C3_swap`, while self-prediction flips 15% → 55%.*

---

### 2.2 Gemma 4 Sliding-Window Routing and Training-Free Cross-Model Alignment with AlphaGenome 2

To separate *missing internal biology* from *architectural routing across 4,000-token prompts*, we extracted residual-stream hidden states across all 43 layers (Layer 0 embedding + 42 decoder layers, d = 2,560) for the exact 20 K562 knockdowns on *one identical fixed shared `Source:` cell prompt* across six causal prompt conditions, and compared their 20×20 representational geometry against AlphaGenome 2 `encode_cells()` perturbation shifts (`Δz ∈ R^{20×256}`, mean centroid SNR = 2.43×, led by *GATA1* at 3.74×; `k562_encode_cells_geometry.json`) using strictly training-free Mantel RSA [8], Song/Murphy debiased linear CKA [9, 10], and mutual k-NN (`mKNN@{3,5}` [11], 10,000 exact permutations; Table 2, Figure 3).

#### Table 2. Training-free layerwise cross-model alignment between CellGemma-E4B hidden states (Layers 0–42) and AlphaGenome 2 `encode_cells()` Δz across 20 K562 CRISPRi knockdowns (10,000 permutations, fixed shared `Source:`)

| Condition / Probe | Causal Role | L0 RSA | L7 RSA | Peak RSA (Layer) | Peak Deb. CKA (Layer) | Peak mKNN@5 (z) | Mantel p |
|---|---|---:|---:|---:|---:|---:|---:|
| `C0_target_last` | Full STRING KG at `Target:` | 0.000 | +0.414 | **+0.850** (L28) | **+0.810** (L27) | **0.730** (+9.99, L27) | 10^-4 |
| `C0_pert_mean` | Full STRING KG local tokens | +0.779 | +0.355 | +0.814 (L15) | +0.807 (L18) | 0.640 (+8.18, L22) | 10^-4 |
| `C1_pert_mean` | Bare symbol local tokens | +0.203 | **+0.750** | **+0.750** (L7) | **+0.807** (L7) | 0.550 (+6.12, L7) | 10^-4 |
| `C1_target_last` | Bare symbol 4k tokens upstream | 0.000 | -0.011 | +0.188 (L36) | +0.300 (L23) | 0.450 (+4.01, L21) | 0.0046 |
| `C1_late_only_target_last` | Bare symbol placed right before `Target:` | 0.000 | +0.066 | **+0.475** (L17) | **+0.633** (L27) | 0.520 (+5.68, L18) | 10^-4 |
| `C1_repeat_late_target_last` | Bare symbol repeated right before `Target:` | 0.000 | +0.034 | +0.432 (L22) | **+0.650** (L27) | **0.580** (+7.03, L18) | 0.0002 |
| `C2_target_last` | Masked KG topology (no partner names) | 0.000 | +0.035 | +0.188 (L37) | +0.237 (L33) | 0.420 (+3.51, L20) | 0.0026 |
| `C1_pad_target_last` | Length-matched neutral filler padding | 0.000 | -0.004 | +0.090 (L17) | +0.286 (L36) | 0.440 (+3.87, L13) | 0.101 NS |

![Figure 3: Training-free layerwise representational alignment between CellGemma-E4B and AlphaGenome 2 encode_cells() Δz](figures/fig3_phase2_layerwise_rsa_cka_routing.png)

*Figure 3. Training-free layerwise representational alignment between CellGemma-E4B and AlphaGenome 2 `encode_cells()` Δz across 20 K562 knockdowns. (A) Mantel RSA Spearman r and (B) debiased linear CKA across all 43 layers; dotted lines mark `full_attention` layers (5, 11, 17, 23, 29, 35, 41) and gold shading marks Layer 5. (C) Peak alignment and exact two-factor causal split of the `C1 → C0` gap: ~0% length/topology, 43% RSA / 65% CKA routing decay, and 57% RSA / 35% CKA STRING partner semantics.*

Four mechanistic findings emerge directly from Table 2 and Figure 3:

1. **Multi-layer biological computation beyond token embeddings (Layer 0 vs. Layer 7):** At `C1_pert_mean` (bare gene symbol only), Layer 0 token embeddings exhibit weak alignment with AlphaGenome 2 Δz (RSA = +0.203), whereas by Layer 7 alignment surges to RSA = +0.750 and debiased CKA = +0.807 (p = 10^-4). CellGemma *does* possess rich internal biological representations of bare gene symbols computed across early transformer layers (whereas `C0_pert_mean` starts high at L0 RSA = +0.779 due to shared neighborhood tokens).
2. **Gemma 4's 512-token `sliding_attention` barrier and Layer-5 emergence:** Layers 0–4 use strictly local 512-token `sliding_attention`, preventing `Target:` from attending to perturbation text positioned ~4,000 tokens earlier (L0–L4 RSA ≈ 0.00). Immediately after the first `full_attention` layer (Layer 5), `C0_target_last` jumps to RSA = +0.414 / CKA = +0.532 by Layer 7 and peaks at **RSA = 0.850** (Layer 28), **debiased CKA = 0.810** (Layer 27), and **mKNN@5 = 0.730** (z = +9.99, p = 10^-4; vs. 0.263 chance), while `C1_target_last` stays flat (+0.188 peak).
3. **Exact two-factor causal decomposition of the `C1 → C0` routing collapse:** (i) *Length and topology contribute ~0%*: `C1_pad` (RSA = +0.090, p = 0.101 NS) and `C2` (+0.188) provide zero rescue. (ii) *4,000-token sliding-window routing decay accounts for ~43% of RSA and 65–69% of CKA*: moving the bare gene symbol directly before `Target:` (`C1_late_only`) rescues alignment from +0.188 → +0.475 RSA (43.4% of the gap) and +0.300 → +0.633 CKA (65.3%; `C1_repeat_late`: +0.432 RSA, +0.650 CKA [68.5%], mKNN@5 = 0.580, z = +7.03). (iii) *Real STRING partner semantics account for the remaining ~57% of RSA and 31–35% of CKA*.
4. **Cross-modality cytokine convergence on primary CD14+ monocytes:** Zero-shot `parse` `IFNB1` generation on held-out Kang 2018 CD14+ monocytes (`parse_ifnb1_cross_model.json`; 147/155 matched Arm A genes) yielded strong cross-model agreement between CellGemma predicted LFC and AlphaGenome 2 Δscalar_score (Spearman ρ = +0.608, p = 3.23×10^-16) and positive correlation with AlphaGenome 2 distal >2 kb gradient rewiring energy (ρ = +0.320, p = 7.60×10^-5).

---

### 2.3 `ExpressionDecoder` Pathology (`E1`), Token Plateau Decomposition, and the `bn0_mean` Calibration Guard

Auditing the 3-layer MLP `ExpressionDecoder` (12-dim input passed through `BatchNorm1d` `bn0`, including `control_expression`, `rank`, `len_up`, and `len_down`) revealed a critical interaction between generation token budget and output amplitude calibration (Table 3, Figure 4).

#### Table 3. Decoder `E1` positive-Δ pathology, 256→2048-token plateau decomposition, and the two-sided `bn0_mean` calibration guard

| Cohort / Stratum (Decoder) | n | MSE Win | RMSE (Std) | RMSE (`bn0`) | Cal. Slope (Std→`bn0`) | r_pred (Std→`bn0`) | r_res (Std→`bn0`) |
|---|---:|---|---:|---:|---|---|---|
| *Panel A: Stage B Active K562 (`C0`, 512 tok, Matched to Top-20 `encode_cells` KDs)* | | | | | | | |
| All Stage B K562 | 20 | **19/20 (95%)** | 0.1266 | **0.1160** | 1.668 → **0.932** | 0.5640 → 0.6435 | 0.1973 → 0.4949 |
| Strong half (top true `||Δ||_2`) | 10 | 9/10 (90%) | 0.1380 | 0.1257 | 1.899 → 1.026 | 0.5820 → 0.6337 | 0.1923 → 0.4730 |
| Weak half (bottom true `||Δ||_2`) | 10 | 10/10 (100%) | 0.1153 | 0.1062 | 1.436 → 0.837 | 0.5460 → 0.6533 | 0.2023 → 0.5168 |
| *Panel B: Phase 0 Unselected K562 (n = 10, Strong vs. Weak Split)* | | | | | | | |
| Phase 0 K562 @256 Strong | 5 | **5/5 (100%)** | 0.1258 | 0.1168 | 1.541 → 0.926 | L2 ratio = 0.63× (-7.1% RMSE) | |
| Phase 0 K562 @256 Weak | 5 | **0/5 (0%)** | 0.0601 | **0.0847** | 0.501 → 0.263 | **+41.0% RMSE**, **1.61× L2 overshoot** | |
| Phase 0 K562 @512 Strong | 5 | **5/5 (100%)** | 0.1227 | **0.1132** | 1.460 → **0.891** | L2 ratio = 0.71× (-7.7% RMSE) | |
| Phase 0 K562 @512 Weak | 5 | **0/5 (0%)** | 0.0615 | **0.0903** | 0.468 → **0.251** | **+46.8% RMSE**, **1.80× L2 overshoot** | |
| *Panel C: Stage B Tahoe `SW480` (`D0`, 512 tok)* | | | | | | | |
| All Stage B Tahoe | 20 | 7/20 (35%) | 0.0531 | 0.0538 | 1.201 → 0.649 | 0.2944 → 0.2983 | 0.2199 → 0.2369 |
| Strong half (top true `||Δ||_2`) | 10 | 5/10 (50%) | 0.0594 | 0.0589 | 1.471 → 0.813 | 0.3224 → 0.3406 | 0.2578 → 0.2845 |
| Weak half (bottom true `||Δ||_2`) | 10 | **2/10 (20%)** | 0.0468 | **0.0487** | 0.931 → **0.485** | 0.2664 → 0.2559 | 0.1819 → 0.1892 |

**`E1` positive-Δ baseline bias and short-list sign inversion.** Static probing of `ExpressionDecoder` across `control_expression ∈ [0, 6]` (`decoder_e1_positive_bias.json`; Figure 4A) uncovered two regime-specific pathologies. In `tahoe`, even at training-mean list lengths (`len_up = 959.5, len_down = 785.6`), Rank 0 positive predictions are blunted by 41.0% at `ctrl = 0` relative to `ctrl = 4` (+0.3171 vs. +0.5374), worsening to 58.1% blunting under short lists (`short_50`: +0.1216 vs. +0.2902). In `k562` (`len_up = 1021.9, len_down = 624.7`), `short_50` drives *upregulated* Rank 0 outputs to ≤0 across all baselines (0.0000 at `ctrl = 0`, -0.0616 at `ctrl = 4`; `parse` drops from +2.297 to +0.693). In live generation on K562 *GATA1* at 128 tokens (`len_up = len_down = 32`; `token_plateau_sweep.json`), this `bn0` shift caused full sign inversion of residual correlation (r_res = -0.2655 at 128 tokens, flipping to +0.1591 at 512 tokens, +0.3255 at 2,048 tokens, and immediately to +0.3358 at 128 tokens under `bn0_mean` override).

**Additive decomposition of the 256 → 2048-token plateau.** Holding token prefixes fixed while substituting 2,048-token list lengths (`plateau_decomposition.json`; Figure 4B) revealed opposite regimes: on K562, **96.22%** of the 256 → 2048 residual gain (Δr_res = +0.1132) came purely from `bn0` amplitude un-blunting versus only **3.78%** from tail genes (57.3% sign accuracy on tokens 257–2,048). On Tahoe, by contrast, **69.52%** of the r_pred gain (Δr_pred = +0.0514; 63.62% of Δr_res = +0.0674) came from genuine tail-gene biology (72.6% sign accuracy on tokens 257–2,048; 74.9% on ranks 101–500) versus 30.48% from `bn0` un-blunting.

**Calibration guard: why `bn0_mean` is NOT a universally safe constant override.** On Stage B K562 (`C0`, n = 20), `bn0_mean` improved MSE on **19/20 (95%)** knockdowns (RMSE 0.1266 → 0.1160; slope 1.668 → 0.932; r_pred 0.5640 → 0.6435; r_res +0.1973 → +0.4949). However, on Phase 0 unselected K562 (n = 10), stratifying by true perturbation strength revealed an exact binary split: **5/5 (100%)** strong knockdowns improved (RMSE 0.1227 → 0.1132, slope 1.460 → 0.891 at 512 tokens), whereas **0/5 (0%)** weak knockdowns improved—suffering **+41.0% RMSE inflation at 256 tokens (+46.8% at 512 tokens)**, **1.61–1.80× L2 overshoot**, and slope collapse (0.468 → 0.251). Likewise, on Stage B Tahoe `D0`, the weak half suffered MSE degradation (0.00219 → 0.00238, 2/10 wins) and slope collapse (0.931 → 0.485). Stage B K562's 19/20 win is directly attributable to active-knockdown selection (matching top-20 `encode_cells()` KDs). Because `ExpressionDecoder` uses `(len_up, len_down)` as a **hard-wired perturbation potency proxy**, `bn0_mean` is *not* a universally safe constant override across weak or null perturbations.

![Figure 4: ExpressionDecoder E1 positive-Δ bias, 256→2048 plateau decomposition, and bn0_mean calibration guard](figures/fig4_e1_decoder_bn0_calibration.png)

*Figure 4. `ExpressionDecoder` `E1` positive-Δ bias, 256→2048-token plateau decomposition, and two-sided `bn0_mean` calibration guard. (A) Rank 0 positive-Δ curves showing Tahoe's 41.0% (58.1% `short_50`) low-baseline blunting and K562's `short_50` ≤0 collapse. (B) Additive 256→2048 gain split: 96.2% `bn0` vs. 3.8% tail in K562, reversed to 30.5% `bn0` vs. 69.5% tail in Tahoe. (C) Calibration guard showing 19/20 wins on active Stage B K562 and 5/5 on strong Phase 0 K562 vs. 0/5 (+46.8% RMSE) on weak Phase 0 K562.*

---

### 2.4 Internal Residual Arithmetic (`M1`) and 5× Test-Time Compute Consensus (`S1`)

#### Table 4. Mean-shift anchor perturbation (`M1`, n = 20) and 5× test-time compute consensus (`S1`, n = 10, seeds 101–105 at t = 0.7)

| Experiment / Arm | n | NDCG (Resid) | NDCG (Total Δ) | r_pred,std | r_pred,bn0 | RMSE (Std / `bn0`) | Key Test / Comparison |
|---|---:|---:|---:|---:|---:|---|---|
| *Panel A: `M1` Mean-Shift Anchor Perturbation (10 Tahoe + 10 K562; greedy t = 0.0)* | | | | | | | |
| `M0` (Normal Anchor) | 20 | 0.5943 | 0.6083 | 0.4418 | 0.4774 | — | Baseline residual prediction |
| `M1_zero` (Zero Anchor) | 20 | 0.5937 | **0.6227** | 0.4402 | 0.4790 | — | 15/20 shift toward total Δ (p = 0.0266; resid NS p = 0.812) |
| `M1_shuffle` (Permuted) | 20 | **0.4778** | 0.4812 | 0.4099 | 0.4158 | — | **18/20 collapse** (Δ = -0.1166, p = 1.34×10^-5) |
| *Panel B: `S1` Sampling Stochasticity & 5× Test-Time Compute Consensus (5 Tahoe + 5 K562)* | | | | | | | |
| Greedy (t = 0.0, 1×) | 10 | 0.6500 | — | 0.4608 | 0.5143 | 0.1058 / 0.0981 | r_res,std = 0.2421, r_res,bn0 = 0.4141 |
| Single Seed (t = 0.7, 1×) | 10 | 0.6322 | — | 0.4578 | 0.5192 | 0.1060 / 0.0982 | Seed–seed J50 = 0.384 ± 0.052 (*MED12* 0.194) |
| 5-Seed Borda (5×) | 10 | 0.6563 | — | 0.4664 | 0.5289 | 0.1057 / 0.0972 | Rank-averaged consensus |
| 5-Seed `MeanDelta` (5×) | 10 | — | — | **0.4848** | **0.5630** | **0.1055 / 0.0948** | Wins: 9/10 vs. greedy std; **10/10** vs. seed, Borda, greedy `bn0` |

Zeroing the prompt's mean-shift anchor (`M1_zero`) shifted predictions significantly toward *total* Δ (NDCG@100 vs. total Δ rose on 15/20 items, +0.0144, Wilcoxon p = 0.0266; K562 8/10, p = 0.0371) with zero loss against true residuals (p = 0.812 NS), while permuting anchor genes (`M1_shuffle`) collapsed NDCG@100 on **18/20 (90%)** items by -0.1166 (0.5943 → 0.4778, p = 1.34×10^-5; r_res,bn0 drop -0.0773, p = 3.62×10^-5), confirming genuine internal residual subtraction (Figure 5A).

At CellGemma's recommended `t = 0.7`, pairwise seed-to-seed top-50 overlap averaged only J50 = 0.384 ± 0.052 (0.337 K562, 0.431 Tahoe; dropping to 0.194 on *MED12*, 0.268 on *GATA1*, and 0.296 on Bortezomib). Averaging continuous decoded deltas across 5 seeds (`MeanDelta` consensus) transparently trades **5× test-time inference compute** for consistent variance reduction (Figure 5B–C): improving r_pred,std from 0.4608 → 0.4848 (r_res,std: 0.2421 → 0.2848; RMSE 0.1058 → 0.1055) and r_pred,bn0 from 0.5143 → 0.5630 (r_res,bn0: 0.4141 → 0.4713; RMSE 0.0981 → 0.0948), winning 10/10 over single-seed `t = 0.7`, Borda, and greedy `bn0_mean` (9/10 over greedy standard).

![Figure 5: Mean-shift anchor arithmetic (M1) and 5× test-time compute consensus (S1)](figures/fig5_m1_anchor_and_s1_consensus.png)

*Figure 5. Mean-shift anchor arithmetic (`M1`) and 5× test-time compute consensus (`S1`). (A) `M1_zero` shifts toward total Δ (15/20, p = 0.0266) while `M1_shuffle` collapses 18/20 items (p = 1.34×10^-5). (B) Greedy (1×), single-seed `t = 0.7` (1×), Borda (5×), and `MeanDelta` (5×) across standard and `bn0_mean` decoding. (C) Lower seed-to-seed J50 predicts larger 5-seed consensus gains.*

---

### 2.5 Consumer-GPU Gemma 4 E4B Systems Recipe and `bf16` vs. 4-Bit NF4 Parity (`Q1`)

Profiling `google/cellgemma-e4b` (8.45B parameters, 14.40 GiB in `bf16`) on a consumer laptop GPU (RTX 5070 Ti Laptop, 12 GiB total / 2.91–3.75 GiB host-busy free VRAM; `runtime_probe.json`) uncovered a general Gemma 4 E4B systems trap:

- **Per-layer embeddings (PLE) dominate memory and break naive offload:** `model.embed_tokens_per_layer` (282,240 × 10,752 `bf16`, 5.65 GiB) plus tied `embed_tokens`/`lm_head` (1.35 GiB) total 7.00 GiB of non-linear embeddings not quantized by `bitsandbytes`. Because they precede Layer 0, naive `device_map="auto"` leaves 0.0 GiB on CUDA and collapses throughput to 0.076–0.119 tok/s; leaving Accelerate's `AlignDevicesHook` on CPU-resident PLE thrashes PCIe.
- **>60× speedup recipe (2.68 GiB peak VRAM):** Keeping the three embedding tables permanently on CPU RAM (7.00 GiB, zero PCIe weight copy), stripping `AlignDevicesHook`, preserving exact `bf16` on the 85 PLE linear projections via `llm_int8_skip_modules` (86 unquantized linears including `lm_head`), and quantizing the 258 attention/MLP linears to double-quantized 4-bit NF4 yields **2.03 GiB allocated / 2.68 GiB peak VRAM** and **5.97–8.97 tok/s** greedy throughput (5.97 tok/s 128-tok probe, 8.78 tok/s Tahoe 512-tok, 8.97 tok/s Parse `IFNB1`).
- **`Q1` quantization parity (n = 10 prompts: 5 Tahoe + 5 K562, 128 tokens, greedy):** Against exact CPU `bf16` (`bf16_vs_nf4_parity.json`), our NF4 recipe achieved **1.000 sign agreement (0 sign flips)** on shared genes, decoded LFC Pearson r_LFC = 0.9864 (0.9875 K562, 0.9854 Tahoe), signed Jaccard J50 = 0.6685 (rank Spearman 0.8502), identical list lengths (0.0 shift), and negligible ground-truth Pearson Δ drift (-0.0032 overall: -0.0003 K562, -0.0061 Tahoe).

---

## 3. Discussion and Limitations

Our findings unify seemingly contradictory behaviors of text-native perturbation LLMs into a clear mechanistic map. On small molecules, CellGemma genuinely parses chemical structure from SMILES strings (19/20, 10/10 clinical drugs) and respects dosage (100× concentration sensitivity) rather than memorizing compound names. On CRISPRi knockdowns, CellGemma computes strong internal biological representations of bare gene symbols by Layer 7 (matching AlphaGenome 2 at CKA = 0.807), yet fails at generation without STRING text because of a two-factor bottleneck: 43% of the RSA gap (65–69% of CKA) arises from Gemma 4's 512-token `sliding_attention` routing decay across 4,000-token prompts, while 57% of RSA (31–35% of CKA) reflects real semantic neighborhood inference from STRING partner identities (<2% verbatim copying). Finally, our decoder audit warns against blindly applying constant `bn0_mean` list-length overrides: because `ExpressionDecoder` treats list length as a potency proxy, constant overrides boost strong active knockdowns (19/20) while catastrophically inflating weak or null perturbations (+46.8% RMSE).

**Limitations.** (i) Stage B counterfactuals evaluated n = 20 perturbations per assay (balanced across named/code-named drugs in Tahoe and matched to the exact 20 active K562 knockdowns with AlphaGenome 2 `encode_cells()` embeddings); (ii) we audited 2 of CellGemma's 13 assay-specific decoders in Stage B (`tahoe`, `k562`) plus `parse` in `E1` and cross-model `IFNB1` checks; (iii) Tahoe evaluations used a single cancer cell line (`SW480`, `plate3`); and (iv) we did not perform head-to-head external benchmarks against State or C2S-Scale.

---

## 4. Methods

- **Counterfactual prompts and dual scoring:** Tahoe-100M `SW480` `plate3` (n = 20: 10 well-known clinical, 10 code-named) and Replogle 2022 K562 (n = 20 active essential knockdowns) followed CellGemma's official template. `D2_swap` and `C3_swap` partners were matched strictly with zero MOA overlap (Tahoe) and zero STRING partner overlap (K562) and dual-scored against both target i and donor j using two-sided exact Wilcoxon signed-rank tests.
- **Training-free cross-model geometry (Phase 2):** Hidden states across all 43 layers (d = 2,560) were extracted over one fixed shared K562 `Source:` prompt across six conditions (`C0`, `C1`, `C2`, `C1_pad`, `C1_late_only`, `C1_repeat_late`) and compared against AlphaGenome 2 `encode_cells()` Δz (20×256) using strictly training-free NumPy/SciPy estimators (zero fitted models): Mantel RSA (190 cosine distance pairs, 10,000 permutations, 2,000 bootstraps), Song/Murphy unbiased HSIC debiased linear CKA, and mutual k-NN (`mKNN@{3,5}`).
- **Decoder calibration guard and hardware protocol:** Static sweeps probed `k562`, `tahoe`, and `parse` decoders across `control_expression ∈ [0, 6]`; calibration guards evaluated MSE, RMSE, L2 norm ratio, and OLS calibration slope stratified by median true `||Δ||_2`. All GPU runs used PyTorch 2.11+cu128, Transformers 5.26, Accelerate 1.16, and bitsandbytes 0.50.2 on an RTX 5070 Ti Laptop GPU.

---

## 5. Ethics, Licensing, Terms of Service Compliance, and Reproducibility

All data analyzed are public, de-identified cell-line and PBMC datasets (Tahoe-100M, Replogle 2022, GSE96583, STRING v12). Code and CellGemma audit summaries are released under Apache 2.0 (matching `google/cellgemma-e4b`). All Phase 2 comparisons touching AlphaGenome 2 `encode_cells()` embeddings comply strictly with the AlphaGenome 2 API Terms of Service: (i) zero machine-learning models, classifiers, regressors, or learned orthogonal alignments were trained or fitted on any AlphaGenome 2 output; (ii) zero AlphaGenome 1 weights were used; and (iii) zero raw AlphaGenome 2 embedding arrays are redistributed in tracked repository paths (raw caches reside strictly in gitignored `results/raw/` and `results/cache/`; reproducing Phase 2 requires supplying one's own `ALPHAGENOME_API_KEY`). All figures and tables are programmatically verified by `verify_manuscript_numbers.py`.

**Use of AI Tools:** AI coding and writing assistants were used for code implementation, plotting, and manuscript editing/formatting. The author directed the study design, programmatically verified all reported results against primary experimental outputs, and takes full responsibility for the content of the manuscript.

---

## References

1. Google DeepMind. AlphaGenome 2: Unified DNA sequence modeling with zero-shot single-cell conditioning. *AlphaGenome 2 SDK and API Documentation*, 2026.
2. Google Research / DeepMind. CellGemma (`google/cellgemma-e4b`): Text-native single-cell perturbation modeling with Gemma 4. *Hugging Face Model Card and Technical Documentation*, 2026.
3. Gemma Team, Google DeepMind. Gemma 4: Open models with per-layer embeddings and hybrid sliding-window attention. *Technical Report*, 2026.
4. Zhang, J., et al. Tahoe-100M: A Giga-Scale Single-Cell Perturbation Atlas for Context-Dependent Gene Function and Cellular Modeling. *bioRxiv*, 2025.
5. Replogle, J. M., et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell*, 185(14):2559–2575, 2022.
6. Szklarczyk, D., et al. The STRING database in 2023: protein–protein association networks and functional enrichment analyses for any sequenced genome of interest. *Nucleic Acids Research*, 51(D1):D638–D646, 2023.
7. Kang, H. M., et al. Multiplexed droplet single-cell RNA-sequencing using natural genetic variation. *Nature Biotechnology*, 36(1):89–94, 2018.
8. Kriegeskorte, N., Mur, M., and Bandettini, P. A. Representational similarity analysis—connecting the branches of systems neuroscience. *Frontiers in Systems Neuroscience*, 2:4, 2008.
9. Song, L., Smola, A., Gretton, A., Bedo, J., and Borgwardt, K. Feature selection via dependence maximization. *Journal of Machine Learning Research*, 13(47):1393–1434, 2012.
10. Kornblith, S., Norouzi, M., Lee, H., and Hinton, G. Similarity of neural network representations revisited. *ICML*, 3519–3529, 2019.
11. Huh, M., Cheung, B., Wang, T., and Isola, P. The Platonic Representation Hypothesis. *ICML*, 2024.

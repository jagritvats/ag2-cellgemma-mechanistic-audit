# Mechanistic Audit Dashboard: AlphaGenome 2 `cell_conditioning` & `google/cellgemma-e4b`

**Workspace:** `D:\dev\research\ag2_cellgemma` (HF & uv caches on `E:\research\hf_cache`, `E:\research\uv_cache`)  
**SDKs Verified:** `alphagenome==2.0.0`, `anndata==0.13.4`, `huggingface-hub==2.5.0`, `safetensors==0.8.0`

---

## Pilot 1: AlphaGenome 2 `cell_conditioning` Paradox (He et al. 2026)

### Phase 0 Steps 1–2: GSE96583 Batch 2 Preprocessing & Split Audit (`COMPLETE`)
- **Source:** NCBI GEO `GSE96583` batch 2 (`GSM2560248` ctrl, `GSM2560249` 6h IFN-β stim, `GSE96583_batch2.genes.tsv.gz`, `GSE96583_batch2.total.tsne.df.tsv.gz`).
- **Barcode Alignment Bug Caught & Fixed:** 313 stimulated barcodes collided with control barcodes and were suffixed `-11` by R in the GEO metadata table; normalizing `-11 -> -1` produced an **exact 100% positional match** (`14,619 / 14,619` ctrl; `14,446 / 14,446` stim; `29,065` total cells).
- **Singlet & Cell-Type Filter (`multiplets == "singlet"` & `cell == "CD14+ Monocytes"`):** `5,385` CD14+ monocyte singlets (`2,785` ctrl, `2,600` stim across 8 donors: `101, 107, 1015, 1016, 1039, 1244, 1256, 1488`).
- **Disjoint Splits (`zero overlap` verified):** Conditioning (`256` ctrl + `256` stim, donor-stratified) vs. Held-out Eval (`2,529` ctrl + `2,344` stim); verified raw `int32` UMI counts (`>= 0`) and `35,635` unique `ENSG...` IDs (`0` duplicate ENSG rows).

#### Canonical 5 ISGs (Held-Out CD14+ Monocytes Pseudobulk CPM)
| Gene | Ensembl ID | Eval Ctrl CPM | Eval Stim CPM | Eval log2FC (CPM+1) |
| :--- | :--- | ---: | ---: | ---: |
| `CXCL10` | `ENSG00000169245` | 87.65 | 25,851.92 | **+8.19** |
| `IFIT1` | `ENSG00000185745` | 24.84 | 3,800.28 | **+7.20** |
| `ISG15` | `ENSG00000187608` | 493.25 | 46,622.65 | **+6.56** |
| `MX1` | `ENSG00000157601` | 54.83 | 1,859.68 | **+5.06** |
| `OAS1` | `ENSG00000089127` | 93.15 | 1,576.91 | **+4.07** |

### Phase 0 Steps 3–4: 5-Gene Kill-Gate, Gradient Gauge & Resampling Noise Floor (`PASS`)
- **API Status:** `predict_interval_gradients_batch()` accepted `OutputType.SC_GENE_EXPRESSION_DENOISED` + `cell_conditionings` (`131,072 bp`) with **0 errors** in `49.3 s` (10 calls); `encode_cells()` encoded all `5,385` CD14+ singlets in `1.6 s`.
- **Gradient Gauge & Base Channel Order ([gradient_gauge_audit.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/gradient_gauge_audit.json)):** `gradients` `(131072, 4)` (`float32`) is returned server-side as `(mean-centered input gradient) * (one-hot reference base)` (`131,054` bp with 1 non-zero channel, `18` with 0; `alt` channels identically `0.0`). Channel order verified **`[0, 1, 2, 3] = [A, C, G, T]`** with **`200/200`** exact match against Ensembl GRCh38 DNA at `ISG15` TSS.
- **256-Cell Disjoint Resampling Noise Floor ([noise_floor_5isgs.csv](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/noise_floor_5isgs.csv), 10 calls in 4.4 s):** Within-condition disjoint 256-cell draws show `ctrl_A vs ctrl_B` mean `cos_full = 0.9977` [`0.9972–0.9985`] (`1-kb CV = 0.037`) and `stim_A vs stim_B` mean `cos_full = 0.9990` [`0.9983–0.9993`] (`1-kb CV = 0.030`). True IFN-β rewiring replicates identically on Draw B (`mean cos_full = 0.6928` vs. Draw A `0.6759`; `CXCL10` distal `0.243` vs. `0.211`), sitting **`~185×` above the cosine-distance noise floor** (`>500×` on `CXCL10` distal).

| Gene | `Δ scalar_score` | `max\|g_s - g_c\|` | `L2(stim)/L2(ctrl)` | `cos` Full (signed) | `cos` Prox `±2kb` | `cos` Dist `>2kb` | `L2` Ratio Prox / Dist | 1-kb Ratio CV | Bit-Identical |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `ISG15` | +3.482 | 0.477 | 1.254 | **0.596** | 0.493 | 0.598 | 0.583 / 1.261 | 0.498 | False |
| `IFIT1` | +3.180 | 0.188 | 0.535 | **0.699** | 0.752 | 0.751 | 0.728 / 0.328 | 0.465 | False |
| `MX1` | +2.493 | 0.155 | 0.590 | **0.796** | 0.809 | 0.777 | 0.574 / 0.612 | 0.505 | False |
| `OAS1` | +1.928 | 0.211 | 0.709 | **0.833** | 0.691 | 0.952 | 0.568 / 0.824 | 0.441 | False |
| `CXCL10` | +3.021 | 0.761 | 0.831 | **0.456** | 0.812 | **0.211** | 0.769 / 0.877 | 0.718 | False |

- **`encode_cells()` CD14+ Monocyte Geometry (`n=5,385`, `d=256`, strictly training-free, [phase0_cd14_geometry_full.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase0/phase0_cd14_geometry_full.json)):**
  - PERMANOVA (500 perms): `R²_IFN = 26.46%` (`F = 1,936.7`, `p = 0.002`) vs. `R²_donor = 2.13%` (`F = 16.7`, `p = 0.002`) — **`12.43×`** (`partial R²`: `27.04%` vs. `2.91%`, **`9.31×`**).
  - Silhouette (pure SciPy): Stimulus `+0.373` (cosine) / `+0.237` (Euc) vs. Donor `-0.020` / `-0.006`.
  - Centroid SNR: `||Δ_IFN|| = 0.1529`, within-cond `||Δ_donor|| = 0.0393`, **SNR = `3.92`** (pooled **`4.40`**), cross-donor parallelism **`cos = 0.9910`**.

---

### Phase 1: Full Mechanistic Decomposition & Falsification Verdict (`COMPLETE — 1,008 / 1,008` Calls, 0 Errors)

> **Verdict — Falsification of Hypothesis 1 (Global Amplitude Shortcut) & Resolution of the He et al. (2026) Paradox:**
> AlphaGenome 2 `cell_conditioning` performs **genuine, trans-state-driven cis-regulatory rewiring** onto **7/7 IFN-β TFs (`ISRE`/`IRF`/`STAT`)** while actively depleting baseline myeloid TFs (`CEBPA`, `SPI1/PU.1`) — surviving full 155-gene Target-Gene Holdout (`Arm B`), strictly held-out `FOLD_1` (`Arm C`), single-donor conditioning (`Arm D`), and cross-modality replication on Replogle K562 `GATA1` CRISPRi (where `SPI1`/`CEBPA` flip sign to enriched!). Response-eQTL failure in `score_variant` arises from **two quantifiable mechanisms**:
> 1. **Natural-log sensitivity compression & sub-multiplicative baseline dilution** (`scalar_score = ln(y_ref)`, `raw_score = ln(y_alt / y_ref)` verified to `6e-8` in [score_transform_verification.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/score_transform_verification.json)): on strongly induced genes, non-ISRE variants whose linear CPM delta *grows* still *shrink* in log-ratio space because baseline `y_ref` rises even faster—inverting `Δ raw_score` (`88.9%` compressed, `11.1%` sign concordance, `ρ = -0.883`, `p = 0.0016` on proximal outside-motif reQTLs).
> 2. **Motif-localized escape vs. 13.9× distance decay:** Variants directly overlapping IFN-β motifs (`p < 1e-4`) **escape dilution and predict the right interaction sign** (`90.0%` [9/10] log-sign concordance vs. `11.1%` [1/9] on proximal outside-motif, Fisher `p = 0.00109`; `83.3%` vs. `11.1%` within proximal `<= 2 kb`, Fisher `p = 0.0110`), whereas distal outside-motif reQTLs (`48/67`) fall onto a `~0.004` amplitude floor (`13.9×` score decay, `49×` `±10 bp` gradient decay by 30–65.5 kb).

#### 1. Scale vs. Rewiring Split & Downregulated-Gene Log-Compression Symmetry (`Arm A`, `n = 155`)
| Stratum (`Arm A`) | `n` | Median `Δ scalar_score` | Median `L2(stim)/L2(ctrl)` (Wilcoxon vs. 1.0) | Median `cos_signed` (Full / Prox ±2kb / Dist >2kb) | Median Rewire Energy `1-cos²` (Full / Prox / Dist) |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **`isg_up`** | 80 | `+1.826` | **`0.852`** (`72.5% < 1`, `p = 4.78e-6`) | `0.814` / `0.845` / `0.792` | `33.7%` / `28.6%` / `37.3%` |
| **`reqtl_extra`** | 20 | `+0.833` | **`0.923`** (`75.0% < 1`, `p = 0.018`) | `0.803` / `0.838` / `0.857` | `35.4%` / `29.8%` / `26.5%` |
| **`constitutive_ctrl`** | 35 | `-0.143` | **`1.002`** (`51.4% > 1`, `p = 0.565`) | `0.915` / `0.939` / `0.900` | `16.2%` / `11.9%` / `19.0%` |
| **`downregulated`** | 20 | `-0.376` | **`1.049`** (`55.0% > 1`; **Arm B: `1.117`, `80% > 1`, `p = 0.0053`**) | `0.897` / `0.958` / `0.893` | `19.5%` / `8.2%` / `20.2%` |

- **Log-space compression (`log2(L2_stim/L2_ctrl)` vs. `Δ scalar_score`):** Arm A `ρ = -0.441` (`p = 8.94e-9`, `r = -0.486`); Arm B holdout `ρ = -0.462` (`p = 1.49e-9`, `r = -0.515`); Arm C `FOLD_1` `ρ = -0.540` (`p = 0.0021`).
- **Cross-arm replication:** Arm A vs. Arm B (155-gene holdout) `Δ scalar ρ = 0.967`, `cos ρ = 0.932`, `L2 ρ = 0.887`; Arm A vs. `FOLD_1` (`n=30`) `Δ scalar ρ = 0.932`, `cos ρ = 0.880`; Arm A vs. single donors `1015`/`1256` (`n=15`) `Δ scalar ρ = 0.996 / 1.000`, `cos ρ = 0.996 / 0.968`.

#### 2. Vectorized JASPAR Motif Enrichment (`L2-Normalized abs` Saliency, Reconstructed GRCh38 DNA)
| TF (Group) | Arm A `isg_up` Prox ±2kb (AUROC / `perm_p`) | Arm A `isg_up` Dist >2kb (AUROC / `MWU p` / `perm_p`) | Arm B Holdout `isg_up` Prox ±2kb (AUROC / `perm_p`) |
| :--- | :---: | :---: | :---: |
| **`IRF9`** (IFN) | `0.573` (`0.002`) | **`0.713`** (`4.5e-245` / `0.002`) | **`0.631`** (`0.002`) |
| **`IRF7`** (IFN) | **`0.612`** (`0.002`) | **`0.680`** (`7.1e-203` / `0.002`) | **`0.668`** (`0.002`) |
| **`STAT1::STAT2`** (ISRE) | `0.570` (`0.002`) | **`0.642`** (`1.3e-256` / `0.002`) | **`0.591`** (`0.002`) |
| **`IRF1`** (IFN) | **`0.603`** (`0.002`) | **`0.632`** (`8.2e-213` / `0.002`) | **`0.624`** (`0.002`) |
| **`IRF3`** (IFN) | `0.587` (`0.002`) | **`0.624`** (`1.4e-151` / `0.002`) | **`0.611`** (`0.002`) |
| **`STAT1`** (GAS) | `0.568` (`0.030`) | **`0.601`** (`1.3e-74` / `0.002`) | `0.567` (`0.002`) |
| **`STAT2`** (IFN) | `0.566` (`0.002`) | **`0.583`** (`7.9e-129` / `0.002`) | `0.588` (`0.002`) |
| `SPI1` / PU.1 (Myeloid Ctrl) | `0.480` (`0.661`) | **`0.431`** (depleted, `1.00`) | `0.463` (`0.555`) |
| `CEBPA` (Myeloid Ctrl) | `0.404` (`1.000`) | **`0.328`** (depleted, `1.00`) | `0.414` (`1.000`) |
| `CTCF` (Ctrl) | `0.516` (`0.255`) | `0.498` (`0.958`) | `0.493` (`0.220`) |
| `SP1` (Ctrl) | `0.500` (`0.976`) | `0.482` (`0.752`) | `0.488` (`0.868`) |

#### 3. 2×2 Response-eQTL Stratification (`n = 67` IFN/Viral `PIP >= 0.5`; `131` Total `PIP >= 0.5`)
- **Gradient-to-`score_variant` propagation:** `l2_diff_norm_pm10` vs. `|Δ score_variant|` `ρ = +0.588` (`p = 1.57e-13`, all 131) and **`ρ = +0.653`** (`p = 2.09e-9`, 67 reQTLs); proximal reQTLs `delta_grad_ref` vs. `Δ score_variant` **`ρ = -0.900`** (`p = 4.87e-6`).
- **Baseline dilution diagnostic on `isg_up` (`n = 57`):** `57.9%` compressed in log `|raw_score|` (`median 0.91×`), yet **`75.4%` grew in linear CPM** (`median 2.38×`); `60.6%` of log-compressed `isg_up` eQTLs (`65.4%` on `reqtl_extra` vs. `0.0%` on `constitutive`/`downregulated`) were sub-multiplicatively diluted. *(Methodological note: linear-CPM growth is used strictly as a **diagnostic of sub-multiplicative baseline dilution**, NOT as a superior interaction scorer, since eQTL Catalogue betas are INT-standardized per condition and `Δ linear` gets only `44.4%` sign agreement on Proximal OUTSIDE.)*

| 2×2 Cell (IFN Motif Threshold) | `n` | Median `\|score_s\|/\|score_c\|` | Median `\|Δ_lin_s\|/\|Δ_lin_c\|` | Frac Compressed | `score_stim` vs. `beta` (`ρ` / sign) | Interaction Sign Agree (`Δ score` / `Δ linear`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Prox ≤2kb × INSIDE IFN (`p<1e-4`)** | 6 | **`1.324×`** | **`2.617×`** | `33.3%` | **`+0.943`** (`p=0.0048`) / `83.3%` | **`83.3%`** / **`100.0%`** (6/6) |
| **Prox ≤2kb × OUTSIDE IFN (`p<1e-4`)** | 9 | **`0.701×`** | **`1.401×`** | **`88.9%`** | `+0.717` (`p=0.030`) / `55.6%` | **`11.1%`** (`ρ=-0.883`, `p=0.0016`) / `44.4%` |
| **Dist >2kb × INSIDE IFN (`p<1e-4`)** | 4 | **`1.034×`** | `0.975×` | `50.0%` | `+0.200` / `75.0%` | **`100.0%`** (4/4) / `50.0%` |
| **Dist >2kb × OUTSIDE IFN (`p<1e-4`)** | 48 | `1.118×` | `1.972×` | `45.8%` | `+0.292` (`p=0.044`) / `66.7%` | `56.3%` (`ρ=-0.041`) / `52.1%` |
| **Dist >2kb × INSIDE IFN (`p<1e-3`)** | 19 | **`1.650×`** | **`1.919×`** | `36.8%` | `+0.123` / `63.2%` | **`63.2%`** / `47.4%` |
| **Dist >2kb × OUTSIDE IFN (`p<1e-3`)** | 33 | `0.966×` | `1.920×` | `51.5%` | `+0.398` (`p=0.022`) / `69.7%` | `57.6%` / `54.5%` |

#### 4. Reviewer #2 Stress-Tests (0 API Calls, Strictly Training-Free)
- **Exact Fisher's Exact Tests & PWM Threshold Sweep ([reviewer2_stress_tests.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/reviewer2_stress_tests.json), [reviewer2_proximal_table.md](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/reviewer2_proximal_table.md)):**
  - `Prox IN (6)` vs. `Prox OUT (9)` (`p < 1e-4`): **`83.3%` vs. `11.1%`**, **OR = `40.0`**, two-sided **`p = 0.0110`** (linear sign: `100%` vs. `44.4%`, `p = 0.0440`).
  - `All IN (10)` vs. `Prox OUT (9)` (`p < 1e-4`): **`90.0%` vs. `11.1%`**, **OR = `72.0`**, two-sided **`p = 0.00109`** (`p_one = 0.000985`).
  - `All IN (10)` vs. `All OUT (57)` (`p < 1e-4`): **`90.0%` vs. `45.6%`**, **OR = `10.73`**, two-sided **`p = 0.0141`**.
  - Robust across all 3 PWM thresholds (`p < 1e-4, 5e-4, 1e-3`: `Prox IN vs Prox OUT` `p = 0.0110, 0.0406, 0.0406`; `All IN vs Prox OUT` `p = 0.00109, 0.0329, 0.0391`).
- **64 Naive/LPS Control eQTLs (Positive Control for Baseline Dilution):** Pure naive/shared eQTLs on `isg_up` (`n=18`) compress **`0.590×`** (`77.8%` compressed, `44.4%` diluted; all `33` naive/shared on ISGs **`0.744×`**, Wilcoxon `p = 0.0222`), vs. **`0.0% (0/20)`** dilution on `constitutive_ctrl` (`n=13`) and `downregulated` (`n=7`, `1.124×`).
- **Distance Decay (`log10(|dist_to_TSS| + 1)`, `n = 67` IFN/viral reQTLs):** `|score_ctrl|` `ρ = -0.425` (`p = 3.40e-4`), `|Δ score|` `ρ = -0.453` (`p = 1.19e-4`), `l2_diff_pm10` `ρ = -0.523` (`p = 5.67e-6`). Binned medians (`0–2kb -> 2–10kb -> 10–30kb -> 30–65.5kb`): `|score_ctrl|` drops **`13.9×`** (`0.0507 -> 0.00685 -> 0.00606 -> 0.00366`) and `l2_diff_pm10` decays **`49×`** (`4.55e-2 -> 9.30e-4`).

#### 5. Cross-Modality Generalization Check: Replogle K562 `GATA1` CRISPRi (`60/60` Calls, `32.8 s`, Double Dissociation Confirmed)
- **Setup ([k562_gata1_cross_modality.py](file:///D:/dev/research/ag2_cellgemma/src/ag2_conditioning/k562_gata1_cross_modality.py), [k562_gata1_cross_modality_summary.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/k562_gata1_cross_modality_summary.json)):** `256` GEM-stratified NTC vs. `108` `GATA1` KD raw-UMI `ENSG` K562 cells across **30 K562 genes** (`15` erythroid-down, `10` myeloid-up, `5` constitutive controls). Raw gradients kept strictly local in gitignored `results/raw/k562_gata1_gradients/`.
- **Expression Prediction & Mirror Log-Compression Law:**
  - AG2 `Δ scalar_score` vs. observed K562 `GATA1` KD `log2FC`: **`Spearman ρ = +0.8194` (`p = 3.08e-8`)** (`93.3%` directional accuracy on erythroid-down, `90.0%` on myeloid-up).
  - **Mirror log-compression confirmed (`log2(L2_ratio)` vs. `Δ scalar_score`: `ρ = -0.4723`, `p = 8.41e-3`):** `erythroid_down` (`n=15`) median `L2(KD)/L2(NTC) =` **`1.3414`** (`73% > 1.0`, Wilcoxon `p = 7.54e-3`, `35.3%` proximal rewire energy); `myeloid_up` (`n=10`) median `L2(KD)/L2(NTC) =` **`0.9098`** (`70% < 1.0`, Wilcoxon `p = 3.22e-2`).
- **Bidirectional Erythroid-to-Myeloid TF Motif Double Dissociation (distal `>2kb`, `2,000` circular-shift perms, [k562_gata1_motif_enrichment.csv](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/k562_gata1_motif_enrichment.csv)):**
  - **Erythroid TFs DEPLETED in `GATA1` KD:** `GATA1::TAL1` `AUROC_loss =` **`0.7448`** (`p = 2.12e-55`, `perm_p = 0.0005`), `GATA1` **`0.6479`** (`p = 5.84e-14`, `perm_p = 0.0030`), `KLF1` **`0.5476`** (`p = 1.34e-12`, `perm_p = 0.0005`).
  - **Myeloid TFs ENRICHED in `GATA1` KD** *(exact sign flip vs. IFN-β monocytes where `SPI1`/`CEBPA` were depleted!)*: `SPI1 (PU.1)` **`AUROC_gain = 0.6484`** (`p = 3.03e-73`, `perm_p = 0.0005`) on erythroid-down and **`0.6317`** (`p = 1.42e-49`, `perm_p = 0.0005`; proximal `0.6356`) on myeloid-up; `CEBPA` **`0.5237`** (`perm_p = 0.0085`) on myeloid-up.
  - **Reviewer #2 `SPI1` Signed vs. Raw-Abs Sanity Check ([k562_gata1_spi1_sign_check.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_phase1/k562_gata1_spi1_sign_check.json), 0 API calls):**
    - **Rules out L2-renormalization spillover:** On `erythroid_down`, unnormalized (raw) `|g_KD|` at `SPI1` motifs genuinely jumps **`1.96×`** (`73.9%` of 1,245 hits increase in raw `|g|`, `med_adiff = +1.71e-4`), yielding **`AUROC_raw_abs = 0.6463`** (identical to `AUROC_norm_abs = 0.6456`). On `myeloid_up`, raw `|g|` jumps **`1.27×`** (`AUROC_raw_abs = 0.5934`), while `GATA1::TAL1` drops in raw `|g|` across all 3 strata (`0.326 / 0.267 / 0.287`).
    - **Context-dependent signed shift (GATA1–PU.1 cross-antagonism):** On `erythroid_down`, `SPI1` shifts **strongly negative** in signed reference-base gradient (`median_ntc = -2.84e-5 -> median_kd = -7.57e-5`, `med_sdiff = -5.38e-5`, **`65.0%` negative**, **`AUROC_raw_signed_diff = 0.4040`, `MWU p = 1.66e-27`**; `CEBPA` similarly negative: `0.4061`, `p = 1.81e-9`). On `myeloid_up`, `SPI1` shows **no negative shift** (`med_sdiff = -1.87e-6`, `50.8% < 0`, **`AUROC_raw_signed_diff = 0.5056`, `p = 0.566`**) — direct two-sided MWU of `SPI1` signed shift `erythroid_down` vs. `myeloid_up`: **`p = 6.98e-22`**.
  - **Constitutive Controls Null:** `SP1` (`0.5119 / 0.5114`, `perm_p = 0.267 / 0.519`) and `CTCF` (`0.5433 / 0.5105`, `perm_p = 0.094 / 0.956`).

- **Publication Figures (`results/figures/` & bundled in `paper_pilot1/figures/`):**
  - [fig1_scale_vs_rewiring_and_log_compression.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig1_scale_vs_rewiring_and_log_compression.png)
  - [fig2_motif_enrichment_isre_tracks.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig2_motif_enrichment_isre_tracks.png)
  - [fig3_reqtl_gradient_vs_score_variant.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig3_reqtl_gradient_vs_score_variant.png)
  - [fig4_encode_cells_geometry_kang_k562.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig4_encode_cells_geometry_kang_k562.png)
  - [fig5_k562_gata1_cross_modality.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig5_k562_gata1_cross_modality.png)
- **Preprint & Reproducibility Bundle (`paper_pilot1/`, `COMPLETE`):**
  - [manuscript.pdf](file:///D:/dev/research/ag2_cellgemma/paper_pilot1/manuscript.pdf) (**16 pages**, `0` errors, `0` warnings, `0` Overfull `\hbox`es)
  - [manuscript.tex](file:///D:/dev/research/ag2_cellgemma/paper_pilot1/manuscript.tex) & [manuscript.md](file:///D:/dev/research/ag2_cellgemma/paper_pilot1/manuscript.md)
  - [verify_manuscript_numbers.py](file:///D:/dev/research/ag2_cellgemma/paper_pilot1/verify_manuscript_numbers.py) (**`226 / 226` numerical assertions PASSED** across both `.tex` and `.md` against all 12 JSON/CSV ground-truth artifacts)

---

## Pilot 2: `google/cellgemma-e4b` Mechanistic & Systems Audit

### Phase 0 Step 1: Model Card, Static `kg_sentences.json`, Triplets & `E1` Audit (`COMPLETE`)
- **Exact Turn Format (`README.md`):** `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` (`add_special_tokens=False`, `eos_token_id=[eos_token_id, <turn|>]`).
- **Static `kg_sentences.json` Copy Surface ([kg_audit_summary.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/kg_audit_summary.json)):** `19,881` entries (**100%** of `k562` vocab); NOT prose — a 1-hop+2-hop induced STRING edge list (`GENE_A functional GENE_B`, up to 20 partners, max 499 words / 166 edges; median `17` partners, `96.6% >= 1`, `86.5% >= 5`, `39.1%` at cap).
- **Dataset-Specific Normalization (`controls_sample.json`):** Exact median-total-count `log1p`: `tahoe` `sum(expm1) = 1,543.000`, `k562` `sum(expm1) = 12,142.000`.
- **Validation Triplets & Counterfactual Builders ([prompt_builder.py](file:///D:/dev/research/ag2_cellgemma/src/cellgemma_audit/prompt_builder.py), [eval_metrics.py](file:///D:/dev/research/ag2_cellgemma/src/cellgemma_audit/eval_metrics.py), 15/15 tests passing):**
  - `k562_triplets.npz`: `40` active Replogle K562 knockdowns vs. `10,691` NTC (`99.9%` top-1,000 `Source:` coverage; `mean_delta_global` Pearson Δ = `0.4280` full / `0.4388` measured).
  - `tahoe_triplets.npz`: `40` active Tahoe-100M drugs on `CVCL_0546` (`SW480`, `plate3`, `5 uM`, `100.0%` gene overlap `19,720/19,720`; `mean_delta_global` Pearson Δ = `0.1732`).
- **Static `E1` Positive-Delta Bias Audit ([decoder_e1_positive_bias.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/decoder_e1_positive_bias.json)):**
  - `tahoe`: monotonic low-baseline blunting (`41.0%` at `train_mean` Rank 0 `ctrl=0` vs `4.0`; `58.1%` under `short_50`; Rank-0 max `+0.339` sits below empirical 99th percentile `+0.491` of `D10`).
  - `k562` & `parse`: `bn0` list-length fragility — under `short_50`, `parse` collapses silent (`ctrl=0`) genes to `0.000` by Rank 10 and `k562` sign-inverts even at Rank 0 (`<= 0`).
- **GPU Runtime & 10-Prompt `Q1` `bf16` vs. `4-bit NF4` Parity ([runtime_probe.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/runtime_probe.json), [bf16_vs_nf4_parity.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/bf16_vs_nf4_parity.json)): `PASS`:**
  - CPU-resident PLE + unquantized PLE linears + 42 NF4 CUDA decoder layers runs at **`5.97–6.25 tok/s` in `2.68 GiB` peak VRAM** (>60× speedup).
  - 10-prompt parity (`5 K562 + 5 Tahoe`, greedy): **`1.0000` sign agreement (0 flips)**, decoded LFC `r = 0.9864`, `signed_jaccard@50 = 0.6685`, mean Pearson Δ drift **`-0.0032`**.
  - Live `k562` `GATA1` confirmed `bn0` short-list sign inversion (`max_new_tokens=128`: `r_res = -0.267` -> `512`: `r_res = +0.198`, `NDCG@100 = 0.758`).

### Phase 0 Step 2: 20-Perturbation Smoke Test & Token-Plateau Sweep (`PASS ON BOTH K562 & TAHOE`)
- **Config:** `nf4_4bit_auto_offload` (`ple_cpu_resident`, `skip_ple_projections=True`), `temperature=0.7`, `seed=42`, `max_new_tokens=512` ([phase0_smoke_summary.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/phase0_smoke_summary.json)).
- **Kill-Gate Verdict — `PASS`:**
  - **K562 (10 CRISPRi):** `r_pred =` **`0.4272`** vs. `mean_delta_global = 0.4158` (**`+0.0114` gain**, `60%` win rate, **`r_res = +0.1386`**); `len_up/down = 130/126`, `valid_vocab_frac = 1.000`; decoder-free `P@50 = 0.306`, `R@50 = 0.554`, `NDCG@100 = 0.550`, `pred-only Spearman = +0.506`; STRING-copy `prec = 1.24%` (`1.55%` true DEGs vs. `1.05%` FP), `self_pred = 50%` (`3.96 tok/s`, `132.6 s/prompt`).
  - **Tahoe (10 Drugs):** `r_pred =` **`0.3252`** vs. `mean_delta_global = 0.1827` (**`+0.1424` gain**, `90%` win rate, **`r_res = +0.2691`**); `len_up/down = 128/128`, `valid_vocab_frac = 1.000`; decoder-free `P@50 = 0.256`, `R@50 = 0.424`, `NDCG@100 = 0.470`, `pred-only Spearman = +0.596` (`3.44 tok/s`, `149.4 s/prompt`; top gains: `Afatinib +0.420`, `Trametinib +0.370`, `Brivudine +0.232`, `BAY1125976 +0.202`).
- **6-Prompt `max_new_tokens` Plateau Sweep (`128 -> 2048`, [token_plateau_sweep.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/token_plateau_sweep.json)):**
  - Decoder-free `P@50` / `NDCG@100` 100% plateau by `256` tokens (`K562: 0.167 / 0.309`; `Tahoe: 0.267 / 0.445`).
  - **K562 (3):** `r_pred` peaks at **`512` tokens** (`0.2939`, clearing `bn0` sign inversion: `r_res = -0.065 [128] -> -0.005 [256] -> +0.044 [512] -> +0.108 [2048]`, while `r_pred` dips to `0.281/0.279` at `1024/2048`).
  - **Tahoe (3):** **`512` tokens** captures **80%** of `2048`-tok gain (`+0.122` vs. `+0.152`; `r_res = +0.256` vs. `+0.304`) at **4× lower runtime** (`134 s` vs. `525 s/prompt`).
  ### Stage A Immediate Diagnostics (`COMPLETE — THREE MAJOR MECHANISTIC FINDINGS`)
1. **256→2048 Token Plateau Decomposition ([plateau_decomposition.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/plateau_decomposition.json), 0 GPU):**
   - **K562 (`GATA1`, `MYC`, `BRD4`):** **`96.22%`** of the `256 -> 2048` residual gain (`-0.0048 -> +0.1084`) is pure `bn0` amplitude un-blunting (`+0.1089`), vs. only `3.78%` (`+0.0043`) genuine tail-gene signal. On `GATA1` at `256` tok, overriding only `len_up/len_down` to `bn0_mean` (`1021.9 / 624.7`) jumps `r_res` **`-0.0450 -> +0.3947`** (beating the full `2048`-tok standard decoder `+0.3255` at **8× lower latency**).
   - **Tahoe (`TAK-901`, `Bortezomib`, `Trametinib`):** **`69.52%`** of `r_pred` gain (`63.62%` of `r_res`) is genuine tail-gene signal (tokens 257–2048: `72.6%` sign accuracy; ranks 101–500: `74.9%`, `pred-only Sp = +0.500`), while **`30.48%–36.38%`** is `bn0` un-blunting. Applying the `bn0_mean` override at `512` tok matches the standard `1024`-tok decoder (`0.3563` vs. `0.3555`) at **2× lower latency**.
   - **Calibration / MSE Guard on `bn0_mean` Override ([bn0_calibration_guard_phase0.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/bn0_calibration_guard_phase0.json), 0 GPU):**
     - **K562 (`n=10`, median `||Δ_true||_2` split):** Clean `100%` vs. `0%` split! On **strong K562 KDs (`n=5`, `L2=8.9–18.1`)**, `bn0_mean` improves MSE on **`5/5 (100%)`** (`@512 tok`: `RMSE 0.1227 -> 0.1132`, `r_res +0.188 -> +0.496`, calibration slope `0.891`, `0%` overshoot). On **weak K562 KDs (`n=5`, `L2=3.0–7.8`)**, `bn0_mean` **inflates RMSE on `5/5 (0% improved)`** (`+40.9%` @256, **`+46.8%`** @512) and **overshoots L2 norm `1.61–1.80×`** (calibration slope drops `0.468 -> 0.251`) — proving `(len_up, len_down)` acts as a hard-wired amplitude proxy, NOT a safe universal constant override.
     - **Tahoe (`n=10`, `L2=7.4–14.2`):** **`0%` overshoot anywhere**, improves RMSE on **`70%`** (`80%` strong, `60%` weak; `@512 tok`: `RMSE 0.0595 -> 0.0586`, `r_pred 0.325 -> 0.355`, calibration slope `1.490 -> 0.844`, strong half `0.959`).
2. **Phase 2 Cross-Model Training-Free Alignment — CellGemma-E4B vs. AlphaGenome 2 `encode_cells()` ([phase2_cellgemma_ag2_rsa.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_geometry/phase2_cellgemma_ag2_rsa.json), 20 K562 KDs, 190 pairs, 43 layers, 10k perms, zero `sklearn`):**

| Hidden-State Probe | Best RSA Spearman (`L`, `ρ`, `p`, 95% CI) | Best Debiased CKA (`L`, `CKA`, `p`) | Best `mKNN@3` (`L`, val, `z`, `p`) | Best `mKNN@5` (`L`, val, `z`, `p`) |
| :--- | :---: | :---: | :---: | :---: |
| **`C0_target_last`** (with STRING) | **L28: `ρ = +0.8499`** (`p=0.0001`, `[+0.664, +0.924]`) | **L27: `+0.8099`** (`p=0.0001`) | **L29: `0.567`** (`z=+7.76`, `p=0.0001`) | **L27: `0.730`** (`z=+9.99`, `p=0.0001`) |
| **`C0_pert_mean`** (with STRING) | **L15: `ρ = +0.8144`** (`p=0.0001`, `[+0.559, +0.906]`) | **L18: `+0.8070`** (`p=0.0001`) | **L12: `0.600`** (`z=+8.51`, `p=0.0001`) | **L22: `0.640`** (`z=+8.18`, `p=0.0001`) |
| **`C1_pert_mean`** (bare symbol) | **L07: `ρ = +0.7498`** (`p=0.0001`, `[+0.469, +0.859]`) | **L07: `+0.8073`** (`p=0.0001`) | **L09: `0.450`** (`z=+5.65`, `p=0.0001`) | **L07: `0.550`** (`z=+6.12`, `p=0.0001`) |
| **`C1_target_last`** (bare symbol) | **L36: `ρ = +0.1881`** (`p=0.0046`, `[-0.337, +0.571]`) | **L23: `+0.3003`** (`p=0.0060`) | **L29: `0.300`** (`z=+2.82`, `p=0.0084`) | **L21: `0.450`** (`z=+4.01`, `p=0.0011`) |

   - **Long-Context Routing & Architectural Mechanism Discovered (Layer-0 vs. Layer-7 Audit, 100% Fixed Shared `Source:` Verified):**
     - Verified all 20 K562 Phase 2 prompts share ONE identical `control_pseudobulk` (`Source:` + `Mean Global prediction:` byte-for-byte identical across all 20 KDs — zero per-KD control cell confound).
     - **Layer-0 vs. Layer-7 separation:** Under bare-symbol `C1`, `C1_pert_mean` starts at `L0` embedding `RSA = +0.203` (`CKA = +0.631`, `mKNN@5 = 0.36`, reflecting gene-native pre-trained token embeddings) and **nearly quadruples via transformer computation by `L7` to `RSA = +0.750`, `CKA = +0.807`, `mKNN@5 = 0.55`**. Under `C0`, bag-of-STRING neighbors already starts high at `L0` (`C0_pert_mean` `RSA = +0.779`, `CKA = +0.806`).
     - **Sliding-Window Barrier Fingerprint:** Because Gemma 4 E4B uses 512-token `sliding_attention` on Layers `0–4` and places its first `full_attention` layer at Layer `5`, BOTH `C0_target_last` and `C1_target_last` are identically `~0.00` through Layer `5`. Immediately after Layer `5` (`L7`), `C0_target_last` jumps to **`+0.414`** (`CKA = 0.532`, climbing to **`+0.850`** at `L28`), whereas 4-token `C1_target_last` stays flat (`-0.011` at `L7`, `+0.077` at `L27`, peaking at `+0.188`, CI crossing 0). Causal rescue audit (`C1_late_only`, `C1_repeat_late`, `C2`, `C1_pad`) is queued right after Block 1 (`Tahoe D0–D3`).
3. **Pilot 1 Optional Cross-Model Check — CellGemma `parse` + `IFNB1` on Kang CD14+ Monocytes ([parse_ifnb1_cross_model.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_phase0/parse_ifnb1_cross_model.json)):**
   - Single greedy generation (`57.1 s`, `8.97 tok/s`, `100%` valid vocab, `0.78%` STRING-copy rate, `28 up / 0 down` on `isg_up` vs. `0 up / 9 down` on `downregulated`).
   - Across `147/155` matched Arm A genes: CellGemma `pred_lfc` correlates **`ρ = +0.6079` (`p = 3.2e-16`)** with **AlphaGenome 2 `Δ scalar_score`** (higher than observed Kang LFC `ρ = +0.5582`) and **`ρ = +0.3442` (`p = 2.0e-5`, `cg_rr_score`)** with **AG2 distal `>2kb` enhancer rewiring** (`+0.4065`, `p = 3.2e-7` full). Even **within the 76 `isg_up` genes alone**, CellGemma significantly predicts AG2 `Δ scalar_score` (`ρ = +0.359`, `p = 0.0014`), distal rewiring (`ρ = +0.238`, `p = 0.038`), and full rewiring (`ρ = +0.300`, `p = 0.0085`).

### Stage B Block 1: Tahoe Drug-Name vs. SMILES Counterfactual Matrix (`D0–D3`, `n=20` Drugs, `80/80` Runs — `COMPLETE`)
- **Config ([tahoe_d0_d3_summary.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_stage_b/tahoe_d0_d3_summary.json)):** `nf4_4bit_auto_offload` (`ple_cpu_resident`, `skip_ple_projections=True`), `t=0.0` greedy, `max_new_tokens=512` (`~8.8 tok/s`, `77.8 min` total). Every arm produced `valid_vocab_frac = 1.000` and `len_up/len_down ≈ 128/128` (`bn0` length artifact = **`0.0000`**).
- **Verdict — Drug-Name Memorization Shortcut FALSIFIED (CellGemma Reads SMILES + Dose!):**
  - **`D1` (SMILES-only, `Drug name: Compound_X`):** No statistically significant drop (`r_pred: 0.2944 -> 0.2875`, `-0.0069`, Wilcoxon `p = 0.349` NS; `P@50: 0.202 -> 0.203`; code-named drop `-0.0009`).
  - **`D2_swap` (In-Set Conflict Swap, `0` same-MOA pairs, mean `|r| = 0.161`):** **CellGemma follows SMILES over Drug Name on `19 / 20 (95%)` drugs — and `10 / 10 (100%)` of well-known named drugs!** Token overlap `J50(D2_swap, D0_smiles) =` **`0.806`** vs. `J50(D2_swap, D0_name) =` **`0.232`** (**Wilcoxon `p = 3.81e-6`**; named: `0.801` vs. `0.216`, `p = 0.00195`; code-named: `0.811` vs. `0.248`, `p = 0.00391`). Dual accuracy tracks the swapped SMILES (`rRes_smiles = +0.2051` vs. `rRes_name = +0.1620`; `NDCG@100: 0.406` vs. `0.348`).
  - **`D3` (100× Concentration Shift `5 uM -> 0.05 uM`):** Strongly alters output (`J50 vs D0 = 0.176`) and significantly lowers `r_pred` (`-0.0298`, `p = 0.0215`, `80%` drop) and `r_res` (`-0.0389`, `p = 0.0400`) — confirming genuine dose sensitivity.
  - **Calibration / MSE Guard (`D0`, `std` vs. `bn0_mean`):** Strong half (`n=10`): MSE improves `0.00378 -> 0.00373` (`50%` lower, `cal_slope 1.471 -> 0.813`); weak half (`n=10`): MSE worsens `0.00219 -> 0.00238` (`20%` lower, `cal_slope 0.931 -> 0.485` overshoot).

| Tahoe Arm (`n=20`, greedy 512 tok) | `P@50` | `NDCG@100` | `Pred-Only Sp` | `rP_std` (`rRes_std`) | `rP_bn0` (`rRes_bn0`) | `J50 vs D0` | `true_llm_drop` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D0` (Standard)** | 0.202 | 0.424 | +0.545 | **0.2944** (+0.2199) | **0.2983** (+0.2369) | 1.000 | — |
| **`D1` (SMILES-only)** | **0.203** | **0.418** | +0.532 | **0.2875** (+0.2107) | **0.2920** (+0.2292) | **0.692** | +0.0069 (`p=0.349` NS) |
| **`D2_swap` (vs Name / vs SMILES)** | 0.152 / **0.194** | 0.348 / **0.406** | +0.404 / **+0.517** | 0.2509 (+0.1620) / (+0.2051) | 0.2298 (+0.1642) | 0.232 / **0.806** | +0.0435 (`p=0.076`) |
| **`D3` (100× Conc Shift)** | 0.155 | 0.351 | +0.494 | 0.2646 (+0.1809) | 0.2592 (+0.1846) | **0.176** | **+0.0298 (`p=0.0215`*)** |

### Causal Audit of the 4,000-Token `C1` Routing Collapse (`COMPLETE` — [phase2_routing_causal_audit.json](file:///D:/dev/research/ag2_cellgemma/results/ag2_geometry/phase2_routing_causal_audit.json), 20 K562 KDs, Shared `Source:`, 10k Perms, Zero `sklearn`)

| Condition (`n=20` K562 KDs) | `target_last` Best RSA (`L`, `ρ`, `p`, 95% CI) | `target_last` Best Debiased CKA (`L`, `CKA`, `p`) | `target_last` `mKNN@5` (`L`, val, `z`) | `pert_mean` Best RSA / CKA |
| :--- | :---: | :---: | :---: | :---: |
| **`C0` (Full STRING KG)** | **L28: `+0.8499`** (`0.0001`, `[+0.664,+0.924]`) | **L27: `+0.8099`** (`0.0001`) | **L27: `0.730`** (`z=+9.99`) | L15 `+0.814` / L18 `+0.807` |
| **`C1` (Bare symbol at top)** | L36: `+0.1881` (`0.0046`, `[-0.337,+0.571]`) | L23: `+0.3003` (`0.0060`) | L21: `0.450` (`z=+4.01`) | **L07 `+0.750` / L07 `+0.807`** |
| **`C1_late_only` (Moved before `Target:`)** | **L17: `+0.4750`** (`0.0001`, `[+0.145,+0.734]`) | **L27: `+0.6330`** (`0.0001`) | **L18: `0.520`** (`z=+5.68`) | **L06 `+0.749` / L20 `+0.777`** |
| **`C1_repeat_late` (Top + before `Target:`)** | **L22: `+0.4324`** (`0.0002`, `[+0.145,+0.678]`) | **L27: `+0.6495`** (`0.0001`) | **L18: `0.580`** (`z=+7.03`) | **L20 `+0.735` / L20 `+0.785`** |
| **`C2` (Masked `PARTNER_01..20`, exact topology)** | L37: `+0.1883` (`0.0026`, `[-0.272,+0.495]`) | L33: `+0.2374` (`0.0073`) | L20: `0.420` (`z=+3.51`) | L18 `+0.197` / L31 `+0.480` |
| **`C1_pad` (Exact 835-tok neutral filler)** | L17: `+0.0903` (`0.1013` NS, `[-0.172,+0.428]`) | L36: `+0.2861` (`0.0049`) | L13: `0.440` (`z=+3.87`) | L04 `+0.203` / L08 `+0.273` |

- **Clean 2-Factor Causal Decomposition of `C0` vs. `C1`:**
  1. **Prompt length (`C1_pad`: `+0.090` NS) and masked graph topology (`C2`: `+0.188 == C1`) explain `0%` of the gap.**
  2. **4,000-token sliding-window routing decay (`C1 -> C1_late_only / C1_repeat_late`, ZERO STRING text)** accounts for **`~43%` of the RSA gap** (`+0.188 -> +0.475`) and **`~65–69%` of the Debiased CKA gap** (`+0.300 -> +0.633 / +0.650`, `mKNN@5` `0.45 -> 0.58`, `z = +7.03σ`).
  3. **Real STRING partner gene symbols (`C1_late -> C0`)** account for the remaining **`~57%` of RSA** (`+0.475 -> +0.850`) and **`~31–35%` of CKA** (`+0.650 -> +0.810`, `mKNN@5` `0.58 -> 0.73`, `z = +9.99σ`).

### Stage B Block 2: K562 CRISPRi STRING-Context Matrix (`C0–C3_swap`, `n=20` KDs, `80/80` Runs — `COMPLETE`)
- **Config ([k562_c0_c3_summary.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_stage_b/k562_c0_c3_summary.json)):** Exact 20 `encode_cells` KDs, `t=0.0` greedy, `max_new_tokens=512` (`~8.7 tok/s`, `78.5 min` total), `valid_vocab_frac = 0.999–1.000`, `mean_delta_global` baseline = `0.5564` (measured). `>92–99.7%` of every drop is true LLM drop (`bn0_length_artifact <= 0.0033`).
- **Verdict — `20 / 20 (100.0%)` Driven by STRING Partner Identities (Semantic Inference + Routing, NOT Verbatim Copying!):**
  - **Unanimous Paired Drops (`p = 1.91e-6` = 20/20 exact Wilcoxon floor):** Removing STRING (`C0 -> C1`) drops `NDCG@100` by **`-0.280`** (`0.784 -> 0.503`, `p = 1.91e-6`), `r_res_std` by **`-0.109`** (`+0.197 -> +0.088`, `p = 1.91e-6`), and `r_pred_std` below `mean_delta_global` (`0.524 < 0.556`, `p = 6.29e-5`). Masking partners while preserving exact graph topology (`C2`) is statistically indistinguishable from bare symbol `C1` (`C1 - C2` `p = 0.674` NS).
  - **In-Set Conflict Swap (`C3_swap`, `0` partner overlap, mean `|r| = 0.051`):** CellGemma follows the **swapped STRING KG `j` over target symbol `i` on `20 / 20 (100.0%)` knockdowns** by BOTH `J50` (`0.035` vs. **`0.521`**, `p = 1.91e-6`) and `r_res` (`+0.0009` vs. **`+0.1795`**, `p = 1.91e-6`; `NDCG@100`: `0.172` vs. **`0.748`**, `p = 1.91e-6`).
  - **Low Literal Copying (`~1.9%`), High Semantic Dependence:** Literal STRING-copy rate is only `1.86%` in `C0` (`2.7×` higher on false positives `2.32%` than true DEGs `0.85%`) and `1.99%` for swapped `partners(j)` in `C3_swap` (`self_pred` flips `gene_i: 15%` -> `gene_j: 55%`). Thus CellGemma is NOT echoing neighbor names — it infers `gene_j`'s entire downstream program from `gene_j`'s STRING neighborhood while overriding `Gene knockdown: {gene_i}` on line 0.
  - **Calibration / MSE Guard (`C0`, K562 strong-effect 20-KD panel):** Standard 512-tok decoding is under-amplified (`cal_slope = 1.668`); `bn0_mean` reduces MSE on **`19/20 (95%)`** KDs (`10/10` bottom-half, `9/10` top-half; `RMSE 0.1266 -> 0.1160`), restores near-ideal `cal_slope = 0.932` (`1.026` strong), and lifts `C0` to **`r_pred = 0.6435`, `r_res = +0.4949`** (`+0.087` over `mean_delta_global`).

| K562 Arm (`n=20`, greedy 512 tok) | `P@50` | `R@50` | `NDCG@100` | `Pred-Only Sp` | `rP_std` (`rRes_std`) | `rP_bn0` (`rRes_bn0`) | `J50 vs C0` | `copyP` (`TD / FP`) | `self_pred` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0` (Full STRING)** | **0.494** | **0.820** | **0.784** | **+0.861** | **0.5640** (+0.1973) | **0.6435** (**+0.4949**) | 1.000 | 1.86% (0.85% / 2.32%) | 50% |
| **`C1` (Bare Symbol)** | 0.231 | 0.470 | 0.503 | +0.600 | 0.5241 (+0.0883) | 0.5135 (+0.3012) | 0.196 | 1.27% (1.52% / 1.48%) | 30% |
| **`C2` (Masked Topology)** | 0.194 | 0.410 | 0.453 | +0.618 | 0.5208 (+0.0860) | 0.4995 (+0.2793) | 0.168 | 1.40% | 45% |
| **`C3_swap` (vs `gene_i` / vs `KG_j`)** | 0.046 / **0.436** | 0.140 / **0.745** | 0.172 / **0.748** | +0.152 / **+0.822** | 0.4861 (+0.0009) / (**+0.1795**) | 0.3302 (+0.0498) | 0.035 / **0.521** | 0.70% / **1.99%** | 15% / **55%** |

### Stage B Block 3: Mean-Shift Anchor (`M1`) & Multi-Seed Stochasticity (`S1`, `90/90` Runs — `COMPLETE`)
- **Config ([m1_anchor_summary.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_stage_b/m1_anchor_summary.json), [s1_stochasticity_summary.json](file:///D:/dev/research/ag2_cellgemma/results/cellgemma_stage_b/s1_stochasticity_summary.json)):** `nf4_4bit_auto_offload` (`ple_cpu_resident`, `skip_ple_projections=True`), `max_new_tokens=512` (`~8.75 tok/s`, `88.3 min`, `valid_vocab_frac = 1.000`, `len_up/down = 128/128`).
- **`M1` Mean-Shift Anchor Verdict (`40` greedy runs: `10 Tahoe + 10 K562`):** CellGemma **genuinely reads and subtracts `Mean Global prediction:`** from an internal total-perturbation representation:
  - **`M1_zero` (`Mean Global == Source`):** Zero residual loss (`All 20` `NDCG@100 vs resid` `p = 0.812`, `r_res_std` `p = 1.000`), AND **statistically shifts raw token rankings toward total `true_delta`** (`NDCG@100 vs Δ` improves on `15/20`, **`p = 0.0266`**; K562 `8/10`, `0.7773 -> 0.7971`, **`p = 0.0371`**; `r(out, true_Δ)` bn0 `+0.379 -> +0.391`).
  - **`M1_shuffle` (permuted anchor):** Actively poisons the subtraction (`J50 vs M0 = 0.263`), crashing `NDCG@100 vs resid` (`-0.1166`, `18/20`, **`p = 1.34e-5`**), `NDCG@100 vs Δ` (`-0.1271`, `19/20`, **`p = 5.72e-6`**), `P@50` (`-0.138`, `19/20`, **`p = 2.19e-4`**), and `r_res_bn0` (`-0.0773`, `17/20`, **`p = 3.62e-5`**) across both Tahoe and K562.

| Dataset (`n=10`) | Arm | `J50 vs M0` | `P@50 (res / Δ)` | `NDCG@100 (res / Δ)` | `rP_std` (`rRes_std`) | `rP_bn0` (`rRes_bn0`) | `r(out, true_Δ)` bn0 |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| **Tahoe (10)** | `M0` (Std) | 1.000 | `0.224 / 0.240` | `0.4275 / 0.4393` | `0.3103` (`+0.2442`) | `0.3237` (`+0.2654`) | `+0.2826` |
| **Tahoe (10)** | `M1_zero` | 0.717 | `0.234 / 0.256` | `0.4268 / 0.4483` | `0.3080` (`+0.2455`) | `0.3258` (`+0.2672`) | **`+0.2910`** |
| **Tahoe (10)** | `M1_shuffle` | **0.299** | `0.116 / 0.134` | `0.3278 / 0.3433` | `0.2509` (`+0.1692`) | `0.2544` (`+0.1888`) | `+0.2089` |
| **K562 (10)** | `M0` (Std) | 1.000 | `0.472 / 0.484` | `0.7612 / 0.7773` | `0.5734` (`+0.1865`) | `0.6310` (`+0.4711`) | `+0.4762` |
| **K562 (10)** | `M1_zero` | 0.609 | `0.460 / 0.484` | `0.7607` / **`0.7971`** | `0.5724` (`+0.1849`) | `0.6323` (`+0.4730`) | **`+0.4918`** |
| **K562 (10)** | `M1_shuffle` | **0.228** | `0.304 / 0.290` | `0.6277 / 0.6191` | `0.5689` (`+0.1647`) | `0.5772` (`+0.3931`) | `+0.3841` |

- **`S1` Multi-Seed Stochasticity & Consensus Verdict (`50` runs at `t=0.7`, `5` seeds × `5 Tahoe + 5 K562`):**
  - Substantial token sampling variance at `t=0.7`: pairwise seed-to-seed `J50 =` **`0.384 ± 0.052`** (`Tahoe: 0.431`, `K562: 0.337`; min `MED12: 0.194`, `Bortezomib: 0.296`); seed-to-greedy `J50 = 0.464`.
  - **5-Seed `MeanDelta` Consensus wins `10 / 10 (100%)`** over both greedy `t=0.0` and single-seed `t=0.7` on `rP_bn0`, `rRes_bn0`, `rRes_std`, and `RMSE_bn0` (`All 10` vs. greedy: `rP_std +0.0240`, `rRes_std +0.0427`, **`rP_bn0 +0.0487`**, **`rRes_bn0 +0.0572`**, `RMSE_bn0 -0.0033`):

| Subset | Method | `P@50` | `NDCG@100` | `rP_std` (`rRes_std`) | `RMSE_std` | `rP_bn0` (`rRes_bn0`) | `RMSE_bn0` |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: |
| **Tahoe (5)** | Greedy `t=0.0` | 0.264 | 0.4869 | `0.3523` (`+0.2910`) | 0.0680 | `0.3843` (`+0.3326`) | 0.0660 |
| **Tahoe (5)** | Single `t=0.7` | 0.273±0.030 | 0.4942±0.029 | `0.3547` (`+0.3009`) | 0.0679 | `0.3979` (`+0.3488`) | 0.0657 |
| **Tahoe (5)** | Borda 5-seed | **0.288** | **0.5082** | `0.3627` (`+0.3107`) | 0.0677 | `0.4044` (`+0.3558`) | 0.0655 |
| **Tahoe (5)** | **MeanDelta 5-seed** | — | — | **`0.3760`** (**`+0.3333`**) | 0.0678 | **`0.4263`** (**`+0.3765`**) | **`0.0650`** |
| **K562 (5)** | Greedy `t=0.0` | 0.492 | **0.8131** | `0.5694` (`+0.1932`) | 0.1437 | `0.6443` (`+0.4956`) | 0.1301 |
| **K562 (5)** | Single `t=0.7` | 0.444±0.043 | 0.7702±0.027 | `0.5608` (`+0.1738`) | 0.1441 | `0.6406` (`+0.4916`) | 0.1306 |
| **K562 (5)** | Borda 5-seed | **0.500** | 0.8043 | `0.5700` (`+0.1971`) | 0.1436 | `0.6535` (`+0.5118`) | 0.1290 |
| **K562 (5)** | **MeanDelta 5-seed** | — | — | **`0.5937`** (**`+0.2363`**) | **`0.1433`** | **`0.6997`** (**`+0.5662`**) | **`0.1246`** |

- **Pilot 2 Publication Figures (`results/figures/`, 300 DPI, visually verified, [pilot2_figures.py](file:///D:/dev/research/ag2_cellgemma/src/cellgemma_audit/pilot2_figures.py)):**
  - [fig6_tahoe_smiles_vs_name.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig6_tahoe_smiles_vs_name.png) (Tahoe `D0–D3` Named vs. Code-Named + `19/20` SMILES dominance scatter)
  - [fig7_k562_string_conflict_and_copy.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig7_k562_string_conflict_and_copy.png) (K562 `C0–C3_swap` unanimous drops + `20/20` swapped-KG scatter + literal copy vs. self-pred flip)
  - [fig8_phase2_layerwise_rsa_cka_routing.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig8_phase2_layerwise_rsa_cka_routing.png) (43-layer RSA/Debiased CKA curves + Gemma 4 global-attention Layer-5 jump + 2-factor causal decomposition)
  - [fig9_e1_decoder_bn0_calibration.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig9_e1_decoder_bn0_calibration.png) (`E1` low-baseline positive bias + `256->2048` plateau split + Strong/Weak MSE & calibration slope guard)
  - [fig10_m1_anchor_and_s1_consensus.png](file:///D:/dev/research/ag2_cellgemma/results/figures/fig10_m1_anchor_and_s1_consensus.png) (`M1` anchor subtraction vs. poisoning + `S1` `t=0.7` variance vs. 5-seed `MeanDelta` consensus)
- **Pilot 2 Preprint & Reproducibility Bundle (`paper_pilot2/`, `COMPLETE`):**
  - [manuscript.pdf](file:///D:/dev/research/ag2_cellgemma/paper_pilot2/manuscript.pdf) (**12 pages**, `0` LaTeX errors, `0` warnings, `0` Overfull `\hbox`es)
  - [manuscript.tex](file:///D:/dev/research/ag2_cellgemma/paper_pilot2/manuscript.tex) & [manuscript.md](file:///D:/dev/research/ag2_cellgemma/paper_pilot2/manuscript.md) (all 5 figures renumbered 1-to-1 in `paper_pilot2/figures/fig1..fig5`)
  - [verify_manuscript_numbers.py](file:///D:/dev/research/ag2_cellgemma/paper_pilot2/verify_manuscript_numbers.py) (**`202 / 202` numerical assertions PASSED** across both `.tex` and `.md` against all 16 source JSONs)

---

## Final Repo Freeze & Publication Status (`PUBLISHED & HARD-CLOSED`)
- **GitHub Repository:** `https://github.com/jagritvats/ag2-cellgemma-mechanistic-audit` (`163` verified files, `0` secrets, `0` raw AlphaGenome 2 files).
- **Pilot 1 Zenodo Preprint (`cc-by-4.0` + Non-Commercial AG2 Reproduction Notice):** DOI `10.5281/zenodo.24852435` (`https://doi.org/10.5281/zenodo.24852435`) — [paper_pilot1/manuscript.pdf](file:///D:/dev/research/ag2_cellgemma/paper_pilot1/manuscript.pdf) (`16` pp, `226/226` checks PASS).
- **Pilot 2 Zenodo Preprint (`apache-2.0`, cross-linked to GitHub + Pilot 1 DOI):** DOI `10.5281/zenodo.24852441` (`https://doi.org/10.5281/zenodo.24852441`) — [paper_pilot2/manuscript.pdf](file:///D:/dev/research/ag2_cellgemma/paper_pilot2/manuscript.pdf) (`12` pp, `202/202` checks PASS).
- **Combined Verification & ToS Freeze:** **`428 / 428`** programmatic numerical assertions passing, `0` LaTeX errors/warnings/Overfull `\hbox`es, `0` executable `sklearn` / fitted ML imports across `src/ag2_*`, `paper_pilot1/`, and `paper_pilot2/`; [NOTICE.md](file:///D:/dev/research/ag2_cellgemma/NOTICE.md) and [.gitignore](file:///D:/dev/research/ag2_cellgemma/.gitignore) verified.

---

## Pilot 2 Phase 2: AlphaGenome 2 `encode_cells()` Perturbation-vs-Batch SNR & Training-Free Cross-Model Alignment

| Dataset | Cells (`n`) | Perturbation vs. Batch | Marginal `R²` (Pert / Batch) | `R²` Ratio | Partial `R²` (Pert\|Batch / Batch\|Pert) | PERMANOVA `p` | Silhouette (Pert / Batch, Euc) | Centroid SNR (`\|\|Δ_pert\|\| / \|\|Δ_batch\|\|`) |
| :--- | ---: | :--- | :---: | ---: | :---: | :---: | :---: | ---: |
| **Kang 2018 CD14+** | 5,385 | IFN-β (2) vs. Donor (8) | `26.46%` / `2.13%` | **12.43×** | `27.04%` / `2.91%` (**9.31×**) | `0.002` | `+0.237` / `-0.006` | **4.40** (paired **3.92**, `cos=0.991`) |
| **Replogle K562 CRISPRi** | 5,705 | Top 20 KDs + NTC (21) vs. GEM (48) | `20.43%` / `3.23%` | **6.33×** | `20.93%` / `3.83%` (**5.46×**) | `0.005` | `+0.023` / `-0.032` | **2.92** (per-KD mean **2.43**, max `GATA1` **3.74**) |

- **Training-Free Cross-Model Alignment Module ([cross_model_rsa.py](file:///D:/dev/research/ag2_cellgemma/src/ag2_geometry/cross_model_rsa.py), 5/5 tests passing):** Vectorized 10k-permutation Mantel RSA, Song/Murphy debiased linear CKA, and `mKNN@{3,5}` ready for CellGemma K562 hidden-state sweep.

---

## AlphaGenome 2 ToS Compliance Checklist

| Policy Guardrail | Status | Verification Evidence |
| :--- | :---: | :--- |
| **1. Zero ML models trained on AG2 outputs** | **PASS** | Grep sweep across all `src/ag2_*/*.py` confirms zero `sklearn` imports and zero fitted classifiers/regressors/projections. |
| **2. No redistribution of raw AG2 outputs** | **PASS** | [.gitignore](file:///D:/dev/research/ag2_cellgemma/.gitignore) strictly excludes `results/raw/`, `results/cache/`, `*_gradients.npz`, `*_delta_z.npz`, `*_embeddings*.np*`, and `*score_variant*`; `git status` confirms zero AG2 files staged/tracked. |
| **3. Strict AG2 API-only (no AG1 weights)** | **PASS** | Exclusively uses `alphagenome==2.0.0` (`alphagenome.models.v2.dna_client`) with personal non-commercial API key; zero AG1 checkpoints downloaded. |
| **4. License separation & attribution** | **PASS** | [NOTICE.md](file:///D:/dev/research/ag2_cellgemma/NOTICE.md) separates Apache 2.0 repo code + `google/cellgemma-e4b`, non-redistributed AG2 outputs + ToS reproduction rules, and upstream dataset attributions. |

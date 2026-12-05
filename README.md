# Mechanistic Audits of AlphaGenome 2 `cell_conditioning` and CellGemma (`google/cellgemma-e4b`)

**Author:** Jagrit Vats — Independent Researcher, Bengaluru, India ([ORCID 0009-0007-6256-031X](https://orcid.org/0009-0007-6256-031X))

This repository contains the complete, reproducible analysis code, programmatic manuscript verifiers (`428/428` assertions passing), publication-ready figures, and self-contained arXiv preprint bundles for two complementary mechanistic genomics studies:

1. **Pilot 1 (`paper_pilot1/`):** *Cis-Regulatory Rewiring and Log-Space Baseline Dilution Resolve the AlphaGenome 2 Cell-Conditioning Paradox* ([manuscript.pdf](paper_pilot1/manuscript.pdf), [manuscript.tex](paper_pilot1/manuscript.tex), Zenodo DOI: [10.5281/zenodo.24852435](https://doi.org/10.5281/zenodo.24852435), `226/226` checks PASS).
2. **Pilot 2 (`paper_pilot2/`):** *Asymmetric Grounding, Sliding-Window Routing, and Decoder Calibration in CellGemma: A Mechanistic Audit and Training-Free Cross-Model Comparison* ([manuscript.pdf](paper_pilot2/manuscript.pdf), [manuscript.tex](paper_pilot2/manuscript.tex), Zenodo DOI: [10.5281/zenodo.24852441](https://doi.org/10.5281/zenodo.24852441), `202/202` checks PASS).

See [DASHBOARD.md](DASHBOARD.md) for all aggregate tables and [NOTICE.md](NOTICE.md) for strict license separation and AlphaGenome 2 Terms of Service compliance.

---

## Licensing & AlphaGenome 2 Terms of Service Compliance

- **Code & CellGemma (`google/cellgemma-e4b`) artifacts:** Licensed under **Apache License 2.0** ([LICENSE](LICENSE)).
- **AlphaGenome 2 API outputs are NOT redistributed:** All raw API responses, gradient arrays, `encode_cells()` embeddings, `delta_z` arrays, and raw `score_variant` dumps are excluded via `.gitignore` and kept strictly local. Reproducing AlphaGenome 2 results requires your own non-commercial `ALPHAGENOME_API_KEY` under the AlphaGenome Terms of Service (non-commercial research only, no clinical/diagnostic use, and no training of machine learning models on API outputs).
- **Strictly training-free AG2 diagnostics:** Zero ML classifiers, regressors, linear probes, Ridge/Lasso/SVM/MLP models, or fitted Procrustes projections are trained on AlphaGenome 2 outputs anywhere in this repository. All AG2 analyses use training-free statistics (PERMANOVA $R^2$, pure-SciPy silhouette, centroid SNR, raw-score Mann–Whitney U AUROC, circular-shift permutation tests, Mantel RSA, Song/Murphy debiased linear CKA, mutual $k$-NN overlap, and exact analytical log-to-linear transforms).
- **Use of AI Tools:** AI coding and writing assistants were used for code implementation, plotting, and manuscript editing/formatting. The author directed the study design, programmatically verified all reported results against primary experimental outputs, and takes full responsibility for the content of the manuscript.

---

## Repository Structure

```text
.
├── DASHBOARD.md                    # Master results dashboard & ToS compliance checklist
├── NOTICE.md                       # License separation, AG2 ToS notice & upstream attributions
├── LICENSE                         # Apache License 2.0
├── pyproject.toml                  # Python dependencies
├── paper_pilot1/                   # Self-contained Pilot 1 preprint (.tex, .pdf, .md, figures/, verifier)
├── paper_pilot2/                   # Self-contained Pilot 2 preprint (.tex, .pdf, .md, figures/, verifier)
├── src/
│   ├── ag2_conditioning/           # Pilot 1: GSE96583 prep, Arms A–D, score_variant, JASPAR PWMs, K562 GATA1
│   ├── ag2_geometry/               # Training-free PERMANOVA/SNR & Mantel RSA / Debiased CKA / mKNN
│   └── cellgemma_audit/            # Pilot 2: prompt/counterfactual builders, E1 audit, 60x GPU runtime, Stage A & B
├── data/
│   ├── ag2_phase1_assets/          # Public GRCh38 gene panels, JASPAR PWMs, eQTL Catalogue manifest summaries
│   └── validation_triplets/        # Public Replogle K562 & Tahoe-100M normalized pseudobulk triplets & manifests
└── results/
    ├── ag2_phase0/ & ag2_phase1/   # Aggregate summary statistics only (no raw AG2 arrays)
    ├── ag2_geometry/               # Aggregate training-free RSA / CKA / PERMANOVA summaries only
    ├── cellgemma_phase0/           # Static kg_sentences.json, E1, Q1 parity, plateau & calibration guard summaries
    ├── cellgemma_stage_b/          # Stage B D0–D3, C0–C3_swap, M1, S1 aggregate summaries
    └── figures/                    # All 10 visually verified 300-DPI publication figures (fig1–fig10)
```

---

## Quick Verification (Zero API / Zero GPU)

```bash
python paper_pilot1/verify_manuscript_numbers.py   # 226 / 226 assertions
python paper_pilot2/verify_manuscript_numbers.py   # 202 / 202 assertions
python src/ag2_geometry/test_cross_model_rsa.py    # 5 / 5 unit tests
python src/cellgemma_audit/test_eval_metrics.py    # 17 / 17 unit tests
```

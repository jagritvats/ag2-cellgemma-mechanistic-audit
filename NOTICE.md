# Licensing, Terms of Service & Attribution Notice

This repository contains independent academic research code investigating:
1. Mechanistic attribution and variant-effect calibration in **AlphaGenome 2** `cell_conditioning`, and
2. Prompt shortcuts, decoder behavior, and representational geometry in **CellGemma (`google/cellgemma-e4b`)**.

---

## 1. Repository Code & CellGemma Artifacts — Apache License 2.0

- All original analysis scripts, evaluation code, and notebooks in this repository are released under the **Apache License 2.0**.
- **`google/cellgemma-e4b`** (including model weights, `kg_sentences.json`, and `ExpressionDecoder` checkpoints from Google DeepMind) is distributed under **Apache License 2.0** (`https://huggingface.co/google/cellgemma-e4b`). All CellGemma prompt ablations (`C0–C3`, `D0–D3`, `M1`, `S1`, `Q1`, `E1`), hidden-state extractions, decoder audits, and public-dataset baselines operate solely on Apache 2.0 models and public scRNA-seq datasets.

---

## 2. AlphaGenome 2 API Outputs — NOT Redistributed (AlphaGenome Terms of Service)

- **No raw AlphaGenome 2 API outputs are redistributed in this repository.** All raw API responses, base-pair gradient arrays (`predict_interval_gradients_batch`), single-cell latent embeddings (`encode_cells`), perturbation displacement vectors (`delta_z`), and raw `score_variant` / `predict_variant` dumps are strictly excluded via `.gitignore` and kept local only.
- **No machine learning models are trained on AlphaGenome 2 outputs.** In strict compliance with the AlphaGenome Terms of Service, zero classifiers, regressors, linear probes, Ridge/Lasso/SVM/MLP models, or fitted Procrustes projections take AlphaGenome 2 API outputs as inputs or targets. All analyses of AlphaGenome 2 outputs use strictly training-free, zero-parameter statistics (PERMANOVA $R^2$, centroid SNR, silhouette score, raw-score AUROC, Mann-Whitney U, Wilcoxon, Mantel RSA, debiased linear CKA, mutual $k$-NN overlap, permutation tests, and closed-form analytical transforms).
- **Reproducing AlphaGenome 2 results:** Users wishing to reproduce Pilot 1 or Pilot 2 Phase 2 must obtain their own `ALPHAGENOME_API_KEY` and agree to Google DeepMind's AlphaGenome Terms of Service (**non-commercial research only, no clinical or diagnostic use, and no training of machine learning models on API outputs**).
- **AlphaGenome 1 weights are NOT used or downloaded** anywhere in this repository.

---

## 3. Upstream Public Dataset & Resource Attributions

- **Kang et al. (2018) IFN-β PBMC scRNA-seq (`GSE96583`):** Kang HM et al., *Nature Biotechnology* 36, 89–94 (2018), NCBI GEO `GSE96583` batch 2 (`GSM2560248`, `GSM2560249`).
- **Replogle et al. (2022) K562 Essential Perturb-seq:** Replogle JM et al., *Cell* 185, 2559–2575 (2022), via scPerturb Zenodo (`10.5281/zenodo.13350497`).
- **Tahoe-100M Chemical Perturbation Screen:** Tahoe Therapeutics / Vevo Therapeutics (`https://huggingface.co/datasets/tahoebio/Tahoe-100M`).
- **eQTL Catalogue SuSiE Fine-Mapped Credible Sets:** Kerimov N et al., *Nature Genetics* (2021) / EBI eQTL Catalogue (`Fairfax_2014`, `Quach_2016`, `Alasoo_2018`, `BLUEPRINT`, `Kim-Hellmuth_2017`, `Randolph_2021`).
- **JASPAR CORE Vertebrate PWMs:** Rauluseviciute I et al., *Nucleic Acids Research* (2024), `https://jaspar.elixir.no/`.
- **Ensembl GRCh38 Genome Annotations & Sequences:** Ensembl REST API (`https://rest.ensembl.org/`).

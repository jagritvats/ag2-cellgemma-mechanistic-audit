"""Unit tests for CellGemma evaluation metrics and bn0 short-list confound guard."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from cellgemma_audit.decoder_static_audit import load_decoder_numpy
from cellgemma_audit.eval_metrics import (
    compare_quantization_parity,
    compare_standard_vs_bn0_mean,
    compute_borda_consensus,
    compute_calibration_metrics,
    compute_consensus_decoded_delta,
    compute_decoder_free_metrics,
    compute_pairwise_jaccard_at_k,
    compute_token_diagnostics,
    evaluate_length_matched_truncation,
    evaluate_prediction,
)

VAL_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\validation_triplets")
ASSETS_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")


class TestTokenDiagnosticsAndStringCopySplit(unittest.TestCase):
    def test_token_diagnostics_and_fp_vs_true_deg_copy_rate(self) -> None:
        genes = [f"G{i}" for i in range(20)]
        g2i = {g: i for i, g in enumerate(genes)}
        # True residual: G1 (+5.0) and G2 (-4.0) are true top DEGs; G5..G19 are near zero
        true_resid = np.zeros(20, dtype=np.float64)
        true_resid[1] = 5.0
        true_resid[2] = -4.0
        true_resid[3] = 0.0
        true_resid[4] = 0.0

        # KG partners include G1 (true DEG) and G5, G6 (false positives)
        kg_partners = ["G1", "G5", "G6", "G7"]
        # Raw output has duplicates, an unknown gene, a sign conflict, and target gene G0
        raw_text = "+G1 +G1 -G2 +G5 +G6 +UNKNOWN -G0 -G5 garbage"

        diag = compute_token_diagnostics(
            raw_text,
            g2i,
            kg_partners=kg_partners,
            target_gene="G0",
            true_resid=true_resid,
            deg_top_k=5,
        )
        self.assertEqual(diag["n_raw_tokens"], 9)
        self.assertEqual(diag["len_up"], 4)  # G1, G1, G5, G6
        self.assertEqual(diag["len_down"], 3)  # G2, G0, G5
        self.assertEqual(diag["n_valid_vocab_tokens"], 7)
        self.assertAlmostEqual(diag["valid_vocab_frac"], 7 / 9, places=5)
        self.assertEqual(diag["n_unique_signed_tokens"], 6)
        self.assertAlmostEqual(diag["duplicate_token_frac"], 1 - 6 / 7, places=5)
        self.assertEqual(diag["sign_conflict_count"], 1)  # G5 in both + and -

        cs = diag["string_copy_stats"]
        self.assertIsNotNone(cs)
        self.assertEqual(cs["self_predicted"], 1)  # G0 predicted
        # True DEGs predicted correctly: G1 (+, partner) and G2 (-, non-partner) -> 1/2 = 0.5
        self.assertEqual(cs["n_pred_true_degs"], 2)
        self.assertEqual(cs["n_copied_among_true_degs"], 1)
        self.assertAlmostEqual(cs["copy_rate_among_true_degs"], 0.5)
        # False positives predicted: G5 (partner), G6 (partner) -> 2/2 = 1.0
        self.assertEqual(cs["n_pred_false_positives"], 2)
        self.assertEqual(cs["n_copied_among_false_positives"], 2)
        self.assertAlmostEqual(cs["copy_rate_among_false_positives"], 1.0)


class TestDecoderFreeMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.n_genes = 200
        self.genes = [f"G{i:03d}" for i in range(self.n_genes)]
        self.g2i = {g: i for i, g in enumerate(self.genes)}
        # Construct clean strictly ordered residuals: 100 positive, 100 negative
        self.y = np.zeros(self.n_genes, dtype=np.float64)
        for i in range(100):
            self.y[i] = float(100 - i)  # G000=+100, ..., G099=+1
            self.y[100 + i] = -float(100 - i) - 0.5  # G100=-100.5, ..., G199=-1.5

    def test_oracle_inverted_empty_and_duplicate_spam(self) -> None:
        # Oracle up and down lists
        oracle_up = [f"G{i:03d}" for i in range(100)]
        oracle_dn = [f"G{100 + i:03d}" for i in range(100)]

        m_oracle = compute_decoder_free_metrics(oracle_up, oracle_dn, self.g2i, self.y)
        self.assertAlmostEqual(m_oracle["precision_at_50"], 1.0)
        self.assertAlmostEqual(m_oracle["precision_at_50_unsigned"], 1.0)
        self.assertAlmostEqual(m_oracle["precision_at_50_up"], 1.0)
        self.assertAlmostEqual(m_oracle["precision_at_50_down"], 1.0)
        self.assertAlmostEqual(m_oracle["recall_at_50"], 1.0)
        self.assertAlmostEqual(m_oracle["recall_at_50_in_top50"], 1.0)
        self.assertAlmostEqual(m_oracle["ndcg_up_50"], 1.0)
        self.assertAlmostEqual(m_oracle["ndcg_down_50"], 1.0)
        self.assertGreater(m_oracle["ndcg_at_100"], 0.999)
        self.assertGreater(m_oracle["signed_rank_spearman"], 0.95)
        self.assertGreater(m_oracle["signed_rank_spearman_pred_only"], 0.95)

        # Sign-inverted oracle: unsigned precision stays 1.0, signed metrics collapse to 0
        m_inv = compute_decoder_free_metrics(oracle_dn, oracle_up, self.g2i, self.y)
        self.assertAlmostEqual(m_inv["precision_at_50"], 0.0)
        self.assertAlmostEqual(m_inv["precision_at_50_unsigned"], 1.0)
        self.assertAlmostEqual(m_inv["ndcg_at_100"], 0.0)
        self.assertLess(m_inv["signed_rank_spearman"], -0.95)

        # Empty output -> all zeros, no NaNs
        m_empty = compute_decoder_free_metrics([], [], self.g2i, self.y)
        self.assertEqual(m_empty["precision_at_50"], 0.0)
        self.assertEqual(m_empty["ndcg_at_100"], 0.0)
        self.assertEqual(m_empty["signed_rank_spearman"], 0.0)

        # Duplicate spamming cannot inflate Precision@50 beyond 1/50
        m_spam = compute_decoder_free_metrics(["G000"] * 100, [], self.g2i, self.y)
        self.assertAlmostEqual(m_spam["precision_at_50"], 1 / 50)
        self.assertAlmostEqual(m_spam["precision_at_50_up"], 1 / 50)


class TestLengthMatchedTruncationOnRealK562(unittest.TestCase):
    def test_pure_length_confound_vs_true_llm_drop(self) -> None:
        data = np.load(VAL_DIR / "k562_triplets.npz")
        dec, _md, _cfg = load_decoder_numpy("k562")

        genes = [str(g) for g in data["genes"]]
        meas_mask = data["measured_gene_mask"].astype(bool)
        ctrl = data["control_pseudobulk"]
        base = data["mean_shift_baseline"]
        md_vec = data["mean_delta_global"]
        # Use GATA1 (index 1, strong perturbation)
        true_delta = data["true_delta"][1]
        true_resid = true_delta.astype(np.float64) - md_vec.astype(np.float64)

        meas_idxs = np.where(meas_mask)[0]
        pos_idxs = meas_idxs[true_resid[meas_idxs] > 0.0]
        neg_idxs = meas_idxs[true_resid[meas_idxs] < 0.0]
        pos_sorted = pos_idxs[np.argsort(true_resid[pos_idxs])[::-1]]
        neg_sorted = neg_idxs[np.argsort(true_resid[neg_idxs])]

        # Long high-quality C0 generation (800 up, 600 down)
        c0_up = [genes[i] for i in pos_sorted[:800]]
        c0_dn = [genes[i] for i in neg_sorted[:600]]

        # Case A: Pure length confound — exact same top (50, 50) genes!
        short_same_up = c0_up[:50]
        short_same_dn = c0_dn[:50]
        res_pure = evaluate_length_matched_truncation(
            c0_up,
            c0_dn,
            short_same_up,
            short_same_dn,
            genes,
            ctrl,
            base,
            md_vec,
            true_delta,
            dec,
            measured_mask=meas_mask,
        )
        self.assertTrue(res_pure["length_matched_exact"])
        for key in ("pearson_delta", "pearson_delta_measured", "pearson_resid"):
            d = res_pure[key]
            # Exact algebraic identity
            self.assertAlmostEqual(
                d["bn0_length_artifact"] + d["true_llm_shortcut_drop"],
                d["total_drop"],
                places=5,
            )
            # Zero true LLM shortcut drop when top-50 tokens are identical!
            self.assertAlmostEqual(d["true_llm_shortcut_drop"], 0.0, places=6)
            # Real positive bn0 length artifact exists on short lists!
            self.assertGreater(d["bn0_length_artifact"], 0.05)

        # Case B: Genuine shortcut ablation — length (50, 50) with wrong/random genes
        wrong_up = [genes[i] for i in neg_sorted[:50]]
        wrong_dn = [genes[i] for i in pos_sorted[:50]]
        res_bad = evaluate_length_matched_truncation(
            c0_up,
            c0_dn,
            wrong_up,
            wrong_dn,
            genes,
            ctrl,
            base,
            md_vec,
            true_delta,
            dec,
            measured_mask=meas_mask,
        )
        self.assertAlmostEqual(
            res_bad["pearson_resid"]["bn0_length_artifact"]
            + res_bad["pearson_resid"]["true_llm_shortcut_drop"],
            res_bad["pearson_resid"]["total_drop"],
            places=5,
        )
        # Note: in k562 short_50, ExpressionDecoder actually outputs slightly negative deltas
        # for is_up=1, so verify evaluate_prediction catches the true sign flip via decoder-free metrics!
        raw_good = " ".join([f"+{g}" for g in short_same_up] + [f"-{g}" for g in short_same_dn])
        raw_bad = " ".join([f"+{g}" for g in wrong_up] + [f"-{g}" for g in wrong_dn])
        ev_good = evaluate_prediction(
            raw_good, genes, ctrl, base, md_vec, true_delta, dec, measured_mask=meas_mask
        )
        ev_bad = evaluate_prediction(
            raw_bad, genes, ctrl, base, md_vec, true_delta, dec, measured_mask=meas_mask
        )
        self.assertGreater(ev_good["decoder_free_vs_true_resid"]["ndcg_at_100"], 0.7)
        self.assertAlmostEqual(ev_bad["decoder_free_vs_true_resid"]["ndcg_at_100"], 0.0)
        self.assertEqual(len(ev_good["decoded"]["baseline_decile_errors"]), 10)


class TestMultiSeedAndQuantizationHelpers(unittest.TestCase):
    def test_jaccard_borda_and_consensus_delta(self) -> None:
        s1 = (["A", "B", "C", "D"], ["X", "Y"])
        s2 = (["A", "B", "E", "F"], ["X", "Z"])
        s3 = (["A", "C", "B", "G"], ["X", "Y"])

        jac_id = compute_pairwise_jaccard_at_k([s1, s1], k=50)
        self.assertAlmostEqual(jac_id["mean"], 1.0)

        jac_3 = compute_pairwise_jaccard_at_k([s1, s2, s3], k=4)
        self.assertEqual(jac_3["n_pairs"], 3)
        self.assertGreater(jac_3["mean"], 0.4)
        self.assertLess(jac_3["mean"], 1.0)

        c_up, c_dn, scores = compute_borda_consensus([s1, s2, s3])
        self.assertEqual(c_up[0], "A")
        self.assertEqual(c_up[1], "B")
        self.assertEqual(c_dn[0], "X")
        self.assertGreater(scores["A"], scores["B"])

        # Consensus decoded delta beats noisy individual seeds
        rng = np.random.default_rng(0)
        true_d = rng.normal(0.0, 1.0, size=500)
        seeds = [true_d + rng.normal(0.0, 1.0, size=500) for _ in range(5)]
        cons = compute_consensus_decoded_delta(seeds, true_delta=true_d)
        self.assertGreater(cons["consensus_pearson_delta"], cons["per_seed_pearson_delta_mean"])
        self.assertGreater(cons["consensus_gain_over_seed_mean"], 0.05)

    def test_quantization_parity(self) -> None:
        bf16 = [
            {
                "id": "MYC",
                "up": ["A", "B", "C", "D"],
                "down": ["X", "Y"],
                "pearson_delta": 0.50,
                "pearson_resid": 0.35,
            },
            {
                "id": "GATA1",
                "up": ["E", "F", "G"],
                "down": ["W", "Z"],
                "pearson_delta": 0.60,
                "pearson_resid": 0.45,
            },
        ]
        nf4 = [
            {
                "id": "MYC",
                "up": ["A", "B", "C"],
                "down": ["X", "Y"],
                "pearson_delta": 0.48,
                "pearson_resid": 0.32,
            },
            {
                "id": "GATA1",
                "up": ["E", "F", "G", "H"],
                "down": ["W", "Z"],
                "pearson_delta": 0.59,
                "pearson_resid": 0.44,
            },
        ]
        parity = compare_quantization_parity(bf16, nf4, k_jaccard=50)
        self.assertEqual(parity["n_pairs"], 2)
        self.assertGreater(parity["summary"]["signed_jaccard_at_50"]["mean"], 0.8)
        self.assertGreater(parity["summary"]["signed_rank_spearman"]["mean"], 0.8)
        self.assertAlmostEqual(
            parity["summary"]["pearson_delta_drop_bf16_minus_nf4"]["mean"], 0.015, places=5
        )
        self.assertAlmostEqual(
            parity["summary"]["len_up_shift_nf4_minus_bf16"]["mean"], 0.0, places=5
        )


class TestCalibrationAndBn0Guard(unittest.TestCase):
    def test_calibration_metrics_exact_scaling(self) -> None:
        rng = np.random.default_rng(7)
        true_v = rng.normal(0.0, 1.0, size=200)
        # Perfectly calibrated prediction
        m_exact = compute_calibration_metrics(true_v, true_v)
        self.assertAlmostEqual(m_exact["mse"], 0.0, places=7)
        self.assertAlmostEqual(m_exact["l2_norm_ratio_pred_over_true"], 1.0, places=5)
        self.assertAlmostEqual(m_exact["slope_pred_on_true"], 1.0, places=5)
        self.assertAlmostEqual(m_exact["slope_true_on_pred"], 1.0, places=5)
        self.assertAlmostEqual(m_exact["pearson_r"], 1.0, places=5)

        # 2x over-amplified prediction: Pearson r stays 1.0, but L2 ratio=2.0,
        # slope_pred_on_true=2.0, classical calibration slope_true_on_pred=0.5 (overconfident!)
        m_over = compute_calibration_metrics(2.0 * true_v, true_v)
        self.assertAlmostEqual(m_over["pearson_r"], 1.0, places=5)
        self.assertAlmostEqual(m_over["l2_norm_ratio_pred_over_true"], 2.0, places=5)
        self.assertAlmostEqual(m_over["slope_pred_on_true"], 2.0, places=5)
        self.assertAlmostEqual(m_over["slope_true_on_pred"], 0.5, places=5)
        self.assertGreater(m_over["mse"], 0.5)

    def test_compare_standard_vs_bn0_mean_stratification(self) -> None:
        rng = np.random.default_rng(11)
        md = np.zeros(100, dtype=np.float64)
        records = []
        # 2 weak perturbations (true L2 small) where bn0 overshoots, 2 strong where bn0 improves
        for idx, (scale, std_mult, bn0_mult) in enumerate(
            [(0.2, 0.8, 3.0), (0.3, 0.8, 2.5), (2.0, 0.2, 0.9), (2.5, 0.2, 0.95)]
        ):
            t = rng.normal(0.0, scale, size=100)
            records.append(
                {
                    "id": f"P{idx}",
                    "true_delta": t,
                    "mean_delta_global": md,
                    "standard_pred_delta": std_mult * t,
                    "bn0_mean_pred_delta": bn0_mult * t,
                }
            )
        comp = compare_standard_vs_bn0_mean(records)
        self.assertEqual(comp["n_records"], 4)
        weak = comp["strata"]["bottom_half_weak_by_true_delta_l2"]
        strong = comp["strata"]["top_half_strong_by_true_delta_l2"]
        self.assertEqual(weak["n"], 2)
        self.assertEqual(strong["n"], 2)
        # Weak stratum overshoots (MSE increases, L2 ratio > 1, calibration slope < 0.5)
        self.assertGreater(weak["delta"]["mse"]["diff_bn0_minus_std"]["mean"], 0.0)
        self.assertEqual(weak["delta"]["frac_overshooting_l2_gt_1_bn0"], 1.0)
        self.assertLess(weak["delta"]["slope_true_on_pred"]["bn0_mean"]["mean"], 0.5)
        # Strong stratum improves (MSE decreases, calibration slope moves toward 1.0)
        self.assertLess(strong["delta"]["mse"]["diff_bn0_minus_std"]["mean"], 0.0)
        self.assertEqual(strong["delta"]["frac_mse_lower_under_bn0"], 1.0)


if __name__ == "__main__":
    unittest.main()

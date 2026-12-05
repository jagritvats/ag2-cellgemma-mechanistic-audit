"""Unit tests for strictly training-free cross-model RSA, Debiased CKA, and mKNN."""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

import ag2_geometry.cross_model_rsa as rsa_mod
from ag2_geometry.cross_model_rsa import (
    compute_debiased_linear_cka,
    compute_mknn_overlap,
    compute_rsa_mantel,
    cosine_distance_matrix,
    evaluate_layer_alignment,
    unbiased_hsic_linear,
)


def _random_orthonormal_rows(k: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Return a k x d matrix Q with orthonormal rows (Q @ Q.T == I_k), for k <= d."""
    mat = rng.normal(size=(d, k))
    q, _ = np.linalg.qr(mat, mode="reduced")
    return q.T  # (k, d)


class TestTrainingFreeCrossModelRSA(unittest.TestCase):
    def test_zero_sklearn_imports(self) -> None:
        src = Path(rsa_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import sklearn", src)
        self.assertNotIn("from sklearn", src)

    def test_vectorized_permutations_match_naive_exact(self) -> None:
        rng = np.random.default_rng(123)
        X = rng.normal(size=(12, 32))
        Y = 0.6 * X[:, :16] + rng.normal(scale=0.5, size=(12, 16))
        iu = np.triu_indices(12, k=1)

        Dx = cosine_distance_matrix(X)
        Dy = cosine_distance_matrix(Y)
        vx = Dx[iu]

        # Naive Mantel check for 5 random permutations vs pre-standardized matrix lookup
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        Kt = Xc @ Xc.T
        Lt = Yc @ Yc.T
        np.fill_diagonal(Kt, 0.0)
        np.fill_diagonal(Lt, 0.0)
        kt_u = Kt[iu]
        rk = Kt.sum(axis=1)
        rl = Lt.sum(axis=1)
        mid = (Kt.sum() * Lt.sum()) / (11.0 * 10.0)

        for _ in range(5):
            perm = rng.permutation(12)
            # Naive Mantel
            Dy_p = Dy[perm][:, perm]
            r_p_naive, _ = pearsonr(vx, Dy_p[iu])
            r_s_naive, _ = spearmanr(vx, Dy_p[iu])
            # Vectorized formula check
            p0, p1 = perm[iu[0]], perm[iu[1]]
            vy_p = Dy[p0, p1]
            self.assertAlmostEqual(r_p_naive, pearsonr(vx, vy_p)[0], places=12)
            self.assertAlmostEqual(r_s_naive, spearmanr(vx, vy_p)[0], places=12)

            # Naive unbiased HSIC vs fast permutation identity
            Lt_p = Lt[perm][:, perm]
            hsic_naive = unbiased_hsic_linear(Kt, Lt_p)
            tr_fast = 2.0 * float(np.dot(Lt[p0, p1], kt_u))
            cross_fast = (2.0 / 10.0) * float(np.dot(rl[perm], rk))
            hsic_fast = (tr_fast + mid - cross_fast) / (12.0 * 9.0)
            self.assertAlmostEqual(hsic_naive, hsic_fast, places=12)

    def test_orthogonal_rotation_and_scaling_exact_invariance(self) -> None:
        rng = np.random.default_rng(7)
        n, d1, d2 = 20, 2560, 256
        Y = rng.normal(size=(n, d2))
        Q = _random_orthonormal_rows(d2, d1, rng)  # Q @ Q.T = I_256
        X = 3.7 * (Y @ Q)  # Isometric embedding into R^2560 + positive scaling

        rsa = compute_rsa_mantel(X, Y, n_perm=10000, n_boot=2000, seed=42)
        cka = compute_debiased_linear_cka(X, Y, n_perm=10000, seed=42)
        mknn = compute_mknn_overlap(X, Y, k_values=(3, 5), n_perm=10000, seed=42)

        self.assertAlmostEqual(rsa["spearman_r"], 1.0, places=5)
        self.assertAlmostEqual(rsa["pearson_r"], 1.0, places=5)
        self.assertLess(rsa["spearman_p_one_sided"], 0.001)
        self.assertLess(rsa["pearson_p_one_sided"], 0.001)
        self.assertAlmostEqual(rsa["spearman_ci95"][0], 1.0, places=5)
        self.assertAlmostEqual(rsa["spearman_ci95"][1], 1.0, places=5)

        self.assertAlmostEqual(cka["cka_debiased"], 1.0, places=5)
        self.assertAlmostEqual(cka["cka_biased"], 1.0, places=5)
        self.assertLess(cka["p_one_sided"], 0.001)

        self.assertAlmostEqual(mknn["by_k"]["3"]["mknn"], 1.0, places=5)
        self.assertAlmostEqual(mknn["by_k"]["5"]["mknn"], 1.0, places=5)
        self.assertLess(mknn["by_k"]["3"]["p_one_sided"], 0.001)
        self.assertLess(mknn["by_k"]["5"]["p_one_sided"], 0.001)

    def test_independent_gaussian_small_n_high_d_unbiasedness(self) -> None:
        rng = np.random.default_rng(2026)
        n, d1, d2 = 20, 2560, 256

        # Across 25 independent draws: verify biased CKA is heavily inflated at N=20, high d
        # while debiased CKA is centered near 0.0!
        biased_vals = []
        debiased_vals = []
        for trial in range(25):
            X = rng.normal(size=(n, d1))
            Y = rng.normal(size=(n, d2))
            res = compute_debiased_linear_cka(X, Y, n_perm=200, seed=trial)
            biased_vals.append(res["cka_biased"])
            debiased_vals.append(res["cka_debiased"])

        mean_biased = float(np.mean(biased_vals))
        mean_debiased = float(np.mean(debiased_vals))
        self.assertGreater(mean_biased, 0.70, f"Expected biased CKA inflation, got {mean_biased}")
        self.assertLess(
            abs(mean_debiased), 0.06, f"Expected debiased CKA centered near 0, got {mean_debiased}"
        )

        # Single full 10,000-permutation null run
        X0 = rng.normal(size=(n, d1))
        Y0 = rng.normal(size=(n, d2))
        rsa0 = compute_rsa_mantel(X0, Y0, n_perm=10000, n_boot=1000, seed=42)
        cka0 = compute_debiased_linear_cka(X0, Y0, n_perm=10000, seed=42)
        mknn0 = compute_mknn_overlap(X0, Y0, k_values=(3, 5), n_perm=10000, seed=42)

        self.assertGreater(rsa0["spearman_p_one_sided"], 0.05)
        self.assertGreater(cka0["p_one_sided"], 0.05)
        self.assertGreater(mknn0["by_k"]["3"]["p_one_sided"], 0.05)
        self.assertGreater(mknn0["by_k"]["5"]["p_one_sided"], 0.05)

        # Verify analytical mKNN null expectation k / (N - 1) matches permutation mean
        self.assertAlmostEqual(
            mknn0["by_k"]["3"]["perm_null_mean"], 3.0 / 19.0, delta=0.005
        )
        self.assertAlmostEqual(
            mknn0["by_k"]["5"]["perm_null_mean"], 5.0 / 19.0, delta=0.005
        )

    def test_partially_aligned_noisy_signal_and_layer_sweep(self) -> None:
        rng = np.random.default_rng(99)
        n, d1, d2, k_shared = 20, 2560, 256, 8
        latent = rng.normal(size=(n, k_shared))
        W_y = _random_orthonormal_rows(k_shared, d2, rng)
        W_x = _random_orthonormal_rows(k_shared, d1, rng)

        Y = latent @ W_y + rng.normal(scale=0.04, size=(n, d2))
        H_noise = rng.normal(size=(n, d1))
        H_partial = 0.55 * (latent @ W_x) + rng.normal(scale=0.045, size=(n, d1))
        H_strong = 1.00 * (latent @ W_x) + rng.normal(scale=0.005, size=(n, d1))

        # Partially aligned signal recovers significant p < 0.01 across ALL 3 metrics
        rsa = compute_rsa_mantel(H_partial, Y, n_perm=10000, n_boot=2000, seed=42)
        cka = compute_debiased_linear_cka(H_partial, Y, n_perm=10000, seed=42)
        mknn = compute_mknn_overlap(H_partial, Y, k_values=(3, 5), n_perm=10000, seed=42)

        self.assertLess(rsa["spearman_p_one_sided"], 0.01)
        self.assertLess(rsa["pearson_p_one_sided"], 0.01)
        self.assertLess(cka["p_one_sided"], 0.01)
        self.assertLess(mknn["by_k"]["3"]["p_one_sided"], 0.01)
        self.assertLess(mknn["by_k"]["5"]["p_one_sided"], 0.01)

        # Layer-sweep helper test + runtime speed check
        t0 = time.perf_counter()
        df, summary = evaluate_layer_alignment(
            {0: H_noise, 20: H_partial, 40: H_strong},
            Y,
            perturbation_names=[f"GENE_{i:02d}" for i in range(n)],
            n_perm=10000,
            n_boot=2000,
            seed=42,
        )
        dt = time.perf_counter() - t0
        self.assertEqual(len(df), 3)
        self.assertEqual(summary["n_perturbations"], 20)
        self.assertEqual(summary["n_pairs"], 190)
        self.assertEqual(summary["best_layers"]["rsa_spearman_r"]["layer"], 40)
        self.assertEqual(summary["best_layers"]["cka_debiased"]["layer"], 40)
        self.assertEqual(summary["best_layers"]["mknn_5"]["layer"], 40)
        # Ensure clean JSON serialization
        encoded = json.dumps(summary)
        self.assertIn("rsa_spearman_r", encoded)
        # Fast execution check (3 layers x 10k perms + 2k boot should finish in a few seconds)
        self.assertLess(dt, 15.0)


if __name__ == "__main__":
    unittest.main()

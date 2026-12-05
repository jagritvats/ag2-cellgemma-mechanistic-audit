"""Strictly training-free, zero-parameter cross-model representational similarity metrics.

Pure NumPy/SciPy/Pandas implementation with ZERO fitted models (no Ridge, no Procrustes,
no sklearn), designed for comparing CellGemma perturbation hidden states H_layer (N x d1)
against AlphaGenome 2 encode_cells() perturbation shifts Delta_z (N x d2) in full
compliance with AlphaGenome 2 Terms of Service.

Implements:
  1. RSA (Representational Similarity Analysis, Mantel test):
     - Pairwise cosine-distance upper triangles (Spearman & Pearson)
     - Exact 10,000-permutation Mantel p-values (one-sided & two-sided)
     - 95% perturbation-level bootstrap CIs (excluding self-duplicate pairs)
  2. Debiased Linear CKA (Song et al. 2012 / Kornblith et al. 2019 / Murphy et al. 2024):
     - Unbiased HSIC_1 estimator immune to small-N, high-d inflation
     - Also reports standard biased linear CKA for transparency
     - Exact 10,000-permutation p-value
  3. Mutual k-Nearest Neighbor Overlap (mKNN) at k in {3, 5}:
     - Exact 10,000-permutation p-value, null mean/std, analytical null k/(N-1), z-score
  4. Layer-sweep helper (`evaluate_layer_alignment`) returning a tidy DataFrame + JSON summary.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata


# ---------------------------------------------------------------------------
# Internal matrix utilities
# ---------------------------------------------------------------------------


def _validate_pair(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if X64.ndim != 2 or Y64.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got shapes {X64.shape} and {Y64.shape}.")
    if X64.shape[0] != Y64.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X has N={X64.shape[0]} vs Y has N={Y64.shape[0]}."
        )
    if X64.shape[0] < 4:
        raise ValueError(
            f"Need at least N=4 perturbations for unbiased HSIC/RSA, got N={X64.shape[0]}."
        )
    if not (np.all(np.isfinite(X64)) and np.all(np.isfinite(Y64))):
        raise ValueError("Input representation matrices contain NaN or Inf values.")
    return X64, Y64


def cosine_similarity_matrix(X: np.ndarray, *, center: bool = False) -> np.ndarray:
    """Compute N x N cosine similarity matrix in [-1, 1] with exact 1.0 diagonal."""
    M = np.asarray(X, dtype=np.float64)
    if center:
        M = M - M.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = M / safe_norms
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def cosine_distance_matrix(X: np.ndarray, *, center: bool = False) -> np.ndarray:
    """Compute N x N cosine distance matrix (1 - cosine_sim) with exact 0.0 diagonal."""
    dist = 1.0 - cosine_similarity_matrix(X, center=center)
    np.fill_diagonal(dist, 0.0)
    return dist


def _generate_permutations(n: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """Vectorized generation of `n_perm` uniform random permutations of {0..n-1}."""
    # argsort of continuous uniform draws produces exact i.i.d. uniform permutations
    return np.argsort(rng.random((n_perm, n)), axis=1)


def _pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(ac, bc) / denom, -1.0, 1.0))


def _spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson_1d(rankdata(a), rankdata(b))


# ---------------------------------------------------------------------------
# 1. RSA (Representational Similarity Analysis, Mantel Test)
# ---------------------------------------------------------------------------


def compute_rsa_mantel(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 42,
    center: bool = False,
) -> dict[str, Any]:
    """Compute cosine-distance RSA (Spearman & Pearson) with Mantel permutation p-values
    and 95% perturbation-level bootstrap confidence intervals.
    """
    X64, Y64 = _validate_pair(X, Y)
    n = X64.shape[0]
    iu0, iu1 = np.triu_indices(n, k=1)
    m = len(iu0)

    Dx = cosine_distance_matrix(X64, center=center)
    Dy = cosine_distance_matrix(Y64, center=center)
    vx = Dx[iu0, iu1]
    vy = Dy[iu0, iu1]

    obs_pearson = _pearson_1d(vx, vy)
    obs_spearman = _spearman_1d(vx, vy)

    # Pre-standardize upper-triangle vectors and symmetric rank/value matrices for exact
    # vectorized Mantel permutations (multiset of upper-triangle entries of Dy is invariant
    # under simultaneous row+column permutation!).
    rx = rankdata(vx)
    ry = rankdata(vy)
    Ry = np.zeros((n, n), dtype=np.float64)
    Ry[iu0, iu1] = ry
    Ry[iu1, iu0] = ry

    sx_std = float(vx.std())
    sy_std = float(vy.std())
    srx_std = float(rx.std())
    sry_std = float(ry.std())

    zx = (vx - vx.mean()) / sx_std if sx_std > 1e-15 else np.zeros_like(vx)
    Zy = (Dy - vy.mean()) / sy_std if sy_std > 1e-15 else np.zeros_like(Dy)
    zrx = (rx - rx.mean()) / srx_std if srx_std > 1e-15 else np.zeros_like(rx)
    Zry = (Ry - ry.mean()) / sry_std if sry_std > 1e-15 else np.zeros_like(Ry)

    rng = np.random.default_rng(seed)
    perm_pearson = np.empty(n_perm, dtype=np.float64)
    perm_spearman = np.empty(n_perm, dtype=np.float64)

    batch_size = 2000
    for start in range(0, n_perm, batch_size):
        bs = min(batch_size, n_perm - start)
        perms = _generate_permutations(n, bs, rng)
        p0 = perms[:, iu0]
        p1 = perms[:, iu1]
        if sx_std > 1e-15 and sy_std > 1e-15:
            perm_pearson[start : start + bs] = (Zy[p0, p1] @ zx) / float(m)
        else:
            perm_pearson[start : start + bs] = 0.0
        if srx_std > 1e-15 and sry_std > 1e-15:
            perm_spearman[start : start + bs] = (Zry[p0, p1] @ zrx) / float(m)
        else:
            perm_spearman[start : start + bs] = 0.0

    eps = 1e-12
    p_pearson_one = float((np.sum(perm_pearson >= obs_pearson - eps) + 1) / (n_perm + 1))
    p_pearson_two = float((np.sum(np.abs(perm_pearson) >= abs(obs_pearson) - eps) + 1) / (n_perm + 1))
    p_spearman_one = float((np.sum(perm_spearman >= obs_spearman - eps) + 1) / (n_perm + 1))
    p_spearman_two = float((np.sum(np.abs(perm_spearman) >= abs(obs_spearman) - eps) + 1) / (n_perm + 1))

    # 95% bootstrap CI resampling perturbations with replacement, strictly excluding
    # duplicate-self pairs (idx[i] == idx[j]) to avoid zero-distance inflation.
    boot_p: list[float] = []
    boot_s: list[float] = []
    for _ in range(n_boot):
        b_idx = rng.integers(0, n, size=n)
        u = b_idx[iu0]
        v = b_idx[iu1]
        valid = u != v
        if int(valid.sum()) < 3:
            continue
        bx = Dx[u[valid], v[valid]]
        by = Dy[u[valid], v[valid]]
        if bx.std() <= 1e-15 or by.std() <= 1e-15:
            continue
        boot_p.append(_pearson_1d(bx, by))
        boot_s.append(_spearman_1d(bx, by))

    ci_p = (
        [round(float(np.percentile(boot_p, 2.5)), 6), round(float(np.percentile(boot_p, 97.5)), 6)]
        if boot_p
        else [None, None]
    )
    ci_s = (
        [round(float(np.percentile(boot_s, 2.5)), 6), round(float(np.percentile(boot_s, 97.5)), 6)]
        if boot_s
        else [None, None]
    )

    return {
        "n_samples": int(n),
        "n_pairs": int(m),
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
        "spearman_r": round(obs_spearman, 6),
        "spearman_p_one_sided": round(p_spearman_one, 6),
        "spearman_p_two_sided": round(p_spearman_two, 6),
        "spearman_ci95": ci_s,
        "spearman_perm_null_mean": round(float(perm_spearman.mean()), 6),
        "spearman_perm_null_std": round(float(perm_spearman.std()), 6),
        "pearson_r": round(obs_pearson, 6),
        "pearson_p_one_sided": round(p_pearson_one, 6),
        "pearson_p_two_sided": round(p_pearson_two, 6),
        "pearson_ci95": ci_p,
        "pearson_perm_null_mean": round(float(perm_pearson.mean()), 6),
        "pearson_perm_null_std": round(float(perm_pearson.std()), 6),
    }


# ---------------------------------------------------------------------------
# 2. Debiased Linear CKA (Unbiased HSIC_1 estimator)
# ---------------------------------------------------------------------------


def unbiased_hsic_linear(Kt: np.ndarray, Lt: np.ndarray) -> float:
    """Compute Song et al. (2012) unbiased HSIC_1 given zero-diagonal Gram matrices Kt, Lt."""
    n = Kt.shape[0]
    if n < 4:
        raise ValueError(f"Unbiased HSIC requires n >= 4, got {n}.")
    trace_term = float(np.sum(Kt * Lt))
    sum_k = float(Kt.sum())
    sum_l = float(Lt.sum())
    rk = Kt.sum(axis=1)
    rl = Lt.sum(axis=1)
    middle = (sum_k * sum_l) / float((n - 1) * (n - 2))
    cross = (2.0 / float(n - 2)) * float(np.dot(rk, rl))
    return (trace_term + middle - cross) / float(n * (n - 3))


def compute_debiased_linear_cka(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Debiased Linear CKA (Song et al. 2012 / Kornblith et al. 2019 / Murphy et al. 2024)
    alongside standard biased linear CKA and exact permutation p-values.
    """
    X64, Y64 = _validate_pair(X, Y)
    n = X64.shape[0]
    iu0, iu1 = np.triu_indices(n, k=1)

    Xc = X64 - X64.mean(axis=0, keepdims=True)
    Yc = Y64 - Y64.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T

    # Standard biased linear CKA (for transparent comparison against small-N inflation)
    denom_biased = float(np.linalg.norm(K, "fro") * np.linalg.norm(L, "fro"))
    cka_biased = float(np.sum(K * L) / denom_biased) if denom_biased > 1e-15 else 0.0

    # Zero-diagonal Gram matrices for unbiased HSIC_1
    Kt = K.copy()
    Lt = L.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)

    hsic_xy = unbiased_hsic_linear(Kt, Lt)
    hsic_xx = unbiased_hsic_linear(Kt, Kt)
    hsic_yy = unbiased_hsic_linear(Lt, Lt)

    denom_unbiased = float(np.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0)))
    cka_debiased = float(hsic_xy / denom_unbiased) if denom_unbiased > 1e-15 else 0.0

    # Exact vectorized 10,000-permutation test for unbiased HSIC_1 / debiased CKA:
    # Under permutation pi of Lt:
    #   - sum(Lt_pi) == sum(Lt) (invariant)
    #   - row_sums(Lt_pi) == rl[pi]
    #   - tr(Kt @ Lt_pi) == 2 * sum_{i<j} Kt[i,j] * Lt[pi[i], pi[j]]
    #   - hsic_xx and hsic_yy are 100% invariant under permutation!
    kt_upper = Kt[iu0, iu1]
    rk = Kt.sum(axis=1)
    rl = Lt.sum(axis=1)
    middle_const = float(Kt.sum() * Lt.sum()) / float((n - 1) * (n - 2))
    scale = 1.0 / float(n * (n - 3))
    cross_coeff = 2.0 / float(n - 2)

    rng = np.random.default_rng(seed)
    perm_cka = np.empty(n_perm, dtype=np.float64)
    batch_size = 2000
    for start in range(0, n_perm, batch_size):
        bs = min(batch_size, n_perm - start)
        perms = _generate_permutations(n, bs, rng)
        if denom_unbiased <= 1e-15:
            perm_cka[start : start + bs] = 0.0
            continue
        p0 = perms[:, iu0]
        p1 = perms[:, iu1]
        tr_vals = 2.0 * (Lt[p0, p1] @ kt_upper)
        cross_vals = cross_coeff * (rl[perms] @ rk)
        hsic_perm = scale * (tr_vals + middle_const - cross_vals)
        perm_cka[start : start + bs] = hsic_perm / denom_unbiased

    eps = 1e-12
    p_one = float((np.sum(perm_cka >= cka_debiased - eps) + 1) / (n_perm + 1))
    p_two = float((np.sum(np.abs(perm_cka) >= abs(cka_debiased) - eps) + 1) / (n_perm + 1))

    return {
        "n_samples": int(n),
        "n_perm": int(n_perm),
        "cka_debiased": round(cka_debiased, 6),
        "cka_biased": round(cka_biased, 6),
        "hsic_xy_unbiased": float(hsic_xy),
        "hsic_xx_unbiased": float(hsic_xx),
        "hsic_yy_unbiased": float(hsic_yy),
        "p_one_sided": round(p_one, 6),
        "p_two_sided": round(p_two, 6),
        "perm_null_mean": round(float(perm_cka.mean()), 6),
        "perm_null_std": round(float(perm_cka.std()), 6),
    }


# ---------------------------------------------------------------------------
# 3. Mutual k-Nearest Neighbor Overlap (mKNN)
# ---------------------------------------------------------------------------


def _knn_adjacency(sim_mat: np.ndarray, k: int) -> np.ndarray:
    """Return N x N boolean adjacency matrix of top-k cosine neighbors (strictly excluding self)."""
    n = sim_mat.shape[0]
    if k <= 0 or k >= n:
        raise ValueError(f"k must satisfy 1 <= k <= N-1 (N={n}), got k={k}.")
    s = sim_mat.copy()
    np.fill_diagonal(s, -np.inf)
    adj = np.zeros((n, n), dtype=np.int8)
    # Deterministic tie-breaking via argsort descending on each row
    for i in range(n):
        top_k = np.argsort(-s[i], kind="mergesort")[:k]
        adj[i, top_k] = 1
    return adj


def compute_mknn_overlap(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    k_values: Sequence[int] = (3, 5),
    n_perm: int = 10000,
    seed: int = 42,
    center: bool = False,
) -> dict[str, Any]:
    """Compute Mutual k-Nearest Neighbor overlap (mKNN@k) with exact permutation p-values
    and z-scores against the permutation null (analytical expectation = k / (N - 1)).
    """
    X64, Y64 = _validate_pair(X, Y)
    n = X64.shape[0]
    Sx = cosine_similarity_matrix(X64, center=center)
    Sy = cosine_similarity_matrix(Y64, center=center)

    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {"n_samples": int(n), "n_perm": int(n_perm), "by_k": {}}

    for k in k_values:
        Ax = _knn_adjacency(Sx, k)
        Ay = _knn_adjacency(Sy, k)
        obs = float(np.sum(Ax * Ay)) / float(n * k)
        expected_null = float(k) / float(n - 1)

        # Sparse coordinates of the N*k ones in Ax for fast exact permutation lookup
        ax_r, ax_c = np.where(Ax == 1)
        perm_vals = np.empty(n_perm, dtype=np.float64)
        batch_size = 2000
        for start in range(0, n_perm, batch_size):
            bs = min(batch_size, n_perm - start)
            perms = _generate_permutations(n, bs, rng)
            hits = Ay[perms[:, ax_r], perms[:, ax_c]].sum(axis=1)
            perm_vals[start : start + bs] = hits / float(n * k)

        null_mean = float(perm_vals.mean())
        null_std = float(perm_vals.std())
        z_score = float((obs - null_mean) / null_std) if null_std > 1e-12 else 0.0
        eps = 1e-12
        p_one = float((np.sum(perm_vals >= obs - eps) + 1) / (n_perm + 1))
        p_two = float(
            (np.sum(np.abs(perm_vals - null_mean) >= abs(obs - null_mean) - eps) + 1)
            / (n_perm + 1)
        )

        results["by_k"][str(int(k))] = {
            "k": int(k),
            "mknn": round(obs, 6),
            "expected_null": round(expected_null, 6),
            "perm_null_mean": round(null_mean, 6),
            "perm_null_std": round(null_std, 6),
            "z_score": round(z_score, 4),
            "p_one_sided": round(p_one, 6),
            "p_two_sided": round(p_two, 6),
        }

    return results


# ---------------------------------------------------------------------------
# 4. Layer-Sweep Helper (`evaluate_layer_alignment`)
# ---------------------------------------------------------------------------


def evaluate_layer_alignment(
    layer_representations: Mapping[int | str, np.ndarray],
    target_z: np.ndarray,
    *,
    perturbation_names: Sequence[str] | None = None,
    k_values: Sequence[int] = (3, 5),
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 42,
    center_rsa: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate training-free RSA, Debiased CKA, and mKNN@{3,5} across all layers vs `target_z`.

    Returns:
      - df: tidy DataFrame with one row per layer
      - summary: JSON-serializable dict with global metadata, best-layer pointers, and
                 complete per-layer metric blocks.
    """
    Z = np.asarray(target_z, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError(f"Expected 2D target_z, got shape {Z.shape}.")
    n_samples, d_target = Z.shape
    if perturbation_names is not None and len(perturbation_names) != n_samples:
        raise ValueError(
            f"perturbation_names length ({len(perturbation_names)}) != N ({n_samples})."
        )

    # Sort layers deterministically (numeric order if all int-like, else string order)
    raw_keys = list(layer_representations.keys())
    try:
        ordered_keys = sorted(raw_keys, key=lambda x: int(x))
    except (TypeError, ValueError):
        ordered_keys = sorted(raw_keys, key=str)

    rows: list[dict[str, Any]] = []
    per_layer_detail: dict[str, Any] = {}

    for i_layer, layer_key in enumerate(ordered_keys):
        H = np.asarray(layer_representations[layer_key], dtype=np.float64)
        layer_seed = seed + 1009 * i_layer

        rsa = compute_rsa_mantel(
            H, Z, n_perm=n_perm, n_boot=n_boot, seed=layer_seed, center=center_rsa
        )
        cka = compute_debiased_linear_cka(H, Z, n_perm=n_perm, seed=layer_seed + 1)
        mknn = compute_mknn_overlap(
            H, Z, k_values=k_values, n_perm=n_perm, seed=layer_seed + 2, center=center_rsa
        )

        row: dict[str, Any] = {
            "layer": layer_key,
            "d_layer": int(H.shape[1]),
            "rsa_spearman_r": rsa["spearman_r"],
            "rsa_spearman_p": rsa["spearman_p_one_sided"],
            "rsa_spearman_ci_lo": rsa["spearman_ci95"][0],
            "rsa_spearman_ci_hi": rsa["spearman_ci95"][1],
            "rsa_pearson_r": rsa["pearson_r"],
            "rsa_pearson_p": rsa["pearson_p_one_sided"],
            "rsa_pearson_ci_lo": rsa["pearson_ci95"][0],
            "rsa_pearson_ci_hi": rsa["pearson_ci95"][1],
            "cka_debiased": cka["cka_debiased"],
            "cka_debiased_p": cka["p_one_sided"],
            "cka_biased": cka["cka_biased"],
        }
        for k in k_values:
            mk = mknn["by_k"][str(int(k))]
            row[f"mknn_{k}"] = mk["mknn"]
            row[f"mknn_{k}_z"] = mk["z_score"]
            row[f"mknn_{k}_p"] = mk["p_one_sided"]

        rows.append(row)
        per_layer_detail[str(layer_key)] = {
            "layer": layer_key,
            "d_layer": int(H.shape[1]),
            "rsa": rsa,
            "cka": cka,
            "mknn": mknn,
        }

    df = pd.DataFrame(rows)

    def _best(col: str) -> dict[str, Any] | None:
        if df.empty or col not in df.columns:
            return None
        best_idx = int(df[col].idxmax())
        return {
            "layer": df.loc[best_idx, "layer"].item()
            if hasattr(df.loc[best_idx, "layer"], "item")
            else df.loc[best_idx, "layer"],
            "value": float(df.loc[best_idx, col]),
        }

    best_layers = {
        "rsa_spearman_r": _best("rsa_spearman_r"),
        "rsa_pearson_r": _best("rsa_pearson_r"),
        "cka_debiased": _best("cka_debiased"),
    }
    for k in k_values:
        best_layers[f"mknn_{k}"] = _best(f"mknn_{k}")

    summary: dict[str, Any] = {
        "n_perturbations": int(n_samples),
        "n_pairs": int(n_samples * (n_samples - 1) // 2),
        "d_target": int(d_target),
        "n_layers": len(ordered_keys),
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
        "perturbation_names": list(perturbation_names) if perturbation_names is not None else None,
        "best_layers": best_layers,
        "layers": per_layer_detail,
    }
    return df, summary

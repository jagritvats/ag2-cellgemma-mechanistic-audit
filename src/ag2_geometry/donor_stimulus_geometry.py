"""Reusable Training-Free Donor/Batch vs. Stimulus Embedding Geometry Analysis.

Strictly ToS-compliant (zero fitted ML models/probes). Given any cell or sample
embedding matrix X (N x D) along with condition labels (e.g. ctrl vs IFN-beta stim)
and batch/donor labels (e.g. 8 human donors), computes:
  1. Exact Euclidean variance decomposition:
     - Marginal R^2, Type II semi-partial Delta-R^2, and Type II partial R^2
     - One-way and Type II conditional PERMANOVA pseudo-F + permutation p-values
       (with within-stratum permutations for conditional tests)
  2. Silhouette scores (Euclidean and cosine, pure SciPy/NumPy) for condition vs. donor/batch
  3. Centroid L2 displacement SNR: ||delta_perturbation|| / ||delta_batch_or_donor||
     (both unconditional pairwise centroid distances and donor-matched paired shift)
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist


def _encode_labels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode arbitrary 1D label array into contiguous integers 0..K-1 and unique class names."""
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D label array, got shape {arr.shape}")
    classes, inv = np.unique(arr.astype(str), return_inverse=True)
    return inv.astype(np.int64), classes


def _onehot_no_intercept(codes: np.ndarray, n_classes: int) -> np.ndarray:
    """Drop-first one-hot matrix of shape (N, K-1)."""
    if n_classes <= 1:
        return np.zeros((len(codes), 0), dtype=np.float64)
    mat = np.zeros((len(codes), n_classes - 1), dtype=np.float64)
    mask = codes > 0
    mat[mask, codes[mask] - 1] = 1.0
    return mat


def _projection_ss(X_design: np.ndarray, Y_centered: np.ndarray) -> tuple[float, int]:
    """Compute exact regression sum of squares ||P_X Y_centered||_F^2 and effective rank of X_design.

    Assumes Y_centered has column-mean 0; X_design should NOT include an intercept (we center X_design
    so the projection is orthogonal to the constant vector 1).
    """
    if X_design.shape[1] == 0:
        return 0.0, 0
    Xc = X_design - X_design.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(Xc, full_matrices=False)
    tol = max(Xc.shape) * np.finfo(np.float64).eps * (s[0] if len(s) else 1.0)
    rank = int(np.sum(s > tol))
    if rank == 0:
        return 0.0, 0
    U = u[:, :rank]
    proj = U.T @ Y_centered  # (rank, D)
    ss = float(np.sum(proj * proj))
    return ss, rank


def _oneway_ss_fast(codes: np.ndarray, n_classes: int, Y_centered: np.ndarray) -> float:
    """Fast exact one-way between-group sum of squares in Euclidean space."""
    if n_classes <= 1:
        return 0.0
    ss = 0.0
    for k in range(n_classes):
        mask = codes == k
        n_k = int(mask.sum())
        if n_k > 0:
            mean_k = Y_centered[mask].sum(axis=0) / n_k
            ss += n_k * float(np.dot(mean_k, mean_k))
    return ss


def _permute_within_strata(
    codes: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute `codes` independently within each level of `strata`."""
    out = codes.copy()
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        if len(idx) > 1:
            out[idx] = out[rng.permutation(idx)]
    return out


def compute_variance_decomposition_permanova(
    embeddings: np.ndarray,
    condition_labels: np.ndarray,
    batch_labels: np.ndarray,
    n_permutations: int = 999,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact multivariate Euclidean variance decomposition + one-way & conditional PERMANOVA."""
    Y = np.asarray(embeddings, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"Expected 2D embeddings (N, D), got {Y.shape}")
    n_samples = Y.shape[0]

    cond_codes, cond_classes = _encode_labels(condition_labels)
    batch_codes, batch_classes = _encode_labels(batch_labels)
    if len(cond_codes) != n_samples or len(batch_codes) != n_samples:
        raise ValueError("Embeddings and label arrays must have matching length N")

    n_cond = len(cond_classes)
    n_batch = len(batch_classes)

    Y_c = Y - Y.mean(axis=0, keepdims=True)
    ss_total = float(np.sum(Y_c * Y_c))
    if ss_total <= 0.0:
        raise ValueError("Embeddings have zero total variance")

    X_cond = _onehot_no_intercept(cond_codes, n_cond)
    X_batch = _onehot_no_intercept(batch_codes, n_batch)
    X_joint = np.hstack([X_cond, X_batch])

    ss_cond, df_cond = _projection_ss(X_cond, Y_c)
    ss_batch, df_batch = _projection_ss(X_batch, Y_c)
    ss_joint, df_joint = _projection_ss(X_joint, Y_c)
    ss_resid = max(0.0, ss_total - ss_joint)
    df_resid = n_samples - 1 - df_joint

    # Type II unique sums of squares
    ss_cond_given_batch = max(0.0, ss_joint - ss_batch)
    ss_batch_given_cond = max(0.0, ss_joint - ss_cond)
    df_cond_given_batch = max(0, df_joint - df_batch)
    df_batch_given_cond = max(0, df_joint - df_cond)

    r2_cond = ss_cond / ss_total
    r2_batch = ss_batch / ss_total
    r2_joint = ss_joint / ss_total
    r2_resid = ss_resid / ss_total

    semipartial_r2_cond = ss_cond_given_batch / ss_total
    semipartial_r2_batch = ss_batch_given_cond / ss_total
    partial_r2_cond = (
        ss_cond_given_batch / (ss_cond_given_batch + ss_resid)
        if (ss_cond_given_batch + ss_resid) > 0
        else 0.0
    )
    partial_r2_batch = (
        ss_batch_given_cond / (ss_batch_given_cond + ss_resid)
        if (ss_batch_given_cond + ss_resid) > 0
        else 0.0
    )

    def pseudo_f(ss_num: float, df_num: int, ss_den: float, df_den: int) -> float:
        if df_num <= 0 or df_den <= 0 or ss_den <= 0.0:
            return float("nan")
        return float((ss_num / df_num) / (ss_den / df_den))

    f_cond_oneway = pseudo_f(ss_cond, df_cond, ss_total - ss_cond, n_samples - 1 - df_cond)
    f_batch_oneway = pseudo_f(ss_batch, df_batch, ss_total - ss_batch, n_samples - 1 - df_batch)
    f_cond_partial = pseudo_f(ss_cond_given_batch, df_cond_given_batch, ss_resid, df_resid)
    f_batch_partial = pseudo_f(ss_batch_given_cond, df_batch_given_cond, ss_resid, df_resid)

    # Pre-residualize Y for fast exact conditional permutations:
    # Given fixed batch strata, permuting condition within batch strata preserves the exact
    # batch space P_batch, so SS(cond | batch) = ||P_{X_c_orth} Y_resid_batch||_F^2.
    # Even simpler and exact for any unbalanced design: project out batch once from Y -> Y_orth_batch,
    # and for each permuted cond design X_c_perm, project out batch from X_c_perm!
    rng = np.random.default_rng(seed)

    def _orth_basis(X_mat: np.ndarray) -> np.ndarray:
        if X_mat.shape[1] == 0:
            return np.zeros((n_samples, 0), dtype=np.float64)
        Xc = X_mat - X_mat.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(Xc, full_matrices=False)
        tol = max(Xc.shape) * np.finfo(np.float64).eps * (s[0] if len(s) else 1.0)
        return u[:, s > tol]

    U_batch = _orth_basis(X_batch)
    U_cond = _orth_basis(X_cond)
    Y_orth_batch = Y_c - U_batch @ (U_batch.T @ Y_c)
    Y_orth_cond = Y_c - U_cond @ (U_cond.T @ Y_c)
    ss_resid_batch_only = float(np.sum(Y_orth_batch * Y_orth_batch))
    ss_resid_cond_only = float(np.sum(Y_orth_cond * Y_orth_cond))

    # Check if strata have variation for stratified permutation; otherwise fall back to unrestricted
    has_cond_within_batch = any(
        len(np.unique(cond_codes[batch_codes == b])) > 1 for b in range(n_batch)
    )
    has_batch_within_cond = any(
        len(np.unique(batch_codes[cond_codes == c])) > 1 for c in range(n_cond)
    )

    ge_cond_oneway = 0
    ge_batch_oneway = 0
    ge_cond_partial = 0
    ge_batch_partial = 0

    for _ in range(n_permutations):
        # 1) One-way condition permutation
        if df_cond > 0:
            perm_c = rng.permutation(cond_codes)
            ss_p = _oneway_ss_fast(perm_c, n_cond, Y_c)
            f_p = pseudo_f(ss_p, df_cond, max(0.0, ss_total - ss_p), n_samples - 1 - df_cond)
            if f_p >= f_cond_oneway - 1e-12:
                ge_cond_oneway += 1

        # 2) One-way batch permutation
        if df_batch > 0:
            perm_b = rng.permutation(batch_codes)
            ss_p = _oneway_ss_fast(perm_b, n_batch, Y_c)
            f_p = pseudo_f(ss_p, df_batch, max(0.0, ss_total - ss_p), n_samples - 1 - df_batch)
            if f_p >= f_batch_oneway - 1e-12:
                ge_batch_oneway += 1

        # 3) Conditional condition | batch permutation
        if df_cond_given_batch > 0 and df_resid > 0:
            perm_c = (
                _permute_within_strata(cond_codes, batch_codes, rng)
                if has_cond_within_batch
                else rng.permutation(cond_codes)
            )
            Xp = _onehot_no_intercept(perm_c, n_cond)
            Xp = Xp - Xp.mean(axis=0, keepdims=True)
            Xp_orth = Xp - U_batch @ (U_batch.T @ Xp)
            ss_num_p, _ = _projection_ss(Xp_orth, Y_orth_batch)
            ss_den_p = max(0.0, ss_resid_batch_only - ss_num_p)
            f_p = pseudo_f(ss_num_p, df_cond_given_batch, ss_den_p, df_resid)
            if f_p >= f_cond_partial - 1e-12:
                ge_cond_partial += 1

        # 4) Conditional batch | condition permutation
        if df_batch_given_cond > 0 and df_resid > 0:
            perm_b = (
                _permute_within_strata(batch_codes, cond_codes, rng)
                if has_batch_within_cond
                else rng.permutation(batch_codes)
            )
            Xp = _onehot_no_intercept(perm_b, n_batch)
            Xp = Xp - Xp.mean(axis=0, keepdims=True)
            Xp_orth = Xp - U_cond @ (U_cond.T @ Xp)
            ss_num_p, _ = _projection_ss(Xp_orth, Y_orth_cond)
            ss_den_p = max(0.0, ss_resid_cond_only - ss_num_p)
            f_p = pseudo_f(ss_num_p, df_batch_given_cond, ss_den_p, df_resid)
            if f_p >= f_batch_partial - 1e-12:
                ge_batch_partial += 1

    denom_p = float(n_permutations + 1)
    return {
        "n_samples": int(n_samples),
        "n_dims": int(Y.shape[1]),
        "n_conditions": int(n_cond),
        "n_batches": int(n_batch),
        "ss_total": ss_total,
        "r2_condition_marginal": float(r2_cond),
        "r2_batch_marginal": float(r2_batch),
        "r2_joint_additive": float(r2_joint),
        "r2_residual": float(r2_resid),
        "semipartial_r2_condition_given_batch": float(semipartial_r2_cond),
        "semipartial_r2_batch_given_condition": float(semipartial_r2_batch),
        "partial_r2_condition_given_batch": float(partial_r2_cond),
        "partial_r2_batch_given_condition": float(partial_r2_batch),
        "r2_ratio_condition_to_batch_marginal": float(r2_cond / r2_batch) if r2_batch > 0 else float("inf"),
        "partial_r2_ratio_condition_to_batch": (
            float(partial_r2_cond / partial_r2_batch) if partial_r2_batch > 0 else float("inf")
        ),
        "permanova_condition_oneway_F": float(f_cond_oneway),
        "permanova_condition_oneway_p": float((1 + ge_cond_oneway) / denom_p) if df_cond > 0 else float("nan"),
        "permanova_batch_oneway_F": float(f_batch_oneway),
        "permanova_batch_oneway_p": float((1 + ge_batch_oneway) / denom_p) if df_batch > 0 else float("nan"),
        "permanova_condition_given_batch_F": float(f_cond_partial),
        "permanova_condition_given_batch_p": (
            float((1 + ge_cond_partial) / denom_p) if (df_cond_given_batch > 0 and df_resid > 0) else float("nan")
        ),
        "permanova_batch_given_condition_F": float(f_batch_partial),
        "permanova_batch_given_condition_p": (
            float((1 + ge_batch_partial) / denom_p) if (df_batch_given_cond > 0 and df_resid > 0) else float("nan")
        ),
        "n_permutations": int(n_permutations),
        "conditional_perm_stratified_cond_within_batch": bool(has_cond_within_batch),
        "conditional_perm_stratified_batch_within_cond": bool(has_batch_within_cond),
    }


def _silhouette_pure_scipy(
    X: np.ndarray,
    codes: np.ndarray,
    n_cls: int,
    metric: str,
    sample_size: int | None = None,
    seed: int = 42,
) -> float:
    """Exact training-free silhouette coefficient using SciPy cdist (zero sklearn)."""
    n = len(codes)
    if n_cls < 2 or n_cls >= n:
        return float("nan")
    if sample_size is not None and sample_size < n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=sample_size, replace=False)
        X = X[idx]
        codes = codes[idx]
        n = sample_size
    D = cdist(X, X, metric=metric)
    counts = np.bincount(codes, minlength=n_cls)
    s_vals = np.zeros(n, dtype=np.float64)
    for c in range(n_cls):
        mask = codes == c
        nc = int(counts[c])
        if nc == 0:
            continue
        if nc == 1:
            s_vals[mask] = 0.0
            continue
        # Intra-cluster mean distance a(i)
        a_i = D[np.ix_(mask, mask)].sum(axis=1) / (nc - 1)
        # Nearest other-cluster mean distance b(i)
        b_i = np.full(nc, np.inf, dtype=np.float64)
        for other in range(n_cls):
            if other == c or counts[other] == 0:
                continue
            other_mask = codes == other
            mean_d = D[np.ix_(mask, other_mask)].mean(axis=1)
            b_i = np.minimum(b_i, mean_d)
        denom = np.maximum(a_i, b_i)
        s_vals[mask] = np.where(denom > 0.0, (b_i - a_i) / denom, 0.0)
    return float(np.mean(s_vals))


def compute_silhouette_metrics(
    embeddings: np.ndarray,
    condition_labels: np.ndarray,
    batch_labels: np.ndarray,
    sample_size: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Euclidean and cosine silhouette scores for condition vs. donor/batch (training-free)."""
    X = np.asarray(embeddings, dtype=np.float64)
    c_codes, c_classes = _encode_labels(condition_labels)
    b_codes, b_classes = _encode_labels(batch_labels)

    return {
        "silhouette_condition_euclidean": _silhouette_pure_scipy(
            X, c_codes, len(c_classes), "euclidean", sample_size=sample_size, seed=seed
        ),
        "silhouette_batch_euclidean": _silhouette_pure_scipy(
            X, b_codes, len(b_classes), "euclidean", sample_size=sample_size, seed=seed
        ),
        "silhouette_condition_cosine": _silhouette_pure_scipy(
            X, c_codes, len(c_classes), "cosine", sample_size=sample_size, seed=seed
        ),
        "silhouette_batch_cosine": _silhouette_pure_scipy(
            X, b_codes, len(b_classes), "cosine", sample_size=sample_size, seed=seed
        ),
    }


def _mean_pairwise_centroid_l2(centroids: np.ndarray) -> float:
    """Mean pairwise L2 distance across K centroids (exact ||c1 - c2||_2 when K == 2)."""
    k = centroids.shape[0]
    if k < 2:
        return 0.0
    dists = []
    for i in range(k):
        for j in range(i + 1, k):
            dists.append(float(np.linalg.norm(centroids[i] - centroids[j])))
    return float(np.mean(dists))


def _centroid_rms_from_grand_mean(centroids: np.ndarray) -> float:
    if centroids.shape[0] < 2:
        return 0.0
    grand = centroids.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((centroids - grand) ** 2, axis=1))))


def compute_centroid_displacement_snr(
    embeddings: np.ndarray,
    condition_labels: np.ndarray,
    batch_labels: np.ndarray,
) -> dict[str, float]:
    """Centroid L2 displacement SNR: ||delta_perturbation|| / ||delta_batch_or_donor||."""
    X = np.asarray(embeddings, dtype=np.float64)
    c_codes, c_classes = _encode_labels(condition_labels)
    b_codes, b_classes = _encode_labels(batch_labels)

    cond_centroids = np.vstack([X[c_codes == k].mean(axis=0) for k in range(len(c_classes))])
    batch_centroids = np.vstack([X[b_codes == k].mean(axis=0) for k in range(len(b_classes))])

    delta_pert_l2 = _mean_pairwise_centroid_l2(cond_centroids)
    delta_batch_l2 = _mean_pairwise_centroid_l2(batch_centroids)
    snr_pairwise = float(delta_pert_l2 / delta_batch_l2) if delta_batch_l2 > 0 else float("inf")

    delta_pert_rms = _centroid_rms_from_grand_mean(cond_centroids)
    delta_batch_rms = _centroid_rms_from_grand_mean(batch_centroids)
    snr_rms = float(delta_pert_rms / delta_batch_rms) if delta_batch_rms > 0 else float("inf")

    # Within-condition mean pairwise batch distance (removes any condition imbalance across donors)
    within_cond_batch_dists = []
    for c in range(len(c_classes)):
        sub_centroids = []
        for b in range(len(b_classes)):
            m = (c_codes == c) & (b_codes == b)
            if m.any():
                sub_centroids.append(X[m].mean(axis=0))
        if len(sub_centroids) >= 2:
            within_cond_batch_dists.append(_mean_pairwise_centroid_l2(np.vstack(sub_centroids)))
    delta_batch_within_cond_l2 = float(np.mean(within_cond_batch_dists)) if within_cond_batch_dists else float("nan")

    # Donor-matched paired perturbation displacement (for binary condition)
    paired_mean_shift_l2 = float("nan")
    paired_per_donor_shift_l2_mean = float("nan")
    paired_shift_cosine_consistency = float("nan")
    if len(c_classes) == 2:
        shifts = []
        for b in range(len(b_classes)):
            m0 = (c_codes == 0) & (b_codes == b)
            m1 = (c_codes == 1) & (b_codes == b)
            if m0.any() and m1.any():
                shifts.append(X[m1].mean(axis=0) - X[m0].mean(axis=0))
        if shifts:
            shift_mat = np.vstack(shifts)
            mean_shift = shift_mat.mean(axis=0)
            paired_mean_shift_l2 = float(np.linalg.norm(mean_shift))
            norms = np.linalg.norm(shift_mat, axis=1)
            paired_per_donor_shift_l2_mean = float(np.mean(norms))
            if paired_mean_shift_l2 > 0 and np.all(norms > 0):
                cosines = (shift_mat @ mean_shift) / (norms * paired_mean_shift_l2)
                paired_shift_cosine_consistency = float(np.mean(cosines))

    snr_paired_vs_within_cond_batch = (
        float(paired_mean_shift_l2 / delta_batch_within_cond_l2)
        if np.isfinite(paired_mean_shift_l2) and np.isfinite(delta_batch_within_cond_l2) and delta_batch_within_cond_l2 > 0
        else float("nan")
    )

    return {
        "delta_perturbation_l2": float(delta_pert_l2),
        "delta_batch_l2": float(delta_batch_l2),
        "centroid_displacement_snr": float(snr_pairwise),
        "delta_perturbation_rms": float(delta_pert_rms),
        "delta_batch_rms": float(delta_batch_rms),
        "centroid_rms_snr": float(snr_rms),
        "delta_batch_within_cond_l2": float(delta_batch_within_cond_l2),
        "paired_mean_shift_l2": float(paired_mean_shift_l2),
        "paired_per_donor_shift_l2_mean": float(paired_per_donor_shift_l2_mean),
        "paired_shift_cosine_consistency": float(paired_shift_cosine_consistency),
        "paired_centroid_displacement_snr": float(snr_paired_vs_within_cond_batch),
    }


def analyze_donor_stimulus_geometry(
    embeddings: np.ndarray,
    condition_labels: np.ndarray,
    batch_or_donor_labels: np.ndarray,
    n_permutations: int = 999,
    silhouette_sample_size: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly training-free donor/batch vs. stimulus geometry suite."""
    var_perm = compute_variance_decomposition_permanova(
        embeddings=embeddings,
        condition_labels=condition_labels,
        batch_labels=batch_or_donor_labels,
        n_permutations=n_permutations,
        seed=seed,
    )
    sil = compute_silhouette_metrics(
        embeddings=embeddings,
        condition_labels=condition_labels,
        batch_labels=batch_or_donor_labels,
        sample_size=silhouette_sample_size,
        seed=seed,
    )
    snr = compute_centroid_displacement_snr(
        embeddings=embeddings,
        condition_labels=condition_labels,
        batch_labels=batch_or_donor_labels,
    )
    return {
        "variance_permanova": var_perm,
        "silhouette": sil,
        "centroid_displacement": snr,
    }


def run_synthetic_unit_tests() -> dict[str, Any]:
    """Verify exact recovery under two regimes: stimulus-dominated vs. donor-dominated."""
    rng = np.random.default_rng(12345)
    n_donors = 8
    n_per_cell = 20  # 8 * 2 * 20 = 320 samples
    dim = 32

    donors = np.repeat(np.arange(n_donors), 2 * n_per_cell)
    conds = np.tile(np.repeat([0, 1], n_per_cell), n_donors)
    n_total = len(donors)

    # Orthogonal ground-truth axes
    stim_axis = np.zeros(dim)
    stim_axis[0] = 1.0
    donor_axes = np.zeros((n_donors, dim))
    for d in range(n_donors):
        donor_axes[d, 1 + d] = 1.0

    # Regime A: Strong stimulus (shift=4.0), weak donor (scale=0.5), isotropic noise (sd=0.5)
    noise_a = rng.normal(0.0, 0.5, size=(n_total, dim))
    X_stim_dom = (conds[:, None] - 0.5) * 4.0 * stim_axis[None, :] + 0.5 * donor_axes[donors] + noise_a
    res_a = analyze_donor_stimulus_geometry(
        X_stim_dom, conds, donors, n_permutations=199, seed=7
    )

    assert res_a["variance_permanova"]["r2_condition_marginal"] > 3.0 * res_a["variance_permanova"]["r2_batch_marginal"]
    assert res_a["variance_permanova"]["permanova_condition_given_batch_p"] <= 0.01
    assert res_a["silhouette"]["silhouette_condition_euclidean"] > res_a["silhouette"]["silhouette_batch_euclidean"]
    assert res_a["centroid_displacement"]["centroid_displacement_snr"] > 3.0
    assert res_a["centroid_displacement"]["paired_shift_cosine_consistency"] > 0.9

    # Regime B: Donor-dominated (scale=4.0), weak/null stimulus (shift=0.05), noise (sd=0.5)
    noise_b = rng.normal(0.0, 0.5, size=(n_total, dim))
    X_donor_dom = (conds[:, None] - 0.5) * 0.05 * stim_axis[None, :] + 4.0 * donor_axes[donors] + noise_b
    res_b = analyze_donor_stimulus_geometry(
        X_donor_dom, conds, donors, n_permutations=199, seed=8
    )

    assert res_b["variance_permanova"]["r2_batch_marginal"] > 10.0 * res_b["variance_permanova"]["r2_condition_marginal"]
    assert res_b["variance_permanova"]["permanova_batch_given_condition_p"] <= 0.01
    assert res_b["variance_permanova"]["permanova_condition_given_batch_p"] > 0.05
    assert res_b["silhouette"]["silhouette_batch_euclidean"] > res_b["silhouette"]["silhouette_condition_euclidean"]
    assert res_b["centroid_displacement"]["centroid_displacement_snr"] < 0.25

    # Exact orthogonality identity check: for balanced orthogonal design, R2_cond + R2_batch == R2_joint
    vp_a = res_a["variance_permanova"]
    assert abs((vp_a["r2_condition_marginal"] + vp_a["r2_batch_marginal"]) - vp_a["r2_joint_additive"]) < 1e-10
    assert abs(vp_a["r2_condition_marginal"] - vp_a["semipartial_r2_condition_given_batch"]) < 1e-10

    return {
        "status": "PASSED",
        "regime_a_stim_dominated": {
            "r2_cond": round(vp_a["r2_condition_marginal"], 4),
            "r2_batch": round(vp_a["r2_batch_marginal"], 4),
            "partial_r2_cond": round(vp_a["partial_r2_condition_given_batch"], 4),
            "perm_p_cond_given_batch": vp_a["permanova_condition_given_batch_p"],
            "sil_cond": round(res_a["silhouette"]["silhouette_condition_euclidean"], 4),
            "sil_batch": round(res_a["silhouette"]["silhouette_batch_euclidean"], 4),
            "centroid_snr": round(res_a["centroid_displacement"]["centroid_displacement_snr"], 4),
        },
        "regime_b_donor_dominated": {
            "r2_cond": round(res_b["variance_permanova"]["r2_condition_marginal"], 4),
            "r2_batch": round(res_b["variance_permanova"]["r2_batch_marginal"], 4),
            "partial_r2_batch": round(res_b["variance_permanova"]["partial_r2_batch_given_condition"], 4),
            "perm_p_cond_given_batch": res_b["variance_permanova"]["permanova_condition_given_batch_p"],
            "perm_p_batch_given_cond": res_b["variance_permanova"]["permanova_batch_given_condition_p"],
            "sil_cond": round(res_b["silhouette"]["silhouette_condition_euclidean"], 4),
            "sil_batch": round(res_b["silhouette"]["silhouette_batch_euclidean"], 4),
            "centroid_snr": round(res_b["centroid_displacement"]["centroid_displacement_snr"], 4),
        },
    }


if __name__ == "__main__":
    summary = run_synthetic_unit_tests()
    print(json.dumps(summary, indent=2))

"""Phase 1 Preparation Step 2: Real JASPAR PWMs & Vectorized Differential-Gradient Motif Enrichment.

Downloads real vertebrate CORE PWMs from the JASPAR REST API for:
  - IFN-beta pathway TFs: STAT1 (GAS), STAT1::STAT2 (ISRE), IRF1, IRF7, IRF9, IRF3, STAT2
  - Negative-control myeloid/housekeeping TFs: SPI1 (PU.1), CEBPA, CTCF, SP1

Provides:
  - Fast vectorized NumPy two-strand log-odds PWM scanning (with pseudocount & GC background)
  - Differential-gradient motif enrichment tests on both raw (g_stim - g_ctrl) and
    L2-normalized (g_stim/||g_stim|| - g_ctrl/||g_ctrl||) gradient tracks:
      * Mann-Whitney U test (greater & two-sided)
      * AUROC (hit-vs-background gradient ranking & peak-vs-background PWM ranking)
      * Circular-shift permutation p-value (preserving spatial autocorrelation)
      * IFN-beta TF group vs. negative-control TF group comparison
  - Self-contained synthetic unit test verifying accurate recovery of planted ISRE motifs.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats


def _analytic_auroc(pos_vals: np.ndarray, neg_vals: np.ndarray) -> float:
    """Exact training-free rank-sum AUROC = U / (n_pos * n_neg) via Mann-Whitney U."""
    n_pos = len(pos_vals)
    n_neg = len(neg_vals)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos_vals, neg_vals, alternative="greater").statistic
    return float(u / (float(n_pos) * float(n_neg)))

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
JASPAR_DIR = ROOT / "data" / "ag2_phase1_assets" / "jaspar_pwms"
JASPAR_API_BASE = "https://jaspar.elixir.no/api/v1/matrix"

# Verified JASPAR CORE vertebrate (latest) matrix catalog
JASPAR_PANEL: list[dict[str, str]] = [
    # IFN-beta / JAK-STAT / IRF pathway TFs
    {"tf_label": "STAT1", "matrix_id": "MA0137.4", "group": "ifn_beta", "element": "GAS"},
    {"tf_label": "STAT1::STAT2", "matrix_id": "MA0517.2", "group": "ifn_beta", "element": "ISRE"},
    {"tf_label": "IRF1", "matrix_id": "MA0050.4", "group": "ifn_beta", "element": "ISRE_IRF"},
    {"tf_label": "IRF7", "matrix_id": "MA0772.2", "group": "ifn_beta", "element": "ISRE_IRF"},
    {"tf_label": "IRF9", "matrix_id": "MA0653.1", "group": "ifn_beta", "element": "ISRE_IRF"},
    {"tf_label": "IRF3", "matrix_id": "MA1418.2", "group": "ifn_beta", "element": "ISRE_IRF"},
    {"tf_label": "STAT2", "matrix_id": "MA1623.2", "group": "ifn_beta", "element": "ISRE_STAT2"},
    # Negative-control myeloid lineage / constitutive / architectural TFs
    {"tf_label": "SPI1", "matrix_id": "MA0080.7", "group": "negative_control", "element": "PU1_ETS"},
    {"tf_label": "CEBPA", "matrix_id": "MA0102.5", "group": "negative_control", "element": "CEBP"},
    {"tf_label": "CTCF", "matrix_id": "MA0139.2", "group": "negative_control", "element": "CTCF"},
    {"tf_label": "SP1", "matrix_id": "MA0079.5", "group": "negative_control", "element": "GC_BOX"},
]

BASES = ("A", "C", "G", "T")
# Lookup table mapping ASCII byte -> 0(A), 1(C), 2(G), 3(T), 4(other/N)
_ASCII_LUT = np.full(256, 4, dtype=np.uint8)
_ASCII_LUT[ord("A")] = 0
_ASCII_LUT[ord("a")] = 0
_ASCII_LUT[ord("C")] = 1
_ASCII_LUT[ord("c")] = 1
_ASCII_LUT[ord("G")] = 2
_ASCII_LUT[ord("g")] = 2
_ASCII_LUT[ord("T")] = 3
_ASCII_LUT[ord("t")] = 3


@dataclass
class MotifPWM:
    """Log-odds Position Weight Matrix derived from a JASPAR Position Frequency Matrix."""

    matrix_id: str
    tf_label: str
    jaspar_name: str
    group: str
    element: str
    pfm: np.ndarray  # shape (4, W), float64 counts in A, C, G, T order
    pwm_fwd: np.ndarray  # shape (5, W), float32 log2-odds (row 4 = 0.0 for N)
    pwm_rev: np.ndarray  # shape (5, W), float32 reverse-complement log2-odds
    width: int
    min_score: float
    max_score: float
    total_ic_bits: float
    consensus: str
    gc_background: float
    pseudocount: float

    @classmethod
    def from_jaspar_json(
        cls,
        raw: dict[str, Any],
        tf_label: str | None = None,
        group: str = "unknown",
        element: str = "",
        gc_background: float = 0.42,
        pseudocount: float = 0.8,
    ) -> "MotifPWM":
        pfm_dict = raw["pfm"]
        pfm = np.vstack([np.asarray(pfm_dict[b], dtype=np.float64) for b in BASES])  # (4, W)
        width = int(pfm.shape[1])

        at_bg = (1.0 - gc_background) / 2.0
        gc_bg = gc_background / 2.0
        bg = np.array([at_bg, gc_bg, gc_bg, at_bg], dtype=np.float64)[:, None]  # (4, 1)

        col_sums = pfm.sum(axis=0, keepdims=True)
        # Scale-invariant Dirichlet smoothing: at least `pseudocount` counts AND >= 1% of col_sum
        # so high-depth ChIP-seq PFMs (N ~ 50,000) do not suffer extreme -15 bit zero-count penalties.
        eff_pc = np.maximum(pseudocount, 0.01 * col_sums)
        probs = (pfm + eff_pc * bg) / (col_sums + eff_pc)
        log_odds = np.log2(probs / bg)  # (4, W)

        # Information content per position (bits)
        ic_pos = 2.0 + np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0)), axis=0)
        total_ic = float(np.sum(ic_pos))

        # Consensus string (argmax base per column)
        consensus = "".join(BASES[int(i)] for i in np.argmax(probs, axis=0))

        min_score = float(np.sum(log_odds.min(axis=0)))
        max_score = float(np.sum(log_odds.max(axis=0)))

        # Pad row 4 with 0.0 for N/ambiguous bases
        pwm_fwd = np.zeros((5, width), dtype=np.float32)
        pwm_fwd[:4, :] = log_odds.astype(np.float32)

        # Reverse complement: reverse ACGT -> TGCA (rows 0..3 reversed) and reverse columns
        pwm_rev = np.zeros((5, width), dtype=np.float32)
        pwm_rev[:4, :] = log_odds[::-1, ::-1].astype(np.float32)

        return cls(
            matrix_id=str(raw["matrix_id"]),
            tf_label=tf_label or str(raw.get("name", raw["matrix_id"])),
            jaspar_name=str(raw.get("name", "")),
            group=group,
            element=element,
            pfm=pfm,
            pwm_fwd=pwm_fwd,
            pwm_rev=pwm_rev,
            width=width,
            min_score=min_score,
            max_score=max_score,
            total_ic_bits=total_ic,
            consensus=consensus,
            gc_background=gc_background,
            pseudocount=pseudocount,
        )


def fetch_jaspar_pwms(
    out_dir: Path = JASPAR_DIR,
    panel: list[dict[str, str]] = JASPAR_PANEL,
    force: bool = False,
    gc_background: float = 0.42,
    pseudocount: float = 0.8,
) -> list[MotifPWM]:
    """Download raw JASPAR CORE JSONs (cached on disk) and return MotifPWM objects."""
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"Accept": "application/json", "User-Agent": "ag2-cellgemma-phase1/0.1"})

    motifs: list[MotifPWM] = []
    manifest_records: list[dict[str, Any]] = []

    for entry in panel:
        mid = entry["matrix_id"]
        json_path = out_dir / f"{mid}.json"
        if json_path.exists() and not force:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        else:
            url = f"{JASPAR_API_BASE}/{mid}/?format=json"
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    resp = session.get(url, timeout=30)
                    resp.raise_for_status()
                    raw = resp.json()
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(f"Failed to fetch JASPAR matrix {mid}: {last_err}")
            json_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            time.sleep(0.15)

        motif = MotifPWM.from_jaspar_json(
            raw=raw,
            tf_label=entry["tf_label"],
            group=entry["group"],
            element=entry["element"],
            gc_background=gc_background,
            pseudocount=pseudocount,
        )
        motifs.append(motif)
        manifest_records.append(
            {
                "tf_label": motif.tf_label,
                "matrix_id": motif.matrix_id,
                "jaspar_name": motif.jaspar_name,
                "group": motif.group,
                "element": motif.element,
                "width": motif.width,
                "total_ic_bits": round(motif.total_ic_bits, 3),
                "min_score": round(motif.min_score, 3),
                "max_score": round(motif.max_score, 3),
                "consensus": motif.consensus,
                "collection": raw.get("collection"),
                "tax_group": raw.get("tax_group"),
                "species": [s.get("name") for s in (raw.get("species") or [])],
                "family": raw.get("family"),
                "class": raw.get("class"),
                "json_file": json_path.name,
            }
        )

    manifest_path = out_dir / "jaspar_pwm_manifest.json"
    manifest_path.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")
    return motifs


def load_cached_jaspar_pwms(
    pwm_dir: Path = JASPAR_DIR,
    panel: list[dict[str, str]] = JASPAR_PANEL,
    gc_background: float = 0.42,
    pseudocount: float = 0.8,
) -> list[MotifPWM]:
    """Load previously fetched JASPAR JSONs from disk without network access."""
    motifs: list[MotifPWM] = []
    for entry in panel:
        json_path = pwm_dir / f"{entry['matrix_id']}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Missing cached JASPAR JSON: {json_path}")
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        motifs.append(
            MotifPWM.from_jaspar_json(
                raw=raw,
                tf_label=entry["tf_label"],
                group=entry["group"],
                element=entry["element"],
                gc_background=gc_background,
                pseudocount=pseudocount,
            )
        )
    return motifs


def encode_sequence(seq: str | bytes | np.ndarray) -> np.ndarray:
    """Encode DNA string, bytes, or (L, 4) ACGT one-hot array into uint8 codes 0..4."""
    if isinstance(seq, np.ndarray):
        if seq.ndim == 1 and seq.dtype == np.uint8:
            return seq
        if seq.ndim == 2 and seq.shape[1] == 4:
            row_sums = seq.sum(axis=1)
            idx = np.argmax(seq, axis=1).astype(np.uint8)
            idx[row_sums <= 0] = 4
            return idx
        raise ValueError(f"Unsupported sequence ndarray shape/dtype: {seq.shape}, {seq.dtype}")
    raw_bytes = seq.encode("ascii") if isinstance(seq, str) else seq
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    return _ASCII_LUT[buf]


def reverse_complement(seq: str) -> str:
    """Return reverse complement of an ASCII DNA string."""
    trans = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(trans)[::-1]


def scan_pwm_vectorized(
    seq: str | bytes | np.ndarray,
    motif: MotifPWM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized two-strand PWM scan over DNA sequence of length L.

    Returns:
      best_score: float32 array of shape (L - W + 1,), max(fwd, rev) log2-odds score
      best_strand: int8 array of shape (L - W + 1,), +1 for forward, -1 for reverse
      fwd_score: float32 array of shape (L - W + 1,)
      rev_score: float32 array of shape (L - W + 1,)
    """
    codes = encode_sequence(seq)
    L = len(codes)
    W = motif.width
    if L < W:
        empty_f = np.empty(0, dtype=np.float32)
        empty_s = np.empty(0, dtype=np.int8)
        return empty_f, empty_s, empty_f, empty_f

    n_win = L - W + 1
    fwd = np.zeros(n_win, dtype=np.float32)
    rev = np.zeros(n_win, dtype=np.float32)
    pf = motif.pwm_fwd
    pr = motif.pwm_rev

    # W is typically 8..20; W vectorized 1D adds allocate O(L) memory and run in <1 ms for 131 kb.
    for j in range(W):
        sl = codes[j : j + n_win]
        fwd += pf[sl, j]
        rev += pr[sl, j]

    is_fwd = fwd >= rev
    best_score = np.where(is_fwd, fwd, rev)
    best_strand = np.where(is_fwd, np.int8(1), np.int8(-1))
    return best_score, best_strand, fwd, rev


def compute_pwm_pvalue_threshold(
    motif: MotifPWM,
    p_threshold: float = 1e-4,
    step: float = 0.05,
) -> float:
    """Exact background score threshold for P_bg(score >= T) <= p_threshold via DP convolution."""
    mat = motif.pwm_fwd[:4, :].astype(np.float64)
    at_bg = (1.0 - motif.gc_background) / 2.0
    gc_bg = motif.gc_background / 2.0
    bg = np.array([at_bg, gc_bg, gc_bg, at_bg], dtype=np.float64)

    # Discretize each column into integer bins of width `step`
    q = np.round(mat / step).astype(np.int64)
    col_mins = q.min(axis=0)
    col_maxs = q.max(axis=0)
    shift = q - col_mins[None, :]
    total_min = int(col_mins.sum())

    pmf = np.array([1.0], dtype=np.float64)
    for j in range(motif.width):
        span = int(col_maxs[j] - col_mins[j]) + 1
        col_pmf = np.zeros(span, dtype=np.float64)
        for b in range(4):
            col_pmf[int(shift[b, j])] += bg[b]
        pmf = np.convolve(pmf, col_pmf)

    # Right-tail CDF P(S >= k)
    cdf_right = np.cumsum(pmf[::-1])[::-1]
    idx = np.where(cdf_right <= p_threshold)[0]
    if len(idx) == 0:
        return float(motif.max_score)
    best_bin = int(idx[0])
    return float((total_min + best_bin) * step)


def call_motif_hits(
    best_score: np.ndarray,
    best_strand: np.ndarray,
    motif: MotifPWM,
    p_threshold: float | None = 1e-4,
    rel_score_threshold: float | None = None,
    min_log_odds: float | None = None,
    min_separation: int | None = None,
) -> pd.DataFrame:
    """Call non-overlapping (greedy peak-suppressed) motif hits above calibrated threshold."""
    thresholds: list[float] = []
    if p_threshold is not None:
        thresholds.append(compute_pwm_pvalue_threshold(motif, p_threshold=p_threshold))
    if rel_score_threshold is not None:
        thresholds.append(motif.min_score + rel_score_threshold * (motif.max_score - motif.min_score))
    if min_log_odds is not None:
        thresholds.append(float(min_log_odds))
    if not thresholds:
        thresholds.append(compute_pwm_pvalue_threshold(motif, p_threshold=1e-4))
    eff_thresh = max(thresholds)
    cand_idx = np.where(best_score >= eff_thresh)[0]
    if len(cand_idx) == 0:
        return pd.DataFrame(columns=["start", "end", "center", "score", "rel_score", "strand"])

    sep = motif.width if min_separation is None else int(min_separation)
    # Greedy non-maximum suppression by descending score
    order = cand_idx[np.argsort(best_score[cand_idx])[::-1]]
    kept: list[int] = []
    occupied = np.zeros(len(best_score), dtype=bool)
    for pos in order:
        p = int(pos)
        if occupied[p]:
            continue
        kept.append(p)
        lo = max(0, p - sep + 1)
        hi = min(len(best_score), p + sep)
        occupied[lo:hi] = True

    kept.sort()
    starts = np.asarray(kept, dtype=np.int64)
    scores = best_score[starts].astype(np.float64)
    denom = max(motif.max_score - motif.min_score, 1e-9)
    rel_scores = (scores - motif.min_score) / denom
    strands = best_strand[starts].astype(np.int8)

    return pd.DataFrame(
        {
            "start": starts,
            "end": starts + motif.width,
            "center": starts + motif.width // 2,
            "score": scores,
            "rel_score": rel_scores,
            "strand": strands,
        }
    )


def collapse_gradient_track(grad: np.ndarray, mode: str = "l2") -> np.ndarray:
    """Convert (L,) or (L, 4) nucleotide gradient array into a 1D per-bp attribution track (L,)."""
    arr = np.asarray(grad, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 4:
        if mode == "l2":
            return np.linalg.norm(arr, axis=1)
        if mode == "abs_sum":
            return np.sum(np.abs(arr), axis=1)
        if mode == "sum":
            return np.sum(arr, axis=1)
        raise ValueError(f"Unknown collapse mode: {mode}")
    raise ValueError(f"Expected 1D (L,) or 2D (L, 4) gradient array, got shape {arr.shape}")


def compute_differential_gradients(
    g_ctrl: np.ndarray,
    g_stim: np.ndarray,
    collapse_mode: str = "l2",
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw (g_stim - g_ctrl) and L2-normalized (g_stim/||g_stim|| - g_ctrl/||g_ctrl||) tracks."""
    c = collapse_gradient_track(g_ctrl, mode=collapse_mode)
    s = collapse_gradient_track(g_stim, mode=collapse_mode)
    if c.shape != s.shape:
        raise ValueError(f"Gradient shape mismatch: ctrl={c.shape}, stim={s.shape}")
    diff_raw = s - c
    norm_c = max(float(np.linalg.norm(c)), eps)
    norm_s = max(float(np.linalg.norm(s)), eps)
    diff_norm = (s / norm_s) - (c / norm_c)
    return diff_raw, diff_norm


def window_mean_track(signal_1d: np.ndarray, width: int) -> np.ndarray:
    """Exact sliding-window mean of a 1D track of length L -> length L - width + 1."""
    if len(signal_1d) < width:
        return np.empty(0, dtype=np.float64)
    cs = np.empty(len(signal_1d) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(signal_1d, out=cs[1:])
    return (cs[width:] - cs[:-width]) / float(width)


def evaluate_motif_enrichment_on_signal(
    seq: str | bytes | np.ndarray,
    diff_signal: np.ndarray,
    motif: MotifPWM,
    p_threshold: float | None = 1e-4,
    rel_score_threshold: float | None = None,
    min_log_odds: float | None = None,
    n_permutations: int = 1000,
    peak_top_quantile: float = 0.99,
    seed: int = 42,
) -> dict[str, Any]:
    """Test whether positive differential-gradient peaks are enriched at motif occurrences.

    Computes:
      1. Hit-vs-background Mann-Whitney U (one-sided greater & two-sided) on window-averaged
         differential gradient over motif hits vs. strided non-hit background windows.
      2. AUROC (motif-hit vs. background classified by differential gradient) AND
         peak-AUROC (top differential-gradient windows vs. background classified by PWM score).
      3. Circular-shift permutation p-value (preserving spatial autocorrelation of both track and hits).
      4. Mean/median differential gradient on hits vs. background and top-quantile fold enrichment.
    """
    sig = np.asarray(diff_signal, dtype=np.float64)
    best_score, best_strand, _, _ = scan_pwm_vectorized(seq, motif)
    n_win = len(best_score)
    if len(sig) != n_win + motif.width - 1:
        raise ValueError(
            f"Signal length {len(sig)} does not match sequence length {n_win + motif.width - 1}"
        )

    win_sig = window_mean_track(sig, motif.width)
    hits_df = call_motif_hits(
        best_score,
        best_strand,
        motif,
        p_threshold=p_threshold,
        rel_score_threshold=rel_score_threshold,
        min_log_odds=min_log_odds,
    )
    hit_starts = hits_df["start"].to_numpy(dtype=np.int64)
    n_hits = int(len(hit_starts))

    # Build non-overlapping background windows (strided by motif.width) excluding +/- width around hits
    near_hit = np.zeros(n_win, dtype=bool)
    for p in hit_starts:
        lo = max(0, int(p) - motif.width)
        hi = min(n_win, int(p) + motif.width + 1)
        near_hit[lo:hi] = True
    bg_idx = np.arange(0, n_win, motif.width, dtype=np.int64)
    bg_idx = bg_idx[~near_hit[bg_idx]]

    base_out: dict[str, Any] = {
        "tf_label": motif.tf_label,
        "matrix_id": motif.matrix_id,
        "group": motif.group,
        "element": motif.element,
        "width": motif.width,
        "n_hits": n_hits,
        "n_bg_windows": int(len(bg_idx)),
    }

    if n_hits == 0 or len(bg_idx) == 0:
        base_out.update(
            {
                "hit_mean": float("nan"),
                "bg_mean": float("nan"),
                "mean_diff": float("nan"),
                "hit_median": float("nan"),
                "bg_median": float("nan"),
                "mwu_stat": float("nan"),
                "mwu_p_greater": float("nan"),
                "mwu_p_twosided": float("nan"),
                "auroc_grad_on_hits": float("nan"),
                "auroc_pwm_on_peaks": float("nan"),
                "perm_p_circular": float("nan"),
                "perm_z_score": float("nan"),
                "peak_fold_enrichment": float("nan"),
            }
        )
        return base_out

    hit_vals = win_sig[hit_starts]
    bg_vals = win_sig[bg_idx]

    mwu_greater = stats.mannwhitneyu(hit_vals, bg_vals, alternative="greater")
    mwu_two = stats.mannwhitneyu(hit_vals, bg_vals, alternative="two-sided")

    # AUROC 1: training-free analytic rank-sum AUROC = U / (n_hits * n_bg)
    auroc_grad = float(mwu_greater.statistic / (float(n_hits) * float(len(bg_vals))))

    # AUROC 2: does PWM score discriminate positive differential-gradient peaks from background?
    # Strided non-overlapping windows across sequence so peaks/non-peaks are independent bins
    n_bins = len(sig) // motif.width
    bin_grad = sig[: n_bins * motif.width].reshape(n_bins, motif.width).mean(axis=1)
    # Max PWM score whose center falls in each bin
    bin_pwm = np.full(n_bins, -np.inf, dtype=np.float64)
    centers = np.arange(n_win) + motif.width // 2
    bin_ids = centers // motif.width
    valid_c = bin_ids < n_bins
    np.maximum.at(bin_pwm, bin_ids[valid_c], best_score[valid_c])
    valid_bins = np.isfinite(bin_pwm)
    if valid_bins.sum() >= 10:
        bg_b = bin_grad[valid_bins]
        bp_b = bin_pwm[valid_bins]
        q_thresh = float(np.quantile(bg_b, peak_top_quantile))
        is_peak = (bg_b >= q_thresh) & (bg_b > 0.0)
        if 0 < is_peak.sum() < len(is_peak):
            auroc_pwm_peaks = _analytic_auroc(bp_b[is_peak], bp_b[~is_peak])
        else:
            auroc_pwm_peaks = float("nan")
    else:
        auroc_pwm_peaks = float("nan")

    # Circular-shift permutation test on hit mean (exact autocorrelation-preserving null)
    rng = np.random.default_rng(seed)
    obs_mean = float(hit_vals.mean())
    shifts = rng.integers(motif.width, max(motif.width + 1, n_win - motif.width), size=n_permutations)
    # Vectorized lookup: (n_permutations, n_hits) modulo n_win
    shifted_pos = (hit_starts[None, :] + shifts[:, None]) % n_win
    perm_means = win_sig[shifted_pos].mean(axis=1)
    perm_p = float((1 + np.sum(perm_means >= obs_mean - 1e-12)) / (n_permutations + 1))
    perm_sd = float(perm_means.std(ddof=1)) if n_permutations > 1 else 0.0
    perm_z = float((obs_mean - float(perm_means.mean())) / perm_sd) if perm_sd > 0 else float("nan")

    # Top-quantile peak fold enrichment of motif hits
    q_win = float(np.quantile(win_sig, peak_top_quantile))
    obs_peak_frac = float(np.mean(hit_vals >= q_win))
    bg_peak_frac = float(np.mean(bg_vals >= q_win))
    fold_enrich = float(obs_peak_frac / max(bg_peak_frac, 1.0 / max(len(bg_vals), 1)))

    base_out.update(
        {
            "hit_mean": obs_mean,
            "bg_mean": float(bg_vals.mean()),
            "mean_diff": float(obs_mean - float(bg_vals.mean())),
            "hit_median": float(np.median(hit_vals)),
            "bg_median": float(np.median(bg_vals)),
            "mwu_stat": float(mwu_greater.statistic),
            "mwu_p_greater": float(mwu_greater.pvalue),
            "mwu_p_twosided": float(mwu_two.pvalue),
            "auroc_grad_on_hits": auroc_grad,
            "auroc_pwm_on_peaks": auroc_pwm_peaks,
            "perm_p_circular": perm_p,
            "perm_z_score": perm_z,
            "peak_fold_enrichment": fold_enrich,
        }
    )
    return base_out


def evaluate_all_motifs_differential(
    seq: str | bytes | np.ndarray,
    g_ctrl: np.ndarray,
    g_stim: np.ndarray,
    motifs: list[MotifPWM],
    collapse_mode: str = "l2",
    p_threshold: float | None = 1e-4,
    rel_score_threshold: float | None = None,
    min_log_odds: float | None = None,
    n_permutations: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run motif enrichment across all PWMs on both raw and L2-normalized differential gradients."""
    diff_raw, diff_norm = compute_differential_gradients(g_ctrl, g_stim, collapse_mode=collapse_mode)

    rows: list[dict[str, Any]] = []
    for mode_name, track in [("raw_diff", diff_raw), ("norm_diff", diff_norm)]:
        for i, motif in enumerate(motifs):
            res = evaluate_motif_enrichment_on_signal(
                seq=seq,
                diff_signal=track,
                motif=motif,
                p_threshold=p_threshold,
                rel_score_threshold=rel_score_threshold,
                min_log_odds=min_log_odds,
                n_permutations=n_permutations,
                seed=seed + i,
            )
            res["diff_mode"] = mode_name
            rows.append(res)

    df = pd.DataFrame(rows)

    # Compare IFN-beta group vs negative-control group AUROC for each diff mode
    group_comparison: dict[str, Any] = {}
    for mode_name, sub in df.groupby("diff_mode"):
        ifn_auc = sub[sub["group"] == "ifn_beta"]["auroc_grad_on_hits"].dropna().to_numpy()
        neg_auc = sub[sub["group"] == "negative_control"]["auroc_grad_on_hits"].dropna().to_numpy()
        if len(ifn_auc) > 0 and len(neg_auc) > 0:
            u_res = stats.mannwhitneyu(ifn_auc, neg_auc, alternative="greater")
            group_comparison[mode_name] = {
                "ifn_mean_auroc": float(ifn_auc.mean()),
                "ifn_max_auroc": float(ifn_auc.max()),
                "neg_mean_auroc": float(neg_auc.mean()),
                "neg_max_auroc": float(neg_auc.max()),
                "delta_mean_auroc": float(ifn_auc.mean() - neg_auc.mean()),
                "group_mwu_p_greater": float(u_res.pvalue),
            }
    return df, group_comparison


def evaluate_panel_motif_enrichment(
    gene_records: list[dict[str, Any]],
    motifs: list[MotifPWM],
    collapse_mode: str = "l2",
    p_threshold: float | None = 1e-4,
    rel_score_threshold: float | None = None,
    min_log_odds: float | None = None,
    n_permutations: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Pooled motif enrichment across multiple genes (each record has gene_id, seq, g_ctrl, g_stim)."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    # Precompute diff tracks once per gene
    tracks: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for rec in gene_records:
        codes = encode_sequence(rec["seq"])
        diff_raw, diff_norm = compute_differential_gradients(
            rec["g_ctrl"], rec["g_stim"], collapse_mode=collapse_mode
        )
        tracks.append((str(rec["gene_id"]), codes, diff_raw, diff_norm))

    for motif in motifs:
        # Scan all genes once for this motif
        gene_hits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for _, codes, diff_raw, diff_norm in tracks:
            best_score, best_strand, _, _ = scan_pwm_vectorized(codes, motif)
            hits_df = call_motif_hits(
                best_score,
                best_strand,
                motif,
                p_threshold=p_threshold,
                rel_score_threshold=rel_score_threshold,
                min_log_odds=min_log_odds,
            )
            hit_starts = hits_df["start"].to_numpy(dtype=np.int64)
            n_win = len(best_score)
            near_hit = np.zeros(n_win, dtype=bool)
            for p in hit_starts:
                near_hit[max(0, int(p) - motif.width) : min(n_win, int(p) + motif.width + 1)] = True
            bg_idx = np.arange(0, n_win, motif.width, dtype=np.int64)
            bg_idx = bg_idx[~near_hit[bg_idx]]
            gene_hits.append(
                (
                    hit_starts,
                    bg_idx,
                    window_mean_track(diff_raw, motif.width),
                    window_mean_track(diff_norm, motif.width),
                )
            )

        for mode_name, track_idx in [("raw_diff", 2), ("norm_diff", 3)]:
            all_hit_vals = np.concatenate(
                [gh[track_idx][gh[0]] for gh in gene_hits if len(gh[0]) > 0]
            ) if any(len(gh[0]) > 0 for gh in gene_hits) else np.empty(0)
            all_bg_vals = np.concatenate(
                [gh[track_idx][gh[1]] for gh in gene_hits if len(gh[1]) > 0]
            ) if any(len(gh[1]) > 0 for gh in gene_hits) else np.empty(0)

            n_hits = int(len(all_hit_vals))
            if n_hits == 0 or len(all_bg_vals) == 0:
                rows.append(
                    {
                        "diff_mode": mode_name,
                        "tf_label": motif.tf_label,
                        "matrix_id": motif.matrix_id,
                        "group": motif.group,
                        "element": motif.element,
                        "n_genes": len(tracks),
                        "n_hits": n_hits,
                        "n_bg_windows": int(len(all_bg_vals)),
                        "hit_mean": float("nan"),
                        "bg_mean": float("nan"),
                        "mwu_p_greater": float("nan"),
                        "auroc_grad_on_hits": float("nan"),
                        "perm_p_circular": float("nan"),
                    }
                )
                continue

            mwu = stats.mannwhitneyu(all_hit_vals, all_bg_vals, alternative="greater")
            auroc = float(mwu.statistic / (float(n_hits) * float(len(all_bg_vals))))

            # Per-gene circular shift permutation summed across genes
            obs_sum = float(all_hit_vals.sum())
            perm_sums = np.zeros(n_permutations, dtype=np.float64)
            for gh in gene_hits:
                hs = gh[0]
                if len(hs) == 0:
                    continue
                ws = gh[track_idx]
                nw = len(ws)
                sh = rng.integers(motif.width, max(motif.width + 1, nw - motif.width), size=n_permutations)
                perm_sums += ws[(hs[None, :] + sh[:, None]) % nw].sum(axis=1)
            perm_p = float((1 + np.sum(perm_sums >= obs_sum - 1e-12)) / (n_permutations + 1))

            rows.append(
                {
                    "diff_mode": mode_name,
                    "tf_label": motif.tf_label,
                    "matrix_id": motif.matrix_id,
                    "group": motif.group,
                    "element": motif.element,
                    "n_genes": len(tracks),
                    "n_hits": n_hits,
                    "n_bg_windows": int(len(all_bg_vals)),
                    "hit_mean": float(all_hit_vals.mean()),
                    "bg_mean": float(all_bg_vals.mean()),
                    "mwu_p_greater": float(mwu.pvalue),
                    "auroc_grad_on_hits": auroc,
                    "perm_p_circular": perm_p,
                }
            )

    return pd.DataFrame(rows)


def run_synthetic_unit_test(motifs: list[MotifPWM]) -> dict[str, Any]:
    """Plant real JASPAR ISRE (STAT1::STAT2) & negative-control motifs into random DNA and verify recovery."""
    rng = np.random.default_rng(2026)
    seq_len = 20_000
    at_p = (1.0 - 0.42) / 2.0
    gc_p = 0.42 / 2.0
    seq_chars = list(rng.choice(list(BASES), size=seq_len, p=[at_p, gc_p, gc_p, at_p]))

    by_label = {m.tf_label: m for m in motifs}
    isre = by_label["STAT1::STAT2"]
    spi1 = by_label["SPI1"]
    ctcf = by_label["CTCF"]

    # Plant 16 ISRE instances (8 forward, 8 reverse-complement) at known spaced coordinates
    isre_positions = np.linspace(500, seq_len - 800, 16, dtype=int)
    isre_strands = np.array([1 if i % 2 == 0 else -1 for i in range(16)], dtype=np.int8)
    for pos, strand in zip(isre_positions, isre_strands):
        site = isre.consensus if strand == 1 else reverse_complement(isre.consensus)
        seq_chars[pos : pos + isre.width] = list(site)

    # Plant 12 SPI1 and 10 CTCF constitutive instances away from ISRE sites
    spi1_positions = np.linspace(900, seq_len - 1100, 12, dtype=int)
    for pos in spi1_positions:
        seq_chars[pos : pos + spi1.width] = list(spi1.consensus)
    ctcf_positions = np.linspace(1200, seq_len - 600, 10, dtype=int)
    for pos in ctcf_positions:
        seq_chars[pos : pos + ctcf.width] = list(ctcf.consensus)

    seq = "".join(seq_chars)

    # Verify exact coordinate & strand recovery of planted ISRE sites
    scores_isre, strands_isre, _, _ = scan_pwm_vectorized(seq, isre)
    hits_isre = call_motif_hits(scores_isre, strands_isre, isre, p_threshold=1e-4)
    recovered_map = dict(zip(hits_isre["start"].tolist(), hits_isre["strand"].tolist()))
    n_exact_pos = sum(1 for p in isre_positions if int(p) in recovered_map)
    n_exact_strand = sum(
        1 for p, s in zip(isre_positions, isre_strands) if recovered_map.get(int(p)) == int(s)
    )
    assert n_exact_pos == len(isre_positions), f"Expected all {len(isre_positions)} ISRE positions, got {n_exact_pos}"
    assert n_exact_strand == len(isre_positions), f"Expected exact strand match on all {len(isre_positions)} ISREs"

    # Simulate ctrl and stim gradients:
    # - Baseline positive gradient at constitutive SPI1 & CTCF motifs in BOTH ctrl and stim
    # - Strong positive IFN-induced gradient ONLY at ISRE motifs in stim
    # - Also give stim a 1.3x global scale factor so L2-normalized diff is genuinely exercised!
    g_ctrl = np.abs(rng.normal(0.0, 0.25, size=seq_len))
    for pos in spi1_positions:
        g_ctrl[pos : pos + spi1.width] += 2.0
    for pos in ctcf_positions:
        g_ctrl[pos : pos + ctcf.width] += 2.0

    g_stim = 1.3 * g_ctrl + np.abs(rng.normal(0.0, 0.15, size=seq_len))
    for pos in isre_positions:
        g_stim[pos : pos + isre.width] += 5.0

    df, grp_cmp = evaluate_all_motifs_differential(
        seq=seq,
        g_ctrl=g_ctrl,
        g_stim=g_stim,
        motifs=motifs,
        p_threshold=1e-4,
        n_permutations=500,
        seed=99,
    )

    # Also verify stringent p=1e-5 threshold recovers planted ISRE with near-perfect AUROC (>0.98)
    df_strict, _ = evaluate_all_motifs_differential(
        seq=seq,
        g_ctrl=g_ctrl,
        g_stim=g_stim,
        motifs=[isre, spi1, ctcf],
        p_threshold=1e-5,
        n_permutations=500,
        seed=101,
    )

    for mode in ("raw_diff", "norm_diff"):
        sub = df[df["diff_mode"] == mode].set_index("tf_label")
        isre_row = sub.loc["STAT1::STAT2"]
        assert isre_row["auroc_grad_on_hits"] > 0.75, f"{mode}: ISRE AUROC too low: {isre_row['auroc_grad_on_hits']}"
        assert isre_row["auroc_pwm_on_peaks"] > 0.98, f"{mode}: ISRE peak-AUROC too low: {isre_row['auroc_pwm_on_peaks']}"
        assert isre_row["mwu_p_greater"] < 1e-5, f"{mode}: ISRE MWU p too high: {isre_row['mwu_p_greater']}"
        assert isre_row["perm_p_circular"] <= 0.005, f"{mode}: ISRE perm p too high: {isre_row['perm_p_circular']}"

        sub_strict = df_strict[df_strict["diff_mode"] == mode].set_index("tf_label")
        assert sub_strict.loc["STAT1::STAT2", "auroc_grad_on_hits"] > 0.98, (
            f"{mode} strict: ISRE AUROC too low: {sub_strict.loc['STAT1::STAT2', 'auroc_grad_on_hits']}"
        )

        # On norm_diff, constitutive negative controls (SPI1, CTCF, CEBPA, SP1) must NOT show positive enrichment
        if mode == "norm_diff":
            for neg_tf in ("SPI1", "CTCF", "CEBPA", "SP1"):
                if pd.notna(sub.loc[neg_tf, "auroc_grad_on_hits"]):
                    assert sub.loc[neg_tf, "auroc_grad_on_hits"] < 0.70, (
                        f"{mode}: unexpected enrichment on negative control {neg_tf}: "
                        f"{sub.loc[neg_tf, 'auroc_grad_on_hits']}"
                    )
            assert grp_cmp["norm_diff"]["ifn_mean_auroc"] > grp_cmp["norm_diff"]["neg_mean_auroc"] + 0.35
            assert grp_cmp["norm_diff"]["group_mwu_p_greater"] < 0.01

    return {
        "status": "PASSED",
        "n_planted_isre": int(len(isre_positions)),
        "n_exact_pos_recovered": int(n_exact_pos),
        "n_exact_strand_recovered": int(n_exact_strand),
        "raw_diff_isre_p1e4": df[(df["diff_mode"] == "raw_diff") & (df["tf_label"] == "STAT1::STAT2")].iloc[0].to_dict(),
        "norm_diff_isre_p1e4": df[(df["diff_mode"] == "norm_diff") & (df["tf_label"] == "STAT1::STAT2")].iloc[0].to_dict(),
        "norm_diff_isre_p1e5": df_strict[(df_strict["diff_mode"] == "norm_diff") & (df_strict["tf_label"] == "STAT1::STAT2")].iloc[0].to_dict(),
        "norm_diff_controls_p1e4": df[(df["diff_mode"] == "norm_diff") & (df["group"] == "negative_control")][
            ["tf_label", "matrix_id", "n_hits", "auroc_grad_on_hits", "mwu_p_greater", "perm_p_circular"]
        ].to_dict(orient="records"),
        "group_comparison": grp_cmp,
    }


def main() -> None:
    motifs = fetch_jaspar_pwms(out_dir=JASPAR_DIR)
    print(f"Fetched & verified {len(motifs)} JASPAR CORE vertebrate PWMs into {JASPAR_DIR}:")
    for m in motifs:
        print(
            f"  [{m.group:16s}] {m.tf_label:13s} {m.matrix_id:9s} "
            f"W={m.width:2d} IC={m.total_ic_bits:5.2f}b consensus={m.consensus}"
        )

    test_res = run_synthetic_unit_test(motifs)
    print("\n=== Synthetic Planted-ISRE Unit Test ===")
    print(json.dumps(test_res, indent=2, default=str))


if __name__ == "__main__":
    main()

"""0-API-call Reviewer #2 sanity check on cached K562 GATA1 CRISPRi gradients:
Separates Hypothesis #1 (PU.1-GATA1 biological cross-antagonism: negative signed
gradient at SPI1 motifs on erythroid_down vs positive signed gradient on myeloid_up)
from Hypothesis #2 (L2-renormalization spillover after GATA1::TAL1 peak collapse).

Strictly training-free (zero sklearn, zero fitted models).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ag2_conditioning import motif_enrichment as me
from ag2_conditioning.k562_gata1_cross_modality import (
    K562_GATA1_PANEL,
    cache_paths,
    load_cached_k562_pwms,
)
from ag2_conditioning.phase1_analyze import reconstruct_ref_codes_from_grad4

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
OUT_JSON = ROOT / "results" / "ag2_phase1" / "k562_gata1_spi1_sign_check.json"


def fast_auroc(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    u, p = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg))), float(p)


def main() -> None:
    motifs = load_cached_k562_pwms()
    rng = np.random.default_rng(42)

    records = {
        (stratum, m.tf_label): {
            "ntc_signed": [],
            "kd_signed": [],
            "ntc_abs": [],
            "kd_abs": [],
            "raw_signed_diff": [],
            "norm_signed_diff": [],
            "raw_abs_diff": [],
            "norm_abs_diff": [],
            "bg_ntc_signed": [],
            "bg_kd_signed": [],
            "bg_raw_signed_diff": [],
            "bg_norm_signed_diff": [],
            "bg_raw_abs_diff": [],
            "bg_norm_abs_diff": [],
        }
        for stratum in ["erythroid_down", "myeloid_up", "constitutive_ctrl"]
        for m in motifs
    }

    for entry in K562_GATA1_PANEL:
        sym = entry["gene_symbol"]
        stratum = entry["panel_group"]
        p_ntc, _ = cache_paths(sym, "ntc")
        p_kd, _ = cache_paths(sym, "gata1_kd")

        dn = np.load(p_ntc)
        dk = np.load(p_kd)
        g_ntc4 = dn[dn.files[0]].astype(np.float64)
        g_kd4 = dk[dk.files[0]].astype(np.float64)
        g_ntc = g_ntc4.sum(axis=-1)
        g_kd = g_kd4.sum(axis=-1)
        seq_codes = reconstruct_ref_codes_from_grad4(g_ntc4, g_kd4)
        L = len(g_ntc)
        mid = L // 2
        dist_mask = np.ones(L, dtype=bool)
        dist_mask[mid - 2000 : mid + 2000] = False

        g_ntc_u = g_ntc / max(float(np.linalg.norm(g_ntc)), 1e-12)
        g_kd_u = g_kd / max(float(np.linalg.norm(g_kd)), 1e-12)

        raw_s_diff = g_kd - g_ntc
        norm_s_diff = g_kd_u - g_ntc_u
        raw_a_diff = np.abs(g_kd) - np.abs(g_ntc)
        norm_a_diff = np.abs(g_kd_u) - np.abs(g_ntc_u)

        dist_pos = np.where(dist_mask)[0]
        bg_starts = rng.choice(dist_pos[dist_pos < L - 25], size=500, replace=False)

        for m in motifs:
            w = m.width
            # Window-averaged tracks matching motif_enrichment.py
            w_ntc_s = me.window_mean_track(g_ntc, w)
            w_kd_s = me.window_mean_track(g_kd, w)
            w_ntc_a = me.window_mean_track(np.abs(g_ntc), w)
            w_kd_a = me.window_mean_track(np.abs(g_kd), w)
            w_raw_sd = me.window_mean_track(raw_s_diff, w)
            w_norm_sd = me.window_mean_track(norm_s_diff, w)
            w_raw_ad = me.window_mean_track(raw_a_diff, w)
            w_norm_ad = me.window_mean_track(norm_a_diff, w)

            best_score, best_strand, _, _ = me.scan_pwm_vectorized(seq_codes, m)
            hits = me.call_motif_hits(best_score, best_strand, m, p_threshold=1e-4)
            starts = hits["start"].to_numpy(dtype=np.int64) if len(hits) else np.array([], dtype=np.int64)
            centers = starts + w // 2
            keep = (centers < L) & dist_mask[np.minimum(centers, L - 1)]
            starts = starts[keep]

            b = records[(stratum, m.tf_label)]
            if len(starts) > 0:
                b["ntc_signed"].extend(w_ntc_s[starts].tolist())
                b["kd_signed"].extend(w_kd_s[starts].tolist())
                b["ntc_abs"].extend(w_ntc_a[starts].tolist())
                b["kd_abs"].extend(w_kd_a[starts].tolist())
                b["raw_signed_diff"].extend(w_raw_sd[starts].tolist())
                b["norm_signed_diff"].extend(w_norm_sd[starts].tolist())
                b["raw_abs_diff"].extend(w_raw_ad[starts].tolist())
                b["norm_abs_diff"].extend(w_norm_ad[starts].tolist())

            b["bg_ntc_signed"].extend(w_ntc_s[bg_starts].tolist())
            b["bg_kd_signed"].extend(w_kd_s[bg_starts].tolist())
            b["bg_raw_signed_diff"].extend(w_raw_sd[bg_starts].tolist())
            b["bg_norm_signed_diff"].extend(w_norm_sd[bg_starts].tolist())
            b["bg_raw_abs_diff"].extend(w_raw_ad[bg_starts].tolist())
            b["bg_norm_abs_diff"].extend(w_norm_ad[bg_starts].tolist())

    rows = []
    for stratum in ["erythroid_down", "myeloid_up", "constitutive_ctrl"]:
        for tf in ["SPI1", "CEBPA", "GATA1::TAL1", "GATA1", "KLF1", "GATA2", "SP1", "CTCF"]:
            b = records[(stratum, tf)]
            ntc_s = np.asarray(b["ntc_signed"], dtype=np.float64)
            kd_s = np.asarray(b["kd_signed"], dtype=np.float64)
            ntc_a = np.asarray(b["ntc_abs"], dtype=np.float64)
            kd_a = np.asarray(b["kd_abs"], dtype=np.float64)
            raw_sd = np.asarray(b["raw_signed_diff"], dtype=np.float64)
            norm_sd = np.asarray(b["norm_signed_diff"], dtype=np.float64)
            raw_ad = np.asarray(b["raw_abs_diff"], dtype=np.float64)
            norm_ad = np.asarray(b["norm_abs_diff"], dtype=np.float64)

            au_raw_a, p_raw_a = fast_auroc(raw_ad, np.asarray(b["bg_raw_abs_diff"]))
            au_norm_a, p_norm_a = fast_auroc(norm_ad, np.asarray(b["bg_norm_abs_diff"]))
            au_raw_s, p_raw_s = fast_auroc(raw_sd, np.asarray(b["bg_raw_signed_diff"]))
            au_norm_s, p_norm_s = fast_auroc(norm_sd, np.asarray(b["bg_norm_signed_diff"]))
            au_ntc_s, _ = fast_auroc(ntc_s, np.asarray(b["bg_ntc_signed"]))
            au_kd_s, _ = fast_auroc(kd_s, np.asarray(b["bg_kd_signed"]))

            _, w_p_signed = wilcoxon(raw_sd) if np.any(raw_sd != 0) else (0.0, 1.0)
            _, w_p_abs = wilcoxon(raw_ad) if np.any(raw_ad != 0) else (0.0, 1.0)

            rows.append(
                {
                    "stratum": stratum,
                    "tf": tf,
                    "n_hits": int(len(ntc_s)),
                    "mean_ntc_signed": float(ntc_s.mean()),
                    "mean_kd_signed": float(kd_s.mean()),
                    "mean_raw_signed_diff": float(raw_sd.mean()),
                    "frac_kd_signed_neg": float((kd_s < 0).mean()),
                    "frac_raw_signed_diff_neg": float((raw_sd < 0).mean()),
                    "wilcoxon_p_raw_signed_diff": float(w_p_signed),
                    "mean_ntc_abs": float(ntc_a.mean()),
                    "mean_kd_abs": float(kd_a.mean()),
                    "ratio_mean_raw_abs_kd_over_ntc": float(kd_a.mean() / max(ntc_a.mean(), 1e-12)),
                    "median_raw_abs_ratio": float(np.median(kd_a / np.maximum(ntc_a, 1e-12))),
                    "wilcoxon_p_raw_abs_diff": float(w_p_abs),
                    "auroc_ntc_signed": au_ntc_s,
                    "auroc_kd_signed": au_kd_s,
                    "auroc_raw_signed_diff": au_raw_s,
                    "p_raw_signed_diff": p_raw_s,
                    "auroc_norm_signed_diff": au_norm_s,
                    "p_norm_signed_diff": p_norm_s,
                    "auroc_raw_abs_diff": au_raw_a,
                    "p_raw_abs_diff": p_raw_a,
                    "auroc_norm_abs_diff": au_norm_a,
                    "p_norm_abs_diff": p_norm_a,
                }
            )

    # Also direct comparison of SPI1 signed gradient on erythroid_down vs myeloid_up
    spi1_e_kd = np.asarray(records[("erythroid_down", "SPI1")]["kd_signed"])
    spi1_m_kd = np.asarray(records[("myeloid_up", "SPI1")]["kd_signed"])
    spi1_e_rsd = np.asarray(records[("erythroid_down", "SPI1")]["raw_signed_diff"])
    spi1_m_rsd = np.asarray(records[("myeloid_up", "SPI1")]["raw_signed_diff"])
    u_kd, p_kd_em = mannwhitneyu(spi1_e_kd, spi1_m_kd, alternative="two-sided")
    u_rsd, p_rsd_em = mannwhitneyu(spi1_e_rsd, spi1_m_rsd, alternative="two-sided")

    out = {
        "rows": rows,
        "spi1_erythroid_vs_myeloid_signed_test": {
            "erythroid_mean_kd_signed": float(spi1_e_kd.mean()),
            "myeloid_mean_kd_signed": float(spi1_m_kd.mean()),
            "erythroid_mean_raw_signed_diff": float(spi1_e_rsd.mean()),
            "myeloid_mean_raw_signed_diff": float(spi1_m_rsd.mean()),
            "mwu_p_kd_signed_erythroid_vs_myeloid": float(p_kd_em),
            "mwu_p_raw_signed_diff_erythroid_vs_myeloid": float(p_rsd_em),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    df = pd.DataFrame(rows)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    cols_show = [
        "stratum", "tf", "n_hits",
        "mean_ntc_signed", "mean_kd_signed", "mean_raw_signed_diff", "frac_kd_signed_neg",
        "ratio_mean_raw_abs_kd_over_ntc", "auroc_raw_abs_diff", "auroc_norm_abs_diff",
        "auroc_raw_signed_diff", "p_raw_signed_diff", "auroc_norm_signed_diff",
    ]
    print(df[cols_show].to_string(index=False))
    print("\n=== Direct SPI1 Erythroid vs Myeloid Signed Test ===")
    print(json.dumps(out["spi1_erythroid_vs_myeloid_signed_test"], indent=2))


if __name__ == "__main__":
    main()

"""Static ExpressionDecoder clamp & baseline-expression bias audit (pure NumPy/SciPy).

Implements the exact `ExpressionDecoder` architecture from `data/cellgemma_assets/README.md`
in pure NumPy (float32, BatchNorm1d eval eps=1e-5, ReLU hidden layers, ELU-like baseline
clamp with eps=1e-6 and max_exp_arg=88.0), and characterizes the E1 decoder clamp and
baseline-expression bias curves for `k562`, `tahoe`, and `parse`.

Outputs:
  - results/cellgemma_phase0/decoder_clamp_curve.csv
  - results/cellgemma_phase0/decoder_clamp_summary.json
  - results/cellgemma_phase0/decoder_e1_positive_bias.csv
  - results/cellgemma_phase0/decoder_e1_empirical_deciles.csv
  - results/cellgemma_phase0/decoder_e1_positive_bias.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from safetensors.numpy import load_file as load_safetensors_numpy

ASSETS_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")
VAL_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\validation_triplets")
OUT_DIR = Path(r"D:\dev\research\ag2_cellgemma\results\cellgemma_phase0")
HF_CACHE = Path(os.environ.get("HF_HOME", r"E:\research\hf_cache"))
REPO_ID = "google/cellgemma-e4b"

DEFAULT_DECODERS = ("k562", "tahoe", "parse")
FEATURE_NAMES = [
    "is_up",
    "rank",
    "len_up",
    "len_down",
    "task_oh_0",
    "task_oh_1",
    "task_oh_2",
    "task_oh_3",
    "task_oh_4",
    "task_oh_5",
    "task_oh_6",
    "task_oh_7_mean_global",
    "control_expression",
]


class ExpressionDecoderNumpy:
    """Exact pure-NumPy port of CellGemma's PyTorch ExpressionDecoder (eval mode)."""

    def __init__(
        self,
        state_dict: Mapping[str, np.ndarray],
        input_dim: int = 12,
        hidden_dims: Sequence[int] = (32, 32, 32),
        max_exp_arg: float = 88.0,
        bn_eps: float = 1e-5,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.max_exp_arg = float(max_exp_arg)
        self.bn_eps = float(bn_eps)

        # BatchNorm1d parameters (mlp.0 == bn0)
        self.bn_mean = np.asarray(state_dict["mlp.0.running_mean"], dtype=np.float32)
        self.bn_var = np.asarray(state_dict["mlp.0.running_var"], dtype=np.float32)
        self.bn_weight = np.asarray(state_dict["mlp.0.weight"], dtype=np.float32)
        self.bn_bias = np.asarray(state_dict["mlp.0.bias"], dtype=np.float32)

        # Linear layers sit at indices 1, 3, 5, ..., 2*len(hidden_dims)+1 in nn.Sequential
        self.linear_layers: list[tuple[np.ndarray, np.ndarray]] = []
        n_linear = len(self.hidden_dims) + 1
        for k in range(n_linear):
            layer_idx = 1 + 2 * k
            w = np.asarray(state_dict[f"mlp.{layer_idx}.weight"], dtype=np.float32)
            b = np.asarray(state_dict[f"mlp.{layer_idx}.bias"], dtype=np.float32)
            self.linear_layers.append((w, b))

    def forward_detailed(
        self,
        features: np.ndarray,
        control_expression: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_mlp_x, clamped_delta) matching README.md lines 165-171."""
        feats = np.asarray(features, dtype=np.float32)
        ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
        h = np.concatenate([feats, ctrl], axis=1)

        # BatchNorm1d eval mode
        h = (h - self.bn_mean) / np.sqrt(self.bn_var + np.float32(self.bn_eps))
        h = h * self.bn_weight + self.bn_bias

        # Hidden Linear + ReLU layers
        for w, b in self.linear_layers[:-1]:
            h = np.maximum(np.float32(0.0), h @ w.T + b)

        # Output Linear layer
        w_out, b_out = self.linear_layers[-1]
        x = (h @ w_out.T + b_out).astype(np.float32)

        # Exact README.md clamp activation
        eps = np.float32(1e-6)
        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, np.float32(self.max_exp_arg))
        neg_delta = ctrl_safe * (np.exp(exp_term) - np.float32(1.0))
        delta = np.where(x > 0.0, x, neg_delta) + eps
        return x.reshape(-1), delta.reshape(-1)

    def forward(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        _, delta = self.forward_detailed(features, control_expression)
        return delta


def ensure_decoder_weights(decoder_name: str, download: bool = False) -> Path:
    dest = ASSETS_DIR / "decoders" / decoder_name / "model.safetensors"
    if dest.exists():
        return dest
    if not download:
        raise FileNotFoundError(
            f"Missing {dest}. Run with --download to fetch from {REPO_ID}."
        )
    from huggingface_hub import hf_hub_download

    os.environ["HF_HOME"] = str(HF_CACHE)
    local_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=f"decoders/{decoder_name}/model.safetensors",
            repo_type="model",
            cache_dir=str(HF_CACHE / "hub"),
        )
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_path, dest)
    return dest


def load_decoder_numpy(
    decoder_name: str,
    download: bool = False,
) -> tuple[ExpressionDecoderNumpy, dict[str, float], dict]:
    dec_dir = ASSETS_DIR / "decoders" / decoder_name
    cfg = json.loads((dec_dir / "config.json").read_text(encoding="utf-8"))
    mean_deltas = json.loads((dec_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
    weights_path = ensure_decoder_weights(decoder_name, download=download)
    sd = load_safetensors_numpy(str(weights_path))
    decoder = ExpressionDecoderNumpy(
        sd,
        input_dim=cfg["input_dim"],
        hidden_dims=cfg["hidden_dims"],
    )
    return decoder, mean_deltas, cfg


def reconstruct_numpy(
    up: Sequence[str],
    down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoderNumpy,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy port of README.md `reconstruct()`."""
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up_valid = [g.upper() for g in up if g.upper() in gene_to_idx]
    down_valid = [g.upper() for g in down if g.upper() in gene_to_idx]
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up_valid or down_valid:
        task_oh = [0.0] * 7 + [1.0]
        feats = []
        ctrl_vals = []
        idxs = []
        for is_up, g_list in ((1.0, up_valid), (0.0, down_valid)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up_valid)), float(len(down_valid))]
                    + task_oh
                )
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        deltas = decoder.forward(
            np.asarray(feats, dtype=np.float32),
            np.asarray(ctrl_vals, dtype=np.float32),
        )
        residual_vec[idxs] = deltas
    predicted_expr = np.asarray(baseline, dtype=np.float32) + residual_vec
    predicted_lfc = predicted_expr - np.asarray(ctrl_expr, dtype=np.float32)
    return predicted_expr, predicted_lfc


def compute_anova_r2(df_sub: pd.DataFrame) -> dict[str, float]:
    """Fraction of variance in `clamped_delta` explained by control_expression vs rank."""
    y = df_sub["clamped_delta"].to_numpy(dtype=np.float64)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-18:
        return {"r2_control_expr": 0.0, "r2_rank": 0.0, "r2_interaction": 0.0}
    mean_by_ctrl = df_sub.groupby("control_expression")["clamped_delta"].transform("mean").to_numpy()
    mean_by_rank = df_sub.groupby("rank")["clamped_delta"].transform("mean").to_numpy()
    ss_ctrl = float(np.sum((mean_by_ctrl - y.mean()) ** 2))
    ss_rank = float(np.sum((mean_by_rank - y.mean()) ** 2))
    r2_ctrl = ss_ctrl / ss_tot
    r2_rank = ss_rank / ss_tot
    return {
        "r2_control_expr": round(r2_ctrl, 6),
        "r2_rank": round(r2_rank, 6),
        "r2_interaction": round(max(0.0, 1.0 - r2_ctrl - r2_rank), 6),
    }


def run_audit(decoders: Sequence[str] = DEFAULT_DECODERS, download: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ranks = [0, 1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300, 400, 500]
    ctrl_grid = [
        0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0,
        1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0,
    ]
    task_oh = [0.0] * 7 + [1.0]  # mean_global residual task

    # Reference list length fixed at (501, 501) so every rank in 0..500 is valid (rank < len)
    ref_len_up = 501.0
    ref_len_down = 501.0

    all_rows: list[dict] = []
    summary: dict[str, dict] = {}

    for dec_name in decoders:
        dec, _md, cfg = load_decoder_numpy(dec_name, download=download)

        bn_stats = {
            fname: {
                "running_mean": round(float(dec.bn_mean[i]), 6),
                "running_std": round(float(np.sqrt(dec.bn_var[i] + dec.bn_eps)), 6),
                "gamma_weight": round(float(dec.bn_weight[i]), 6),
                "beta_bias": round(float(dec.bn_bias[i]), 6),
            }
            for i, fname in enumerate(FEATURE_NAMES)
        }

        # Build grid batch for vectorized forward pass
        grid_meta: list[tuple[int, int, float]] = []
        feats_list: list[list[float]] = []
        ctrl_list: list[float] = []

        for is_up in (1, 0):
            for rank in ranks:
                for ctrl_val in ctrl_grid:
                    grid_meta.append((is_up, rank, ctrl_val))
                    feats_list.append(
                        [float(is_up), float(rank), ref_len_up, ref_len_down] + task_oh
                    )
                    ctrl_list.append(float(ctrl_val))

        raw_x, clamped_delta = dec.forward_detailed(
            np.asarray(feats_list, dtype=np.float32),
            np.asarray(ctrl_list, dtype=np.float32),
        )

        dec_rows = []
        for (is_up, rank, ctrl_val), rx, cd in zip(grid_meta, raw_x, clamped_delta):
            rx_f = float(rx)
            cd_f = float(cd)
            attenuation = float(cd_f / rx_f) if abs(rx_f) > 1e-8 else 1.0
            sign_expected = (cd_f > 0.0) if is_up == 1 else (cd_f < 0.0)
            row = {
                "decoder": dec_name,
                "is_up": int(is_up),
                "rank": int(rank),
                "len_up": int(ref_len_up),
                "len_down": int(ref_len_down),
                "control_expression": float(ctrl_val),
                "raw_mlp_x": rx_f,
                "clamped_delta": cd_f,
                "clamp_gap": cd_f - rx_f,
                "clamp_attenuation_ratio": attenuation,
                "predicted_expression": float(ctrl_val + cd_f),
                "sign_matches_is_up": int(sign_expected),
            }
            dec_rows.append(row)
            all_rows.append(row)

        df_dec = pd.DataFrame(dec_rows)
        df_up = df_dec[df_dec["is_up"] == 1]
        df_dn = df_dec[df_dec["is_up"] == 0]

        def lookup(sub: pd.DataFrame, r: int, c: float) -> tuple[float, float]:
            m = sub[(sub["rank"] == r) & (np.isclose(sub["control_expression"], c))]
            return float(m["raw_mlp_x"].iloc[0]), float(m["clamped_delta"].iloc[0])

        # Key diagnostic points characterizing E1 clamp and baseline-expression bias
        up_r0_c01 = lookup(df_up, 0, 0.1)
        up_r0_c10 = lookup(df_up, 0, 1.0)
        up_r0_c40 = lookup(df_up, 0, 4.0)
        up_r200_c10 = lookup(df_up, 200, 1.0)
        up_r500_c10 = lookup(df_up, 500, 1.0)

        dn_r0_c00 = lookup(df_dn, 0, 0.0)
        dn_r0_c01 = lookup(df_dn, 0, 0.1)
        dn_r0_c10 = lookup(df_dn, 0, 1.0)
        dn_r0_c40 = lookup(df_dn, 0, 4.0)
        dn_r200_c10 = lookup(df_dn, 200, 1.0)
        dn_r500_c10 = lookup(df_dn, 500, 1.0)

        # Also check realistic training-mean list lengths (bn_mean[2], bn_mean[3]) at rank 0
        mean_lu = max(1.0, float(dec.bn_mean[2]))
        mean_ld = max(1.0, float(dec.bn_mean[3]))
        probe_feats = np.asarray(
            [
                [1.0, 0.0, mean_lu, mean_ld] + task_oh,
                [1.0, 0.0, mean_lu, mean_ld] + task_oh,
                [0.0, 0.0, mean_lu, mean_ld] + task_oh,
                [0.0, 0.0, mean_lu, mean_ld] + task_oh,
            ],
            dtype=np.float32,
        )
        probe_ctrl = np.asarray([0.1, 4.0, 0.1, 4.0], dtype=np.float32)
        p_rx, p_cd = dec.forward_detailed(probe_feats, probe_ctrl)

        summary[dec_name] = {
            "config": cfg,
            "bn0_training_distribution": bn_stats,
            "variance_decomposition_up": compute_anova_r2(df_up),
            "variance_decomposition_down": compute_anova_r2(df_dn),
            "sign_match_rate_up": round(float(df_up["sign_matches_is_up"].mean()), 6),
            "sign_match_rate_down": round(float(df_dn["sign_matches_is_up"].mean()), 6),
            "min_predicted_expression_overall": float(df_dec["predicted_expression"].min()),
            "up_rank0_ctrl_scaling": {
                "ctrl_0.1": {"raw_x": up_r0_c01[0], "clamped_delta": up_r0_c01[1]},
                "ctrl_1.0": {"raw_x": up_r0_c10[0], "clamped_delta": up_r0_c10[1]},
                "ctrl_4.0": {"raw_x": up_r0_c40[0], "clamped_delta": up_r0_c40[1]},
                "ratio_ctrl4_to_ctrl01": float(abs(up_r0_c40[1]) / max(abs(up_r0_c01[1]), 1e-9)),
            },
            "down_rank0_ctrl_scaling": {
                "ctrl_0.0": {"raw_x": dn_r0_c00[0], "clamped_delta": dn_r0_c00[1]},
                "ctrl_0.1": {"raw_x": dn_r0_c01[0], "clamped_delta": dn_r0_c01[1]},
                "ctrl_1.0": {"raw_x": dn_r0_c10[0], "clamped_delta": dn_r0_c10[1]},
                "ctrl_4.0": {"raw_x": dn_r0_c40[0], "clamped_delta": dn_r0_c40[1]},
                "ratio_ctrl4_to_ctrl01": float(abs(dn_r0_c40[1]) / max(abs(dn_r0_c01[1]), 1e-9)),
                "clamp_attenuation_at_ctrl01": float(dn_r0_c01[1] / dn_r0_c01[0]) if abs(dn_r0_c01[0]) > 1e-9 else 1.0,
                "clamp_attenuation_at_ctrl10": float(dn_r0_c10[1] / dn_r0_c10[0]) if abs(dn_r0_c10[0]) > 1e-9 else 1.0,
            },
            "rank_decay_at_ctrl_1.0": {
                "up_rank0": up_r0_c10[1],
                "up_rank200": up_r200_c10[1],
                "up_rank500": up_r500_c10[1],
                "down_rank0": dn_r0_c10[1],
                "down_rank200": dn_r200_c10[1],
                "down_rank500": dn_r500_c10[1],
            },
            "up_down_asymmetry_rank0": {
                "ctrl_0.1_abs_up_over_down": float(abs(up_r0_c01[1]) / max(abs(dn_r0_c01[1]), 1e-9)),
                "ctrl_1.0_abs_up_over_down": float(abs(up_r0_c10[1]) / max(abs(dn_r0_c10[1]), 1e-9)),
                "ctrl_4.0_abs_up_over_down": float(abs(up_r0_c40[1]) / max(abs(dn_r0_c40[1]), 1e-9)),
            },
            "training_mean_listlen_probe_rank0": {
                "mean_len_up": round(mean_lu, 2),
                "mean_len_down": round(mean_ld, 2),
                "up_ctrl0.1_delta": float(p_cd[0]),
                "up_ctrl4.0_delta": float(p_cd[1]),
                "down_ctrl0.1_delta": float(p_cd[2]),
                "down_ctrl4.0_delta": float(p_cd[3]),
            },
        }

    df_all = pd.DataFrame(all_rows)
    csv_path = OUT_DIR / "decoder_clamp_curve.csv"
    json_path = OUT_DIR / "decoder_clamp_summary.json"
    df_all.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved {csv_path} ({len(df_all)} rows)")
    print(f"Saved {json_path}")
    for dec_name, info in summary.items():
        bn = info["bn0_training_distribution"]
        v_up = info["variance_decomposition_up"]
        v_dn = info["variance_decomposition_down"]
        asym = info["up_down_asymmetry_rank0"]
        print(f"\n=== Decoder: {dec_name} ===")
        print(
            f"  bn0 training means: is_up={bn['is_up']['running_mean']:.3f}, "
            f"rank={bn['rank']['running_mean']:.1f}, "
            f"len_up={bn['len_up']['running_mean']:.1f}, "
            f"len_down={bn['len_down']['running_mean']:.1f}, "
            f"ctrl_expr={bn['control_expression']['running_mean']:.3f}"
        )
        print(
            f"  Variance R2 (UP):   ctrl_expr={v_up['r2_control_expr']:.3f}, "
            f"rank={v_up['r2_rank']:.3f}, inter={v_up['r2_interaction']:.3f}"
        )
        print(
            f"  Variance R2 (DOWN): ctrl_expr={v_dn['r2_control_expr']:.3f}, "
            f"rank={v_dn['r2_rank']:.3f}, inter={v_dn['r2_interaction']:.3f}"
        )
        print(
            f"  Rank 0 UP delta:   ctrl=0.1 -> {info['up_rank0_ctrl_scaling']['ctrl_0.1']['clamped_delta']:+.4f}, "
            f"ctrl=1.0 -> {info['up_rank0_ctrl_scaling']['ctrl_1.0']['clamped_delta']:+.4f}, "
            f"ctrl=4.0 -> {info['up_rank0_ctrl_scaling']['ctrl_4.0']['clamped_delta']:+.4f}"
        )
        print(
            f"  Rank 0 DOWN delta: ctrl=0.0 -> {info['down_rank0_ctrl_scaling']['ctrl_0.0']['clamped_delta']:+.4f}, "
            f"ctrl=0.1 -> {info['down_rank0_ctrl_scaling']['ctrl_0.1']['clamped_delta']:+.4f} "
            f"(raw={info['down_rank0_ctrl_scaling']['ctrl_0.1']['raw_x']:+.4f}), "
            f"ctrl=1.0 -> {info['down_rank0_ctrl_scaling']['ctrl_1.0']['clamped_delta']:+.4f} "
            f"(raw={info['down_rank0_ctrl_scaling']['ctrl_1.0']['raw_x']:+.4f}), "
            f"ctrl=4.0 -> {info['down_rank0_ctrl_scaling']['ctrl_4.0']['clamped_delta']:+.4f}"
        )
        print(
            f"  Asymmetry |UP/DOWN| at rank 0: ctrl=0.1 -> {asym['ctrl_0.1_abs_up_over_down']:.2f}x, "
            f"ctrl=1.0 -> {asym['ctrl_1.0_abs_up_over_down']:.2f}x, "
            f"ctrl=4.0 -> {asym['ctrl_4.0_abs_up_over_down']:.2f}x"
        )


def run_e1_positive_bias_audit(
    decoders: Sequence[str] = DEFAULT_DECODERS,
    download: bool = False,
) -> dict:
    """Surgical E1 audit of POSITIVE-delta (is_up=1) blunting/suppression on low-baseline genes.

    Separates physically expected negative-delta clamping near zero from genuine
    positive-delta bias across control_expression in [0.0 .. 6.0], ranks [0 .. 500],
    multiple list-length regimes, and empirical baseline-expression deciles of real
    k562_triplets.npz and tahoe_triplets.npz ground truth.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctrl_grid = [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0]
    ranks = [0, 1, 5, 10, 25, 50, 100, 200, 500]
    task_oh = [0.0] * 7 + [1.0]

    grid_rows: list[dict] = []
    summary: dict[str, dict] = {"decoders": {}, "empirical_deciles": {}}

    for dec_name in decoders:
        dec, _md, _cfg = load_decoder_numpy(dec_name, download=download)
        mean_lu = float(round(float(dec.bn_mean[2])))
        mean_ld = float(round(float(dec.bn_mean[3])))
        regimes = [
            ("fixed_501", 501.0, 501.0),
            ("train_mean", max(501.0, mean_lu), max(501.0, mean_ld)),
            ("short_50", 50.0, 50.0),
        ]

        dec_regime_summaries: dict[str, dict] = {}
        for regime_name, lu, ld in regimes:
            valid_ranks = [r for r in ranks if r < lu]
            meta = []
            feats = []
            ctrls = []
            for rank in valid_ranks:
                for c in ctrl_grid:
                    meta.append((rank, c))
                    feats.append([1.0, float(rank), lu, ld] + task_oh)
                    ctrls.append(float(c))

            raw_x, clamped_delta = dec.forward_detailed(
                np.asarray(feats, dtype=np.float32),
                np.asarray(ctrls, dtype=np.float32),
            )

            # Index (rank, ctrl) -> (raw_x, delta) for ratio calculations
            val_map = {
                (r, c): (float(rx), float(cd))
                for (r, c), rx, cd in zip(meta, raw_x, clamped_delta)
            }
            for (rank, c), rx, cd in zip(meta, raw_x, clamped_delta):
                d_c1 = val_map[(rank, 1.0)][1]
                d_c4 = val_map[(rank, 4.0)][1]
                grid_rows.append(
                    {
                        "decoder": dec_name,
                        "listlen_regime": regime_name,
                        "len_up": int(lu),
                        "len_down": int(ld),
                        "rank": int(rank),
                        "control_expression": float(c),
                        "raw_mlp_x": float(rx),
                        "clamped_delta": float(cd),
                        "clamp_diff": float(cd - rx),
                        "ratio_vs_ctrl_1.0": float(cd / d_c1) if abs(d_c1) > 1e-9 else float("nan"),
                        "ratio_vs_ctrl_4.0": float(cd / d_c4) if abs(d_c4) > 1e-9 else float("nan"),
                        "sign_flipped_nonpositive": int(cd <= 0.0),
                    }
                )

            # Key rank snapshots (0, 10, 50)
            snap = {}
            for r_key in [0, 10, 50]:
                if r_key not in valid_ranks:
                    continue
                d0 = val_map[(r_key, 0.0)]
                d001 = val_map[(r_key, 0.01)]
                d01 = val_map[(r_key, 0.1)]
                d10 = val_map[(r_key, 1.0)]
                d40 = val_map[(r_key, 4.0)]
                d60 = val_map[(r_key, 6.0)]
                # Monotonicity across ctrl_grid for this rank
                deltas_curve = [val_map[(r_key, c)][1] for c in ctrl_grid]
                ctrl_argmax = ctrl_grid[int(np.argmax(deltas_curve))]
                ctrl_argmin = ctrl_grid[int(np.argmin(deltas_curve))]
                snap[f"rank_{r_key}"] = {
                    "ctrl_0.0": {"raw_x": round(d0[0], 6), "delta": round(d0[1], 6)},
                    "ctrl_0.01": {"raw_x": round(d001[0], 6), "delta": round(d001[1], 6)},
                    "ctrl_0.1": {"raw_x": round(d01[0], 6), "delta": round(d01[1], 6)},
                    "ctrl_1.0": {"raw_x": round(d10[0], 6), "delta": round(d10[1], 6)},
                    "ctrl_4.0": {"raw_x": round(d40[0], 6), "delta": round(d40[1], 6)},
                    "ctrl_6.0": {"raw_x": round(d60[0], 6), "delta": round(d60[1], 6)},
                    "ratio_ctrl0_over_ctrl1": round(d0[1] / d10[1], 4) if abs(d10[1]) > 1e-9 else None,
                    "ratio_ctrl0_over_ctrl4": round(d0[1] / d40[1], 4) if abs(d40[1]) > 1e-9 else None,
                    "ratio_ctrl01_over_ctrl4": round(d01[1] / d40[1], 4) if abs(d40[1]) > 1e-9 else None,
                    "pct_blunting_ctrl0_vs_ctrl4": round(100.0 * (1.0 - d0[1] / d40[1]), 2) if d40[1] > 1e-9 else None,
                    "peak_ctrl_expr": ctrl_argmax,
                    "peak_delta": round(max(deltas_curve), 6),
                    "trough_ctrl_expr": ctrl_argmin,
                    "trough_delta": round(min(deltas_curve), 6),
                }

            # Check rank where positive delta flips <= 0 at ctrl=0.0 vs ctrl=4.0
            first_flip_c0 = next((r for r in valid_ranks if val_map[(r, 0.0)][1] <= 0.0), None)
            first_flip_c4 = next((r for r in valid_ranks if val_map[(r, 4.0)][1] <= 0.0), None)
            dec_regime_summaries[regime_name] = {
                "len_up": int(lu),
                "len_down": int(ld),
                "first_rank_nonpositive_at_ctrl0": first_flip_c0,
                "first_rank_nonpositive_at_ctrl4": first_flip_c4,
                "snapshots": snap,
            }

        summary["decoders"][dec_name] = {
            "bn0_mean_ctrl_expr": round(float(dec.bn_mean[12]), 6),
            "bn0_mean_len_up": round(float(dec.bn_mean[2]), 2),
            "bn0_mean_len_down": round(float(dec.bn_mean[3]), 2),
            "regimes": dec_regime_summaries,
        }

    # Empirical baseline-expression deciles on real k562_triplets.npz and tahoe_triplets.npz
    decile_rows: list[dict] = []
    for ds_name in ("k562", "tahoe"):
        npz_path = VAL_DIR / f"{ds_name}_triplets.npz"
        if not npz_path.exists():
            continue
        dec, _md, _cfg = load_decoder_numpy(ds_name, download=download)
        lu_tm = max(501.0, float(round(float(dec.bn_mean[2]))))
        ld_tm = max(501.0, float(round(float(dec.bn_mean[3]))))

        data = np.load(npz_path)
        ctrl = data["control_pseudobulk"].astype(np.float64)
        base = data["mean_shift_baseline"].astype(np.float64)
        md_vec = data["mean_delta_global"].astype(np.float64)
        true_delta = data["true_delta"].astype(np.float64)  # (N_perts, N_genes)
        true_resid = true_delta - md_vec[None, :]  # residual relative to mean_delta_global
        meas_mask = data["measured_gene_mask"].astype(bool) if "measured_gene_mask" in data else np.ones(len(ctrl), dtype=bool)

        # Build strata over measured genes: Stratum 0 (silent: ctrl == 0) + Deciles 1..10 of positive ctrl
        strata: list[tuple[str, np.ndarray]] = []
        silent_idx = np.where(meas_mask & (ctrl <= 0.0))[0]
        if len(silent_idx) > 0:
            strata.append(("S0_silent_ctrl0", silent_idx))

        pos_idx = np.where(meas_mask & (ctrl > 0.0))[0]
        pos_vals = ctrl[pos_idx]
        edges = np.quantile(pos_vals, np.linspace(0.0, 1.0, 11))
        for d_i in range(10):
            lo, hi = edges[d_i], edges[d_i + 1]
            if d_i < 9:
                sel = pos_idx[(pos_vals >= lo) & (pos_vals < hi)]
            else:
                sel = pos_idx[(pos_vals >= lo) & (pos_vals <= hi)]
            if len(sel) > 0:
                strata.append((f"D{d_i+1:02d}", sel))

        ds_decile_list = []
        for s_label, g_idx in strata:
            c_med = float(np.median(ctrl[g_idx]))
            b_med = float(np.median(base[g_idx]))
            c_min, c_max = float(ctrl[g_idx].min()), float(ctrl[g_idx].max())

            # Ground-truth positive deltas & positive residuals in this baseline stratum
            td_sub = true_delta[:, g_idx].ravel()
            tr_sub = true_resid[:, g_idx].ravel()
            td_pos = td_sub[td_sub > 0.0]
            tr_pos = tr_sub[tr_sub > 0.0]

            # Evaluate ExpressionDecoder at this stratum's median baseline expression (exact decoder input!)
            probe_ranks = [0, 10, 50, 100]
            p_feats = np.asarray(
                [[1.0, float(r), lu_tm, ld_tm] + task_oh for r in probe_ranks],
                dtype=np.float32,
            )
            p_ctrls = np.full(len(probe_ranks), b_med, dtype=np.float32)
            p_rx, p_cd = dec.forward_detailed(p_feats, p_ctrls)

            max_tr = float(tr_pos.max()) if len(tr_pos) > 0 else 0.0
            p99_tr = float(np.quantile(tr_pos, 0.99)) if len(tr_pos) > 0 else 0.0
            p999_tr = float(np.quantile(tr_pos, 0.999)) if len(tr_pos) > 0 else 0.0
            max_td = float(td_pos.max()) if len(td_pos) > 0 else 0.0
            p99_td = float(np.quantile(td_pos, 0.99)) if len(td_pos) > 0 else 0.0

            row = {
                "dataset": ds_name,
                "stratum": s_label,
                "n_genes": int(len(g_idx)),
                "ctrl_min": round(c_min, 5),
                "ctrl_median": round(c_med, 5),
                "ctrl_max": round(c_max, 5),
                "baseline_median": round(b_med, 5),
                "true_delta_pos_p99": round(p99_td, 5),
                "true_delta_pos_max": round(max_td, 5),
                "true_resid_pos_p99": round(p99_tr, 5),
                "true_resid_pos_p999": round(p999_tr, 5),
                "true_resid_pos_max": round(max_tr, 5),
                "n_true_resid_gt_0.5": int((tr_sub > 0.5).sum()),
                "n_true_resid_gt_1.0": int((tr_sub > 1.0).sum()),
                "decoder_up_rank0": round(float(p_cd[0]), 5),
                "decoder_up_rank10": round(float(p_cd[1]), 5),
                "decoder_up_rank50": round(float(p_cd[2]), 5),
                "decoder_up_rank100": round(float(p_cd[3]), 5),
                "decoder_rank0_over_true_resid_p999": round(float(p_cd[0]) / p999_tr, 4) if p999_tr > 1e-6 else None,
                "decoder_rank0_over_true_resid_max": round(float(p_cd[0]) / max_tr, 4) if max_tr > 1e-6 else None,
            }
            decile_rows.append(row)
            ds_decile_list.append(row)

        # Add high-vs-low decile comparison for this dataset
        d_low = ds_decile_list[0]
        d_d01 = next((r for r in ds_decile_list if r["stratum"] == "D01"), d_low)
        d_d10 = next((r for r in ds_decile_list if r["stratum"] == "D10"), ds_decile_list[-1])
        summary["empirical_deciles"][ds_name] = {
            "lowest_stratum": d_low,
            "decile_01": d_d01,
            "decile_10": d_d10,
            "ratio_decoder_rank0_D01_over_D10": round(d_d01["decoder_up_rank0"] / d_d10["decoder_up_rank0"], 4),
            "ratio_decoder_rank10_D01_over_D10": round(d_d01["decoder_up_rank10"] / d_d10["decoder_up_rank10"], 4),
            "ratio_decoder_rank50_D01_over_D10": round(d_d01["decoder_up_rank50"] / d_d10["decoder_up_rank50"], 4),
            "all_strata": ds_decile_list,
        }

    df_grid = pd.DataFrame(grid_rows)
    df_deciles = pd.DataFrame(decile_rows)
    grid_csv = OUT_DIR / "decoder_e1_positive_bias.csv"
    dec_csv = OUT_DIR / "decoder_e1_empirical_deciles.csv"
    out_json = OUT_DIR / "decoder_e1_positive_bias.json"

    df_grid.to_csv(grid_csv, index=False)
    df_deciles.to_csv(dec_csv, index=False)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== E1 Surgical Positive-Delta (is_up=1) Audit ===")
    print(f"Saved {grid_csv} ({len(df_grid)} rows), {dec_csv} ({len(df_deciles)} rows), {out_json}")
    for dec_name in decoders:
        tm = summary["decoders"][dec_name]["regimes"]["train_mean"]
        print(f"\n--- {dec_name} (train_mean len_up={tm['len_up']}, len_down={tm['len_down']}) ---")
        for r_key in ("rank_0", "rank_10", "rank_50"):
            s = tm["snapshots"][r_key]
            print(
                f"  {r_key:7s}: ctrl=0.0 -> {s['ctrl_0.0']['delta']:+.4f} (raw {s['ctrl_0.0']['raw_x']:+.4f}), "
                f"ctrl=0.01 -> {s['ctrl_0.01']['delta']:+.4f}, "
                f"ctrl=0.1 -> {s['ctrl_0.1']['delta']:+.4f}, "
                f"ctrl=1.0 -> {s['ctrl_1.0']['delta']:+.4f}, "
                f"ctrl=4.0 -> {s['ctrl_4.0']['delta']:+.4f} | "
                f"c0/c4={s['ratio_ctrl0_over_ctrl4']:.3f}x (blunting={s['pct_blunting_ctrl0_vs_ctrl4']:+.1f}%)"
            )
    for ds_name, info in summary["empirical_deciles"].items():
        print(f"\n--- Empirical Baseline Deciles ({ds_name}) ---")
        for r in info["all_strata"]:
            print(
                f"  {r['stratum']:16s} n={r['n_genes']:5d} base_med={r['baseline_median']:.4f} | "
                f"true_resid(p99={r['true_resid_pos_p99']:.3f}, max={r['true_resid_pos_max']:.3f}) | "
                f"dec_UP(r0={r['decoder_up_rank0']:+.4f}, r10={r['decoder_up_rank10']:+.4f}, r50={r['decoder_up_rank50']:+.4f}) | "
                f"r0/max={r['decoder_rank0_over_true_resid_max']}"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decoders",
        nargs="+",
        default=list(DEFAULT_DECODERS),
        help="Decoder names to audit (default: k562 tahoe parse).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing model.safetensors from Hugging Face Hub.",
    )
    args = parser.parse_args()
    run_audit(decoders=args.decoders, download=args.download)
    run_e1_positive_bias_audit(decoders=args.decoders, download=args.download)


if __name__ == "__main__":
    main()

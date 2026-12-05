r"""0-GPU Calibration / MSE Guard comparing standard vs bn0_mean decoding on cached
Phase 0 Step 2 smoke outputs (10 K562 + 10 Tahoe, at 256 & 512 tokens) and the
6-prompt plateau sweep (3 K562 + 3 Tahoe, at 256 & 512 tokens).

Saves: D:\dev\research\ag2_cellgemma\results\cellgemma_phase0\bn0_calibration_guard_phase0.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cellgemma_audit.decoder_static_audit import load_decoder_numpy
from cellgemma_audit.decompose_token_plateau import reconstruct_with_len_override
from cellgemma_audit.eval_metrics import compare_standard_vs_bn0_mean
from cellgemma_audit.prompt_builder import parse_genes

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
VAL_DIR = ROOT / "data" / "validation_triplets"
SMOKE_DIR = ROOT / "results" / "raw" / "cellgemma_phase0" / "smoke"
PLATEAU_DIR = ROOT / "results" / "raw" / "cellgemma_phase0" / "plateau"
SWEEP_JSON = ROOT / "results" / "cellgemma_phase0" / "token_plateau_sweep.json"
OUT_JSON = ROOT / "results" / "cellgemma_phase0" / "bn0_calibration_guard_phase0.json"


def load_datasets() -> dict[str, dict[str, Any]]:
    datasets: dict[str, dict[str, Any]] = {}
    for ds_name in ("k562", "tahoe"):
        npz = np.load(VAL_DIR / f"{ds_name}_triplets.npz")
        dec, _md, _cfg = load_decoder_numpy(ds_name)
        genes = [str(g).upper() for g in npz["genes"]]
        meas = (
            npz["measured_gene_mask"].astype(bool)
            if "measured_gene_mask" in npz
            else np.ones(len(genes), dtype=bool)
        )
        pnames = [str(x) for x in npz["perturbation_names"]]
        datasets[ds_name] = {
            "genes": genes,
            "gene_to_idx": {g: i for i, g in enumerate(genes)},
            "measured_mask": meas,
            "ctrl": npz["control_pseudobulk"].astype(np.float32),
            "base": npz["mean_shift_baseline"].astype(np.float32),
            "md": npz["mean_delta_global"].astype(np.float32),
            "true_delta_by_name": {
                pnames[i]: npz["true_delta"][i].astype(np.float32) for i in range(len(pnames))
            },
            "decoder": dec,
            "bn0_lu": float(dec.bn_mean[2]),
            "bn0_ld": float(dec.bn_mean[3]),
        }
    return datasets


def build_pair_record(
    rec_id: str,
    up: list[str],
    down: list[str],
    ds: dict[str, Any],
    true_delta: np.ndarray,
) -> dict[str, Any]:
    dec = ds["decoder"]
    _, pd_std, pr_std = reconstruct_with_len_override(
        up, down, ds["genes"], ds["ctrl"], ds["base"], dec
    )
    _, pd_bn0, pr_bn0 = reconstruct_with_len_override(
        up,
        down,
        ds["genes"],
        ds["ctrl"],
        ds["base"],
        dec,
        override_len_up=ds["bn0_lu"],
        override_len_down=ds["bn0_ld"],
    )
    return {
        "id": rec_id,
        "len_up": len(up),
        "len_down": len(down),
        "standard_pred_delta": pd_std,
        "bn0_mean_pred_delta": pd_bn0,
        "standard_pred_resid": pr_std,
        "bn0_mean_pred_resid": pr_bn0,
        "true_delta": true_delta,
        "mean_delta_global": ds["md"],
        "measured_mask": ds["measured_mask"],
    }


def evaluate_smoke(datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds_name in ("k562", "tahoe"):
        ds = datasets[ds_name]
        files = sorted(SMOKE_DIR.glob(f"*__{ds_name}_*.json"))
        files = [f for f in files if "load_report" not in f.name]

        ds_out: dict[str, Any] = {
            "n_perturbations": len(files),
            "bn0_mean_len": {"len_up": round(ds["bn0_lu"], 2), "len_down": round(ds["bn0_ld"], 2)},
            "budgets": {},
        }
        # Evaluate both 256-token slice (first 128 signed gene tokens = ~64 up, 64 down) and full 512-token output
        for budget in (256, 512):
            recs = []
            for fpath in files:
                obj = json.loads(fpath.read_text(encoding="utf-8"))
                label = str(obj["label"])
                raw_text = str(obj["generation"]["raw_text"])
                tokens = raw_text.split()
                # Exact 2-tokenizer-tokens-per-signed-gene slicing (256 tok -> 128 words; 512 tok -> full)
                sliced_text = " ".join(tokens[: budget // 2]) if budget < 512 else raw_text
                up, down = parse_genes(sliced_text, ds["gene_to_idx"])
                recs.append(build_pair_record(label, up, down, ds, ds["true_delta_by_name"][label]))
            ds_out["budgets"][str(budget)] = compare_standard_vs_bn0_mean(recs)
        out[ds_name] = ds_out
    return out


def evaluate_plateau(datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for ds_name in ("k562", "tahoe"):
        ds = datasets[ds_name]
        cases = [c for c in sweep["per_case"] if c["dataset"] == ds_name]
        ds_out: dict[str, Any] = {"n_cases": len(cases), "budgets": {}}
        for budget in (256, 512):
            b_str = str(budget)
            recs = []
            for c in cases:
                raw_cache = json.loads(
                    (PLATEAU_DIR / f"plateau__{c['case_id']}.json").read_text(encoding="utf-8")
                )
                full_up, full_dn = parse_genes(raw_cache["raw_full_text"], ds["gene_to_idx"])
                lu = int(c["prefixes"][b_str]["len_up"])
                ld = int(c["prefixes"][b_str]["len_down"])
                label = str(c["label"])
                recs.append(
                    build_pair_record(label, full_up[:lu], full_dn[:ld], ds, ds["true_delta_by_name"][label])
                )
            ds_out["budgets"][b_str] = compare_standard_vs_bn0_mean(recs)
        out[ds_name] = ds_out
    return out


def print_summary(tag: str, block: dict[str, Any]) -> None:
    print(f"\n================ {tag} ================")
    for ds_name in ("k562", "tahoe"):
        for b_str in ("256", "512"):
            comp = block[ds_name]["budgets"][b_str]
            print(f"\n--- {ds_name.upper()} @ {b_str} tok (n={comp['n_records']}) ---")
            for s_name in (
                "all",
                "top_half_strong_by_true_delta_l2",
                "bottom_half_weak_by_true_delta_l2",
            ):
                st = comp["strata"][s_name]
                d = st["delta"]
                r = st["resid"]
                print(
                    f"  {s_name:34s} (n={st['n']:2d}, L2={st['true_delta_l2_range']}):"
                )
                print(
                    f"    DELTA: r={d['pearson_r']['standard']['mean']:+.4f}->{d['pearson_r']['bn0_mean']['mean']:+.4f} "
                    f"(d={d['pearson_r']['diff_bn0_minus_std']['mean']:+.4f}) | "
                    f"RMSE={d['rmse']['standard']['mean']:.4f}->{d['rmse']['bn0_mean']['mean']:.4f} "
                    f"(d={d['rmse']['diff_bn0_minus_std']['mean']:+.4f}, mse_imp={100*d['frac_mse_lower_under_bn0']:.0f}%) | "
                    f"L2_rat={d['l2_norm_ratio_pred_over_true']['standard']['mean']:.3f}->{d['l2_norm_ratio_pred_over_true']['bn0_mean']['mean']:.3f} "
                    f"(>1: {100*d['frac_overshooting_l2_gt_1_bn0']:.0f}%) | "
                    f"cal_slope={d['slope_true_on_pred']['standard']['mean']:.3f}->{d['slope_true_on_pred']['bn0_mean']['mean']:.3f} "
                    f"(amp={d['slope_pred_on_true']['standard']['mean']:.3f}->{d['slope_pred_on_true']['bn0_mean']['mean']:.3f})"
                )
                print(
                    f"    RESID: r={r['pearson_r']['standard']['mean']:+.4f}->{r['pearson_r']['bn0_mean']['mean']:+.4f} "
                    f"(d={r['pearson_r']['diff_bn0_minus_std']['mean']:+.4f}) | "
                    f"RMSE={r['rmse']['standard']['mean']:.4f}->{r['rmse']['bn0_mean']['mean']:.4f} "
                    f"(d={r['rmse']['diff_bn0_minus_std']['mean']:+.4f}, mse_imp={100*r['frac_mse_lower_under_bn0']:.0f}%) | "
                    f"L2_rat={r['l2_norm_ratio_pred_over_true']['standard']['mean']:.3f}->{r['l2_norm_ratio_pred_over_true']['bn0_mean']['mean']:.3f} "
                    f"(>1: {100*r['frac_overshooting_l2_gt_1_bn0']:.0f}%) | "
                    f"cal_slope={r['slope_true_on_pred']['standard']['mean']:.3f}->{r['slope_true_on_pred']['bn0_mean']['mean']:.3f}"
                )


def main() -> None:
    datasets = load_datasets()
    smoke_res = evaluate_smoke(datasets)
    plateau_res = evaluate_plateau(datasets)

    payload = {
        "description": "Calibration / MSE Guard comparing standard vs bn0_mean ExpressionDecoder override on cached Phase 0 outputs.",
        "phase0_smoke_20_perturbations": smoke_res,
        "phase0_plateau_6_perturbations": plateau_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    print_summary("PHASE 0 SMOKE TEST (10 K562 + 10 TAHOE)", smoke_res)
    print_summary("PHASE 0 PLATEAU SWEEP (3 K562 + 3 TAHOE)", plateau_res)


if __name__ == "__main__":
    main()

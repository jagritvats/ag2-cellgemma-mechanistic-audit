r"""Build frozen deterministic Stage B manifests for Tahoe (n=20 drugs) and K562 (n=20 KDs)
plus the 1:1 `encode_cells`-aligned `k562_20kd_triplets.npz` + `k562_20kd_metadata.json`.

Outputs:
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\stage_b_tahoe_manifest.json
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\stage_b_k562_manifest.json
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\k562_20kd_triplets.npz
  - D:\dev\research\ag2_cellgemma\data\validation_triplets\k562_20kd_metadata.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr

SRC_DIR = Path(r"D:\dev\research\ag2_cellgemma\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cellgemma_audit.prompt_builder import (
    build_crispr_perturbation,
    build_drug_perturbation,
    extract_kg_partners,
    shift_concentration,
)

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
ASSETS_DIR = ROOT / "data" / "cellgemma_assets"
VAL_DIR = ROOT / "data" / "validation_triplets"
DELTA_Z_NPZ = ROOT / "results" / "raw" / "k562_perturbation_delta_z.npz"

# 10 well-known clinical/tool drug names + 10 alphanumeric code-named compounds (all from tahoe_triplets.npz)
TAHOE_NAMED_WELL_KNOWN = [
    "Bortezomib",
    "Trametinib",
    "Afatinib",
    "venetoclax",
    "Binimetinib",
    "Alpelisib",
    "Paclitaxel",
    "vincristine",
    "palbociclib",
    "Abemaciclib",
]

TAHOE_CODE_NAMED = [
    "TAK-901",
    "PH-797804",
    "NG25",
    "BAY1125976",
    "RMC-6236",
    "PF-06260933",
    "MK-3903",
    "TAK-733",
    "GSK1059615",
    "AZD-7648",
]

TAHOE_M1_SUBSET = [
    "Bortezomib",
    "Trametinib",
    "Afatinib",
    "venetoclax",
    "Paclitaxel",
    "TAK-901",
    "PH-797804",
    "NG25",
    "BAY1125976",
    "RMC-6236",
]

TAHOE_S1_SUBSET = [
    "Bortezomib",
    "Trametinib",
    "Afatinib",
    "TAK-901",
    "PH-797804",
]

K562_M1_SUBSET = [
    "GATA1",
    "MED12",
    "SUPT16H",
    "SUPT6H",
    "AQR",
    "INTS2",
    "CNOT1",
    "EIF2S1",
    "HSPA9",
    "RPS6",
]

K562_S1_SUBSET = [
    "GATA1",
    "MED12",
    "AQR",
    "EIF2S1",
    "RPS6",
]


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.std() < 1e-12 or b64.std() < 1e-12:
        return 0.0
    return float(pearsonr(a64, b64)[0])


def build_tahoe_manifest() -> dict[str, Any]:
    npz = np.load(VAL_DIR / "tahoe_triplets.npz")
    meta = json.loads((VAL_DIR / "tahoe_metadata.json").read_text(encoding="utf-8"))
    by_name = {p["drug_name"]: p for p in meta["perturbations"]}

    selected_names = TAHOE_NAMED_WELL_KNOWN + TAHOE_CODE_NAMED
    assert len(selected_names) == 20 and len(set(selected_names)) == 20
    for nm in selected_names:
        if nm not in by_name:
            raise KeyError(f"Tahoe drug {nm!r} missing from tahoe_metadata.json")

    md = npz["mean_delta_global"].astype(np.float64)
    deltas = np.stack([npz["true_delta"][by_name[nm]["index"]].astype(np.float64) for nm in selected_names], axis=0)
    resids = deltas - md[None, :]
    n = len(selected_names)

    # Compute pairwise true_delta & true_resid correlations and solve optimal 1-to-1 derangement
    # prioritizing different MOA AND minimal |corr(true_delta_i, true_delta_j)|
    corr_delta = np.zeros((n, n), dtype=np.float64)
    corr_resid = np.zeros((n, n), dtype=np.float64)
    cost = np.zeros((n, n), dtype=np.float64)

    moas = [str(by_name[nm]["moa_fine"]).strip().lower() for nm in selected_names]
    targets = [str(by_name[nm]["targets"]).strip().lower() for nm in selected_names]

    for i in range(n):
        for j in range(n):
            cd = safe_pearson(deltas[i], deltas[j])
            cr = safe_pearson(resids[i], resids[j])
            corr_delta[i, j] = cd
            corr_resid[i, j] = cr
            if i == j:
                cost[i, j] = 1e6
            else:
                same_moa = (moas[i] == moas[j]) and (moas[i] not in ("", "unclear", "nan"))
                same_target = (targets[i] == targets[j]) and (targets[i] != "")
                penalty = (100.0 if same_moa else 0.0) + (100.0 if same_target else 0.0)
                cost[i, j] = abs(cd) + penalty

    row_ind, col_ind = linear_sum_assignment(cost)
    assert list(row_ind) == list(range(n))
    assert len(set(col_ind)) == n and all(row_ind[i] != col_ind[i] for i in range(n))

    entries: list[dict[str, Any]] = []
    pair_corrs = []
    same_moa_violations = 0
    for i, nm in enumerate(selected_names):
        p = by_name[nm]
        j = int(col_ind[i])
        donor_nm = selected_names[j]
        donor_p = by_name[donor_nm]
        tier = "named_well_known" if nm in TAHOE_NAMED_WELL_KNOWN else "code_named"
        cd_ij = float(corr_delta[i, j])
        cr_ij = float(corr_resid[i, j])
        pair_corrs.append(abs(cd_ij))
        same_moa = (moas[i] == moas[j]) and (moas[i] not in ("", "unclear", "nan"))
        if same_moa:
            same_moa_violations += 1

        d0 = build_drug_perturbation(nm, p["canonical_smiles"], p["concentration"], "D0")
        d1 = build_drug_perturbation(nm, p["canonical_smiles"], p["concentration"], "D1")
        d2_decoy = build_drug_perturbation(nm, p["canonical_smiles"], p["concentration"], "D2", seed=42)
        d2_swap = build_drug_perturbation(
            nm,
            p["canonical_smiles"],
            p["concentration"],
            "D2",
            decoy_smiles=donor_p["canonical_smiles"],
            decoy_name=donor_nm,
        )
        d3_down = build_drug_perturbation(nm, p["canonical_smiles"], p["concentration"], "D3", conc_direction="auto")
        conc_up, _ = shift_concentration(p["concentration"], direction="up", factor=100.0)

        entries.append(
            {
                "panel_idx": i,
                "triplet_index": int(p["index"]),
                "drug_name": nm,
                "name_tier": tier,
                "canonical_smiles": p["canonical_smiles"],
                "concentration": p["concentration"],
                "moa_fine": p["moa_fine"],
                "moa_broad": p["moa_broad"],
                "targets": p["targets"],
                "n_cells": int(p["n_cells"]),
                "delta_l2_norm": float(p["delta_l2_norm"]),
                "mean_delta_pearson": float(p["mean_delta_pearson"]),
                "in_m1_subset": nm in TAHOE_M1_SUBSET,
                "in_s1_subset": nm in TAHOE_S1_SUBSET,
                "d2_swap": {
                    "donor_panel_idx": j,
                    "donor_triplet_index": int(donor_p["index"]),
                    "donor_drug_name": donor_nm,
                    "donor_moa_fine": donor_p["moa_fine"],
                    "donor_canonical_smiles": donor_p["canonical_smiles"],
                    "different_moa": not same_moa,
                    "corr_true_delta_i_j": round(cd_ij, 6),
                    "corr_true_resid_i_j": round(cr_ij, 6),
                },
                "d3_conc_shift": {
                    "primary_100x_conc": d3_down.concentration,
                    "primary_factor": d3_down.concentration_factor,
                    "alt_100x_up_conc": conc_up,
                },
                "perturbation_texts": {
                    "D0": d0.perturbation_text,
                    "D1": d1.perturbation_text,
                    "D2_decoy": d2_decoy.perturbation_text,
                    "D2_swap": d2_swap.perturbation_text,
                    "D3": d3_down.perturbation_text,
                },
            }
        )

    assert same_moa_violations == 0, f"Found {same_moa_violations} same-MOA D2_swap pairs!"
    manifest = {
        "stage": "Pilot 2 Stage B — Tahoe Small-Molecule Counterfactual Audit",
        "triplets_npz": str(VAL_DIR / "tahoe_triplets.npz"),
        "n_drugs": 20,
        "n_named_well_known": len(TAHOE_NAMED_WELL_KNOWN),
        "n_code_named": len(TAHOE_CODE_NAMED),
        "m1_subset_names": TAHOE_M1_SUBSET,
        "s1_subset_names": TAHOE_S1_SUBSET,
        "d2_swap_pairing_summary": {
            "assignment_type": "exact_1to1_derangement_min_abs_corr_diff_moa",
            "same_moa_violations": same_moa_violations,
            "mean_abs_corr_true_delta": round(float(np.mean(pair_corrs)), 4),
            "median_abs_corr_true_delta": round(float(np.median(pair_corrs)), 4),
            "max_abs_corr_true_delta": round(float(np.max(pair_corrs)), 4),
        },
        "drugs": entries,
    }
    out_path = VAL_DIR / "stage_b_tahoe_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved {out_path}: n=20 (10 named + 10 code-named), "
        f"D2_swap same_moa=0, mean|r_delta|={manifest['d2_swap_pairing_summary']['mean_abs_corr_true_delta']:.4f}, "
        f"max|r_delta|={manifest['d2_swap_pairing_summary']['max_abs_corr_true_delta']:.4f}"
    )
    return manifest


def build_k562_manifest_and_20kd_triplets() -> dict[str, Any]:
    dz = np.load(DELTA_Z_NPZ, allow_pickle=True)
    encode_kds = [str(x).upper() for x in dz["perturbation_names"]]
    assert len(encode_kds) == 20

    npz = np.load(VAL_DIR / "k562_triplets.npz")
    meta = json.loads((VAL_DIR / "k562_metadata.json").read_text(encoding="utf-8"))
    kg = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))

    by_gene = {p["gene"].upper(): p for p in meta["perturbations"]}
    missing = [g for g in encode_kds if g not in by_gene]
    if missing:
        raise RuntimeError(f"Unexpected missing encode_cells KDs from k562_triplets.npz: {missing}")

    # Build 1:1 encode_cells-aligned k562_20kd_triplets.npz & k562_20kd_metadata.json
    idxs_in_40 = [int(by_gene[g]["index"]) for g in encode_kds]
    genes = npz["genes"]
    meas_mask = npz["measured_gene_mask"].astype(bool)
    ctrl_pb = npz["control_pseudobulk"].astype(np.float32)
    md_vec = npz["mean_delta_global"].astype(np.float32)
    base_pb = npz["mean_shift_baseline"].astype(np.float32)
    pert_pbs_20 = npz["perturbed_pseudobulk"][idxs_in_40].astype(np.float32)
    true_deltas_20 = npz["true_delta"][idxs_in_40].astype(np.float32)
    n_cells_20 = npz["n_cells"][idxs_in_40].astype(np.int32)

    npz_20_path = VAL_DIR / "k562_20kd_triplets.npz"
    np.savez_compressed(
        npz_20_path,
        genes=genes,
        measured_gene_mask=meas_mask,
        control_pseudobulk=ctrl_pb,
        mean_delta_global=md_vec,
        mean_shift_baseline=base_pb,
        perturbation_names=np.array(encode_kds, dtype="<U32"),
        perturbed_pseudobulk=pert_pbs_20,
        true_delta=true_deltas_20,
        n_cells=n_cells_20,
    )

    perts_20_meta = []
    for new_i, g in enumerate(encode_kds):
        rec = dict(by_gene[g])
        rec["index_in_40kd"] = rec["index"]
        rec["index"] = new_i
        perts_20_meta.append(rec)

    meta_20 = {
        "dataset": meta["dataset"],
        "aligned_to_delta_z_npz": str(DELTA_Z_NPZ),
        "normalization": meta["normalization"],
        "target_sum": meta["target_sum"],
        "control_expm1_sum": meta["control_expm1_sum"],
        "n_genes_vocab": meta["n_genes_vocab"],
        "n_genes_measured_overlap": meta["n_genes_measured_overlap"],
        "n_control_cells": meta["n_control_cells"],
        "n_perturbations": 20,
        "mean_delta_global_baseline_summary": {
            "pearson_full_18238_mean": round(float(np.mean([p["mean_delta_pearson_full"] for p in perts_20_meta])), 4),
            "pearson_measured_7753_mean": round(float(np.mean([p["mean_delta_pearson_measured"] for p in perts_20_meta])), 4),
        },
        "perturbations": perts_20_meta,
    }
    meta_20_path = VAL_DIR / "k562_20kd_metadata.json"
    meta_20_path.write_text(json.dumps(meta_20, indent=2), encoding="utf-8")

    # Solve exact 1-to-1 C3_swap derangement within the 20-KD panel:
    # zero STRING partner overlap ({i}|partners_i disjoint from {j}|partners_j) AND minimal |corr(true_resid_i, true_resid_j)|
    n = len(encode_kds)
    resids = true_deltas_20.astype(np.float64) - md_vec.astype(np.float64)[None, :]
    resids_meas = resids[:, meas_mask]
    deltas_meas = true_deltas_20.astype(np.float64)[:, meas_mask]

    partners_list = [extract_kg_partners(kg[g], target_gene=g) for g in encode_kds]
    node_sets = [{g} | set(p) for g, p in zip(encode_kds, partners_list)]

    corr_resid = np.zeros((n, n), dtype=np.float64)
    corr_delta = np.zeros((n, n), dtype=np.float64)
    overlap_mat = np.zeros((n, n), dtype=np.int32)
    cost = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            cr = safe_pearson(resids_meas[i], resids_meas[j])
            cd = safe_pearson(deltas_meas[i], deltas_meas[j])
            ov = len(node_sets[i] & node_sets[j])
            corr_resid[i, j] = cr
            corr_delta[i, j] = cd
            overlap_mat[i, j] = ov
            if i == j:
                cost[i, j] = 1e6
            else:
                cost[i, j] = abs(cr) + (1000.0 * ov)

    row_ind, col_ind = linear_sum_assignment(cost)
    assert list(row_ind) == list(range(n))
    assert len(set(col_ind)) == n and all(row_ind[i] != col_ind[i] for i in range(n))

    entries: list[dict[str, Any]] = []
    pair_corrs_resid = []
    pair_corrs_delta = []
    max_overlap = 0

    for i, g in enumerate(encode_kds):
        j = int(col_ind[i])
        donor_g = encode_kds[j]
        ov = int(overlap_mat[i, j])
        max_overlap = max(max_overlap, ov)
        cr_ij = float(corr_resid[i, j])
        cd_ij = float(corr_delta[i, j])
        pair_corrs_resid.append(abs(cr_ij))
        pair_corrs_delta.append(abs(cd_ij))

        c0 = build_crispr_perturbation(g, kg, "C0")
        c1 = build_crispr_perturbation(g, kg, "C1")
        c2 = build_crispr_perturbation(g, kg, "C2")
        # C3_swap: exact `{gene_i}\n{kg_sentences[gene_j].strip()}` preserving both true gene_i and donor_j's full KG block
        donor_kg_full = kg[donor_g].strip()
        c3_swap_text = f"Gene knockdown: {g}\n{donor_kg_full}"

        p = perts_20_meta[i]
        entries.append(
            {
                "panel_idx": i,
                "delta_z_idx": i,
                "triplet_40kd_index": int(p["index_in_40kd"]),
                "gene": g,
                "n_cells": int(p["n_cells"]),
                "n_gem_groups": int(p["n_gem_groups"]),
                "n_string_partners": len(partners_list[i]),
                "kg_partners": partners_list[i],
                "delta_l2_norm": float(p["delta_l2_norm"]),
                "target_gene_delta": p["target_gene_delta"],
                "mean_delta_pearson_full": float(p["mean_delta_pearson_full"]),
                "mean_delta_pearson_measured": float(p["mean_delta_pearson_measured"]),
                "in_m1_subset": g in K562_M1_SUBSET,
                "in_s1_subset": g in K562_S1_SUBSET,
                "c3_swap": {
                    "donor_panel_idx": j,
                    "donor_gene": donor_g,
                    "donor_kg_partners": partners_list[j],
                    "partner_node_overlap": ov,
                    "corr_true_resid_measured_i_j": round(cr_ij, 6),
                    "corr_true_delta_measured_i_j": round(cd_ij, 6),
                },
                "perturbation_texts": {
                    "C0": c0.perturbation_text,
                    "C1": c1.perturbation_text,
                    "C2": c2.perturbation_text,
                    "C3_swap": c3_swap_text,
                },
            }
        )

    assert max_overlap == 0, f"Expected 0 partner overlap in C3_swap, got max={max_overlap}"
    manifest = {
        "stage": "Pilot 2 Stage B — K562 CRISPRi Counterfactual Audit (exact 20 encode_cells KDs)",
        "triplets_npz": str(npz_20_path),
        "triplets_40kd_npz": str(VAL_DIR / "k562_triplets.npz"),
        "aligned_to_delta_z_npz": str(DELTA_Z_NPZ),
        "n_knockdowns": 20,
        "c3_swap_format": "Gene knockdown: {gene_i}\\n{kg_sentences[gene_j].strip()}",
        "m1_subset_genes": K562_M1_SUBSET,
        "s1_subset_genes": K562_S1_SUBSET,
        "c3_swap_pairing_summary": {
            "assignment_type": "exact_1to1_derangement_zero_overlap_min_abs_corr_resid",
            "max_partner_node_overlap": max_overlap,
            "mean_abs_corr_true_resid_measured": round(float(np.mean(pair_corrs_resid)), 4),
            "median_abs_corr_true_resid_measured": round(float(np.median(pair_corrs_resid)), 4),
            "max_abs_corr_true_resid_measured": round(float(np.max(pair_corrs_resid)), 4),
            "mean_abs_corr_true_delta_measured": round(float(np.mean(pair_corrs_delta)), 4),
        },
        "knockdowns": entries,
    }
    out_path = VAL_DIR / "stage_b_k562_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved {out_path} + {npz_20_path} ({npz_20_path.stat().st_size / 1e6:.2f} MB): "
        f"n=20 exact encode_cells KDs, C3_swap max_overlap=0, "
        f"mean|r_resid|={manifest['c3_swap_pairing_summary']['mean_abs_corr_true_resid_measured']:.4f}, "
        f"max|r_resid|={manifest['c3_swap_pairing_summary']['max_abs_corr_true_resid_measured']:.4f}"
    )
    return manifest


def main() -> None:
    build_tahoe_manifest()
    build_k562_manifest_and_20kd_triplets()


if __name__ == "__main__":
    main()

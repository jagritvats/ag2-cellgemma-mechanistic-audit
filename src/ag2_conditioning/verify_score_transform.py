"""Verify the exact mathematical transform of InputGradientsOutput.scalar_score and
GeneMaskLFCScorer(SC_GENE_EXPRESSION_DENOISED, DIFF_SUM).raw_score using a single
2-call predict_variant check on MX1 rs464138 (chr21:41426246:A>C, ctrl vs stim).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
from dotenv import load_dotenv
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client, variant_scorers

ROOT = Path(r"D:\dev\research\ag2_cellgemma")
DATA_DIR = ROOT / "data" / "gse96583"
OUT_PATH = ROOT / "results" / "ag2_phase1" / "score_transform_verification.json"


def main() -> None:
    load_dotenv(ROOT / ".env")
    client = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])

    cond_ctrl = ad.read_h5ad(DATA_DIR / "cd14_cond_ctrl_256.h5ad")
    cond_stim = ad.read_h5ad(DATA_DIR / "cd14_cond_stim_256.h5ad")

    # Exact MX1 interval from Phase 0 schema
    schema = json.loads((ROOT / "results" / "raw" / "ag2_phase0_response_schema.json").read_text(encoding="utf-8"))
    mx1_ctrl_meta = next(r for r in schema if r["gene_symbol"] == "MX1" and r["condition"] == "ctrl")
    mx1_stim_meta = next(r for r in schema if r["gene_symbol"] == "MX1" and r["condition"] == "stim")
    iv_str = mx1_ctrl_meta["interval"]
    chrom, coords, _ = iv_str.split(":")
    s0, e0 = [int(x) for x in coords.split("-")]
    interval = genome.Interval(chromosome=chrom, start=s0, end=e0)
    variant = genome.Variant(chromosome="chr21", position=41426246, reference_bases="A", alternate_bases="C")

    scorer = variant_scorers.RECOMMENDED_VARIANT_SCORERS["SC_GENE_EXPRESSION_DENOISED"]

    report = {
        "gene": "MX1",
        "ensembl_id": "ENSG00000157601",
        "interval": iv_str,
        "variant": str(variant),
        "phase0_scalar_score": {
            "ctrl": mx1_ctrl_meta["scalar_score"],
            "stim": mx1_stim_meta["scalar_score"],
        },
        "conditions": {},
    }

    for cond_name, cond_adata in [("ctrl", cond_ctrl), ("stim", cond_stim)]:
        pv = client.predict_variant(
            interval=interval,
            variant=variant,
            requested_outputs=[dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED],
            cell_conditioning=cond_adata,
            cell_condition_name=f"cd14_{cond_name}",
        )
        sv = client.score_variant(
            interval=interval,
            variant=variant,
            variant_scorers=[scorer],
            cell_conditioning=cond_adata,
            cell_condition_name=f"cd14_{cond_name}",
        )
        tidy = variant_scorers.tidy_scores(sv, match_gene_strand=False)
        mx1_row = tidy[tidy["gene_id"].str.startswith("ENSG00000157601")].iloc[0]
        raw_score = float(mx1_row["raw_score"])

        # GeneExpressionData: values shape (num_genes, num_tracks), in CPM
        ref_gd = pv.reference.sc_gene_expression_denoised
        alt_gd = pv.alternate.sc_gene_expression_denoised
        gm = ref_gd.gene_metadata.reset_index(drop=True)
        tm = ref_gd.track_metadata.reset_index(drop=True)
        g_idx = int(gm[gm["gene_id"].astype(str).str.startswith("ENSG00000157601")].index[0])
        t_idx = int(tm[tm["strand"] == "+"].index[0])
        y_ref = float(ref_gd.values[g_idx, t_idx])
        y_alt = float(alt_gd.values[g_idx, t_idx])

        report["conditions"][cond_name] = {
            "values_shape": list(ref_gd.values.shape),
            "track_metadata": tm.to_dict(orient="records"),
            "score_variant_raw_score": raw_score,
            "y_ref_cpm": y_ref,
            "y_alt_cpm": y_alt,
            "linear_delta_cpm": float(y_alt - y_ref),
            "ln_y_ref": float(np.log(y_ref)),
            "ln_y_ref_plus1": float(np.log(y_ref + 1.0)),
            "log2_y_ref": float(np.log2(y_ref)),
            "log2_y_ref_plus1": float(np.log2(y_ref + 1.0)),
            "ln_ratio": float(np.log(y_alt / y_ref)),
            "ln_ratio_plus1": float(np.log((y_alt + 1.0) / (y_ref + 1.0))),
            "log2_ratio": float(np.log2(y_alt / y_ref)),
            "log2_ratio_plus1": float(np.log2((y_alt + 1.0) / (y_ref + 1.0))),
            "log2_ratio_plus_1e3": float(np.log2((y_alt + 1e-3) / (y_ref + 1e-3))),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

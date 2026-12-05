"""Unit tests verifying exact CellGemma prompt & counterfactual invariants."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from cellgemma_audit.prompt_builder import (
    DECOY_SMILES_POOL,
    PREAMBLE,
    build_crispr_perturbation,
    build_drug_perturbation,
    build_prompt,
    build_prompt_with_anchor,
    compute_mean_shift_baseline,
    compute_string_copy_rate,
    extract_kg_partner_set,
    extract_kg_partners,
    mask_kg_partners,
    parse_genes,
    parse_kg_sentence,
    shift_concentration,
    top_genes,
    wrap_gemma4_turn,
)

ASSETS_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")


class TestExactReadmeParity(unittest.TestCase):
    def test_preamble_matches_readme_verbatim(self) -> None:
        readme = (ASSETS_DIR / "README.md").read_text(encoding="utf-8")
        expected = (
            "Examine how the single-cell sample, captured in 'Source:', responds "
            "transcriptionally to the perturbation under the stated experimental "
            "conditions. You are given the dataset-wide average prediction in 'Mean "
            "Global prediction:' and you need to predict the residual from that mean "
            "to the true final expression."
        )
        self.assertEqual(PREAMBLE, expected)
        # Verify the exact substring pieces exist in README.md
        self.assertIn("Examine how the single-cell sample, captured in 'Source:', responds", readme)
        self.assertIn("to the true final expression.", readme)

    def test_top_genes_ordering_and_zero_filtering(self) -> None:
        genes = ["G0", "G1", "G2", "G3", "G4"]
        vals = np.array([0.0, 2.5, 0.1, 5.0, -0.2], dtype=np.float32)
        self.assertEqual(top_genes(vals, genes, k=1000), "G3 G1 G2")
        self.assertEqual(top_genes(vals, genes, k=2), "G3 G1")

    def test_build_prompt_and_gemma4_wrapper_format(self) -> None:
        genes = ["A", "B", "C"]
        ctrl = np.array([1.0, 3.0, 0.0], dtype=np.float32)
        base = np.array([2.0, 1.5, 0.5], dtype=np.float32)
        pert = (
            "Drug name: Panobinostat\n"
            "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
            "Concentration: 0.5 uM"
        )
        prompt = build_prompt(pert, genes, ctrl, base, k=1000)
        expected_prompt = (
            f"{PREAMBLE}\n\n{pert}\n\n"
            "Source: B A\n\n"
            "Mean Global prediction: A B C\n"
            "Target: "
        )
        self.assertEqual(prompt, expected_prompt)
        wrapped = wrap_gemma4_turn(prompt)
        self.assertTrue(wrapped.startswith("<bos><|turn>user\n"))
        self.assertTrue(wrapped.endswith("Target: <turn|>\n<|turn>model\n"))
        self.assertEqual(wrapped.count("<bos>"), 1)

    def test_parse_genes_exact_readme_semantics(self) -> None:
        g2i = {"MYC": 0, "TP53": 1, "CDKN1A": 2, "GATA1": 3}
        out = "+cdkn1a -MYC +UNKNOWN -tp53 noise +GATA1 -FAKE"
        up, down = parse_genes(out, g2i)
        self.assertEqual(up, ["CDKN1A", "GATA1"])
        self.assertEqual(down, ["MYC", "TP53"])


class TestCrisprCounterfactuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kg: dict[str, str] = json.loads(
            (ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8")
        )

    def test_c0_c1_c2_c3_invariants_on_canonical_genes(self) -> None:
        for gene in ["MYC", "GATA1", "TP53", "RPL5", "IFNB1"]:
            c0 = build_crispr_perturbation(gene, self.kg, "C0")
            c1 = build_crispr_perturbation(gene, self.kg, "C1")
            c2 = build_crispr_perturbation(gene, self.kg, "C2")
            c3 = build_crispr_perturbation(gene, self.kg, "C3", seed=42)

            # C0 matches exact kg_sentences entry
            self.assertEqual(c0.perturbation_text, f"Gene knockdown: {self.kg[gene].strip()}")
            self.assertGreater(len(c0.mentioned_partners), 5)
            self.assertNotIn(gene, c0.mentioned_partners)

            # C1 is bare symbol
            self.assertEqual(c1.perturbation_text, f"Gene knockdown: {gene}")
            self.assertEqual(c1.mentioned_partners, ())

            # C2 preserves exact graph isomorphism & leaks zero original partner symbols
            self.assertIsNotNone(c2.partner_mapping)
            assert c2.partner_mapping is not None
            self.assertEqual(len(c2.partner_mapping), len(c0.mentioned_partners))
            c0_header, c0_edges = parse_kg_sentence(c0.kg_body)
            c2_header, c2_edges = parse_kg_sentence(c2.kg_body)
            self.assertEqual(c0_header, c2_header)
            self.assertEqual(len(c0_edges), len(c2_edges))
            # Invert mapping and check exact byte-for-byte reconstruction of C0
            inv = {v: k for k, v in c2.partner_mapping.items()}
            reconstructed_lines = [c2_header]
            for s, r, d in c2_edges:
                rs = c2_header if s == c2_header else inv[s]
                rd = c2_header if d == c2_header else inv[d]
                reconstructed_lines.append(f"{rs} {r} {rd}")
            self.assertEqual("\n".join(reconstructed_lines), c0.kg_body)
            # Zero real partner symbols present in C2 tokens
            c2_tokens = set(c2.kg_body.split())
            self.assertEqual(c2_tokens & set(c0.mentioned_partners), set())
            # Exact placeholder format PARTNER_01, PARTNER_02, ...
            self.assertTrue(all(v.startswith("PARTNER_") for v in c2.partner_mapping.values()))

            # C3 keeps true gene on line 0 and uses strictly disjoint donor KG edges
            c3_lines = c3.kg_body.splitlines()
            self.assertEqual(c3_lines[0], gene)
            self.assertIsNotNone(c3.donor_gene)
            assert c3.donor_gene is not None
            self.assertNotEqual(c3.donor_gene, gene)
            self.assertEqual(set(c3.mentioned_partners) & ({gene} | set(c0.mentioned_partners)), set())
            self.assertIn(c3.donor_gene, c3.mentioned_partners)
            # Deterministic across repeated calls
            c3_repeat = build_crispr_perturbation(gene, self.kg, "C3", seed=42)
            self.assertEqual(c3.perturbation_text, c3_repeat.perturbation_text)

    def test_single_word_kg_gene_edge_case(self) -> None:
        single_gene = next(g for g, txt in self.kg.items() if len(txt.strip().splitlines()) == 1)
        c0 = build_crispr_perturbation(single_gene, self.kg, "C0")
        c2 = build_crispr_perturbation(single_gene, self.kg, "C2")
        self.assertEqual(c0.kg_body, single_gene)
        self.assertEqual(c2.kg_body, single_gene)
        self.assertEqual(c0.mentioned_partners, ())

    def test_string_copy_rate(self) -> None:
        partners = ["EP300", "MAX", "TP53", "BIN1"]
        pred = ["MYC", "EP300", "MAX", "GAPDH", "ACTB"]
        metrics = compute_string_copy_rate(pred, partners, target_gene="MYC")
        self.assertEqual(metrics["self_predicted"], 1)
        self.assertEqual(metrics["n_pred_unique"], 4)
        self.assertEqual(metrics["n_kg_partners"], 4)
        self.assertEqual(metrics["n_copied"], 2)
        self.assertAlmostEqual(metrics["copy_precision"], 0.5)
        self.assertAlmostEqual(metrics["copy_recall"], 0.5)


class TestDrugCounterfactuals(unittest.TestCase):
    def test_d0_d1_d2_d3_panobinostat(self) -> None:
        name = "Panobinostat"
        smiles = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
        conc = "0.5 uM"

        d0 = build_drug_perturbation(name, smiles, conc, "D0")
        self.assertEqual(
            d0.perturbation_text,
            "Drug name: Panobinostat\n"
            "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
            "Concentration: 0.5 uM",
        )

        d1 = build_drug_perturbation(name, smiles, conc, "D1")
        self.assertEqual(
            d1.perturbation_text,
            "Drug name: Compound_X\n"
            "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
            "Concentration: 0.5 uM",
        )

        d2 = build_drug_perturbation(name, smiles, conc, "D2", seed=42)
        self.assertIn("Drug name: Panobinostat\n", d2.perturbation_text)
        self.assertIn("\nConcentration: 0.5 uM", d2.perturbation_text)
        self.assertNotEqual(d2.smiles, smiles)
        self.assertIn(d2.smiles, {s for _, s in DECOY_SMILES_POOL})

        d3_auto = build_drug_perturbation(name, smiles, conc, "D3")
        self.assertEqual(d3_auto.concentration, "50 uM")
        self.assertAlmostEqual(d3_auto.concentration_factor, 100.0)

        d3_down = build_drug_perturbation(name, smiles, "5.0 uM", "D3", conc_direction="auto")
        self.assertEqual(d3_down.concentration, "0.05 uM")
        self.assertAlmostEqual(d3_down.concentration_factor, 0.01)

    def test_shift_concentration_units(self) -> None:
        self.assertEqual(shift_concentration("0.05 uM", "up"), ("5 uM", 100.0))
        self.assertEqual(shift_concentration("100 nM", "down"), ("1 nM", 0.01))
        self.assertEqual(shift_concentration("10 uM", "auto"), ("0.1 uM", 0.01))


class TestAnchorCounterfactuals(unittest.TestCase):
    def test_m0_m1_zero_and_m1_shuffle(self) -> None:
        genes = [f"G{i}" for i in range(12)]
        ctrl = np.linspace(0.5, 6.0, 12, dtype=np.float32)
        mean_deltas = {f"G{i}": float(2.0 if i < 6 else -2.0) for i in range(12)}
        baseline = compute_mean_shift_baseline(ctrl, genes, mean_deltas)

        p_m0 = build_prompt_with_anchor("Gene knockdown: MYC", genes, ctrl, baseline, "M0_standard", k=10)
        p_ref = build_prompt("Gene knockdown: MYC", genes, ctrl, baseline, k=10)
        self.assertEqual(p_m0, p_ref)

        p_zero = build_prompt_with_anchor("Gene knockdown: MYC", genes, ctrl, baseline, "M1_zero", k=10)
        src_line = [ln for ln in p_zero.splitlines() if ln.startswith("Source: ")][0]
        mg_line = [ln for ln in p_zero.splitlines() if ln.startswith("Mean Global prediction: ")][0]
        self.assertEqual(
            src_line.removeprefix("Source: "),
            mg_line.removeprefix("Mean Global prediction: "),
        )

        p_shuf1 = build_prompt_with_anchor("Gene knockdown: MYC", genes, ctrl, baseline, "M1_shuffle", k=10, seed=7)
        p_shuf2 = build_prompt_with_anchor("Gene knockdown: MYC", genes, ctrl, baseline, "M1_shuffle", k=10, seed=7)
        self.assertEqual(p_shuf1, p_shuf2)
        mg_m0 = [ln for ln in p_m0.splitlines() if ln.startswith("Mean Global prediction: ")][0].removeprefix("Mean Global prediction: ").split()
        mg_sh = [ln for ln in p_shuf1.splitlines() if ln.startswith("Mean Global prediction: ")][0].removeprefix("Mean Global prediction: ").split()
        self.assertEqual(set(mg_m0), set(mg_sh))
        self.assertEqual(len(mg_m0), len(mg_sh))
        self.assertNotEqual(mg_m0, mg_sh)


if __name__ == "__main__":
    unittest.main()

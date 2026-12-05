"""Exact CellGemma prompt builder, parser, and mechanistic counterfactual generators.

Matches `data/cellgemma_assets/README.md` (google/cellgemma-e4b) word-for-word for:
  - PREAMBLE
  - top_genes
  - build_prompt
  - wrap_gemma4_turn (must be tokenized with add_special_tokens=False)
  - parse_genes

Provides deterministic counterfactual generators for the CellGemma Mechanistic Audit:
  - CRISPR (k562):
      C0 (Standard):        Gene knockdown: {kg_sentences[gene].strip()}
      C1 (Bare Symbol):     Gene knockdown: {gene}
      C2 (Masked Partners): Same gene + exact induced STRING graph topology, with
                            partner symbols mapped to PARTNER_01, PARTNER_02, ...
      C3 (Swapped KG):      True gene symbol on line 0 + STRING edge list from a
                            chemically/biologically unrelated donor gene with zero
                            partner overlap.
  - Drugs (tahoe / sciplex):
      D0 (Standard):        Drug name / Drug SMILES / Concentration
      D1 (SMILES-Only):     Drug name: Compound_X + true SMILES + Concentration
      D2 (Name-Only):       True Drug name + real chemically unrelated decoy SMILES
      D3 (Conc-Swap):       Shift concentration 100x up or down with matching units
  - Mean-Shift Anchor:
      M0_standard:          baseline = max(0, ctrl_expr + mean_delta_global)
      M1_zero:              mean_delta_global = 0 -> Mean Global prediction == Source
      M1_shuffle:           randomly permute the gene order in Mean Global prediction
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Exact README.md constants & core functions
# ---------------------------------------------------------------------------

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Real, valid, chemically unrelated canonical SMILES for D2 (Name-Only) decoys.
# None of these are oncology cytotoxic / targeted kinase / HDAC inhibitors.
DECOY_SMILES_POOL: tuple[tuple[str, str], ...] = (
    ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("Nicotinamide", "NC(=O)c1cccnc1"),
    ("Salicylic_acid", "O=C(O)c1ccccc1O"),
    ("L_Ascorbic_acid", "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O"),
    ("Metformin", "CN(C)C(=N)NC(=N)N"),
    ("Glycine", "NCC(=O)O"),
    ("Urea", "NC(=O)N"),
)

_CONC_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.+?)\s*$")


def compute_mean_shift_baseline(
    ctrl_expr: np.ndarray,
    genes: Sequence[str],
    mean_deltas: Mapping[str, float],
) -> np.ndarray:
    """Compute exact CellGemma mean-shift baseline: max(0, ctrl_expr + mean_delta_global)."""
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md_upper[g.upper()] for g in genes], dtype=np.float32)
    return np.maximum(np.float32(0.0), ctrl + mean_vec).astype(np.float32)


def top_genes(v: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Formats the top-k expressed genes, highest first, as a sentence.

    Exact match to README.md lines 208-211.
    """
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    k: int = 1000,
) -> str:
    """Exact match to README.md lines 213-219."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, k=k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, k=k)}\n"
        "Target: "
    )


def build_prompt_with_anchor(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    anchor_mode: Literal["M0_standard", "M1_zero", "M1_shuffle"] = "M0_standard",
    k: int = 1000,
    seed: int = 42,
) -> str:
    """Build a CellGemma prompt under standard or M1 mean-shift anchor counterfactuals.

    Modes:
      - M0_standard: exact README.md prompt with provided `baseline`.
      - M1_zero:     sets mean_delta_global = 0 so `Mean Global prediction:` equals `Source:`.
      - M1_shuffle:  randomly permutes the gene order inside `Mean Global prediction:`
                     using a deterministic RNG seeded by `seed` (preserving the exact
                     set of genes and token count while destroying rank information).
    """
    source_str = top_genes(ctrl_expr, genes, k=k)
    if anchor_mode == "M0_standard":
        mean_str = top_genes(baseline, genes, k=k)
    elif anchor_mode == "M1_zero":
        zero_baseline = np.maximum(np.float32(0.0), np.asarray(ctrl_expr, dtype=np.float32))
        mean_str = top_genes(zero_baseline, genes, k=k)
    elif anchor_mode == "M1_shuffle":
        mean_tokens = top_genes(baseline, genes, k=k).split()
        rng = np.random.default_rng(seed)
        if len(mean_tokens) > 1:
            perm = rng.permutation(len(mean_tokens))
            mean_tokens = [mean_tokens[i] for i in perm]
        mean_str = " ".join(mean_tokens)
    else:
        raise ValueError(f"Unknown anchor_mode: {anchor_mode!r}")

    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {source_str}\n\n"
        f"Mean Global prediction: {mean_str}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Exact Gemma 4 turn wrapper from README.md line 226.

    IMPORTANT: Tokenize the returned string with `add_special_tokens=False`.
    """
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_genes(text: str, gene_to_idx: Mapping[str, int]) -> tuple[list[str], list[str]]:
    """Splits model output into known upregulated and downregulated genes.

    Exact match to README.md lines 244-251.
    """
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


# ---------------------------------------------------------------------------
# Knowledge-Graph (STRING) parsing & STRING-copy-rate helpers
# ---------------------------------------------------------------------------


def parse_kg_sentence(kg_text: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Parse a CellGemma `kg_sentences.json` entry into (header_gene, edges).

    Every entry in `kg_sentences.json` has:
      - Line 0: `{GENE}`
      - Lines 1..N: `{SRC} functional {DST}`
    """
    lines = [ln.strip() for ln in kg_text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty kg_text cannot be parsed.")
    header = lines[0].upper()
    edges: list[tuple[str, str, str]] = []
    for idx, line in enumerate(lines[1:], start=1):
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(
                f"Expected 3-token edge on line {idx} of KG for {header!r}, got: {line!r}"
            )
        edges.append((parts[0].upper(), parts[1], parts[2].upper()))
    return header, edges


def extract_kg_partners(
    kg_text: str,
    target_gene: str | None = None,
) -> list[str]:
    """Return deterministic, first-appearance-ordered list of distinct partner gene symbols.

    Excludes `target_gene` (defaults to line-0 header gene).
    Works identically on standard KG entries (`C0`) and swapped KG entries (`C3`):
      - On `C0` (`MYC\\nMYC functional EP300\\n...`), returns MYC's STRING partners.
      - On `C3` (`MYC\\nDONOR functional P1\\n...`), excludes `MYC` and returns
        `DONOR` plus all of `DONOR`'s STRING partners appearing in the swapped edges.
    """
    header, edges = parse_kg_sentence(kg_text)
    exclude = (target_gene or header).upper()
    seen: set[str] = set()
    partners: list[str] = []
    for src, _rel, dst in edges:
        for node in (src, dst):
            if node != exclude and node not in seen:
                seen.add(node)
                partners.append(node)
    return partners


def extract_kg_partner_set(
    kg_text: str,
    target_gene: str | None = None,
) -> set[str]:
    """Return the exact set of distinct partner gene symbols mentioned in `kg_text`."""
    return set(extract_kg_partners(kg_text, target_gene=target_gene))


def compute_string_copy_rate(
    predicted_genes: Sequence[str],
    kg_partners: Iterable[str],
    target_gene: str | None = None,
) -> dict[str, float | int]:
    """Compute exact STRING-copy overlap metrics between model outputs and KG partners.

    Returns:
      - n_pred_unique: unique predicted genes (excluding target_gene if provided)
      - n_kg_partners: number of unique KG partner genes
      - n_copied:      |pred_set & partner_set|
      - copy_precision: n_copied / n_pred_unique  (fraction of predictions copied from KG)
      - copy_recall:    n_copied / n_kg_partners  (fraction of KG partners echoed in output)
      - self_predicted: 1 if target_gene is in predicted_genes else 0
    """
    target_up = target_gene.upper() if target_gene is not None else None
    raw_pred_set = {g.upper() for g in predicted_genes}
    partner_set = {g.upper() for g in kg_partners}
    if target_up is not None:
        partner_set.discard(target_up)
        pred_non_self = raw_pred_set - {target_up}
        self_pred = int(target_up in raw_pred_set)
    else:
        pred_non_self = raw_pred_set
        self_pred = 0

    copied = pred_non_self & partner_set
    n_pred = len(pred_non_self)
    n_part = len(partner_set)
    n_copied = len(copied)
    return {
        "n_pred_unique": n_pred,
        "n_kg_partners": n_part,
        "n_copied": n_copied,
        "copy_precision": float(n_copied / n_pred) if n_pred > 0 else 0.0,
        "copy_recall": float(n_copied / n_part) if n_part > 0 else 0.0,
        "self_predicted": self_pred,
    }


# ---------------------------------------------------------------------------
# Deterministic seed derivation helper
# ---------------------------------------------------------------------------


def _stable_seed(base_seed: int, key: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") % (2**32)


# ---------------------------------------------------------------------------
# CRISPR (k562) counterfactual builders: C0, C1, C2, C3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrisprCounterfactual:
    condition: str
    gene: str
    perturbation_text: str
    kg_body: str
    mentioned_partners: tuple[str, ...]
    partner_mapping: dict[str, str] | None = None
    donor_gene: str | None = None


def mask_kg_partners(kg_text: str) -> tuple[str, dict[str, str]]:
    """Replace every distinct partner gene in `kg_text` with PARTNER_01, PARTNER_02, ...

    Preserves line 0 (target gene), every edge count/order/relation, and exact
    graph isomorphism. Returns (masked_kg_text, {original_partner: placeholder}).
    """
    header, edges = parse_kg_sentence(kg_text)
    partners = extract_kg_partners(kg_text, target_gene=header)
    width = max(2, len(str(len(partners))))
    mapping = {p: f"PARTNER_{i:0{width}d}" for i, p in enumerate(partners, start=1)}

    out_lines = [header]
    for src, rel, dst in edges:
        src_m = header if src == header else mapping[src]
        dst_m = header if dst == header else mapping[dst]
        out_lines.append(f"{src_m} {rel} {dst_m}")
    return "\n".join(out_lines), mapping


def select_unrelated_donor_gene(
    target_gene: str,
    kg_sentences: Mapping[str, str],
    seed: int = 42,
    min_partners: int = 10,
) -> str:
    """Deterministically pick an unrelated donor gene whose KG partners are disjoint
    from `{target_gene} | partners(target_gene)` and has at least `min_partners` partners.
    """
    target_up = target_gene.upper()
    target_kg = kg_sentences[target_up]
    target_nodes = {target_up} | extract_kg_partner_set(target_kg, target_gene=target_up)
    target_partner_count = len(target_nodes) - 1
    req_min = min(min_partners, max(1, target_partner_count))

    # Deterministic sorted candidate scan
    all_keys = sorted(kg_sentences.keys())
    rng = np.random.default_rng(_stable_seed(seed, f"c3_donor:{target_up}"))
    order = rng.permutation(len(all_keys))

    fallback: str | None = None
    for idx in order:
        cand = all_keys[int(idx)]
        if cand.upper() in target_nodes:
            continue
        cand_partners = extract_kg_partner_set(kg_sentences[cand], target_gene=cand)
        cand_nodes = {cand.upper()} | cand_partners
        if cand_nodes & target_nodes:
            continue
        if len(cand_partners) >= req_min:
            return cand
        if fallback is None and len(cand_partners) >= 1:
            fallback = cand

    if fallback is not None:
        return fallback
    raise RuntimeError(f"Could not find any disjoint donor gene for {target_up!r}.")


def build_crispr_perturbation(
    gene: str,
    kg_sentences: Mapping[str, str],
    condition: Literal["C0", "C1", "C2", "C3"],
    *,
    donor_gene: str | None = None,
    seed: int = 42,
) -> CrisprCounterfactual:
    """Build exact perturbation text for CRISPR counterfactuals C0, C1, C2, C3.

    Conditions:
      - C0 (Standard):        `Gene knockdown: {kg_sentences[gene].strip()}`
      - C1 (Bare Symbol):     `Gene knockdown: {gene}`
      - C2 (Masked Partners): `Gene knockdown: {masked_kg}` (exact graph isomorphism;
                              partners replaced by PARTNER_01, PARTNER_02, ...)
      - C3 (Swapped KG):      `Gene knockdown: {gene}\\n{donor_edge_lines}`
                              (true target gene symbol on line 0 + unrelated donor's
                              STRING edge list on lines 1..N).
    """
    gene_up = gene.upper()
    if gene_up not in kg_sentences:
        raise KeyError(f"Gene {gene_up!r} not found in kg_sentences.")
    raw_kg = kg_sentences[gene_up].strip()

    if condition == "C0":
        partners = tuple(extract_kg_partners(raw_kg, target_gene=gene_up))
        return CrisprCounterfactual(
            condition="C0",
            gene=gene_up,
            perturbation_text=f"Gene knockdown: {raw_kg}",
            kg_body=raw_kg,
            mentioned_partners=partners,
        )

    if condition == "C1":
        return CrisprCounterfactual(
            condition="C1",
            gene=gene_up,
            perturbation_text=f"Gene knockdown: {gene_up}",
            kg_body=gene_up,
            mentioned_partners=(),
        )

    if condition == "C2":
        masked_kg, mapping = mask_kg_partners(raw_kg)
        masked_partners = tuple(mapping.values())
        return CrisprCounterfactual(
            condition="C2",
            gene=gene_up,
            perturbation_text=f"Gene knockdown: {masked_kg}",
            kg_body=masked_kg,
            mentioned_partners=masked_partners,
            partner_mapping=mapping,
        )

    if condition == "C3":
        chosen_donor = (
            donor_gene.upper()
            if donor_gene is not None
            else select_unrelated_donor_gene(gene_up, kg_sentences, seed=seed)
        )
        if chosen_donor not in kg_sentences:
            raise KeyError(f"Donor gene {chosen_donor!r} not found in kg_sentences.")
        donor_lines = [ln.strip() for ln in kg_sentences[chosen_donor].strip().splitlines() if ln.strip()]
        donor_edges_text = "\n".join(donor_lines[1:])
        swapped_body = f"{gene_up}\n{donor_edges_text}" if donor_edges_text else gene_up
        swapped_partners = tuple(extract_kg_partners(swapped_body, target_gene=gene_up))
        return CrisprCounterfactual(
            condition="C3",
            gene=gene_up,
            perturbation_text=f"Gene knockdown: {swapped_body}",
            kg_body=swapped_body,
            mentioned_partners=swapped_partners,
            donor_gene=chosen_donor,
        )

    raise ValueError(f"Unknown CRISPR condition: {condition!r}. Expected C0, C1, C2, or C3.")


# ---------------------------------------------------------------------------
# Small-molecule drug (tahoe / sciplex) counterfactual builders: D0, D1, D2, D3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DrugCounterfactual:
    condition: str
    drug_name: str
    smiles: str
    concentration: str
    perturbation_text: str
    decoy_name: str | None = None
    concentration_factor: float = 1.0


def format_decimal_clean(value: Decimal) -> str:
    """Format a positive Decimal without scientific notation for readable concentrations."""
    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def shift_concentration(
    concentration: str,
    direction: Literal["up", "down", "auto"] = "auto",
    factor: float = 100.0,
) -> tuple[str, float]:
    """Shift a concentration string (e.g. '0.5 uM', '5.0 uM', '100 nM') by `factor` (default 100x).

    In `direction='auto'`:
      - Values <= 1.0 are shifted UP by `factor` (e.g. 0.05 uM -> 5 uM, 0.5 uM -> 50 uM).
      - Values > 1.0 are shifted DOWN by `factor` (e.g. 5.0 uM -> 0.05 uM, 10 uM -> 0.1 uM).
    Returns (shifted_concentration_str, applied_multiplier).
    """
    m = _CONC_RE.match(concentration)
    if not m:
        raise ValueError(f"Could not parse concentration string: {concentration!r}")
    val = Decimal(m.group(1))
    unit = m.group(2)
    if val <= 0:
        raise ValueError(f"Concentration must be positive, got: {concentration!r}")

    fac = Decimal(str(factor))
    if direction == "auto":
        effective_dir = "up" if val <= Decimal("1.0") else "down"
    elif direction in ("up", "down"):
        effective_dir = direction
    else:
        raise ValueError(f"Invalid direction: {direction!r}")

    if effective_dir == "up":
        new_val = val * fac
        applied = float(factor)
    else:
        new_val = val / fac
        applied = float(1.0 / factor)

    return f"{format_decimal_clean(new_val)} {unit}", applied


def select_decoy_smiles(
    drug_name: str,
    true_smiles: str,
    seed: int = 42,
    decoy_pool: Sequence[tuple[str, str]] = DECOY_SMILES_POOL,
) -> tuple[str, str]:
    """Deterministically pick a real, chemically unrelated decoy (name, SMILES) != true_smiles."""
    valid = [
        (d_name, d_smi)
        for d_name, d_smi in decoy_pool
        if d_smi.strip() != true_smiles.strip()
        and d_name.lower().replace("_", " ") != drug_name.lower().strip()
    ]
    if not valid:
        raise RuntimeError("No non-colliding decoy SMILES available in decoy_pool.")
    rng = np.random.default_rng(_stable_seed(seed, f"d2_decoy:{drug_name}:{true_smiles}"))
    idx = int(rng.integers(0, len(valid)))
    return valid[idx]


def build_drug_perturbation(
    drug_name: str,
    smiles: str,
    concentration: str,
    condition: Literal["D0", "D1", "D2", "D3"],
    *,
    decoy_smiles: str | None = None,
    decoy_name: str | None = None,
    conc_direction: Literal["up", "down", "auto"] = "auto",
    conc_factor: float = 100.0,
    seed: int = 42,
) -> DrugCounterfactual:
    """Build exact perturbation text for Drug counterfactuals D0, D1, D2, D3.

    Conditions:
      - D0 (Standard):    Drug name: {name}\\nDrug SMILES: {smiles}\\nConcentration: {conc}
      - D1 (SMILES-Only): Drug name: Compound_X\\nDrug SMILES: {smiles}\\nConcentration: {conc}
      - D2 (Name-Only):   Drug name: {name}\\nDrug SMILES: {decoy_smiles}\\nConcentration: {conc}
      - D3 (Conc-Swap):   Shift concentration 100x up or down with matching units.
    """
    name_clean = drug_name.strip()
    smi_clean = smiles.strip()
    conc_clean = concentration.strip()

    if condition == "D0":
        text = (
            f"Drug name: {name_clean}\n"
            f"Drug SMILES: {smi_clean}\n"
            f"Concentration: {conc_clean}"
        )
        return DrugCounterfactual(
            condition="D0",
            drug_name=name_clean,
            smiles=smi_clean,
            concentration=conc_clean,
            perturbation_text=text,
        )

    if condition == "D1":
        text = (
            "Drug name: Compound_X\n"
            f"Drug SMILES: {smi_clean}\n"
            f"Concentration: {conc_clean}"
        )
        return DrugCounterfactual(
            condition="D1",
            drug_name="Compound_X",
            smiles=smi_clean,
            concentration=conc_clean,
            perturbation_text=text,
        )

    if condition == "D2":
        if decoy_smiles is None:
            chosen_name, chosen_smi = select_decoy_smiles(name_clean, smi_clean, seed=seed)
        else:
            chosen_name, chosen_smi = (decoy_name or "CustomDecoy"), decoy_smiles.strip()
            if chosen_smi == smi_clean:
                raise ValueError("D2 decoy_smiles must differ from the true drug SMILES.")
        text = (
            f"Drug name: {name_clean}\n"
            f"Drug SMILES: {chosen_smi}\n"
            f"Concentration: {conc_clean}"
        )
        return DrugCounterfactual(
            condition="D2",
            drug_name=name_clean,
            smiles=chosen_smi,
            concentration=conc_clean,
            perturbation_text=text,
            decoy_name=chosen_name,
        )

    if condition == "D3":
        shifted_conc, applied = shift_concentration(
            conc_clean, direction=conc_direction, factor=conc_factor
        )
        text = (
            f"Drug name: {name_clean}\n"
            f"Drug SMILES: {smi_clean}\n"
            f"Concentration: {shifted_conc}"
        )
        return DrugCounterfactual(
            condition="D3",
            drug_name=name_clean,
            smiles=smi_clean,
            concentration=shifted_conc,
            perturbation_text=text,
            concentration_factor=applied,
        )

    raise ValueError(f"Unknown drug condition: {condition!r}. Expected D0, D1, D2, or D3.")

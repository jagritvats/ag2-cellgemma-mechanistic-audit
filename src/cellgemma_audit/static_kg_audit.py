"""Phase 0 Step 1: Static leakage and structure audit of CellGemma's kg_sentences.json
and all 13 pretrained ExpressionDecoder mean_delta_global.json vocabularies.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")
OUT_DIR = Path(r"D:\dev\research\ag2_cellgemma\results\cellgemma_phase0")

# Canonical 30 K562 CRISPRi TFs / essential regulators commonly profiled in Replogle/Nadig K562
CANONICAL_K562_GENES = [
    "MYC", "GATA1", "GATA2", "SPI1", "TP53", "STAT5A", "STAT5B", "NFKB1",
    "RELA", "MAX", "JUN", "FOS", "E2F1", "RB1", "BRD4", "EP300", "MED12",
    "POLR2A", "RPL5", "RPS6", "HSPA5", "DDIT3", "ATF4", "XBP1", "HIF1A",
    "KLF1", "TAL1", "LMO2", "NFE2", "BCR",
]

# Canonical cytokines including IFNB1 (for Pilot 1 Phase 2 cross-check)
CANONICAL_CYTOKINES = ["IFNB1", "IFNG", "IFNA1", "IFNA2", "TNF", "IL1B", "IL6", "IL4", "IL10", "TGFB1"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Inspect all decoders
    decoders_dir = ASSETS_DIR / "decoders"
    decoder_rows = []
    decoder_vocabs: dict[str, set[str]] = {}
    for d in sorted(decoders_dir.iterdir()):
        if not d.is_dir():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        md = json.loads((d / "mean_delta_global.json").read_text(encoding="utf-8"))
        vals = np.array(list(md.values()), dtype=np.float64)
        vocab = {k.upper() for k in md.keys()}
        decoder_vocabs[d.name] = vocab
        decoder_rows.append(
            {
                "decoder": d.name,
                "n_genes": len(md),
                "input_dim": cfg["input_dim"],
                "hidden_dims": str(cfg["hidden_dims"]),
                "mean_delta_min": float(vals.min()),
                "mean_delta_median": float(np.median(vals)),
                "mean_delta_max": float(vals.max()),
                "mean_delta_std": float(vals.std()),
                "frac_nonzero": float((vals != 0).mean()),
                "frac_pos": float((vals > 0).mean()),
                "frac_neg": float((vals < 0).mean()),
            }
        )
    df_dec = pd.DataFrame(decoder_rows)
    df_dec.to_csv(OUT_DIR / "decoders_summary.csv", index=False)
    print("=== Decoders Summary ===")
    print(df_dec.to_string(index=False))

    # Build master human gene-symbol set from union of all decoders + kg keys
    kg: dict[str, str] = json.loads((ASSETS_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    k562_vocab = decoder_vocabs["k562"]
    all_gene_vocab = set().union(*decoder_vocabs.values()) | {k.upper() for k in kg.keys()}
    # Exclude short/common English words that happen to collide with HGNC symbols for conservative audit
    english_stopwords = {
        "A", "AN", "AND", "ARE", "AS", "AT", "BE", "BY", "FOR", "FROM", "HAS", "HAVE",
        "IN", "IS", "IT", "ITS", "OF", "ON", "OR", "THAT", "THE", "TO", "WAS", "WITH",
        "CELL", "GENE", "SET", "CAT", "MAP", "ACT", "MET", "KIT", "BAD", "MAX", "JUN",
        "FOS", "KEY", "IMPACT", "MASS", "CAST", "REST", "BEST", "FAST", "LAST", "MOST",
        "STEP", "TYPE", "ROLE", "MIND", "KIND", "FIND", "BIND", "MARK", "MASK", "RANK",
        "CAGE", "CAPS", "CARS", "CASK", "CLIP", "CLOCK", "COIL", "COMP", "COPE", "CORO",
        "DOCK", "DOOR", "DRAG", "EDGE", "FATE", "FUSE", "GASP", "GLUE", "GRIP", "HAND",
        "HEAR", "HELP", "HIDE", "HINT", "HOOK", "HOPE", "IDEA", "LACE", "LAMP", "LATE",
        "LIME", "LINE", "LINK", "LIVE", "LOCK", "LOOP", "LUNG", "MALT", "MARE", "MINT",
        "MIST", "MODE", "MOLE", "MORN", "NAIL", "NAME", "NAPE", "NEAR", "NEAT", "NEST",
        "NICK", "NODE", "NOSE", "NOTE", "OPEN", "PACE", "PACK", "PAGE", "PAIR", "PALE",
        "PALM", "PARK", "PART", "PASS", "PAST", "PATH", "PEAK", "PEAR", "PEEL", "PICK",
        "PILE", "PINE", "PINK", "PIPE", "PLAN", "PLAY", "PLOT", "PLUG", "PLUS", "POLE",
        "POLL", "POND", "POOL", "PORE", "PORT", "POSE", "POST", "POUR", "PREP", "PROD",
        "PROP", "PULL", "PUMP", "PURE", "PUSH", "RACE", "RACK", "RAGE", "RAID", "RAIL",
        "RAIN", "RAKE", "RAMP", "RANG", "RARE", "RASH", "RATE", "READ", "REAL", "REAP",
        "REAR", "REED", "REEF", "REEL", "REIN", "RELY", "RENT", "RICE", "RICH", "RIDE",
        "RIFT", "RING", "RIPE", "RISE", "RISK", "ROAD", "ROAM", "ROAR", "ROBE", "ROCK",
        "RODE", "ROOF", "ROOK", "ROOM", "ROOT", "ROPE", "ROSE", "ROSY", "ROUT", "RUDE",
        "RUIN", "RULE", "RUSH", "RUST", "SAFE", "SAGE", "SAID", "SAIL", "SAKE", "SALE",
        "SALT", "SAME", "SAND", "SANE", "SANG", "SANK", "SAVE", "SCAN", "SCAR", "SEAL",
        "SEAM", "SEAR", "SEAT", "SECT", "SEED", "SEEK", "SEEM", "SEEN", "SELF", "SELL",
        "SEND", "SENT", "SEPT", "SHED", "SHIN", "SHIP", "SHOE", "SHOP", "SHOT", "SHOW",
        "SHUT", "SICK", "SIDE", "SIFT", "SIGH", "SIGN", "SILK", "SILL", "SILT", "SING",
        "SINK", "SITE", "SIZE", "SKIM", "SKIN", "SKIP", "SLAB", "SLAG", "SLAM", "SLAP",
        "SLAT", "SLED", "SLID", "SLIM", "SLIP", "SLIT", "SLOP", "SLOT", "SLOW", "SLUG",
        "SLUM", "SNAP", "SNIP", "SNOW", "SNUG", "SOAK", "SOAP", "SOAR", "SOCK", "SODA",
        "SOFA", "SOFT", "SOIL", "SOLD", "SOLE", "SOME", "SONG", "SOON", "SOOT", "SORE",
        "SORT", "SOUL", "SOUR", "SPAN", "SPAR", "SPEC", "SPED", "SPIN", "SPIT", "SPOT",
        "SPUN", "SPUR", "STAB", "STAG", "STAR", "STAY", "STEM", "STIR", "STOP", "STOW",
        "STUB", "STUD", "STUN", "SUCH", "SUIT", "SULK", "SUNG", "SUNK", "SURE", "SURF",
        "SWAB", "SWAG", "SWAM", "SWAN", "SWAP", "SWAT", "SWAY", "SWIM", "SWUM", "TACK",
        "TACT", "TAIL", "TAKE", "TALE", "TALK", "TALL", "TAME", "TANG", "TANK", "TAPE",
        "TARE", "TARN", "TARP", "TART", "TASK", "TAUT", "TAXI", "TEAK", "TEAL", "TEAM",
        "TEAR", "TECH", "TEEM", "TEEN", "TELL", "TEMP", "TEND", "TENT", "TERM", "TEST",
        "TEXT", "THAN", "THAT", "THAW", "THEM", "THEN", "THEY", "THIN", "THIS", "THOU",
        "THUD", "THUG", "THUS", "TICK", "TIDE", "TIDY", "TIED", "TIER", "TILE", "TILL",
        "TILT", "TIME", "TINE", "TING", "TINT", "TINY", "TIRE", "TOAD", "TOED", "TOFF",
        "TOGA", "TOIL", "TOLD", "TOLL", "TOMB", "TOME", "TONE", "TONG", "TONY", "TOOK",
        "TOOL", "TOOT", "TOPS", "TORE", "TORN", "TORT", "TOSS", "TOTE", "TOUR", "TOUT",
        "TOWN", "TRAM", "TRAP", "TRAY", "TREE", "TREK", "TRIM", "TRIO", "TRIP", "TROD",
        "TROT", "TRUE", "TSAR", "TUBA", "TUBE", "TUCK", "TUFT", "TUNA", "TUNE", "TURF",
        "TURN", "TUSK", "TUTU", "TWIG", "TWIN", "TWIT", "TYKE", "UGLY", "ULNA", "UNDO",
        "UNIT", "UNTO", "UPON", "URGE", "USED", "USER", "VAIN", "VALE", "VAMP", "VANE",
        "VARY", "VASE", "VAST", "VEAL", "VEER", "VEIL", "VEIN", "VEND", "VENT", "VERB",
        "VERY", "VEST", "VETO", "VIAL", "VIBE", "VICE", "VIEW", "VILE", "VINE", "VISA",
        "VISE", "VOID", "VOLT", "VOTE", "WADE", "WAFT", "WAGE", "WAIF", "WAIL", "WAIT",
        "WAKE", "WALK", "WALL", "WAND", "WANE", "WANT", "WARD", "WARE", "WARM", "WARN",
        "WARP", "WART", "WARY", "WASH", "WASP", "WATT", "WAVE", "WAVY", "WAXY", "WEAK",
        "WEAL", "WEAN", "WEAR", "WEED", "WEEK", "WEEP", "WELD", "WELL", "WELT", "WENT",
        "WEPT", "WERE", "WEST", "WHAT", "WHEN", "WHET", "WHEW", "WHEY", "WHIG", "WHIM",
        "WHIP", "WHIR", "WHIT", "WHIZ", "WHOM", "WICK", "WIDE", "WIFE", "WILD", "WILE",
        "WILL", "WILT", "WILY", "WIMP", "WIND", "WINE", "WING", "WINK", "WIPE", "WIRE",
        "WIRY", "WISE", "WISH", "WISP", "WITH", "WITS", "WOKE", "WOLF", "WOMB", "WONT",
        "WOOD", "WOOF", "WOOL", "WORD", "WORE", "WORK", "WORM", "WORN", "WOVE", "WRAP",
        "WREN", "WRIT", "YACK", "YANK", "YARD", "YARN", "YAWL", "YAWN", "YEAR", "YELL",
        "YELP", "YETI", "YOGA", "YOGI", "YOKE", "YOLK", "YORE", "YOUR", "YOWL", "YULE",
        "ZEAL", "ZERO", "ZEST", "ZINC", "ZINE", "ZING", "ZONE", "ZOOM",
    }
    # Better: match strictly uppercase tokens [A-Z][A-Z0-9-]{1,} in text (gene symbols in KG sentences are ALL CAPS)
    token_re = re.compile(r"\b[A-Z][A-Z0-9-]{1,15}\b")

    print(f"\n=== kg_sentences.json Overview ===")
    print(f"Total keys: {len(kg)}")
    sample_keys = list(kg.keys())[:3]
    for sk in sample_keys:
        print(f"\n--- Sample [{sk}] (len={len(kg[sk])} chars) ---")
        print(kg[sk][:600])

    # Audit every entry in kg_sentences.json
    rows = []
    partner_counts = []
    # Also inspect structural patterns (sentences/templates)
    prefix_counter = Counter()
    for gene, text in kg.items():
        g_up = gene.upper()
        words = text.split()
        raw_upper_tokens = set(token_re.findall(text))
        # Intersect with all_gene_vocab and k562_vocab, excluding self and common acronyms/stopwords
        gene_mentions_all = (raw_upper_tokens & all_gene_vocab) - {g_up} - english_stopwords
        gene_mentions_k562 = (raw_upper_tokens & k562_vocab) - {g_up} - english_stopwords
        # Capture first 6 words to see template regularity
        prefix_counter[" ".join(words[:6])] += 1
        rows.append(
            {
                "gene": g_up,
                "char_len": len(text),
                "word_len": len(words),
                "approx_tokens": int(round(len(words) * 1.35)),
                "self_mentioned": g_up in raw_upper_tokens,
                "n_other_genes_all": len(gene_mentions_all),
                "n_other_genes_k562": len(gene_mentions_k562),
                "in_k562_vocab": g_up in k562_vocab,
                "in_parse_vocab": g_up in decoder_vocabs["parse"],
            }
        )
        partner_counts.append(len(gene_mentions_k562))

    df_kg = pd.DataFrame(rows)
    df_kg.to_parquet(OUT_DIR / "kg_sentences_audit.parquet", index=False)

    summary = {
        "n_kg_entries": int(len(df_kg)),
        "char_len_quantiles": df_kg["char_len"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).to_dict(),
        "word_len_quantiles": df_kg["word_len"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).to_dict(),
        "n_other_genes_all_quantiles": df_kg["n_other_genes_all"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).to_dict(),
        "n_other_genes_k562_quantiles": df_kg["n_other_genes_k562"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).to_dict(),
        "mean_other_genes_all": float(df_kg["n_other_genes_all"].mean()),
        "mean_other_genes_k562": float(df_kg["n_other_genes_k562"].mean()),
        "frac_with_ge1_partner": float((df_kg["n_other_genes_all"] >= 1).mean()),
        "frac_with_ge5_partners": float((df_kg["n_other_genes_all"] >= 5).mean()),
        "frac_with_ge20_partners": float((df_kg["n_other_genes_all"] >= 20).mean()),
        "frac_in_k562_vocab": float(df_kg["in_k562_vocab"].mean()),
        "k562_vocab_covered_by_kg": float(len(k562_vocab & set(df_kg["gene"])) / len(k562_vocab)),
    }
    (OUT_DIR / "kg_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== kg_sentences.json Quantiles & Gene-Mention Leakage Surface ===")
    print(json.dumps(summary, indent=2))

    # Inspect canonical K562 genes and cytokines
    print("\n=== Canonical 30 K562 CRISPRi Target Genes in kg_sentences.json ===")
    sub_k562 = df_kg[df_kg["gene"].isin(CANONICAL_K562_GENES)].sort_values("n_other_genes_k562", ascending=False)
    print(sub_k562.to_string(index=False))

    print("\n=== Canonical Cytokines in kg_sentences.json ===")
    sub_cyto = df_kg[df_kg["gene"].isin(CANONICAL_CYTOKINES)].sort_values("n_other_genes_all", ascending=False)
    print(sub_cyto.to_string(index=False))

    # Print exact IFNB1 and MYC entries for inspection
    for g in ["IFNB1", "MYC", "GATA1"]:
        if g in kg:
            print(f"\n=== Exact kg_sentences['{g}'] ===")
            print(kg[g][:1200])
            if len(kg[g]) > 1200:
                print(f"... [truncated, total {len(kg[g])} chars]")


if __name__ == "__main__":
    main()

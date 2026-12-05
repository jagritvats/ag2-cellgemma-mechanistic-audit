"""Download controls_sample.json from google/cellgemma-e4b and inspect normalization/scale."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

REPO_ID = "google/cellgemma-e4b"
HF_CACHE = Path(os.environ.get("HF_HOME", r"E:\research\hf_cache"))
OUT_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")


def main() -> None:
    os.environ["HF_HOME"] = str(HF_CACHE)
    local_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename="controls_sample.json",
            repo_type="model",
            cache_dir=str(HF_CACHE / "hub"),
        )
    )
    dest = OUT_DIR / "controls_sample.json"
    shutil.copy2(local_path, dest)
    print(f"Saved controls_sample.json ({dest.stat().st_size / 1e6:.2f} MB)")

    data = json.loads(dest.read_text(encoding="utf-8"))
    print("Datasets in controls_sample.json:", list(data.keys()))
    for name, block in data.items():
        genes = block["genes"]
        cells = block["cells"]
        expr0 = np.array(cells[0]["expression"], dtype=np.float64)
        expm1_sum = float(np.expm1(expr0).sum())
        exp2m1_sum = float((np.power(2.0, expr0) - 1.0).sum())
        meta_keys = [k for k in cells[0].keys() if k != "expression"]
        meta_preview = {k: cells[0][k] for k in meta_keys}
        print(
            f"  {name:12s}: n_genes={len(genes):5d}, n_cells={len(cells):2d}, "
            f"min={expr0.min():.4f}, max={expr0.max():.4f}, nonzero={(expr0>0).sum():5d}, "
            f"sum(expm1)={expm1_sum:10.1f}, sum(2^x-1)={exp2m1_sum:10.1f}, meta={meta_preview}"
        )


if __name__ == "__main__":
    main()

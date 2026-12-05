"""Download non-weight assets from google/cellgemma-e4b on Hugging Face.

Downloads README.md, kg_sentences.json, and decoders/*/config.json + mean_delta_global.json
into the local HF cache and copies lightweight JSON/MD files into data/cellgemma_assets/
so downstream sandboxed analysis scripts can read them directly.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "google/cellgemma-e4b"
HF_CACHE = Path(os.environ.get("HF_HOME", r"E:\research\hf_cache"))
OUT_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")


def main() -> None:
    os.environ["HF_HOME"] = str(HF_CACHE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    files = api.list_repo_files(repo_id=REPO_ID, repo_type="model")
    (OUT_DIR / "repo_files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    print(f"Found {len(files)} files in {REPO_ID}:")
    for f in files:
        print(f"  {f}")

    # Download README.md, kg_sentences.json, and all decoder JSON configs & mean_delta_global.json
    targets = [
        f
        for f in files
        if f in {"README.md", "kg_sentences.json", "config.json", "tokenizer_config.json"}
        or (f.startswith("decoders/") and f.endswith(".json"))
    ]
    print(f"\nDownloading {len(targets)} metadata/asset files...")
    for rel in targets:
        local_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=rel,
                repo_type="model",
                cache_dir=str(HF_CACHE / "hub"),
            )
        )
        dest = OUT_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  saved {rel} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

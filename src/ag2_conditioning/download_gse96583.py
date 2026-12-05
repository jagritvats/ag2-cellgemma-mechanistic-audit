"""Download raw GEO supplementary files for Kang et al. 2018 GSE96583 batch 2."""
from __future__ import annotations

from pathlib import Path
import requests

DATA_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\gse96583")

GEO_FILES = [
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.total.tsne.df.tsv.gz",
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.genes.tsv.gz",
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_barcodes.tsv.gz",
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_2.1.mtx.gz",
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_barcodes.tsv.gz",
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_2.2.mtx.gz",
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for url in GEO_FILES:
        fname = url.rsplit("/", 1)[-1]
        dest = DATA_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[cached] {fname} ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        print(f"[downloading] {url}")
        resp = requests.get(url, stream=True, timeout=120)
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
        print(f"[saved] {fname} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

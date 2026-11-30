"""Download only two official CSVs, pinned to a revision and checked by SHA256."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'ac33c8d5d74b06062bb3de571ff14d47314eb27e'
FILES = [
    ('metadata_large_gene2vec_subset.csv', 'metadata', 'e74e516d3189a009761b3a0bf8f0286040e99fc18cb22a60b1597a793da1618d'),
    ('cpg0000_combined_embeddings.csv', 'embeddings', 'd6950ffc945700e5317fcce26869cf03c6b11924e01eec25eb5baa25e24b447f'),
]
for name, folder, checksum in FILES:
    dest = ROOT / 'data' / folder / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == checksum:
        print('Verified existing:', name)
        continue
    url = f'https://huggingface.co/suyc21/CellFlux/resolve/{REVISION}/data/cpg0000/{name}'
    with urlopen(url, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise RuntimeError(f'Checksum mismatch: {name}')
    dest.write_bytes(content)
    print('Downloaded and verified:', name)

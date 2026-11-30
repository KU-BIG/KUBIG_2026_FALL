"""Fetch version-pinned upstream sources without installing or running model code."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lock = json.loads((ROOT / 'reports/source_lock.json').read_text())
for name, source in lock['repositories'].items():
    dest = ROOT / 'upstream' / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', source['url'], str(dest)], check=True)
        subprocess.run(['git', '-C', str(dest), 'checkout', '--detach', source['commit']], check=True)
    actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != source['commit']:
        raise RuntimeError(f'{name}: existing checkout differs from source_lock.json; left unchanged')
    print(f'Verified {name}: {actual}')
for folder in ['configs', 'data/metadata', 'data/embeddings', 'data/images', 'checkpoints']:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)

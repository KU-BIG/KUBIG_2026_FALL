"""여러 스크립트가 같이 쓰는 작은 도구들."""
import json
from pathlib import Path


def read_jsonl(p):
    """BOM이 있어도 읽히는 jsonl 리더 (대회 제공 라벨 파일이 utf-8-sig)."""
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def read_labels(path):
    """{file_id: 'real'|'fake'}"""
    return {r["file_id"]: r["label"].lower() for r in read_jsonl(path)}

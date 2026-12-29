"""Evidence(설명 텍스트) 비교 실험의 공통 도구: 라벨 읽기, BERTScore, 최종 점수식.

최종 점수식 = 클래스별 평균 BERTScore F1을 real/fake에서 구해 평균 (판정이 맞다고 가정한 Evidence 점수).
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl  # noqa: E402


def evidence_text(t):
    """<Evidence>…</Evidence> 안쪽만 꺼내고 태그를 지워 한 줄 텍스트로."""
    m = re.search(r"<Evidence>(.*?)</Evidence>", t, re.I | re.S)
    t = m.group(1) if m else t
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class EvidenceData:
    def __init__(self, labels_dir, device="cuda", batch_size=64):
        from bert_score import BERTScorer
        labels_dir = Path(labels_dir)
        self.train = read_jsonl(labels_dir / "train_labels.jsonl")
        self.dev = read_jsonl(labels_dir / "dev_labels.jsonl")
        self.scorer = BERTScorer(lang="en", device=device, batch_size=batch_size)
        self.tr_txt = [evidence_text(r["explanation"]) for r in self.train]
        self.tr_lab = np.array([r["label"] for r in self.train])
        self.dv_txt = [evidence_text(r["explanation"]) for r in self.dev]
        self.dv_lab = [r["label"] for r in self.dev]

    def f1(self, cands, refs):
        return self.scorer.score(cands, refs)[2].cpu().numpy()

    def final_score(self, chosen, refs=None, labels=None):
        refs = self.dv_txt if refs is None else refs
        labels = np.array(self.dv_lab if labels is None else labels)
        s = self.f1(chosen, refs)
        return 100 * np.mean([s[labels == c].mean() for c in ("real", "fake")])

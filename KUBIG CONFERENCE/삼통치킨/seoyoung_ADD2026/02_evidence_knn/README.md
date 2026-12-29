# 02 Evidence 선택 기준선과 KNN

학습 없이 **정답 train 근거문 중 하나를 골라 제출**하면 점수가 얼마나 나오는지 보는 실험이에요. 새 문장은 만들지 않아요.

- `evidence_medoid.py`: 클래스 대표 문장(medoid) 기준선 (오디오를 안 봄). 500개로 후보 20개를 뽑고 다른 500개로 재선택. 결과 약 90.00
- `knn_evidence.py`: D006 임베딩(160차원)으로 같은 클래스 안에서 코사인 이웃을 찾아 A(복사)/B(MBR)로 선택. A 89.03, B(k=10) 89.62
- `extract_emb.py`: 임베딩 추출 (팀 detector_pkg 폴더 안에서 실행)
- `evidence_common.py`: BERTScore 점수식

결론: KNN은 medoid(90.00)를 못 넘었고, 이 medoid가 LALM 재학습이 넘어야 할 바닥선이 됐어요 (자세한 내용 `docs/add2026_knn_evidence_and_detector_diagnosis.md`).
BERTScore는 bert-score 패키지가 모델을 내려받아야 해서 인터넷이 필요해요.

# 노트북 셀 지도

`notebooks/`의 원본이 길어서, 어떤 셀이 어떤 실험인지와 정리된 스크립트 위치를 적었어요.

## ADDA.ipynb (55 셀): 증강 dev, Evidence KNN
| 셀 | 내용 | 정리본 |
| --- | --- | --- |
| 3 | 가우시안 dev_aug 제작 | `01_dev_augmentation/make_dev_aug_gaussian.py` |
| 11, 18 | MP3/Opus/전화 대역 변형 (길이 보정, 이어서 만들기) | `make_dev_codec_variants.py` |
| 25-28 | Evidence 텍스트, BERTScorer, medoid | `02_evidence_knn/evidence_*.py` |
| 34, 38 | 임베딩 추출 (train/dev/dev_aug) | `extract_emb.py` |
| 40-43 | top-k 이웃, 방식 B, 통합 점수 | `knn_evidence.py` |
| 44-52 | dev_aug 오판 분석 (SNR별, 길이별) | 노트북 (결과는 `docs/`) |
| 54 | 코덱/전화 recall | `eval_dev_variants.py` |

## ADD_detector.ipynb (133 셀): 판정기 진단, D007, 임계값
| 셀 | 내용 | 정리본 |
| --- | --- | --- |
| 4, 44 | 열화 체인, 센 잡음 범위 (-5, 30) 패치 | `03_detector_diagnosis/aug_chain.py` |
| 5, 9, 12, 14, 21, 33, 36, 40, 49, 51, 79 | 스트레스 세트 제작 | `build_stress_sets.py` |
| 7, 8, 10, 11, 13, 15, 22, 37, 38, 41, 50, 52 | 예측과 recall | `score_sets.py` |
| 16-20, 23, 24, 28-30, 47 | dev vs eval 통계 비교 | `dev_vs_eval_stats.py` |
| 31, 32, 39 | DC와 특징 AUC | `dc_probe.py` |
| 45 | 학습 증강 후보 | `aug_eval.py` |
| 54, 57, 88 | 학습 스크립트와 패치 (군집 홀드아웃) | `04_detector_training/train_d007.py` |
| 60-70, 77, 81-83, 89, 99-100, 107-108, 120, 125 | 학습 명령 | `run_experiments.sh` |
| 87 | fake KMeans 군집 | `fake_cluster_holdout.py` |
| 90-92, 97-98, 106, 111-114, 119 | DF-Arena 참고 분석, 길이 편향, 유지율, 앙상블 | `05/matched_rate_retention.py`, `long_clip_segment_analysis.py`, `06/score_ensemble.py` |
| 118, 130, 131 | 임계값 0.19 jsonl, flip 목록, 패키지 | `make_threshold_package.py` |
| 124 | hard-val 임계값 확인 | `hardval_threshold_check.py` |
| 126 | SAMO 유지율 | `matched_rate_retention.py` |

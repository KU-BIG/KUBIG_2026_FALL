# ADD 2026 (3rd Audio Deepfake Detection Challenge) — 서영 담당 파트

팀 **삼통치킨** | Practical ML | Explainable Audio Deepfake Detection (KUBIG 컨퍼런스)

이 폴더는 팀 프로젝트에서 **서영이 맡아서 실제로 돌린 실험의 코드, 노트북, 문서**를 모은 거예요.
(팀의 최종 판정기 D016, 설명 생성기(LoRA)는 팀원 담당이고 여기에 없어요.)

## 팀 역할과 내 담당

| 담당 | 내용 |
| --- | --- |
| 민솔 | 판정기(AASIST D006, D016) |
| 유한 | 설명(Evidence) 생성: LoRA 미세조정, Qwen/MOSS 계열 |
| **서영(나)** | 문헌 조사, **개발용 증강 평가셋(dev_aug) 제작**, **KNN/medoid Evidence 분석**, **판정기 진단(스트레스 세트, dev vs eval 통계 비교)**, **D007 재학습 계열과 SAM/SAMO 실험**, **임계값 0.19 패키지**, 개발용 평가 지표 설계 |

## 폴더 구성

| 폴더 | 내용 | 핵심 파일 |
| --- | --- | --- |
| `01_dev_augmentation/` | 잡음/코덱/전화 대역으로 열화시킨 dev 평가셋 만들기 | `make_dev_aug_gaussian.py`, `make_dev_codec_variants.py`, `eval_dev_variants.py` |
| `02_evidence_knn/` | Evidence를 고르는 기준선과 KNN 검색 (학습 없음) | `evidence_medoid.py`, `knn_evidence.py`, `extract_emb.py` |
| `03_detector_diagnosis/` | 판정기가 어디서 무너지는지 찾는 열화 체인, 스트레스 세트, 통계 비교 | `aug_chain.py`, `build_stress_sets.py`, `score_sets.py`, `dev_vs_eval_stats.py`, `dc_probe.py` |
| `04_detector_training/` | 진단 결과를 반영한 판정기 재학습(D007 계열), SAM/SAMO | `train_d007.py`, `train_d007_samo.py`, `run_experiments.sh`, `fake_cluster_holdout.py` |
| `05_threshold_and_retention/` | 임계값 0.19 패키지, 같은 fake 비율에서의 real 유지율 비교 | `make_threshold_package.py`, `hardval_threshold_check.py`, `matched_rate_retention.py`, `long_clip_segment_analysis.py` |
| `06_fusion_and_integration/` | 팀 문서의 합치기 방식(점수 융합, 불일치 재판정, 라벨 위임), 제출 도구. **구현만 한 것은 README에 따로 표시** | `fuse_scores.py`, `integrate_submission.py`, `validate_submission.py` |
| `tests/` | 합성 데이터 스모크 테스트 (GPU 불필요) | `test_pipeline.py` |
| `docs/` | 실험하면서 팀에 공유한 정리 문서 | `add2026_*.md`, `NOTEBOOK_MAP.md`(셀 번호와 정리본 대응) |
| `notebooks/` | 실제로 돌린 Colab 노트북 원본(출력 일부 정리, 링크 가림) | `ADD_detector.ipynb`, `ADDA.ipynb` |

`06`의 방식 B/C, 라벨 위임, MBR 선택은 문서에서 정리한 아이디어를 도구로 구현만 했고 실험 결과는 없어요(위 결과 표에도 넣지 않았어요).

공통: `common.py`(jsonl/라벨 읽기), `prepare_data.py`(공식 zip에서 dev/train/labels 풀기), `requirements.txt`.

## 주요 결과

| 실험 | 결과 | 읽는 법 |
| --- | --- | --- |
| 가우시안 잡음 dev_aug (SNR 20/10/5) | 판정기 D006이 SNR 5 dB에서 real을 놓침 (real 12개) | 약점 확인용 |
| MP3 64k / Opus 24k / 전화 대역 홀드아웃 | 균형정확도 0.9995 / 1.0 / 1.0 | 처음 보는 코덱엔 이미 강함 |
| KNN Evidence (A 복사 / B MBR k=10) | 89.03 / 89.62 | 오디오를 안 보는 클래스 medoid(90.00)를 못 넘음 |
| 열화별 스트레스 | 잔향(reverb) real .963 / fake .867, 센 잡음에서 real 크게 하락 | 잔향과 센 잡음이 진짜 약점 |
| D007_B (센 잡음, 잔향, 양자화, 중대역 EQ 증강) | 센 잡음 real 0.305 -> 0.956, 잔향 fake 0.698 -> 0.945 | dev 기준 개선 |
| SAM / SAMO / L6 / C6 | real 유지율이 D006w(.925)보다 낮은 .909~.916 | **효과 확인 못 함** (단일 시드, 에폭 수 다름, real 쪽만 봄) |
| 임계값 2.8165 -> 0.19 | hard-val 균형정확도 0.998 vs 0.994, 410개 판정 변경 (fake 비율 0.218 -> 0.183) | dev만으로 정한 임계값 |

효과를 못 본 실험(SAM/SAMO, KNN)도 그대로 적었어요. 실패 결과도 팀이 다음 실험을 고르는 데 쓰였어요.

## 대회 규칙 준수 (중요)

- **eval(평가) 데이터는 학습, 모델 선택, 임계값 설정에 쓰지 않았어요.** `dev_vs_eval_stats.py`는 통계량 비교만 해요 (개별 파일의 라벨을 추정하지 않음).
- **대회 데이터(학습/dev/eval wav)는 이 저장소에 없어요.** 재현하려면 대회 공식 데이터를 직접 받아서 `data/`에 넣어야 해요 (`prepare_data.py`).
- 공개 모델 DF-Arena를 쓴 분석(`matched_rate_retention.py`, `long_clip_segment_analysis.py`)은 **오프라인 참고용**이에요. 학습, 모델 선택, 제출에는 쓰지 않았어요.
- 외부 사전학습 음성 모델은 쓰지 않았어요 (판정기는 팀 AASIST 구조에서 재학습).

## 재현에 필요한 것

- 대회 공식 데이터 (학습 8,600, dev 2,000). 이 저장소에는 포함하지 않았어요.
- 팀 판정기 패키지 `detector_pkg` (`predict.py`, `data.py`, `aasist.py`, `models/D006`): 민솔 담당이라 이 저장소에는 없어요. 학습/추론 스크립트의 `--pkg`로 경로를 줘요.
- GPU, ffmpeg, `pip install -r requirements.txt`.

데이터 없이도 되는 것: `01_dev_augmentation`(dev wav만 있으면), `03_detector_diagnosis`의 `build_stress_sets.py`, `dc_probe.py`.
GPU와 팀 패키지가 있어야 하는 것: `02` 임베딩, `04` 학습.

## 노트북에 대해

`notebooks/`는 Colab에서 실험하며 쓴 원본이에요 (경로가 `/content/...`, 일부 셀은 이어서 돌리느라 중복). 읽기 편하도록 오디오 위젯 출력은 지웠고, 데이터 다운로드 링크는 가렸어요(`<REDACTED_DRIVE_LINK>`). 정리된 스크립트는 위 폴더들에 있어요.
일부 코드는 중간에 삭제되어 노트북에만 남은 부분이 있고, 스크립트는 노트북 내용을 같은 논리로 옮겨 정리한 거예요.

## 문서(docs)

`add2026_ideation.md` (아이디어 정리) / `add2026_lalm_vs_merge.md` (LALM 병합 비교) / `add2026_knn_evidence_and_detector_diagnosis.md` (KNN과 진단) / `add2026_detector_diagnosis_d007_v2.md` (D007 진단 최신, `..._d007.md`는 이전 버전).

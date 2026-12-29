# 06 합치기와 통합 도구

팀 문서(`docs/add2026_ideation.md`, `docs/add2026_lalm_vs_merge.md`)에서 정리한 합치기 방식을 코드로 옮긴 폴더예요.
**실제로 실험을 돌려 결과를 낸 것과, 도구로만 구현하고 아직 검증하지 않은 것을 구분해서 적어요.**

| 파일 | 내용 | 상태 |
| --- | --- | --- |
| `score_ensemble.py` | 각자 임계값을 0으로 맞춘 뒤 점수 평균 (D006w+C6+D007_B), 같은 fake 비율에서 real 유지율 비교 | 노트북에서 실행함 (`notebooks/ADD_detector.ipynb` 셀 119). 앙상블 이득은 확인하지 못함 |
| `threshold_calibration.py` | 스트레스 세트를 섞어 최악 조건 균형정확도가 최대인 임계값 찾기 (`05`의 일반화) | 같은 아이디어를 hard-val로 실행함, 이 스크립트는 일반화 버전 |
| `merge_train_dev.py` | train+dev 재학습용 목록, 내용 해시로 중복 제거 (`train_006865` = `dev_000621`) | 중복 발견은 실제 분석에서 나옴, 스크립트는 정리판 |
| `loco_summary.py` | 군집 홀드아웃 결과 모아 보기 | 군집 0만 학습함, 나머지 군집은 안 돌림 |
| `fuse_scores.py` | 방식 B: temperature scaling 후 최악 조건 BA로 가중치 선택 | **구현만 (검증 전)**, LALM 점수가 필요함 |
| `make_tta_variants.py`, `resolve_disagreement.py` | 방식 C: 불일치 클립을 TTA로 재판정 | **구현만 (검증 전)** |
| `integrate_submission.py` | 방식 A(라벨 위임): 판정에 맞는 Evidence만 붙여 제출 jsonl 만들기, 라벨이 다르면 medoid로 대체 | **구현만 (검증 전)** |
| `validate_submission.py` | 제출 형식 검사 (중복, 라벨 값, `<Evidence>` 태그, 파일 누락) | 도구 |
| `mbr_select.py` | 여러 후보 Evidence 중 BERTScore MBR로 선택 | **구현만 (검증 전)** |

규칙: 각 파일은 독립적으로 처리하고(다른 eval 파일을 참조하지 않음), eval은 가중치/임계값/선택에 쓰지 않아요.
테스트: `pip install pytest && pytest -q tests` (합성 데이터, GPU 불필요).

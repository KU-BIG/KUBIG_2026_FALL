# 03 판정기 진단

dev에서 99.9%인 판정기가 리더보드에서는 56 근처인 이유를 찾으려고 만든 도구들이에요.

- `aug_chain.py`: 열화 체인(잡음, 잔향, EQ, 코덱, 컴프레서, 클리핑, 0 구간, peak). 학습 증강과 진단에 같이 씀
- `build_stress_sets.py` + `score_sets.py`: 연산 하나씩 켠 스트레스 세트를 만들고 recall 비교 (잔향과 센 잡음이 약점으로 나옴)
- `dc_probe.py`: DC 오프셋이 real/fake 지름길인지 확인
- `dev_vs_eval_stats.py`: dev와 eval의 **통계량만** 비교 (eval을 학습/선택에 쓰지 않음, eval 오디오는 저장소에 없음)
- `aug_eval.py`: 짧은 클립 패딩과 DC 지름길을 막는 학습 증강 후보

진단 해석은 `docs/add2026_detector_diagnosis_d007_v2.md` 참고.

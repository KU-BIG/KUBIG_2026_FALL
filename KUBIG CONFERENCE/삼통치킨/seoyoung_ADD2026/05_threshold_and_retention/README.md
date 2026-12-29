# 05 임계값 0.19 패키지와 real 유지율 비교

- `make_threshold_package.py`: D006w의 model.pt에서 임계값만 2.8165 -> 0.19로 바꾼 패키지를 만들고 바뀐 판정 목록 저장
- `hardval_threshold_check.py`: 센 열화 검증셋(dev만으로 제작)에서 임계값 비교. 0.19 BA 0.998 vs 2.817 BA 0.994
- `matched_rate_retention.py`: 모델마다 fake 판정 비율이 달라서, 같은 비율로 맞춘 뒤 real 유지율 비교 (DF-Arena는 오프라인 참고용)
- `long_clip_segment_analysis.py`: 긴 클립 길이 편향 진단

eval 점수로 임계값을 정하지 않았어요.

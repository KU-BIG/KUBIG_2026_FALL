# Detector (AASIST, random init)

Real/fake 판정기. Evidence 텍스트는 팀원 모델 출력과 `to_raw_predictions.py`에서 합친다.

## 파일

| 파일 | 역할 |
|---|---|
| `aasist.py` | AASIST 모델 (clovaai/aasist 구조 재구현, **random init**, 297,866 params) |
| `data.py` | 데이터 로드, train/val 분할, 증강, test 전처리, stress 변형 |
| `train.py` | 학습. `runs/<name>/{best.pt,last.pt,log.csv,split.json,config.yaml}` 저장, 재실행 시 `last.pt`에서 이어서 학습 |
| `evaluate.py` | val/dev 평가 (모드 first/full/multi × stress), `predictions_dev*.jsonl` 저장, `results.csv`에 누적 |
| `to_raw_predictions.py` | 판정 + Evidence를 `input.jsonl`, `raw_predictions.jsonl`, `prediction.jsonl`로 변환 |
| `make_stress_v2.py` | stress dev v2 생성 (`data/stress_v2/S0..S7`, ffmpeg 필요) |
| `probe_stress_v2.py` | 단순 통계 지름길 GBDT를 stress 조건별로 적용해 지름길이 지워졌는지 확인 |
| `summarize.py` | `results.csv` → D×S 요약 표 (balanced acc, EER, recall) |
| `configs/*.yaml` | 실험 설정 |
| `results.csv` | 실험 결과 누적 (평가 1회 = 모드 × stress 조합마다 한 줄) |

## 사용법

```bash
PY=/home/elicer/.venvs/track2/bin/python
$PY detector/train.py --config detector/configs/aasist_base.yaml --gpu 0
$PY detector/evaluate.py --run aasist_base --gpu 0
$PY detector/to_raw_predictions.py --pred detector/runs/aasist_base/predictions_dev.jsonl \
    --audio-dir data/dev --out-dir outputs/aasist_base_dev [--evidence teammate_dev.jsonl]
$PY eval_add2026.py outputs/aasist_base_dev/raw_predictions.jsonl --subset data/swift/dev.jsonl   # 공식 점수
```

## 규약

- 라벨 인덱스: fake = 0, real = 1. **score = logit_real − logit_fake이며, 높을수록 real이다.**
- `score >= threshold`이면 real로 판정한다.
- 체크포인트 선택은 **train에서 떼어낸 10% val**(층화 추출, seed 42)의 EER로 하고, 동률이면 val loss로 정한다. 공식 dev는 학습과 선택에 쓰지 않는다.
- `predictions_dev.jsonl`의 label은 **val EER 임계값**으로 정한다. dev를 보지 않고 정한 값이다. dev EER 임계값과 dev balanced accuracy 최대 임계값은 `results.csv`에 참고용으로만 기록한다.
- `ADD2026_T2_EAD_train_006865`는 `dev_000621`과 같은 파일이라 학습에서 제외했다.

## 규칙 준수 기록 (system description용)

- 학습 데이터는 ADD 2026 Track 2 train만 사용했다. dev는 평가에만 썼다.
- 외부 사전학습 모델은 쓰지 않았다. AASIST는 random init이고, sinc 필터는 학습하지 않는 해석적 mel 대역통과 필터다. 배포된 AASIST 가중치는 로드하지 않았다.
- 평가 때 각 샘플은 독립적으로 처리한다. test 전처리(VAD trim, RMS 정규화)는 샘플 단위의 결정적 처리다.

### 사용한 증강과 전처리

| ID | run | 학습 증강 | 학습·추론 공통 전처리 | 길이 맞춤 |
|---|---|---|---|---|
| D001 | `aasist_base` | 없음 | 없음 | 3 s 랜덤 크롭, 짧으면 반복 패딩 |
| D002 | `aasist_noshortcut` | 에너지 VAD trim(p = 1.0, 양 끝 0~50 ms 추가 랜덤 컷), RMS를 U(−45, −18) dBFS로 랜덤 설정 | (추론만) VAD trim 후 RMS −30 dBFS | 반복 패딩 |
| D003 | `aasist_lufs_dither` | 없음 | LUFS −27 정규화(BS.1770, pyloudnorm) 후 TPDF 디더(RMS −70 dBFS) | 반복 패딩 |
| D004 | `aasist_lufs_dither_trimpad` | 양 끝 원시 트림 U(0, 0.3) s, 양 끝 잡음 패드 U(0, 0.5) s (백색 잡음 U(−70, −60) dBFS, LUFS 정규화 뒤에 붙임) | D003과 같음 | **잡음 패딩** (학습: 랜덤 레벨·랜덤 위치 / 추론: −65 dBFS, 앞쪽 정렬) |
| D005 | `aasist_trimpad` | D004와 같은 트림·패드 | 없음 | 잡음 패딩 |

- 공통 학습 설정: 3 s(48,000 샘플) 크롭, 가중치 없는 CE, Adam 1e-4, cosine 스케줄, batch 24, 50 epoch, val EER로 체크포인트 선택.
- 추론 때는 랜덤 트림·패드를 끄고, 공통 전처리(LUFS, 디더)만 적용한다. 디더와 패드 잡음은 샘플 내용으로 시드를 정하는 결정적 RNG를 쓴다.

## Stress dev v2

- 생성: `python detector/make_stress_v2.py` → `data/stress_v2/S0..S7`. 조건 설명은 `data/stress_v2/README.md`에 있다.
- 평가: `python detector/evaluate.py --run <run> --modes multi --no-stress --stress-v2`
- 요약: `python detector/summarize.py > detector/stress_v2_summary.md`
- 단순 통계 지름길 점검: `python detector/probe_stress_v2.py` → `data/stress_v2/shortcut_probe.csv`

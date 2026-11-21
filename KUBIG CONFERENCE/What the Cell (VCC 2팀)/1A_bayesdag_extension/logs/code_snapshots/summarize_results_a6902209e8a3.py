"""완료한 실행의 CSV와 검증 기록으로 결과 요약을 생성한다."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
rows=[]
for out in sorted((root/'results').iterdir()):
    if not (out/'completion.json').exists():continue
    config=json.loads((out/'config.json').read_text())
    metrics=list(csv.DictReader((out/'metrics.csv').open()))
    history=json.loads((out/'selection_history.json').read_text())
    for strategy in ['project_response_disagreement','random']:
        selected=[m for m in metrics if m['strategy']==strategy and float(m['assumed_alpha'])==1.]
        initial,final=selected[0],selected[-1]
        order=' → '.join(h['selected'] for h in history
                         if h['branch']==final['branch'])
        rows.append(f"| {config['seed']} | {config['epochs']} | {'추가 반응 기준' if strategy!='random' else '무작위'} | {order} | {float(initial['non_target_response_rmse']):.6f} | {float(final['non_target_response_rmse']):.6f} |")
text='''# BayesDAG 확장 실행 결과

2026년 11월 22일, 로컬 CPU 실행 결과이다. 논문 성능 재현이나 본실험의 최종 결론이 아니다.

## 완료한 일

- 저자 BayesDAGNonLinear에 0~100% 부분 억제 후 발현값을 생성하는 기능을 추가하였다. 원 신경망과 SG-MCMC를 자체 회귀 모델로 대체하지 않았다.
- 원 SCM과 동일하게 대상 유전자의 생성값 전체를 `(1-alpha)`배 한 뒤 자손에 전파한다.
- 조작 표적을 제외하는 masked 학습과, 억제율의 변수변환 밀도를 사용하는 scaled 학습을 구현하였다. 실제 반복 비교는 masked 방식이다.
- 논문 edge-entropy는 그대로 계산하여 별도 기록한다. 억제율에 따른 추천을 검토하는 비교에는 프로젝트용 반응 불일치 기준을 추가하였다. 이 추가 기준은 논문의 EIG가 아니다.
- 초기 학습, 추천, 실제 50% 억제 관측, 32행 추가, 누적 자료 재학습, 독립 평가를 2라운드씩 실행하였다.
- 16 epoch를 두 seed에서 실행하고, 학습 예산을 늘린 128 epoch의 탐색적 점검을 별도로 수행하였다. 모든 결과를 보존한다.

## 실제 결과

오차는 추천 후보에서 제외한 B의 50% 및 100% 억제에 대해 A/C/D의 평균 발현 변화를 예측한 RMSE이다. 낮을수록 좋다. 표에는 100% 가정의 결과를 적었으며 50% 가정도 같은 선택과 같은 오차를 보였다.

| seed | epoch | 선택 방식 | 선택 순서 | 초기 RMSE | 2라운드 RMSE |
|---|---:|---|---|---:|---:|
'''+ '\n'.join(rows)+'''

20261119의 변화 없음 기준 RMSE는 0.398901, 20261120은 0.399278이다. 16 epoch의 작은 실행에서는 반응 예측이 이 기준과 거의 비슷했다. 128 epoch에서는 추천과 무작위 모두 초기보다 오차가 감소했으며, 이 한 실행에서는 무작위가 더 낮았다. 학습 예산 점검은 탐색적 분석이며 최적 epoch나 전략의 우열을 확정한 결과가 아니다.

**현재 확인한 결론은 비교 기능이 작동한다는 것이며, 억제율 가정의 오류가 추천 실패를 일으켰다는 결론은 아니다.** 억제율 가정을 100%에서 50%로 바꾸면 반응 점수의 값은 달라졌으나, 이번 세 실행에서는 후보 순서가 유지되었다. 그림에서 두 가정의 곡선이 겹치는 것은 이 때문이다. 따라서 가정별 학습 자료와 최종 성과도 같았다. 이 결과를 숨기지 않는다.

## 검증 결과

- 기능 검사 20개 통과: 원 생성기와 0%/100% 경계 일치, 비후손 불변, 원 관측 likelihood와 일치, 조작 표지 셔플 정렬, 표적 밀도 제외, scaled Jacobian과 억제율 반영, 잘못된 완전 억제 support 검사, snapshot 재로딩, 모델 상태 보존 등이다.
- 세 실행의 평가 행 36개와 선택 24개를 저장된 기전/그래프/잡음에서 재계산하였다. 후보 점수, 예측, RMSE, 추가 자료와 누적 자료가 일치하였다.
- 초기 학습을 같은 seed로 재실행하여 가중치와 posterior가 일치하는지 검사하였다.
- 무작위 비교군은 추천용 억제율 가정만 바꿔도 동일한 자료와 결과를 유지하였다.
- copied vendor의 Python 파일 77개가 이번 작업 중 수정되지 않았음을 해시로 확인하였다.
- 초기 snapshot을 복원한 1B용 CLI의 후보 점수가 저장 결과와 일치하였다.

## 남은 한계와 필요한 결정

1. **선택 기준의 차이:** 논문 edge-entropy에는 억제율 인수가 없다. 억제율별 첫 추천을 비교하려면 반응 기반 추가 기준 또는 다른 억제율 인식 기준을 사용한다는 연구 설계를 명시해야 한다.
2. **선택 오류와 해석 오류:** 기본 실행은 표적 밀도를 제외하고 실제 표적값으로 자손을 학습하는 masked 방식이다. 추천용 억제율만 다르게 하므로 학습에서 잘못된 효율을 믿는 상황까지 재현한 것은 아니다.
3. **완전 억제 가정의 문제:** scaled 방식에서 100% 억제는 정확한 0 고정이다. 실제 부분 억제 표적이 0이 아니면 support mismatch가 발생한다. 이 오류를 숨기지 않는다. 두 효율이 모두 1 미만인 비교는 가능하며, 완전 억제에서도 잔여 발현을 허용하려면 모델 정의를 추가로 정해야 한다.
4. **모델의 품질:** 작은 학습으로 수렴과 posterior 혼합을 입증하지 않았다. 학습 예산을 늘린 점검도 seed 하나이다. 정답의 곱셈 잡음과 모델의 가법 Gaussian 잡음이 달라 억제율 외의 모형 차이도 존재한다.
5. **평가 범위:** 평가는 유전자 4개인 한 합성 조절망의 평균 반응이며 실제 세포 실험이 아니다. 이 확장의 주 평가는 반응 RMSE이고, 기존 폴더의 논문 구조 평가와 구분한다.

## 실행과 전달

전체 실행은 `README.md`, 초기 상태 복원과 1B 전달 목록은 `HANDOFF_1B.md`를 따른다. 원 저자 모델의 재현 결과는 `../1A_author_reproduction`에 보존되어 있다. 새 확장을 그 원 결과에 덮어쓰지 않았다.

핵심 파일은 각 실행의 `metrics.csv`, `candidate_scores.csv`, `selection_history.json`, `comparison.png`, 초기 `predictive_snapshot.pt`이다. 실행 시간은 16 epoch 첫 seed 약 71초, 두 번째 seed 약 48초, 128 epoch 점검 약 354초이다. 설치와 구현 시간은 포함하지 않는다.

실행 코드 기록의 보완 사항은 `logs/provenance_notes.json`에 있다. 초기 실행기는 종료 시점의 파일 해시를 기록하여 실행 중 코드 수정 여부를 확정할 수 없는 한계가 있었다. 현재 실행기는 시작 전 코드 원문과 해시를 보존하고 종료 후 변경 여부도 검사하도록 수정하였다. 마지막 기능 검사는 수정된 실행기로 수행했고 실행 중 코드가 바뀌지 않았다. 기존 로그는 고치지 않고 보존하며 현재 코드로 저장된 결과를 다시 계산해 일치를 확인하였다.
'''
(root/'RESULTS.md').write_text(text)
print('RESULTS.md generated from completed runs')

# 대조군 설계 비교

> 15억 넘는 집을 누구와 비교해야 할까?

대조군 후보 다섯 가지를 놓고, **대책 전 자료만** 보고 골랐습니다. 대책 뒤 결과는 따로 저장해 두고(`results_post_SEALED.md`) 설계를 정한 다음에 열었습니다.

| 후보 | 대책 전 차이 (%p) | 판단 |
|---|---|---|
| A 같은 단지, 다른 평형 | 2.48 | 대책 전부터 벌어짐 |
| **B 같은 동, 같은 평형, 다른 단지** | **1.04** | 가장 나란함 |
| C1 다른 동네, 비슷한 가격대 | 2.05 | 벌어짐 |
| C2 다른 동네, 같은 평형과 연식 | 2.12 | 벌어짐 |
| D 대책 전 움직임이 가장 비슷한 집 | 고른 기간에만 비슷 | 과적합 (→ [04](../04_과적합_짝고르기/README.md)) |

**그래서:** B를 다듬은 B2를 본 설계로 정했습니다. 같은 단지끼리의 비교를 빼고, 평형을 7단계로 나누고, 대책 전 거래가 5건 이상인 집만 남겼습니다. 묶음 76개, 실험군 260곳, 대조군 240곳입니다.

## 원래 기록

- [results_pre](results_pre.md)
- [results_post_SEALED](results_post_SEALED.md)
- [B2_사전기록](B2_사전기록.md)
- [설계확정](설계확정.md)

코드: [`experiments.py`](../../code/experiments.py), [`diagnostics.py`](../../code/diagnostics.py), [`run_B2.py`](../../code/run_B2.py), [`verify.py`](../../code/verify.py), [`walkthrough.py`](../../code/walkthrough.py), [`explore_basics.py`](../../code/explore_basics.py), [`explore_trends.py`](../../code/explore_trends.py)

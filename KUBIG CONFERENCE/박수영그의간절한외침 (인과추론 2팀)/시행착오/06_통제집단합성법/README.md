# 통제집단합성법

> 대조군을 고르는 대신 만들면 어떨까?

여러 구와 가격대를 섞어 대책 전에 실험군과 똑같이 움직이는 대조군을 만들었습니다. 세팅을 바꿔 가며 일곱 단계로 확인했습니다.

1. KB 시세로 구별 대조군 만들기: 6개월 −1 ~ −2. KB 시세가 실거래를 늦게 따라가서 작게 나옵니다.
2. 앞 2, 3, 4년만 보고 비율 정하기: 2 ~ 3년이면 맞춘 구간의 오차는 0.3 ~ 0.5인데 남은 기간은 3.3 ~ 3.4로 커집니다. 과적합입니다.
3. 2019년 맞히기 시험(KB 시세, 6개 구): 이중차분법 1.79, 통제집단합성법 1.19로 통제집단합성법이 더 정확했습니다.
4. 실거래로 바꾸고, 비율이 몰리면 벌점 주기: 가장 큰 비율이 67%에서 9%로 줄었습니다.
5. 같은 실험군 260곳에 대조군만 바꾸기: 이중차분법 **−3.5**, 통제집단합성법 **−3.6**. 이 시험에서는 이중차분법이 더 정확했습니다(오차 0.99 대 1.77).
6. 벌점 15가지로 고르기와 시험을 나눠 비교하기
7. 섞는 재료의 묶음을 여섯 가지로 바꾸기

![scm_gaps](scm_gaps.png)

![scm_example](scm_example.png)

**그래서:** 어느 세팅이든 15억 넘는 집이 덜 올랐습니다. 두 방법 중 무엇이 더 정확한지는 자료에 따라 달라서, 한쪽이 항상 낫다고 말하지 않습니다.

## 원래 기록

- [SCM_사전기록](SCM_사전기록.md)
- [scm_results](scm_results.md)
- [scm_overfit](scm_overfit.md)
- [SCM2_실거래_사전기록](SCM2_실거래_사전기록.md)
- [SCM2_실거래_결과](SCM2_실거래_결과.md)
- [SCM2_맞히기시험_결과](SCM2_맞히기시험_결과.md)
- [SCM2_크기비교_결과](SCM2_크기비교_결과.md)
- [SCM2_제약고르기_결과](SCM2_제약고르기_결과.md)
- [SCM2_재료바꾸기_결과](SCM2_재료바꾸기_결과.md)

코드: [`scm.py`](../../code/scm.py), [`scm_check.py`](../../code/scm_check.py), [`scm_overfit.py`](../../code/scm_overfit.py), [`scm_example_plot.py`](../../code/scm_example_plot.py), [`scm_vs_did.py`](../../code/scm_vs_did.py), [`scm_real.py`](../../code/scm_real.py), [`scm_vs_did_real.py`](../../code/scm_vs_did_real.py), [`scm_tune.py`](../../code/scm_tune.py), [`scm_donors.py`](../../code/scm_donors.py)

"""Market Regime 파이프라인 (2단계 준비). 이전 단계 코드(work/code/run_mvp_p0.py, p1*_analysis.py)와 같은 계산을 모듈로 정리한다.

모듈
- config     : 사양 객체 Spec, 기간 정의, 표준 사양(A, B, CA, CB)
- data       : 입력 어댑터(공통 형식 Data). korea_data_factor.csv 로더
- regime     : z 조정, volscale, 특징(base5, symfeat7), jump model, 국면 예상치
- portfolio  : PCA, D/R 분해, 비중, 정규화, 회전율, 손익분기 비용, 위험 몫
- estimators : 순위별 절편 MZ(그룹, 상호작용), 달 고정효과 η와 차이 회귀, Driscoll–Kraay
- run        : 설정 하나로 OOS 루프 전체 실행, 덤프 저장
- simulate   : 시뮬레이션 자료 생성(프로토콜 8절)
- diagnostics: 덤프 하나에서 프로토콜 통계 묶음 계산(시뮬레이션용)
"""

# [P3] pandas 의 numexpr 경로를 끈다. 이 PC(numexpr 2.14.1, 12 스레드)에서 DataFrame.eval 이 3,000회 중 2회 틀린 값을 냈다.
# 기본 산술(+, −, ×, ÷, 비교)은 numexpr 와 numpy 가 같은 IEEE 결과를 내므로 수치는 바뀌지 않는다.
import pandas as _pd  # noqa: E402

_pd.set_option("compute.use_numexpr", False)

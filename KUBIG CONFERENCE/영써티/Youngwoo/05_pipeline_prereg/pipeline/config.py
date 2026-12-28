"""사양을 하나의 설정 객체로."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # 프로젝트 루트 (work/pipeline/ 의 두 단계 위)

FLIP17 = ("growth", "igrowth", "noa", "indrrev", "inv", "invcap", "betaarb", "shvol", "size",
          "strev", "momrev", "indrrevlv", "sgrowth", "lrrev", "accruals", "ivol", "ciss")   # 0단계: SJY 자료와 부호가 반대로 보이는 팩터

# 평가 기간 (채점 달 = t_next 기준, 월 첫날 인덱스)
PERIODS = {"full": ("2019-07-01", "2026-10-31"), "pre2026": ("2019-07-01", "2025-12-31"), "y2026": ("2026-01-01", "2026-10-31")}


@dataclass(frozen=True)
class Spec:
    features: str = "symfeat7"       # "base5" (r8, r21, r63, dd21, dd63) | "symfeat7" (+ du21, du63)
    lam: float = 10.0                # jump model 전환 벌점 λ
    ncand: int = 10                  # 초기값 후보 수 (2 = 원본 규칙, 그 밖 = KMeans random_state ncand·S..)
    seed: int | None = 0             # jump model 시드 S
    volscale: bool = True            # 국면 특징에만 변동성 조정
    vs_halflife: int = 63
    vs_minp: int = 21
    feat_hl: tuple = (8, 21, 63)     # EWMA 수익률 특징의 반감기
    dd_hl: tuple = (21, 63)          # 하방(상방) 편차 특징의 반감기
    flip: tuple = ()                 # 롱숏 부호를 뒤집을 팩터 이름 (부호 벡터)
    k_main: int = 5
    k_list: tuple = (1, 3, 10)       # k_main 과 합쳐 정렬해서 씀 (원본: sorted({1, 3, k, 10}))
    start88: bool = True             # 첫 리밸런싱 = oos_start 의 전달 말 (88개월 채점)
    oos_start: str = "2019-07"
    bmlag: bool = True               # bm 신호 한 달 지연 (V 전략에만 쓰임). [P3b] 유지 결정(3단계 Q3). SJY run_mvp.py 는 지연 없음 →
                                     # V_valuation 만 SJY 와 다르다. V 는 프로토콜 통계가 아니고 성과표 부록에만 둔다.
    do_is: bool = True               # 전체 기간 사후(IS) 국면 적합도 함께
    # [P3] 자료 선택 (data.load_data 가 읽음). 국면·포트폴리오 계산에는 쓰이지 않는다.
    scheme: str = "orig"             # "orig" = 원본 korea_data_factor.csv | "base", "ex2", "capw", "capshare" = 44개 v4 long 파일
    rm: str = "base"                 # 시장수익률: "base" = base 파일 size 10분위 VW (프로토콜 v0.2 2.1) | "scheme" = 같은 가중 방식
    # [P4] 프로토콜 v1 후보 3절·9절·10절
    vs_warmup: str = "drop"          # 변동성 조정 첫 vs_minp 일: "drop" = 버림(v1 후보 3절, 기본) | "bfill" = 뒤 값으로 채움(0~3c단계, 이전 기준 재현용)
    window_days: int | None = None   # None = 확장창. 값이 있으면 β, σ, z, 국면, v, μ̄, Σ 를 최근 window_days 거래일로 (미국, 9절)
    jm_engine: str = "numba"         # jump model 의 L·DP 계산: "numba"(기본) | "python"(가속 전 코드). P4 5번: baseline_v5 4개 덤프 전 항목 차이 0

    @property
    def K_LIST(self):
        return sorted(set(self.k_list) | {self.k_main})

    def to_dict(self):
        return asdict(self)

    def with_(self, **kw):
        return replace(self, **kw)


# 0~3c단계 사양 (원본 csv). [P4] 이전 기준 재현용이라 vs_warmup = "bfill" 로 고정한다.
SPEC_A = Spec(features="base5", vs_warmup="bfill")                       # 원래 특징, csv 부호
SPEC_B = Spec(features="base5", flip=FLIP17, vs_warmup="bfill")          # 원래 특징, 17개 반전
SPEC_CA = Spec(features="symfeat7", vs_warmup="bfill")                   # symfeat
SPEC_CB = Spec(features="symfeat7", flip=FLIP17, vs_warmup="bfill")      # 등변성 확인용

# [P3] v4 자료 표준 사양 (프로토콜 v0.2 3절). 국면 계산은 SPEC_CA 와 같고 ncand 와 자료만 다르다.
SCHEMES = ("capw", "base", "ex2", "capshare")         # capw = 주 자료
FLIP18 = FLIP17 + ("nissa",)                          # 원본 csv 대비 롱숏 방향이 반대인 18개 (JHP). 등변성 확인용
# [P4] 표준 사양은 vs_warmup = "drop" (프로토콜 v1 후보 3절). 3단계 기준(baseline_v4)은 SPEC_V4_* (= "bfill") 로 재현한다.
SPEC_MAIN = Spec(features="symfeat7", lam=10.0, volscale=True, vs_halflife=63, vs_minp=21, start88=True,
                 ncand=2, seed=0, scheme="capw", rm="base", vs_warmup="drop")
SPEC_MAIN_NC10 = SPEC_MAIN.with_(ncand=10)
SPEC_BY_SCHEME = {s: SPEC_MAIN.with_(scheme=s) for s in SCHEMES}                 # ncand 2
SPEC_BY_SCHEME_NC10 = {s: SPEC_MAIN_NC10.with_(scheme=s) for s in SCHEMES}      # ncand 10 (민감도)
SPEC_V4_BY_SCHEME = {s: v.with_(vs_warmup="bfill") for s, v in SPEC_BY_SCHEME.items()}            # baseline_v4 재현용
SPEC_V4_BY_SCHEME_NC10 = {s: v.with_(vs_warmup="bfill") for s, v in SPEC_BY_SCHEME_NC10.items()}
# [P4] 미국 주 사양 (프로토콜 9절): 주 사양 + 10년 이동창. oos_start 는 패널 시작에서 정한다(data.hks_panel).
US_WINDOW_DAYS = 2520
# [P5] 미국 평가 기간 (프로토콜 v1.1 2.2절·9절: 표본 끝 2018-01, 기준 10개 → 패널 시작 1973-11, 36개월 학습 뒤 첫 채점 1976-11).
#      data.hks_panel() 과 같은지는 tests/test_p5.py 가 확인한다. 기간은 하나다.
PERIODS["us"] = ("1976-11-01", "2018-01-31")
SPEC_US = SPEC_MAIN.with_(scheme="hks", window_days=US_WINDOW_DAYS, oos_start="1976-11")

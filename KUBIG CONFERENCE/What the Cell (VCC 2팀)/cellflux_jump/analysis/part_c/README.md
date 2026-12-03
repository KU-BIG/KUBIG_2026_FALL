# CellFlux · C파트 이미지 평가

U2OS 세포에 화합물을 48시간 처리한 JUMP 이미지와 CellFlux 생성 이미지를 비교했다. **강한 반응 후보 5개 모두에서 생성 후 FID와 KID가 개선됐다. 약한 후보 5개에서는 KID가 모두 원래 대조군보다 높았다.**

## 화합물별 결과

두 plate를 합쳐 화합물마다 실제 처리군 40장을 기준으로 삼았다. 같은 DMSO 입력 40장을 그대로 쓴 경우와 CellFlux로 변환한 경우를 비교했다. **FID와 KID는 낮을수록 실제 처리군의 이미지 특징 분포에 가깝다.** 각 그룹 안에서는 CellFlux KID가 낮은 순서다.

| 반응 후보 | 화합물 | CellFlux FID | DMSO FID | CellFlux KID | DMSO KID | 저신호 생성 |
|---|---|---:|---:|---:|---:|---:|
| 강 | ganetespib | 84.71 | 267.66 | 0.01269 | 0.24922 | 13/40 |
| 강 | epothilone-b | 116.32 | 243.29 | 0.02077 | 0.17724 | 11/40 |
| 강 | TG-02 | 111.87 | 242.10 | 0.02688 | 0.19203 | 10/40 |
| 강 | CYT-997 | 106.56 | 272.16 | 0.03112 | 0.25102 | 12/40 |
| 강 | GK921 | 119.80 | 265.04 | 0.04325 | 0.23576 | 9/40 |
| 약 | orantinib | 101.27 | 103.04 | 0.00503 | 0.00081 | 0/40 |
| 약 | dalbavancin | 106.18 | 110.48 | 0.00656 | 0.00501 | 0/40 |
| 약 | efaproxiral | 106.60 | 109.06 | 0.00844 | 0.00088 | 0/40 |
| 약 | taladegib | 110.22 | 105.11 | 0.01234 | -0.00095 | 0/40 |
| 약 | vitamin-E | 106.73 | 102.23 | 0.01556 | -0.00210 | 0/40 |

**ganetespib**의 CellFlux FID가 84.71로 가장 낮고, KID도 입력 DMSO의 0.24922에서 0.01269로 줄었다. **orantinib**의 CellFlux KID는 0.00503으로 열 개 중 가장 낮지만, 같은 실제 처리군에 대한 입력 DMSO의 KID는 0.00081이었다. 절대 점수로 가장 가까운 조건과 모델을 적용해 가장 많이 개선된 조건이 달라진다.

![반응 후보 그룹별 FID와 KID. 같은 화합물에서 검은 원과 빈 사각형을 연결했다.](figures/distances.png)

검은 원은 CellFlux, 빈 사각형은 입력 DMSO다. **같은 행에서 검은 원이 왼쪽이면 개선**이다. 약한 후보의 작은 차이를 볼 수 있도록 네 패널의 가로축 범위를 따로 잡았다.

| 반응 후보 | FID 개선 | KID 개선 | 화합물별 KID 개선량 범위 |
|---|---:|---:|---:|
| 강 | 5/5 | 5/5 | +0.15648 ~ +0.23653 |
| 약 | 3/5 | 0/5 | -0.01766 ~ -0.00155 |

강한 후보는 각 plate에서 따로 평가해도 두 지표가 모두 5/5에서 개선됐다. 약한 후보의 KID 개선은 BR00117011에서 1/5, BR00117012에서 2/5였다. 열 개 화합물을 섞어 실제 400장과 생성 400장을 비교한 전체 FID는 **59.80**, 전체 KID는 **0.01247**이다. 전체 점수는 화합물별 대응을 무시하고 다시 계산한 값이다.

## 지표와 수식

실제 처리군을 $R$, CellFlux 생성군을 $G$, 입력 대조군을 $D$라고 쓴다. 각 이미지에서 원래 순서의 앞 세 채널(0, 1, 2)을 선택한 뒤 Inception-v3의 2,048차원 특징을 추출했다. 아래 식은 이 특징에 적용한다.

**FID**는 특징의 평균 $\mu$와 표본 공분산 $\Sigma$를 사용한다. 첫 항은 평균의 차이, 둘째 항은 공분산의 차이를 반영한다.

$$
\mathrm{FID}(R,G)
= \lVert \mu_R-\mu_G\rVert_2^2
+ \operatorname{tr}\!\left(\Sigma_R+\Sigma_G
-2\bigl(\Sigma_R^{1/2}\Sigma_G\Sigma_R^{1/2}\bigr)^{1/2}\right).
$$

**KID**는 3차 다항 커널 $k(x,y)=(1+x^\top y/2048)^3$로 계산한 비편향 MMD 제곱 추정값이다. $r_i$는 실제 특징, $g_j$는 생성 특징이며, $m$과 $n$은 각각의 이미지 수다. 같은 집단 안에서는 자기 자신과 비교하는 항을 뺀다.

$$
\begin{aligned}
\widehat{\mathrm{KID}}(R,G)
={}&\frac{1}{m(m-1)}\sum_{i\ne j} k(r_i,r_j)
+\frac{1}{n(n-1)}\sum_{i\ne j} k(g_i,g_j)\\
&-\frac{2}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n} k(r_i,g_j).
\end{aligned}
$$

표는 KID 원 단위로 표시했다. 유한 표본의 비편향 추정값은 음수가 될 수 있다. 표에 있는 taladegib와 vitamin-E의 DMSO KID가 그 경우다.

**DMSO 대비 개선량**은 같은 실제 처리군을 고정하고 계산한다. 양수이면 모델을 적용한 뒤 거리가 줄었다.

$$
\Delta_M=M(R,D)-M(R,G),\qquad M\in\{\mathrm{FID},\mathrm{KID}\}.
$$

## 화합물까지 구별하는가?

같은 반응 그룹 안에서 실제 화합물 각각을 생성 후보 다섯 개와 비교했다. 개별 매칭에서는 가장 가까운 후보 하나를 고른다. 일대일 매칭에서는 다섯 화합물에 서로 다른 생성 라벨을 배정하고, 가능한 120가지 배정 중 실제 라벨 조합의 평균 거리가 몇 번째로 낮은지 확인했다.

| 반응 후보 | FID 개별 정답 | KID 개별 정답 | FID 일대일 순위 | KID 일대일 순위 |
|---|---:|---:|---:|---:|
| 강 | 2/5 | 2/5 | 2/120 | 1/120 |
| 약 | 2/5 | 2/5 | 17/120 | 25/120 |

강한 후보에서 실제 라벨 조합은 KID 기준 1위였다. 하지만 화합물을 하나씩 맞히면 정답은 2/5였다. 강한 반응의 전체 패턴을 재현한 결과만으로 개별 화합물의 특이적 반응을 식별한다고 결론 내리기 어렵다. 이 분석은 결과 확인 후 추가한 탐색 비교다.

## 표본 수와 plate에 따른 변동

각 plate에서 같은 수의 이미지를 뽑아 10·20·30장 조건을 200회씩 반복했다. 표와 검은 선은 화합물별 반복 중앙값을 구한 뒤 열 개 화합물에서 다시 구한 중앙값이다. 40장에서는 각 화합물의 전체 표본 점수를 썼다.

| 화합물당 실제·생성 각각 | 10장 | 20장 | 30장 | 40장 |
|---|---:|---:|---:|---:|
| FID | 164.77 | 133.84 | 117.26 | 106.67 |
| KID | 0.01384 | 0.01350 | 0.01420 | 0.01412 |

![화합물당 이미지 수에 따른 FID와 KID. 옅은 선은 각 화합물, 검은 선은 열 개의 중앙값이다.](figures/sample_size.png)

이 데이터에서 FID 중앙값은 표본을 10장에서 40장으로 늘렸을 때 164.77에서 106.67로 내려갔다. 비교할 모델의 표본 수를 맞춰야 한다. KID 중앙값은 같은 범위에서 0.01350–0.01420이었다.

| Spearman 순위상관 · 화합물 10개 | 계수 |
|---|---:|
| 두 plate에서 각각 계산한 FID 순위 | 0.394 |
| 두 plate에서 각각 계산한 KID 순위 | 0.794 |
| 두 plate를 합친 FID 순위와 KID 순위 | 0.636 |

10개 중 8개 화합물은 plate당 실제 처리 well이 한 곳뿐이었다. 아래 두 조건은 plate당 두 곳이 있어 두 plate를 고정하고, 각 plate 안에서 실제 well과 입력 DMSO well을 각각 500회 복원추출했다. 아래 구간은 반복 결과의 2.5–97.5 백분위다. 새로운 plate의 성능을 보장하는 구간으로 해석하기에는 독립 반복 수가 부족하다.

| 화합물 | FID 구간 | KID 구간 |
|---|---:|---:|
| CYT-997 | 105.21–139.65 | 0.02559–0.05673 |
| ganetespib | 88.03–108.40 | 0.01173–0.02831 |

## 저신호와 데이터 범위

저신호 기준은 5개 채널 전체의 평균 픽셀값이 0–255 중 5 미만인 경우다. 같은 기준을 세 역할 모두에 적용했고, 주 분석에는 840장 전부를 포함했다.

| 반응 후보 | 저신호 실제 처리군 | 저신호 생성군 | 배포 데이터 분할 · 실제 train / test |
|---|---:|---:|---:|
| 강한 후보 | 40/200 (20.0%) | 55/200 (27.5%) | 129 / 71 |
| 약한 후보 | 0/200 | 0/200 | 0 / 200 |

공유 입력 DMSO 40장 중 저신호는 0장이었다. 강한 후보에서 저신호 생성 이미지를 제외하면 화합물별로 27–31장이 남는다. 같은 실제 이미지와 plate별 장수를 고정하고 생성 표본을 200회 바꿨을 때, 저신호 제외로 점수의 중앙값이 개선된 조건은 FID와 KID 각각 2/5였다. 모든 조건에서 반복 차이의 2.5–97.5 백분위 범위에 0이 포함됐다.

강·약 그룹은 공개 형태 프로파일로 선별했고, 실제 이미지의 train/test 구성도 다르다. 하나의 DMSO 입력과 생성 초기 노이즈를 열 개 조건이 공유한다. 따라서 각 그룹의 5개 조건은 독립적인 5회 반복으로 해석하기 어렵다.

## 재현 및 B파트 결합

| 항목 | 값 |
|---|---|
| 원본 | A파트의 `cellflux_bc_handoff.zip` · U2OS · 48시간 · 명목 5 µM |
| plate | BR00117011, BR00117012 · 각 화합물·plate에서 실제 20장, 생성 20장 |
| 전처리 | 96 × 96 × 5 uint8 → 채널 0·1·2 → torch-fidelity Inception-v3 |
| 집계 파일 | `results/condition_scores.csv`, `results/condition_plate_scores.csv`, `results/dmso_baseline.csv` |
| 실행 설정 | `results/run.json` · seed 42 |
| B파트 입력 | `results/B_input_template.csv` · 화합물 × plate 20행 |

흑백 그래프는 원본 이미지 없이 동봉한 CSV로 다시 그릴 수 있다. 아래 명령은 이 README가 있는 폴더에서 실행한다.

```sh
python -m pip install matplotlib pandas numpy pillow
python scripts/plot_results.py results figures
```

원본 이미지에서 점수를 다시 계산하려면 팀 인계 ZIP을 준비한다. 아래는 CPU 재현 명령이다. 첫 실행에서 torch-fidelity가 Inception 가중치를 내려받는다. 로컬 가중치가 있으면 첫 분석 명령에 `--weights 파일경로`를 추가한다.

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-fidelity==0.3.0 numpy==2.3.5 pandas==2.2.3 scipy matplotlib pillow threadpoolctl
python scripts/score.py cellflux_bc_handoff.zip --out reproduced
python scripts/diagnostics.py reproduced
python scripts/compound_matching.py reproduced
python scripts/plot_results.py reproduced reproduced/figures
```

B파트는 반응 방향 cosine, 크기 오차, 특징 일치율과 선택적 MoA 지표를 측정한다. 현재 인계 자료에는 B 실측값이 없어 B–C 상관은 미산출 상태다. 실측값이 채워지면 아래 명령으로 두 plate의 키를 맞춰 결합한다. 먼저 확인할 조건은 ganetespib과 orantinib이다.

```sh
python scripts/compare_b.py results/condition_plate_scores.csv B_results.csv --out integrated
```

[팀 데이터 인계 안내](https://app.notion.com/p/B-C-42b78658b23d80b5b64edac78e877441) · [CellFlux 평가 코드](https://github.com/yuhui-zh15/CellFlux/blob/main/eval_fid.py) · [채널 변환 코드](https://github.com/yuhui-zh15/CellFlux/blob/main/training/data_utils.py)

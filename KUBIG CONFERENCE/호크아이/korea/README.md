# 한국 데이터 (zero-shot 평가용)

MMLandmarks로 학습한 모델이 한국 장소에서도 Ground → Satellite 검색을 하는지 보는 zero-shot 평가 세트입니다. 학습에는 쓰지 않고 평가에만 씁니다.

| 항목 | 수 |
|---|---|
| 장소(landmark) | 73곳 |
| 지상 사진 (query) | 537장, 장소당 3~10장 |
| 위성 영상 (gallery) | 418장 = 정답 73장(장소당 1장) + 오답 345장 |

데이터 파일(지상 사진, 위성 영상)은 레포에 넣지 않습니다.

## 출처

### 지상 사진

- 537장 모두 Wikimedia Commons에서 받았습니다.
- 장소별 Commons 카테고리는 Wikidata 항목(QID)으로 찾았습니다.
- 사진마다 작가, 라이선스, 원본 링크를 이 문서 맨 끝의 [지상 사진 출처 표](#지상-사진-출처-표)에 적었습니다.

### 위성 영상

- 국토위성(CAS500-1) ARD 영상을 국토지리정보원 국토정보플랫폼에서 받았습니다.
- 국토위성 영상은 국외 반출이 제한됩니다. 그래서 영상은 레포에 넣지 않았고, 다른 저장소에도 올리지 않았습니다. 평가는 국내 PC에서만 했습니다.
- 촬영 연도별 장수는 다음과 같습니다.

| 연도 | 정답 73장 | 오답 345장 |
|---|---|---|
| 2023 | 0 | 6 |
| 2024 | 5 | 5 |
| 2025 | 48 | 233 |
| 2026 | 20 | 101 |

## 수집 기준

지상 사진은 아래 순서로 골랐습니다. 데이터를 만든 스크립트와 로그에서 확인되는 내용만 적었습니다.

1. **후보 모으기**: 장소마다 Commons 카테고리의 파일을 모았고, 아래 조건에 걸리는 파일은 뺐습니다.
   - 허용하지 않는 라이선스
   - 사진의 GPS가 장소에서 1 km보다 먼 경우
   - 짧은 변이 336 px보다 작은 경우
   - 지원하지 않는 파일 형식
   - 파노라마
   - 파일 이름에 실내·항공 사진을 뜻하는 단어가 있는 경우 (`내부`, `aerial`, `inside`, `interior`, `indoor`, `throne`)

   같은 작가가 같은 날 찍은 사진은 한 묶음으로 보고, 묶음당 최대 5장, 장소당 최대 40장을 후보로 남겼습니다.
2. **1차 선택**: 후보 가운데 Claude가 먼저 467장을 골랐습니다.
3. **사람의 확인**: 사람이 사진을 눈으로 확인해 26장을 빼고 441장을 남겼습니다. 이때 장소 1곳(갑사)도 통째로 뺐습니다.
4. **앞선 선택과 합치기**: 서울 19곳은 11/27에 먼저 고른 사진 242장을 그대로 썼습니다. 이 가운데 최종 537장에 남은 것은 12곳의 114장입니다. 11/27에는 아래 방식으로 골랐습니다.
   - **후보**: 장소의 Commons 카테고리와 바로 아래 하위 카테고리(1단계)에서 모았습니다. 이름이 실내·소장품·지도·행사 등을 뜻하는 하위 카테고리는 열지 않았습니다.
   - **자동 제외**: jpg·png가 아닌 파일, 짧은 변이 336 px보다 작은 파일, CC BY·CC BY-SA·CC0·Public domain이 아니거나 NC·ND가 붙은 라이선스, GPS가 장소에서 1 km보다 먼 파일을 뺐습니다.
   - **40장 제한**: 남은 파일 가운데 큰 사진부터 장소당 최대 40장을 남겼습니다.
   - **사람의 선택**: 자동 분류 없이 사람이 눈으로 보고 건물 외관 사진을 골랐습니다.
   - **최소 장수**: 장소당 최소 3장 조건은 아래 6단계에서 다른 장소와 함께 적용했습니다.
5. **장소 정리**
   - 정답 위성 영상이 준비되지 않은 곳은 뺐습니다.
   - 따로 제외하기로 한 곳(광장시장, 서울올림픽주경기장과, 앞 단계에서 제외한 4곳)을 뺐습니다.
   - 같은 파일이 두 번 들어가지 않게 했습니다. 이번에 걸린 중복은 0건입니다.
6. **장수 맞추기**
   - 10장이 넘는 곳 10곳은 (작가, 촬영일) 묶음을 돌아가며 1장씩 골라 10장으로 줄였습니다. 묶음 안에서는 큰 사진부터 골랐습니다.
   - 3장이 안 되는 곳 12곳은 뺐습니다.

이렇게 해서 장소 73곳, 사진 537장이 남았습니다. 정답 장소에는 제주가 없고, 오답 위성 345장 중 6장은 제주 지역입니다.

시·도별 분포는 다음과 같습니다.

| 시·도 | 장소 | 지상 사진 |
|---|---|---|
| 서울 | 36 | 276 |
| 경기 | 8 | 49 |
| 경북 | 4 | 40 |
| 대구 | 5 | 37 |
| 부산 | 5 | 35 |
| 강원 | 5 | 27 |
| 전북 | 3 | 26 |
| 충남 | 4 | 26 |
| 인천 | 1 | 9 |
| 광주 | 1 | 6 |
| 전남 | 1 | 6 |

장소 종류별 지상 사진 수는 다음과 같습니다.

| 종류 | 사진 |
|---|---|
| 전통 건축·유적 | 159 |
| 종교 시설 | 119 |
| 학교 | 85 |
| 문화·전시 시설 | 55 |
| 경기장 | 49 |
| 기타 | 70 |

오답 위성 345장은 EPSG:5179 좌표의 1 km × 1 km 격자 칸에서 골랐습니다. 격자는 1,000 m 배수에 맞춰 나눴습니다.
- **오답끼리**: 격자 칸 단위라 서로 겹치지 않습니다.
- **정답 장소와의 거리**: 칸 중심이 후보 단계의 장소 좌표 262개(고유 좌표 204개) 모두에서 500 m 이상 떨어진 칸만 봤습니다. 정답 73곳의 1 km 상자와 겹치는 칸은 뺐습니다.
- **빈 영역**: 같은 날짜 영상만 이어 붙였고, 2 m 해상도에서 빈 픽셀이 하나도 없는 칸만 남겼습니다. 그런 날짜가 여럿이면 가장 최근 날짜를 썼습니다.
- **결과**: 이 조건을 만족한 칸은 441개였고, 그중 정답 상자와 겹치는 96칸을 빼고 남은 345칸을 모두 썼습니다.
- **구름**: 구름 마스크는 오답을 고르는 조건에 쓰지 않았습니다.

### 전처리

- **변환 방식**: 지상 사진과 위성 크롭 모두 `g2s.data._convert`로 336×336 PNG를 만들었습니다. 이 함수는 이미지를 RGB로 바꾼 뒤, 자르지 않고 `cv2.resize`(`INTER_LINEAR_EXACT`)로 336×336에 바로 맞춥니다.
- **지상 사진**: 정사각형이 아닌 사진은 가로세로 비율이 바뀝니다. 파일 확장자는 `.jpg`이지만 내용은 PNG입니다.
- **위성 영상**: 원본 크롭이 500×500 정사각형이라 비율이 바뀌지 않습니다.
- **확인**: 평가 코드는 시작할 때 모든 이미지가 336×336인지 확인합니다 (`g2s.evaluate.check_korea_data`). 이번 데이터는 이 확인을 통과했습니다.
- **id**: 이미지 id는 16자리 소문자 hex(sha1 앞 16자)입니다. 숫자로 읽히는 id는 쓰지 않았습니다. landmark_id는 1~73이며, (시·도, 이름) 순서로 붙였습니다.

## 라이선스

### 지상 사진

모두 Commons의 자유 라이선스 사진입니다. 상업 이용 금지(NC)나 변경 금지(ND) 조건이 붙은 사진, 라이선스를 알 수 없는 사진은 없습니다.

| 라이선스 | 사진 |
|---|---|
| CC BY-SA 4.0 | 234 |
| CC BY-SA 3.0 | 87 |
| CC BY-SA 2.0 | 56 |
| CC BY 4.0 | 53 |
| CC0 | 37 |
| CC BY 2.0 | 27 |
| Public domain | 17 |
| CC BY-SA 2.0 kr | 13 |
| CC BY 3.0 | 8 |
| CC BY-SA 3.0 de | 3 |
| CC BY 2.5 | 1 |
| CC BY 2.0 kr | 1 |

사진을 다시 쓸 때는 [지상 사진 출처 표](#지상-사진-출처-표)의 작가와 라이선스를 표시해야 합니다. BY-SA 사진은 같은 라이선스 조건도 따라야 합니다.

모든 지상 사진은 평가를 위해 336×336으로 변환했습니다. 자르지 않고 크기만 바꿨으므로 원본과 가로세로 비율이 다를 수 있습니다. CC 라이선스에 따라 이 변경 사실을 표시합니다.

### 위성 영상

국토위성 영상은 국외 반출이 제한되므로 레포에 넣지 않습니다. 위의 [출처](#출처)를 보세요.

## 형식

공식 MMLandmarks의 query/index 구조와 같습니다. 데이터 위치는 `configs/paths.yaml`의 `korea_data_root`에 적습니다.

```
<korea_data_root>/
├── query/
│   ├── ground/a/b/c/<id>.jpg        # 지상 사진 537장
│   ├── satellite/a/b/c/<id>.png     # 정답 위성 73장
│   ├── mml_query_ground.csv         # landmark_id, images (id를 공백으로 구분)
│   └── mml_query_satellite.csv      # landmark_id, images
└── index/
    ├── satellite/a/b/c/<id>.png     # 오답 위성 345장
    └── mml_index_satellite.csv      # images, lat, lon, year
```

`a/b/c`는 id의 앞 세 글자입니다.

## 실행 방법

```
# 학습한 run (ckpt_best.pt) -> <run_dir>/test_korea/
python scripts/run_eval.py --split korea --run exp3_separate_g2s4_seed427 --device cpu

# 공식 가중치 (R0) -> <output_dir>/R0_official/test_korea/
python scripts/run_eval.py --split korea --checkpoint <공식 weights_best.pth> --device cpu
```

- `--run`과 `--checkpoint` 중 하나만 줍니다.
- `--batch-size`(기본 16)와 `--num-workers`(기본 0)는 korea에서만 씁니다.
- 결과는 `test/`와 같은 형식으로 남습니다: `metrics_official.json`, `ranks.csv`, `retrieval_official.csv`.
- 평가는 데이터 확인부터 합니다. 결과가 이미 있으면 덮어쓰지 않고 멈춥니다.
- CPU에서는 fp32로 평가합니다. 아래 결과는 모두 CPU fp32로 냈고, 모델 하나에 66~84분 걸렸습니다.

## 결과

### 모델

| 이름 | run | 설명 |
|---|---|---|
| R0 | `R0_official` | 공식 MMLandmarks 가중치 |
| E0 | `e0_shared_g0s0_seed427` | backbone 고정, head만 학습 |
| SH-L8 | `exp1_shared_g8s8_seed427` | Shared, 마지막 8 block 학습 |
| G2S4 | `exp3_separate_g2s4_seed427` | Separate, Ground 2 block / Satellite 4 block 학습 |

### 지표

- **R@1, R@10**: 공식 평가 함수로 계산한 값입니다. 정답 위성 73장 안에서만 순위를 매깁니다. 무작위로 고를 때의 R@1은 100/73 = 1.37%입니다.
- **full R@1, full R@10**: 오답 345장을 포함한 위성 418장 안에서 순위를 매깁니다.

| 모델 | R@1 | R@10 | full R@1 | full R@10 |
|---|---|---|---|---|
| R0 | 11.73 | 51.96 | 6.89 | 27.19 |
| E0 | 10.80 | 47.49 | 4.66 | 26.63 |
| SH-L8 | 14.34 | 54.75 | 9.50 | 33.89 |
| G2S4 | 14.53 | 53.63 | 11.92 | 32.40 |

단위는 %이고 seed는 427 하나입니다. 각 run의 `test_korea/metrics_official.json`과 평가 로그에서 읽은 값입니다.

### 모델 간 차이와 95% 구간

차이(A − B, %p)의 95% 구간은 장소 단위 paired bootstrap으로 계산했습니다.

- 73곳을 복원 추출하고, 뽑힌 장소의 지상 사진은 모두 포함합니다.
- 10,000회 반복했고 seed는 427입니다.
- 모든 모델에 같은 재추출을 썼습니다.
- 구간은 2.5 / 97.5 백분위수입니다.

| 비교 | 지표 | 차이 | 95% 구간 | 0 포함 |
|---|---|---|---|---|
| G2S4 − E0 | R@1 | +3.72 | [−1.17, +9.11] | 예 |
| G2S4 − E0 | full R@1 | +7.26 | [+3.02, +12.03] | 아니요 |
| SH-L8 − E0 | R@1 | +3.54 | [−1.61, +8.76] | 예 |
| SH-L8 − E0 | full R@1 | +4.84 | [+0.74, +9.59] | 아니요 |
| G2S4 − SH-L8 | R@1 | +0.19 | [−5.24, +5.58] | 예 |
| G2S4 − SH-L8 | full R@1 | +2.42 | [−2.09, +6.85] | 예 |
| G2S4 − R0 | R@1 | +2.79 | [−2.71, +8.62] | 예 |
| G2S4 − R0 | full R@1 | +5.03 | [−0.20, +10.47] | 예 |
| SH-L8 − R0 | R@1 | +2.61 | [−1.33, +7.10] | 예 |
| SH-L8 − R0 | full R@1 | +2.61 | [−0.18, +5.92] | 예 |

- **73곳끼리의 R@1**: 다섯 비교 모두 구간에 0이 들어갑니다. 이 세트로는 모델 간 차이가 확실하지 않습니다.
- **full R@1**: G2S4 − E0와 SH-L8 − E0는 구간에 0이 들어가지 않습니다.
- **보정 후**: 10개 검정에 Bonferroni 보정을 하면 0을 벗어나는 것은 G2S4 − E0 full R@1 하나뿐입니다.

## 한계

- **seed 1개**: 모델마다 seed 427 하나만 평가했습니다. seed에 따른 변동은 위의 구간에 들어 있지 않습니다.
- **장소 73곳**: 장소 수가 적어 구간이 넓습니다. 서울에 장소 36곳, 사진 276장이 몰려 있습니다.
- **미국 점수와 직접 비교할 수 없음**: 공식 test와는 정답 장소 수, 오답 위성의 수와 구성, 사진 출처가 다릅니다. 무작위 기준점도 다릅니다. 같은 지표 이름이어도 숫자를 나란히 비교하지 않습니다.
- **제주 제외**: 정답 장소에는 제주가 없고, 오답 위성 345장 중 6장은 제주 지역입니다.
- **가까운 정답 장소**: 정답 위성의 1 km 상자가 서로 겹치는 쌍이 22개 있고, 관련된 장소는 28곳입니다. 지역별로는 서울 13쌍, 경북 3쌍, 충남·대구·경기 각 2쌍이고, 중심 사이 거리는 약 520~1,030 m입니다. 이런 장소는 한 위성 영상에 옆 장소의 건물이 함께 보일 수 있습니다. 그래도 정답은 장소당 위성 1장뿐이므로, 옆 장소의 위성을 고르면 오답으로 계산됩니다.

## 지상 사진 출처 표

최종 537장입니다. landmark_id 순서로 정렬했고, 장소 안에서는 원본 파일명 순서입니다.
- **id**: 데이터 폴더의 파일 이름입니다.
- **원본**: Commons 파일 페이지 링크입니다.

| # | id | 원본 파일명 | 장소 | 작가 | 라이선스 | 원본 |
|---|---|---|---|---|---|---|
| 1 | `535536fe9b094c40` | Gangneung Gymnasium Curling Centre (KOR).jpg | 강릉실내종합체육관 (강원) | Arne Müseler | CC BY-SA 3.0 de | [원본](https://commons.wikimedia.org/wiki/File:Gangneung_Gymnasium_Curling_Centre_%28KOR%29.jpg) |
| 2 | `d948f2f37c8d0292` | Gangneung Gymnasium Curling Centre.jpg | 강릉실내종합체육관 (강원) | Arne Müseler | CC BY-SA 3.0 de | [원본](https://commons.wikimedia.org/wiki/File:Gangneung_Gymnasium_Curling_Centre.jpg) |
| 3 | `91f37ab285732514` | Gangneung Gymnasium.jpg | 강릉실내종합체육관 (강원) | Christophe95 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gangneung_Gymnasium.jpg) |
| 4 | `6b8c1194a2e302db` | 20151009 최광모 SONY DSC-RX10 DSC04028 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151009_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04028_20151024.JPG) |
| 5 | `c3a2f74589854f32` | 20151010 최광모 SONY DSC-RX10 DSC04046 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04046_20151024.JPG) |
| 6 | `5877964f747b34c5` | 20151010 최광모 SONY DSC-RX10 DSC04051 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04051_20151024.JPG) |
| 7 | `2bc0c2896e0195fb` | 20151010 최광모 SONY DSC-RX10 DSC04052 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04052_20151024.JPG) |
| 8 | `772cc7cc010ddcd7` | 20151010 최광모 SONY DSC-RX10 DSC04054 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04054_20151024.JPG) |
| 9 | `8ee5e4ca2ba14dfc` | 20151010 최광모 SONY DSC-RX10 DSC04055 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04055_20151024.JPG) |
| 10 | `e82f6d7527dc565b` | 20151010 최광모 SONY DSC-RX10 DSC04056 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04056_20151024.JPG) |
| 11 | `e15701c0b769498f` | 20151010 최광모 SONY DSC-RX10 DSC04057 20151024.JPG | 강릉여자고등학교 (강원) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20151010_%EC%B5%9C%EA%B4%91%EB%AA%A8_SONY_DSC-RX10_DSC04057_20151024.JPG) |
| 12 | `d1480fe641d04fe9` | 2016년 7월 8일 강릉여자고등학교 DSC03438.jpg | 강릉여자고등학교 (강원) | 최광모 (Choe Kwangmo) | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2016%EB%85%84_7%EC%9B%94_8%EC%9D%BC_%EA%B0%95%EB%A6%89%EC%97%AC%EC%9E%90%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90_DSC03438.jpg) |
| 13 | `4d56f90fe04402ac` | Gangneung Girl's High School 3.jpg | 강릉여자고등학교 (강원) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Gangneung_Girl%27s_High_School_3.jpg) |
| 14 | `400c2cebfcedc435` | Alpensia 20170201 06 (31847205353).jpg | 알펜시아 노르딕 경기장 (강원) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Alpensia_20170201_06_%2831847205353%29.jpg) |
| 15 | `f87110d69b91b7ad` | Alpensia 20170202 09 (32659934005).jpg | 알펜시아 노르딕 경기장 (강원) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Alpensia_20170202_09_%2832659934005%29.jpg) |
| 16 | `d227ffc65e7da496` | Korea Special Olympics 18 (8377920133).jpg | 알펜시아 노르딕 경기장 (강원) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Special_Olympics_18_%288377920133%29.jpg) |
| 17 | `3596812c45a6853f` | Beobcheonsaji 01.JPG | 원주 법천사지 (강원) | Lawinc82 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Beobcheonsaji_01.JPG) |
| 18 | `1d8fd91568ebc966` | Beopcheonsa Temple Site, Wonju.jpg | 원주 법천사지 (강원) | Trainholic | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Beopcheonsa_Temple_Site,_Wonju.jpg) |
| 19 | `3f7087bcf8d1b217` | Beopcheonsa Temple Site.jpg | 원주 법천사지 (강원) | Trainholic | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Beopcheonsa_Temple_Site.jpg) |
| 20 | `533c3f0db2118877` | Flagpole Supports at Beopcheonsa Temple Site, Wonju.jpg | 원주 법천사지 (강원) | Trainholic | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Flagpole_Supports_at_Beopcheonsa_Temple_Site,_Wonju.jpg) |
| 21 | `6653f57bcd645308` | Flagpole Supports at Beopcheonsa Temple Site.jpg | 원주 법천사지 (강원) | Trainholic | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Flagpole_Supports_at_Beopcheonsa_Temple_Site.jpg) |
| 22 | `45d27af49671fc75` | Wonju Beopcheonsa Temple Site.jpg | 원주 법천사지 (강원) | Trainholic | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Wonju_Beopcheonsa_Temple_Site.jpg) |
| 23 | `f18cdd79cb099ca8` | Korea-Gangwon-Woljeongsa Worship Halls 1732&3-07.jpg | 월정사 (강원) | Steve46814 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gangwon-Woljeongsa_Worship_Halls_1732%263-07.jpg) |
| 24 | `12a098b2e1a827db` | Korea-Pyeongchang-Woljeongsa temple-Octagonal Nine Story Stone Pagoda-01.jpg | 월정사 (강원) | parhessiastes | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Pyeongchang-Woljeongsa_temple-Octagonal_Nine_Story_Stone_Pagoda-01.jpg) |
| 25 | `330f592edb10aaa4` | Korea-Pyeongchang-Woljeongsa-01.jpg | 월정사 (강원) | pcamp | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Pyeongchang-Woljeongsa-01.jpg) |
| 26 | `1fd1dfe743b6d8f6` | 월정사.jpg | 월정사 (강원) | Leejiwoong35 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9B%94%EC%A0%95%EC%82%AC.jpg) |
| 27 | `d4648bbe8c0a6418` | 월정사1.jpg | 월정사 (강원) | (c)한국불교문화사업단, culturalcorpsofkoreanbuddhism | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9B%94%EC%A0%95%EC%82%AC1.jpg) |
| 28 | `8b0949ef3d83fa19` | 2017-02-25 Kwanyang Middle School.jpg | 관양중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2017-02-25_Kwanyang_Middle_School.jpg) |
| 29 | `aeeeabdd05538c18` | 2017-02-25 Main building entrance and School lunch thread of Kwanyang Elementary School.jpg | 관양중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2017-02-25_Main_building_entrance_and_School_lunch_thread_of_Kwanyang_Elementary_School.jpg) |
| 30 | `c42bd9e9f92a47f8` | Kwanyang Middle School (platform).jpg | 관양중학교 (경기) | 고려 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kwanyang_Middle_School_%28platform%29.jpg) |
| 31 | `201840c52dbb0efc` | Kwanyang Middle School (school gate).jpg | 관양중학교 (경기) | 고려 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kwanyang_Middle_School_%28school_gate%29.jpg) |
| 32 | `6806bdba61993b9b` | Kwanyang Middle School, Photographed in the Hyundai house rooftop.jpg | 관양중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kwanyang_Middle_School,_Photographed_in_the_Hyundai_house_rooftop.jpg) |
| 33 | `03f5767cfa9267a9` | Kwanyang Middle School.jpg | 관양중학교 (경기) | 고려 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kwanyang_Middle_School.jpg) |
| 34 | `2dcf5bb47b26fb84` | External Wall remodeling during Anyang High School (1).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%281%29.jpg) |
| 35 | `e94d840212c3f9b6` | External Wall remodeling during Anyang High School (10).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%2810%29.jpg) |
| 36 | `b2ca35bed59394d1` | External Wall remodeling during Anyang High School (11).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%2811%29.jpg) |
| 37 | `cef72f538ce7a972` | External Wall remodeling during Anyang High School (2).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%282%29.jpg) |
| 38 | `8ff011a0fb961a2c` | External Wall remodeling during Anyang High School (3).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%283%29.jpg) |
| 39 | `76380a39cd9b943e` | External Wall remodeling during Anyang High School (4).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%284%29.jpg) |
| 40 | `8b77ac07892e9914` | External Wall remodeling during Anyang High School (5).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%285%29.jpg) |
| 41 | `01b06db33e9769a6` | External Wall remodeling during Anyang High School (6).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%286%29.jpg) |
| 42 | `7bc272500817b46a` | External Wall remodeling during Anyang High School (7).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%287%29.jpg) |
| 43 | `8ae07ba5737115d6` | External Wall remodeling during Anyang High School (8).jpg | 안양고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:External_Wall_remodeling_during_Anyang_High_School_%288%29.jpg) |
| 44 | `f87dbc35c019031b` | 2014년 11월 29일 안양대학교1.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2014%EB%85%84_11%EC%9B%94_29%EC%9D%BC_%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%901.jpg) |
| 45 | `1da55467680e23dc` | 2014년 12월 20일 안양대학교10.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2014%EB%85%84_12%EC%9B%94_20%EC%9D%BC_%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%9010.jpg) |
| 46 | `30dd47e70b434199` | 2014년 12월 20일 안양대학교11.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2014%EB%85%84_12%EC%9B%94_20%EC%9D%BC_%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%9011.jpg) |
| 47 | `edcd527e29fe1ea2` | 2014년 12월 20일 안양대학교12.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2014%EB%85%84_12%EC%9B%94_20%EC%9D%BC_%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%9012.jpg) |
| 48 | `dc8a10b64d87234f` | 2014년 12월 20일 안양대학교13.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2014%EB%85%84_12%EC%9B%94_20%EC%9D%BC_%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%9013.jpg) |
| 49 | `d4fb5fb95f671a19` | 2014년 12월 20일 안양대학교17.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2014%EB%85%84_12%EC%9B%94_20%EC%9D%BC_%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%9017.jpg) |
| 50 | `80dd14ebd8b22e41` | 20150127안양대학교 아름다운리더관117.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20150127%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%90_%EC%95%84%EB%A6%84%EB%8B%A4%EC%9A%B4%EB%A6%AC%EB%8D%94%EA%B4%80117.jpg) |
| 51 | `a0c0b4d5d2435957` | 20150127안양대학교1.jpg | 안양대학교 (경기) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20150127%EC%95%88%EC%96%91%EB%8C%80%ED%95%99%EA%B5%901.jpg) |
| 52 | `db91c3874a47e874` | Anyang University(AMJ).jpg | 안양대학교 (경기) | 칼빈500 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Anyang_University%28AMJ%29.jpg) |
| 53 | `5f7fef056585c07b` | A drill platform of Anyang Buheung Elementary School.jpg | 안양부흥초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:A_drill_platform_of_Anyang_Buheung_Elementary_School.jpg) |
| 54 | `7278cc988f9384b1` | Anyang Buheung Elementary School.jpg | 안양부흥초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anyang_Buheung_Elementary_School.jpg) |
| 55 | `d386e68ca5aebcc8` | Back gate of Anyang Buheung Elementary School.jpg | 안양부흥초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Back_gate_of_Anyang_Buheung_Elementary_School.jpg) |
| 56 | `b91cbdb1bbff70c9` | Main gate of Anyang Buheung Elementary School.jpg | 안양부흥초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Main_gate_of_Anyang_Buheung_Elementary_School.jpg) |
| 57 | `528494998f90f9a3` | Anyangseo Middle School, Photographed in the Neulpuren Apt.jpg | 안양서중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anyangseo_Middle_School,_Photographed_in_the_Neulpuren_Apt.jpg) |
| 58 | `458e018f6b17475e` | Anyangseo Middle School.jpg | 안양서중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anyangseo_Middle_School.jpg) |
| 59 | `6f3560e3432786e6` | Main gate in Anyangseo Middle School.jpg | 안양서중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Main_gate_in_Anyangseo_Middle_School.jpg) |
| 60 | `a836f9d1ce8d56df` | Parking lot of Anyangseo Middle School.jpg | 안양서중학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Parking_lot_of_Anyangseo_Middle_School.jpg) |
| 61 | `b3aa594d3a19ff97` | Anyang Yangji Elementary School.jpg | 안양양지초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anyang_Yangji_Elementary_School.jpg) |
| 62 | `df0a02d45ec6c4c1` | Back gate of Anyang Yangji Elementary School.jpg | 안양양지초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Back_gate_of_Anyang_Yangji_Elementary_School.jpg) |
| 63 | `c892a3aadf46e7e2` | Main gate in Anyang Yangji Elementary School.jpg | 안양양지초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Main_gate_in_Anyang_Yangji_Elementary_School.jpg) |
| 64 | `20d2f06f3c10998b` | Playground of Anyang Yangji Elementary School.jpg | 안양양지초등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Playground_of_Anyang_Yangji_Elementary_School.jpg) |
| 65 | `04407e6c0da28838` | 이현고등학교 image0.jpg | 이현고등학교 (경기) | 냠냠10 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90_image0.jpg) |
| 66 | `4d840e2fd829ffc6` | 이현고등학교 모습.jpg | 이현고등학교 (경기) | Nondurudu | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90_%EB%AA%A8%EC%8A%B5.jpg) |
| 67 | `a47b01c7d25ee77f` | 이현고등학교 사진.jpg | 이현고등학교 (경기) | Rogina 18 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90_%EC%82%AC%EC%A7%84.jpg) |
| 68 | `654e3bb89d4f6d0d` | 이현고등학교 정문.jpg | 이현고등학교 (경기) | 김지연여친 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90_%EC%A0%95%EB%AC%B8.jpg) |
| 69 | `3ed39cbc0cd84026` | 이현고등학교 학교 사진.jpg | 이현고등학교 (경기) | Rogina 18 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90_%ED%95%99%EA%B5%90_%EC%82%AC%EC%A7%84.jpg) |
| 70 | `4b18e047402e582c` | 이현고등학교.jpg | 이현고등학교 (경기) | 채채채 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EB%93%B1%ED%95%99%EA%B5%90.jpg) |
| 71 | `4d78c403373abe99` | 이현고의모습 1.jpg | 이현고등학교 (경기) | 그아악 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EC%9D%98%EB%AA%A8%EC%8A%B5_1.jpg) |
| 72 | `d94c051ecf67edb4` | 이현고의모습 2.jpg | 이현고등학교 (경기) | 그아악 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%B4%ED%98%84%EA%B3%A0%EC%9D%98%EB%AA%A8%EC%8A%B5_2.jpg) |
| 73 | `fc305a9d105042e9` | Attachment parking lot of Pyongchon Technical High School.jpg | 평촌과학기술고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Attachment_parking_lot_of_Pyongchon_Technical_High_School.jpg) |
| 74 | `e086a4ad7497dc63` | Entrance of Pyongchon Technical High School.jpg | 평촌과학기술고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Entrance_of_Pyongchon_Technical_High_School.jpg) |
| 75 | `f91e39a2972e12b2` | Main gate and Parking lot of Pyongchon Technical High School.jpg | 평촌과학기술고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Main_gate_and_Parking_lot_of_Pyongchon_Technical_High_School.jpg) |
| 76 | `d9dbebf6752caf7f` | Pyongchon Technical High School View Watched from Back of the Basketball court.jpg | 평촌과학기술고등학교 (경기) | 고려 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Pyongchon_Technical_High_School_View_Watched_from_Back_of_the_Basketball_court.jpg) |
| 77 | `4b05b4400ed94554` | Anapji 170825 by BazzlingBread.jpg | 경주 동궁과 월지 (경북) | DazzlingBead | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anapji_170825_by_BazzlingBread.jpg) |
| 78 | `91b86df5651c9c6d` | Anapji Night.jpg | 경주 동궁과 월지 (경북) | Ronnie Dayo | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anapji_Night.jpg) |
| 79 | `3aead8a673fb42b3` | Anapji pond, Korea.jpg | 경주 동궁과 월지 (경북) | By hyungname from Pixabay | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Anapji_pond,_Korea.jpg) |
| 80 | `ea75cdda9ed95e6a` | Donggung Palace and Wolji Pond in Gyeongju 동궁과 월지1.jpg | 경주 동궁과 월지 (경북) | Heera7 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Donggung_Palace_and_Wolji_Pond_in_Gyeongju_%EB%8F%99%EA%B6%81%EA%B3%BC_%EC%9B%94%EC%A7%801.jpg) |
| 81 | `82301271bbe304a4` | Gyeongju Donggung Palace and Wolji Pond (경주 동궁과 월지) 1.jpg | 경주 동궁과 월지 (경북) | Kouz14 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gyeongju_Donggung_Palace_and_Wolji_Pond_%28%EA%B2%BD%EC%A3%BC_%EB%8F%99%EA%B6%81%EA%B3%BC_%EC%9B%94%EC%A7%80%29_1.jpg) |
| 82 | `f506c77d024cfc2d` | Gyeongju Donggung Palace and Wolji Pond (경주 동궁과 월지) 2.jpg | 경주 동궁과 월지 (경북) | Kouz14 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gyeongju_Donggung_Palace_and_Wolji_Pond_%28%EA%B2%BD%EC%A3%BC_%EB%8F%99%EA%B6%81%EA%B3%BC_%EC%9B%94%EC%A7%80%29_2.jpg) |
| 83 | `e72db1fa16293750` | Water reflection of Donggung Palace in Wolji Pond at blue hour in Gyeongju South Korea.jpg | 경주 동궁과 월지 (경북) | Basile Morin | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Water_reflection_of_Donggung_Palace_in_Wolji_Pond_at_blue_hour_in_Gyeongju_South_Korea.jpg) |
| 84 | `cbd9fe9289270030` | 慶州-東宮和月池(雁鴨池)-夜景-01.jpg | 경주 동궁과 월지 (경북) | De-Shao Liu ( Terry850324 ) | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%E6%85%B6%E5%B7%9E-%E6%9D%B1%E5%AE%AE%E5%92%8C%E6%9C%88%E6%B1%A0%28%E9%9B%81%E9%B4%A8%E6%B1%A0%29-%E5%A4%9C%E6%99%AF-01.jpg) |
| 85 | `59e522daf02d755f` | 東宮, 月池, 雁鴨池, 慶州, 徐羅伐, 韓國, 南韓, 大韓民國, Donggung Palace, Wolji Pond, Gyeongju, South Korea, Republic of Korea, ROK, Daehan Minguk, 동궁과, 월지, 안압지, 경주시, 대한민국 (31877384318).jpg | 경주 동궁과 월지 (경북) | bryan... | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:%E6%9D%B1%E5%AE%AE,_%E6%9C%88%E6%B1%A0,_%E9%9B%81%E9%B4%A8%E6%B1%A0,_%E6%85%B6%E5%B7%9E,_%E5%BE%90%E7%BE%85%E4%BC%90,_%E9%9F%93%E5%9C%8B,_%E5%8D%97%E9%9F%93,_%E5%A4%A7%E9%9F%93%E6%B0%91%E5%9C%8B,_Donggung_Palace,_Wolji_Pond,_Gyeongju,_South_Korea,_Republic_of_Korea,_ROK,_Daehan_Minguk,_%EB%8F%99%EA%B6%81%EA%B3%BC,_%EC%9B%94%EC%A7%80,_%EC%95%88%EC%95%95%EC%A7%80,_%EA%B2%BD%EC%A3%BC%EC%8B%9C,_%EB%8C%80%ED%95%9C%EB%AF%BC%EA%B5%AD_%2831877384318%29.jpg) |
| 86 | `050f711298bc6c55` | 안압지 1.jpg | 경주 동궁과 월지 (경북) | HaeeunJin | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%88%EC%95%95%EC%A7%80_1.jpg) |
| 87 | `398a496655fc3947` | Daeseongjeon in Gyeongjuhyanggyo.jpg | 경주향교 (경북) | Qkqhrhkdtn | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Daeseongjeon_in_Gyeongjuhyanggyo.jpg) |
| 88 | `db7100bac7c16237` | Gyeongju Hyanggyo 1.jpg | 경주향교 (경북) | Christophe95 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gyeongju_Hyanggyo_1.jpg) |
| 89 | `3c5f244d8e5c0813` | Gyeongju Hyanggyo 2.jpg | 경주향교 (경북) | Christophe95 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gyeongju_Hyanggyo_2.jpg) |
| 90 | `000d877afd796837` | Korea-Gyeongju Hyanggyo-01.jpg | 경주향교 (경북) | Brian Yap (?) from Marrickville, Australia | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju_Hyanggyo-01.jpg) |
| 91 | `b579bc6b04dbbab8` | Korea-Gyeongju Hyanggyo-02.jpg | 경주향교 (경북) | Brian Yap (?) from Marrickville, Australia | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju_Hyanggyo-02.jpg) |
| 92 | `d098ffcf3337a5d3` | Korea-Gyeongju Hyanggyo-04.jpg | 경주향교 (경북) | Alain Seguin from Ottawa, Canada | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju_Hyanggyo-04.jpg) |
| 93 | `e54ecb9ece7a4a00` | Korea-Gyeongju Hyanggyo-05.jpg | 경주향교 (경북) | Alain Seguin from Ottawa, Canada | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju_Hyanggyo-05.jpg) |
| 94 | `f1e4736d433c165e` | Korea-Gyeongju Hyanggyo-Buildings and yard-01.jpg | 경주향교 (경북) | Alain Seguin at Flickr from Ottawa, Canada | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju_Hyanggyo-Buildings_and_yard-01.jpg) |
| 95 | `32ad17f283cfdd21` | Korea-Gyeongju Hyanggyo-Gate-01.jpg | 경주향교 (경북) | Alain Seguin at Flickr from Ottawa, Canada | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju_Hyanggyo-Gate-01.jpg) |
| 96 | `db3589d33d52bb6b` | Myeongryundang in GyeongjuHyanggyo Local Confucian school.jpg | 경주향교 (경북) | Qkqhrhkdtn | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Myeongryundang_in_GyeongjuHyanggyo_Local_Confucian_school.jpg) |
| 97 | `84c47b3f41c2fdf2` | AAM9068경주분황사모전석탑국보제30호.jpg | 분황사 (경북) | 한솔임 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:AAM9068%EA%B2%BD%EC%A3%BC%EB%B6%84%ED%99%A9%EC%82%AC%EB%AA%A8%EC%A0%84%EC%84%9D%ED%83%91%EA%B5%AD%EB%B3%B4%EC%A0%9C30%ED%98%B8.jpg) |
| 98 | `34dfd4e78b14f486` | Bunhwangsa 01.JPG | 분황사 (경북) | hyolee2 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Bunhwangsa_01.JPG) |
| 99 | `25e12694c1bdbe26` | Bunhwangsa 02.JPG | 분황사 (경북) | hyolee2 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Bunhwangsa_02.JPG) |
| 100 | `4306a7d408a06502` | Bunhwangsa Pagode.JPG | 분황사 (경북) | Holger Ebermann, selbst fotografiert | CC BY-SA 3.0 de | [원본](https://commons.wikimedia.org/wiki/File:Bunhwangsa_Pagode.JPG) |
| 101 | `7505a04ef3a2873c` | Bunhwangsa Temple.jpg | 분황사 (경북) | Adil | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Bunhwangsa_Temple.jpg) |
| 102 | `0a1456c78ecfc971` | Gyeongju Bunhwangsa Mojeonseoktap shot by Black207 for WLM 2016.jpg | 분황사 (경북) | Black207 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gyeongju_Bunhwangsa_Mojeonseoktap_shot_by_Black207_for_WLM_2016.jpg) |
| 103 | `4643c051436e2e3c` | Korea-Gyeongju-Bunhwangsa seoktap-01.jpg | 분황사 (경북) | rinux (a flickr user) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju-Bunhwangsa_seoktap-01.jpg) |
| 104 | `844b92cb3bfa6e10` | Korea-Gyeongju-Bunhwangsa-Bogwangjeon hall-01.jpg | 분황사 (경북) | Alain Seguin from Ottawa, Canada | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Gyeongju-Bunhwangsa-Bogwangjeon_hall-01.jpg) |
| 105 | `bad393ce4b9c901e` | 경주분황사 모전석탑.jpg | 분황사 (경북) | BAEK SEOK BUN | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B2%BD%EC%A3%BC%EB%B6%84%ED%99%A9%EC%82%AC_%EB%AA%A8%EC%A0%84%EC%84%9D%ED%83%91.jpg) |
| 106 | `eda44665115cee66` | 분황사 모전석탑.jpg | 분황사 (경북) | Ronnie Dayo | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%B6%84%ED%99%A9%EC%82%AC_%EB%AA%A8%EC%A0%84%EC%84%9D%ED%83%91.jpg) |
| 107 | `cb7f13dfffcc653b` | Cheomseongdae Night Blue.jpg | 첨성대 (경북) | Brinacor | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Cheomseongdae_Night_Blue.jpg) |
| 108 | `6f68cfb5a59314f0` | Cheomseongdae Observatory (경주 첨성대) 1.jpg | 첨성대 (경북) | Kouz14 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Cheomseongdae_Observatory_%28%EA%B2%BD%EC%A3%BC_%EC%B2%A8%EC%84%B1%EB%8C%80%29_1.jpg) |
| 109 | `4e3009b25430f51f` | Cheomseongdae-Observatorium.jpg | 첨성대 (경북) | Buckodoc | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Cheomseongdae-Observatorium.jpg) |
| 110 | `b2633565f02791b4` | Observatoire astronomique de Cheomseongdae la nuit.jpg | 첨성대 (경북) | Salam i yéyo | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Observatoire_astronomique_de_Cheomseongdae_la_nuit.jpg) |
| 111 | `9d5f9568b91c863a` | 瞻星台, 瞻星臺, 慶州, 徐羅伐, 韓國, 南韓, 大韓民國, Chomsongdae, Gyeongju, South Korea, Republic of Korea, ROK, Daehan Minguk, 첨성대, 경주시, 대한민국 (45749212821).jpg | 첨성대 (경북) | bryan... | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:%E7%9E%BB%E6%98%9F%E5%8F%B0,_%E7%9E%BB%E6%98%9F%E8%87%BA,_%E6%85%B6%E5%B7%9E,_%E5%BE%90%E7%BE%85%E4%BC%90,_%E9%9F%93%E5%9C%8B,_%E5%8D%97%E9%9F%93,_%E5%A4%A7%E9%9F%93%E6%B0%91%E5%9C%8B,_Chomsongdae,_Gyeongju,_South_Korea,_Republic_of_Korea,_ROK,_Daehan_Minguk,_%EC%B2%A8%EC%84%B1%EB%8C%80,_%EA%B2%BD%EC%A3%BC%EC%8B%9C,_%EB%8C%80%ED%95%9C%EB%AF%BC%EA%B5%AD_%2845749212821%29.jpg) |
| 112 | `b22b4c85f1d90751` | 경주 첨성대의 아침.jpg | 첨성대 (경북) | BAEK SEOK BUN | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B2%BD%EC%A3%BC_%EC%B2%A8%EC%84%B1%EB%8C%80%EC%9D%98_%EC%95%84%EC%B9%A8.jpg) |
| 113 | `905a227e5d401221` | 첨성대 (옆면) (Cheomseongdae 2016).jpg | 첨성대 (경북) | JAYCHI | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%B2%A8%EC%84%B1%EB%8C%80_%28%EC%98%86%EB%A9%B4%29_%28Cheomseongdae_2016%29.jpg) |
| 114 | `d1bca7d125523456` | 첨성대 Cheomseongdae.jpg | 첨성대 (경북) | Heera7 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%B2%A8%EC%84%B1%EB%8C%80_Cheomseongdae.jpg) |
| 115 | `caf78b161d833f66` | 첨성대 spring.jpg | 첨성대 (경북) | Ronnie Dayo | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%B2%A8%EC%84%B1%EB%8C%80_spring.jpg) |
| 116 | `77cf00fdc391a987` | 첨성대-Cheomseongdae-1.jpg | 첨성대 (경북) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%B2%A8%EC%84%B1%EB%8C%80-Cheomseongdae-1.jpg) |
| 117 | `e99138701fbdfff8` | 20250628 Gwangju-Kia Champions Field Jjw 001.png | 광주-기아 챔피언스 필드 (광주) | Jjw | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20250628_Gwangju-Kia_Champions_Field_Jjw_001.png) |
| 118 | `5bf0a2d9cfc409b6` | 20250628 Gwangju-Kia Champions Field Jjw 002.png | 광주-기아 챔피언스 필드 (광주) | Jjw | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20250628_Gwangju-Kia_Champions_Field_Jjw_002.png) |
| 119 | `0943d2b8de73bc3c` | 20250628 Gwangju-Kia Champions Field Jjw 003.png | 광주-기아 챔피언스 필드 (광주) | Jjw | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20250628_Gwangju-Kia_Champions_Field_Jjw_003.png) |
| 120 | `eedd0a5d20659091` | Gwangju Kia Champions Field View 02.jpg | 광주-기아 챔피언스 필드 (광주) | Kastrot | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gwangju_Kia_Champions_Field_View_02.jpg) |
| 121 | `cbddb188b98085af` | Gwangju Kia Champions Field View 03.jpg | 광주-기아 챔피언스 필드 (광주) | Kastrot | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gwangju_Kia_Champions_Field_View_03.jpg) |
| 122 | `a38911da4cdb39a7` | Gwangju Kia Champions Field View 04.jpg | 광주-기아 챔피언스 필드 (광주) | Kastrot | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gwangju_Kia_Champions_Field_View_04.jpg) |
| 123 | `5199c5d3fa198dc4` | 7경 경상감영.jpg | 경상감영 (대구) | 대구광역시 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:7%EA%B2%BD_%EA%B2%BD%EC%83%81%EA%B0%90%EC%98%81.jpg) |
| 124 | `778fa2db32f4a87e` | Amlou2518 선화당.jpg | 경상감영 (대구) | Amlou2518 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Amlou2518_%EC%84%A0%ED%99%94%EB%8B%B9.jpg) |
| 125 | `9eb4217409de17d5` | Amlou2518 징청각.jpg | 경상감영 (대구) | Amlou2518 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Amlou2518_%EC%A7%95%EC%B2%AD%EA%B0%81.jpg) |
| 126 | `db8112077db98549` | 선화당 (2 ).jpg | 경상감영 (대구) | 최옥석 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%84%A0%ED%99%94%EB%8B%B9_%282_%29.jpg) |
| 127 | `8c444f3c869aa905` | 선화당 (3 ).jpg | 경상감영 (대구) | 최옥석 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%84%A0%ED%99%94%EB%8B%B9_%283_%29.jpg) |
| 128 | `0a58b4c1a04d0a82` | 징청각 (2 ).jpg | 경상감영 (대구) | 최옥석 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A7%95%EC%B2%AD%EA%B0%81_%282_%29.jpg) |
| 129 | `4fdf01e2b9e7d365` | Gyesan Cathedral by Contax3.jpg | 계산성당 (대구) | Contax3 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gyesan_Cathedral_by_Contax3.jpg) |
| 130 | `f13ff649f0d0aaad` | Kyesan Cathedral Front.jpg | 계산성당 (대구) | Himuka tachibana | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Kyesan_Cathedral_Front.jpg) |
| 131 | `32f4e00dba7e8e3b` | Our Lady of Lourdes Cathedral, Daegu.jpg | 계산성당 (대구) | Šolon | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Our_Lady_of_Lourdes_Cathedral,_Daegu.jpg) |
| 132 | `1aa36854369f7a2c` | 계산동 성당 ( 6 ).jpg | 계산성당 (대구) | 최옥석 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B3%84%EC%82%B0%EB%8F%99_%EC%84%B1%EB%8B%B9_%28_6_%29.jpg) |
| 133 | `c30dc9586d28db9b` | 계산동 성당 (4 ).jpg | 계산성당 (대구) | 최옥석 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B3%84%EC%82%B0%EB%8F%99_%EC%84%B1%EB%8B%B9_%284_%29.jpg) |
| 134 | `d8551cef974a47ca` | 계산동 성당 측면.jpg | 계산성당 (대구) | 나같은애어때 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B3%84%EC%82%B0%EB%8F%99_%EC%84%B1%EB%8B%B9_%EC%B8%A1%EB%A9%B4.jpg) |
| 135 | `6a147d3aaea3464f` | 계산동 성당(5 ).jpg | 계산성당 (대구) | 최옥석 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B3%84%EC%82%B0%EB%8F%99_%EC%84%B1%EB%8B%B9%285_%29.jpg) |
| 136 | `cba5edb2533083dd` | 계산동 성장 정면 2.jpg | 계산성당 (대구) | 나같은애어때 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B3%84%EC%82%B0%EB%8F%99_%EC%84%B1%EC%9E%A5_%EC%A0%95%EB%A9%B4_2.jpg) |
| 137 | `0e45b38ccb756e1a` | 계산성당.jpg | 계산성당 (대구) | 기여자 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B3%84%EC%82%B0%EC%84%B1%EB%8B%B9.jpg) |
| 138 | `9f2a6005fe0f86d1` | 대구 계산성당.jpg | 계산성당 (대구) | Posiguy | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%8C%80%EA%B5%AC_%EA%B3%84%EC%82%B0%EC%84%B1%EB%8B%B9.jpg) |
| 139 | `0196e64c5b955a06` | 20230427 국채보상운동기념관.jpg | 국채보상운동기념공원 (대구) | NZ 토끼들 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20230427_%EA%B5%AD%EC%B1%84%EB%B3%B4%EC%83%81%EC%9A%B4%EB%8F%99%EA%B8%B0%EB%85%90%EA%B4%80.jpg) |
| 140 | `6f9e1c18bd569665` | Dalgubeol Grand Bell in Daegu.jpg | 국채보상운동기념공원 (대구) | Timber Tank from Anseong, South Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Dalgubeol_Grand_Bell_in_Daegu.jpg) |
| 141 | `120779ac8b87570e` | National Debt Repayment Movement Park-1.jpg | 국채보상운동기념공원 (대구) | Syonsi This photo was taken with Nexus One | Public domain | [원본](https://commons.wikimedia.org/wiki/File:National_Debt_Repayment_Movement_Park-1.jpg) |
| 142 | `12b859addbca2c31` | Daegu Samseong Lions Park.jpg | 대구삼성라이온즈파크 (대구) | Neoalpha | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Samseong_Lions_Park.jpg) |
| 143 | `8828daf3912198f0` | Daegu Samsung Lions Park First Base View.jpg | 대구삼성라이온즈파크 (대구) | 한림 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Samsung_Lions_Park_First_Base_View.jpg) |
| 144 | `3eaf0da29391d705` | Daegu Samsung Lions Park Nightscape.jpg | 대구삼성라이온즈파크 (대구) | 한림 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Samsung_Lions_Park_Nightscape.jpg) |
| 145 | `c538a18849c0e29a` | Daegu Samsung Lions Park Outfield seat on September 1st, 2016.jpg | 대구삼성라이온즈파크 (대구) | Choi2451 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Samsung_Lions_Park_Outfield_seat_on_September_1st,_2016.jpg) |
| 146 | `447038d443808bfe` | Daegu Samsung Lions Park third base Infield seat on June 3rd, 2016.jpg | 대구삼성라이온즈파크 (대구) | Choi2451 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Samsung_Lions_Park_third_base_Infield_seat_on_June_3rd,_2016.jpg) |
| 147 | `9c7228250aba38b5` | Samsung Lions Park on October 3rd, 2016.jpg | 대구삼성라이온즈파크 (대구) | Choi2451 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Samsung_Lions_Park_on_October_3rd,_2016.jpg) |
| 148 | `8f5eab96379c684b` | Samsung Lions Park on October 4rd, 2016.jpg | 대구삼성라이온즈파크 (대구) | Choi2451 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Samsung_Lions_Park_on_October_4rd,_2016.jpg) |
| 149 | `70abb63001f2bc36` | Samsung Lions Park on September 24th, 2016.jpg | 대구삼성라이온즈파크 (대구) | Choi2451 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Samsung_Lions_Park_on_September_24th,_2016.jpg) |
| 150 | `36106761a3abfda9` | Samsung Lions Park on September 25th, 2016.jpg | 대구삼성라이온즈파크 (대구) | Choi2451 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Samsung_Lions_Park_on_September_25th,_2016.jpg) |
| 151 | `2d0f600a530cac16` | 삼성라이온즈파크.jpg | 대구삼성라이온즈파크 (대구) | 기여자 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%82%BC%EC%84%B1%EB%9D%BC%EC%9D%B4%EC%98%A8%EC%A6%88%ED%8C%8C%ED%81%AC.jpg) |
| 152 | `73f0a212cf4fa315` | DGStadium1.jpg | 대구스타디움 (대구) | Dittwjfsdgkvkdjg | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:DGStadium1.jpg) |
| 153 | `459e1280511b79a2` | DGStadium3.jpg | 대구스타디움 (대구) | Dittwjfsdgkvkdjg | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:DGStadium3.jpg) |
| 154 | `ee9be453c392e9e7` | Daegu Stadium exterior.jpg | 대구스타디움 (대구) | Haena96 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Stadium_exterior.jpg) |
| 155 | `8526312094a2e51c` | Daegu Stadium internal.jpg | 대구스타디움 (대구) | Haena96 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Stadium_internal.jpg) |
| 156 | `583d9fdd009d7dfa` | Daegu Stadium.JPG | 대구스타디움 (대구) | ko:user:Av3037 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Stadium.JPG) |
| 157 | `8f59fe33e7fa5031` | Daegu Stadium2.jpg | 대구스타디움 (대구) | Av3037 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu_Stadium2.jpg) |
| 158 | `9113f14914b04be9` | Daegu.Stadium.original.2167.jpg | 대구스타디움 (대구) | Oscarwong55 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Daegu.Stadium.original.2167.jpg) |
| 159 | `7a9697f15703e840` | 대구스타디움.jpg | 대구스타디움 (대구) | 기여자 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%8C%80%EA%B5%AC%EC%8A%A4%ED%83%80%EB%94%94%EC%9B%80.jpg) |
| 160 | `9f3873f3f48c3218` | Gudeok Stadium 1.JPG | 구덕운동장 (부산) | WAKA77 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Gudeok_Stadium_1.JPG) |
| 161 | `6c38ace6f9bdbf76` | Gudeok Stadium 2.JPG | 구덕운동장 (부산) | WAKA77 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Gudeok_Stadium_2.JPG) |
| 162 | `59f11ec8602b4d56` | Gudeok Stadium 3.JPG | 구덕운동장 (부산) | WAKA77 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Gudeok_Stadium_3.JPG) |
| 163 | `cad86000a2ad71a5` | Beomeosa IMG 20161006 131706.jpg | 범어사 (부산) | G41rn8 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Beomeosa_IMG_20161006_131706.jpg) |
| 164 | `f45497f2af8218cf` | Beomeosa temple - panoramio.jpg | 범어사 (부산) | michiel1972 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Beomeosa_temple_-_panoramio.jpg) |
| 165 | `6b22f5206e9b3bde` | Beomeosa-temple-busan-hillside.jpg | 범어사 (부산) | Chuckupd | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Beomeosa-temple-busan-hillside.jpg) |
| 166 | `564b05b2b092e8c9` | Front exterior view of Beomeosa temple with three stairs and blue sky in Busan South Korea.jpg | 범어사 (부산) | Basile Morin | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Front_exterior_view_of_Beomeosa_temple_with_three_stairs_and_blue_sky_in_Busan_South_Korea.jpg) |
| 167 | `a12366b5562a2a84` | Korea-Busan-Beomeosa-Bojeru-01.jpg | 범어사 (부산) | by avantsteve | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Busan-Beomeosa-Bojeru-01.jpg) |
| 168 | `fdc0de5622184f32` | Korea-Busan-Beomeosa-Cheonwangmun-01.jpg | 범어사 (부산) | by avantsteve | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Busan-Beomeosa-Cheonwangmun-01.jpg) |
| 169 | `c0594b4d53dbb6ad` | 梵魚寺 地藏殿.jpg | 범어사 (부산) | De-Shao Liu ( Terry850324 ) | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%E6%A2%B5%E9%AD%9A%E5%AF%BA_%E5%9C%B0%E8%97%8F%E6%AE%BF.jpg) |
| 170 | `f48105d4647597ab` | 범어사 조계문1.jpg | 범어사 (부산) | Mansegmj | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%B2%94%EC%96%B4%EC%82%AC_%EC%A1%B0%EA%B3%84%EB%AC%B81.jpg) |
| 171 | `1318ce5129753e12` | 부산 범어사 삼층석탑.jpg | 범어사 (부산) | Korea Heritage Service | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%B6%80%EC%82%B0_%EB%B2%94%EC%96%B4%EC%82%AC_%EC%82%BC%EC%B8%B5%EC%84%9D%ED%83%91.jpg) |
| 172 | `98da7ee92083c012` | 비로전앞 석탑.jpg | 범어사 (부산) | 이차우 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%B9%84%EB%A1%9C%EC%A0%84%EC%95%9E_%EC%84%9D%ED%83%91.jpg) |
| 173 | `58659eccf1af5828` | A View of BEXCO.jpg | 벡스코 (부산) | Chris Yunker | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:A_View_of_BEXCO.jpg) |
| 174 | `3f6fde5300bc8a78` | BECXO - panoramio.jpg | 벡스코 (부산) | michiel1972 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:BECXO_-_panoramio.jpg) |
| 175 | `f0166f8796831985` | BEXCO (rear) - panoramio.jpg | 벡스코 (부산) | michiel1972 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:BEXCO_%28rear%29_-_panoramio.jpg) |
| 176 | `64c902117de02a2c` | BEXCO - panoramio.jpg | 벡스코 (부산) | 유리오빠 | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:BEXCO_-_panoramio.jpg) |
| 177 | `3bb7ca8006b03bcb` | BEXCO Auditorium.jpg | 벡스코 (부산) | Chris Yunker | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:BEXCO_Auditorium.jpg) |
| 178 | `5320a7dfd7d797a8` | BEXCO Convention Center.jpg | 벡스코 (부산) | InSapphoWeTrust | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:BEXCO_Convention_Center.jpg) |
| 179 | `33769f29d54464b7` | BEXCO and Plaza.jpg | 벡스코 (부산) | Chris Yunker | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:BEXCO_and_Plaza.jpg) |
| 180 | `7126cdac20dd9f15` | BEXCO.jpg | 벡스코 (부산) | user:Lsm8895 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:BEXCO.jpg) |
| 181 | `e4c750154d6290c2` | Busan BEXCO.JPG | 벡스코 (부산) | Av3037 ( talk / Contributions ) at the Korean Wikipedia | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Busan_BEXCO.JPG) |
| 182 | `2c722be628d5d2bd` | Busan BEXCO.jpg | 벡스코 (부산) | Michiel1972 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Busan_BEXCO.jpg) |
| 183 | `e5caeccc04a7891b` | Busan Museum at Day.png | 부산광역시립박물관 (부산) | neepster | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Busan_Museum_at_Day.png) |
| 184 | `de935710c125defc` | Busan Museum.jpg | 부산광역시립박물관 (부산) | neepster | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Busan_Museum.jpg) |
| 185 | `89ee13888a3fd696` | Busan museum.JPG | 부산광역시립박물관 (부산) | hyolee2 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Busan_museum.JPG) |
| 186 | `706a49f31b3a9bf3` | Front of Busan museum.jpg | 부산광역시립박물관 (부산) | Db9023 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Front_of_Busan_museum.jpg) |
| 187 | `1b0479132e13df86` | Memorial hall of provisional capital06.JPG | 임시수도기념관 (부산) | hyolee2 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Memorial_hall_of_provisional_capital06.JPG) |
| 188 | `e4e6f0e792ee59d5` | Provisional Capital Memorial Hall 11-10471.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_11-10471.jpg) |
| 189 | `e005281e29ce7366` | Provisional Capital Memorial Hall 11-10472.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_11-10472.jpg) |
| 190 | `f80a056bca1b27f7` | Provisional Capital Memorial Hall 11-10518.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_11-10518.jpg) |
| 191 | `8348e4872843e388` | Provisional Capital Memorial Hall 11-10520.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_11-10520.jpg) |
| 192 | `11ca96a211dfa58f` | Provisional Capital Memorial Hall 11-10523.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_11-10523.jpg) |
| 193 | `62f5345d4ba18ae5` | Provisional Capital Memorial Hall 11-10525.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_11-10525.jpg) |
| 194 | `d2c85c2f0b04b229` | Provisional Capital Memorial Hall Gallery 11-10522.jpg | 임시수도기념관 (부산) | Steve46814 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Provisional_Capital_Memorial_Hall_Gallery_11-10522.jpg) |
| 195 | `082fbbc77f008530` | 20200717 215214unidentified places in south korea IMG 4026.jpg | 63빌딩 (서울) | Choi Kwang-mo | CC0 | [원본](https://commons.wikimedia.org/wiki/File:20200717_215214unidentified_places_in_south_korea_IMG_4026.jpg) |
| 196 | `5bc2790f7fe53377` | 63 Building.jpg | 63빌딩 (서울) | Sebastian Hoering | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:63_Building.jpg) |
| 197 | `ca13340e7ea45cd5` | 63buildingdawn.jpg | 63빌딩 (서울) | User:DaronDierkes | Public domain | [원본](https://commons.wikimedia.org/wiki/File:63buildingdawn.jpg) |
| 198 | `0e8131dbb01a6b72` | Han River Seoul skyline Pixabay 1214950.jpg | 63빌딩 (서울) | USAGI\_POST | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Han_River_Seoul_skyline_Pixabay_1214950.jpg) |
| 199 | `939f9091ad0b12f9` | Seoul Building63.jpg | 63빌딩 (서울) | Pavel Kanzelsberger | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Building63.jpg) |
| 200 | `ad52a4a3fb741ef2` | Yeouido Hangang Park from Mapo Bridge 1.jpg | 63빌딩 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_Hangang_Park_from_Mapo_Bridge_1.jpg) |
| 201 | `739e9d61a98ae294` | Yeouido sunset seen from Dongjak Bridge 20230726.jpg | 63빌딩 (서울) | Ox1997cow | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_sunset_seen_from_Dongjak_Bridge_20230726.jpg) |
| 202 | `6cc60dd68a97fde5` | 20150427최광모108.JPG | YTN서울타워 (서울) | 최광모 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20150427%EC%B5%9C%EA%B4%91%EB%AA%A8108.JPG) |
| 203 | `3782889ef9e89fc8` | Korea A View From Dongjakdaegyo 07 (14856017555).jpg | YTN서울타워 (서울) | Republic of Korea from Seoul, Republic of Korea | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Korea_A_View_From_Dongjakdaegyo_07_%2814856017555%29.jpg) |
| 204 | `c116ea9715ce8a9c` | N Seoul Tower 20151117 173854-01 (23161584130).jpg | YTN서울타워 (서울) | Patrick Park from Tucson, AZ, United States | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:N_Seoul_Tower_20151117_173854-01_%2823161584130%29.jpg) |
| 205 | `aed3e19d820874cc` | N-Seoul-Tower and Namsan Park (26876783888).jpg | YTN서울타워 (서울) | FLASHPACKER TRAVELGUIDE | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:N-Seoul-Tower_and_Namsan_Park_%2826876783888%29.jpg) |
| 206 | `de10173385faa273` | Namsan Tower, Seoul - Namsan2299.jpg | YTN서울타워 (서울) | lumoplank | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Namsan_Tower,_Seoul_-_Namsan2299.jpg) |
| 207 | `3c539b579100fd5c` | Namsan and Han River 2022.jpg | YTN서울타워 (서울) | Ox1997cow | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Namsan_and_Han_River_2022.jpg) |
| 208 | `393bdba202ce05f4` | Seoul Tower Silhouette - Horizontal (11513079686).jpg | YTN서울타워 (서울) | travel oriented from Manila, Philippines | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Tower_Silhouette_-_Horizontal_%2811513079686%29.jpg) |
| 209 | `33a5a7ec27ecbfbd` | Seoul Tower, Seoul.jpg | YTN서울타워 (서울) | TWNB | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Tower,_Seoul.jpg) |
| 210 | `7488846b6669103f` | Seoul Weather 20160826 03 (29129190852).jpg | YTN서울타워 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Weather_20160826_03_%2829129190852%29.jpg) |
| 211 | `599cd39d142efe4a` | Gaeunsa Botasa.jpg | 개운사 (서울) (서울) | EO, TAE-SU | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa_Botasa.jpg) |
| 212 | `390e79568bbd4d11` | Gaeunsa Daeungjeon.jpg | 개운사 (서울) (서울) | EO, TAE-SU | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa_Daeungjeon.jpg) |
| 213 | `faefcfc122c1aebb` | Gaeunsa Geumryunjeon.jpg | 개운사 (서울) (서울) | EO, TAE-SU | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa_Geumryunjeon.jpg) |
| 214 | `9cf66a378aab58fe` | Gaeunsa maingate.jpg | 개운사 (서울) (서울) | EO, TAE-SU | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa_maingate.jpg) |
| 215 | `313faf80d5f3ae71` | Gaeunsa maingate2.jpg | 개운사 (서울) (서울) | EO, TAE-SU | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa_maingate2.jpg) |
| 216 | `e98081e400e09f1e` | Gaeunsa temple 개운사 41.jpg | 개운사 (서울) (서울) | Mannaa mohamed | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa_temple_%EA%B0%9C%EC%9A%B4%EC%82%AC_41.jpg) |
| 217 | `a1215197639a364a` | Gaeunsa.jpg | 개운사 (서울) (서울) | EO, TAE-SU | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gaeunsa.jpg) |
| 218 | `0be600d60ac49698` | National Museum of Korea, Seoul (2) (40236586235).jpg | 국립중앙박물관 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:National_Museum_of_Korea,_Seoul_%282%29_%2840236586235%29.jpg) |
| 219 | `504abe54384d531e` | National Museum of Korea, Seoul (3) (41131647871).jpg | 국립중앙박물관 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:National_Museum_of_Korea,_Seoul_%283%29_%2841131647871%29.jpg) |
| 220 | `ff3379ffee36dac7` | National Museum of Korea, Seoul (4) (41131638041).jpg | 국립중앙박물관 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:National_Museum_of_Korea,_Seoul_%284%29_%2841131638041%29.jpg) |
| 221 | `b348caff6a00debc` | Seoul Weather 20160826 07 (29129177862).jpg | 국립중앙박물관 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Weather_20160826_07_%2829129177862%29.jpg) |
| 222 | `11422eeb6d3d216f` | Seoul Yonasangu Fall 06 (15513544277).jpg | 국립중앙박물관 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Yonasangu_Fall_06_%2815513544277%29.jpg) |
| 223 | `6c32a931342090a6` | Museum of Traditional Korean Music 001.JPG | 국악박물관 (서울) | User:Piotrus | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Museum_of_Traditional_Korean_Music_001.JPG) |
| 224 | `8f3ac892ec13e772` | Museum of Traditional Korean Music 002.JPG | 국악박물관 (서울) | User:Piotrus | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Museum_of_Traditional_Korean_Music_002.JPG) |
| 225 | `a65458adf452003b` | Museum of Traditional Korean Music 003.JPG | 국악박물관 (서울) | User:Piotrus | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Museum_of_Traditional_Korean_Music_003.JPG) |
| 226 | `eefbdf69a1d890ae` | 2025-03-15 내란수괴 윤석열 파면 촉구 더불어민주당 국회의원 도보행진 004.jpg | 국회의사당 (서울) | ChongDae | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2025-03-15_%EB%82%B4%EB%9E%80%EC%88%98%EA%B4%B4_%EC%9C%A4%EC%84%9D%EC%97%B4_%ED%8C%8C%EB%A9%B4_%EC%B4%89%EA%B5%AC_%EB%8D%94%EB%B6%88%EC%96%B4%EB%AF%BC%EC%A3%BC%EB%8B%B9_%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%9B%90_%EB%8F%84%EB%B3%B4%ED%96%89%EC%A7%84_004.jpg) |
| 227 | `1acefd9b7bec02f9` | 2025-03-15 내란수괴 윤석열 파면 촉구 더불어민주당 국회의원 도보행진 005.jpg | 국회의사당 (서울) | ChongDae | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2025-03-15_%EB%82%B4%EB%9E%80%EC%88%98%EA%B4%B4_%EC%9C%A4%EC%84%9D%EC%97%B4_%ED%8C%8C%EB%A9%B4_%EC%B4%89%EA%B5%AC_%EB%8D%94%EB%B6%88%EC%96%B4%EB%AF%BC%EC%A3%BC%EB%8B%B9_%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%9B%90_%EB%8F%84%EB%B3%B4%ED%96%89%EC%A7%84_005.jpg) |
| 228 | `a832d57824385cbc` | 2025-03-22 내란수괴 윤석열 파면 촉구 더불어민주당 국회의원 도보행진 002.jpg | 국회의사당 (서울) | ChongDae | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2025-03-22_%EB%82%B4%EB%9E%80%EC%88%98%EA%B4%B4_%EC%9C%A4%EC%84%9D%EC%97%B4_%ED%8C%8C%EB%A9%B4_%EC%B4%89%EA%B5%AC_%EB%8D%94%EB%B6%88%EC%96%B4%EB%AF%BC%EC%A3%BC%EB%8B%B9_%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%9B%90_%EB%8F%84%EB%B3%B4%ED%96%89%EC%A7%84_002.jpg) |
| 229 | `feb1e008f2ed4527` | 2025-03-22 내란수괴 윤석열 파면 촉구 더불어민주당 국회의원 도보행진 003.jpg | 국회의사당 (서울) | ChongDae | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:2025-03-22_%EB%82%B4%EB%9E%80%EC%88%98%EA%B4%B4_%EC%9C%A4%EC%84%9D%EC%97%B4_%ED%8C%8C%EB%A9%B4_%EC%B4%89%EA%B5%AC_%EB%8D%94%EB%B6%88%EC%96%B4%EB%AF%BC%EC%A3%BC%EB%8B%B9_%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%9B%90_%EB%8F%84%EB%B3%B4%ED%96%89%EC%A7%84_003.jpg) |
| 230 | `5dab46af68df78cd` | Korea National Assembly 01.jpg | 국회의사당 (서울) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_National_Assembly_01.jpg) |
| 231 | `9f7bc55316d6798e` | National Assembly (Parliament) Building in Seoul Korea.jpg | 국회의사당 (서울) | Joongwon Lee - SKKU DOA | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:National_Assembly_%28Parliament%29_Building_in_Seoul_Korea.jpg) |
| 232 | `d3f01cc224403b31` | 국회의사당 (15).JPG | 국회의사당 (서울) | 콩가루 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%82%AC%EB%8B%B9_%2815%29.JPG) |
| 233 | `f604324956f0681c` | 국회의사당 정문 저녁.jpg | 국회의사당 (서울) | Gcd822 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%82%AC%EB%8B%B9_%EC%A0%95%EB%AC%B8_%EC%A0%80%EB%85%81.jpg) |
| 234 | `bd9e58c45f554089` | 국회의사당(1).jpg | 국회의사당 (서울) | Jocelyndurrey | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%82%AC%EB%8B%B9%281%29.jpg) |
| 235 | `95c5c8cd8f190dd8` | 대한민국 국회의사당 야경.jpg | 국회의사당 (서울) | Gcd822 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%8C%80%ED%95%9C%EB%AF%BC%EA%B5%AD_%EA%B5%AD%ED%9A%8C%EC%9D%98%EC%82%AC%EB%8B%B9_%EC%95%BC%EA%B2%BD.jpg) |
| 236 | `73db3cda66b0ad73` | Kumnan Methodist Church 1.JPG | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_1.JPG) |
| 237 | `6d5b5d513e96384e` | Kumnan Methodist Church 2.JPG | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_2.JPG) |
| 238 | `01bdc34230431bf4` | Kumnan Methodist Church Blessing Land 1.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Blessing_Land_1.jpg) |
| 239 | `b8b731a1b4e9b1d9` | Kumnan Methodist Church Main Building 01.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Main_Building_01.jpg) |
| 240 | `ebb61c8959f1d25d` | Kumnan Methodist Church Main Building 02.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Main_Building_02.jpg) |
| 241 | `c6d0bcb224f94c60` | Kumnan Methodist Church Main Building Night 01.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Main_Building_Night_01.jpg) |
| 242 | `49764656930053ad` | Kumnan Methodist Church Main Building Night 02.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Main_Building_Night_02.jpg) |
| 243 | `f680e4d2ae7228f4` | Kumnan Methodist Church Main Building Night 04.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Main_Building_Night_04.jpg) |
| 244 | `849397d23f8eb119` | Kumnan Methodist Church Main Building Night 05.jpg | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Kumnan_Methodist_Church_Main_Building_Night_05.jpg) |
| 245 | `4ceb6528ea92f3ec` | Rear of Kumnan Methodist Church.JPG | 금란교회 (서울) | Jhcbs1019 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Rear_of_Kumnan_Methodist_Church.JPG) |
| 246 | `3971b6b73da4a29b` | Angukmun Gate, Nakseongdae Park, Seoul, South Korea 2020-02-01.jpg | 낙성대 (서울) | Stck w This photo was taken with Sharp Aquos R3 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Angukmun_Gate,_Nakseongdae_Park,_Seoul,_South_Korea_2020-02-01.jpg) |
| 247 | `dddbdc01cbe09f68` | Angukmun gate.jpg | 낙성대 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Angukmun_gate.jpg) |
| 248 | `10ad128ac71eb787` | Anguksa Shrine, Nakseongdae Park, Seoul, South Korea 2020-02-01.jpg | 낙성대 (서울) | Stck w This photo was taken with Sharp Aquos R3 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Anguksa_Shrine,_Nakseongdae_Park,_Seoul,_South_Korea_2020-02-01.jpg) |
| 249 | `7dcd789eac51636b` | Anguksa shrine close.jpg | 낙성대 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Anguksa_shrine_close.jpg) |
| 250 | `9c8132a7eea8f8b0` | Anguksa shrine entrance.jpg | 낙성대 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Anguksa_shrine_entrance.jpg) |
| 251 | `e454c1968d2a35be` | Anguksa shrine front.jpg | 낙성대 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Anguksa_shrine_front.jpg) |
| 252 | `b7a89723f3ef079d` | Anguksa three storied pagoda.jpg | 낙성대 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Anguksa_three_storied_pagoda.jpg) |
| 253 | `a7c195e6c3bf0e27` | 낙성대 3층 석탑.jpg | 낙성대 (서울) | Obldo1 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%82%99%EC%84%B1%EB%8C%80_3%EC%B8%B5_%EC%84%9D%ED%83%91.jpg) |
| 254 | `1db678847e3fb591` | Deoksugung Palace 20240409 001.jpg | 덕수궁 (서울) | Mobius6 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_20240409_001.jpg) |
| 255 | `8e3276e60650f8e8` | Deoksugung Palace 20240409 009.jpg | 덕수궁 (서울) | Mobius6 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_20240409_009.jpg) |
| 256 | `211c0af0213c82ba` | Deoksugung Palace 20240409 011.jpg | 덕수궁 (서울) | Mobius6 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_20240409_011.jpg) |
| 257 | `66148dd9ed20508e` | Deoksugung Palace 20240409 012.jpg | 덕수궁 (서울) | Mobius6 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_20240409_012.jpg) |
| 258 | `f33a8b421d844977` | Deoksugung Palace 20240409 016.jpg | 덕수궁 (서울) | Mobius6 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_20240409_016.jpg) |
| 259 | `ab9b0642fa0d34a0` | Deoksugung Palace 20240409 018.jpg | 덕수궁 (서울) | Mobius6 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_20240409_018.jpg) |
| 260 | `41d292cc9242e7a4` | Deoksugung Palace and Seoul - panoramio.jpg | 덕수궁 (서울) | Schölla Schwarz | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace_and_Seoul_-_panoramio.jpg) |
| 261 | `19716e7d3f0bf637` | Deoksugung Palace, Seoul (52) (41072810632).jpg | 덕수궁 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Deoksugung_Palace,_Seoul_%2852%29_%2841072810632%29.jpg) |
| 262 | `abcd649eefac671f` | East meets West at Deoksugung - panoramio.jpg | 덕수궁 (서울) | Schölla Schwarz | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:East_meets_West_at_Deoksugung_-_panoramio.jpg) |
| 263 | `835f1a8eaad7f31a` | Skyscrapers and Deoksugung Palace - panoramio.jpg | 덕수궁 (서울) | Schölla Schwarz | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Skyscrapers_and_Deoksugung_Palace_-_panoramio.jpg) |
| 264 | `5262cf50d3eeb797` | Dosan Memorial Park - Seoul, South Korea - DSC00412.JPG | 도산공원 (서울) | Daderot | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Dosan_Memorial_Park_-_Seoul,_South_Korea_-_DSC00412.JPG) |
| 265 | `a926395c39b5c2db` | Dosan Memorial Park - Seoul, South Korea - DSC00413.JPG | 도산공원 (서울) | Daderot | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Dosan_Memorial_Park_-_Seoul,_South_Korea_-_DSC00413.JPG) |
| 266 | `0392a0fa6ef84185` | Dosan Memorial Park - Seoul, South Korea - DSC00422.JPG | 도산공원 (서울) | Daderot | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Dosan_Memorial_Park_-_Seoul,_South_Korea_-_DSC00422.JPG) |
| 267 | `e9d0568c35348967` | Korea-Seoul-Dosan Park-01.jpg | 도산공원 (서울) | pcamp | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Seoul-Dosan_Park-01.jpg) |
| 268 | `cbbe0ce7679e6e36` | Korea-Seoul-Dosan Park-02.jpg | 도산공원 (서울) | pcamp | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Seoul-Dosan_Park-02.jpg) |
| 269 | `7e0514992a4fc7ef` | 201310 독립문.jpg | 독립문 (서울) | Hangidan | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:201310_%EB%8F%85%EB%A6%BD%EB%AC%B8.jpg) |
| 270 | `c1f21a2b784c8d4f` | Dongnimmun Gate.jpg | 독립문 (서울) | Flingsun | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongnimmun_Gate.jpg) |
| 271 | `1999e4f49ba4031a` | Independance Gate, Seoul 1.jpg | 독립문 (서울) | Bzhqc | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Independance_Gate,_Seoul_1.jpg) |
| 272 | `bcb56bd883442ee6` | Independance Gate, Seoul 2.jpg | 독립문 (서울) | Bzhqc | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Independance_Gate,_Seoul_2.jpg) |
| 273 | `aa24f733afb7b7c5` | Independence Gate (독립문) - panoramio (2).jpg | 독립문 (서울) | 골뱅이 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Independence_Gate_%28%EB%8F%85%EB%A6%BD%EB%AC%B8%29_-_panoramio_%282%29.jpg) |
| 274 | `5345b4e8286cb92e` | Independence Gate 20190331 161934.jpg | 독립문 (서울) | H. Y. Shin 000 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Independence_Gate_20190331_161934.jpg) |
| 275 | `5b3d99080ed8d1c6` | Independence Gate and Hyeonjeo overpass.jpg | 독립문 (서울) | MonasteryInwang | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Independence_Gate_and_Hyeonjeo_overpass.jpg) |
| 276 | `8fbfcc453176bccc` | Independence Gate in Seoul.jpg | 독립문 (서울) | Christian Bolz | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Independence_Gate_in_Seoul.jpg) |
| 277 | `9666af7b22042694` | Independence Gate in early night.jpg | 독립문 (서울) | MonasteryInwang | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Independence_Gate_in_early_night.jpg) |
| 278 | `cb711ad025ac59c8` | The Dongnimmun Gate.jpg | 독립문 (서울) | Ethan Doyle White | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:The_Dongnimmun_Gate.jpg) |
| 279 | `45ebbcc76ca0de3d` | Dongmyo Shrine - Seoul, South Korea 13-03119.JPG | 동관왕묘 (서울) | Steve46814 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongmyo_Shrine_-_Seoul,_South_Korea_13-03119.JPG) |
| 280 | `cd6ce2feaf3f746b` | Dongmyo Shrine 01 (31684035053).jpg | 동관왕묘 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongmyo_Shrine_01_%2831684035053%29.jpg) |
| 281 | `c9c26620492597c1` | Dongmyo Shrine 11 (32373829501).jpg | 동관왕묘 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongmyo_Shrine_11_%2832373829501%29.jpg) |
| 282 | `51adf91daa259177` | Dongmyo Shrine 13 (31683963803).jpg | 동관왕묘 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongmyo_Shrine_13_%2831683963803%29.jpg) |
| 283 | `42113c0899554d6c` | Dongmyo Shrine Memorial Hall - Seoul, South Korea 13-03128&9.JPG | 동관왕묘 (서울) | Steve46814 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongmyo_Shrine_Memorial_Hall_-_Seoul,_South_Korea_13-03128%269.JPG) |
| 284 | `5f435352b6ab3151` | Dongmyo Shrine Memorial Hall - Seoul, South Korea 13-03136&7.JPG | 동관왕묘 (서울) | Steve46814 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongmyo_Shrine_Memorial_Hall_-_Seoul,_South_Korea_13-03136%267.JPG) |
| 285 | `cd9981ec67180a00` | 동관왕 묘.jpg | 동관왕묘 (서울) | Moo2mm | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%8F%99%EA%B4%80%EC%99%95_%EB%AC%98.jpg) |
| 286 | `cb70e3559b52ada6` | 동관왕묘 지붕.jpg | 동관왕묘 (서울) | Moo2mm | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%8F%99%EA%B4%80%EC%99%95%EB%AC%98_%EC%A7%80%EB%B6%95.jpg) |
| 287 | `02379a0fe8da3d16` | 서울 동관왕묘 02.jpg | 동관왕묘 (서울) | Eggmoon | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%84%9C%EC%9A%B8_%EB%8F%99%EA%B4%80%EC%99%95%EB%AC%98_02.jpg) |
| 288 | `e109c851cf907330` | 서울 동관왕묘 03.jpg | 동관왕묘 (서울) | Eggmoon | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%84%9C%EC%9A%B8_%EB%8F%99%EA%B4%80%EC%99%95%EB%AC%98_03.jpg) |
| 289 | `06012ba21e197d86` | Happy New Year (25557794478).jpg | 롯데월드 (서울) | Hwan Hyeok Kim from Gwacheon, Korea Republic of | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Happy_New_Year_%2825557794478%29.jpg) |
| 290 | `38fc5694247cd5a4` | Lotte World Scenery.jpg | 롯데월드 (서울) | 한기애 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_Scenery.jpg) |
| 291 | `145c7a670b37ce56` | Lotte World day view 10.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_day_view_10.jpg) |
| 292 | `f1fa78faa9c3754e` | Lotte World day view 2.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_day_view_2.jpg) |
| 293 | `079c265820145282` | Lotte World day view 4.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_day_view_4.jpg) |
| 294 | `4b3421bf4de688a7` | Lotte World day view 5.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_day_view_5.jpg) |
| 295 | `89a7b2f0f88edd5b` | Lotte World day view 7.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_day_view_7.jpg) |
| 296 | `3e72bffb2d7076e8` | Lotte World morning view 8.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_morning_view_8.jpg) |
| 297 | `73844f303a01dc43` | Lotte World morning view 9.jpg | 롯데월드 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Lotte_World_morning_view_9.jpg) |
| 298 | `384eb89c8c5ae898` | Seoul Skyline Night 2018.jpg | 롯데월드 (서울) | mauveine.kim | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Skyline_Night_2018.jpg) |
| 299 | `1f95ae4ca858c352` | Korea Myeongdong Cathedral 08.jpg | 명동성당 (서울) | korea.net | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Myeongdong_Cathedral_08.jpg) |
| 300 | `b9a00e1243c9f200` | Myeongdong Cathedral 4.jpg | 명동성당 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Myeongdong_Cathedral_4.jpg) |
| 301 | `96bbe949c566b8b0` | Myeongdong Cathedral 6.jpg | 명동성당 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Myeongdong_Cathedral_6.jpg) |
| 302 | `942e5387b296b6c5` | Myeongdong Cathedral 7.jpg | 명동성당 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Myeongdong_Cathedral_7.jpg) |
| 303 | `2f58cf2cf8236b4b` | Myeongdong Cathedral at night 20231223.jpg | 명동성당 (서울) | Nat4Eben | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Myeongdong_Cathedral_at_night_20231223.jpg) |
| 304 | `0b8f1626e3041a71` | Myeongdong Cathedral front.jpg | 명동성당 (서울) | Tristan Surtel | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Myeongdong_Cathedral_front.jpg) |
| 305 | `a869f9d604bbcca0` | Seoul Cathedral.jpg | 명동성당 (서울) | Zubro | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Cathedral.jpg) |
| 306 | `5d47046e839a130c` | 명동성당-Myeongdong-Cathedral-1.jpg | 명동성당 (서울) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EB%8F%99%EC%84%B1%EB%8B%B9-Myeongdong-Cathedral-1.jpg) |
| 307 | `49cda8c5b18a6ff1` | 명동성당-Myeongdong-Cathedral-11.jpg | 명동성당 (서울) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EB%8F%99%EC%84%B1%EB%8B%B9-Myeongdong-Cathedral-11.jpg) |
| 308 | `18b0163512bac435` | 명동성당-Myeongdong-Cathedral-2.jpg | 명동성당 (서울) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EB%8F%99%EC%84%B1%EB%8B%B9-Myeongdong-Cathedral-2.jpg) |
| 309 | `2825fc62fdb33cd2` | MyungsungChurch.jpg | 명성교회 (서울) | Kang Byeong Kee This photo was taken with Nikon D80 | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:MyungsungChurch.jpg) |
| 310 | `a230fc084f0f0d9d` | MyungsungChurch2.jpg | 명성교회 (서울) | Kang Byeong Kee This photo was taken with Nikon D80 | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:MyungsungChurch2.jpg) |
| 311 | `6552167b63ff04b2` | 명성교회 WGC 01.jpg | 명성교회 (서울) | Pectus Solentis at Korean Wikipedia (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EC%84%B1%EA%B5%90%ED%9A%8C_WGC_01.jpg) |
| 312 | `2274412aca2e7e26` | 명성교회 WGC.jpg | 명성교회 (서울) | Pectus Solentis at Korean Wikipedia (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EC%84%B1%EA%B5%90%ED%9A%8C_WGC.jpg) |
| 313 | `c313ffb651f033ac` | 명성교회 베들레헴관.jpg | 명성교회 (서울) | Pectus Solentis at Korean Wikipedia (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EC%84%B1%EA%B5%90%ED%9A%8C_%EB%B2%A0%EB%93%A4%EB%A0%88%ED%97%B4%EA%B4%80.jpg) |
| 314 | `307f0b66df7f11d4` | 명성교회 새예루살렘관.jpg | 명성교회 (서울) | Pectus Solentis at Korean Wikipedia (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EC%84%B1%EA%B5%90%ED%9A%8C_%EC%83%88%EC%98%88%EB%A3%A8%EC%82%B4%EB%A0%98%EA%B4%80.jpg) |
| 315 | `6e3c5301505c0bf2` | 명성교회 예루살렘관.jpg | 명성교회 (서울) | Pectus Solentis at Korean Wikipedia (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EC%84%B1%EA%B5%90%ED%9A%8C_%EC%98%88%EB%A3%A8%EC%82%B4%EB%A0%98%EA%B4%80.jpg) |
| 316 | `5b3f1ee801b52f52` | 명성교회 은혜교육관.jpg | 명성교회 (서울) | Pectus Solentis at Korean Wikipedia (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%AA%85%EC%84%B1%EA%B5%90%ED%9A%8C_%EC%9D%80%ED%98%9C%EA%B5%90%EC%9C%A1%EA%B4%80.jpg) |
| 317 | `0b0d372165757140` | Mokdong Stadium1.JPG | 목동운동장 (서울) | WAKA77 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Mokdong_Stadium1.JPG) |
| 318 | `cd6143ddfc1625c2` | Mokdong Stadium2.JPG | 목동운동장 (서울) | WAKA77 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Mokdong_Stadium2.JPG) |
| 319 | `1da452949cd6fe79` | Mokdong Stadium3.JPG | 목동운동장 (서울) | WAKA77 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Mokdong_Stadium3.JPG) |
| 320 | `b43ff746997d533c` | 배재고 강당.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EA%B0%95%EB%8B%B9.jpg) |
| 321 | `97a54d0d9266d239` | 배재고 매점 01.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EB%A7%A4%EC%A0%90_01.jpg) |
| 322 | `08302f454e20407c` | 배재고 보람관 01.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EB%B3%B4%EB%9E%8C%EA%B4%80_01.jpg) |
| 323 | `1e1f458c8b1a3e20` | 배재고 보람관 02.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 사용자:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EB%B3%B4%EB%9E%8C%EA%B4%80_02.jpg) |
| 324 | `af17e8348de8fc7c` | 배재고 본관 01.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EB%B3%B8%EA%B4%80_01.jpg) |
| 325 | `505c0d4d7daabd79` | 배재고 주시경관 01.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EC%A3%BC%EC%8B%9C%EA%B2%BD%EA%B4%80_01.jpg) |
| 326 | `83dd71b12a743eb5` | 배재고 주시경관 02.jpg | 배재고등학교 (서울) | ko:User:Pectus Solentis (前 ko:User:바리반디 ) | CC BY-SA 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EB%B0%B0%EC%9E%AC%EA%B3%A0_%EC%A3%BC%EC%8B%9C%EA%B2%BD%EA%B4%80_02.jpg) |
| 327 | `d77bd77088452c55` | Bongeun Temple, Seoul.2.jpg | 봉은사 (서울) | Rtflakfizer | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeun_Temple,_Seoul.2.jpg) |
| 328 | `1e459e865e87903a` | Bongeun Temple, Seoul.jpg | 봉은사 (서울) | Rtflakfizer | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeun_Temple,_Seoul.jpg) |
| 329 | `17bf82f7db2c32e5` | Bongeunsa Seoul 10.jpg | 봉은사 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeunsa_Seoul_10.jpg) |
| 330 | `323ced0bf4e36bae` | Bongeunsa Seoul 11.jpg | 봉은사 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeunsa_Seoul_11.jpg) |
| 331 | `e266552a7cd05033` | Bongeunsa Seoul 4.jpg | 봉은사 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeunsa_Seoul_4.jpg) |
| 332 | `e9d10491e8674475` | Bongeunsa Seoul 8.jpg | 봉은사 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeunsa_Seoul_8.jpg) |
| 333 | `ca8e8e8140266e2f` | Bongeunsa Seoul 9.jpg | 봉은사 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bongeunsa_Seoul_9.jpg) |
| 334 | `29fe5e8a676cf374` | Pagoda at Bongeunsa (2).jpg | 봉은사 (서울) | Ethan Doyle White | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Pagoda_at_Bongeunsa_%282%29.jpg) |
| 335 | `db24cd876e01db49` | Pagoda at Bongeunsa.jpg | 봉은사 (서울) | Ethan Doyle White | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Pagoda_at_Bongeunsa.jpg) |
| 336 | `8100d1abbcf74cdb` | Samseong-dong skyline from Bongeunsa 2.jpg | 봉은사 (서울) | S h y numis | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Samseong-dong_skyline_from_Bongeunsa_2.jpg) |
| 337 | `a082d0dc13b14c73` | 남산골 한옥마을 삼청동오위장김춘영가옥 사진1.jpg | 삼청동 오위장 김춘영 가옥 (서울) | 페이트 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%82%A8%EC%82%B0%EA%B3%A8_%ED%95%9C%EC%98%A5%EB%A7%88%EC%9D%84_%EC%82%BC%EC%B2%AD%EB%8F%99%EC%98%A4%EC%9C%84%EC%9E%A5%EA%B9%80%EC%B6%98%EC%98%81%EA%B0%80%EC%98%A5_%EC%82%AC%EC%A7%841.jpg) |
| 338 | `90bdeaa7a42a61dd` | 남산골 한옥마을 삼청동오위장김춘영가옥 사진5.jpg | 삼청동 오위장 김춘영 가옥 (서울) | 페이트 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%82%A8%EC%82%B0%EA%B3%A8_%ED%95%9C%EC%98%A5%EB%A7%88%EC%9D%84_%EC%82%BC%EC%B2%AD%EB%8F%99%EC%98%A4%EC%9C%84%EC%9E%A5%EA%B9%80%EC%B6%98%EC%98%81%EA%B0%80%EC%98%A5_%EC%82%AC%EC%A7%845.jpg) |
| 339 | `93883f9c85cf5e70` | 삼천동오위장김춘영가옥 사진 (1).jpg | 삼청동 오위장 김춘영 가옥 (서울) | 록콜롤룸 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%82%BC%EC%B2%9C%EB%8F%99%EC%98%A4%EC%9C%84%EC%9E%A5%EA%B9%80%EC%B6%98%EC%98%81%EA%B0%80%EC%98%A5_%EC%82%AC%EC%A7%84_%281%29.jpg) |
| 340 | `855398a5cfe2f73b` | 삼청동 오위장 김춘영 가옥.jpg | 삼청동 오위장 김춘영 가옥 (서울) | 쫀드기 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%82%BC%EC%B2%AD%EB%8F%99_%EC%98%A4%EC%9C%84%EC%9E%A5_%EA%B9%80%EC%B6%98%EC%98%81_%EA%B0%80%EC%98%A5.jpg) |
| 341 | `d49545133379267a` | 삼청동오위장김춘영가옥2.jpg | 삼청동 오위장 김춘영 가옥 (서울) | 울234 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%82%BC%EC%B2%AD%EB%8F%99%EC%98%A4%EC%9C%84%EC%9E%A5%EA%B9%80%EC%B6%98%EC%98%81%EA%B0%80%EC%98%A52.jpg) |
| 342 | `61c81dc5acf93c1b` | 삼청동오위장김춘영가옥3.jpg | 삼청동 오위장 김춘영 가옥 (서울) | 울234 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%82%BC%EC%B2%AD%EB%8F%99%EC%98%A4%EC%9C%84%EC%9E%A5%EA%B9%80%EC%B6%98%EC%98%81%EA%B0%80%EC%98%A53.jpg) |
| 343 | `1af80a0f4ea911ef` | 삼청동오위장김춘영가옥5.jpg | 삼청동 오위장 김춘영 가옥 (서울) | 울234 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%82%BC%EC%B2%AD%EB%8F%99%EC%98%A4%EC%9C%84%EC%9E%A5%EA%B9%80%EC%B6%98%EC%98%81%EA%B0%80%EC%98%A55.jpg) |
| 344 | `8819de638a2dd9b4` | Former President Park Chung-hee houses.JPG | 서울 신당동 박정희 가옥 (서울) | Sim1992 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Former_President_Park_Chung-hee_houses.JPG) |
| 345 | `9730bc3a9ec6442b` | Park Chung hee's House 01.JPG | 서울 신당동 박정희 가옥 (서울) | hyolee2 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Park_Chung_hee%27s_House_01.JPG) |
| 346 | `f016267dcf028c0b` | Park Chung hee's House 12.JPG | 서울 신당동 박정희 가옥 (서울) | hyolee2 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Park_Chung_hee%27s_House_12.JPG) |
| 347 | `4adb710f73343e78` | Seongsan-dong, Mapo-gu, Seoul, South Korea - panoramio.jpg | 서울월드컵경기장 (서울) | 张元柏 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Seongsan-dong,_Mapo-gu,_Seoul,_South_Korea_-_panoramio.jpg) |
| 348 | `2e02384e9ed0d332` | Seoul World Cup Stadium (2018) 07.jpg | 서울월드컵경기장 (서울) | JukoFF | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_World_Cup_Stadium_%282018%29_07.jpg) |
| 349 | `fd88f3b027a9327b` | Seoul World Cup Stadium 01.jpg | 서울월드컵경기장 (서울) | Exj | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_World_Cup_Stadium_01.jpg) |
| 350 | `79e78070bfe70161` | 서울월드컵경기장.jpg | 서울월드컵경기장 (서울) | Dan820526 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%84%9C%EC%9A%B8%EC%9B%94%EB%93%9C%EC%BB%B5%EA%B2%BD%EA%B8%B0%EC%9E%A5.jpg) |
| 351 | `f73597aba39c6bb2` | Han river architecture - as seen on TV - panoramio.jpg | 세빛섬 (서울) | gary4now | CC BY 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Han_river_architecture_-_as_seen_on_TV_-_panoramio.jpg) |
| 352 | `ee6de15f811d83ec` | Hangang 20171020 230313.jpg | 세빛섬 (서울) | H. Y. Shin 000 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Hangang_20171020_230313.jpg) |
| 353 | `c345ca5207da31be` | Korea Sevit Island 01 (14920021004).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_01_%2814920021004%29.jpg) |
| 354 | `f64f76aa04e514f3` | Korea Sevit Island 02 (15354607748).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_02_%2815354607748%29.jpg) |
| 355 | `c6eda8b193a53e91` | Korea Sevit Island 04 (15541583392).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_04_%2815541583392%29.jpg) |
| 356 | `a0805c4aeeb3ccd5` | Korea Sevit Island 07 (14920001864).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_07_%2814920001864%29.jpg) |
| 357 | `de4a875f404080cc` | Korea Sevit Island 08 (14920566623).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_08_%2814920566623%29.jpg) |
| 358 | `759e7f6559755e23` | Korea Sevit Island 12 (15537998931).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_12_%2815537998931%29.jpg) |
| 359 | `dd66b7ecf571ee85` | Korea Sevit Island 13 (15516982386).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_13_%2815516982386%29.jpg) |
| 360 | `59b218bd7738b8f8` | Korea Sevit Island 15 (15540663165).jpg | 세빛섬 (서울) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Sevit_Island_15_%2815540663165%29.jpg) |
| 361 | `65dbec6f91f631ea` | Namdaemun 20170911 125511 HDR.jpg | 숭례문 (서울) | Minjeongkang77 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Namdaemun_20170911_125511_HDR.jpg) |
| 362 | `c8b0059ce6ad0a21` | Sungnyemun Gate - 17303867248.jpg | 숭례문 (서울) | Gary Todd | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Sungnyemun_Gate_-_17303867248.jpg) |
| 363 | `a8a2d6afb34d6afa` | Sungnyemun Gate 20220315 02.jpg | 숭례문 (서울) | 문화체육관광부 해외문화홍보원 코리아넷 전한 | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Sungnyemun_Gate_20220315_02.jpg) |
| 364 | `f26e2cbed556cc3b` | Sungnyemun Gate, Seoul, 1394 (1) (26261755967).jpg | 숭례문 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Sungnyemun_Gate,_Seoul,_1394_%281%29_%2826261755967%29.jpg) |
| 365 | `50193d78b5814179` | Sungnyemun Gate, Seoul, 1394 (11) (26261673557).jpg | 숭례문 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Sungnyemun_Gate,_Seoul,_1394_%2811%29_%2826261673557%29.jpg) |
| 366 | `2a1d0ccb1aa00dcf` | Sungnyemun gate - panoramio.jpg | 숭례문 (서울) | ::::=UT=:::: | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Sungnyemun_gate_-_panoramio.jpg) |
| 367 | `d7bf2793c5f08fea` | Sungnyemun seen from across the road.jpg | 숭례문 (서울) | Ethan Doyle White | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sungnyemun_seen_from_across_the_road.jpg) |
| 368 | `6dc71b2cd4f893d5` | Wongwt 南大門 (16941056528).jpg | 숭례문 (서울) | Wei-Te Wong from Taipei City, Taiwan, Republic of China | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Wongwt_%E5%8D%97%E5%A4%A7%E9%96%80_%2816941056528%29.jpg) |
| 369 | `4048582637cc26fa` | Wongwt 南大門 (16942517879).jpg | 숭례문 (서울) | Wei-Te Wong from Taipei City, Taiwan, Republic of China | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Wongwt_%E5%8D%97%E5%A4%A7%E9%96%80_%2816942517879%29.jpg) |
| 370 | `74b1b152ce03fdf0` | 숭례문-Namdaemun-1.jpg | 숭례문 (서울) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%88%AD%EB%A1%80%EB%AC%B8-Namdaemun-1.jpg) |
| 371 | `10b9402b1acbc0d9` | Seoul Sindo High School (1).jpg | 신도고등학교 (서울) (서울) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Sindo_High_School_%281%29.jpg) |
| 372 | `55e81497155159c7` | Seoul Sindo High School (2).jpg | 신도고등학교 (서울) (서울) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Sindo_High_School_%282%29.jpg) |
| 373 | `89a28e9f1ddbc110` | Seoul Sindo High School.jpg | 신도고등학교 (서울) (서울) | 최광모 | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Sindo_High_School.jpg) |
| 374 | `02c4432a5f48e993` | Sindo High School in Seoul 20200913 001.jpg | 신도고등학교 (서울) (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sindo_High_School_in_Seoul_20200913_001.jpg) |
| 375 | `7dac4f68a1fc473d` | Sindo High School in Seoul 20200913 003.jpg | 신도고등학교 (서울) (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sindo_High_School_in_Seoul_20200913_003.jpg) |
| 376 | `e7bf4937df1e5a99` | Sindo High School in Seoul 20200913 004.jpg | 신도고등학교 (서울) (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sindo_High_School_in_Seoul_20200913_004.jpg) |
| 377 | `9cc6847dbf8b6dcc` | Sindo High School in Seoul 20200913 005.jpg | 신도고등학교 (서울) (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sindo_High_School_in_Seoul_20200913_005.jpg) |
| 378 | `64b049565a8611c1` | Sindo High School in Seoul 20200926 003.jpg | 신도고등학교 (서울) (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sindo_High_School_in_Seoul_20200926_003.jpg) |
| 379 | `9bd7fefb944ecefc` | Sindo High School in Seoul 20200926 004.jpg | 신도고등학교 (서울) (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Sindo_High_School_in_Seoul_20200926_004.jpg) |
| 380 | `411266fe35f8757c` | Jungnim-dong Yakhyeon Catholic church Outside 1.JPG | 약현성당 (서울) | U2em | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Jungnim-dong_Yakhyeon_Catholic_church_Outside_1.JPG) |
| 381 | `1d761dc8ef6164c3` | KakaoTalk 20240922 085219446 04.jpg | 약현성당 (서울) | Eunchanpark | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:KakaoTalk_20240922_085219446_04.jpg) |
| 382 | `c79a3d8f4a13e539` | KakaoTalk 20240922 085219446 06.jpg | 약현성당 (서울) | Eunchanpark | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:KakaoTalk_20240922_085219446_06.jpg) |
| 383 | `994358b154853066` | Yakhyeon Catholic Church 02.png | 약현성당 (서울) | Liturgy | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yakhyeon_Catholic_Church_02.png) |
| 384 | `8bc93c267fd060f0` | 약현 성당 앞.jpg | 약현성당 (서울) | 하림486 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%BD%ED%98%84_%EC%84%B1%EB%8B%B9_%EC%95%9E.jpg) |
| 385 | `717f849e6ebca36f` | 약현 성당.jpg | 약현성당 (서울) | 오또케 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%BD%ED%98%84_%EC%84%B1%EB%8B%B9.jpg) |
| 386 | `233d012a6d97997a` | 약현성당 (3).jpg | 약현성당 (서울) | Arisol11 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%BD%ED%98%84%EC%84%B1%EB%8B%B9_%283%29.jpg) |
| 387 | `7ee236598842ef8b` | 약현성당 외부.jpg | 약현성당 (서울) | 디와이 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%BD%ED%98%84%EC%84%B1%EB%8B%B9_%EC%99%B8%EB%B6%80.jpg) |
| 388 | `f96847e78f36ece4` | 약현성당 외부의 모습.jpg | 약현성당 (서울) | 미리내001 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%BD%ED%98%84%EC%84%B1%EB%8B%B9_%EC%99%B8%EB%B6%80%EC%9D%98_%EB%AA%A8%EC%8A%B5.jpg) |
| 389 | `bc61768fef64cdee` | 약현성당 입구.jpg | 약현성당 (서울) | Elsa0806 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%95%BD%ED%98%84%EC%84%B1%EB%8B%B9_%EC%9E%85%EA%B5%AC.jpg) |
| 390 | `8bb60cdc776763ea` | File- Charles Legendre Grave.JPG | 양화나루와 잠두봉 유적 (서울) | Straitgate | Public domain | [원본](https://commons.wikimedia.org/wiki/File:File-_Charles_Legendre_Grave.JPG) |
| 391 | `c4c2209bfb88702b` | Grave of Soda Kaichi 01.jpg | 양화나루와 잠두봉 유적 (서울) | Seefooddiet | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Grave_of_Soda_Kaichi_01.jpg) |
| 392 | `b1ff312114d40cf1` | Grave of Soda Kaichi 02.jpg | 양화나루와 잠두봉 유적 (서울) | Seefooddiet | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Grave_of_Soda_Kaichi_02.jpg) |
| 393 | `640889b877be7084` | Jeoldusan.jpg | 양화나루와 잠두봉 유적 (서울) | Matthew smith 254 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeoldusan.jpg) |
| 394 | `b180c540b28b4c4b` | The Graves of the Underwood family 01.JPG | 양화나루와 잠두봉 유적 (서울) | Lawinc82 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:The_Graves_of_the_Underwood_family_01.JPG) |
| 395 | `273c25e91d5c6bbb` | Yanghwajin.jpg | 양화나루와 잠두봉 유적 (서울) | Matthew smith 254 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Yanghwajin.jpg) |
| 396 | `1fc2f0848317ba8d` | Uireung,2018.jpg | 의릉 (서울) | Tombus20032000 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Uireung,2018.jpg) |
| 397 | `084105e0ebe522ec` | 의릉 금천교 홍살문 정자각 비각.jpg | 의릉 (서울) | Younghopark7 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%98%EB%A6%89_%EA%B8%88%EC%B2%9C%EA%B5%90_%ED%99%8D%EC%82%B4%EB%AC%B8_%EC%A0%95%EC%9E%90%EA%B0%81_%EB%B9%84%EA%B0%81.jpg) |
| 398 | `363edb31ab0ec3ae` | 의릉 선의왕후릉.jpg | 의릉 (서울) | Younghopark7 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%9D%98%EB%A6%89_%EC%84%A0%EC%9D%98%EC%99%95%ED%9B%84%EB%A6%89.jpg) |
| 399 | `0d1164816470efb6` | 2019-04-11 War Monument at The War Memorial of Korean, Seoul.jpg | 전쟁기념관 (서울) | Matt Kieffer | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:2019-04-11_War_Monument_at_The_War_Memorial_of_Korean,_Seoul.jpg) |
| 400 | `af53cd5d3ccad938` | Peace Plaza, War Memorial of Korea, Seoul - 48660069633.jpg | 전쟁기념관 (서울) | Matt Kieffer | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Peace_Plaza,_War_Memorial_of_Korea,_Seoul_-_48660069633.jpg) |
| 401 | `d4ec3ba8e240a39f` | Peace Plaza, War Memorial of Korea, Seoul - 48660571932.jpg | 전쟁기념관 (서울) | Matt Kieffer | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Peace_Plaza,_War_Memorial_of_Korea,_Seoul_-_48660571932.jpg) |
| 402 | `a80f228491f2fd63` | Peace Plaza, War Memorial of Korea, Seoul.jpg | 전쟁기념관 (서울) | Matt Kieffer | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Peace_Plaza,_War_Memorial_of_Korea,_Seoul.jpg) |
| 403 | `89a1acce1bfc520b` | The War Memorial Of Korea 240615 04.jpg | 전쟁기념관 (서울) | \*Youngjin | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:The_War_Memorial_Of_Korea_240615_04.jpg) |
| 404 | `657b70dc24d315b0` | The War Memorial Of Korea 240615 05.jpg | 전쟁기념관 (서울) | \*Youngjin | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:The_War_Memorial_Of_Korea_240615_05.jpg) |
| 405 | `f946a1a28189f231` | War Memorial of Korea, Seoul (3) (41088758612).jpg | 전쟁기념관 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:War_Memorial_of_Korea,_Seoul_%283%29_%2841088758612%29.jpg) |
| 406 | `46f6573141a59835` | War Memorial of Korea, Seoul (4) (39323260860).jpg | 전쟁기념관 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:War_Memorial_of_Korea,_Seoul_%284%29_%2839323260860%29.jpg) |
| 407 | `19bd524d56b897a4` | War Memorial of Korea, Seoul (40237101585).jpg | 전쟁기념관 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:War_Memorial_of_Korea,_Seoul_%2840237101585%29.jpg) |
| 408 | `3b76a604c8abf34e` | Jinkwansa 20220725 001.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_001.jpg) |
| 409 | `12a83b12bb89aad1` | Jinkwansa 20220725 003.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_003.jpg) |
| 410 | `3e817109db52b391` | Jinkwansa 20220725 005.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_005.jpg) |
| 411 | `5d1eed63bdb563d5` | Jinkwansa 20220725 012.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_012.jpg) |
| 412 | `14ef6abf49b3ce01` | Jinkwansa 20220725 013.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_013.jpg) |
| 413 | `bc99b0c401a05116` | Jinkwansa 20220725 018.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_018.jpg) |
| 414 | `1c75766543c769da` | Jinkwansa 20220725 019.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_019.jpg) |
| 415 | `930ca038a69b653c` | Jinkwansa 20220725 020.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_020.jpg) |
| 416 | `993befe9d2f85add` | Jinkwansa 20220725 029.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_029.jpg) |
| 417 | `ac73b23e10ab4ec4` | Jinkwansa 20220725 032.jpg | 진관사 (서울) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jinkwansa_20220725_032.jpg) |
| 418 | `92e5d4eff9ecfaa2` | COEX as seen from Bongeunsa temple.jpg | 트레이드 타워 (서울) | Marcin Białek | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:COEX_as_seen_from_Bongeunsa_temple.jpg) |
| 419 | `9567f9ca3c626237` | Seoul-Samsungdong-buildings-01.jpg | 트레이드 타워 (서울) | Hachimaki (a flickr user) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul-Samsungdong-buildings-01.jpg) |
| 420 | `1d0bf2525ac991e0` | Teheran-ro Yeongdong-daero crossing 5.jpg | 트레이드 타워 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Teheran-ro_Yeongdong-daero_crossing_5.jpg) |
| 421 | `1495233d929437ff` | Teheran-ro Yeongdong-daero crossing 8.jpg | 트레이드 타워 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Teheran-ro_Yeongdong-daero_crossing_8.jpg) |
| 422 | `b98499d0b1c66826` | Trade Tower seen from Bongeunsa at night.jpg | 트레이드 타워 (서울) | travel oriented | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Trade_Tower_seen_from_Bongeunsa_at_night.jpg) |
| 423 | `fda6e0955907fcdc` | World Trade Center Seoul.jpg | 트레이드 타워 (서울) | Seoul Institute | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:World_Trade_Center_Seoul.jpg) |
| 424 | `0ae8854500fe2ed4` | Mapo Bridge, Seoul (2).jpg | 파크원 (서울) | Brit in Seoul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Mapo_Bridge,_Seoul_%282%29.jpg) |
| 425 | `be7d5fbbbaf3058d` | November 2019 Yeouido 02.jpg | 파크원 (서울) | Willem van Valkenburg | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:November_2019_Yeouido_02.jpg) |
| 426 | `26a154ce19dbd7a5` | Wonhyo Bridge and Yeouido East.jpg | 파크원 (서울) | hiddenfree | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Wonhyo_Bridge_and_Yeouido_East.jpg) |
| 427 | `3249f434e6117ebf` | Yeouido 1.jpg | 파크원 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_1.jpg) |
| 428 | `c551d007f042689f` | Yeouido 14.jpg | 파크원 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_14.jpg) |
| 429 | `2d7718728b08e779` | Yeouido 5.jpg | 파크원 (서울) | kallerna | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_5.jpg) |
| 430 | `9b6de22cb99fb5fb` | Yeouido Han River Park.jpg | 파크원 (서울) | Brit in Seoul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_Han_River_Park.jpg) |
| 431 | `e346b2389ccc4d65` | Yeouido Skyline seen Yongsan Station 2023.jpg | 파크원 (서울) | Ox1997cow | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_Skyline_seen_Yongsan_Station_2023.jpg) |
| 432 | `1fd88f7bc7d8a298` | Yeouido Skyscrapers from Yongsan Station.jpg | 파크원 (서울) | Ox1997cow | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_Skyscrapers_from_Yongsan_Station.jpg) |
| 433 | `ca64d25d94e80ab3` | Yeouido seen from Dongjak Bridge at night 20240115 02.jpg | 파크원 (서울) | Ox1997cow | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Yeouido_seen_from_Dongjak_Bridge_at_night_20240115_02.jpg) |
| 434 | `96c2d617ccf0c3c2` | Administration building, HUFS.jpg | 한국외국어대학교 (서울) | Maru4u | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Administration_building,_HUFS.jpg) |
| 435 | `9602d2381735b905` | H.U.F.S 2.JPG | 한국외국어대학교 (서울) | hyolee2 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:H.U.F.S_2.JPG) |
| 436 | `846a4452b483b945` | HUFS Oct 2018.png | 한국외국어대학교 (서울) | Duval.Arnaud | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:HUFS_Oct_2018.png) |
| 437 | `ff3a8523a283f847` | Hankuk Universitato.jpg | 한국외국어대학교 (서울) | Kani | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Hankuk_Universitato.jpg) |
| 438 | `5d07e75675336665` | Hankuk University of Foreign Studies Seoul campus 20180914 090938.jpg | 한국외국어대학교 (서울) | LERK | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Hankuk_University_of_Foreign_Studies_Seoul_campus_20180914_090938.jpg) |
| 439 | `4957a2b7077802a1` | Hankuk University of Foreign Studies, Seoul Campus.jpg | 한국외국어대학교 (서울) | Manju Shakya | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Hankuk_University_of_Foreign_Studies,_Seoul_Campus.jpg) |
| 440 | `15be387a9ddbd0e4` | Hankuk University of Foreign Studies, Seoul, Korea (10079550164).jpg | 한국외국어대학교 (서울) | Michael Sean Gallagher from London, United Kingdom | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Hankuk_University_of_Foreign_Studies,_Seoul,_Korea_%2810079550164%29.jpg) |
| 441 | `e9c485fb098d5c87` | Hankuk-University-of-Foreign-Studies-Seoul-Campus.jpg | 한국외국어대학교 (서울) | LERK | CC BY 2.5 | [원본](https://commons.wikimedia.org/wiki/File:Hankuk-University-of-Foreign-Studies-Seoul-Campus.jpg) |
| 442 | `f0a744463d0612db` | Hufs-main.jpg | 한국외국어대학교 (서울) | Mylostworld | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Hufs-main.jpg) |
| 443 | `5107484e92d477cc` | 노천극장.JPG | 한국외국어대학교 (서울) | Hsl1002 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%85%B8%EC%B2%9C%EA%B7%B9%EC%9E%A5.JPG) |
| 444 | `18ef6e1e2cd098e5` | BOK main office2.jpg | 한국은행 화폐금융박물관 (서울) | Mine | Public domain | [원본](https://commons.wikimedia.org/wiki/File:BOK_main_office2.jpg) |
| 445 | `56394ef95e1ae455` | BOK main office3.jpg | 한국은행 화폐금융박물관 (서울) | Mostly1 | Public domain | [원본](https://commons.wikimedia.org/wiki/File:BOK_main_office3.jpg) |
| 446 | `898e7b398b592f22` | Bank of Korea 002.jpg | 한국은행 화폐금융박물관 (서울) | ja:User:Otraff | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Bank_of_Korea_002.jpg) |
| 447 | `8e9049f41e00bf66` | Bank of Korea 20070103.jpg | 한국은행 화폐금융박물관 (서울) | Me | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Bank_of_Korea_20070103.jpg) |
| 448 | `99a54e736f4f3fea` | Bank of Korea Museum - panoramio.jpg | 한국은행 화폐금융박물관 (서울) | ::::=UT=:::: | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Bank_of_Korea_Museum_-_panoramio.jpg) |
| 449 | `82fcb24469661b1c` | Bank of Korea Museum 20240219.jpg | 한국은행 화폐금융박물관 (서울) | Sean Young (@assanges) | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Bank_of_Korea_Museum_20240219.jpg) |
| 450 | `999ef74ad18c755c` | BankofKoreaMuseum.jpg | 한국은행 화폐금융박물관 (서울) | Moody 75 from Phoenix, AZ (currently), Emeraldnabi | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:BankofKoreaMuseum.jpg) |
| 451 | `8f4e300d74fe0fc7` | 韓国銀行貨幤金融博物館 2023.jpg | 한국은행 화폐금융박물관 (서울) | ほっきー | CC0 | [원본](https://commons.wikimedia.org/wiki/File:%E9%9F%93%E5%9B%BD%E9%8A%80%E8%A1%8C%E8%B2%A8%E5%B9%A4%E9%87%91%E8%9E%8D%E5%8D%9A%E7%89%A9%E9%A4%A8_2023.jpg) |
| 452 | `b483ea2bca92fb85` | 포스트타워에서 촬영.jpg | 한국은행 화폐금융박물관 (서울) | mine | Public domain | [원본](https://commons.wikimedia.org/wiki/File:%ED%8F%AC%EC%8A%A4%ED%8A%B8%ED%83%80%EC%9B%8C%EC%97%90%EC%84%9C_%EC%B4%AC%EC%98%81.jpg) |
| 453 | `f1e95a45a77f6316` | Seoul Baekje Museum front side2.jpg | 한성백제박물관 (서울) | Asfreeas | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Baekje_Museum_front_side2.jpg) |
| 454 | `7f567d426e713139` | Seoul Baekje Museum front side3.jpg | 한성백제박물관 (서울) | Asfreeas | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Baekje_Museum_front_side3.jpg) |
| 455 | `f92b3f13e3fa6fe8` | Seoul Baekje Museum1.jpg | 한성백제박물관 (서울) | Asfreeas | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Baekje_Museum1.jpg) |
| 456 | `56ca08d74b08c71f` | Seoul Baekje museum(2014-12-14)-03.jpg | 한성백제박물관 (서울) | Mar del Este | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Seoul_Baekje_museum%282014-12-14%29-03.jpg) |
| 457 | `3ff5711c667b8325` | Hyehwamun Gate, Seoul, Korea.jpg | 혜화문 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Hyehwamun_Gate,_Seoul,_Korea.jpg) |
| 458 | `6dc24c609179e2d3` | Hyehwamun Gate, across street, Seoul, Korea.jpg | 혜화문 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Hyehwamun_Gate,_across_street,_Seoul,_Korea.jpg) |
| 459 | `65f44481393c9887` | Hyehwamun, Rear, Gatehouse, Seoul, Korea.jpg | 혜화문 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Hyehwamun,_Rear,_Gatehouse,_Seoul,_Korea.jpg) |
| 460 | `6ac584019b370c9a` | Hyehwamun, Rear, Seoul, Korea.jpg | 혜화문 (서울) | Mark Froelich | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Hyehwamun,_Rear,_Seoul,_Korea.jpg) |
| 461 | `a29ba44857eaf90d` | 20240601 144028 Heunginjimun, Seoul 07.jpg | 흥인지문 (서울) | Dwxn | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20240601_144028_Heunginjimun,_Seoul_07.jpg) |
| 462 | `6c87ad837e0fc767` | Dondaemun, Seoul.2.jpg | 흥인지문 (서울) | Rtflakfizer | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Dondaemun,_Seoul.2.jpg) |
| 463 | `7acec51c93ef4cdf` | Dongdaemun View.jpg | 흥인지문 (서울) | Bcody80 at English Wikipedia | Public domain | [원본](https://commons.wikimedia.org/wiki/File:Dongdaemun_View.jpg) |
| 464 | `2f63525e7b0d08e3` | Dongdaemun, Seoul.jpg | 흥인지문 (서울) | Rtflakfizer | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Dongdaemun,_Seoul.jpg) |
| 465 | `01adab9b7547f599` | Heunginjimun Gate, Seoul, 1869 (3) (41116328381).jpg | 흥인지문 (서울) | Richard Mortel from Riyadh, Saudi Arabia | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Heunginjimun_Gate,_Seoul,_1869_%283%29_%2841116328381%29.jpg) |
| 466 | `2fb8164cbcb3e916` | Heunginjimun, Seoul.jpg | 흥인지문 (서울) | Tristan Surtel | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Heunginjimun,_Seoul.jpg) |
| 467 | `ed10244013d40586` | Korea-Seoul-Dongdaemun gate-01.jpg | 흥인지문 (서울) | mroach | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Seoul-Dongdaemun_gate-01.jpg) |
| 468 | `d6ac3014bfa6fd7a` | Korea-Seoul-Dongdaemun-02.jpg | 흥인지문 (서울) | Gaël Chardon | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Seoul-Dongdaemun-02.jpg) |
| 469 | `61c2f8527deeb45b` | Seúl, Corea Del Sur - panoramio (15).jpg | 흥인지문 (서울) | Nelson Pérez | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Se%C3%BAl,_Corea_Del_Sur_-_panoramio_%2815%29.jpg) |
| 470 | `660c7e2aab9120c3` | 흥인지문 (Heunginjimun Gate).jpg | 흥인지문 (서울) | Jiyounnng | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%ED%9D%A5%EC%9D%B8%EC%A7%80%EB%AC%B8_%28Heunginjimun_Gate%29.jpg) |
| 471 | `db02c53d611f0cab` | 20240504 IncheonSSGLandersField.jpg | 인천SSG랜더스필드 (인천) | Alvis Jean | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:20240504_IncheonSSGLandersField.jpg) |
| 472 | `9a3ddfca121bed33` | Munhak Baseball Stadium 20150711 SK vs Kia.jpg | 인천SSG랜더스필드 (인천) | https://www.flickr.com/people/redjef25/ | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Munhak_Baseball_Stadium_20150711_SK_vs_Kia.jpg) |
| 473 | `d3d9cf79aad56292` | Munhak Baseball Stadium, Incheon.jpg | 인천SSG랜더스필드 (인천) | JNicol | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Munhak_Baseball_Stadium,_Incheon.jpg) |
| 474 | `bd7a1c4ecb637581` | Munhak Baseball Stadium.jpg | 인천SSG랜더스필드 (인천) | 주전자 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Munhak_Baseball_Stadium.jpg) |
| 475 | `fc8ca20eb50861c9` | Munhak.jpg | 인천SSG랜더스필드 (인천) | Whiz at Japanese Wikipedia | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Munhak.jpg) |
| 476 | `f4ba366b5664d897` | SSG 랜더스 문학경기장(문학스타디움) 2024.jpg | 인천SSG랜더스필드 (인천) | Narubaru7 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:SSG_%EB%9E%9C%EB%8D%94%EC%8A%A4_%EB%AC%B8%ED%95%99%EA%B2%BD%EA%B8%B0%EC%9E%A5%28%EB%AC%B8%ED%95%99%EC%8A%A4%ED%83%80%EB%94%94%EC%9B%80%29_2024.jpg) |
| 477 | `bd617ebb62af2289` | SSG 랜더스필드 2024.jpg | 인천SSG랜더스필드 (인천) | Narubaru7 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:SSG_%EB%9E%9C%EB%8D%94%EC%8A%A4%ED%95%84%EB%93%9C_2024.jpg) |
| 478 | `e4af16eae8361716` | SSG 랜더스필드 전경 2024.jpg | 인천SSG랜더스필드 (인천) | Narubaru7 | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:SSG_%EB%9E%9C%EB%8D%94%EC%8A%A4%ED%95%84%EB%93%9C_%EC%A0%84%EA%B2%BD_2024.jpg) |
| 479 | `d0e908629bce02de` | 문학야구장.jpg | 인천SSG랜더스필드 (인천) | 태양왕김강민 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%AC%B8%ED%95%99%EC%95%BC%EA%B5%AC%EC%9E%A5.jpg) |
| 480 | `596c0d7031efc515` | KOCIS Korea Soswaewon 01 (7581350982).jpg | 소쇄원 (전남) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:KOCIS_Korea_Soswaewon_01_%287581350982%29.jpg) |
| 481 | `9b180e0543cd51af` | KOCIS Korea Soswaewon Kang05 (7588684614).jpg | 소쇄원 (전남) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:KOCIS_Korea_Soswaewon_Kang05_%287588684614%29.jpg) |
| 482 | `618543d3bb6b0143` | Korea-Damyang-Soswaewon-01.jpg | 소쇄원 (전남) | UNC - CFC - USFK from Seoul, Republic of Korea | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Damyang-Soswaewon-01.jpg) |
| 483 | `ccc50d67292a53e5` | Korea-Damyang-Soswaewon-02.jpg | 소쇄원 (전남) | UNC - CFC - USFK from Seoul, Republic of Korea | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Damyang-Soswaewon-02.jpg) |
| 484 | `fec94daac356e541` | Korea-Damyang-Soswaewon-03.jpg | 소쇄원 (전남) | UNC - CFC - USFK from Seoul, Republic of Korea | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Damyang-Soswaewon-03.jpg) |
| 485 | `b95c1e5d5bdb9575` | Soswaewon 1.jpg | 소쇄원 (전남) | Kim Dae Jeung | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Soswaewon_1.jpg) |
| 486 | `2020a9304947e93d` | Former Gunsan customs 01.jpg | 구 군산세관 본관 (전북) | Lawinc82 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Former_Gunsan_customs_01.jpg) |
| 487 | `63ce6ee773a0a132` | Former Gunsan customs 02.jpg | 구 군산세관 본관 (전북) | Lawinc82 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Former_Gunsan_customs_02.jpg) |
| 488 | `72b496c09a1480c2` | Former Gunsan customs 03.jpg | 구 군산세관 본관 (전북) | Lawinc82 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Former_Gunsan_customs_03.jpg) |
| 489 | `98aca57a825a4378` | Gunsanoldcustoms.jpg | 구 군산세관 본관 (전북) | Kimhs5400 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gunsanoldcustoms.jpg) |
| 490 | `efaf1b351a483e46` | Old Gunsan Customs.jpg | 구 군산세관 본관 (전북) | Flingsun | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Old_Gunsan_Customs.jpg) |
| 491 | `4d34d26a424a1c40` | 옛 군산세관 01.jpg | 구 군산세관 본관 (전북) | LR0725 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%98%9B_%EA%B5%B0%EC%82%B0%EC%84%B8%EA%B4%80_01.jpg) |
| 492 | `3840594621230b97` | 옛 군산세관 02.jpg | 구 군산세관 본관 (전북) | LR0725 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%98%9B_%EA%B5%B0%EC%82%B0%EC%84%B8%EA%B4%80_02.jpg) |
| 493 | `338708e567d7fb06` | 옛 군산세관 03.jpg | 구 군산세관 본관 (전북) | LR0725 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%98%9B_%EA%B5%B0%EC%82%B0%EC%84%B8%EA%B4%80_03.jpg) |
| 494 | `d9c83fd51c4d76fb` | 옛 군산세관 04.jpg | 구 군산세관 본관 (전북) | LR0725 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%98%9B_%EA%B5%B0%EC%82%B0%EC%84%B8%EA%B4%80_04.jpg) |
| 495 | `d86a930977b403fd` | 옛 군산세관 05.jpg | 구 군산세관 본관 (전북) | LR0725 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%98%9B_%EA%B5%B0%EC%82%B0%EC%84%B8%EA%B4%80_05.jpg) |
| 496 | `d1ea06a76f0ce683` | Korea-Buan County-Iljumun at Naesosa in Autumn-01.jpg | 내소사 (전북) | Byungjoon Kim | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Buan_County-Iljumun_at_Naesosa_in_Autumn-01.jpg) |
| 497 | `ed7d3ee4e7e353a7` | Korea-Buan County-Museoldang-01.jpg | 내소사 (전북) | Jo | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Buan_County-Museoldang-01.jpg) |
| 498 | `2495e59815a70773` | Korea-Buan County-Naesosa-Bongnaeru-01.jpg | 내소사 (전북) | Byungjoon Kim | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Buan_County-Naesosa-Bongnaeru-01.jpg) |
| 499 | `d393b278179a10b1` | Korea-Buan County-Naesosa-Cheonwangmun-01.jpg | 내소사 (전북) | Byungjoon Kim | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea-Buan_County-Naesosa-Cheonwangmun-01.jpg) |
| 500 | `14326db257860732` | Naesosa Myeongbujeon 13-04498&9 - Buan-gun, Jeollabuk-do, South Korea.JPG | 내소사 (전북) | Steve46814 | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Naesosa_Myeongbujeon_13-04498%269_-_Buan-gun,_Jeollabuk-do,_South_Korea.JPG) |
| 501 | `e3228720a8b9ab35` | Naesosa Temple - panoramio.jpg | 내소사 (전북) | dokaspar | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:Naesosa_Temple_-_panoramio.jpg) |
| 502 | `cd7c5651125d997b` | Jeondong Cathedral, Jeonju.jpg | 전동성당 (전북) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeondong_Cathedral,_Jeonju.jpg) |
| 503 | `97e82381ac4e02ba` | Jeondong Cathedral.jpg | 전동성당 (전북) | Bernard Gagnon | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Jeondong_Cathedral.jpg) |
| 504 | `24421c5d523e699b` | Jeondong Catholic Cathedral 20230408 004.jpg | 전동성당 (전북) | Mobius6 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeondong_Catholic_Cathedral_20230408_004.jpg) |
| 505 | `e5208628dd6938a0` | Jeondong Catholic Church in Jeonju, South Korea.jpg | 전동성당 (전북) | Emmanuel DYAN | CC BY 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeondong_Catholic_Church_in_Jeonju,_South_Korea.jpg) |
| 506 | `8da7f045392530cc` | Jeonju Hanok Maeul (42).JPG | 전동성당 (전북) | 콩가루 | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeonju_Hanok_Maeul_%2842%29.JPG) |
| 507 | `4de4187b035a4e13` | 전동성당 001.jpg | 전동성당 (전북) | revi | CC BY 2.0 kr | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%84%EB%8F%99%EC%84%B1%EB%8B%B9_001.jpg) |
| 508 | `227151bbb84db7cf` | 전동성당 20240227.jpg | 전동성당 (전북) | Motoko C. K. | CC BY 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%84%EB%8F%99%EC%84%B1%EB%8B%B9_20240227.jpg) |
| 509 | `0920e0514f97d26f` | 전동성당 야경.JPG | 전동성당 (전북) | Tmannya | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%84%EB%8F%99%EC%84%B1%EB%8B%B9_%EC%95%BC%EA%B2%BD.JPG) |
| 510 | `310d8f7f7075b57b` | 전동성당풍경.jpg | 전동성당 (전북) | Kyklyj | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%84%EB%8F%99%EC%84%B1%EB%8B%B9%ED%92%8D%EA%B2%BD.jpg) |
| 511 | `41fbc98f77800af0` | 전주 전동성당 옆모습.jpg | 전동성당 (전북) | Paulsbgo | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%84%EC%A3%BC_%EC%A0%84%EB%8F%99%EC%84%B1%EB%8B%B9_%EC%98%86%EB%AA%A8%EC%8A%B5.jpg) |
| 512 | `4e446da294b625d5` | Buyeo National Museum (20160719 1).png | 국립부여박물관 (충남) | Korea.net | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Buyeo_National_Museum_%2820160719_1%29.png) |
| 513 | `84eb30e722f337f7` | Buyeo National Museum 03 (28142475120).jpg | 국립부여박물관 (충남) | Republic of Korea from Seoul, Republic of Korea | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Buyeo_National_Museum_03_%2828142475120%29.jpg) |
| 514 | `442444465bca9fe0` | 국립부여박물관.JPG | 국립부여박물관 (충남) | The original uploader was Juneha at Korean Wikipedia . | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B5%AD%EB%A6%BD%EB%B6%80%EC%97%AC%EB%B0%95%EB%AC%BC%EA%B4%80.JPG) |
| 515 | `ba36021c6ca9b4ea` | Gungnamji 011.jpg | 궁남지 (충남) | travel oriented | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Gungnamji_011.jpg) |
| 516 | `39959a3cea3a0fa8` | Gungnamji in 2026 (10).jpg | 궁남지 (충남) | Sadopaul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gungnamji_in_2026_%2810%29.jpg) |
| 517 | `69ab48297fa1f561` | Gungnamji in 2026 (11).jpg | 궁남지 (충남) | Sadopaul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gungnamji_in_2026_%2811%29.jpg) |
| 518 | `23ee0156ee416969` | Gungnamji in 2026 (12).jpg | 궁남지 (충남) | Sadopaul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gungnamji_in_2026_%2812%29.jpg) |
| 519 | `42e7b7fe64853534` | Gungnamji in 2026 (13).jpg | 궁남지 (충남) | Sadopaul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Gungnamji_in_2026_%2813%29.jpg) |
| 520 | `26be194ccbdbb512` | 궁남지-Gungnamji-10.jpg | 궁남지 (충남) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B6%81%EB%82%A8%EC%A7%80-Gungnamji-10.jpg) |
| 521 | `11a43842d4b4e02b` | 궁남지-Gungnamji-11.jpg | 궁남지 (충남) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B6%81%EB%82%A8%EC%A7%80-Gungnamji-11.jpg) |
| 522 | `648b0cb75a1b24be` | 궁남지-Gungnamji-12.jpg | 궁남지 (충남) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B6%81%EB%82%A8%EC%A7%80-Gungnamji-12.jpg) |
| 523 | `7353d20709bc0826` | 궁남지-Gungnamji-13.jpg | 궁남지 (충남) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B6%81%EB%82%A8%EC%A7%80-Gungnamji-13.jpg) |
| 524 | `bd8f86ba7ddabfb1` | 부여 궁남지.jpg | 궁남지 (충남) | HaeeunJin | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EB%B6%80%EC%97%AC_%EA%B6%81%EB%82%A8%EC%A7%80.jpg) |
| 525 | `a8f62a5c2d35320e` | Jeongnimsa Temple 01.jpg | 정림사지 (충남) | Bernard Gagnon | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Jeongnimsa_Temple_01.jpg) |
| 526 | `0def506938dd799f` | Jeongnimsa Temple 02.jpg | 정림사지 (충남) | Bernard Gagnon | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Jeongnimsa_Temple_02.jpg) |
| 527 | `f09411d6cca63e3b` | Jeongnimsa Temple 05.jpg | 정림사지 (충남) | Bernard Gagnon | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Jeongnimsa_Temple_05.jpg) |
| 528 | `ca2f35404931e46c` | Jeongnimsa Temple 06.jpg | 정림사지 (충남) | Bernard Gagnon | CC0 | [원본](https://commons.wikimedia.org/wiki/File:Jeongnimsa_Temple_06.jpg) |
| 529 | `32b26209b0dd2440` | Jeongrimsaji in 2026 (2).jpg | 정림사지 (충남) | Sadopaul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeongrimsaji_in_2026_%282%29.jpg) |
| 530 | `d06bf2723220706f` | Jeongrimsaji in 2026 (3).jpg | 정림사지 (충남) | Sadopaul | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:Jeongrimsaji_in_2026_%283%29.jpg) |
| 531 | `91ff7a1b204ca85d` | PaekjePagodaJeongnimsaji3.jpg | 정림사지 (충남) | Straitgate | CC BY-SA 3.0 | [원본](https://commons.wikimedia.org/wiki/File:PaekjePagodaJeongnimsaji3.jpg) |
| 532 | `8df2185aa3047225` | 국보 제 9호 정림사지 5층석탑.jpg | 정림사지 (충남) | Kwon jung sik | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EA%B5%AD%EB%B3%B4_%EC%A0%9C_9%ED%98%B8_%EC%A0%95%EB%A6%BC%EC%82%AC%EC%A7%80_5%EC%B8%B5%EC%84%9D%ED%83%91.jpg) |
| 533 | `c5158dff582cc617` | 정림사지-Jeongnimsa-Temple-Site-3.jpg | 정림사지 (충남) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%95%EB%A6%BC%EC%82%AC%EC%A7%80-Jeongnimsa-Temple-Site-3.jpg) |
| 534 | `032883787034eb82` | 정림사지-Jeongnimsa-Temple-Site-6.jpg | 정림사지 (충남) | Korearoadtour | CC BY-SA 4.0 | [원본](https://commons.wikimedia.org/wiki/File:%EC%A0%95%EB%A6%BC%EC%82%AC%EC%A7%80-Jeongnimsa-Temple-Site-6.jpg) |
| 535 | `5ee57723531e03c3` | Korea Haemi Martyrdom Holy Ground 07 (14238173743).jpg | 해미국제성지 (충남) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Haemi_Martyrdom_Holy_Ground_07_%2814238173743%29.jpg) |
| 536 | `226836eeb52c3135` | Korea Haemi Martyrdom Holy Ground 12 (14215607762).jpg | 해미국제성지 (충남) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Haemi_Martyrdom_Holy_Ground_12_%2814215607762%29.jpg) |
| 537 | `e1791fff35be2702` | Korea Haemi Martyrdom Holy Ground 16 (14031341538).jpg | 해미국제성지 (충남) | Korea.net / Korean Culture and Information Service (Jeon Han) | CC BY-SA 2.0 | [원본](https://commons.wikimedia.org/wiki/File:Korea_Haemi_Martyrdom_Holy_Ground_16_%2814031341538%29.jpg) |

# us_data: 미국 자료 확보 (2차 메모 작업 2)

작성: SJY, 2026-12-19. 형식과 원본 일치 여부만 확인했습니다. 평균 수익률, SR, 국면, PCA 같은 성과·분석 통계는 계산하지 않았습니다.

## 폴더 구조

```
us_data/
├── README.md                      이 파일 (맨 아래에 파일별 SHA-256)
├── hks/
│   ├── monthly/                   HKS 월별 원본 220개 (ret10, n10, bmc10, totalme10 × 55). 로컬 data/reference/us_ft_monthly/FT-17APR19-monthly 를 그대로 복사
│   ├── daily/                     HKS 일별 사본 165개 (ret10, n10, totalme10 × 55)
│   ├── readme.txt, anom_doc.pdf   HKS 원본에 딸린 설명 파일
├── jkp/
│   ├── raw/usa_all_factors_daily_vw_cap.zip   JKP 원본 그대로 (파일 이름만 영어로 바꿈)
│   ├── raw/usa_mkt_daily_vw_cap.zip
│   └── usa_jkp_vw_cap_daily_long.csv.gz       우리 long 형식 (153개 팩터 + mkt, 3,149,846행)
├── tables/
│   ├── hks_daily_vs_monthly.csv   (a) 일별→월 복리 합산 대 월별 원본 대조
│   ├── hks_anomaly_map.csv        (a) 55개 파일 ↔ HKS(2020) 50개 anomaly
│   └── jkp_coverage.csv           (b) 팩터별 시작일, 종료일, 결측, 종목 수 최솟값
└── scripts/
    ├── build_us_data.py           표와 long 파일을 만드는 스크립트 (프로젝트 루트에서 python3 us_data/scripts/build_us_data.py, 약 45초)
    └── hks_names.txt              55개 파일 키
```

## (a) HKS

### 출처

| 항목 | 내용 |
|---|---|
| 월별 원본 | Kozak 홈페이지 배포본 FT-17APR19-monthly. 로컬 파일 날짜 2026-11-05 (data/reference/us_ft_monthly) |
| 일별 사본 | GitHub 저장소 https://github.com/lukaskoerber/Replication-Factor-Timing , 경로 `FT-17APR19-daily/FT-17APR19-daily/` |
| 커밋 | `d1f2cf50914bb5df57bd6f080370f796c64cf153` (main, 커밋 시각 2024-01-04T10:57:35Z). 이 커밋 주소로 고정해서 받음 |
| 받은 날짜 | 2026-12-19 (08:26 UTC) |
| 기간 | 일별 1963-07-02 ~ 2018-06-29, 월별 1963-07 ~ 2018-06 |

일별 사본은 HKS 저자 배포본이 아니라 제3자의 복제 저장소입니다. 그래서 아래 대조를 했습니다.

### 형식 확인

- 모든 파일의 열은 `date,p1,...,p10`입니다. p1이 숏, p10이 롱입니다(readme.txt).
- 일별 날짜는 `MM/DD/YYYY`, 월별 날짜는 `MM/YYYY`입니다.
- **주의: 월별 폴더의 n10_*.csv 55개는 실제로는 일별 자료입니다.** 날짜가 `MM/DD/YYYY`이고, 일별 사본의 n10과 바이트 단위로 같습니다. 월별 ret10, totalme10, bmc10은 정상적인 월별 자료입니다. 원래 배포본이 이랬는지, 우리가 받는 과정에서 섞였는지는 확인하지 못했습니다. 월별 분위 종목 수가 필요하면 일별 n10에서 월말 값을 쓰면 됩니다.
- 일별 자료의 월별 거래일 수는 15~23일입니다. 15일인 달은 2001-09(9·11 휴장)뿐이고, 빠진 달은 없습니다.

### 원본 대조 (tables/hks_daily_vs_monthly.csv)

방법: 팩터마다 일별 p1~p10 수익률을 달별로 복리 합산(∏(1+r) − 1)한 뒤 월별 ret10과 같은 달, 같은 분위끼리 맞췄습니다. 두 쪽 모두 값이 있는 칸(달 × 분위)을 모아 상관, 평균 절대 차이, 최대 절대 차이를 계산했습니다.

- 결과: 55개 팩터 모두 월 범위가 같습니다(한쪽에만 있는 달 0개). 상관은 0.9937~0.99996(중앙값 0.99984)이고, 평균 절대 차이는 0.00019~0.0015(중앙값 0.00024)입니다. 최대 절대 차이는 0.0066~0.138(중앙값 0.034)입니다.
- 50개는 상관 0.9995 이상, 최대 차이 0.05 이하입니다. 일별 사본은 월별 원본과 같은 포트폴리오로 봐도 됩니다.
- 상대적으로 덜 맞는 팩터(상관 < 0.9995 또는 최대 차이 > 0.05):

| 파일 | 상관 | 평균 절대 차이 | 최대 차이 | 최대 차이 달 | 비고 |
|---|---|---|---|---|---|
| exchsw | 0.9937 | 0.0015 | 0.138 | 2008-09 | 논문 50개에 없음 |
| ipo | 0.9982 | 0.0008 | 0.104 | 1975-06 | 논문 50개에 없음 |
| invaci | 0.9989 | 0.0002 | 0.114 | 1971-08 | 논문 50개에 없음 |
| divg | 0.9997 | 0.0002 | 0.062 | 1971-08 | 논문 50개에 없음 |
| growth | 0.9997 | 0.0002 | 0.065 | 1971-08 | |
| sgrowth | 0.9997 | 0.0002 | 0.059 | 1971-08 | |
| gmargins | 0.9998 | 0.0002 | 0.056 | 1971-08 | |
| shortint | 0.9998 | 0.0002 | 0.052 | 1975-01 | |

- 원인 추정
  - (1) 작은 차이가 모든 팩터에 있습니다(칸당 약 2e-4). 일별 시총 가중 포트폴리오는 매일 직전일 시총으로 비중을 다시 잡습니다. 월별은 월초 비중을 그대로 들고 갑니다. 그래서 일별 수익률을 복리로 합쳐도 월별 수익률과 정확히 같지 않습니다. 상장폐지 수익률 처리(월별 CRSP에만 반영)도 원인일 수 있습니다.
  - (2) 큰 차이는 종목 수가 아주 적은 분위에서 나옵니다. 그 달의 일별 종목 수를 보면 invaci p1은 1개, ipo p10은 1~3개, exchsw p1은 24~27개입니다. 종목이 몇 개뿐이면 한 종목의 상장폐지나 결측 처리만으로도 분위 수익률이 크게 달라집니다.
  - (3) 1971-08(닉슨 쇼크), 1975, 2008-09처럼 변동성이 큰 달에는 (1)의 차이가 커집니다.
  - 체계적인 불일치(기간이 밀리거나 분위 순서가 뒤바뀐 경우)는 없습니다. 기간이 밀렸다면 상관이 크게 떨어졌을 것입니다.
- 8개 팩터(roa, roe, rome, sue, shortint, ivol, indmomrev, indrrevlv)는 앞부분이 비어 있어 비교한 달이 534~654개입니다. 월별과 일별의 빈 구간은 같습니다.

### 55개 파일과 HKS(2020) 50개 anomaly (tables/hks_anomaly_map.csv)

- 50개는 논문 표의 anomaly와 하나씩 대응합니다(data/reference/name_map_us50.csv 기준, paper_index 1~50).
- 나머지 5개(divg, divp, exchsw, invaci, ipo)는 배포본에만 있고 논문 50개에는 없습니다.

## (b) JKP 미국 vw_cap

### 출처

| 항목 | 내용 |
|---|---|
| 팩터 | https://jkpfactors-data.s3.amazonaws.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bdaily%5D_%5Bvw_cap%5D.zip |
| 시장 | https://jkpfactors-data.s3.amazonaws.com/public/%5Busa%5D_%5Bmkt%5D_%5Bdaily%5D_%5Bvw_cap%5D.zip |
| 받은 날짜 | 2026-12-19. zip 안 CSV의 파일 시각은 2026-04-14 |
| 원본 열 | location, name, freq, weighting, direction, n_stocks, n_stocks_min, date, ret |

### long 형식 (jkp/usa_jkp_vw_cap_daily_long.csv.gz)

- 열은 한국 long 파일(korea_data_factor_*.csv)의 55개 열을 같은 순서로 쓰고, 끝에 jkp_direction, jkp_n_stocks, jkp_n_stocks_min 3개를 붙였습니다.
- 채운 열: factor_source(`JKP_usa`, 시장은 `JKP_usa_mkt`), frequency(`D`), date(YYYY-MM-DD), month(YYYY-MM), factor(JKP name, 시장은 `mkt`), ls_return_p10_minus_p1(JKP ret), weight_scheme(`vw_cap`). 나머지 열은 비웠습니다.
- **주의 1:** JKP 팩터는 10분위가 아니라 3분위입니다(상위 1/3 − 하위 1/3). 그래서 ls_return_p10_minus_p1 열 이름과 실제 정의가 다릅니다. 또 JKP는 direction 부호를 이미 적용했습니다(direction = −1이면 하위 − 상위).
- **주의 2:** JKP mkt가 초과수익률(무위험 이자율 차감)인지는 JKP 문서로 확인해야 합니다. 우리 한국 mkt와 정의를 맞출 때 필요합니다.
- 압축 해제 크기는 약 0.41GB입니다. pandas에서는 `pd.read_csv(path)`로 바로 읽힙니다.
- 검증: long 파일을 다시 읽어 원본과 (팩터, 날짜)로 맞췄습니다. 3,123,546행 모두 맞았습니다. ret 최대 차이는 3e-23(부동소수 표기 차이), n_stocks 차이는 0입니다.

### 범위 표 (tables/jkp_coverage.csv)

- 팩터 153개와 mkt 1개입니다. 종료일은 모두 2025-12-31이고, 시작일은 1926-02-01 ~ 1967-11-01입니다(1951-11-01이 40개로 가장 많음).
- ret 결측(NaN)은 0입니다.
- mkt 거래일 기준으로 시작일과 종료일 사이에 빠진 날이 있는 팩터는 4개입니다. iskew_hxz4_21d와 ivol_hxz4_21d는 181일, niq_at_chg1은 113일, niq_be_chg1은 60일이 빠졌습니다. 나머지 149개는 0일입니다.
- n_stocks_min 열은 기간 중 n_stocks(전체 종목 수)의 최솟값입니다. n_stocks_min_leg_min 열은 JKP n_stocks_min(한쪽 다리 종목 수)의 기간 중 최솟값입니다. 초기 구간에는 다리당 1~5개인 팩터가 많습니다(중앙값 3개). 표본 시작 시점을 정할 때 이 값을 기준으로 잘라야 합니다.

## 파일별 SHA-256

`shasum -a 256`으로 계산했고, 경로는 us_data/ 기준입니다. README.md 자신은 뺐습니다.

```
8b6fc1c56ab730c16d780f88d0c9c5bc6457b27f899d962cbbdf455c10454cde  hks/anom_doc.pdf
fb7f141b835ca11a0deb229c4c2f6039211ac536a37e04d7824353542f826f67  hks/daily/n10_accruals.csv
39d76a6053d6d3a78a0e2aef8185a7d1157fc5b7d0ce64862ede722a83ca17b0  hks/daily/n10_age.csv
d8884fe034e4330cc48ed71191408c1b5a9e5b2bd5a8b593000cd5594b4aea10  hks/daily/n10_aturnover.csv
419a6153e42d573fd3c43a3f17c65c5f914af042942e05dc1a3f73a94ab85ea6  hks/daily/n10_betaarb.csv
37ff1b45aba9ff996e484b46c4c0cfdc565adf3e01d8b90a452f7b265bc4ec71  hks/daily/n10_cfp.csv
70cc9fc0c12fc5e156ac44ab722ce1c544ab04ab574dd3c2faae07ed451b9184  hks/daily/n10_ciss.csv
6d98740a6b84ec50aea03b56ef9562dda0f41760c184562bb60d9e1658f62436  hks/daily/n10_debtiss.csv
9a39f555c521f278dadb26f517cd0fab600c68b25e284d5e2beeaeaddf55ca4a  hks/daily/n10_divg.csv
4d9ea28288fe980cf82199497aea47f25723556084457804780e87157daf5125  hks/daily/n10_divp.csv
67b75f1af5178e8defc2d2428001205d8cf09db731f3ef03492aa0b417ff8e1f  hks/daily/n10_dur.csv
442d8b7cc2e63c54fa2085c19cbea897ea28eaf009242fb0f1c30fe022006268  hks/daily/n10_ep.csv
57a8df39b1cd2231a60c0a38e844c0c65dc6a3645795cc5e7f037ced28bc9762  hks/daily/n10_exchsw.csv
0ba88d749916c2afbec5f55e8538766b42a2f3471e188d3f72b71257280de486  hks/daily/n10_fscore.csv
ffc6990bc3ccd99a32fdf55fdd537b43627c6cb0bd862ca841c45da50d916159  hks/daily/n10_gltnoa.csv
b21756263705e07b2a402c11034b9d677b348510ebace5216026fb60e0c209e0  hks/daily/n10_gmargins.csv
2fe152114931b55f1b78d8eae5bd25369b73d014f1105214ba664c1347a97b91  hks/daily/n10_growth.csv
e1a97622222e26b7e55f9fc331e0a676bba7361d5d5b9afe488fd43d8f40a9be  hks/daily/n10_igrowth.csv
b113ea2acad3b3e04e7b14c48e50f829e9b02bb81ecc09834108a81a0e3701f9  hks/daily/n10_indmom.csv
0d107820dcbcfd933977b084d07412af04eb1f04d74c0a46f837e5ec2a78c828  hks/daily/n10_indmomrev.csv
f20e4b89fb6a5ded402c902e252d5f86cffeaa35d12314c1b6b90559cd03d372  hks/daily/n10_indrrev.csv
83a3f8cf0611f7688b5b2aefcb1613f03ce4e1df67be2e0b0dad33d108227c21  hks/daily/n10_indrrevlv.csv
5f4f7ed6f8cdaabb5a8467bdd7f5adde2dd1a554d3d5a2b1b0a221666969dcef  hks/daily/n10_inv.csv
c294af7fdc3c74c433f4b35ea44910347a5d87e5ac52d66a77b3672bbb95bb29  hks/daily/n10_invaci.csv
4694239caf8bd2175521d089a280a211a0604eef6454168564918eaa997b9906  hks/daily/n10_invcap.csv
a9eac1aa44a26cd486655ae9b02956aa4c05184ca559a45ceeaa9030fb995e78  hks/daily/n10_ipo.csv
b345e710aa868e94d8ce5411afa7f4bc33e93145b4f751d09df0d73f61d4f69d  hks/daily/n10_ivol.csv
17c64b36091e66e7512a420eef5a4ccec0b0c8b11ec41a0ad0453ad762c9b9c8  hks/daily/n10_lev.csv
78bb6ee8edb77e26d46d93b4a38200677d04e3f2c342a10cef9475ce709cac74  hks/daily/n10_lrrev.csv
bd17286757ab382df6cf881e1cc86f1327c9a1f16aa600cededdf91aff7f815e  hks/daily/n10_mom.csv
e354dc1d417d0fa861987aa6597504503a12d53891c05302182abfb0998aecd3  hks/daily/n10_mom12.csv
45402ea7da49c7b312b4923acb37af90ac5e0ca8a4c5b6be84fd42a4557556d5  hks/daily/n10_momrev.csv
b43eada6eb3cec28fa9d9a1e9c573a1248aed77bb4495cd2a642ffdb2888c5e5  hks/daily/n10_nissa.csv
dd9f4c26ce49df7717e511728d00564a3f9f047dfb14cda23c2e65bf8f7e110d  hks/daily/n10_nissm.csv
ff5fa7d4913a62313ea91044b1337c743fc6fa36cfccbefa6bd6f9c931fe5ec2  hks/daily/n10_noa.csv
dd0151380c2c305ef7c9fb1739a853e02c541fa5f68d174c513a1d6d402e523c  hks/daily/n10_price.csv
08d1bd9b0482eb43edcdd5aa6f1646c47e2610e55aeee877c168a4f3b93d22e3  hks/daily/n10_prof.csv
bd7e0d215044ff4f94bf1e399d765db4e04610217aa9a854dcc68cd997bcb1ac  hks/daily/n10_repurch.csv
f8375b46ea6cd5bb307603184d94bfc710eb2cff587410f8b7d71cd1e53b3dfc  hks/daily/n10_roa.csv
5f7e4736ba72d01e3f21702919f8eca6ba122ee4294653e3e5918e7608062e00  hks/daily/n10_roaa.csv
0d37e3f16ee8401b13292ef3b8be0773f5dbc18328f76cd1c3df9389c4ddf7da  hks/daily/n10_roe.csv
da9f2bd67820496c1eb55654e5e609a9e68a032a1628cf1e6ffe3098784301c4  hks/daily/n10_roea.csv
dcf1fe6753131e463882dc43119c6d503d1acc9a3f48f82801e7431523803403  hks/daily/n10_rome.csv
e3d34069672581067e7b3670a5123b8b40b292bb9d920c164ddb1fee6ca807fe  hks/daily/n10_season.csv
d05a53ef18448e5c83e89d6e3d3d3b3c0b4794ee8eaca5ee3ba41e9e9cd928e4  hks/daily/n10_sgrowth.csv
dc504e3bff69d7f2ffac46bf09dd1986c492ba9ebfac36577996ebd044331569  hks/daily/n10_shortint.csv
32014e29dacfccfbbc9f8294c2522c3609903afa5474dcedc8479b2cc3f25ae9  hks/daily/n10_shvol.csv
46b8d11fe897e47388dbca2e80a829f1aec4b673c936272d1c2195afa9f592e8  hks/daily/n10_size.csv
32f54cf4bcdb7a9937ed1655338ec18f0e8cafb07e359194f99dfadb00911249  hks/daily/n10_sp.csv
760413f93b72d45e5d135b2239d65732f6d9b23da6906629bc046ed876bf9bc7  hks/daily/n10_strev.csv
4819378daf664d9d6c954e1474dba38713b9f96e99df41e595d86e50bda79abf  hks/daily/n10_sue.csv
8a484cb5cc5c062bfaa72d541e2b1c694896b0c9e8f586aef19e9d4400d99ad0  hks/daily/n10_valmom.csv
21766f77af29ae2bb1455299b5b9b8bab11a39983a8279fe367a85d2932c7908  hks/daily/n10_valmomprof.csv
38c2539731fa7c9eaba3610a4fc3217b7d748c36274dc03e31eee6698c5d0615  hks/daily/n10_valprof.csv
854f96709f6eb97be60f26233c86d1c33cf5e99985972ac92f500acdec180386  hks/daily/n10_value.csv
2386afbf740867761bedfa98b7796d2127080779b2379643510e1f65bdd5b9d4  hks/daily/n10_valuem.csv
62ec9c17f98b69977fe983c0f3ddff0112feecfee358355abe006a06da2ee4fd  hks/daily/ret10_accruals.csv
fddedb060284d9dedbad1d2862e65a1d787faba763e20ff2fcaa0f84c1f7fec4  hks/daily/ret10_age.csv
8104c97aba417214a2a1402f74dca01d087ec657ba833b254cb536e7fbdee15a  hks/daily/ret10_aturnover.csv
cc19d890f2287e1718bc4a0f5f1c9ee4521ec962907978679a179d3e0ca22520  hks/daily/ret10_betaarb.csv
b4dc6c99b30a11c45679db40909b5a6f6a7054ece43d9d9dc8ee15a1516e8122  hks/daily/ret10_cfp.csv
97aed7549187f844d67a8a9ef40933e90d89021c50ad9622dedd180345ae7677  hks/daily/ret10_ciss.csv
8dfa1ecf7b6d581707b31675b54a42479a8a10810ef20beed1a176cd74e6c839  hks/daily/ret10_debtiss.csv
b3a3320b0f619e463e178664ead3fbc5ea007e73ddfc91a4d1246e182a789ac7  hks/daily/ret10_divg.csv
bc2a7d1d3d6fa8f19700f7ca1ba67cd21cecd7fd6b61f6074e5f14350b7b882c  hks/daily/ret10_divp.csv
c00c34d7c2b5b44d54b1ceacba3fe64eb7819803ed345f50176a73bb075e80b8  hks/daily/ret10_dur.csv
deba7b9df8eb6fb990af1c1faa5e36927f9cc0afef5369fe1eadda554fe851ea  hks/daily/ret10_ep.csv
1b278cc32e41d683b30b55f86cc0a4664c4e6fc998a67a9c056d9e107ea0ea87  hks/daily/ret10_exchsw.csv
2a895c422a09fc4b330fb938d2aa1267092b48cfa749566340e6167b03ee8e3b  hks/daily/ret10_fscore.csv
811428ce29ddf6f4de2c8ba4b5034923440ec12c0dc104339226bee916791280  hks/daily/ret10_gltnoa.csv
f8ef59b56cacdcbe0430feba967cafcab76a19febc1ce7c98015788c9a759c76  hks/daily/ret10_gmargins.csv
38091a822f160f0881ab5d61f673e0e2650429771c6b24699b414c31c1fc7181  hks/daily/ret10_growth.csv
47a9baa19e4dffa92c74bf07c8d174881c3a074347e6b0a0f4774a681f29c4b6  hks/daily/ret10_igrowth.csv
0bf08e01d04f4b44c19f26371d6a2fbeca41a46a3b2278e5ea3eba6342f17bfc  hks/daily/ret10_indmom.csv
2edd13aecff3a11e135c7fa476eadd5c51d344cfc9010edf7bf87877259f5371  hks/daily/ret10_indmomrev.csv
470e66e4dbeb64758db9369f470e1369a50c1268f0bc64fb6849e38e46514bd2  hks/daily/ret10_indrrev.csv
6a2ebeabb83f1832627b957a931dd069edbd17ec0c408cf51fdd21aa84b0c51a  hks/daily/ret10_indrrevlv.csv
3ea5610aba2adc253285752819e8995c8d59826fd830cc3f8d6ac3b9c3f4c7da  hks/daily/ret10_inv.csv
735f636893d4404081ed02f6edfa9e864de2dac7059b822c79a1524b542399a2  hks/daily/ret10_invaci.csv
8ff87c25d35fced3c7fa4953f09553574dcc888b9816fd27c2685b456dc94fca  hks/daily/ret10_invcap.csv
baacb40ed8bbda0773b6b83aa47e67a64ac34fc87fe348e6628574732fc8cfbe  hks/daily/ret10_ipo.csv
06948400f28774aca4886b4a9e4c21f2abb2e90c19d3d7bf9135f77fb729ced1  hks/daily/ret10_ivol.csv
b59b6a73e2532208c9d8420c1c7c47a5a0494704692b8d74c78abcdb222ddcdd  hks/daily/ret10_lev.csv
200a56eb4824fc70548f44aae03aeeeb0416e6b7e2d0fa94e1efc41f2323a289  hks/daily/ret10_lrrev.csv
c6453705fb0afb1e7538ab6bae7d419796954d455198a126e71557e0764a353a  hks/daily/ret10_mom.csv
b5072c194ed5541ca84c9d58707a2c9d4e01ae3a43aeadbc7a43aff974eb7e4c  hks/daily/ret10_mom12.csv
4accfb3ccf21e93ef01f0bc090399bcd97cd4f019730085588ab575a1f03d5b3  hks/daily/ret10_momrev.csv
6ed60b4e9856c351d275e9affcd30b06c792d7d18ecf46f246aaa92854a0ca86  hks/daily/ret10_nissa.csv
5aedefe6bfcdfa537a5dd3979c6926394de461c3ce7c515410db874b1952f4d1  hks/daily/ret10_nissm.csv
0b047b36bd61ceac56458830531cd13b3f5aaaf585dc1343daa1d82928a002d7  hks/daily/ret10_noa.csv
50ac15fdd33e322e98ebd5c71b0764566bc340b216b26647060364218b9a34bd  hks/daily/ret10_price.csv
3fe244300a5c2015aafa4f549422c7990ec4083a063b91e11c8796c03025041a  hks/daily/ret10_prof.csv
2d1cd055b149a6965c6d2a3c669ffedc0cd7c219d22ecfd140f459aa17a31f8d  hks/daily/ret10_repurch.csv
ce8e7d66f06276edea21e05e902d9629c8ec922c4bbbdd58190fcbeb3db7f11a  hks/daily/ret10_roa.csv
2b19de4585859c427349e2e23496b99954c2902a9814eb2cf9e3cacdde4a592a  hks/daily/ret10_roaa.csv
b55f9d6578c42675a603746b022619b9ee8ee4c92db4f1d429f824b8ead902d2  hks/daily/ret10_roe.csv
a9aa2f5be6fc596c203b36758bb6a5fa73759ae49b06f7f4184a5bc4ccc5368a  hks/daily/ret10_roea.csv
a51d17c6a70ed1886a4cb320066d658369c859c088457c8945dfec407913e5cd  hks/daily/ret10_rome.csv
b865487c709795c9c04fd584f5128444bf5610941281c013b13d5efbea5d720c  hks/daily/ret10_season.csv
c86c2fa3777275d5f65f0d7de817d878a12dbf8ec5f5f1c8178b19c77be03a9a  hks/daily/ret10_sgrowth.csv
e454ef3793bae471cc37824bf398916da350611bf332d121ac457067df38551a  hks/daily/ret10_shortint.csv
df98d084325a78b4af2bd81b4a19903c7c5cbb830dc74ab23c34887c12a2ffb2  hks/daily/ret10_shvol.csv
47967ba707d6c3ed28e129bcae392386def81a850adba5e3e1bd47e0dfe5ea02  hks/daily/ret10_size.csv
d3ef02e81e9cd13de6c3c80f830b3ab6d27337eb5004addab2f56c63da777c09  hks/daily/ret10_sp.csv
a0062908bcb5154c23a6cbed9bc2b93df29a89f82ef064845815982aeb8eafda  hks/daily/ret10_strev.csv
764b0dfa428268d6b52362b9da9e3a90ec4f5f7a0e026391d0b36bc335b57daa  hks/daily/ret10_sue.csv
5693ad313e77f2cb4601e70cc88565e55b65eb578a1301cd55a9f8870a994ccb  hks/daily/ret10_valmom.csv
ad1efb83c8ecb4d39614fc0d0305c7b21cdc82a9ca7902ff7f9e0260f97ddcdd  hks/daily/ret10_valmomprof.csv
5aa6376c2f3c627236ccd23d4f78f06ef8e93194d39ddf57c0da5e7e25a36f31  hks/daily/ret10_valprof.csv
704fdea5d45cbb9dab1fb42bb9cd83595ed28e7a0339f0e325b884c616dea6f2  hks/daily/ret10_value.csv
57633fe7c840769dea5474d72681f8d7623eacb15b1bb92dc8aaf57ce9fa7077  hks/daily/ret10_valuem.csv
88db073e8d06bcf2ae75d94c2cf32b494d9c778c15732dc8791fbc73d7cdf09b  hks/daily/totalme10_accruals.csv
cd61df38c0194c1c3fcb3d3f9d1cd7f876820d61c1d7fb176d78ae6192ad3883  hks/daily/totalme10_age.csv
b2208116ab77e76db37078d7bbe0b6aba199005db6dab2bb6546b9396f38de05  hks/daily/totalme10_aturnover.csv
6dfe3ac3a0b02cc3ed4b05dab20fae8c090fb7be154f6cafef0c5ab2f4eabbe1  hks/daily/totalme10_betaarb.csv
a61b6d0f1119c1c594d3cc21b5e3b072ab908e642dd03a2dc97c78ae2802da19  hks/daily/totalme10_cfp.csv
f289e838f2dd49f0f2f467367a6a4c00bdf94cfd5c289fb49d30919c41232340  hks/daily/totalme10_ciss.csv
01802c354eb6639a889e9cc39f80bea398068a4d25b0aebcd8aa9a66c7afec28  hks/daily/totalme10_debtiss.csv
9d8210c48edc4c3fd4f6e5e0761ea0ebe03c50a9a820c39bfd3a80b2fb8b71ff  hks/daily/totalme10_divg.csv
836d960b606863ddf33f3240cb2b5896161feffd20c298afc1dc665e5db72248  hks/daily/totalme10_divp.csv
0c1e8b549e2af00cbc3c3638cf0a2f4b10bea17e4652b1e7d4d727ba603319e6  hks/daily/totalme10_dur.csv
5968f87cd0a81fe8acb6576ef42d4327f95d5b0ae03a4726a92471980e7c899c  hks/daily/totalme10_ep.csv
1bd6913bc5a19ec7b7952d97702f3b25426f180dc5caf25aacf59968298808e0  hks/daily/totalme10_exchsw.csv
048e4fb5a7548dd97f41d5da28f6909fc247bf671a4f47fda1d878162cf4699e  hks/daily/totalme10_fscore.csv
55e2dbaaf13730bdccfc2c1336fc45e977c510561a923fa36eedf4824b107725  hks/daily/totalme10_gltnoa.csv
581774186bdf5435e3fb9618d65c0f0397efbdd9e7c7e291d9af9fc4058270ba  hks/daily/totalme10_gmargins.csv
0ac8fe7097dc8370335b7d68797484786853bd4cdc015e72da715b84ac7bb255  hks/daily/totalme10_growth.csv
f92c16bc253adc3b3a76efdcd7156ed5dc3ca5c0b7f88d4f3e33777100c63ccc  hks/daily/totalme10_igrowth.csv
18adcdb18f828a1b69f574a3c2b8e86645fd1ea270fa2be6508007384ab04454  hks/daily/totalme10_indmom.csv
a89e6666810f982ad1e9473697c03d96dbcfe5a45b0796fe85d920e27e0498b4  hks/daily/totalme10_indmomrev.csv
61d4f4da73a73f47b94a1a0758827804f521799a612fe2b5c588787f8a7a5e30  hks/daily/totalme10_indrrev.csv
dff725203c0a12616a871b804806034c7a21c3cbfeeaa83a14ef205f5700ea9c  hks/daily/totalme10_indrrevlv.csv
752132f3b19000f71602845b7c98b77d7a5b3a0b7d316a253925a4c6f8c35242  hks/daily/totalme10_inv.csv
d0c4284f33d8af497872db5854c7cba5cb2d6cd4a564ebb9e6862136285691d2  hks/daily/totalme10_invaci.csv
79f54490ab40f1ee4b08a8ba2b3874354fee8403327355a6e5563de48fee6cbe  hks/daily/totalme10_invcap.csv
3f52c6cd1db3571eba7452bf732e6761475ae877c7c584e5461684625f6879d2  hks/daily/totalme10_ipo.csv
2ef85bac491e8f1e366bc6778d14f0239efdb65bad29c6ba7f847694247e0734  hks/daily/totalme10_ivol.csv
95c73cac9497e638784c6aa9cbd0e1e1b91dec97d7f184c887bd0cdc0e4d950c  hks/daily/totalme10_lev.csv
e3fb50afea200a0fd4e447fba9bbf0d92755a2620fafdde02fac04df8f3657a3  hks/daily/totalme10_lrrev.csv
c48152f1c2f2d3e1b58268e957fc0e6d23369af6fe6d4d62f36b57d49de638fe  hks/daily/totalme10_mom.csv
667e1e94a218d9952a6f7ad447ad74deb0e874a1400162bf57e37533040f5017  hks/daily/totalme10_mom12.csv
3143c41bf0e77b9cb297b0402c9dd733225a542d204fad127e3a6226b76de42e  hks/daily/totalme10_momrev.csv
60a5f01b38fdf3e0a7b073eefa217da3c8e0c3b2e34a85b53cf7b7d0fa8879ab  hks/daily/totalme10_nissa.csv
97e3077d18a1c5f1c5a071fc2b7103220a42c4a66f5ae6eb7ad7fa99ceb3f47d  hks/daily/totalme10_nissm.csv
a0bc630be5d3c3bf8ed53e00e0b5c3f54dbb376db3b3ff9c0f57426f7901740c  hks/daily/totalme10_noa.csv
6e82aef180d57ca15e2c5e9fe1487b94a9bc1ec30e44c7aa594302636ce356df  hks/daily/totalme10_price.csv
1b9d121eda723eaf692917f1b410561c815252753e4ec7d3b6dfa9a7db17c091  hks/daily/totalme10_prof.csv
70f81aae0009d3269667faa385aed1fbfb083a15bafb0a393f9a05c5f2553ae8  hks/daily/totalme10_repurch.csv
e09df9e67ced1073fd465a6d2a0892ae7186af2440b57ffcc7a81be255aaee5f  hks/daily/totalme10_roa.csv
11707a75de744dbc74580899458c70842db5f50219b385305c10729d8c599d0d  hks/daily/totalme10_roaa.csv
57050b4b0afadb6eadcf92d45a68e1652edc99f5ed8ff7be1c08e3904a21d72e  hks/daily/totalme10_roe.csv
ad34aee824edab1c434a32c1493b3b5068144bbb4f2163f196f6c57c03878d41  hks/daily/totalme10_roea.csv
fe5b20e0e00f94f10f0298724cad737faabbf3c5a75cbb809044735e3edb846c  hks/daily/totalme10_rome.csv
82754ff1060bff870aa53aacea6c10d20ff72fc29a3b156a75929b25354afca5  hks/daily/totalme10_season.csv
dacbe5ec0e9fa8d67e1a4ff3223de01bf368087ebe9568e1bf13b7a2c188ddc3  hks/daily/totalme10_sgrowth.csv
15a0a4fd14d045d9ea75a2e2fa9a39794f309c62dbaa48f5d81e2d2686e44c2b  hks/daily/totalme10_shortint.csv
c37de3e0ccb79a7ef3577cbfa06dbf626cf9bd647826f6602d412adfae92f0c7  hks/daily/totalme10_shvol.csv
09374a19e5f390aa68713e4b12d435145ec9b5d2b82f69f740c0964bbfdeb3d5  hks/daily/totalme10_size.csv
d4893e616344af1598074e78cf680b141ccd74d2e70f0d992f569d59ed0e6b47  hks/daily/totalme10_sp.csv
2efddeb6b64dddcb4138dc0ea6b6087df9b41478d4f2da74ee33e128d4b1b3c8  hks/daily/totalme10_strev.csv
ffae87c72ac67f1d2a5f8e9496458f0b54ea92dd89f45024b99a9f876a3382e3  hks/daily/totalme10_sue.csv
1aa2b97342ef95367e0771bc57029ad5b3d04c28a70b6783edd03e67330274fc  hks/daily/totalme10_valmom.csv
0b3870940ccc63da462d1699363d9f3ba1f6a04230328cd8fa290cd26031336a  hks/daily/totalme10_valmomprof.csv
d55f1850d44455afcf098a15b3b0849b8370cf7c90e48668ae77bbbcfbf5967d  hks/daily/totalme10_valprof.csv
36a194b496950972c1cac4c80d0f8815c568988de52886f55102f0fada32dbf7  hks/daily/totalme10_value.csv
530af800cadecd16d9e02b392909e610fa397803e7b28e8371b314e57ae4ea53  hks/daily/totalme10_valuem.csv
974461fe00221d554c75da35680467740e82575e5533c0eb7d594c28300d4835  hks/monthly/bmc10_accruals.csv
4c6548ee3cca34988666191ebd939d11ce28faeca63568d9f693282784146f10  hks/monthly/bmc10_age.csv
ad77589122939107da0d73d49bac12bbf0f5663d9607978dbb5cc8337a2945d9  hks/monthly/bmc10_aturnover.csv
8de1ee3976a61ddf10fe33203a5e8e56e7a1238e3acd01a59e57dcc3ba2401c0  hks/monthly/bmc10_betaarb.csv
0e68ed8aa40d3d028964b48a658c48aba2b9a4041eba1173b81ccfb379adaade  hks/monthly/bmc10_cfp.csv
0214e839cb452951d9aa2d5b65b52fe36a4360b6c30e1c0183fd8306242974df  hks/monthly/bmc10_ciss.csv
0bd3c340f71962e55952a51ed1aba3f0f552dc51035bbd2188cc7c9f5049f90c  hks/monthly/bmc10_debtiss.csv
311d129603d39ce6b05f1f112dc3b2f3a6c7d3db17c2258cf6581ea182a78375  hks/monthly/bmc10_divg.csv
5768ad0489e88b03df9a6d6bf49e334003ae69386d439d6177ae569737bb6b9f  hks/monthly/bmc10_divp.csv
726d624f9834c7635e3816bd173f00093c43e1f1bc6d9dc32b642ff453e657ac  hks/monthly/bmc10_dur.csv
8765ed24926cf8aaa4db840d37bbb8248a9822cbd580463571ef615ec8298d57  hks/monthly/bmc10_ep.csv
913e6175400bc4fa3ba1d16d624b0d2d65b637c354fe7b9cb5812babc19fe02a  hks/monthly/bmc10_exchsw.csv
16e9543ad93ce0a4ca9e79df9c9b781af7317c728ad97335ec02efd92eef7400  hks/monthly/bmc10_fscore.csv
94d4f0feeeea628637715b92c8088adeeb0585a0277c85498aeb0cad886ec42d  hks/monthly/bmc10_gltnoa.csv
02655da99a809a9523ad679287a92263e1b09392afd3f857bf398ba41fc66e27  hks/monthly/bmc10_gmargins.csv
1f53371656bd8258087267e8a2d62f7fc7f38c8a6ec0daa5c7ccc7b435c03b36  hks/monthly/bmc10_growth.csv
da09a88e6797169e2f260622d8e2f5bcba7bc56ef484cdf00675c94704b97ad0  hks/monthly/bmc10_igrowth.csv
bac4b4f4b7ee140ed859fcd1f1ffdafdd47e3a8b55568ccabf3fdf68bcc027c1  hks/monthly/bmc10_indmom.csv
b2a11e42472c63532d9703263bd89edd8bc9ab47e3aa64ac9681a813dcfdd542  hks/monthly/bmc10_indmomrev.csv
7c1e2a3a19820c487115ced165b4bc52cbbfdbcdd5c248f81c99123cbbdde0f6  hks/monthly/bmc10_indrrev.csv
3aa3b317b74c9484c329140c9c422515cf70d1cdcbf7da5ba2570783f37501e8  hks/monthly/bmc10_indrrevlv.csv
ee77846cf217b5dedb5ff2202a23a25abbeeb0bc78dd74b83e3cfb4377068827  hks/monthly/bmc10_inv.csv
ef7efa855efe88c6677ae5b9f07175328d8f898f8d09d9d9f20edc84679043d0  hks/monthly/bmc10_invaci.csv
7eb05398e4d6bb14994b9846accf1d1c8e0599e953cfcfd014abf4387da1151d  hks/monthly/bmc10_invcap.csv
ee8310638666f8e1b3330c4eeb7dc0bb912bc1ae253521f5d9d83e371a735917  hks/monthly/bmc10_ipo.csv
0600ef271147e8d07e44bc728f5e600e812392ba54adc69b7093a5c26b85992d  hks/monthly/bmc10_ivol.csv
889324aad8431554ab0203336dbae5b55d6c8dd8aae1bd18098bdff9f1d9bc15  hks/monthly/bmc10_lev.csv
bd26d164ad049d827f64e367718e97b0a077505769cc76c92bfaff019ef65efb  hks/monthly/bmc10_lrrev.csv
b81fc1b0bcac92cbb46945ba5f327981d2ee546912fd7fb49dca393e37cb014a  hks/monthly/bmc10_mom.csv
907e08f9d0d40ac513c7a94270a39001dfdba1f19bd72e5829ce30f6c118f7f3  hks/monthly/bmc10_mom12.csv
be8577585daf146fc1beb06fcff26d12f43d174a6181aba97bebbaa46b81f6c3  hks/monthly/bmc10_momrev.csv
2233d044fffb67a2ce9edee4b2f21c6a078fc84888ef0c53117b8a812be5a351  hks/monthly/bmc10_nissa.csv
5487cd875e405a945d199834a8b74f81987ac665feb072ab6018dc7d7c1bdfb1  hks/monthly/bmc10_nissm.csv
065b1022612cb4c5297da405aacf9ddc8adfc19310dcf3a0da894e41fe7e751a  hks/monthly/bmc10_noa.csv
235890bd76178faae8ca75cd6884eb753b97f86e7ffbda6c3376318aa62ab6f0  hks/monthly/bmc10_price.csv
1b102a755cff5c17a320d6fd99de73b85d15ef9301e1a8ed51d7a322004852b7  hks/monthly/bmc10_prof.csv
9646e881421050e66ba11d81aa3983eb21772564d0ca038fbfb68299bae80659  hks/monthly/bmc10_repurch.csv
67a7b5e62084c0c01aa2d8ba2fd5e449238d70868cea46c6172371c953b035f9  hks/monthly/bmc10_roa.csv
8466185eaff78d30a0c7b7e6df54ccaefb4c1a33e3606a9223da47c269109d53  hks/monthly/bmc10_roaa.csv
1e9c65ca6c9c7cefa3787649fbf54b26286c84ef9236afd81be95f8997afdbac  hks/monthly/bmc10_roe.csv
c0e61aa0fb329f2dd4e57e164f8556023dc5acae55155aa6e45672a9aa9ce099  hks/monthly/bmc10_roea.csv
e543d038b7198975df716d42615629cf7dbfb745bcd4854a047ab846bb82d035  hks/monthly/bmc10_rome.csv
daf1562159207ba98da0d92ca8bb39055e946a66b0646735a00de16858740759  hks/monthly/bmc10_season.csv
010e2ceaa256ef7deee912484c8ed40577a25b1ae7a48ce5aa0cb1cb71dfed10  hks/monthly/bmc10_sgrowth.csv
d10986a6a086b8d92e942dda593d0fae4bde183fbad19a0687055d062a147d20  hks/monthly/bmc10_shortint.csv
acfe736a27dfafff8db3e1f29308e43ab65f349b7a582e230768e1e636c2e0df  hks/monthly/bmc10_shvol.csv
c766fc66731141ec6d56343d9c3e7589c5c5024d6796cb77391b8489159af4d6  hks/monthly/bmc10_size.csv
05d67280ccb1c0b51c86c174a125a270ee97b6c28fa303481602a61ea8c88a3e  hks/monthly/bmc10_sp.csv
d25dd1e9754b683c341ed0d3ed0114929d4a6c7cf24f1c922236802420bbebaa  hks/monthly/bmc10_strev.csv
45547b36543029725396c4755780aee5392aa4facdce03bb07d6f3b750ee6553  hks/monthly/bmc10_sue.csv
28e76aa44c5460c475097c225cfda3b9778339ce18d6653eb0b3ea08e6adf186  hks/monthly/bmc10_valmom.csv
213295ee6671be7b0c45b400a3829816690cd3962aba74a7f9d6615b2e973c01  hks/monthly/bmc10_valmomprof.csv
27f849c696f0f45075826cfbca6f8ab45c3f85826f7c308eef99ede70ddc826c  hks/monthly/bmc10_valprof.csv
464185b445e7516bd1a64a306a4fd1d3d4f25f1b9827a9845069d26488e62800  hks/monthly/bmc10_value.csv
0e61aacc25a9d2f7ebfca194bc568c6eacafdc2962852b4ad305a76491923e22  hks/monthly/bmc10_valuem.csv
fb7f141b835ca11a0deb229c4c2f6039211ac536a37e04d7824353542f826f67  hks/monthly/n10_accruals.csv
39d76a6053d6d3a78a0e2aef8185a7d1157fc5b7d0ce64862ede722a83ca17b0  hks/monthly/n10_age.csv
d8884fe034e4330cc48ed71191408c1b5a9e5b2bd5a8b593000cd5594b4aea10  hks/monthly/n10_aturnover.csv
419a6153e42d573fd3c43a3f17c65c5f914af042942e05dc1a3f73a94ab85ea6  hks/monthly/n10_betaarb.csv
37ff1b45aba9ff996e484b46c4c0cfdc565adf3e01d8b90a452f7b265bc4ec71  hks/monthly/n10_cfp.csv
70cc9fc0c12fc5e156ac44ab722ce1c544ab04ab574dd3c2faae07ed451b9184  hks/monthly/n10_ciss.csv
6d98740a6b84ec50aea03b56ef9562dda0f41760c184562bb60d9e1658f62436  hks/monthly/n10_debtiss.csv
9a39f555c521f278dadb26f517cd0fab600c68b25e284d5e2beeaeaddf55ca4a  hks/monthly/n10_divg.csv
4d9ea28288fe980cf82199497aea47f25723556084457804780e87157daf5125  hks/monthly/n10_divp.csv
67b75f1af5178e8defc2d2428001205d8cf09db731f3ef03492aa0b417ff8e1f  hks/monthly/n10_dur.csv
442d8b7cc2e63c54fa2085c19cbea897ea28eaf009242fb0f1c30fe022006268  hks/monthly/n10_ep.csv
57a8df39b1cd2231a60c0a38e844c0c65dc6a3645795cc5e7f037ced28bc9762  hks/monthly/n10_exchsw.csv
0ba88d749916c2afbec5f55e8538766b42a2f3471e188d3f72b71257280de486  hks/monthly/n10_fscore.csv
ffc6990bc3ccd99a32fdf55fdd537b43627c6cb0bd862ca841c45da50d916159  hks/monthly/n10_gltnoa.csv
b21756263705e07b2a402c11034b9d677b348510ebace5216026fb60e0c209e0  hks/monthly/n10_gmargins.csv
2fe152114931b55f1b78d8eae5bd25369b73d014f1105214ba664c1347a97b91  hks/monthly/n10_growth.csv
e1a97622222e26b7e55f9fc331e0a676bba7361d5d5b9afe488fd43d8f40a9be  hks/monthly/n10_igrowth.csv
b113ea2acad3b3e04e7b14c48e50f829e9b02bb81ecc09834108a81a0e3701f9  hks/monthly/n10_indmom.csv
0d107820dcbcfd933977b084d07412af04eb1f04d74c0a46f837e5ec2a78c828  hks/monthly/n10_indmomrev.csv
f20e4b89fb6a5ded402c902e252d5f86cffeaa35d12314c1b6b90559cd03d372  hks/monthly/n10_indrrev.csv
83a3f8cf0611f7688b5b2aefcb1613f03ce4e1df67be2e0b0dad33d108227c21  hks/monthly/n10_indrrevlv.csv
5f4f7ed6f8cdaabb5a8467bdd7f5adde2dd1a554d3d5a2b1b0a221666969dcef  hks/monthly/n10_inv.csv
c294af7fdc3c74c433f4b35ea44910347a5d87e5ac52d66a77b3672bbb95bb29  hks/monthly/n10_invaci.csv
4694239caf8bd2175521d089a280a211a0604eef6454168564918eaa997b9906  hks/monthly/n10_invcap.csv
a9eac1aa44a26cd486655ae9b02956aa4c05184ca559a45ceeaa9030fb995e78  hks/monthly/n10_ipo.csv
b345e710aa868e94d8ce5411afa7f4bc33e93145b4f751d09df0d73f61d4f69d  hks/monthly/n10_ivol.csv
17c64b36091e66e7512a420eef5a4ccec0b0c8b11ec41a0ad0453ad762c9b9c8  hks/monthly/n10_lev.csv
78bb6ee8edb77e26d46d93b4a38200677d04e3f2c342a10cef9475ce709cac74  hks/monthly/n10_lrrev.csv
bd17286757ab382df6cf881e1cc86f1327c9a1f16aa600cededdf91aff7f815e  hks/monthly/n10_mom.csv
e354dc1d417d0fa861987aa6597504503a12d53891c05302182abfb0998aecd3  hks/monthly/n10_mom12.csv
45402ea7da49c7b312b4923acb37af90ac5e0ca8a4c5b6be84fd42a4557556d5  hks/monthly/n10_momrev.csv
b43eada6eb3cec28fa9d9a1e9c573a1248aed77bb4495cd2a642ffdb2888c5e5  hks/monthly/n10_nissa.csv
dd9f4c26ce49df7717e511728d00564a3f9f047dfb14cda23c2e65bf8f7e110d  hks/monthly/n10_nissm.csv
ff5fa7d4913a62313ea91044b1337c743fc6fa36cfccbefa6bd6f9c931fe5ec2  hks/monthly/n10_noa.csv
dd0151380c2c305ef7c9fb1739a853e02c541fa5f68d174c513a1d6d402e523c  hks/monthly/n10_price.csv
08d1bd9b0482eb43edcdd5aa6f1646c47e2610e55aeee877c168a4f3b93d22e3  hks/monthly/n10_prof.csv
bd7e0d215044ff4f94bf1e399d765db4e04610217aa9a854dcc68cd997bcb1ac  hks/monthly/n10_repurch.csv
f8375b46ea6cd5bb307603184d94bfc710eb2cff587410f8b7d71cd1e53b3dfc  hks/monthly/n10_roa.csv
5f7e4736ba72d01e3f21702919f8eca6ba122ee4294653e3e5918e7608062e00  hks/monthly/n10_roaa.csv
0d37e3f16ee8401b13292ef3b8be0773f5dbc18328f76cd1c3df9389c4ddf7da  hks/monthly/n10_roe.csv
da9f2bd67820496c1eb55654e5e609a9e68a032a1628cf1e6ffe3098784301c4  hks/monthly/n10_roea.csv
dcf1fe6753131e463882dc43119c6d503d1acc9a3f48f82801e7431523803403  hks/monthly/n10_rome.csv
e3d34069672581067e7b3670a5123b8b40b292bb9d920c164ddb1fee6ca807fe  hks/monthly/n10_season.csv
d05a53ef18448e5c83e89d6e3d3d3b3c0b4794ee8eaca5ee3ba41e9e9cd928e4  hks/monthly/n10_sgrowth.csv
dc504e3bff69d7f2ffac46bf09dd1986c492ba9ebfac36577996ebd044331569  hks/monthly/n10_shortint.csv
32014e29dacfccfbbc9f8294c2522c3609903afa5474dcedc8479b2cc3f25ae9  hks/monthly/n10_shvol.csv
46b8d11fe897e47388dbca2e80a829f1aec4b673c936272d1c2195afa9f592e8  hks/monthly/n10_size.csv
32f54cf4bcdb7a9937ed1655338ec18f0e8cafb07e359194f99dfadb00911249  hks/monthly/n10_sp.csv
760413f93b72d45e5d135b2239d65732f6d9b23da6906629bc046ed876bf9bc7  hks/monthly/n10_strev.csv
4819378daf664d9d6c954e1474dba38713b9f96e99df41e595d86e50bda79abf  hks/monthly/n10_sue.csv
8a484cb5cc5c062bfaa72d541e2b1c694896b0c9e8f586aef19e9d4400d99ad0  hks/monthly/n10_valmom.csv
21766f77af29ae2bb1455299b5b9b8bab11a39983a8279fe367a85d2932c7908  hks/monthly/n10_valmomprof.csv
38c2539731fa7c9eaba3610a4fc3217b7d748c36274dc03e31eee6698c5d0615  hks/monthly/n10_valprof.csv
854f96709f6eb97be60f26233c86d1c33cf5e99985972ac92f500acdec180386  hks/monthly/n10_value.csv
2386afbf740867761bedfa98b7796d2127080779b2379643510e1f65bdd5b9d4  hks/monthly/n10_valuem.csv
5c46c593012f096d594a97679b7e6d59b35d1c2ba72b04d093f2377405a011ca  hks/monthly/ret10_accruals.csv
3af2f127fbed0d425bc2a00a311f76ba3f6b1bc87957c7fe7afd46607a71a40e  hks/monthly/ret10_age.csv
c41d13e64e5d5f33039aed278c4f111a4bb88b698046047367a0387b676c9c3a  hks/monthly/ret10_aturnover.csv
fb4bc496a890e68c6dc3286d28aab626faa7f00b51078e609e690f9a34c19be1  hks/monthly/ret10_betaarb.csv
333b9a30ab7bdff113c5adf3a691d5cf5edbaa124fed65a776f11797d333b49a  hks/monthly/ret10_cfp.csv
2671087619b5eb664986c7a80961274ed516ade02c63b114ba7f4c25da9d21bc  hks/monthly/ret10_ciss.csv
0265a29a87f4c766c3c8afc429c3134c5ef9ce403f62d54e51e0c8cbc98a5554  hks/monthly/ret10_debtiss.csv
2bb8b0f27bf95ac99bdf1d0b9520a33022f9f0af03759eff8c6710076c5bd07c  hks/monthly/ret10_divg.csv
a39c4be9ea6964d3ee186210197169dc34483f3417d6aa863ebf85618df5fcba  hks/monthly/ret10_divp.csv
e7cf65e6c49225b3863d1695b69bd46d71cbb06ead3a42e29da0fa7cd91d1b13  hks/monthly/ret10_dur.csv
23d3940babfd22673c4b820a53bbe52b0e5b31811feaf35bc08dc3f931fdb523  hks/monthly/ret10_ep.csv
0cc9f35264c763de745fc8e19a7f6ddd83bb01e1c2b0ba9d7f8b5f3c90ae8abe  hks/monthly/ret10_exchsw.csv
a86b3039a8ae2c5ac11085b108ec28a3e8140e26216ba29dd4ebcbf83cb8f735  hks/monthly/ret10_fscore.csv
147ef2642790ecfe250846e7328b56458af5d4c4de503f44456eb5eedaa46c1c  hks/monthly/ret10_gltnoa.csv
aefde54f9a954edd540edd1f581e2b4aa367190f3ac759b564cfef7d687f8be7  hks/monthly/ret10_gmargins.csv
a380446bb666da8a40f2a923b5838ab7baacbc91c72dd8cebc87253f8499d234  hks/monthly/ret10_growth.csv
0b4bf48b88e87c5aeea4ef3728ec3182eb144bdea9dae156c6dfc37fdf03db02  hks/monthly/ret10_igrowth.csv
6f33b8246c10d86dbc5e2aa0a025d36a579764bd0c15f6ad429d5a3ca0c5ffc4  hks/monthly/ret10_indmom.csv
5618b6fefb2fa2522216c98b49109553a2e758aa14d45d23c8af747ae6c03a22  hks/monthly/ret10_indmomrev.csv
d3a1c8f9620ce036426e2d6365aafbd2ed56a40a78fc66bbebf8a6a2e059f863  hks/monthly/ret10_indrrev.csv
4d528b7b1b1fa8282da1e9e0a55b60959006f21a5e14a196ff308e1c09be2000  hks/monthly/ret10_indrrevlv.csv
b9d14edc795d6e0656ff06b1ce76e2aec3b8b7ee33ecaff33e7ae5726d7ceb15  hks/monthly/ret10_inv.csv
78c2b58ffa183d3e543550a7b0ca855c811e865178e4f13e9f7de6480523c9ad  hks/monthly/ret10_invaci.csv
dfc87b4d540c976ef9cff034f5513e6c833b3e42e0a5f6b9f917d39325bf967f  hks/monthly/ret10_invcap.csv
26029606715dde5ac271530b7a79abe0d69324283a597a6f407e9076a104637b  hks/monthly/ret10_ipo.csv
5baf005b8b7bd577daa528a658849860cd9cf569eaed822a38a982dddebcd392  hks/monthly/ret10_ivol.csv
7fa7e259523e54e59dca3c381e7f264c20152893c95da6835eed5866875a42df  hks/monthly/ret10_lev.csv
93c5386afbd695c7aa923efcc9b5af318004d5d5158c2f84b9506756fece8411  hks/monthly/ret10_lrrev.csv
7c25a3a9cc32830eb15ae45284f126c0a55a32fe0bb2013d85279f20ad008a21  hks/monthly/ret10_mom.csv
647b6fdfd06c96cc64b40b480f0db7e814512d84d34ef39a4b355cf8557c6d3e  hks/monthly/ret10_mom12.csv
8b8400651ad08371a4ad891ca344d331c331009972cda4a247e73f10ba61c47a  hks/monthly/ret10_momrev.csv
cb2d82504bf157ad334d2e07159d9fc4dd106029a28b6f3fddd0a665d0c183cf  hks/monthly/ret10_nissa.csv
bc10f794f1ee7c64fbacff1763e7fc2cbcf1a1dea971134884b8db5a0db312a0  hks/monthly/ret10_nissm.csv
8320beaba0485b4299711031622ac92bd765afb425b5883646ff59a09812dfca  hks/monthly/ret10_noa.csv
98190b1e83c39ce1746ae0eafc2857606ee228169af3c0beedf54a41f7248160  hks/monthly/ret10_price.csv
458897bf163f8ca3e46eb83139132b4e02e8d26f58094a4e1d6c11060a799d5f  hks/monthly/ret10_prof.csv
9c0d62e637e25be4ba8ad8455d48d98bdd9cbdb44339d97af46707122e5814cf  hks/monthly/ret10_repurch.csv
afa29210a545ccac7fc2d58b3be252c11bd3773a3007f7c19992519c81fc44de  hks/monthly/ret10_roa.csv
9c5ff7a5b79efd020c56af09ccd8787d19f233a044ab5f20c3f74166e56a809d  hks/monthly/ret10_roaa.csv
f4d40dc86dcebfed9223b63b9b2ad2601930d4ee076ba00cbc701b38c6761ceb  hks/monthly/ret10_roe.csv
be71189aecf7b479fb70f4822e77c29ff1686c579242a21790f5906613f28475  hks/monthly/ret10_roea.csv
2d2bc5abe6762b479e801fa2788cd318d841c9ba2a57f7baa0c1898913118412  hks/monthly/ret10_rome.csv
5e064c7914efd07aaaf5f7abe55aeb36f4888d7fa2e2903d220060f171c56e71  hks/monthly/ret10_season.csv
50d164bbeef9c9437ffb842cd004fb5be29bb81bc435b0b019fd70be057363ab  hks/monthly/ret10_sgrowth.csv
b4ea18cfa115bc2f472947e1a63769648483353860b23f073d7c7c5d7b3abfbe  hks/monthly/ret10_shortint.csv
2b686ad607fc49beaa33669df1bf2d3c9412750d40ffa42d0dfa6d2104c45338  hks/monthly/ret10_shvol.csv
9aa4299011266cc652e6771da14519573409c36e198b73727779bd5d6e162cae  hks/monthly/ret10_size.csv
66e86b6244890debfbce70b591f91a1e21e69244a72c2731d2eda8353c8a56b4  hks/monthly/ret10_sp.csv
5da6686f2f9a8c678e9c8f0418aa5f46e9a7f94eca8dccc425b35ae0c4bafcb8  hks/monthly/ret10_strev.csv
ee11a90d430b62602d3935b4683ead64392ea7a77f8ee947e96243cb5b93c836  hks/monthly/ret10_sue.csv
753a1c563223557df33011c62992e2d7b9c95927f55b03b47512d5e94122f888  hks/monthly/ret10_valmom.csv
0e07504866a8cb8f028f5cb1eee4155918876318d4bab7232758b8f5698bd862  hks/monthly/ret10_valmomprof.csv
d32d3786d77e2bfca653ace043aeb6c054232ba3f8a068e465d841c91e07a6eb  hks/monthly/ret10_valprof.csv
3f078b5b6a1b0c8a45924b705343199e475db78e097659dfb3c0612a1ac2831d  hks/monthly/ret10_value.csv
c52e443dc0d378862e9952f11f593bd6e25eb6253b1988b25b0cf46e8f6f5a48  hks/monthly/ret10_valuem.csv
dfa97a6a6d00a29b2bed60aa50779493a630d9265c9da5c997bb3280b25f86a3  hks/monthly/totalme10_accruals.csv
079d3cf9921ac9a3f4ec9010dc6d1c95d006adcc7719ca9fe71e3772cfa55a79  hks/monthly/totalme10_age.csv
65d81eefaf0c9d7f9272e7ae67ccbb51cd022abc11655e391b0d27922e0e611c  hks/monthly/totalme10_aturnover.csv
7f72eb0a50b536169a260b07058a0b251f361a57376d2ccfec713adbbe6f9063  hks/monthly/totalme10_betaarb.csv
5c832f3c1964ef81333279dd52d7d5c3583d289d3cc5610c3814c808f5199352  hks/monthly/totalme10_cfp.csv
ef15ef6ed4d0dde7860c2350eda5f86859d6220b3270e85ce0a803da743e39bb  hks/monthly/totalme10_ciss.csv
d633e5e29fbefa3f2af8679010c389e664a566ba2b608b1c68119fa664e4e073  hks/monthly/totalme10_debtiss.csv
ecc4bd9778f456e2ff490e8d92fd01cd57ba358ba9d5fa21e37ec05730b44135  hks/monthly/totalme10_divg.csv
ef0e1297bd77c847c283b9622748ccb1b57204ee553b935748dcad4ccb498f32  hks/monthly/totalme10_divp.csv
421b81342f7a9a34aee748662d5f14c3cd711f9680c96e1580a8c6aadc62552c  hks/monthly/totalme10_dur.csv
e1d6df5eb148934c0090ca295f956fc619d3b4798728640cd26c0204dfa86e46  hks/monthly/totalme10_ep.csv
f0963617a8fb46062181d46303e7d5a82248c8204980be7b160d9b4b9c568156  hks/monthly/totalme10_exchsw.csv
037274d7e49e66ca188ce43a7884d3d0cb7d89e7858614af25c15e4e586e2da1  hks/monthly/totalme10_fscore.csv
fd4c8477c74ca3175bf0eeefb2aca6b39414e72799abe4a90be46f35ce0c2709  hks/monthly/totalme10_gltnoa.csv
032a62f39ee6279b1e1690106bcd11b82102098c0c9a79cdd9cb253c96ea4f9b  hks/monthly/totalme10_gmargins.csv
760e60f166ae8b650cb15a73f45e3248ceb73eaf7b7fa9bd1946a17729b8f9ba  hks/monthly/totalme10_growth.csv
09eb30b648eac4ffc481dd45fc36b1ec2797db827e673f9156a111469387e546  hks/monthly/totalme10_igrowth.csv
e0ca9790e106d73c1378d1218cc37032a19c66528e6086c8846eb5ce8002b7c3  hks/monthly/totalme10_indmom.csv
0ceadf5cecd1c1c58de3ce8bd74300e8f2cb8e7fc91e55d3f69bb0c412d58c17  hks/monthly/totalme10_indmomrev.csv
773e346f6e02343faf3f5a35c96110cf89a261399b831799637fceddc3595c17  hks/monthly/totalme10_indrrev.csv
34efba580cfd0513baf5b6b63d97590a07538442f7c5f65ab134754ef37a7a35  hks/monthly/totalme10_indrrevlv.csv
c3f058ba5f79a0eac7fc4c70aa0fbf8ad7d3a8b2f437bf4e337e2be809fe53e8  hks/monthly/totalme10_inv.csv
f1ed88e7f3cd13110e7bc45767dabc50e05b92e15cf2fe71ab38283f1f871722  hks/monthly/totalme10_invaci.csv
1f0f15345606d3e2f54d99a73bdcce1c0ca8dccff1cbabcdefd128c6193b7c54  hks/monthly/totalme10_invcap.csv
9cb7149e342f83edebbc3a9d39e1e3122969740e3e7a2296e14852ef61c4e24f  hks/monthly/totalme10_ipo.csv
cba3d0d58a0d570b99544ce3c2a578ab6fb6613f9116c67cd559c9fa266a6424  hks/monthly/totalme10_ivol.csv
61abf77be29b112b4bfe94c2592fc74c99de29af8e4e6448faa07d89219b6e6c  hks/monthly/totalme10_lev.csv
0105cdbd94a067843cd5eaab1becb2dfef9a9b1a073fe03be6f71958baf98a90  hks/monthly/totalme10_lrrev.csv
9b63efaba7274e823972c0d3ba896aede231649a64d311bfe4522d7ae65cf789  hks/monthly/totalme10_mom.csv
d64e2ee564e3401bde48b185eb5e49c48e6cf7642326a6a983597f48332fc009  hks/monthly/totalme10_mom12.csv
a410219b6f3bf70c6e013f8326e556e08d983ad834836994b997939437069abe  hks/monthly/totalme10_momrev.csv
ecf7fe62bcbc0fa2a70b5694ffd7cb2ffe199a887c7be3a5d3c326b58d99587e  hks/monthly/totalme10_nissa.csv
4fa17cfaad1b64af1c19530bbaa6cad78fd2a355e13f8c735363aeb3132898c5  hks/monthly/totalme10_nissm.csv
5bdaec2b0589fa71df9df380e22590bdc6410d82b2b772756493fb6d24c66bba  hks/monthly/totalme10_noa.csv
af7e74d58d4e4a97859e6da79ea198e524a2e805109947f25c4dca8735a1f49b  hks/monthly/totalme10_price.csv
b836ea46e9f10ffd090b29bf1c9b8ef5fdb03ebd0dd50c9327cbd732a631868d  hks/monthly/totalme10_prof.csv
4fdd9ae01f8d128f0c46b987269a298a2213343be4fd57891ccc99fb07f441d0  hks/monthly/totalme10_repurch.csv
32ed8508af4b547dc415299491bab3b1de69324e4893fab21f0fbd5c9d2110dc  hks/monthly/totalme10_roa.csv
e804afc78435d1d7037fdf7eb975dadb7bd4a5f5ec1000885dc9251cac44ee81  hks/monthly/totalme10_roaa.csv
5145ab0ef3e6d404e8b8fcb80e0de001cd4469c0cccc0f1bad0e597f80a8f0e6  hks/monthly/totalme10_roe.csv
ed67eb26ad9737f594d8616fc812d7658d2881b87b445474dc7b8517ec76efe5  hks/monthly/totalme10_roea.csv
0604aa535230b3b72908bdac3a7594ff5d33401e7755620dd231b3879ef838aa  hks/monthly/totalme10_rome.csv
8cedfaa6e768be1ddef38be97e5cc48cc6b018bcc4e03334d648217ef873fb03  hks/monthly/totalme10_season.csv
aa27984dff0eba217223579511f9791a668dffffb4b8f8f4afa075f7ae28e177  hks/monthly/totalme10_sgrowth.csv
91ee7aec73fc2d5101ebfde51a7cf487165581e91b4c76b8fd4a216c90f6e1a5  hks/monthly/totalme10_shortint.csv
a93dbe3bcc2321d49d0b011f4895b6f4e3abad7203b3245f0037af7248a95ff5  hks/monthly/totalme10_shvol.csv
44a6e56f12dad49c83e7433d35810898cbb4eb4c43fe41c50c23b48cda3e2ac5  hks/monthly/totalme10_size.csv
0bcc88b0083932717b39058597499d9936cbe0aaeba83eaadae13051cea2e512  hks/monthly/totalme10_sp.csv
177463898ebf1b013ba35a3d10d1068f5cc89374f4236de1ed1a1b80185701c8  hks/monthly/totalme10_strev.csv
676ef2d6bd49115a01093a7d480bf77df05438dd83e1b43df8bf94704eeffbc4  hks/monthly/totalme10_sue.csv
c733188b74406971412d3e99ac94eeed79e6f933047ce7e056d4cc4990feed18  hks/monthly/totalme10_valmom.csv
1812d4d2ab8989961b3b6b682e9419a5142f228c66e870fd10b5add38d98b6a2  hks/monthly/totalme10_valmomprof.csv
c1eb6d7c479a319331bf7553a5111ad5cf926fe19f727d4473a5132abed80981  hks/monthly/totalme10_valprof.csv
984edf25cae16cef160b28b10d0b078e4e4bcc77de4dbedbc7b38bf7094d9a4a  hks/monthly/totalme10_value.csv
1eaf9853ce571e1cc90047b53a267edec0843808204babcd000941d2db9a511a  hks/monthly/totalme10_valuem.csv
4cac7e5f9ce086782e909b5bc542490e70b2728968c26dc76f01a0edba0e1b7e  hks/readme.txt
d87bcbee1de4003a74a4e5fe879409af02049289f8d1b175ee69b68ce08aeeeb  jkp/raw/usa_all_factors_daily_vw_cap.zip
0275b7f6c85b7d93d974174bd3e325abb05cc0d7aff75437f9e18051361a49bd  jkp/raw/usa_mkt_daily_vw_cap.zip
f99de5cfd657bc34fe40f365d506ed3ea30c55425ee95c7531788f14dd4f5ff0  jkp/usa_jkp_vw_cap_daily_long.csv.gz
0e6346e06dc4b997938afd4347ec2d517ea08aa12b1aedbb54ed994f67dec49f  scripts/build_us_data.py
50774f4b3ec4812685134ea49a8a9c70452c16d710515e93135d934e9c206e63  scripts/hks_names.txt
e46d10cdcf287890b7aeb8fb1cf3d769157c4866c1a8f750f97f6eada0e85f5e  tables/hks_anomaly_map.csv
cb9a012cac13028d814a15c584bcd1e761500cc6c5e0503a7e08bdb3df2d4570  tables/hks_daily_vs_monthly.csv
5ddd3689578d13ae8a459c6beb1a9c790d00871531b2bc36659839a7e5278752  tables/jkp_coverage.csv
```

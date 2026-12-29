# task1_lit: 선행연구 정리

> 이 폴더의 파일은 전부 올라와 있다. 빠진 것은 없다.

- literature_table.csv: 문헌 표. "확인 수준"과 "KCI" 열을 볼 것
  - 본문: 원문의 방법·결과를 읽음 / 본문(결론 위주): 원문의 초록과 결론을 대조함, 방법 세부는 정독하지 않음 / 본문(결론·표본외 부분). 현재 표에 "초록" 수준으로만 확인한 논문은 없다
  - KCI 등재: KCI 논문 페이지의 표시로 확인(2026-12-17 현재 표시이며 게재 당시 등급이 아님)
- related_work_draft.md: 선행연구 절 초안 (한국어)
- journal_scan.py, journal_scan.csv: 증권학회지·금융공학연구·재무연구·재무관리연구의 Crossref 등록 논문 제목 검색. Crossref 등록 범위만 봤다(금융공학연구는 2019년까지, 재무관리연구는 2015~2019년)
- crossref_results.json, abstracts.json: 조회 원자료
- crossref_lookup.py, abstracts.py, make_table.py: 조회와 표 생성 코드

서지정보는 2026-12-17에 Crossref와 KCI에서 조회했다. 국내 논문 추가 검색은 Crossref 제목 검색(journal_scan.py)과 KCI 도메인 웹 검색으로 했다. 전수 검색은 아니다.
HKS는 NBER 26708판, Shu-Mulvey·Shu-Yu-Mulvey·Bemporad는 arXiv판, Asness 외(2017)는 SSRN 게재 전 판(2017-03-07), Nystrup 외(2020, ESWA)와 Nystrup 외(2020, JFDS)는 저자 수락본, Aydınhan 외는 SSRN 2024-03-20판, Asness(2016)는 SSRN 작업본(2016-04-14), Welch-Goyal은 SSRN 2006-01판, Ang-Timmermann은 NBER/CEPR 워킹페이퍼(2011-06-22)를 읽었다. 게재본과 다를 수 있다. Carrasco 외(2014)와 Lee(2024)는 게재본이다. Carrasco는 스캔 이미지를 쪽별로 읽었고 정리와 증명은 훑지 않았다. Lee(2024)는 한글 본문의 글자 추출이 되지 않아 쪽 이미지로 서론, 연구 구성, 결론(요약 및 시사점)을 읽었고, 3장의 소주제별 요약은 읽지 않았다. KNS(2018, 2020), JKP(2023), Ehsani-Linnainmaa(2022), Bosancic 외(2024)는 게재본을 읽었다.
원문 PDF는 라이선스 문제로 이 묶음에 넣지 않았다.

## SHA-256

| 파일 | SHA-256 |
|---|---|
| literature_table.csv | `a75f214733debbb9424a6330b130e1f4ec0debba7abdebe33d3393bed4f19eec` |
| crossref_results.json | `b21815bed6652f375552487fab6148f8b3ef701ca009ff466bce82ab8e4a7272` |
| abstracts.json | `e213d2172f6804e9fb6d7b9c915f228f31615ea4676aa4f29a123ef960bfbf8d` |
| related_work_draft.md | `770dd3a3a3d487b97d9a1075409d73d919c3630e4b29bbb9273c3df63c920028` |
| journal_scan.csv | `9edb457ad8781f76f5fce7db224ab894571fde579563207dad1bd34b54a81998` |

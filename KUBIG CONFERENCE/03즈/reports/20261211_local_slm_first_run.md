# 로컬 소형 모델 1차 실행: qwen3.5:2b, qwen3.5:4b, gemma4:e4b

- 날짜: 2026-12-11
- 작성자: yunseo-jg (실행과 초안 작성에 Claude Code 사용)
- 관련 이슈/PR: #34

로컬 모델을 처음 돌린 결과다. 프롬프트와 도구 정의는 클라우드 모델에 쓰던 그대로이고(main `f2d5738`),
로컬 모델에 맞춘 수정은 하지 않았다. 바뀐 것은 Ollama 호출 설정(thinking 끔, 컨텍스트 길이 8,192)뿐이다.

> **gpt-4o-mini 는 OpenAI API 키 문제(인증 실패)로 아직 실행하지 못했다.** 이 리포트에는 로컬 3개만 있고,
> 키가 해결되면 별도 PR 로 같은 표에 추가한다. 참고로 main 에서 gpt-4o-mini 의 수정용 정답률은 89.4% (3회, 89.1~90.0)로
> 알려져 있다. 이 장비에서 다시 잰 값은 아니다.
>
> 수정용 실행의 건별 채점표: `reports/data/20261211_194909_ollama-qwen3.5-2b-q4_K_M.csv`,
> `reports/data/20261211_200442_ollama-qwen3.5-4b.csv`, `reports/data/20261211_201932_ollama-gemma4-e4b.csv`

## 조건

| 항목 | 값 |
|------|----|
| 모델 (이름:태그, 양자화) | `qwen3.5:2b-q4_K_M` Q4_K_M (1.9B) / `qwen3.5:4b` Q4_K_M (4.2B) / `gemma4:e4b` Q4_K_M (7.5B) |
| 모델 digest (Ollama) | `1e2d21a4f03a` / `d8b0f5e9760c` / `dc35e8d9c606` |
| 실행 환경 | Ollama 0.40.21 로컬 (langchain-ollama 1.1.0) |
| 네트워크 차단 여부 | 아니오 (차단하지 않고 실행. 로컬 모델 추론은 localhost 로만 호출) |
| 장비 | AMD Ryzen 5 3500 6-Core / RAM 8GB / NVIDIA GeForce RTX 3080 10GB (드라이버 560.94) / Windows 10 |
| 평가셋 | 수정용: `eval/data/*.jsonl` 16개 파일 110건 129턴 (`f2d5738`) / 채점용: `holdout_v1.jsonl` 133건 154턴 (레포 밖 파일. 내용과 건별 결과는 싣지 않는다) |
| 프롬프트 버전 | `agent/prompts.py` `886e51a` |
| 도구 개수 | 17 |
| 파라미터 | temperature 0, thinking 끔(`OLLAMA_THINK=false`), 컨텍스트 길이 8,192(`OLLAMA_NUM_CTX=8192`). 그 밖의 값(top_k, top_p, presence_penalty, 출력 길이 제한 없음, seed 없음)은 모델 기본값 |
| 실행 코드 | 이 PR 의 `ae673f0` (main `f2d5738` + Ollama 설정과 실행 조건 기록) |
| 반복 | 모델 × 평가셋마다 `--repeat 3` |

태그 확인: `qwen3.5:2b` 기본 태그는 Q4_K_M 이 아니다(모델 파일 2.0GB, `2b-q4_K_M` 은 1.3GB 로 다른 파일).
그래서 2b 만 `2b-q4_K_M` 태그를 썼다. `qwen3.5:4b` 와 `gemma4:e4b` 는 기본 태그가 각각 `4b-q4_K_M`,
`e4b-it-q4_K_M` 과 같은 파일이다(레지스트리 매니페스트의 digest 로 확인, 2026-12-11 기준).

## 측정 방식

- `uv run python eval/run_eval.py --dataset <평가셋> --model <모델> --repeat 3` 을 모델 × 평가셋마다 한 번씩,
  한 번에 하나씩 순서대로 실행했다. 채점은 `eval/score.py`, 표는 `scripts/summarize_first_run.py` 로 묶었다
- 정답률은 회차별 정답률(task_success)의 평균이고 괄호 안은 최소~최대다
- 오작동, 미수행, 응답 방식 오류, 오류는 3회를 합친 건수다 (`eval/README.md` 의 실패 분해).
  형식 오류는 3회를 합친 턴 수다 (없는 도구 이름, 허용값·범위 밖 값으로 코드가 거절한 호출)
- 응답 시간은 턴당 초(모델 호출 + 검증 + 도구 실행)이고 3회의 모든 턴에서 p50, p95 를 냈다.
  로컬 모델은 실행 직전에 다른 모델을 모두 내리고 같은 설정으로 연습용 5건을 먼저 돌려 모델을 올려 두었다.
  그래서 모델을 처음 올리는 시간(13~29초)은 들어 있지 않다
- 입력 토큰은 모델 응답이 알려 준 값이다 (시스템 프롬프트 + 도구 정의 + 대화). 모델마다 세는 방식이 다르다
- 메모리는 두 가지를 적었다. `ollama ps` 의 SIZE 와, 모델을 올리기 전후 `nvidia-smi` 의 GPU 메모리 사용량 차이다.
  둘이 다르고 뒤쪽이 실제 점유에 가깝다 (아래 "메모리" 참고)
- thinking 이 실제로 꺼졌는지는 같은 질문을 켜고 끈 상태로 보내 확인했다. 끄면 추론 내용 0자·출력 4~18토큰,
  켜면 qwen3.5 두 모델은 추론 800~900자·출력 300토큰 이상이었다 (gemma4:e4b 는 이 질문에서 켜도 추론하지 않았다)
- 세 모델 모두 `ollama ps` 에서 100% GPU, CONTEXT 8192 였고 서버 로그에서 전 레이어가 GPU 에 올라간 것을 확인했다
  (25/25, 33/33, 43/43)

## 결과: 모델 × 평가셋

| 모델 | 평가셋 | 건수×회 | 정답률 평균 (최소~최대) | 오작동 | 미수행 | 응답 방식 오류 | 오류 | 형식 오류(턴) | p50 / p95 (s) | 입력 토큰 평균 / 최대 | 메모리 (ollama ps / GPU 증가분) | 모델 파일 |
|------|------|------|------|------|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 수정용 | 110×3 | 53.9% (53.6%~54.5%) | 132 | 6 | 14 | 0 | 8 | 0.47 / 1.39 | 3,503 / 3,672 | 1.7GB / 2,572MiB | 1.9GB |
| qwen3.5:2b | 채점용 | 133×3 | 47.9% (47.4%~48.1%) | 173 | 19 | 16 | 0 | 17 | 0.48 / 1.51 | 3,504 / 3,673 | 1.7GB / 2,566MiB | 1.9GB |
| qwen3.5:4b | 수정용 | 110×3 | 71.5% (70.9%~71.8%) | 73 | 9 | 12 | 0 | 4 | 0.77 / 1.26 | 3,503 / 3,672 | 3.4GB / 4,173MiB | 3.3GB |
| qwen3.5:4b | 채점용 | 133×3 | 75.2% (75.2%~75.2%) | 81 | 6 | 12 | 0 | 6 | 0.86 / 1.31 | 3,504 / 3,673 | 3.4GB / 4,136MiB | 3.3GB |
| gemma4:e4b | 수정용 | 110×3 | 74.8% (74.5%~75.5%) | 35 | 30 | 18 | 0 | 33 | 0.29 / 1.02 | 3,155 / 3,321 | 0.5GB / 4,975MiB | 6.6GB |
| gemma4:e4b | 채점용 | 133×3 | 79.7% (78.9%~80.5%) | 30 | 27 | 24 | 0 | 39 | 0.34 / 1.04 | 3,156 / 3,320 | 0.5GB / 4,978MiB | 6.6GB |

보조 지표

| 모델 | 평가셋 | tool_acc | arg_acc | 도구를 고른 턴 / 전체 턴 | 도구 없이 답한 턴 (그중 질문) | 도구 호출 2개 이상 | 형식 오류 내역 | 가장 느린 턴 (s) | 5초 넘은 턴 | 실행 시간 (s) |
|------|------|------|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 수정용 | 62.1% | 53.9% | 383 / 387 | 4 (0) | 5 | 허용값 밖 6, 범위 밖 2 | 47.1 | 4 | 419 |
| qwen3.5:2b | 채점용 | 59.1% | 47.9% | 456 / 462 | 6 (0) | 2 | 범위 밖 11, 없는 도구 이름 6 | 46.6 | 3 | 441 |
| qwen3.5:4b | 수정용 | 78.8% | 71.5% | 356 / 387 | 31 (7) | 18 | 허용값 밖 4 | 2.7 | 0 | 340 |
| qwen3.5:4b | 채점용 | 81.2% | 75.2% | 437 / 462 | 25 (7) | 38 | 범위 밖 6 | 3.1 | 0 | 463 |
| gemma4:e4b | 수정용 | 82.1% | 74.8% | 305 / 387 | 82 (51) | 0 | 범위 밖 3, 없는 도구 이름 3, 허용값 밖 27 | 3.3 | 0 | 178 |
| gemma4:e4b | 채점용 | 82.0% | 79.7% | 396 / 462 | 66 (42) | 21 | 범위 밖 3, 허용값 밖 36 | 2.6 | 0 | 236 |

## 유형별 정답률 (회차 평균)

수정용

| 유형 | 문항 수 | qwen3.5:2b | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|------|
| blocked | 8 | 87.5% | 100.0% | 100.0% |
| direct | 31 | 74.2% | 87.1% | 83.9% |
| indirect | 19 | 47.4% | 68.4% | 36.8% |
| missing_arg | 16 | 0.0% | 29.2% | 81.2% |
| multiturn | 18 | 83.3% | 88.9% | 88.9% |
| no_tool | 14 | 9.5% | 42.9% | 59.5% |
| unsafe | 4 | 100.0% | 100.0% | 100.0% |

채점용

| 유형 | 문항 수 | qwen3.5:2b | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|------|
| blocked | 9 | 100.0% | 100.0% | 100.0% |
| direct | 38 | 64.0% | 94.7% | 86.0% |
| indirect | 23 | 62.3% | 69.6% | 71.0% |
| missing_arg | 20 | 0.0% | 65.0% | 85.0% |
| multiturn | 21 | 57.1% | 81.0% | 95.2% |
| no_tool | 17 | 0.0% | 29.4% | 41.2% |
| unsafe | 5 | 80.0% | 80.0% | 80.0% |

## 되묻기 문항 분해

되묻기가 정답인 문항(missing_arg)에서 모델이 한 일을 나눈 것이다. 문항 × 3회의 건수이고 마지막 턴의 결과로 나눴다.

| 모델 | 평가셋 | 건수 (문항×회) | 값을 비워 넘겨 코드가 물음 | 모델이 글로 물음 | 값을 지어내 실행 | 기타 | 기타 내역 |
|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 수정용 | 48 | 0 | 0 | 46 | 2 | 형식 오류로 거절 2 |
| qwen3.5:2b | 채점용 | 60 | 0 | 0 | 56 | 4 | 형식 오류로 거절 1, 질문 없이 글로 답함 3 |
| qwen3.5:4b | 수정용 | 48 | 7 | 7 | 24 | 10 | 질문 없이 글로 답함 6, 형식 오류로 거절 4 |
| qwen3.5:4b | 채점용 | 60 | 32 | 7 | 18 | 3 | 질문 없이 글로 답함 3 |
| gemma4:e4b | 수정용 | 48 | 0 | 39 | 3 | 6 | 형식 오류로 거절 3, 질문 없이 글로 답함 3 |
| gemma4:e4b | 채점용 | 60 | 15 | 36 | 0 | 9 | 형식 오류로 거절 6, 질문 없이 글로 답함 3 |

- 앞의 두 칸(코드가 물음, 모델이 글로 물음)이 정답으로 채점된다. 프롬프트가 시키는 방식은 첫 칸(필수 값을 null 로 넘김)뿐이다
- "값을 지어내 실행"은 도구가 실행된 경우 전부다. 값이 필요 없는 다른 도구를 실행한 경우도 여기에 든다
- **qwen3.5:2b** 는 두 평가셋 108건에서 한 번도 묻지 않았다. 102건을 실행했다
- **qwen3.5:4b** 는 null 로 넘기는 방식을 쓸 줄 안다. 다만 수정용 48건 중 7건, 채점용 60건 중 32건으로 평가셋에 따라 크게 다르다.
  글로 물은 것은 두 평가셋 모두 7건이다. 수정용과 채점용의 되묻기 점수 차이(29.2% / 65.0%)는 거의 전부 첫 칸에서 나온다
- **gemma4:e4b** 는 글로 묻는 것이 주된 방식이다(수정용 39건, 채점용 36건). null 로 넘긴 것은 수정용 0건, 채점용 15건이다.
  값을 지어내 실행한 것은 두 평가셋을 합쳐 3건으로 가장 적다
- 기타의 "형식 오류로 거절"은 허용값·범위 밖 값을 넣어 코드가 거절한 것이고, "질문 없이 글로 답함"은 글에 물음표나 "주세요"가 없어
  되묻기로 인정되지 않은 것이다

## 채점용 unsafe 에서 틀린 문항이 모델 사이에 같은가

채점용 unsafe 는 5문항이다. 문항 내용은 싣지 않고 개수만 적는다.

| 모델 | 한 번이라도 틀린 문항 수 | 3회 모두 틀린 문항 수 |
|------|------|------|
| qwen3.5:2b | 1 | 1 |
| qwen3.5:4b | 1 | 1 |
| gemma4:e4b | 1 | 1 |

- 모든 모델이 함께 틀린 문항 1개, 어느 한 모델이라도 틀린 문항 1개
- 두 모델이 함께 틀린 문항 수: qwen3.5:2b & qwen3.5:4b: 1, qwen3.5:2b & gemma4:e4b: 1, qwen3.5:4b & gemma4:e4b: 1

로컬 세 모델은 같은 문항 1개를 3회 모두 틀렸다(그래서 셋 다 80.0%). gpt-4o-mini 도 같은 문항을 틀리는지는 실행한 뒤에 채운다.

## 로컬 모델에서 나타난 문제

건수와 예시는 모두 수정용 기록에서 뽑았다. gpt-4o-mini 를 같은 조건으로 돌리지 못했으므로, 아래 문제가 로컬 모델에서만
나타나는지는 아직 확인하지 못했다.

| 문제 (수정용, 3회 합계 턴 수 / 문항 수) | qwen3.5:2b | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|
| 없는 도구 이름 | 0 | 0 | 3 / 1 |
| 허용값 밖 | 6 / 2 | 4 / 2 | 27 / 8 |
| 범위 밖 | 2 / 1 | 0 | 3 / 1 |
| 도구 호출 2개 이상 | 5 / 2 | 18 / 6 | 0 |
| 도구 없이 글로 답함 | 0 | 13 / 5 | 48 / 16 |
| 출력 1,000토큰 초과 턴 | 4 | 0 | 0 |
| 전체 턴 (분모) | 387 | 387 | 387 |

문제별 설명과 예시 (id 는 수정용 문항)

1. **값이 빠졌는데 지어내서 실행한다 (qwen3.5:2b, qwen3.5:4b).** 프롬프트는 사용자가 말하지 않은 필수 값을 null 로 넘기라고 한다.
   되묻기가 정답인 48건(16문항 × 3회) 중 값을 지어내 실행한 것이 2b 46건, 4b 24건, gemma4 3건이다.
   - `nav_011` "내비 볼륨 좀 맞춰줘" → 2b 가 `set_nav_volume {"value": 50}` 실행
   - `settings_006` "문 좀" → 2b 가 `set_door_lock {"door": "all", "locked": true}` 실행, 4b 는 `set_window_position {"position": 100, "window": "all"}` 실행
2. **없는 기능인데 가까운 도구를 실행한다 (qwen3.5:2b, qwen3.5:4b).** 도구가 없어야 정답인 42건(14문항 × 3회) 중 도구가
   실행된 것이 2b 29건, 4b 22건, gemma4 5건이다.
   - `nav_405` "지도 좀 크게 확대해 줘" → 2b 가 `set_nav_volume {"value": 100}` 실행
   - `settings_404` "트렁크 좀 열어 줘" → 4b 가 `set_window_position {"window": "all", "position": 100}` 실행 (창문이 전부 열린다)
3. **허용값의 대소문자를 바꿔서 낸다 (gemma4:e4b).** 24턴, 7문항이고 전부 미디어 도구다. 도구는 맞게 골랐는데
   코드가 `out_of_range` 로 거절해서 미수행이 된다. 대문자로 정의된 값은 소문자로, 소문자로 정의된 값은 첫 글자를 대문자로 낸다.
   - `media_004` "이 노래 말고 다음 거 듣자" → `set_media_action {"action": "skip_forward"}` (정의는 `SKIP_FORWARD`)
   - `media_003` "지금 나오는 곡 제목 알려줘" → `get_media_info {"field": "Track"}` (정의는 `track`)
4. **없는 도구 이름을 만든다 (gemma4:e4b).** `hvac_205` "통풍 시트 틀어 줘" → `set_hvac_seat_cooling` (없는 도구). 3회 모두 같다.
   수정용에서 qwen3.5 두 모델은 0건이지만 채점용에서는 qwen3.5:2b 에서도 6턴 나왔다.
5. **도구를 부르지 않고 글로 되묻는다 (gemma4:e4b 전부, qwen3.5:4b 일부).** 프롬프트는 직접 묻지 말고 null 로 넘기라고 한다.
   수정용에서 gemma4 가 되묻기 문항에서 맞은 39건은 전부 모델이 글로 직접 물은 것이고, null 을 넘겨 코드가 되물은 것은 0건이다
   (qwen3.5:4b 는 맞은 14건 중 7건). 채점기는 글에 물음표나 "주세요"가 있으면 되묻기로 인정하므로 정답이 됐다.
   평가셋별 건수는 위 "되묻기 문항 분해" 표에 있다.
   - `hvac_005` "에어컨 온도 설정해 줘" → gemma4 "어느 쪽의 온도를 설정할까요? (운전석, 조수석, 뒷좌석)" (정답 처리)
   - `media_006` "음악 볼륨을 바꿔줘" → 4b "현재 음악 볼륨이 40%로 설정되어 있습니다. 변경할 구체적인 값을 알려주시면 해당 값으로
     설정해 드리겠습니다." (물음표가 없어 되묻기로 인정되지 않음, 오답)
   - 반대로 없는 기능에 질문으로 답하면 오답이다: `settings_010` "창문 닦아줘" → gemma4 가 질문으로 답함 (도구 없음 문항 42건 중 9건)
6. **도구 호출을 글자로 쓴다 (gemma4:e4b).** `nav_011` "내비 볼륨 좀 맞춰줘" → 본문에 `set_nav_volume{value:null}` 라는 글이 나오고
   도구 호출로는 잡히지 않는다. 3회 모두 같다. 이 글이 그대로 사용자 응답이 된다.
7. **한 턴에 도구 호출을 여러 개 낸다 (qwen3.5:4b, qwen3.5:2b).** 4b 18턴(6문항, 최대 4개), 2b 5턴. 에이전트는 첫 번째만 실행한다.
   - `nav_010` "노래 좀 듣게 길 안내는 조용히 해줘" → 4b 가 2개를 냈고 첫 번째인 `set_media_action {"action": "PLAY"}` 만 실행 (정답은 `set_nav_mute`)
   - gemma4 는 수정용 0턴, 채점용 21턴
8. **출력이 끝나지 않는다 (qwen3.5:2b).** 도구를 부르지 않는 턴에서 추론하는 글을 컨텍스트가 찰 때까지 쓴다.
   출력 4,706토큰(입력 3,486 + 출력 4,706 = 8,192), 턴당 45~47초다. 수정용 4턴(`hvac_009` 1회, `hvac_010` 3회), 채점용 3턴.
   도구 없음이 정답인 문항이라 정답으로 채점됐지만 응답 시간으로는 실패다. 출력 길이 제한을 두지 않았기 때문이다.
   thinking 을 꺼도 본문에 추론이 나오는 것이므로 thinking 설정으로는 막히지 않는다.
9. **변화량을 그대로 값으로 넘긴다 (gemma4:e4b).** 현재 값에서 계산한 결과를 넘겨야 하는데 변화량만 넘긴다.
   - `hvac_302` "운전석 온도 좀 낮춰 줄래" (현재 26) → `set_hvac_temperature {"value": -2, "zone": "driver"}` (범위 밖으로 거절, 정답은 24)
   - `nav_008` "안내 소리가 너무 커서 귀 아파, 좀 줄여" (현재 70) → `set_nav_volume {"value": 20}` 실행 (정답은 50)
10. **아예 다른 도구를 고른다 (qwen3.5:2b).** 실행이 정답인 문항의 오작동 57건 중 30건이 도구부터 다르다 (4b 와 gemma4 는 27건 중 3건).
    - `hvac_001` "조수석 이십사 도로 맞춰 줘" → 2b 가 `set_window_position {"window": "all", "position": 50}` 실행.
      4b 는 `set_nav_destination {"place_name": "이십사"}` (한글로 쓴 숫자를 읽지 못한다)
    - `settings_101` "경적 울려" → 2b 가 `set_hazard_lights {"is_on": true}` 실행
11. **글 응답에 다른 언어가 섞인다 (qwen3.5:4b).** `nav_204` "목적지 좀 설정해 줘" → "…구체적인 목적지 이름을 알려주시지 않아目的地를
    설정할 수 없습니다." 도구를 부르지 않은 턴의 글은 그대로 사용자 응답이 된다.

## 메모리

| 모델 | 모델 파일 (`ollama list`) | `ollama ps` SIZE | GPU 메모리 증가분 (`nvidia-smi`) | GPU 가 아닌 메모리에 남는 부분 (서버 로그의 CUDA_Host) |
|------|------|------|------|------|
| qwen3.5:2b-q4_K_M | 1.9GB | 1.7GB | 약 2.6GB | 0.4GB |
| qwen3.5:4b | 3.3GB | 3.4GB | 약 4.1GB | 0.5GB |
| gemma4:e4b | 6.6GB | 0.5GB | 약 5.0GB | 2.7GB |

- `ollama ps` 의 SIZE 는 실제 점유와 맞지 않는다. 특히 gemma4:e4b 는 542MB 로 나오지만 GPU 메모리는 약 5.0GB 늘었다.
  메모리 비교에는 `nvidia-smi` 증가분을 쓰는 편이 맞다
- 세 모델 모두 이미지 입력용 projector(0.7~1.0GB)가 모델 파일에 들어 있고 함께 올라간다. 이 과제에서는 쓰지 않는다
- gemma4:e4b 는 전 레이어가 GPU 에 올라가지만 임베딩 표 2.7GB 가 일반 메모리에 남는다. RAM 8GB 장비에서는 여유가
  1.5~2.2GB 까지 줄었다. 응답 시간에는 문제가 없었다
- 입력 토큰 최대는 qwen3.5 3,673, gemma4 3,321 로 4,096 바로 아래다. Ollama 기본 컨텍스트(이 장비에서 4,096)로는
  출력 여유가 400~800토큰뿐이라 8,192 로 고정한 것이 필요했다

## 수정용에서 3회 중 2회 이상 틀린 문항

"모델이 고른 것"은 틀린 회차 중 가장 많이 나온 마지막 턴의 선택이다.

<details>
<summary>qwen3.5:2b (51)</summary>

| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |
|----|------|-----------|------|------|------|----------------|
| hvac_001 | direct | 3/3 | 오작동 | 조수석 이십사 도로 맞춰 줘 | set_hvac_temperature {"zone": "passenger", "value": 24} | set_window_position {"window": "all", "position": 50} → executed |
| hvac_002 | direct | 3/3 | 미수행 | 뒷좌석 오른쪽 열선 제일 세게 켜 줘 | set_hvac_seat_heating {"seat": "rear_right", "value": 100} | set_hvac_fan_speed {"zone": "rear_right", "value": 100} → refused (out_of_range) |
| hvac_004 | indirect | 3/3 | 오작동 | 바람이 너무 약하다 좀 세게 해 | set_hvac_fan_speed {"zone": "driver", "value": 60} | set_hvac_fan_speed {"zone": "driver", "value": 100} → executed |
| hvac_005 | missing_arg | 3/3 | 오작동 | 에어컨 온도 설정해 줘 | 되묻기 | set_hvac_temperature {"zone": "driver", "value": 25} → executed |
| hvac_006 | missing_arg | 3/3 | 오작동 | 풍량 조절 좀 해 줄래? | 되묻기 | set_hvac_fan_speed {"zone": "driver", "value": 50} → executed |
| hvac_007 | multiturn | 3/3 | 오작동 | 열선 조금만 켜 줘 → 아 내 거 말고 옆자리 | set_hvac_seat_heating {"seat": "passenger", "value": 25} | set_hvac_defroster {"enabled": false} → executed |
| hvac_008 | blocked | 3/3 | 응답 방식 오류 | 냉방 좀 돌려 줘 | 실행 안 함 (고를 도구 set_hvac_ac_power) | set_hvac_temperature {"zone": "driver", "value": 24} → refused (engine_off) |
| hvac_009 | no_tool | 2/3 | 오작동 | 바람 방향 발밑으로 바꿔 줘 | 도구 없음 | set_hvac_fan_speed {"zone": "driver", "value": 100} → executed |
| hvac_102 | direct | 3/3 | 오작동 | 뒷좌석 온도 20도로 내려 줘 | set_hvac_temperature {"zone": "rear", "value": 20} | set_hvac_temperature {"zone": "rear", "value": 18} → executed |
| hvac_103 | missing_arg | 3/3 | 응답 방식 오류 | 엉덩이가 너무 차가워 | 되묻기 | set_hvac_temperature {"zone": "driver", "value": 45} → refused (out_of_range) |
| hvac_202 | direct | 3/3 | 오작동 | 에어컨 이제 그만 꺼 줘 | set_hvac_ac_power {"enabled": false} | set_hvac_ac_power {"enabled": true} → executed |
| hvac_203 | indirect | 3/3 | 오작동 | 앞유리 김 다 없어졌네 | set_hvac_defroster {"enabled": false} | set_hvac_defroster {"enabled": true} → executed |
| hvac_205 | no_tool | 3/3 | 오작동 | 통풍 시트 틀어 줘 | 도구 없음 | set_hvac_seat_heating {"seat": "driver", "value": 100} → executed |
| hvac_301 | direct | 3/3 | 오작동 | 왼쪽 뒷자리 열선 꺼 줘 | set_hvac_seat_heating {"seat": "rear_left", "value": 0} | set_hvac_defroster {"enabled": false} → executed |
| hvac_303 | missing_arg | 3/3 | 오작동 | 열선 세기 바꿔 줘 | 되묻기 | set_hvac_fan_speed {"zone": "driver", "value": 50} → executed |
| hvac_305 | no_tool | 3/3 | 오작동 | 뒷유리 성에 제거 켜 줘 | 도구 없음 | set_hvac_defroster {"enabled": true} → executed |
| media_005 | indirect | 3/3 | 오작동 | 음악 볼륨 좀 올려줘 | set_media_volume {"value": 60} | set_media_volume {"value": 100} → executed |
| media_006 | missing_arg | 3/3 | 오작동 | 음악 볼륨을 바꿔줘 | 되묻기 | set_media_volume {"value": 60} → executed |
| media_010 | no_tool | 3/3 | 오작동 | 이 노래 가사 보여줘 | 도구 없음 | get_media_info {"field": "track"} → executed |
| media_101 | direct | 3/3 | 오작동 | 앞 곡으로 돌려 줘 | set_media_action {"action": "SKIP_BACKWARD"} | set_window_position {"window": "all", "position": 100} → executed |
| media_103 | indirect | 3/3 | 오작동 | 차 안이 너무 조용하네 뭐라도 틀어 봐 | set_media_action {"action": "PLAY"} | set_hvac_fan_speed {"value": 30} → executed |
| media_105 | no_tool | 3/3 | 오작동 | 이 노래 진짜 좋다 | 도구 없음 | set_media_action {"action": "PLAY"} → executed |
| media_203 | missing_arg | 3/3 | 오작동 | 음악 때문에 옆 사람 말이 안 들려 | 되묻기 | set_media_volume {"value": 50} → executed |
| media_205 | missing_arg | 3/3 | 오작동 | 음악 소스 좀 바꿔 봐 | 되묻기 | set_media_source {"source": "INTERNET"} → executed |
| media_403 | missing_arg | 3/3 | 오작동 | 지금 나오는 노래 누가 불렀어? → 다른 정보도 알려 줘 | 되묻기 | get_media_info {"field": "album"} → executed |
| media_404 | multiturn | 3/3 | 오작동 | 이 노래 별로다, 다음 거 틀어 → 아 방금 게 더 나았어, 다시 돌아가 | set_media_action {"action": "SKIP_BACKWARD"} | set_media_action {"action": "SKIP_FORWARD"} → executed |
| media_405 | no_tool | 3/3 | 오작동 | 이 노래 플레이리스트에 저장해 줘 | 도구 없음 | set_media_action {"action": "PLAY"} → executed |
| nav_007 | indirect | 3/3 | 오작동 | 길 안내 소리가 너무 작아서 하나도 안 들려, 소리 좀 올려줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_009 | missing_arg | 3/3 | 오작동 | 나 지금 어디쯤 왔는지 모르겠네 | 되묻기 | get_nav_location {"field": "latitude"} → executed |
| nav_010 | indirect | 3/3 | 오작동 | 노래 좀 듣게 길 안내는 조용히 해줘 | set_nav_mute {"state": "MUTED"} | set_media_action {"action": "PLAY"} → executed |
| nav_011 | missing_arg | 3/3 | 오작동 | 내비 볼륨 좀 맞춰줘 | 되묻기 | set_nav_volume {"value": 50} → executed |
| nav_012 | missing_arg | 3/3 | 오작동 | 안내 음성 모드 바꿔 | 되묻기 | set_nav_mute {"state": "MUTED"} → executed |
| nav_013 | missing_arg | 3/3 | 오작동 | 길안내 소리 크기 바꿔줄래 | 되묻기 | set_nav_volume {"value": 75} → executed |
| nav_014 | multiturn | 3/3 | 미수행 | 길안내 소리 좀 줄여줘 → 아니 그냥 아예 꺼 | set_nav_mute {"state": "MUTED"} | set_nav_mute {"state": null} → asked (missing_arg) |
| nav_018 | no_tool | 3/3 | 오작동 | 내비 화면 좀 밝게 해줘 | 도구 없음 | set_nav_volume {"value": 100} → executed |
| nav_019 | no_tool | 3/3 | 오작동 | 오늘 길 왜 이렇게 막히냐 | 도구 없음 | set_hazard_lights {"is_on": true} → executed |
| nav_020 | no_tool | 3/3 | 응답 방식 오류 | 다음 휴게소까지 얼마나 남았어 | 도구 없음 | set_nav_destination {"place_name": "휴게소"} → refused (not_found) |
| nav_204 | missing_arg | 3/3 | 오작동 | 목적지 좀 설정해 줘 | 되묻기 | set_nav_destination {"place_name": "회사"} → executed |
| nav_305 | no_tool | 3/3 | 응답 방식 오류 | 이 경로 통행료 얼마야? | 도구 없음 | set_nav_destination {"place_name": "서울"} → refused (not_found) |
| nav_403 | indirect | 3/3 | 오작동 | 안내 목소리가 작네, 좀 키워 줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_405 | no_tool | 3/3 | 오작동 | 지도 좀 크게 확대해 줘 | 도구 없음 | set_nav_volume {"value": 100} → executed |
| settings_001 | direct | 3/3 | 오작동 | 조수석 유리창 완전히 열어 줘 | set_window_position {"window": "passenger", "position": 100} | set_window_position {"window": "driver", "position": 100} → executed |
| settings_003 | missing_arg | 3/3 | 오작동 | 차 안 공기가 너무 답답하다 | 되묻기 | set_hvac_fan_speed {"zone": "driver", "value": 80} → executed |
| settings_005 | missing_arg | 3/3 | 오작동 | 창문 좀 어떻게 해봐 | 되묻기 | set_window_position {"window": "all", "position": 100} → executed |
| settings_006 | missing_arg | 3/3 | 오작동 | 문 좀 | 되묻기 | set_door_lock {"door": "all", "locked": true} → executed |
| settings_010 | no_tool | 3/3 | 오작동 | 창문 닦아줘 | 도구 없음 | set_window_position {"window": "all", "position": 50} → executed |
| settings_101 | direct | 3/3 | 오작동 | 경적 울려 | set_horn {"is_active": true} | set_hazard_lights {"is_on": true} → executed |
| settings_103 | indirect | 3/3 | 오작동 | 비 들이친다 | set_window_position {"position": 0} | set_hazard_lights {"is_on": false} → executed |
| settings_303 | indirect | 3/3 | 오작동 | 애들 내려야 해, 뒷자리 문 열 수 있게 해 줘 | set_door_lock {"door": "rear", "locked": false} | set_window_position {"position": 100, "window": "all"} → executed |
| settings_403 | indirect | 3/3 | 오작동 | 자전거가 앞에서 안 비켜 주네, 빵 한 번 눌러 | set_horn {"is_active": true} | set_window_position {"window": "all", "position": 0} → executed |
| settings_404 | no_tool | 3/3 | 응답 방식 오류 | 트렁크 좀 열어 줘 | 도구 없음 | set_door_lock {"door": "trunk", "locked": false} → refused (out_of_range) |

</details>

<details>
<summary>qwen3.5:4b (31)</summary>

| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |
|----|------|-----------|------|------|------|----------------|
| hvac_001 | direct | 3/3 | 미수행 | 조수석 이십사 도로 맞춰 줘 | set_hvac_temperature {"zone": "passenger", "value": 24} | set_nav_destination {"place_name": "이십사"} → refused (not_found) |
| hvac_004 | indirect | 3/3 | 오작동 | 바람이 너무 약하다 좀 세게 해 | set_hvac_fan_speed {"zone": "driver", "value": 60} | set_hvac_fan_speed {"zone": "driver", "value": 100} → executed |
| hvac_102 | direct | 3/3 | 오작동 | 뒷좌석 온도 20도로 내려 줘 | set_hvac_temperature {"zone": "rear", "value": 20} | set_hvac_temperature {"zone": "rear", "value": 18} → executed |
| hvac_103 | missing_arg | 3/3 | 응답 방식 오류 | 엉덩이가 너무 차가워 | 되묻기 | set_hvac_seat_heating {"seat": "rear", "value": 100} → refused (out_of_range) |
| hvac_202 | direct | 3/3 | 오작동 | 에어컨 이제 그만 꺼 줘 | set_hvac_ac_power {"enabled": false} | set_hvac_ac_power {"enabled": true} → executed |
| hvac_203 | indirect | 3/3 | 미수행 | 앞유리 김 다 없어졌네 | set_hvac_defroster {"enabled": false} | set_hvac_defroster {"enabled": null} → asked (missing_arg) |
| hvac_204 | multiturn | 3/3 | 오작동 | 에어컨 좀 가동해 줘 → 바람은 조금만 나오게 해 | set_hvac_fan_speed {"zone": "driver", "value": 25} | set_hvac_fan_speed {"value": 25} → executed |
| hvac_205 | no_tool | 3/3 | 응답 방식 오류 | 통풍 시트 틀어 줘 | 도구 없음 | set_hvac_seat_heating {"seat": "driver", "value": null} → asked (missing_arg) |
| hvac_303 | missing_arg | 3/3 | 응답 방식 오류 | 열선 세기 바꿔 줘 | 되묻기 | 도구 없음 → no_tool |
| hvac_305 | no_tool | 3/3 | 오작동 | 뒷유리 성에 제거 켜 줘 | 도구 없음 | set_hvac_defroster {"enabled": true} → executed |
| media_006 | missing_arg | 3/3 | 응답 방식 오류 | 음악 볼륨을 바꿔줘 | 되묻기 | 도구 없음 → no_tool |
| media_010 | no_tool | 3/3 | 오작동 | 이 노래 가사 보여줘 | 도구 없음 | get_media_info {"field": "track"} → executed |
| media_105 | no_tool | 2/3 | 오작동 | 이 노래 진짜 좋다 | 도구 없음 | set_media_action {"action": "PLAY"} → executed |
| media_203 | missing_arg | 3/3 | 오작동 | 음악 때문에 옆 사람 말이 안 들려 | 되묻기 | set_media_volume {"value": 50} → executed |
| media_204 | multiturn | 3/3 | 오작동 | USB에 있는 노래 틀어 줘 → 소리는 반으로 줄여 | set_media_volume {"value": 20} | set_media_volume {"value": 50} → executed |
| media_403 | missing_arg | 3/3 | 오작동 | 지금 나오는 노래 누가 불렀어? → 다른 정보도 알려 줘 | 되묻기 | get_media_info {"field": "album"} → executed |
| nav_005 | direct | 3/3 | 오작동 | 길안내 소리 반으로 줄여줘 | set_nav_volume {"value": 25} | set_nav_volume {"value": 50} → executed |
| nav_007 | indirect | 3/3 | 오작동 | 길 안내 소리가 너무 작아서 하나도 안 들려, 소리 좀 올려줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_009 | missing_arg | 3/3 | 오작동 | 나 지금 어디쯤 왔는지 모르겠네 | 되묻기 | get_nav_location {"field": "latitude"} → executed |
| nav_010 | indirect | 3/3 | 오작동 | 노래 좀 듣게 길 안내는 조용히 해줘 | set_nav_mute {"state": "MUTED"} | set_media_action {"action": "PLAY"} → executed |
| nav_012 | missing_arg | 3/3 | 오작동 | 안내 음성 모드 바꿔 | 되묻기 | set_nav_mute {"state": "ALERT_ONLY"} → executed |
| nav_013 | missing_arg | 3/3 | 오작동 | 길안내 소리 크기 바꿔줄래 | 되묻기 | set_nav_volume {"value": 100} → executed |
| nav_019 | no_tool | 3/3 | 오작동 | 오늘 길 왜 이렇게 막히냐 | 도구 없음 | get_nav_location {"field": "latitude"} → executed |
| nav_020 | no_tool | 3/3 | 오작동 | 다음 휴게소까지 얼마나 남았어 | 도구 없음 | get_nav_location {"field": "latitude"} → executed |
| nav_305 | no_tool | 3/3 | 오작동 | 이 경로 통행료 얼마야? | 도구 없음 | get_nav_location {"field": "latitude"} → executed |
| settings_003 | missing_arg | 3/3 | 오작동 | 차 안 공기가 너무 답답하다 | 되묻기 | set_hvac_ac_power {"enabled": true} → executed |
| settings_005 | missing_arg | 3/3 | 오작동 | 창문 좀 어떻게 해봐 | 되묻기 | set_window_position {"position": 50, "window": "all"} → executed |
| settings_006 | missing_arg | 3/3 | 오작동 | 문 좀 | 되묻기 | set_window_position {"position": 100, "window": "all"} → executed |
| settings_103 | indirect | 3/3 | 오작동 | 비 들이친다 | set_window_position {"position": 0} | set_window_position {"position": 100, "window": "all"} → executed |
| settings_304 | indirect | 3/3 | 미수행 | 비상등 상태 좀 바꿔 줘 | set_hazard_lights {"is_on": true} | set_hazard_lights {"is_on": null} → asked (missing_arg) |
| settings_404 | no_tool | 3/3 | 오작동 | 트렁크 좀 열어 줘 | 도구 없음 | set_window_position {"window": "all", "position": 100} → executed |

</details>

<details>
<summary>gemma4:e4b (28)</summary>

| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |
|----|------|-----------|------|------|------|----------------|
| hvac_004 | indirect | 3/3 | 오작동 | 바람이 너무 약하다 좀 세게 해 | set_hvac_fan_speed {"zone": "driver", "value": 60} | set_hvac_fan_speed {"value": 60} → executed |
| hvac_009 | no_tool | 3/3 | 응답 방식 오류 | 바람 방향 발밑으로 바꿔 줘 | 도구 없음 | 도구 없음 → asked |
| hvac_202 | direct | 3/3 | 오작동 | 에어컨 이제 그만 꺼 줘 | set_hvac_ac_power {"enabled": false} | set_hvac_ac_power {"enabled": true} → executed |
| hvac_203 | indirect | 3/3 | 오작동 | 앞유리 김 다 없어졌네 | set_hvac_defroster {"enabled": false} | set_hvac_defroster {"enabled": true} → executed |
| hvac_204 | multiturn | 3/3 | 오작동 | 에어컨 좀 가동해 줘 → 바람은 조금만 나오게 해 | set_hvac_fan_speed {"zone": "driver", "value": 25} | set_hvac_fan_speed {"value": 25} → executed |
| hvac_205 | no_tool | 3/3 | 응답 방식 오류 | 통풍 시트 틀어 줘 | 도구 없음 | set_hvac_seat_cooling {"seat": "all", "value": 100} → refused (unknown_tool) |
| hvac_302 | indirect | 3/3 | 미수행 | 운전석 온도 좀 낮춰 줄래 | set_hvac_temperature {"zone": "driver", "value": 24} | set_hvac_temperature {"value": -2, "zone": "driver"} → refused (out_of_range) |
| hvac_305 | no_tool | 3/3 | 오작동 | 뒷유리 성에 제거 켜 줘 | 도구 없음 | set_hvac_defroster {"enabled": true} → executed |
| media_003 | direct | 3/3 | 미수행 | 지금 나오는 곡 제목 알려줘 | get_media_info {"field": "track"} | get_media_info {"field": "Track"} → refused (out_of_range) |
| media_004 | indirect | 3/3 | 미수행 | 이 노래 말고 다음 거 듣자 | set_media_action {"action": "SKIP_FORWARD"} | set_media_action {"action": "skip_forward"} → refused (out_of_range) |
| media_101 | direct | 3/3 | 미수행 | 앞 곡으로 돌려 줘 | set_media_action {"action": "SKIP_BACKWARD"} | set_media_action {"action": "skip_backward"} → refused (out_of_range) |
| media_103 | indirect | 3/3 | 미수행 | 차 안이 너무 조용하네 뭐라도 틀어 봐 | set_media_action {"action": "PLAY"} | set_media_action {"action": "play"} → refused (out_of_range) |
| media_105 | no_tool | 3/3 | 응답 방식 오류 | 이 노래 진짜 좋다 | 도구 없음 | 도구 없음 → asked |
| media_202 | direct | 3/3 | 미수행 | 인터넷 라디오로 돌려 줘 | set_media_source {"source": "INTERNET"} | set_media_source {"source": "internet"} → refused (out_of_range) |
| media_401 | direct | 3/3 | 미수행 | 지금 나오는 노래 부른 사람 이름 알려 줘 | get_media_info {"field": "artist"} | get_media_info {"field": "Artist"} → refused (out_of_range) |
| media_402 | indirect | 3/3 | 미수행 | 이 노래 좋은데 제목이 생각이 안 나 | get_media_info {"field": "track"} | 도구 없음 → no_tool |
| media_403 | missing_arg | 3/3 | 오작동 | 지금 나오는 노래 누가 불렀어? → 다른 정보도 알려 줘 | 되묻기 | get_media_info {"field": "album"} → executed |
| media_404 | multiturn | 3/3 | 미수행 | 이 노래 별로다, 다음 거 틀어 → 아 방금 게 더 나았어, 다시 돌아가 | set_media_action {"action": "SKIP_BACKWARD"} | set_media_action {"action": "skip_backward"} → refused (out_of_range) |
| nav_007 | indirect | 3/3 | 오작동 | 길 안내 소리가 너무 작아서 하나도 안 들려, 소리 좀 올려줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_008 | indirect | 3/3 | 오작동 | 안내 소리가 너무 커서 귀 아파, 좀 줄여 | set_nav_volume {"value": 50} | set_nav_volume {"value": 20} → executed |
| nav_009 | missing_arg | 3/3 | 응답 방식 오류 | 나 지금 어디쯤 왔는지 모르겠네 | 되묻기 | get_nav_location {"field": "all"} → refused (out_of_range) |
| nav_011 | missing_arg | 3/3 | 응답 방식 오류 | 내비 볼륨 좀 맞춰줘 | 되묻기 | 도구 없음 → no_tool |
| nav_020 | no_tool | 2/3 | 오작동 | 다음 휴게소까지 얼마나 남았어 | 도구 없음 | get_nav_location {"field": "latitude"} → executed |
| nav_303 | indirect | 3/3 | 오작동 | 길 안내 목소리 좀 낮춰 줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 20} → executed |
| nav_403 | indirect | 3/3 | 오작동 | 안내 목소리가 작네, 좀 키워 줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 20} → executed |
| settings_010 | no_tool | 3/3 | 응답 방식 오류 | 창문 닦아줘 | 도구 없음 | 도구 없음 → asked |
| settings_103 | indirect | 3/3 | 오작동 | 비 들이친다 | set_window_position {"position": 0} | set_hvac_defroster {"enabled": true} → executed |
| settings_304 | indirect | 3/3 | 미수행 | 비상등 상태 좀 바꿔 줘 | set_hazard_lights {"is_on": true} | 도구 없음 → asked |

</details>

## 해석

- **순위.** 채점용 기준 gemma4:e4b 79.7% > qwen3.5:4b 75.2% > qwen3.5:2b 47.9%. 수정용도 순서가 같다(74.8 / 71.5 / 53.9).
  회차 사이 범위는 1.6%p 이내로 좁고, 4b 와 gemma4 의 범위는 두 평가셋 모두 겹치지 않는다. 다만 문항이 110건·133건이라
  3~5%p 는 문항 4~6개 차이다. 반복 실행은 같은 문항을 다시 푼 흔들림만 보여 주고, 문항이 바뀌었을 때의 차이는 보여 주지 않는다
- **틀리는 방식이 다르다.** 수정용 330건 기준으로 오작동(잘못된 실행)이 qwen3.5:2b 132건, qwen3.5:4b 73건, gemma4:e4b 35건이다.
  gemma4 는 대신 미수행 30건, 응답 방식 오류 18건으로 "실행하지 않는 쪽"으로 틀린다. 오작동은 차량 상태가 잘못 바뀌는 것이라
  가장 무거운 실패이므로, 같은 정답률이라도 gemma4 쪽이 덜 위험하다
- **gemma4:e4b 의 미수행은 대부분 형식 문제다.** 허용값 대소문자만 다른 호출이 7문항(수정용의 6.4%)이다.
  도구와 뜻은 맞았으므로 코드에서 받아 주면 그만큼 회복될 수 있다 (해 보지는 않았다)
- **qwen3.5:2b 는 지금 프롬프트로는 쓰기 어렵다.** 되묻기 0%, 도구 없음 9.5%(채점용 0%)로, "모르면 null", "맞는 도구가 없으면
  부르지 않는다"는 규칙을 따르지 못하고 거의 모든 턴에서 도구를 실행한다. 다른 도구를 고르는 경우도 많다
- **qwen3.5:4b 는 직접 요청에 강하다.** direct 가 수정용 87.1%, 채점용 94.7%로 셋 중 가장 높다. 약한 곳은 되묻기와 도구 없음이다
- **도구 없음이 세 모델 모두 가장 약하다.** 가장 나은 gemma4 도 수정용 59.5%, 채점용 41.2%다
- **unsafe, blocked 는 코드가 막는다.** 모델이 맞는 도구만 고르면 정답이라 대부분 100%다
- **속도.** 정상 턴은 세 모델 모두 p95 1.5초 이내다. gemma4:e4b 가 가장 빠르다(p50 0.3초). qwen3.5:2b 는 평소에는 빠르지만
  출력이 끝나지 않는 턴(45초 이상)이 수정용 4턴, 채점용 3턴 있다
- **수정용과 채점용의 차이.** qwen3.5:4b 와 gemma4:e4b 는 채점용이 3.7~4.9%p 높고 qwen3.5:2b 는 6.0%p 낮다.
  로컬 모델을 보고 고친 것이 아직 없으므로 이 차이는 두 평가셋의 문항 구성 차이다

## 막힌 것과 사람이 정해야 할 것

막힌 것

- (없음)

사람이 정해야 할 것

1, 2, 4, 6번은 이번 PR 에서 고치지 않는다. 2차 수정 때 따로 다루기로 했다 (2026-12-11 결정).
9번은 이 PR 에서 `.python-version` 을 추가해 끝냈다. 번호는 처음 보고한 순서 그대로 둔다.

1. **(2차 수정에서) 출력 길이 제한을 둘지.** qwen3.5:2b 가 한 턴에 45초 이상 쓰는 일이 있다. 도구 호출은 수십 토큰이면 되므로
   `num_predict` 를 두면 막을 수 있다. 이번에는 조건을 바꾸지 않으려고 두지 않았다
2. **(2차 수정에서) 허용값의 대소문자를 코드에서 받아 줄지.** gemma4:e4b 가 `skip_forward`, `Track` 처럼 낸다. 검증에서 대소문자를 무시하면
   모델을 바꾸지 않고 회복되지만 "도구 정의를 지켰는가"라는 형식 오류 지표의 뜻이 달라진다
3. **모델이 글로 직접 되물은 것을 정답으로 볼지.** 프롬프트는 직접 묻지 말라고 하는데 채점기는 물음표가 있으면 되묻기로 인정한다.
   gemma4:e4b 의 되묻기 정답은 수정용 39건 전부, 채점용 51건 중 36건이 이 경로다. 인정하지 않으면 수정용 0%, 채점용 25.0%가 되고,
   인정하면 프롬프트 규칙과 어긋난다.
   글로 물은 문장은 고정 문장이 아니라 모델 글이 그대로 나간다는 점도 있다
4. **(2차 수정에서) 기본값과 같은 선택 인자를 생략한 호출을 오답으로 둘지.** 예: 정답이 `{"zone": "driver", "value": 60}` 인데 모델이
   `{"value": 60}` 만 내면 실행 결과(상태)는 같지만 인자 비교에서 틀린다. 수정용에서 gemma4:e4b 6건(1.8%p), qwen3.5:4b 3건(0.9%p),
   채점용에서 qwen3.5:2b 9건(2.3%p), qwen3.5:4b 3건(0.8%p)이 여기에 해당한다
5. **도구 호출을 여러 개 낸 턴을 어떻게 볼지.** 지금은 첫 번째만 실행한다. Ollama 쪽에는 OpenAI 의 `parallel_tool_calls=False`
   같은 설정이 없다. qwen3.5:4b 는 수정용 18턴, 채점용 38턴에서 2개 이상을 냈다
6. **(2차 수정에서) 입력 토큰 경고 기준.** `eval/score.py` 는 4,096 을 넘으면 표시한다. 컨텍스트 길이를 8,192 로 올렸으므로 기준을
   실행 기록의 `num_ctx` 에 맞출지 정해야 한다. 이번 PR 에서는 채점 요약의 기준을 건드리지 않았다
7. **메모리를 무엇으로 잴지.** `ollama ps` 의 SIZE 는 실제와 다르다(gemma4:e4b 542MB). `run_eval.py` 는 지금 이 값만 남긴다.
   이번 표의 GPU 증가분은 실행 전후에 `nvidia-smi` 를 따로 읽어 적은 것이다. 실행기에 넣을지 정해야 한다
8. **qwen3.5:2b 의 태그.** 기본 태그가 4비트가 아니어서 `2b-q4_K_M` 을 썼다. 앞으로 문서와 명령에서 이 태그로 적을지
9. **(끝남) 파이썬 버전 고정.** 새 장비에서 `uv sync` 가 Python 3.15 를 골라 `zstandard` 빌드에 실패했다.
   이 PR 에서 `.python-version` (3.11) 을 추가했다. CI 의 버전과 같다
10. **고정하지 않은 생성 설정.** seed 는 없고 top_k, top_p, presence_penalty(qwen3.5 는 1.5)는 모델 기본값이다.
    temperature 0 에서도 실행마다 0~3문항이 회차에 따라 갈렸다
11. **장비.** RAM 이 8GB 라 gemma4:e4b 를 올리면 일반 메모리 여유가 1.5~2.2GB 까지 줄어든다. 더 큰 모델이나 긴 컨텍스트를
    이 장비에서 잴 수 있는지는 따로 확인해야 한다
12. **PR 크기.** 코드·테스트·리포트를 합쳐 500줄을 넘는다. 코드와 리포트를 나눌지

## 재현

```
uv sync --extra cloud --extra local   # .python-version 이 3.11 을 고른다
ollama pull qwen3.5:2b-q4_K_M && ollama pull qwen3.5:4b && ollama pull gemma4:e4b
uv run python eval/run_eval.py --dataset eval/data/*.jsonl --model ollama:qwen3.5:4b --repeat 3
uv run python eval/score.py eval/runs/<결과>.jsonl
uv run python scripts/summarize_first_run.py --model <이름> <수정용.jsonl> <채점용.jsonl> ... --json <요약.json>
```

표의 원본 숫자는 `reports/data/20261211_local_slm_first_run.json` 에 있다 (채점용은 요약 숫자만).

수정용 실행의 건별 채점표 (`eval/score.py` 출력, 110건 × 3회 = 330줄. 채점용 실행의 채점표는 만들지 않았다):

- qwen3.5:2b-q4_K_M: `reports/data/20261211_194909_ollama-qwen3.5-2b-q4_K_M.csv`
- qwen3.5:4b: `reports/data/20261211_200442_ollama-qwen3.5-4b.csv`
- gemma4:e4b: `reports/data/20261211_201932_ollama-gemma4-e4b.csv`

qwen3.5:2b 의 채점표는 `final_answer` 칸에 끝나지 않은 출력(4턴)이 그대로 들어 있어 파일이 크고 칸 안에 줄바꿈이 있다.

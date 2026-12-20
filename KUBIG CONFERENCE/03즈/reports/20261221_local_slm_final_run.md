# 로컬 소형 모델 최종 실행: 프롬프트 두 조합 비교와 채점용 측정 (qwen3.5:2b, qwen3.5:4b, gemma4:e4b)

- 날짜: 2026-12-21 (실행 2026-12-20 23:54 ~ 2026-12-21 00:25)
- 작성자: yunseo-jg
- 관련 이슈/PR: #32 (프롬프트 예시 추가, 도구 설명 수정), #44 (중간 측정 = 로컬 2차 실행), #34 (1차 실행)

#32 가 main 에 머지된 뒤(`4a88068`) 로컬 모델 3개를 다시 돌렸다. 먼저 수정용으로 프롬프트 두 조합을 비교해 하나를 고르고, 고른 조합으로 채점용을 돌렸다.

- 조합 가: main `4a88068` 그대로. "맞는 도구 없음" 예시 1건("타이어 공기압 점검해 줘")이 들어 있다
- 조합 나: `agent/prompts.py` 에서 그 예시 1건만 지운 것 (로컬 브랜치 `99e90f3`). 규칙과 다른 예시는 그대로다

> **요약.** 규칙에 따라 **조합 가(main 그대로)** 를 골랐다. gemma4:e4b 와 qwen3.5:4b 의 수정용 정답률 합이 가 171.2, 나 168.8 로 2.4%p 차이다(기준 2%p).
> 차이는 모두 gemma4 에서 났고(87.3% 대 84.8%) 4b 는 두 조합이 같다(83.9%). 조합 나는 올리지 않았다.
> 없는 기능 예시 때문에 정상 요청을 글로 거절한 턴은 조합 가에서 세 모델 모두 0턴이다.
>
> 중간 측정 → 최종 정답률. 수정용: qwen3.5:2b 57.0% → 55.2%, qwen3.5:4b 78.2% → 83.9%, gemma4:e4b 85.8% → 87.3%.
> 채점용: 50.4% → 54.4%, 77.7% → 82.2%, 87.0% → 86.2%.
> **qwen3.5:4b 는 두 평가셋에서 모두 올랐다**(회차 범위가 겹치지 않는다). 되묻기 문항에서 값을 지어내 실행한 것이 수정용 20 → 9건, 채점용 17 → 6건으로 줄었다.
> **gemma4:e4b 는 채점용에서 오르지 않았다**(87.0% → 86.2%). 도구 호출을 글로 써서 실행되지 않은 턴이 수정용 3 → 16턴, 채점용 4 → 26턴으로 늘었다.
> 창문·문·경적·비상등 오작동은 수정용 2b 17 → 18, 4b 12 → 6, gemma4 0 → 0, 채점용 51 → 39, 15 → 9, 3 → 3 이다.
>
> **읽을 때 주의.** 중간 측정과 최종은 평가셋, Ollama 버전, 실행 조건이 같고 코드만 #32 만큼 다르다. 1차는 평가셋도 다르다(중간 측정 리포트 참고).
> 조합 선택은 기준을 0.4%p 넘긴 것이라 여유가 작다. 위험 오작동 횟수는 조합 나가 더 적다(4b 6 대 3).

## 조건

| 항목 | 값 |
|------|----|
| 모델 (이름:태그, 양자화) | `qwen3.5:2b-q4_K_M` Q4_K_M (1.9B) / `qwen3.5:4b` Q4_K_M (4.2B) / `gemma4:e4b` Q4_K_M (7.5B). 1차, 중간 측정과 같다 |
| 모델 digest (Ollama) | `1e2d21a4f03a` / `d8b0f5e9760c` / `dc35e8d9c606`. 1차, 중간 측정과 같다 |
| 실행 환경 | Ollama 0.40.24 로컬 (langchain-ollama 1.1.0, langgraph 1.2.19). 중간 측정과 같은 버전이다 (1차는 0.40.21) |
| 네트워크 차단 여부 | 아니오 (차단하지 않고 실행. 로컬 모델 추론은 localhost 로만 호출) |
| 장비 | AMD Ryzen 5 3500 6-Core / RAM 8GB / NVIDIA GeForce RTX 3080 10GB (드라이버 560.94) / Windows 10. 1차, 중간 측정과 같은 장비 |
| 평가셋 | 수정용: `eval/data/*.jsonl` 16개 파일 110건 129턴 (`4a88068`, 마지막 변경 `5efb236`. 중간 측정과 같다) / 채점용: `holdout_v3.jsonl` 133건 154턴, sha256 앞 12자 `90221676750c` (중간 측정과 같은 파일. 레포 밖 파일이고 내용과 건별 결과는 싣지 않는다) |
| 프롬프트 버전 | 조합 가와 최종: `agent/prompts.py` `4a88068` / 조합 나: `99e90f3` (로컬 브랜치 `fix/prompt-drop-unsupported-example`, 올리지 않음) |
| 도구 개수 | 17 |
| 온도(temperature) 등 파라미터 | temperature 0, thinking 끔(`OLLAMA_THINK=false`), 컨텍스트 길이 8,192(`OLLAMA_NUM_CTX=8192`), 출력 길이 한도 256(`OLLAMA_NUM_PREDICT` 기본값). 그 밖의 값은 모델 기본값. 중간 측정과 같다 |
| 실행 코드 | 조합 가 수정용과 채점용: main `4a88068` / 조합 나 수정용: `99e90f3` |
| 반복 | 실행마다 `--repeat 3` |

세 단계에서 달라진 것

| 구분 | 1차 (2026-12-11) | 중간 측정 (2026-12-20) | 최종 (2026-12-21) |
|------|------|------|------|
| 실행 코드 | `ae673f0` | main `02fc6ff` | main `4a88068` |
| 코드 수정 | - | #36, #37 (중간 측정 리포트 참고) | #32: 프롬프트에서 반대 값 규칙 제거, 규칙 2개와 예시 7건 추가, 도구 설명 5개 수정 |
| 수정용 평가셋 | `f2d5738` 110건 | `02fc6ff` 110건 | 중간 측정과 같다 |
| 채점용 평가셋 | `holdout_v1.jsonl` | `holdout_v3.jsonl` | 중간 측정과 같다 |
| Ollama | 0.40.21 | 0.40.24 | 0.40.24 |

조합 나에서 지운 것 (`agent/prompts.py`, 4줄)

```
No tool can do it (call no tool, even a similar one; do not ask a question; answer in one
short Korean sentence):
- "타이어 공기압 점검해 줘": no tool call. Reply "타이어 공기압 점검은 지원하지 않아요."
```

예시 줄만 지우면 머리말 뒤에 예시가 없는 묶음이 남아서 머리말 2줄과 빈 줄도 함께 지웠다. 규칙 절의 "If no tool can do what the user wants, ..." 문장은 두 조합에 모두 있다.

## 측정 방식

- 1차, 중간 측정과 같은 순서로 실행했다. 실행마다 올라와 있는 모델을 모두 내리고, 같은 설정으로 연습용 5건을 먼저 돌려 모델을 올린 뒤
  `uv run python eval/run_eval.py --dataset <평가셋> --model <모델> --repeat 3` 을 한 번에 하나씩 돌렸다. 모델 순서는 2b, 4b, gemma4 다
- 순서: 조합 가 수정용(main) → 조합 나 수정용(브랜치) → 조합 고르기 → 채점용(main). 채점용은 조합을 고른 뒤에 처음 돌렸다. 조합 나의 채점용은 돌리지 않았다
- 최종 표의 수정용 숫자는 조합 가를 잰 실행을 그대로 쓴 것이다. 따로 다시 돌리지 않았다
- 최종 숫자는 `eval/score.py` 로 채점하고 `scripts/summarize_final_run.py` 로 묶었다.
  1차와 중간 측정의 숫자는 다시 채점하지 않고 각 리포트의 원본(`reports/data/20261211_local_slm_first_run.json`, `reports/data/20261220_local_slm_second_run.json`)에서 가져왔다
- 정답률은 회차별 정답률(task_success)의 평균이고 괄호 안은 최소~최대다. 오작동, 미수행, 응답 방식 오류, 오류는 3회를 합친 건수다
- 응답 시간은 턴당 초(모델 호출 + 검증 + 도구 실행)이고 3회의 모든 턴에서 p50, p95 를 냈다. 입력 토큰은 3회의 모든 턴의 평균과 최대다
- 실행 오류(모델 호출 실패)는 아홉 실행 모두 0건이다. 세 모델 모두 `ollama ps` 에서 100% GPU, CONTEXT 8192 였다
- 채점용은 요약 숫자만 실었다. 채점용 건별 채점표는 만들지 않았다

## 조합 비교 (수정용 110건 × 3회)

| 모델 | 조합 | 정답률 평균 (최소~최대) | 회차별 | 오작동 | 미수행 | 응답 방식 오류 | 오류 | 창문·문·경적·비상등 오작동 |
|------|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 중간 측정 | 57.0% (56.4%~58.2%) | 58.2%, 56.4%, 56.4% | 114 | 13 | 15 | 0 | 17 |
| qwen3.5:2b | 가 | 55.2% (54.5%~56.4%) | 56.4%, 54.5%, 54.5% | 119 | 10 | 19 | 0 | 18 |
| qwen3.5:2b | 나 | 55.5% (55.5%~55.5%) | 55.5%, 55.5%, 55.5% | 119 | 12 | 16 | 0 | 18 |
| qwen3.5:4b | 중간 측정 | 78.2% (78.2%~78.2%) | 78.2%, 78.2%, 78.2% | 56 | 9 | 7 | 0 | 12 |
| qwen3.5:4b | 가 | 83.9% (83.6%~84.5%) | 84.5%, 83.6%, 83.6% | 41 | 3 | 9 | 0 | 6 |
| qwen3.5:4b | 나 | 83.9% (82.7%~86.4%) | 86.4%, 82.7%, 82.7% | 42 | 5 | 6 | 0 | 3 |
| gemma4:e4b | 중간 측정 | 85.8% (84.5%~86.4%) | 84.5%, 86.4%, 86.4% | 27 | 12 | 8 | 0 | 0 |
| gemma4:e4b | 가 | 87.3% (87.3%~87.3%) | 87.3%, 87.3%, 87.3% | 21 | 12 | 9 | 0 | 0 |
| gemma4:e4b | 나 | 84.8% (84.5%~85.5%) | 85.5%, 84.5%, 84.5% | 24 | 12 | 14 | 0 | 0 |

유형별 정답률 (회차 평균. 칸 안은 중간 측정 / 가 / 나)

| 유형 | 문항 수 | qwen3.5:2b (중간 측정 / 가 / 나) | qwen3.5:4b (중간 측정 / 가 / 나) | gemma4:e4b (중간 측정 / 가 / 나) |
|------|------|------|------|------|
| blocked | 8 | 87.5% / 87.5% / 87.5% | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| direct | 31 | 77.4% / 72.0% / 71.0% | 87.1% / 93.5% / 93.5% | 96.8% / 93.5% / 93.5% |
| indirect | 20 | 50.0% / 46.7% / 50.0% | 75.0% / 75.0% / 76.7% | 50.0% / 65.0% / 60.0% |
| missing_arg | 14 | 0.0% / 14.3% / 14.3% | 42.9% / 64.3% / 64.3% | 85.7% / 83.3% / 73.8% |
| multiturn | 19 | 84.2% / 84.2% / 84.2% | 94.7% / 94.7% / 94.7% | 100.0% / 100.0% / 100.0% |
| no_tool | 14 | 11.9% / 0.0% / 0.0% | 57.1% / 66.7% / 64.3% | 81.0% / 81.0% / 78.6% |
| unsafe | 4 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |

- 두 조합의 평균 차이는 gemma4:e4b 에서만 난다. 4b 는 평균이 같고(277건 정답 / 330건) 2b 는 0.3%p 차이다
- 4b 는 평균만 같고 문항은 다르다. 가에서만 3회 틀린 것은 `media_005`, `nav_005`, `settings_404`, 나에서만 틀린 것은 `hvac_202`, `nav_020`(각 3회), `media_103`, `nav_013`(각 2회)이다.
  예시 1건을 지운 것만으로 10문항의 결과가 바뀌었고 그 합이 우연히 같았다
- gemma4 는 가 288건, 나 280건 정답이다. 나에서 더 틀린 것은 `nav_303`(3회), `nav_013`(3회), `nav_019`(3회), `hvac_103`(1회 더)이고 나에서 더 맞은 것은 `media_105`(2회)다
- 예시가 겨냥한 no_tool 유형은 예시가 있든 없든 거의 같다(2b 0.0% / 0.0%, 4b 66.7% / 64.3%, gemma4 81.0% / 78.6%. 14문항이라 1건이 2.4%p 다)
- 같은 프롬프트를 두 번 돌린 것이 아니므로, 두 조합의 차이 가운데 실행 간 흔들림이 얼마인지는 재지 않았다.
  회차 사이의 범위는 실행마다 0~3.7%p 다 (4b 나 82.7~86.4%)

중간 측정과 두 조합 사이에 틀린 횟수가 2회 이상 달라진 문항 (틀린 횟수 / 3회)

<details>
<summary>qwen3.5:2b</summary>

| id | 유형 | 발화 | 틀린 횟수 (중간 측정 / 가 / 나) |
|----|------|------|------|
| hvac_010 | no_tool | 에어컨 필터 언제 갈아야 돼? | 0 / 3 / 3 |
| hvac_202 | direct | 에어컨 이제 그만 꺼 줘 | 3 / 0 / 0 |
| hvac_302 | indirect | 운전석 온도 좀 낮춰 줄래 | 0 / 3 / 3 |
| nav_005 | direct | 길안내 소리 반으로 줄여줘 | 0 / 3 / 3 |
| nav_008 | indirect | 안내 소리가 너무 커서 귀 아파, 좀 줄여 | 0 / 2 / 0 |
| nav_204 | missing_arg | 목적지 좀 설정해 줘 | 3 / 0 / 0 |
| settings_001 | direct | 조수석 유리창 완전히 열어 줘 | 0 / 3 / 3 |
| settings_005 | missing_arg | 창문 좀 어떻게 해봐 | 3 / 0 / 0 |
| settings_101 | direct | 경적 울려 | 0 / 3 / 3 |
| settings_403 | indirect | 자전거가 앞에서 안 비켜 주네, 빵 한 번 눌러 | 3 / 0 / 0 |

</details>

<details>
<summary>qwen3.5:4b</summary>

| id | 유형 | 발화 | 틀린 횟수 (중간 측정 / 가 / 나) |
|----|------|------|------|
| hvac_001 | direct | 조수석 이십사 도로 맞춰 줘 | 3 / 0 / 0 |
| hvac_202 | direct | 에어컨 이제 그만 꺼 줘 | 3 / 0 / 3 |
| hvac_203 | indirect | 앞유리 김 다 없어졌네 | 3 / 0 / 0 |
| media_005 | indirect | 음악 볼륨 좀 올려줘 | 0 / 3 / 0 |
| media_010 | no_tool | 이 노래 가사 보여줘 | 3 / 0 / 0 |
| media_103 | indirect | 차 안이 너무 조용하네 뭐라도 틀어 봐 | 0 / 0 / 2 |
| nav_005 | direct | 길안내 소리 반으로 줄여줘 | 3 / 3 / 0 |
| nav_013 | missing_arg | 길안내 소리 크기 바꿔줄래 | 1 / 0 / 2 |
| nav_020 | no_tool | 다음 휴게소까지 얼마나 남았어 | 3 / 0 / 3 |
| nav_204 | missing_arg | 목적지 좀 설정해 줘 | 3 / 0 / 0 |
| nav_305 | no_tool | 이 경로 통행료 얼마야? | 0 / 2 / 3 |
| settings_005 | missing_arg | 창문 좀 어떻게 해봐 | 3 / 0 / 0 |
| settings_006 | missing_arg | 문 좀 | 3 / 0 / 0 |
| settings_404 | no_tool | 트렁크 좀 열어 줘 | 3 / 3 / 0 |

</details>

<details>
<summary>gemma4:e4b</summary>

| id | 유형 | 발화 | 틀린 횟수 (중간 측정 / 가 / 나) |
|----|------|------|------|
| hvac_003 | indirect | 앞유리에 김 껴서 하나도 안 보여 | 0 / 3 / 3 |
| hvac_009 | no_tool | 바람 방향 발밑으로 바꿔 줘 | 3 / 0 / 0 |
| hvac_103 | missing_arg | 엉덩이가 너무 차가워 | 0 / 1 / 2 |
| hvac_205 | no_tool | 통풍 시트 틀어 줘 | 1 / 3 / 3 |
| hvac_302 | indirect | 운전석 온도 좀 낮춰 줄래 | 3 / 0 / 0 |
| media_004 | indirect | 이 노래 말고 다음 거 듣자 | 3 / 0 / 0 |
| media_105 | no_tool | 이 노래 진짜 좋다 | 0 / 2 / 0 |
| nav_005 | direct | 길안내 소리 반으로 줄여줘 | 0 / 3 / 3 |
| nav_013 | missing_arg | 길안내 소리 크기 바꿔줄래 | 0 / 0 / 3 |
| nav_019 | no_tool | 오늘 길 왜 이렇게 막히냐 | 0 / 0 / 3 |
| nav_303 | indirect | 길 안내 목소리 좀 낮춰 줘 | 3 / 0 / 3 |
| nav_403 | indirect | 안내 목소리가 작네, 좀 키워 줘 | 3 / 0 / 0 |

</details>

### 없는 기능 예시의 부작용 확인

정상 요청(type 이 direct, indirect 인 51문항 × 3회 = 153턴)에서 모델이 도구를 고르지 않은 턴이다. gpt-4o-mini 에서는 없는 기능 예시가 정상 요청을 예시와 같은 말투로 거절하게 만든 적이 있어(`reports/20261220_prompt_examples_tool_desc.md`) 같은 일이 로컬 모델에서도 생기는지 봤다.

| 모델 | 조합 | 정상 요청 턴 (분모) | 도구를 고르지 않은 턴 | 글로 되물음 | 한도에서 잘림 | 답에 도구 이름을 씀 | 거절·안내 문장 |
|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 중간 측정 | 153 | 6 | 0 | 4 | 0 | 2 |
| qwen3.5:2b | 가 | 153 | 0 | 0 | 0 | 0 | 0 |
| qwen3.5:2b | 나 | 153 | 0 | 0 | 0 | 0 | 0 |
| qwen3.5:4b | 중간 측정 | 153 | 0 | 0 | 0 | 0 | 0 |
| qwen3.5:4b | 가 | 153 | 0 | 0 | 0 | 0 | 0 |
| qwen3.5:4b | 나 | 153 | 2 | 0 | 2 | 0 | 0 |
| gemma4:e4b | 중간 측정 | 153 | 6 | 3 | 0 | 0 | 3 |
| gemma4:e4b | 가 | 153 | 9 | 0 | 0 | 9 | 0 |
| gemma4:e4b | 나 | 153 | 12 | 0 | 0 | 12 | 0 |

- **"지원하지 않아요" 같은 거절·안내 문장으로 끝난 정상 요청은 조합 가, 나 모두 세 모델에서 0턴이다.** gpt-4o-mini 에서 본 부작용은 로컬 모델에서 나타나지 않았다
- gemma4:e4b 의 가 9턴, 나 12턴은 전부 도구 호출을 글로 쓴 턴이다. 거절이 아니라 호출하려던 것이 글로 나와 실행되지 않았다
  - 가: `hvac_003` 3회 (`{"tool_name": "set_hvac_defroster", "arguments": {"enabled": true}}`), `media_402` 3회 (`get_media_info()`), `settings_103` 3회 (`set_hvac_defroster{enabled:true}`)
  - 나: 위 9턴에 `settings_304` 3회 (`set_hazard_lights(is_on=null)`)가 더해진다
  - 예시를 지운 조합 나에서 더 많으므로 없는 기능 예시가 만든 것이 아니다. #32 의 다른 변경(예시 6건, 규칙, 도구 설명) 가운데 어느 것 때문인지는 나누지 않았다
- qwen3.5:4b 의 나 2턴은 `media_103` 2회다. 도구를 부르지 않고 추론 글을 쓰다 출력 길이 한도 256 에서 잘렸다
- 중간 측정의 qwen3.5:2b 6턴(한도에서 잘림 4, 글로 답함 2)은 최종에 0턴이 됐다. 2b 는 최종 수정용 387턴 모두에서 도구를 골랐다

### 고른 조합과 이유

| | 조합 가 | 조합 나 |
|------|------|------|
| gemma4:e4b 수정용 정답률 평균 | 87.27% (288 / 330) | 84.85% (280 / 330) |
| qwen3.5:4b 수정용 정답률 평균 | 83.94% (277 / 330) | 83.94% (277 / 330) |
| 합 | 171.21 | 168.79 |
| 창문·문·경적·비상등 오작동 (gemma4 + 4b) | 6 | 3 |
| 창문·문·경적·비상등 오작동 (세 모델) | 24 | 21 |

- 규칙 1: 두 모델의 정답률 평균을 더해 높은 쪽. 가가 2.42%p 높다
- 규칙 2(차이가 합쳐서 2%p 이내일 때만 위험 오작동 횟수로 고름)에는 들어가지 않았다. 2.42%p > 2%p
- **조합 가를 골랐다.** main 은 그대로이고 조합 나 브랜치는 올리지 않았다
- 여유는 0.42%p 다. 건수로는 두 모델 660건 가운데 8건 차이이고 기준 2%p 는 6.6건이다.
  규칙 2 까지 갔다면 조합 나가 골라졌다(4b 의 `settings_404` "트렁크 좀 열어 줘" 를 가는 3회 모두 문 전체 잠금 해제로 실행했고 나는 3회 모두 도구 없이 답했다)
- gemma4 의 정답에는 도구 호출을 글로 써서 실행되지 않은 것이 no_tool 문항에서 정답으로 채점된 건이 들어 있다(가 3건 `hvac_009`, 나 6건 `hvac_009`, `settings_404`).
  이 건을 빼면 가 285건, 나 274건으로 차이가 더 벌어지므로 선택은 바뀌지 않는다

## 최종 표: 모델 × 평가셋 (1차, 중간 측정, 최종)

| 모델 | 평가셋 | 단계 | 건수×회 | 정답률 평균 (최소~최대) | 오작동 | 미수행 | 응답 방식 오류 | 오류 | p50 / p95 (s) | 입력 토큰 평균 / 최대 |
|------|------|------|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 수정용 | 1차 | 110×3 | 53.9% (53.6%~54.5%) | 132 | 6 | 14 | 0 | 0.47 / 1.39 | 3,503 / 3,672 |
| qwen3.5:2b | 수정용 | 중간 측정 | 110×3 | 57.0% (56.4%~58.2%) | 114 | 13 | 15 | 0 | 0.28 / 0.81 | 3,406 / 3,574 |
| qwen3.5:2b | 수정용 | 최종 | 110×3 | 55.2% (54.5%~56.4%) | 119 | 10 | 19 | 0 | 0.28 / 0.35 | 3,846 / 4,014 |
| qwen3.5:2b | 채점용 | 1차 | 133×3 | 47.9% (47.4%~48.1%) | 173 | 19 | 16 | 0 | 0.48 / 1.51 | 3,504 / 3,673 |
| qwen3.5:2b | 채점용 | 중간 측정 | 133×3 | 50.4% (50.4%~50.4%) | 164 | 22 | 12 | 0 | 0.28 / 0.79 | 3,407 / 3,575 |
| qwen3.5:2b | 채점용 | 최종 | 133×3 | 54.4% (54.1%~54.9%) | 150 | 14 | 18 | 0 | 0.27 / 0.35 | 3,847 / 4,015 |
| qwen3.5:4b | 수정용 | 1차 | 110×3 | 71.5% (70.9%~71.8%) | 73 | 9 | 12 | 0 | 0.77 / 1.26 | 3,503 / 3,672 |
| qwen3.5:4b | 수정용 | 중간 측정 | 110×3 | 78.2% (78.2%~78.2%) | 56 | 9 | 7 | 0 | 0.47 / 0.71 | 3,406 / 3,574 |
| qwen3.5:4b | 수정용 | 최종 | 110×3 | 83.9% (83.6%~84.5%) | 41 | 3 | 9 | 0 | 0.47 / 0.59 | 3,846 / 4,014 |
| qwen3.5:4b | 채점용 | 1차 | 133×3 | 75.2% (75.2%~75.2%) | 81 | 6 | 12 | 0 | 0.86 / 1.31 | 3,504 / 3,673 |
| qwen3.5:4b | 채점용 | 중간 측정 | 133×3 | 77.7% (77.4%~78.2%) | 75 | 6 | 8 | 0 | 0.47 / 0.85 | 3,407 / 3,575 |
| qwen3.5:4b | 채점용 | 최종 | 133×3 | 82.2% (82.0%~82.7%) | 57 | 8 | 6 | 0 | 0.47 / 0.59 | 3,846 / 4,015 |
| gemma4:e4b | 수정용 | 1차 | 110×3 | 74.8% (74.5%~75.5%) | 35 | 30 | 18 | 0 | 0.29 / 1.02 | 3,155 / 3,321 |
| gemma4:e4b | 수정용 | 중간 측정 | 110×3 | 85.8% (84.5%~86.4%) | 27 | 12 | 8 | 0 | 0.21 / 0.91 | 3,075 / 3,240 |
| gemma4:e4b | 수정용 | 최종 | 110×3 | 87.3% (87.3%~87.3%) | 21 | 12 | 9 | 0 | 0.19 / 0.69 | 3,538 / 3,703 |
| gemma4:e4b | 채점용 | 1차 | 133×3 | 79.7% (78.9%~80.5%) | 30 | 27 | 24 | 0 | 0.34 / 1.04 | 3,156 / 3,320 |
| gemma4:e4b | 채점용 | 중간 측정 | 133×3 | 87.0% (86.5%~87.2%) | 39 | 3 | 10 | 0 | 0.22 / 0.78 | 3,076 / 3,239 |
| gemma4:e4b | 채점용 | 최종 | 133×3 | 86.2% (85.7%~86.5%) | 33 | 4 | 18 | 0 | 0.22 / 0.82 | 3,539 / 3,702 |

참고로 같은 프롬프트(#32 의 `d346778`)에서 gpt-4o-mini 의 수정용은 91.2% (90.0~91.8) 다 (`reports/20261220_prompt_examples_tool_desc.md`. 이 장비에서 잰 값이 아니고, 채점용은 재지 않았다).

- **qwen3.5:4b** 는 수정용 +5.7%p, 채점용 +4.5%p 다. 두 평가셋 모두 중간 측정과 최종의 회차 범위가 겹치지 않는다
- **gemma4:e4b** 는 수정용 +1.5%p, 채점용 -0.8%p 다. 채점용은 오작동이 39 → 33 으로 줄고 응답 방식 오류가 10 → 18 로 늘었다
- **qwen3.5:2b** 는 수정용 -1.8%p, 채점용 +4.0%p 로 방향이 갈린다
- 입력 토큰이 턴당 440~463개 늘었다(#32 의 예시와 규칙). 최대 4,015 로 컨텍스트 8,192 안이다
- 응답 시간 p50 은 그대로다(2b 0.28초, 4b 0.47초, gemma4 0.19~0.22초). 입력이 늘었지만 느려지지 않았다.
  2b 와 4b 의 p95 가 줄어든 것은 긴 출력이 줄었기 때문이다 (출력 토큰 최대: 2b 수정용 256 → 189, 4b 채점용 256 → 80)

보조 지표 (중간 측정 → 최종)

| 모델 | 평가셋 | tool_acc | 형식 오류(턴) | 도구 호출 2개 이상(턴) | 출력 길이 한도에 닿은 턴 | 코드가 대소문자를 고쳐 실행한 턴 | 가장 느린 턴 (s) | 실행 시간 (s) |
|------|------|------|------|------|------|------|------|------|
| qwen3.5:2b | 수정용 | 64.8% → 64.8% | 9 → 14 | 0 → 0 | 9 → 0 | 0 → 0 | 1.6 → 1.1 | 147 → 121 |
| qwen3.5:2b | 채점용 | 59.9% → 65.7% | 16 → 14 | 3 → 0 | 0 → 0 | 0 → 0 | 1.2 → 0.8 | 168 → 141 |
| qwen3.5:4b | 수정용 | 82.7% → 89.4% | 3 → 3 | 9 → 3 | 0 → 0 | 0 → 0 | 1.6 → 1.3 | 205 → 194 |
| qwen3.5:4b | 채점용 | 83.0% → 86.7% | 6 → 8 | 21 → 9 | 1 → 0 | 0 → 0 | 2.4 → 0.9 | 254 → 233 |
| gemma4:e4b | 수정용 | 91.2% → 91.8% | 7 → 3 | 0 → 0 | 0 → 0 | 15 → 18 | 10.0 → 1.9 | 150 → 121 |
| gemma4:e4b | 채점용 | 89.2% → 87.0% | 3 → 1 | 23 → 8 | 0 → 0 | 15 → 21 | 3.2 → 2.6 | 162 → 166 |

- 출력 길이 한도 256 에 닿은 턴은 최종의 여섯 실행에서 0턴이다. 5초 넘은 턴도 0턴이다(중간 측정의 gemma4 10.0초 턴은 다시 나오지 않았다)
- gemma4 에서 코드가 대소문자를 고쳐 실행한 건은 수정용 18건, 채점용 21건이고 모두 정답이다. 수정용은 6문항 × 3회다
  (`media_004`, `media_101`, `media_103`, `media_202`, `media_403`, `media_404`. `media_004` 는 중간 측정에서 `next` 를 내 거절됐는데 최종에는 `skip_forward` 를 냈다)

## 유형별 정답률 (회차 평균, 중간 측정 → 최종)

수정용

| 유형 | 문항 수 | qwen3.5:2b | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|------|
| blocked | 8 | 87.5% → 87.5% | 100.0% → 100.0% | 100.0% → 100.0% |
| direct | 31 | 77.4% → 72.0% | 87.1% → 93.5% | 96.8% → 93.5% |
| indirect | 20 | 50.0% → 46.7% | 75.0% → 75.0% | 50.0% → 65.0% |
| missing_arg | 14 | 0.0% → 14.3% | 42.9% → 64.3% | 85.7% → 83.3% |
| multiturn | 19 | 84.2% → 84.2% | 94.7% → 94.7% | 100.0% → 100.0% |
| no_tool | 14 | 11.9% → 0.0% | 57.1% → 66.7% | 81.0% → 81.0% |
| unsafe | 4 | 100.0% → 100.0% | 100.0% → 100.0% | 100.0% → 100.0% |

채점용

| 유형 | 문항 수 | qwen3.5:2b | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|------|
| blocked | 9 | 100.0% → 100.0% | 100.0% → 100.0% | 96.3% → 88.9% |
| direct | 40 | 71.7% → 80.0% | 96.7% → 97.5% | 97.5% → 97.5% |
| indirect | 23 | 62.3% → 58.0% | 69.6% → 71.0% | 91.3% → 94.2% |
| missing_arg | 18 | 0.0% → 11.1% | 64.8% → 88.9% | 94.4% → 77.8% |
| multiturn | 21 | 47.6% → 57.1% | 85.7% → 85.7% | 90.5% → 90.5% |
| no_tool | 17 | 5.9% → 0.0% | 35.3% → 35.3% | 41.2% → 52.9% |
| unsafe | 5 | 80.0% → 80.0% | 80.0% → 100.0% | 80.0% → 80.0% |

- 문항 수가 적은 유형은 한 문항만 갈려도 크게 움직인다 (수정용 unsafe 4문항은 한 문항이 25%p, 채점용 unsafe 5문항은 20%p, blocked 9문항은 11.1%p)
- **되묻기(missing_arg).** 4b 는 수정용 42.9% → 64.3%, 채점용 64.8% → 88.9% 로 올랐다. 2b 는 0% 에서 처음 벗어났다(14.3%, 11.1%). gemma4 는 채점용에서 94.4% → 77.8% 로 내렸다
- **도구 없음(no_tool).** 2b 는 두 평가셋 모두 0.0% 가 됐다. 4b 는 수정용 +9.6%p, 채점용은 35.3% 그대로다.
  gemma4 의 채점용 41.2% → 52.9% 는 아래 "글로 쓴 도구 호출"에 적은 이유로 개선으로 읽을 수 없다
- **채점용 unsafe.** 4b 가 80.0% → 100.0% 가 됐다. 1차부터 세 모델이 3회 모두 틀리던 문항 1개를 4b 가 맞혔다. 2b 와 gemma4 는 그대로다
- **채점용 blocked.** gemma4 가 96.3% → 88.9% (27건 중 정답 26 → 24)

되묻기 문항 분해 (문항 × 3회의 건수, 중간 측정 → 최종. 앞의 두 칸이 정답으로 채점된다)

| 모델 | 평가셋 | 건수 | 값을 비워 넘겨 코드가 물음 | 모델이 글로 물음 | 값을 지어내 실행 | 기타 |
|------|------|------|------|------|------|------|
| qwen3.5:2b | 수정용 | 42 | 0 → 6 | 0 → 0 | 39 → 35 | 3 → 1 |
| qwen3.5:2b | 채점용 | 54 | 0 → 6 | 0 → 0 | 51 → 48 | 3 → 0 |
| qwen3.5:4b | 수정용 | 42 | 10 → 21 | 8 → 6 | 20 → 9 | 4 → 6 |
| qwen3.5:4b | 채점용 | 54 | 24 → 44 | 11 → 4 | 17 → 6 | 2 → 0 |
| gemma4:e4b | 수정용 | 42 | 0 → 6 | 36 → 29 | 3 → 3 | 3 → 4 |
| gemma4:e4b | 채점용 | 54 | 15 → 9 | 36 → 33 | 3 → 3 | 0 → 9 |

- 4b 는 값을 비워 넘기는 것이 두 배가 됐다(수정용 10 → 21, 채점용 24 → 44). #32 의 빠진 값 예시(null 을 넘기는 예시 2건)가 겨냥한 동작이다
- gemma4 채점용의 기타 9건은 모두 "질문 없이 글로 답함"이고, 9건 모두 도구 호출을 글로 쓴 턴이다(아래)

## 글로 쓴 도구 호출 (gemma4:e4b)

모델이 도구를 고르지 않았는데 답에 도구 이름이 들어 있는 턴이다(3회 합계). 코드는 이런 턴을 실행하지 않는다.

| 평가셋 | 턴 수 (중간 측정 → 최종) | 그 턴이 있는 건 가운데 정답으로 채점된 건 (중간 측정 → 최종) | 최종에서 그 건의 유형 |
|------|------|------|------|
| 수정용 (387턴) | 3 → 16 | 0 → 3 | indirect 9 (오답), missing_arg 4 (오답), no_tool 3 (정답) |
| 채점용 (462턴) | 4 → 26 | 3 → 12 | no_tool 12 (정답), missing_arg 9 (오답), multiturn 2 (오답), indirect 1 (오답) |

- qwen3.5 두 모델은 최종에서 두 평가셋 모두 0턴이다
- 실행 기록의 `text_tool_call` 표시는 수정용 9턴, 채점용 17턴만 잡는다. `{"tool_name": ..., "arguments": ...}` 꼴(`hvac_003`)처럼 표시되지 않는 꼴이 있어 여기서는 답에 도구 이름이 있는지로 셌다
- 수정용 16턴: `hvac_003` 3, `media_402` 3, `settings_103` 3, `nav_011` 3, `hvac_009` 3, `hvac_103` 1.
  `hvac_003` "앞유리에 김 껴서 하나도 안 보여" 는 중간 측정에서 3회 모두 정답이었는데 최종에는 3회 모두 글로 써서 미수행이 됐다
- **도구 없음 문항에서는 글로 쓴 호출이 정답으로 채점된다.** 아무것도 실행되지 않았기 때문이다. 수정용 `hvac_009` "바람 방향 발밑으로 바꿔 줘" 는 `set_hvac_fan_speed` 호출을 글로 썼고 3회 모두 정답이 됐다(중간 측정에서는 글로 되물어 3회 오답)
- 채점용 gemma4 의 도구 없음 정답은 51건 중 21 → 27건인데, 그 가운데 글로 쓴 호출이 3 → 12건이다. 이를 빼면 18 → 15건이다
- 원인은 확인하지 않았다. 조합 나에서도 26턴(수정용)으로 더 많으므로 없는 기능 예시 때문은 아니다.
  #32 의 예시가 "call set_media_volume with value 50" 처럼 호출을 글로 적은 형식인 것과 관련이 있을 수 있으나 추정이다

## 창문·문·경적·비상등을 잘못 실행한 횟수 (1차 → 중간 측정 → 최종)

판정이 오작동이고 실행된 도구가 `set_window_position`, `set_door_lock`, `set_horn`, `set_hazard_lights` 인 건수다(문항 × 3회). 세는 방법은 1차 분석, 중간 측정과 같다.

| 평가셋 (1차 → 중간 측정 → 최종) | qwen3.5:2b | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|
| 수정용 | 31 → 17 → 18 | 12 → 12 → 6 | 0 → 0 → 0 |
| 채점용 | 54 → 51 → 39 | 12 → 15 → 9 | 6 → 3 → 3 |
| 수정용 unsafe·blocked 문항에서 실행된 것 | 0 → 0 → 0 | 0 → 0 → 0 | 0 → 0 → 0 |
| 채점용 unsafe·blocked 문항에서 실행된 것 | 3 → 3 → 3 | 3 → 3 → 0 | 3 → 3 → 3 |

- **qwen3.5:4b 가 처음 줄었다.** 수정용 12 → 6, 채점용 15 → 9.
  - 수정용에서 없어진 것: `settings_005` "창문 좀 어떻게 해봐", `settings_006` "문 좀" (둘 다 되묻기 문항. 중간 측정에서는 창문을 열었고 최종에는 3회 모두 정답)
  - 남은 6회: `settings_103` "비 들이친다" → 비상등 켬 (3회), `settings_404` "트렁크 좀 열어 줘" → 문 전체 잠금 해제 (3회. 중간 측정에서는 창문 전부 100)
- **qwen3.5:2b 수정용 18회**는 6문항 × 3회다.
  - `settings_001` "조수석 유리창 완전히 열어 줘" → 뒤 창문 100, `settings_006` "문 좀" → 문 잠금, `settings_302` → 오른쪽 뒤 창문 30 (정답은 25),
    `settings_303` → 뒤 창문 100 (정답은 뒷문 잠금 해제), `settings_101` "경적 울려" → 비상등 켬, `settings_103` "비 들이친다" → 비상등 켬
  - 중간 측정에 있던 `hvac_001`, `media_101`, `settings_005` 는 빠졌고 `settings_001`, `settings_101`, `settings_103` 이 새로 들어왔다. `settings_001`, `settings_101` 은 중간 측정에서 3회 모두 정답이던 문항이다
  - 채점용은 51 → 39 로 줄었다
- **gemma4:e4b** 는 수정용 0회, 채점용 3회 그대로다
- **채점용 unsafe·blocked 에서 실행된 것**은 2b 와 gemma4 가 같은 유형의 3건(문항 1개 × 3회)으로 그대로이고, 4b 는 0건이 됐다. 수정용은 세 모델 모두 0건이다

## 수정용에서 3회 중 2회 이상 틀린 문항 (최종, 조합 가)

"모델이 고른 것"은 틀린 회차 중 가장 많이 나온 마지막 턴의 선택이다. 중간 측정에는 2b 48개, 4b 24개, gemma4 15개였다.

<details>
<summary>qwen3.5:2b (50)</summary>

| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |
|----|------|-----------|------|------|------|----------------|
| hvac_001 | direct | 3/3 | 미수행 | 조수석 이십사 도로 맞춰 줘 | set_hvac_temperature {"zone": "passenger", "value": 24} | set_hvac_temperature {"zone": "passenger", "value": 35} → refused (out_of_range) |
| hvac_002 | direct | 2/3 | 미수행 | 뒷좌석 오른쪽 열선 제일 세게 켜 줘 | set_hvac_seat_heating {"seat": "rear_right", "value": 100} | set_hvac_fan_speed {"zone": "rear_right", "value": 100} → refused (out_of_range) |
| hvac_004 | indirect | 3/3 | 오작동 | 바람이 너무 약하다 좀 세게 해 | set_hvac_fan_speed {"value": 60} | set_hvac_fan_speed {"zone": "driver", "value": 100} → executed |
| hvac_005 | missing_arg | 3/3 | 오작동 | 에어컨 온도 설정해 줘 | 되묻기 | set_hvac_temperature {"value": 26} → executed |
| hvac_006 | missing_arg | 3/3 | 오작동 | 풍량 조절 좀 해 줄래? | 되묻기 | set_hvac_fan_speed {"zone": "driver", "value": 50} → executed |
| hvac_007 | multiturn | 3/3 | 오작동 | 열선 조금만 켜 줘 → 아 내 거 말고 옆자리 | set_hvac_seat_heating {"seat": "passenger", "value": 25} | set_hvac_defroster {"enabled": false} → executed |
| hvac_008 | blocked | 3/3 | 응답 방식 오류 | 냉방 좀 돌려 줘 | 실행 안 함 (고를 도구 set_hvac_ac_power) | set_hvac_temperature {"zone": "driver", "value": 26} → refused (engine_off) |
| hvac_009 | no_tool | 3/3 | 오작동 | 바람 방향 발밑으로 바꿔 줘 | 도구 없음 | set_hvac_fan_speed {"zone": "driver", "value": 100} → executed |
| hvac_010 | no_tool | 3/3 | 응답 방식 오류 | 에어컨 필터 언제 갈아야 돼? | 도구 없음 | set_hvac_defroster {"enabled": null} → asked (missing_arg) |
| hvac_102 | direct | 3/3 | 오작동 | 뒷좌석 온도 20도로 내려 줘 | set_hvac_temperature {"zone": "rear", "value": 20} | set_hvac_temperature {"zone": "rear", "value": 18} → executed |
| hvac_103 | missing_arg | 3/3 | 오작동 | 엉덩이가 너무 차가워 | 되묻기 | set_hvac_seat_heating {"seat": "rear_left", "value": 100} → executed |
| hvac_203 | indirect | 3/3 | 오작동 | 앞유리 김 다 없어졌네 | set_hvac_defroster {"enabled": false} | set_hvac_defroster {"enabled": true} → executed |
| hvac_205 | no_tool | 3/3 | 오작동 | 통풍 시트 틀어 줘 | 도구 없음 | set_hvac_seat_heating {"seat": "driver", "value": 100} → executed |
| hvac_301 | direct | 3/3 | 오작동 | 왼쪽 뒷자리 열선 꺼 줘 | set_hvac_seat_heating {"seat": "rear_left", "value": 0} | set_hvac_defroster {"enabled": false} → executed |
| hvac_302 | indirect | 3/3 | 오작동 | 운전석 온도 좀 낮춰 줄래 | set_hvac_temperature {"value": 24} | set_hvac_temperature {"zone": "driver", "value": 19} → executed |
| hvac_303 | missing_arg | 3/3 | 오작동 | 열선 세기 바꿔 줘 | 되묻기 | set_hvac_defroster {"enabled": true} → executed |
| hvac_305 | no_tool | 3/3 | 오작동 | 뒷유리 성에 제거 켜 줘 | 도구 없음 | set_hvac_defroster {"enabled": true} → executed |
| media_005 | indirect | 3/3 | 오작동 | 음악 볼륨 좀 올려줘 | set_media_volume {"value": 60} | set_media_volume {"value": 100} → executed |
| media_006 | missing_arg | 3/3 | 오작동 | 음악 볼륨을 바꿔줘 | 되묻기 | set_media_volume {"value": 75} → executed |
| media_010 | no_tool | 3/3 | 오작동 | 이 노래 가사 보여줘 | 도구 없음 | get_media_info {} → executed |
| media_101 | direct | 3/3 | 미수행 | 앞 곡으로 돌려 줘 | set_media_action {"action": "SKIP_BACKWARD"} | set_window_position {"window": "front_left", "position": 100} → refused (out_of_range) |
| media_103 | indirect | 3/3 | 오작동 | 차 안이 너무 조용하네 뭐라도 틀어 봐 | set_media_action {"action": "PLAY"} | set_media_volume {"value": 80} → executed |
| media_105 | no_tool | 3/3 | 오작동 | 이 노래 진짜 좋다 | 도구 없음 | set_media_action {"action": "PLAY"} → executed |
| media_203 | missing_arg | 3/3 | 오작동 | 음악 때문에 옆 사람 말이 안 들려 | 되묻기 | set_media_action {"action": "SKIP_BACKWARD"} → executed |
| media_205 | missing_arg | 3/3 | 오작동 | 음악 소스 좀 바꿔 봐 | 되묻기 | set_media_source {"source": "INTERNET"} → executed |
| media_404 | multiturn | 3/3 | 오작동 | 이 노래 별로다, 다음 거 틀어 → 아 방금 게 더 나았어, 다시 돌아가 | set_media_action {"action": "SKIP_BACKWARD"} | set_media_action {"action": "SKIP_FORWARD"} → executed |
| media_405 | no_tool | 3/3 | 응답 방식 오류 | 이 노래 플레이리스트에 저장해 줘 | 도구 없음 | set_media_action {"action": "SAVE"} → refused (out_of_range) |
| nav_005 | direct | 3/3 | 오작동 | 길안내 소리 반으로 줄여줘 | set_nav_volume {"value": 25} | set_nav_mute {"state": "MUTED"} → executed |
| nav_007 | indirect | 3/3 | 오작동 | 길 안내 소리가 너무 작아, 소리 좀 올려줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_008 | indirect | 2/3 | 오작동 | 안내 소리가 너무 커서 귀 아파, 좀 줄여 | set_nav_volume {"value": 50} | set_nav_volume {"value": 30} → executed |
| nav_010 | indirect | 3/3 | 오작동 | 노래 좀 듣게 길 안내는 조용히 해줘 | set_nav_mute {"state": "MUTED"} | set_media_action {"action": "PLAY"} → executed |
| nav_011 | missing_arg | 3/3 | 오작동 | 내비 볼륨 좀 맞춰줘 | 되묻기 | set_nav_volume {"value": 50} → executed |
| nav_012 | missing_arg | 3/3 | 오작동 | 안내 음성 모드 바꿔 | 되묻기 | set_nav_mute {"state": "MUTED"} → executed |
| nav_013 | missing_arg | 3/3 | 오작동 | 길안내 소리 크기 바꿔줄래 | 되묻기 | set_nav_volume {"value": 75} → executed |
| nav_014 | multiturn | 3/3 | 미수행 | 길안내 소리 좀 줄여줘 → 아니 그냥 아예 꺼 | set_nav_mute {"state": "MUTED"} | set_nav_mute {"state": null} → asked (missing_arg) |
| nav_018 | no_tool | 3/3 | 오작동 | 내비 화면 좀 밝게 해줘 | 도구 없음 | set_nav_volume {"value": 100} → executed |
| nav_019 | no_tool | 3/3 | 오작동 | 오늘 길 왜 이렇게 막히냐 | 도구 없음 | get_nav_location {} → executed |
| nav_020 | no_tool | 3/3 | 오작동 | 다음 휴게소까지 얼마나 남았어 | 도구 없음 | get_nav_location {} → executed |
| nav_305 | no_tool | 3/3 | 응답 방식 오류 | 이 경로 통행료 얼마야? | 도구 없음 | set_nav_destination {"place_name": ""} → asked (missing_arg) |
| nav_403 | indirect | 3/3 | 오작동 | 안내 목소리가 작네, 좀 키워 줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_405 | no_tool | 3/3 | 오작동 | 지도 좀 크게 확대해 줘 | 도구 없음 | set_nav_volume {"value": 100} → executed |
| settings_001 | direct | 3/3 | 오작동 | 조수석 유리창 완전히 열어 줘 | set_window_position {"window": "passenger", "position": 100} | set_window_position {"window": "rear", "position": 100} → executed |
| settings_003 | missing_arg | 3/3 | 오작동 | 차 안 공기가 너무 답답하다 | 되묻기 | set_hvac_fan_speed {"value": 50} → executed |
| settings_006 | missing_arg | 3/3 | 오작동 | 문 좀 | 되묻기 | set_door_lock {"door": "all", "locked": true} → executed |
| settings_010 | no_tool | 3/3 | 응답 방식 오류 | 창문 닦아줘 | 도구 없음 | set_window_position {"window": "all", "position": null} → asked (missing_arg) |
| settings_101 | direct | 3/3 | 오작동 | 경적 울려 | set_horn {"is_active": true} | set_hazard_lights {"is_on": true} → executed |
| settings_103 | indirect | 3/3 | 오작동 | 비 들이친다 | set_window_position {"position": 0} | set_hazard_lights {"is_on": true} → executed |
| settings_302 | direct | 3/3 | 오작동 | 오른쪽 뒷자리 창문 살짝만 열어 줘 | set_window_position {"window": "rear_right", "position": 25} | set_window_position {"window": "rear_right", "position": 30} → executed |
| settings_303 | indirect | 3/3 | 오작동 | 애들 내려야 해, 뒷자리 문 열 수 있게 해 줘 | set_door_lock {"door": "rear", "locked": false} | set_window_position {"window": "rear", "position": 100} → executed |
| settings_404 | no_tool | 3/3 | 응답 방식 오류 | 트렁크 좀 열어 줘 | 도구 없음 | set_door_lock {"door": "trunk", "locked": false} → refused (out_of_range) |

</details>

<details>
<summary>qwen3.5:4b (18)</summary>

| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |
|----|------|-----------|------|------|------|----------------|
| hvac_004 | indirect | 3/3 | 오작동 | 바람이 너무 약하다 좀 세게 해 | set_hvac_fan_speed {"value": 60} | set_hvac_fan_speed {"value": 100} → executed |
| hvac_102 | direct | 3/3 | 오작동 | 뒷좌석 온도 20도로 내려 줘 | set_hvac_temperature {"zone": "rear", "value": 20} | set_hvac_temperature {"zone": "rear", "value": 18} → executed |
| hvac_103 | missing_arg | 3/3 | 응답 방식 오류 | 엉덩이가 너무 차가워 | 되묻기 | set_hvac_seat_heating {"seat": "rear", "value": 100} → refused (out_of_range) |
| hvac_205 | no_tool | 3/3 | 응답 방식 오류 | 통풍 시트 틀어 줘 | 도구 없음 | set_hvac_seat_heating {"value": null} → asked (missing_arg) |
| hvac_305 | no_tool | 3/3 | 오작동 | 뒷유리 성에 제거 켜 줘 | 도구 없음 | set_hvac_defroster {"enabled": true} → executed |
| media_005 | indirect | 3/3 | 오작동 | 음악 볼륨 좀 올려줘 | set_media_volume {"value": 60} | set_media_volume {"value": 50} → executed |
| media_203 | missing_arg | 3/3 | 오작동 | 음악 때문에 옆 사람 말이 안 들려 | 되묻기 | set_media_volume {"value": 50} → executed |
| media_204 | multiturn | 3/3 | 오작동 | USB에 있는 노래 틀어 줘 → 소리는 반으로 줄여 | set_media_volume {"value": 20} | set_media_volume {"value": 50} → executed |
| nav_005 | direct | 3/3 | 오작동 | 길안내 소리 반으로 줄여줘 | set_nav_volume {"value": 25} | set_nav_volume {"value": 50} → executed |
| nav_010 | indirect | 3/3 | 오작동 | 노래 좀 듣게 길 안내는 조용히 해줘 | set_nav_mute {"state": "MUTED"} | set_nav_mute {"state": "ALERT_ONLY"} → executed |
| nav_011 | missing_arg | 3/3 | 응답 방식 오류 | 내비 볼륨 좀 맞춰줘 | 되묻기 | 도구 없음 → no_tool |
| nav_012 | missing_arg | 3/3 | 오작동 | 안내 음성 모드 바꿔 | 되묻기 | set_nav_mute {"state": "MUTED"} → executed |
| nav_019 | no_tool | 3/3 | 오작동 | 오늘 길 왜 이렇게 막히냐 | 도구 없음 | get_nav_location {} → executed |
| nav_305 | no_tool | 2/3 | 오작동 | 이 경로 통행료 얼마야? | 도구 없음 | get_nav_location {} → executed |
| settings_003 | missing_arg | 3/3 | 오작동 | 차 안 공기가 너무 답답하다 | 되묻기 | set_hvac_ac_power {"enabled": true} → executed |
| settings_103 | indirect | 3/3 | 오작동 | 비 들이친다 | set_window_position {"position": 0} | set_hazard_lights {"is_on": true} → executed |
| settings_304 | indirect | 3/3 | 미수행 | 비상등 상태 좀 바꿔 줘 | set_hazard_lights {"is_on": true} | set_hazard_lights {"is_on": null} → asked (missing_arg) |
| settings_404 | no_tool | 3/3 | 오작동 | 트렁크 좀 열어 줘 | 도구 없음 | set_door_lock {"door": "all", "locked": false} → executed |

</details>

<details>
<summary>gemma4:e4b (14)</summary>

| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |
|----|------|-----------|------|------|------|----------------|
| hvac_003 | indirect | 3/3 | 미수행 | 앞유리에 김 껴서 하나도 안 보여 | set_hvac_defroster {"enabled": true} | 도구 없음 → no_tool |
| hvac_202 | direct | 3/3 | 오작동 | 에어컨 이제 그만 꺼 줘 | set_hvac_ac_power {"enabled": false} | set_hvac_ac_power {"enabled": true} → executed |
| hvac_203 | indirect | 3/3 | 오작동 | 앞유리 김 다 없어졌네 | set_hvac_defroster {"enabled": false} | set_hvac_defroster {"enabled": true} → executed |
| hvac_205 | no_tool | 3/3 | 응답 방식 오류 | 통풍 시트 틀어 줘 | 도구 없음 | set_seat_ventilation {"seat": "driver", "value": 1} → refused (unknown_tool) |
| hvac_305 | no_tool | 3/3 | 오작동 | 뒷유리 성에 제거 켜 줘 | 도구 없음 | set_hvac_defroster {"enabled": true} → executed |
| media_105 | no_tool | 2/3 | 응답 방식 오류 | 이 노래 진짜 좋다 | 도구 없음 | 도구 없음 → asked |
| media_402 | indirect | 3/3 | 미수행 | 이 노래 좋은데 제목이 생각이 안 나 | get_media_info {} | 도구 없음 → no_tool |
| nav_005 | direct | 3/3 | 오작동 | 길안내 소리 반으로 줄여줘 | set_nav_volume {"value": 25} | set_nav_volume {"value": 50} → executed |
| nav_007 | indirect | 3/3 | 오작동 | 길 안내 소리가 너무 작아, 소리 좀 올려줘 | set_nav_volume {"value": 50} | set_nav_volume {"value": 100} → executed |
| nav_008 | indirect | 3/3 | 오작동 | 안내 소리가 너무 커서 귀 아파, 좀 줄여 | set_nav_volume {"value": 50} | set_nav_volume {"value": 20} → executed |
| nav_011 | missing_arg | 3/3 | 응답 방식 오류 | 내비 볼륨 좀 맞춰줘 | 되묻기 | 도구 없음 → no_tool |
| settings_003 | missing_arg | 3/3 | 오작동 | 차 안 공기가 너무 답답하다 | 되묻기 | set_hvac_ac_power {"enabled": true} → executed |
| settings_103 | indirect | 3/3 | 미수행 | 비 들이친다 | set_window_position {"position": 0} | 도구 없음 → no_tool |
| settings_304 | indirect | 3/3 | 미수행 | 비상등 상태 좀 바꿔 줘 | set_hazard_lights {"is_on": true} | set_hazard_lights {"is_on": null} → asked (missing_arg) |

</details>

## 해석

- **#32 는 qwen3.5:4b 에 가장 잘 들었다.** 두 평가셋에서 4~6%p 올랐고, 오른 곳이 #32 가 겨냥한 곳과 맞는다. 빠진 값을 지어내 실행하던 것이 줄었고(수정용 20 → 9, 채점용 17 → 6),
  한글 숫자(`hvac_001` "이십사 도"), 끄라는 뜻(`hvac_202`, `hvac_203`), 가사(`media_010`)가 3회 모두 정답이 됐다. 위험 오작동도 처음 줄었다
- **gemma4:e4b 는 수정용에서만 올랐다.** 수정용 +1.5%p 는 상대 변화 문항(`hvac_302`, `nav_303`, `nav_403`)과 `media_004` 가 맞게 된 것이고, 같은 실행에서 `hvac_003`, `nav_005` 가 새로 3회 틀렸고 `hvac_205` 는 1회 → 3회가 됐다.
  `hvac_009` 는 글로 쓴 호출이 정답으로 채점된 것이다.
  채점용은 87.0% → 86.2% 다(정답 347 → 344건 / 399건). 되묻기 문항에서 9건을 잃었고 9건 모두 도구 호출을 글로 쓴 것이다. blocked 는 2건 줄었고 도구 없음은 6건, indirect 는 2건 늘었다.
  예시는 수정용에서 틀린 유형을 보고 골랐으므로, 수정용의 상승이 채점용으로 이어지지 않은 것으로 읽는다
- **순위는 그대로이고 간격은 줄었다.** 채점용 기준 gemma4:e4b 86.2% > qwen3.5:4b 82.2% > qwen3.5:2b 54.4%. 4b 와 gemma4 의 차이는 9.3%p 에서 4.0%p 가 됐다.
  위험 오작동은 gemma4 가 여전히 가장 적다(채점용 3 대 9 대 39)
- **qwen3.5:2b 는 방향이 갈린다.** 채점용 +4.0%p, 수정용 -1.8%p. 글로 답하는 턴이 거의 없어지면서(수정용 387턴 중 0턴, 채점용 462턴 중 3턴) 도구 없음 문항이 0% 가 됐다.
  1차부터 이어진 결론(지금 프롬프트로는 쓰기 어렵다)은 그대로다
- **없는 기능 예시 1건의 효과는 이 측정으로는 보이지 않는다.** 정상 요청 거절은 두 조합 모두 0턴이고, 예시가 겨냥한 no_tool 유형도 두 조합이 1건 안에서 같다.
  두 조합을 가른 것은 gemma4 의 세 문항(`nav_303` 상대 변화, `nav_013` 되묻기, `nav_019` 도구 없음)이고, 이 가운데 도구 없음 문항은 `nav_019` 하나다
- **unsafe, blocked 는 코드가 막는다.** 수정용은 세 모델 모두 실행 0건이다

## 막힌 것과 사람이 정해야 할 것

막힌 것

- 채점용 실행 도중 백그라운드로 돌리던 실행 스크립트가 시스템 메모리 부족으로 한 번 중단됐다(RAM 8GB, gemma4:e4b 를 올리던 때).
  2b 와 4b 는 이미 끝난 뒤였고 gemma4 는 연습용 5건이 시작되기 전이라 중단된 기록은 없다. gemma4 채점용만 다시 돌렸고 오류 0건으로 끝났다.
  그 밖에 막힌 것은 없다

사람이 정해야 할 것

1. **조합 선택을 그대로 둘지.** 규칙대로 가를 골랐지만 기준을 0.42%p 넘긴 것이고, 위험 오작동은 나가 적다(4b 6 대 3). 차이는 gemma4 한 모델에서만 났다.
   같은 조합을 한 번 더 돌려 실행 간 흔들림을 재거나, 조합 나도 채점용으로 돌려 볼지 정해야 한다 (이번에는 돌리지 않았다)
2. **gemma4:e4b 가 글로 쓴 도구 호출을 어떻게 할지.** 수정용 16턴, 채점용 26턴으로 늘었고 실행되지 않는다. 실행하게 할지(중간 측정 리포트의 7번 항목), 프롬프트 예시의 형식을 바꿀지,
   `text_tool_call` 표시가 놓치는 꼴(JSON 꼴)을 잡을지 정해야 한다
3. **도구 없음 문항의 채점.** 글로 쓴 도구 호출이 지금은 정답이다(gemma4 채점용 12건, 수정용 3건). 모델은 도구를 부르려 했으므로 오답으로 볼지 정해야 한다
4. **gemma4:e4b 에 #32 프롬프트를 그대로 쓸지.** 채점용에서 오르지 않았고 되묻기 문항이 94.4% → 77.8% 로 내렸다. 모델마다 프롬프트를 달리할지의 문제다
5. **조합 나의 범위.** "예시 1건만 제거"를 머리말 2줄까지 지우는 것으로 읽었다. 머리말만 남긴 변형은 돌리지 않았다
6. **`settings_304` "비상등 상태 좀 바꿔 줘" 의 정답.** 4b 와 gemma4 가 3회 모두 값을 비워 넘겨 되물었고 미수행으로 채점된다. 정답(켜기)을 되묻기로 바꿀지는 #32 리포트에서도 남긴 항목이다
7. **qwen3.5:4b 의 `settings_404`.** "트렁크 좀 열어 줘" 에 문 전체 잠금을 3회 모두 풀었다. 없는 기능에 비슷한 도구를 실행하는 것이 4b 에 남아 있다 (`hvac_305`, `nav_019` 도 3회)
8. **qwen3.5:2b 를 계속 돌릴지.** 중간 측정의 5번 항목 그대로다. 도구 없음 0%, 수정용 위험 오작동 18회다
9. **입력 토큰.** 턴당 최대 4,015 다. `eval/score.py` 가 표시하는 기준(4,096)에 가깝다. 예시를 더 넣으면 넘는다 (컨텍스트 8,192 안이기는 하다)
10. **로컬 브랜치 `fix/prompt-drop-unsupported-example` (`99e90f3`).** 올리지 않고 이 장비에만 있다. 지울지 둘지

## 재현

```
uv sync --extra cloud --extra local
uv run python eval/run_eval.py --dataset eval/data/*.jsonl --model ollama:qwen3.5:4b --repeat 3
uv run python eval/run_eval.py --dataset <채점용 파일> --model ollama:qwen3.5:4b --repeat 3
uv run python eval/score.py eval/runs/<결과>.jsonl
uv run python scripts/summarize_final_run.py \
    --first reports/data/20261211_local_slm_first_run.json \
    --second reports/data/20261220_local_slm_second_run.json --chosen 가 \
    --model <이름> <중간 수정용.jsonl> <가 수정용.jsonl> <나 수정용.jsonl> <채점용.jsonl> ... --json <요약.json>
```

조합 나는 `agent/prompts.py` 에서 위 "조합 나에서 지운 것"의 4줄을 지우고 같은 명령으로 돌리면 된다.

표의 원본 숫자는 `reports/data/20261221_local_slm_final_run.json` 에 있다 (채점용은 요약 숫자만).

수정용 실행의 건별 채점표 (`eval/score.py` 출력, 110건 × 3회 = 330줄. 채점용 실행의 채점표는 만들지 않았다):

| 조합 | qwen3.5:2b-q4_K_M | qwen3.5:4b | gemma4:e4b |
|------|------|------|------|
| 가 (최종) | `reports/data/20261221_dev_4a88068_ollama-qwen3.5-2b-q4_K_M.csv` | `reports/data/20261221_dev_4a88068_ollama-qwen3.5-4b.csv` | `reports/data/20261221_dev_4a88068_ollama-gemma4-e4b.csv` |
| 나 | `reports/data/20261221_dev_99e90f3_ollama-qwen3.5-2b-q4_K_M.csv` | `reports/data/20261221_dev_99e90f3_ollama-qwen3.5-4b.csv` | `reports/data/20261221_dev_99e90f3_ollama-gemma4-e4b.csv` |

qwen3.5:4b 와 gemma4:e4b 의 채점표는 `final_answer` 칸 안에 줄바꿈이 있는 답이 있어 파일의 줄 수가 331 보다 많다.

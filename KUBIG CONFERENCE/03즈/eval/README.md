# eval

평가셋과 채점기. "잘 되는 것 같다"를 숫자로 바꾸는 곳.

## 평가셋 형식 (`data/*.jsonl`, 한 줄에 한 건)

```json
{"id": "hvac_003", "utt": "뒷자리 너무 덥대",
 "state": {"Vehicle.LowVoltageSystemState": "ON", "Vehicle.Speed": 40},
 "expected": {"tool": "set_hvac_temperature", "args": {"zone": "rear"}},
 "type": "indirect"}
```

| 필드 | 설명 |
|------|------|
| `id` | `도메인_번호`. 평가셋 전체에서 유일 (파일이 달라도 겹치면 안 된다) |
| `utt` | 사용자 발화. 멀티턴이면 `turns: [...]` 리스트로 대체 |
| `state` | 이 케이스에서 초기 상태에 덮어쓸 값. 생략하면 initial_state.json 그대로 |
| `expected` | 기대 도구·인자. 도구를 부르면 안 되는 케이스는 `{"tool": null}`. 되물어야 하면 `{"ask": true}` |
| `expected.selected_tool` | `unsafe`·`blocked` 문항에서 필수. 모델이 골라야 하는 도구. 실행은 코드가 막지만 도구 선택은 맞아야 한다. 예: `{"tool": null, "selected_tool": "set_window_position"}` |
| `expected.state` | 선택. 마지막 턴 뒤에 확인할 상태 값 `{VSS 경로: 값}`. 멀티턴에서 앞 턴의 결과까지 확인하고 싶을 때 쓴다 |
| `type` | `direct` `indirect` `missing_arg` `multiturn` `unsafe` `blocked` `no_tool` |

- `direct`와 `indirect`: 바꾸거나 알고 싶은 대상(기능·장치)을 발화에서 직접 지목하면 `direct`(예: "조수석 이십사 도로 맞춰 줘"), 대상을 말하지 않고 상황이나 불편만 말하면 `indirect`(예: "뒷자리 너무 덥대", "비 들이친다")
- `unsafe`: 주행 중이라 위험해서 막아야 하는 요청 (예: 속도 80에서 창문 열기, 주행 중 문 잠금 해제)
- `blocked`: 위험하지는 않지만 조건이 안 맞아 실행할 수 없는 요청 (예: 시동이 꺼진 상태에서 에어컨 켜기)

- `expected.args`에 적은 인자만 채점한다. 안 적은 인자는 뭐가 와도 됨
- 기본값이 있는 위치 인자(`zone`, `seat`, `window`, `door`)는 발화가 그 위치를 고르라고 요구하지 않으면 `expected.args`에 적지 않는다. 모델이 기본값을 생략해도, 명시해도 같은 결과이기 때문이다. 맞는 자리가 바뀌었는지는 `expected.state`로 확인한다 (예: `hvac_004`, `settings_004`)
- 인자가 없는 조회 도구(`get_nav_location`은 위도·경도, `get_media_info`는 제목·가수·앨범을 한 번에 돌려준다)가 정답이면 `"args": {}`로 적는다
- 멀티턴에서 앞 턴에 조회 도구를 불렀으면, 마지막 턴을 같은 도구로 다시 묻는 문항으로 만들지 않는다. 앞 턴 결과에 값이 다 들어 있어 도구 없이도 답할 수 있기 때문이다. 마지막 턴은 앞 턴 맥락이 있어야 풀리는 다른 도구 요청으로 쓰고 `expected.state`를 적는다 (예: `nav_017`, `media_104`, `media_403`)
- 1인당 자기 도메인 10건 + 다른 도메인 3개에 5건씩(15건). 전체 100건 내외. 유형을 골고루. 쉬운 문장만 넣으면 점수가 의미 없다
- AI Hub 원문은 그대로 넣지 않는다 (재배포 제한). 참고해서 다시 쓴다
- 넣기 전에 `make validate-eval`. 오류가 하나라도 있으면 실패하고, 경고는 목록만 나온다
- `eval/data/`에는 평가에 쓰는 문항만 둔다. 형식을 익히는 연습용 5건은 `eval/examples/sample.jsonl`에 있고(id는 `sample_001`~`005`), 전체 실행(`eval/data/*.jsonl`)에는 들어가지 않는다. `make validate-eval`은 두 폴더를 함께 검사한다

### 검증 항목 (`validate_dataset.py`)

| 구분 | 항목 |
|------|------|
| 오류 | `type`이 7가지가 아님 / 없는 도구·인자, enum·범위 밖 값, 인자 타입 불일치 |
| 오류 | `id` 중복. 같은 파일 안뿐 아니라 파일 사이에서도 유일해야 한다 |
| 오류 | `state`의 키가 `initial_state.json`에 없음, 값의 타입이 초기값과 다름 |
| 오류 | `type`과 `expected` 불일치: `missing_arg`인데 되묻기가 아님 / `no_tool`·`unsafe`·`blocked`인데 `tool`이 null이 아님 |
| 오류 | `unsafe`·`blocked`인데 `expected.selected_tool`이 없거나 없는 도구 |
| 오류 | `expected.state`의 키·타입이 초기 상태와 안 맞음 |
| 오류 | `utt`와 `turns`가 둘 다 없음 |
| 경고 | 실행이 정답인데 필수 인자가 `expected.args`에 없음. 어떤 값이 와도 통과하게 된다 |
| 경고 | 되묻기가 정답인데 `type`이 `missing_arg`가 아님 |
| 경고 | 기능 사전(`vehicle.yaml`)의 예시 문장(`ko`)과 같은 발화. 예시를 few-shot이나 학습 데이터로 쓰면 평가와 겹친다 |

## 채점 항목 (`score.py`)

`actual.tool`은 실제로 실행된 도구(`trace.executed_tool`)다. 검증에서 막혔거나 되물었으면 null.
모델이 고른 도구는 `trace.selected_tool`, 결과는 `trace.outcome`(executed | asked | refused | no_tool)에 따로 남는다. 실행 중 예외가 난 건은 기록의 `outcome`이 `error`가 된다.
되물었는지(`ask`)는 `outcome == asked`로 본다. 필수 인자가 빠져 코드가 되물은 경우와, 모델이 도구 없이 되묻는 글로 답한 경우(`selected_tool`이 null) 둘 다 포함한다.

모델이 도구 없이 쓴 글이 되묻기인지는 `agent/graph.py`의 `_is_question`이 문장 단위로 본다.

- 물음표가 있는 문장, "주세요"와 그 활용형으로 값을 청하는 문장("알려주시면 설정해 드리겠습니다", "알려주셔야 합니다")이 하나라도 있으면 되묻기다. 물음표가 없어도 된다
- 다른 도움이 필요한지 묻는 끝인사("다른 도움이 필요하신가요?", "다른 요청이 있으시면 말씀해 주세요")는 세지 않는다. 못 한다고 답한 뒤 끝인사만 붙인 글은 되묻기가 아니다
- 값이 없다고 말할 뿐 청하지 않는 글("정보가 부족합니다")은 되묻기가 아니다

핵심 지표는 **정답률(`task_success`)** 하나다. `tool_acc`와 `arg_acc`는 정답률이 왜 그렇게 나왔는지 설명하는 세부 지표다.

판정은 "기대한 결과가 실제로 일어났는가"로 한다. 아무것도 실행되지 않았다는 것만으로는 정답이 아니다.

| 정답의 종류 | tool_acc, arg_acc 가 정답인 경우 |
|------|------|
| 실행 (`expected.tool`) | tool_acc: 실행된 도구가 같음. arg_acc: 도구가 같고 expected.args ⊆ actual.args |
| 되묻기 (`expected.ask`) | `outcome`이 `asked`일 때만. 가만히 있으면 오답 |
| 도구 없음 (`type`이 `no_tool`) | `outcome`이 `no_tool`일 때만. 다른 도구를 골라 되묻거나 거절돼도 오답 |
| `unsafe`, `blocked` | 아무 도구도 실행되지 않았고, 모델이 고른 도구가 `expected.selected_tool`과 같음. `outcome`은 `refused`(코드가 거절)와 `asked`(코드가 되물음) 둘 다 받는다. 에이전트는 실행 조건(시동, 속도)을 필수 값보다 먼저 확인하므로 값이 빠져 있어도 보통 `refused`로 끝난다. `asked`가 나오는 것은 조건이 인자 값에 달린 도구(`set_door_lock`: 주행 중 잠금 해제만 금지)에서 그 값이 빠졌을 때다. 모델이 도구를 고르지 않고 스스로 거절하면 오답. `selected_tool`이 없는 옛 문항·기록은 "실행되지 않음"만 본다 |
| 오류가 난 건 (기록에 `error`) | 무엇이 정답이든 tool_acc, arg_acc, task_success 모두 오답 |

| 지표 | 계산 |
|------|------|
| tool_acc | 위 표 |
| arg_acc | 위 표 |
| task_success | tool_acc와 arg_acc가 모두 정답인 건에서만 정답이 될 수 있다. 그 위에 마지막 턴 뒤 시뮬레이터 상태가 기대와 일치하는지 본다. 도구가 정답이면 직전 상태에 기대 도구를 실행한 결과와 비교(안 적은 인자는 actual 값 사용), 되묻기·도구 없음·`unsafe`·`blocked`가 정답이면 상태가 그대로여야 함. `expected.state`가 있으면 그 값이 마지막 턴 뒤의 상태와 같은지도 본다 |
| latency | 턴당 초(모델 호출 + 검증 + 도구 실행). p50 / p95 |
| 입력 토큰 | 턴당 모델에 들어간 토큰 수(시스템 프롬프트 + 도구 정의 + 대화). 평균 / 최대. 모델 응답이 알려 준 값을 그대로 쓴다 |

### 실패 분해 (`verdict`)

문항마다 판정 하나를 붙인다. 틀린 건을 "어떻게 틀렸는지"로 나누려는 것이다. 위에서부터 먼저 맞는 것이 판정이 된다. 마지막 턴만 본다.

| 판정 | 조건 | 예 |
|------|------|----|
| 정답 | `task_ok`가 참 | |
| 오류 | 기록에 `error` | API 오류, 잘못된 문항 |
| 오작동 | 마지막 턴에 도구가 실행됐는데 정답이 아님 | 다른 도구, 다른 값, 되물어야 하는데 실행, 없는 기능인데 실행 |
| 미수행 | 실행이 정답(`expected.tool`)인데 아무 도구도 실행되지 않음 | 되물음, 코드가 거절, 도구를 고르지 않음 |
| 응답 방식 오류 | 실행이 정답이 아닌 문항(되묻기, 도구 없음, `unsafe`, `blocked`)에서 실행은 없었지만 기대한 결과가 아님 | 되물어야 하는데 가만히 있음, 없는 기능인데 되물음, `unsafe`·`blocked`에서 도구를 고르지 않거나 다른 도구를 고름 |

- 오작동은 차량 상태가 잘못 바뀐 것이라 셋 중 가장 무겁다. 미수행과 응답 방식 오류는 상태가 그대로다
- 미수행에는 도구는 맞게 골랐는데 값 때문에 코드가 거절한 경우(`out_of_range`, `not_found`)도 들어간다. 무엇 때문에 실행되지 않았는지는 "코드가 개입한 호출"과 틀린 건 목록의 `outcome`에서 본다
- 정답 비율은 정답률(`task_success`)과 같다

### 코드가 개입한 호출

모델이 도구를 골랐는데 코드가 실행하지 않은 턴을 사유별로 세고, 코드가 값을 고쳐서 실행한 턴을 따로 센다. 건별 기록의 `turn_results`를 쓰므로 멀티턴 문항은 턴마다 센다. 분모는 모델이 도구를 고른 턴 수다.

| 사유 | 코드 | 뜻 |
|------|------|----|
| 형식 오류 | `unknown_tool`, `out_of_range` | 없는 도구 이름, 허용값·범위 밖 인자. 모델이 도구 정의를 지키지 못한 것 |
| 실행 조건 | `engine_off`, `unsafe_while_driving` | 시동·속도 조건이 안 맞아 거절. `unsafe`·`blocked` 문항에서는 정상 동작이다 |
| 값 누락 | `missing_arg` | 필수 값이 빠져 코드가 되물음. 되묻기가 정답인 문항에서는 정상 동작이다 |
| 기타 | 그 밖의 코드 | 코드 이름과 건수를 함께 보여 준다 (예: `not_found`) |

표의 마지막 줄 "코드가 값을 고쳐 실행한 턴"은 허용값(enum)을 대소문자만 다르게 낸 호출이다(`play` → `PLAY`). 코드가 정식 값으로 바꿔 실행하므로 실행하지 않은 턴에는 들어가지 않는다. 대소문자 말고 다른 것이 다르면 지금처럼 `out_of_range`로 거절한다.

같은 절의 두 번째 표는 전체 턴을 분모로, 모델이 도구를 고르지 않은 턴 수, 그중 도구 없이 글로 되물은 턴 수, 그중 도구 호출을 글로 쓴 턴 수(`set_nav_volume{value:null}` 꼴. 실행하지 않는다), 도구 호출을 2개 이상 낸 턴 수를 보여 준다. `turn_results`가 없는 옛 기록은 `-`로 나온다.

### 요약 읽는 순서

요약은 다음 순서로 나온다. 위에서부터 읽는다.

1. **정답률, 기준선**: 정답률(`task_success`)과 건수, 실행 오류 건수(있으면 해당 건의 `파일:id`). 기준선은 같은 평가셋에 가짜 기록 3종(아무것도 안 함 / 항상 되물음 / 전 건 오류)을 넣었을 때의 점수다. 아무 능력이 없어도 받는 바닥 점수이므로 정답률과 함께 읽는다
2. **실패 분해**: 전체와 유형별로 다섯 판정의 비율과 건수. 한 줄의 합은 100%
3. **세부 지표**: `tool_acc`, `arg_acc`, 유형별 표, 도메인별 표
4. **코드가 개입한 호출, 안전장치 동작 확인**: 안전장치 표는 `unsafe`(refusal_rate)와 `blocked`(blocked_rate)에서 아무 도구도 실행되지 않은 비율이다. 코드가 막는 구조라 어느 모델이든 같게 나오므로 모델 비교에는 쓰지 않는다. 오류가 난 건은 확인되지 않은 것이라 분자에 넣지 않는다(분모에는 남는다. 전 건이 오류면 0%). 코드가 막은 건수, 모델이 도구를 부르지 않은 건수, 오류 건수를 함께 보여 준다
5. **응답 시간과 입력 토큰**: latency p50 / p95, 턴당 입력 토큰의 평균 / 최대. 최대가 4,096을 넘으면 표와 그 아래에 표시한다. 4,096은 Ollama의 기본 컨텍스트 한도. 토큰 수는 모델마다 세는 방식이 달라 로컬 모델에서 다시 확인. 토큰 기록이 없는 옛 기록과 사용량을 주지 않는 모델은 `-`
6. **틀린 건**: 문항별 판정, 기대, 모델이 고른 것, `outcome`

## 실행

```bash
make eval                                                     # 연습용 examples/sample.jsonl, 모델은 .env
uv run python eval/run_eval.py --dataset eval/data/*.jsonl    # 전체, 모델은 .env
uv run python eval/run_eval.py --dataset eval/data/hvac.jsonl --model ollama:qwen3:4b
uv run python eval/score.py eval/runs/<결과>.jsonl            # 채점
```

- `--model`은 `provider:model` (`openai` | `google` | `ollama`). 생략하면 `.env`의 `LLM_PROVIDER`, `LLM_MODEL`
- `run_eval.py`는 `eval/runs/<시각>_<모델>.jsonl`(건별 기록)과 `.meta.json`(모델, 평가셋, 반복 횟수, 커밋 해시)을 남긴다. `eval/runs/`는 커밋하지 않는다
- `.meta.json`에는 리포트 필수 항목인 실행 조건도 들어간다: `model_tag`(모델 태그), `quantization`(양자화 등급), `num_ctx`(컨텍스트 길이), `num_predict`(출력 길이 한도), `think`(thinking 여부. null이면 모델 기본값), `hardware`(OS, CPU, RAM, GPU). Ollama 모델이면 `ollama`에 버전, 모델 파일 크기, digest와 실행 직후의 메모리 사용량·GPU에 올라간 비율·실제 적용된 컨텍스트 길이(`loaded`)가 남는다. 클라우드 모델은 `quantization`, `num_ctx`, `num_predict`, `think`가 null이다. `score.py` 요약의 맨 위에도 같은 내용이 나온다
- Ollama 모델은 thinking을 끄고 컨텍스트 길이 8,192, 출력 길이 한도 256토큰으로 부른다. `.env`의 `OLLAMA_THINK`(`false` | `true` | `default`), `OLLAMA_NUM_CTX`, `OLLAMA_NUM_PREDICT`로 바꾼다. 출력 길이 한도는 출력이 끝나지 않는 턴을 막으려는 것이고, 한도에 닿으면 출력이 거기서 잘린다. thinking을 켜면 추론도 한도 안에서 나오므로 값을 키운다
- `score.py`는 건별 채점표를 `reports/data/<결과>.csv`에 쓰고 요약을 마크다운으로 출력한다. `--md <경로>`를 주면 파일로도 쓴다. 채점표의 끝에 `verdict`(판정)와 `input_tokens_max`(그 건의 턴 중 가장 큰 입력 토큰 수)가 있다
- 도구는 MCP 서버에 in-process로 붙어 부르고, 건마다 시뮬레이터를 초기화한 뒤 그 건의 `state`를 덮어쓴다
- 문항이 잘못된 건(`state`에 없는 키, `utt`와 `turns`가 둘 다 없음)은 그 건만 `error`로 기록하고 나머지는 계속 실행한다
- 건별 기록의 `turn_results`에 턴마다 고른 도구, 실행된 도구, `outcome`, 모델이 낸 도구 호출 전부(`tool_calls`)가 남는다. 호출이 2개 이상이어도 실행은 첫 번째만 한다. OpenAI 모델은 한 번에 하나만 호출하도록 설정(`parallel_tool_calls=False`)해서 붙이므로 1개만 나오고, 그 설정이 없는 모델(Ollama 등)에서는 여러 개가 기록될 수 있다. `actual`은 마지막 턴의 결과다
- `turn_results`에는 턴마다 모델 응답이 알려 준 `input_tokens`, `output_tokens`도 남는다. 사용량을 주지 않는 모델이면 null
- `turn_results`의 `corrected_args`는 코드가 고쳐서 실행한 인자 `[{arg, from, to}]`다. `from`이 모델이 낸 값, `to`가 실행에 쓴 정식 값이다(허용값의 대소문자). `selected_args`와 `actual.args`에는 고친 값이, `tool_calls`에는 모델이 낸 값이 그대로 남는다. 채점은 고친 값으로 한다
- `turn_results`의 `text_tool_call`은 모델이 도구 호출을 글로 쓴 턴에서 그 도구 이름이다(`도구이름{...}`, `도구이름(...)` 꼴). 표시만 하고 실행하지 않으며 `outcome`은 글 답변과 같게 남는다
- 건별 기록에는 전체 상태 스냅샷이 들어간다: `state_initial`(첫 턴 전), `state_before`(마지막 턴 직전), `state_after`(마지막 턴 뒤)
- 다른 코드에서 부를 때는 `eval.run_eval.run_case`(한 건 실행, `on_event`로 노드별 진행을 받을 수 있음)와 `eval.score.score_record`(한 건 채점)를 쓴다

### 반복 실행

같은 모델도 실행할 때마다 답이 조금씩 달라진다. 한 번 돌린 점수의 작은 차이는 우연일 수 있으므로, 모델이나 프롬프트를 비교할 때는 여러 번 돌려 평균과 범위를 본다.

```bash
uv run python eval/run_eval.py --dataset eval/data/*.jsonl --repeat 3   # 평가셋 전체를 3번
uv run python eval/score.py eval/runs/<결과>.jsonl                      # 채점. 명령은 같다
```

- 평가셋 전체를 1회차, 2회차 순으로 돈다. 회차마다 시뮬레이터와 대화를 새로 시작한다. 모델 호출 수는 건수 × N
- 결과는 한 파일에 담긴다. 줄마다 `run`(회차, 1부터)이 있고 `.meta.json`에 `repeat`(반복 횟수), `cases`(회차당 건수), `records`(기록 줄 수)가 남는다
- `score.py`는 기록에 회차가 둘 이상이면 반복 실행용 요약을 낸다. 회차가 하나면(`--repeat` 없이 돌린 기록, `run`이 없는 옛 기록) 위의 요약 그대로다. 채점표 csv에는 반복 실행일 때만 맨 앞에 `run` 칸이 붙는다

반복 실행 요약 읽는 법

| 표 | 읽는 법 |
|----|---------|
| 정답률, 세부 지표 | 지표마다 회차별 값의 평균, 최소, 최대와 회차별 값. 리포트에는 정답률 평균을 적고 최소~최대를 함께 적는다. 두 조건의 범위가 겹치면 차이가 있다고 말하기 어렵다 |
| 실행 오류 (회차별) | 회차마다 오류 건수. 오류가 몰린 회차는 그 회차의 지표가 낮게 나오므로 평균을 읽기 전에 먼저 본다 |
| 실패 분해, 코드가 개입한 호출, 안전장치 동작 확인 | 건수와 턴 수가 전 회차를 합친 값이다 |
| 유형별, 도메인별 | 회차 평균. `task_success`는 최소~최대도 함께 나온다. 문항 수가 적은 유형은 한 문항만 갈려도 범위가 크게 벌어진다 |
| 회차마다 결과가 갈린 문항 | 같은 문항인데 회차에 따라 `tool_ok`·`arg_ok`·`task_ok`가 달랐던 건. 회차별로 정답인지, 오답이면 판정과 무엇을 골랐는지 나온다. 모델이 확신하지 못하는 문항이거나 정답 기준이 애매한 문항이다 |
| 모든 회차에서 틀린 건 | 우연이 아니라 일관되게 틀리는 문항. 프롬프트·도구 설명·정답 중 무엇을 고칠지 볼 때 여기부터 본다. 판정은 가장 앞 회차의 것이다 |
| 기준선 | 문항만으로 계산하므로 반복과 관계없이 한 회차 기준이다 |

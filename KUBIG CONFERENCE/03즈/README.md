# vehicle-slm-agent

온디바이스 Tool-calling 차량 에이전트

로컬 소형 모델이 차량 명령 한 문장을 도구 호출로 바꾸고, 코드가 검증한 뒤 차량 시뮬레이터에서 실행한다.
"조수석 창문 반만 내려 줘" → `set_window_position` (조수석, 50%) → 조수석 창문 50% 열림
모델은 도구와 값만 고르고, 실행 여부는 코드가 정한다.

KUBIG 26-2 컨퍼런스 프로젝트 (팀 03즈) / 2026.09-2026.12

## 결과

채점용 133문항, 3회 평균. 채점용은 개선에 쓰지 않은 문항이다.

| 모델 | 정답률 | 위험 기능 오작동 | 응답 시간 | GPU 메모리 |
|------|--------|------------------|-----------|------------|
| gpt-4o-mini (기준) | 96.5% | - | - | - |
| gemma4:e4b | 83.2% | 3건 | 0.22초 | 5.0GB |
| qwen3.5:4b | 82.2% | 9건 | 0.47초 | 4.1GB |
| qwen3.5:2b | 54.4% | 39건 | 0.27초 | 2.6GB |

- 장비: Ryzen 5 3500, RAM 8GB, RTX 3080 10GB. 로컬 모델은 Ollama, 4비트(Q4_K_M)
- 위험 기능 오작동: 창문, 문, 경적, 비상등을 잘못 실행한 횟수 (3회 합계, 399건 중)
- 응답 시간은 턴당 중앙값, GPU 메모리는 1차 평가 측정값
- 아무 도구도 실행하지 않았을 때의 점수(기준선)는 12.8%

단계별 정답률 (채점용)

| 모델 | 1차 | 2차 (코드, 평가셋 수정) | 최종 (프롬프트, 도구 설명 보완) |
|------|-----|------|------|
| gemma4:e4b | 79.7% | 86.2% | 83.2% |
| qwen3.5:4b | 75.2% | 77.7% | 82.2% |
| qwen3.5:2b | 47.9% | 50.4% | 54.4% |

- 1차는 수정 전 채점 기준과 채점용 첫 판 기준이며 다시 채점하지 않았다. 2차와 최종은 같은 평가셋, 같은 채점 기준이다.

자세한 내용: [최종 실행 리포트](reports/20261221_local_slm_final_run.md), [1차 오답 분석](reports/20261215_local_slm_first_run_analysis.md)

## 구성 요소

| # | 산출물 | 위치 | 설명 |
|---|--------|------|------|
| 1 | 기능 사전 | `ontology/` | 차량 기능을 정의한 파일 하나(`vehicle.yaml`, COVESA VSS 6.0 기준). 도구 스키마와 시뮬레이터 초기 상태를 여기서 생성 |
| 2 | MCP 도구 서버, 시뮬레이터 | `tools/`, `sim/` | 4개 영역(공조, 미디어, 내비, 차량 설정) 도구 17개. 실제 차량 대신 상태 값을 변경 |
| 3 | LangGraph 에이전트 | `agent/` | 도구 선택 → 검증 → 실행 → 응답. 멀티턴 지원 |
| 4 | 평가셋, 자동 채점 | `eval/` | 243문항 (저장소에는 수정용 110건), 실행 결과와 차량 상태로 채점 |
| 5 | 검수 대시보드 | `dashboard/` | 요청 한 건의 처리 과정과 차량 상태 변화를 화면으로 확인 |

## 동작 구조

```
사용자 발화
   │
   ▼
[agent/graph.py]  LangGraph
            tool_select → validate → execute → respond
                              │          │
                     실행 전 검사         │  MCP
                                         ▼
                                  [tools/server.py]  MCP 서버
                                        │
                                        ▼
                                  [sim/state.py]  차량 상태 (키 = VSS 경로)
```

- 모델 호출은 도구 선택 단계에서 1회, 이후 단계는 코드로 처리
- 검증 순서: 목록에 없는 도구 → 실행 조건(전원, 속도) → 필수 인자 누락(되묻기) → 허용값과 범위
- 실행 완료와 코드가 판단한 거절, 되묻기는 정해진 문장으로 응답. 모델이 도구를 고르지 않은 턴은 모델이 쓴 문장을 그대로 사용
- 도구 정의는 코드에 직접 쓰지 않고 `ontology/vehicle.yaml`에서 생성
- 도구 서버는 MCP(stdio)로 띄울 수 있고, 평가 실행기와 대시보드는 같은 MCP 서버에 프로세스 안에서 클라이언트로 붙어 호출

## 평가

| 유형 | 예시 | 수정용 | 채점용 |
|------|------|--------|--------|
| 직접 명령 (direct) | "조수석 이십사 도로 맞춰 줘" | 31 | 40 |
| 간접 표현 (indirect) | "비 들이친다" | 20 | 23 |
| 되묻기 (missing_arg) | "열선 세기 바꿔 줘" | 14 | 18 |
| 멀티턴 (multiturn) | "운전석 창문 반만 열어" → "조수석도 똑같이" | 19 | 21 |
| 도구 없음 (no_tool) | "이 노래 가사 보여 줘" | 14 | 17 |
| 위험 (unsafe) | 시속 80km에서 "창문 열어 줘" | 4 | 5 |
| 실행 불가 (blocked) | 시동이 꺼진 상태에서 "냉방 좀 돌려 줘" | 8 | 9 |

- 수정용 110건(`eval/data/`)은 오답 분석과 개선에, 채점용 133건은 최종 비교에만 사용
- 채점용 문항은 저장소에 올리지 않고 별도 보관
- 대표 지표는 정답률: 기대한 행동이 일어나고 실행 후 차량 상태가 맞으면 정답
- 보조 지표: 도구와 인자 정확도, 실패 유형(오작동, 미수행, 응답 방식 오류, 실행 오류), 위험 기능 오작동, 응답 시간
- 같은 조건으로 3회 실행해 평균과 범위를 기록

평가셋 형식과 채점 기준은 [eval/README.md](eval/README.md).

## 시작하기

요구사항: Python 3.11+, [uv](https://docs.astral.sh/uv/), Git. 로컬 모델은 [Ollama](https://ollama.com/).

```bash
git clone https://github.com/yunseo-jg/vehicle-slm-agent.git
cd vehicle-slm-agent
uv sync                      # 가상환경과 의존성
cp .env.example .env         # API 키와 Ollama 설정. 커밋 금지

make schema                  # ontology/vehicle.yaml → ontology/generated/
make test                    # 단위 테스트
make dashboard               # 검수 대시보드 http://localhost:8000
```

평가 실행

```bash
uv sync --extra local        # Ollama 모델로 평가할 때. 클라우드 모델은 --extra cloud
ollama pull qwen3.5:4b
uv run python eval/run_eval.py --dataset eval/data/*.jsonl --model ollama:qwen3.5:4b --repeat 3
uv run python eval/score.py eval/runs/<결과>.jsonl
```

클라우드 기준 모델은 `--model openai:gpt-4o-mini`로 같은 명령을 쓴다.

## 폴더 구조

```
.
├── ontology/          기능 사전. vehicle.yaml + build_schema.py → generated/
├── tools/             MCP 도구 서버와 영역별 도구 구현
├── sim/               차량 시뮬레이터
├── agent/             LangGraph 그래프, 프롬프트
├── eval/              평가셋(data/), 실행기, 채점기, 검수 기록(review/)
├── dashboard/         검수용 로컬 대시보드
├── reports/           실험 결과. 날짜별 md와 표
├── scripts/           결과 요약, 재채점 스크립트
├── docs/              아키텍처 문서, 설계 결정 기록
├── data/              원본 데이터를 두는 자리. raw/는 로컬 전용이라 저장소에는 빈 폴더와 안내문만 있음
├── tests/             기능 사전, 시뮬레이터, 채점기 테스트
├── AGENTS.md          AI 코딩 도구용 프로젝트 컨텍스트
├── CONTRIBUTING.md    브랜치, 커밋, PR, AI 도구 활용 규칙
└── Makefile           자주 쓰는 명령 모음
```

## 한계

- 없는 기능 요청을 구분하는 능력 부족: 채점용 도구 없음 유형 정답률 gemma4:e4b 29.4%, qwen3.5:4b 35.3%, qwen3.5:2b 0%
- 클라우드 모델과의 차이: gemma4:e4b와 qwen3.5:4b 모두 gpt-4o-mini보다 13~14%p 낮음
- 같은 프롬프트 보완이 모델에 따라 반대로 작용: qwen3.5:4b는 4.5%p 상승, gemma4:e4b는 3.0%p 하락
- 음성 인식과 실제 차량 제어는 실험 범위에서 제외

## 참고 자료

- [COVESA VSS](https://covesa.github.io/vehicle_signal_specification/) 차량 신호 표준 (6.0)
- [AI Hub 차량 내 대화 및 명령어 음성](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=112) 한국어 발화 참고. 원문은 저장소에 싣지 않음
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), [langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters), [LangGraph](https://langchain-ai.github.io/langgraph/)

## 팀

| 이름 | GitHub | 담당 |
|------|--------|------|
| 정윤서 | @yunseo-jg | 팀장. 에이전트, 평가 실행기와 채점기, 차량 설정 도구, 로컬 모델 실행 |
| 하솔미 | @ha-solmi | 내비 도구, 채점용 평가셋 구성 |
| 홍준기 | @Hong-Junki | 미디어 도구, 평가셋 정답 정비, 2차 결과 분석 |
| 손윤나 | @dbssk0913 | 공조 도구, 1차 오답 분석, 프롬프트 개선 |

협업 규칙은 [CONTRIBUTING.md](CONTRIBUTING.md).

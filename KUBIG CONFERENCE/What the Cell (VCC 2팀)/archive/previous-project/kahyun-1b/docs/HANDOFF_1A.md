# 은하의 1A → 가현의 1B 연결

첫 선택을 재현할 수 있는 시점에 공유하면 됩니다. 4라운드 완료를 기다리지 않습니다.

## 필요한 자료

- 첫 선택 직전의 학습 모델과 초기 학습 데이터
- 실험 후보 목록, 별도로 보관할 평가 표적 목록
- 후보별 점수 계산 코드: `assumed_strength`를 명시적으로 입력
- 실제 억제율을 적용하는 데이터 생성 코드 또는 후보별 고정 데이터
- 공통 평가 코드와 평가 정답 (fit/score에서는 접근 금지)
- 패키지 버전, 모델 설정, seed, 유전자/출력 순서
- 예시 실행 명령과 0라운드 오차

## Adapter 인터페이스

`one_b.experiment.Backend`를 구현한 객체를 반환하는 `make_backend(seed=..., work_dir=..., **config)`
함수를 1A 쪽 모듈에 만듭니다. `SyntheticBackend`는 개발용 참고 구현입니다.

| 메서드/속성 | 계약 |
|---|---|
| `candidates: list[str]` | 순서가 고정된 후보 ID; 중복 없음 |
| `evaluation_targets: list[str]` | 후보와 겹치지 않는 평가 표적 |
| `initial_state()` | 모델·학습 데이터·seed 등 첫 선택 직전 상태 |
| `fingerprint(state)` | 상태 배열/파라미터의 안정된 hash |
| `rank(state, assumed_strength)` | 각 후보의 Candidate(target, score, predicted_delta) 한 개씩 |
| `acquire(target, actual_strength, n, seed)` | 같은 실제 억제율·예산의 새 batch |
| `update(state, batch, seed)` | 초기 데이터+새 batch로 재학습한 상태 |
| `evaluate(state)` | 고정 평가 세트에서의 scalar error (작을수록 좋음) |
| `observed_delta(batch)` | 출력 순서에 맞춘 실제 모의 평균 반응 list |

Candidate의 점수가 큰 후보를 고르며 동점은 target ID 오름차순으로 풉니다.
backend가 보유한 공유 캐시나 전역 난수가 추천·학습 결과를 바꾸면 안 됩니다.
모델 계산에 영향을 주는 상태는 복사되는 state에 포함하거나 매 호출에서 seed로
재설정해야 합니다. generic orchestration이 임의 외부 backend의 내부 정답 접근을
차단할 수는 없으므로 새 adapter마다 정답 변경·호출 순서·격리 통합 검증이 필요합니다.
다른 점수 방향이나 tie 규칙을 사용한다면 팀에서 확정하고 문서와 코드를 함께 바꿉니다.

`state`는 `copy.deepcopy`로 분리할 수 있어야 합니다. 파일 경로나 외부 model singleton을
참조하면 deepcopy만으로 격리되지 않으므로 별도 복사/재로드를 구현해야 합니다.
backend 객체 내부를 `rank`/`update`가 바꾸지 않도록 하고 모든 모델 상태를 state에 담습니다.
GPU 학습이면 동일 seed만으로 bitwise 재현이 보장되지 않으므로 환경과 허용 오차를 명시합니다.

`rank`는 초기 모델만 사용하고 평가 정답·acquire의 실제 결과를 열람하면 안 됩니다.
`update`는 평가 표적의 조작 결과를 학습하면 안 됩니다. `evaluate`는 조기 종료나
후보 선택을 바꾸지 않고 두 선택을 확정한 뒤 보고용으로만 호출됩니다.

개발용 `initial_seed*.npz`는 팀 checkpoint를 대신하지 않습니다. 실제 모델 타입이
다르면 adapter에서 해당 모델의 저장·복구 규약을 그대로 사용합니다.

## 첫 연결 시 확인

1. 같은 seed로 0라운드와 첫 추천을 다시 실행합니다.
2. 실제 억제율 100%에서 양쪽 순위·선택·오차가 일치하는지 확인합니다.
3. 같은 표적을 고른 두 분기에 같은 batch와 재학습 난수를 적용합니다.
4. 실제 억제율이 모든 분기에서 그대로인지 로그를 확인합니다.
5. 평가 표적 데이터가 학습이나 후보 점수 계산에 들어가지 않는지 확인합니다.
# 2026-11-22 연결 현황

현재 원격에는 실제 팀 코드가 있습니다. `one_b/team_one_a.py`가
`1A_bayesdag_extension/scripts/bayesdag_extension.py`를 직접 재사용합니다.
아래는 최초 ZIP의 일반 연결 규약이며, 현재 연결 기준과 차이는
[PROTOCOL.md](PROTOCOL.md), 검증 결과는 [TEAM_RUN.md](TEAM_RUN.md)에 기록합니다.

외부 factory 계약은 이제 `make_backend(seed=..., work_dir=..., **config)`입니다.
`--backend-config`에 JSON 경로를 지정할 수 있습니다. `metadata` 속성에 모델 종류,
평가 정의, development_only 및 조건을 명시해야 합니다. 미지정 외부 backend를
실제 팀 결과로 자동 분류하지 않습니다.

팀에 확인할 사항: 최종 선택 기준(프로젝트 반응 불일치 또는 다른 alpha 인식 기준),
posterior 수렴 기준과 본 학습 예산, 새 망/독립 반복 수, 평가 억제율·평가지표 통일,
추천 가정 오류만 볼지 학습 label 오류까지 별도 실험할지입니다.

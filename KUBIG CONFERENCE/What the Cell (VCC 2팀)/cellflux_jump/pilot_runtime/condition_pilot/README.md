> **2026-12-02 실행 완료:** L4에서 30장 생성, 관련 NPY 180개 저장 및 해시·형식·고정 입력 일치 검사 통과. 순수 생성 시간 214.61초. 아래 준비 단계 설명과 달리 GPU 실행은 완료됐으며, 생물학적 품질 비교는 아직 미실시. 실행 기록은 generation_run.json, 검증 기록은 generation_validation.json을 참조한다.

# 약물 조건 분리 실험 — 입력 준비 완료

2026-11-30. GPU 생성은 실행하지 않았다. 기존 10장 실험과 모델 설정을 유지하면서 약물 조건만 바꾸는 비교를 위한 입력을 준비했다.

## 실험 구성

- 2개 대조군: BR00117011/BR00117012 각 1장
- 5개 기존 약물 조건 × seed 1101, 2202, 3303 = 총 30개 작업
- 대조군×seed = 6개 묶음. 묶음 안의 5개 약물은 정규화 입력, Gaussian 노이즈, 초기값 파일을 공유한다.
- seed는 약물 ID나 작업 순서를 사용하지 않고 대조군 ID·기본 seed·노이즈 종류로 결정한다. 전역 RNG 상태를 바꿔도 입력은 동일하다.
- 원래 파일럿은 GPU에서 Gaussian 노이즈를 뽑았지만 이번에는 재사용 파일을 만들기 위해 CPU에서 뽑는다. 분포와 크기는 유지하되 이전 10장의 픽셀 단위 재현을 목표로 하지 않는다.

## 산출물

experiment_manifest.csv: 작업 30개, 동일 묶음 ID, 조건 임베딩 해시, 준비 입력 파일과 SHA256.
experiment_config.json: 기존 모델 설정과 이번 실험 구성. 기존 파일럿의 seed와 작업 수는 model_settings에서 제외했으며 이번 입력 seed와 작업 수는 바깥 설정 및 manifest를 따른다.
preparation_checks.json: 준비 단계 검사 기록.
inputs/: NCHW float32 (1,5,96,96) 배열 18개(6묶음×3종). Git에서 제외한다.

## 검사

30개 작업과 6개 묶음, 약물 조건 5종의 서로 다른 임베딩을 확인했다. 묶음 내 3종 배열이 bitwise 동일하며, 역순으로 재생성해도 동일하다. 다른 seed는 다른 초기값을 만든다. tests/test_condition_inputs.py는 전역 RNG 변화에 대한 독립성, 동일 입력 공유, 파일 변조 거부, 경로 이탈 거부를 검사한다.

## 생성 코드 연결 완료

run_pilot.py에 --prepared-plan 옵션을 연결했다. 이 옵션을 주면 저장된 control_model_input과 initial_model_input을 그대로 장치로 복사하며 jitter와 Gaussian noise를 다시 만들지 않는다. 출력 폴더는 고유 job_id를 사용하고, 원래 treated_SAMPLE_KEY는 기록에 보존한다. 기존 10장 실행은 옵션 없이 유지된다.

manifest 해시, 모델 설정, 원본 control 해시, 약물 임베딩 해시, 그룹별 입력 공유를 실행 전에 검증한다. 생성 직전에도 각 입력 파일 해시와 배열 형식을 다시 확인한다. 실제 GPU 생성과 품질 평가는 아직 하지 않았다.

저장소 루트에서 사전 검사:
```sh
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/run_pilot.py preflight --image-root /teamspace/studios/this_studio/cellflux-validation/images --prepared-plan cellflux_jump/pilot_runtime/condition_pilot
```

다음 단계 승인 후 GPU에서만 실행할 명령(아직 실행하지 않음):
```sh
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/run_pilot.py generate --image-root /teamspace/studios/this_studio/cellflux-validation/images --prepared-plan cellflux_jump/pilot_runtime/condition_pilot --output cellflux_jump/pilot_runtime/condition_pilot/outputs/condition30_first
```

CPU 테스트는 9개이며 실제 입력 함수의 난수 재생성 금지, 기존 입력 수식 유지, 임베딩/설정/manifest 변조 거부를 포함한다. 이는 모델 forward나 GPU 전송의 성공을 보증하지 않는다.

## 비교 및 해석 계획

동일 묶음 내 약물 쌍 10개씩(총 60쌍)의 생성 이미지 차이와 채널 평균/대비를 기술한다. 동일 입력에서 조건 벡터만 바뀌므로 조건 민감도를 볼 수 있지만, 차이가 크다고 약물 효과를 정확히 재현했다고 판정하지 않는다. 3개 seed에서 변화 방향의 일관성을 보고, 두 대조군에서도 유지되는지 별도로 본다. plate당 1개 세포 이미지인 점과 실제 처리군의 표본 수 부족은 그대로 남는다. 실제 처리군과 픽셀 정답 비교 또는 30장 기반 FID/KID를 성능 근거로 사용하지 않는다.

## 재현

저장소 루트에서 모델 환경 Python으로 scripts/prepare_condition_pilot.py --image-root <검증 이미지 경로>를 실행한다. 기존 출력 폴더를 덮어쓰지 않으므로 재실행할 때는 --out으로 새 폴더를 지정한다. 생성은 수행하지 않는다.

# 12장 파일럿 실행 준비

2026-11-30. 사용자 승인에 따라 BR00117011/12를 첫 생성 점검 대상으로 확정했다. 기존 24장 목록과 이미지는 보존한다.

## 완료

- 5개 약물 × 2개 plate의 treated 10개와 DMSO 2개, 총 12장. 원본 test split과 원래 5채널 순서를 보존한다.
- 이미지 경로·해시·shape/dtype, 같은 plate control, 약물별 1224차원 embedding 직접 연결 검증 완료.
- 공식 checkpoint 약 902 MB와 embedding 다운로드 및 SHA256 검증 완료. 큰 파일은 Git에서 제외한다.
- 별도 모델 환경 Python 3.10.20 / torch 2.5.1+cu124 / numpy 2.1.2 / flow-matching 1.0.10 / torchdiffeq 0.2.5 / tqdm 4.67.1 준비. 기존 데이터 확인 환경은 유지했다.
- 공식 EMA 모델에 checkpoint 전체 state_dict를 strict=True로 로딩했다. weights_check.json의 passed=true 확인.
- 입력 보호 검사 5개를 기존 환경과 모델 환경에서 모두 통과했다. 정상 입력, 다른 plate control, 손상 파일, 누락 embedding, 허용되지 않은 checkpoint global을 검사한다.
- 신경망 없는 상수 벡터장으로 Heun2와 공식 EDM 시간표를 검증했다. 50이라는 설정은 51개 시간점과 100회 velocity 평가를 만들며, 실제 신경망 호출 수는 CFG 사용과 함께 별도로 기록한다.

## 아직 미실행

신경망 forward, CUDA 실행, 이미지 생성, GPU 메모리·속도 및 생성 품질 확인은 하지 않았다. 현재 Studio에 CUDA 장치가 없다. CUDA용 PyTorch 설치는 GPU 할당 완료를 뜻하지 않는다.

## 실행

모델용 Python 3.10 인터프리터에서 저장소 루트를 작업 위치로 사용한다. 이미지 루트는 /teamspace/studios/this_studio/cellflux-validation/images 이다.

```bash
python cellflux_jump/scripts/run_pilot.py preflight --image-root /teamspace/studios/this_studio/cellflux-validation/images
python cellflux_jump/scripts/run_pilot.py check-weights --image-root /teamspace/studios/this_studio/cellflux-validation/images
```

사용자 생성 승인과 GPU 할당 이후에만 다음 명령을 실행한다.

```bash
python cellflux_jump/scripts/run_pilot.py generate --image-root /teamspace/studios/this_studio/cellflux-validation/images --output cellflux_jump/pilot_runtime/outputs/pilot12_first
```

기본 action은 preflight다. generate는 CUDA를 요구하고 기존 출력 폴더를 덮어쓰지 않는다. 생성 목표는 10장이다. batch 1, EMA, CFG 0.2, control+Gaussian noise 1.0, Heun2, 공식 EDM 시간표를 사용한다. GPU VRAM 최소 요구량은 아직 측정하지 않았다.

run_pilot.py는 BROAD_SAMPLE로 embedding을 직접 조회하는 평가 전용 코드다. 학습용 split에서 정수 ID를 만드는 원본 loader를 사용하지 않으며 test를 train으로 복제하지 않는다. 원본 U-Net/EMA/시간표를 재사용하고 CFG·초기화 규칙은 공식 eval_loop.py를 따른다. 공식 대규모 FID 평가 전체를 재현하는 코드는 아니다.

## 산출물과 제한

입력: pilot12_manifest.csv, pilot12_test_index.csv, pilot10_pairs.csv. 설정: pilot_config.json. 검증: asset_verification.json, checkpoint_structure.json, input_preflight.json, weights_check.json, solver_check.json. 설치 버전: environment-model.lock.txt. 이전 단계 보고서의 미검증 상태는 후속 보고서로 보완되며 기록 자체는 보존한다.

생성 시 control/real uint8, generated raw float32 및 uint8, 실제 정규화 control 입력과 노이즈 추가 initial 입력을 HWC (96,96,5)로 저장한다. run.json에 pair, seed, 해시, 소요 시간, 호출 횟수와 GPU 메모리를 기록한다.

plate당 DMSO 1개를 다섯 조건에 재사용한다. 기술 점검용으로 FID/KID나 생물학적 성능 평가를 하지 않는다. 생물학적 NPY 채널 순서는 미확정이다.

환경 재구성은 [Lightning 안내](https://studio.lightning.ai/docs/platform/build/ai-studio/modify-environment/)를 참고한다. PyTorch는 [공식 2.5.1 cu124 설치 안내](https://pytorch.org/get-started/previous-versions/)를 따르고 나머지는 requirements-model.txt를 설치한다. 공식 소스는 scripts/setup_sources.py, 가중치·embedding은 scripts/fetch_model_assets.py로 준비한다.

## 첫 GPU 파일럿 결과 (2026-11-30)

L4에서 10장 생성 완료. 순수 생성 합계 71.744초, 장당 약 7초. PyTorch 최대 할당 936758272 bytes, 최대 예약 960495616 bytes(전체 GPU 사용량과 다름). 60개 NPY 파일 모두 (96,96,5), 유한값 및 기록된 SHA256 일치 확인. 생성 uint8 10장 확인.

결과는 outputs/pilot12_first/에 있으며 Git에서 제외한다. 실행 기록은 pilot_generation_run.json, 파일 검증은 pilot_generation_validation.json에 보존한다. 생물학적 품질, 약물 효과 재현, 채널 의미 및 일반화 성능은 아직 평가하지 않았다. 기존 준비 단계 기록의 generation_run=false는 당시 상태다.

후속 CPU 비교: [분석 결과](comparison/FINDINGS.md), [재현 안내](comparison/README.md). 생물학적 품질은 아직 검증되지 않았다.

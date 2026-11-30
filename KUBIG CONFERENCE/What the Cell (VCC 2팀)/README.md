# CellFlux + JUMP — KUBIG Conference

현재 진행 중인 메인 프로젝트는 **CellFlux + JUMP**입니다.
A 역할은 JUMP 데이터 구성과 CellFlux 생성 파이프라인 준비를 담당합니다.

## 시작하기

- [CellFlux 작업 폴더와 실행 안내](cellflux_jump/README.md)
- [CPU 메타데이터 검증 결과](cellflux_jump/reports/metadata_audit.json)
- [평가 대상 100개 perturbation](cellflux_jump/reports/perturbations.csv)

현재는 공식 코드·설정 조사와 GPU 없이 가능한 데이터 점검까지 완료했습니다.
이미지 생성 및 GPU inference는 아직 실행하지 않았습니다.
전처리 이미지 일부의 입력 검증 후 GPU 파일럿 생성으로 진행합니다.

## 이전 프로젝트

이전 프로젝트의 5개 브랜치별 파일은 [archive/previous-project](archive/previous-project/README.md)에 보관했습니다.
각 브랜치의 파일 버전을 별도 폴더로 유지하며 원본 브랜치 이력도 보존합니다.
새로운 CellFlux 작업은 `cellflux_jump/`에서 진행합니다.

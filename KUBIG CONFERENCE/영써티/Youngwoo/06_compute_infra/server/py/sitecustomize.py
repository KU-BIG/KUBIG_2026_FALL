"""[P8b] 학교 서버(Linux) 전용. server/env_threads.sh 가 PYTHONPATH 에 이 폴더를 넣어, 모든 파이썬 프로세스(재현 확인의 하위 프로세스,
작업자 프로세스 포함)가 시작할 때 이 파일을 읽는다.

multiprocessing 시작 방식을 spawn 으로 고정한다. Windows(기준 컴퓨터·데스크톱)는 spawn 뿐이고 코드는 그 방식으로 검증했다.
Linux 기본인 fork 는 부모가 OpenMP·MKL 스레드를 띄운 뒤 자식을 만들면 자식이 멈출 수 있다. 계산 값에는 영향이 없다(시드가 회차마다
정해지고, 작업자는 같은 함수를 같은 인자로 돈다).
"""
import multiprocessing as _mp

try:
    _mp.set_start_method("spawn", force=True)
except Exception:  # noqa: BLE001
    pass

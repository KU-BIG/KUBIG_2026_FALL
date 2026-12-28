# [P8b] 학교 서버 잡의 스레드·프로세스 환경 (부속 결정 A6). 재현 확인(job_verify.sh)과 계산(job_us_dist.sh)이 이 파일 하나를 쓴다.
# 쓰는 법: source server/env_threads.sh [CPUS]   (CPUS = 잡 할당 코어 수, 기본 8)
#
# 목적: 컨테이너 안에서 nproc·os.cpu_count() 가 노드 전체(112)를 보고해도, 프로세스·스레드가 할당량(CPUS)을 넘게 뜨지 않게 한다.
#
# 정하는 것
#   PYTHON_CPU_COUNT=CPUS  Python 3.13 기능. os.cpu_count()·os.process_cpu_count() 가 CPUS 를 돌려준다.
#                          → ProcessPoolExecutor() 기본 크기(pipeline/run.py, 테스트), numba 기본 스레드 수, joblib/loky 의 코어 수.
#   OMP_THREAD_LIMIT=CPUS  OpenMP 스레드 상한 (MKL 의 intel-openmp, scikit-learn·numba 의 libgomp 모두).
#   MKL_DYNAMIC=TRUE       MKL 기본값을 명시 (기준 컴퓨터·데스크톱도 기본값 TRUE 로 돌았다).
#   PYTHONPATH=server/py   sitecustomize.py: multiprocessing 시작 방식을 spawn 으로 (Windows 와 같게. 아래).
#   MKL 스레드 수는 --threads-ref 가 정한다 (MKL_NUM_THREADS=6 요청. 재현 확인과 계산 모두).
#
# 일부러 정하지 않는 것 (지운다): OMP_NUM_THREADS, NUMBA_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, MKL_CBWR
#   verify_machine.py 는 테스트·재계산 하위 프로세스에 넘기는 환경에서 이 변수들을 지운다(ENV_KEYS). 여기서 정하면 재현 확인에서는
#   빠지고 계산에서만 남아 두 실행의 실제 설정이 달라진다. 그래서 둘 다 "정하지 않음"으로 같게 두고, 위의 지워지지 않는 변수
#   (PYTHON_CPU_COUNT, OMP_THREAD_LIMIT)로 상한을 건다. scikit-learn 의 OpenMP 스레드 수는 min(OpenMP 최대, loky 코어 수 = CPUS)
#   로 정해져 두 실행에서 같다.
#
# spawn: Linux 기본(fork)은 부모가 OpenMP·MKL 스레드를 띄운 뒤 자식을 만들어 멈출 수 있고, 이 코드는 Windows(spawn)에서 검증했다.

CPUS="${1:-${CPUS:-8}}"
case "$CPUS" in ''|*[!0-9]*) echo "env_threads.sh: CPUS 는 정수여야 한다 ($CPUS)" >&2; return 1 2>/dev/null || exit 1 ;; esac
export CPUS

_ENV_THREADS_WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHON_CPU_COUNT="$CPUS"
export OMP_THREAD_LIMIT="$CPUS"
export MKL_DYNAMIC=TRUE
unset OMP_NUM_THREADS NUMBA_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS MKL_CBWR P6_PIN1 P6_THREADS_REF P6_MKL_ONLY
export PYTHONPATH="$_ENV_THREADS_WORK/server/py"
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
export TZ=Asia/Seoul            # 로그 시각용 (Linux 는 Asia/Seoul 을 안다)
PY="${MR_PY:-$_ENV_THREADS_WORK/.condaenv/bin/python}"   # MR_PY: 시험용으로 다른 파이썬을 쓸 때만
export PY

env_threads_report() {
    echo "== 환경 ($(date '+%Y-%m-%d %H:%M:%S %Z')) =="
    echo "host $(hostname), nproc $(nproc), CPUS $CPUS"
    # [P8c] A7: 노드 확인용 CPU 정보 (재현 확인을 받은 노드와 CPU 모델이 같아야 판정 칸에 쓴다)
    if [ -r /proc/cpuinfo ]; then
        echo "  cpu model: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
        echo "  cpu sockets $(grep 'physical id' /proc/cpuinfo | sort -u | wc -l), logical $(grep -c '^processor' /proc/cpuinfo), avx512f $(grep -m1 -c 'avx512f' /proc/cpuinfo)"
    fi
    for v in NODE_NAME KUBERNETES_NODE_NAME MY_NODE_NAME HOST_IP; do
        if [ -n "${!v:-}" ]; then printf '  %s=%s\n' "$v" "${!v}"; fi
    done
    for v in PYTHON_CPU_COUNT OMP_THREAD_LIMIT MKL_DYNAMIC OMP_NUM_THREADS NUMBA_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS MKL_CBWR PYTHONPATH; do
        printf '  %s=%s\n' "$v" "${!v-<정하지 않음>}"
    done
    if [ -r /sys/fs/cgroup/cpu.max ]; then echo "  cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max)"; fi
    if [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then echo "  cgroup cfs_quota_us: $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"; fi
    if [ -r /sys/fs/cgroup/memory.max ]; then echo "  cgroup memory.max: $(cat /sys/fs/cgroup/memory.max)"; fi
    if [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then echo "  cgroup memory.limit: $(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)"; fi
    "$PY" - <<'PYEOF'
import os, multiprocessing as mp, platform
import numpy, threadpoolctl
print(f"  python {platform.python_version()}, numpy {numpy.__version__}, os.cpu_count {os.cpu_count()}, "
      f"process_cpu_count {os.process_cpu_count()}, start method {mp.get_start_method()}")
for x in threadpoolctl.threadpool_info():
    print(f"  threadpool {x.get('internal_api')} {x.get('num_threads')} {os.path.basename(x.get('filepath', ''))}")
PYEOF
}

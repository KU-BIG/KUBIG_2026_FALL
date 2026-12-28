#!/usr/bin/env bash
# [P8b] 학교 서버 준비 (인스턴스 터미널에서 한 번). 이미 된 단계는 건너뛴다. 다시 실행하면 저장소를 최신으로 받는다(git pull).
#   1) 폴더 /volume/marketregime/MR
#   2) 저장소 clone (폴더 이름 work). GitHub 개인 접근 토큰을 물어본다(화면에 안 보임, 파일·git 설정에 저장하지 않음)
#   3) 자료 zip 해시 확인 → 파이썬으로 풀기 (/volume/marketregime/MR)
#   4) conda 환경 work/.condaenv (prereg/env_v1/environment_linux.yml)
#   5) 입력 확인 (verify_inputs.py, p8_us_run.py inputs)
# 실행: bash /volume/marketregime/MR/work/server/setup_server.sh   (처음에는 README_server.md 2번의 명령 묶음으로 clone 한 뒤 실행)
set -euo pipefail

MR=/volume/marketregime/MR
WORK="$MR/work"
REPO=github.com/maple5795/market_regime.git
ZIP="$MR/market_regime_data_v1.zip"
ZIP_SHA=b4702703cdb88fd433ed224e1a0374a9d4bbff9abcc6f5140e414cae2aa9276c
CONDA=/opt/conda/bin/conda
BASEPY=/opt/conda/bin/python
export CONDA_PKGS_DIRS="$MR/conda_pkgs"          # 내려받은 패키지를 볼륨에 둔다 (인스턴스를 다시 만들어도 남음)
export TZ=Asia/Seoul

step() { printf '\n== %s ==\n' "$*"; }

git_with_token() {   # git_with_token <git 인자...> : 토큰을 이번 명령에만 쓴다 (http.extraHeader, 저장 안 함)
    local tok hdr    # 환경 변수 MR_GH_TOKEN 이 있으면 그것을 쓴다 (README 의 처음 명령이 한 번만 묻도록)
    if [ -n "${MR_GH_TOKEN:-}" ]; then tok="$MR_GH_TOKEN"; else
        read -rsp "GitHub 개인 접근 토큰 (붙여 넣고 Enter. 화면에 안 보인다): " tok; echo
    fi
    [ -n "$tok" ] || { echo "토큰이 비었다" >&2; return 1; }
    hdr="Authorization: Basic $(printf 'x-access-token:%s' "$tok" | base64 -w0)"
    git -c credential.helper= -c "http.https://github.com/.extraHeader=$hdr" "$@"
    local rc=$?
    unset tok hdr
    return $rc
}

step "1) 폴더"
mkdir -p "$MR" "$CONDA_PKGS_DIRS"
cd "$MR"
echo "$MR"

step "2) 저장소"
if [ -d "$WORK/.git" ]; then
    echo "이미 있다: $WORK — 최신으로 받는다 (git pull)"
    git_with_token -C "$WORK" pull --ff-only "https://$REPO" main
else
    git_with_token clone "https://$REPO" "$WORK"
fi
git -C "$WORK" log -1 --format='HEAD %h %ci %s'
if git -C "$WORK" config --get remote.origin.url | grep -q '@'; then
    echo "경고: remote URL 에 계정 정보가 들어 있다. 연구팀에 알린다." >&2
fi

step "3) 자료"
MARK="$MR/.data_v1_extracted"
if [ -f "$MARK" ] && [ "$(cat "$MARK")" = "$ZIP_SHA" ] && [ -f "$WORK/data/us/hks/hks_anomaly_map.csv" ]; then
    echo "이미 풀었다 (표시 파일 $MARK)"
else
    [ -f "$ZIP" ] || { echo "없다: $ZIP — VS Code 탐색기로 이 폴더에 끌어다 놓고 다시 실행한다 (README_server.md 2번)" >&2; exit 1; }
    got="$(sha256sum "$ZIP" | cut -d' ' -f1)"
    echo "SHA-256 $got"
    [ "$got" = "$ZIP_SHA" ] || { echo "해시가 다르다 (기대 $ZIP_SHA) — 멈춘다. 다시 받는다." >&2; exit 1; }
    "$BASEPY" - "$ZIP" "$MR" <<'PYEOF'
import sys, zipfile, os
z, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(z) as zf:
    names = zf.namelist()
    bad = [n for n in names if n.startswith("/") or ".." in n.split("/") or "\\" in n or ":" in n]
    if bad:
        sys.exit(f"zip 안에 받아들일 수 없는 경로: {bad[:5]}")
    zf.extractall(dest)
print(f"풀었다: 파일 {len(names)}개 → {dest}")
PYEOF
    echo "$ZIP_SHA" > "$MARK"
fi

step "4) conda 환경"
if [ -x "$WORK/.condaenv/bin/python" ]; then
    echo "이미 있다: $WORK/.condaenv"
else
    "$CONDA" --version
    "$CONDA" env create -p "$WORK/.condaenv" -f "$WORK/prereg/env_v1/environment_linux.yml"
fi
mkdir -p "$WORK/results/p8/logs"
"$CONDA" list -p "$WORK/.condaenv" --explicit --md5 > "$WORK/results/p8/logs/conda_explicit_linux64.txt"
echo "설치 목록: $WORK/results/p8/logs/conda_explicit_linux64.txt"
"$WORK/.condaenv/bin/python" -c "import sys, numpy, scipy, pandas, sklearn, statsmodels, numba, llvmlite, bottleneck; print(sys.version.split()[0], numpy.__version__, scipy.__version__, pandas.__version__, sklearn.__version__, statsmodels.__version__, numba.__version__, llvmlite.__version__, bottleneck.__version__)"
echo "(기대: 3.13.9 2.3.5 1.16.3 2.3.3 1.7.2 0.14.5 0.65.1 0.47.0 1.4.2)"

step "5) 입력 확인"
# shellcheck source=/dev/null
source "$WORK/server/env_threads.sh" 1
cd "$WORK"
"$PY" code/verify_inputs.py
"$PY" code/p8_us_run.py inputs
echo
echo "준비 끝. 다음: README_server.md 3번 (재현 확인 잡)."

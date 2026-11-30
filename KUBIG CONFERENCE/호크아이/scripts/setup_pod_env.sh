#!/usr/bin/env bash
# Install the run environment on the Pod's container disk (uv + Python 3.11.13 + requirements-lock.txt).
# Pod (Linux) only.
#
# Usage (from the repo checkout, every time a Pod is started):
#   bash scripts/setup_pod_env.sh
#   source /root/g2s_env.sh
#
# The container disk is wiped when a Pod is terminated, so run this on every new Pod.
# A second run on the same Pod reuses uv, Python and the venv, and only re-checks packages.
# The venv is synced to requirements-lock.txt exactly (extra packages are removed).
# The shared Volume venv (/workspace/venvs/g2s) is not read, changed or removed.
# No keys or credentials are written anywhere (H7).
#
# Spec: repo guide §4-1; decision_log 2026-11-29 (Volume venv import delays, container install test).
set -euo pipefail

# Pod values (same as repo guide §4-1). These are Pod setup paths, separate from the
# configs/paths.yaml keys that g2s/ code reads (H10).
PY_VERSION=3.11.13
VENV_DIR=/root/venv
UV_PYTHON_INSTALL_DIR=/root/uv-python
UV_CACHE_DIR=/root/uv-cache
ENV_FILE=/root/g2s_env.sh
HF_HOME=/workspace/cache/hf
export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
lock="$repo/requirements-lock.txt"
UV_BIN_DIR="$HOME/.local/bin"
export PATH="$UV_BIN_DIR:$PATH"

die() { echo "[setup] ERROR: $*" >&2; exit 1; }

step() {   # step <label> <function>: run and print the elapsed time
    local label="$1" t0
    shift
    t0=$(date +%s)
    "$@"
    echo "[setup] $label: $(( $(date +%s) - t0 ))s"
}

install_uv() {
    if command -v uv >/dev/null 2>&1; then
        echo "[setup] uv found: $(uv --version)"
        return
    fi
    command -v curl >/dev/null 2>&1 || die "curl not found; cannot install uv"
    # INSTALLER_NO_MODIFY_PATH: do not edit shell rc files; PATH is set in $ENV_FILE instead
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$UV_BIN_DIR" INSTALLER_NO_MODIFY_PATH=1 sh
    command -v uv >/dev/null 2>&1 || die "uv not on PATH after install ($UV_BIN_DIR)"
    echo "[setup] uv installed: $(uv --version)"
}

install_python() {
    uv python install "$PY_VERSION"
}

make_venv() {
    if [[ -x "$VENV_DIR/bin/python" ]]; then
        local have
        have="$("$VENV_DIR/bin/python" -c 'import platform; print(platform.python_version())')"
        [[ "$have" == "$PY_VERSION" ]] || die "$VENV_DIR has Python $have, expected $PY_VERSION (not removed; decide and remove it by hand)"
        echo "[setup] venv exists: $VENV_DIR (Python $have)"
        return
    fi
    uv venv "$VENV_DIR" --python "$PY_VERSION"
}

sync_packages() {
    [[ -f "$lock" ]] || die "lock file not found: $lock"
    uv pip sync --python "$VENV_DIR/bin/python" "$lock"
}

write_env_file() {
    local tmp="$ENV_FILE.tmp"
    cat > "$tmp" <<EOF
# Written by scripts/setup_pod_env.sh. Use: source $ENV_FILE
source "$VENV_DIR/bin/activate"
export PATH="\$HOME/.local/bin:\$PATH"
export HF_HOME="$HF_HOME"
export NO_ALBUMENTATIONS_UPDATE=1
EOF
    mv "$tmp" "$ENV_FILE"
    echo "[setup] wrote $ENV_FILE"
}

check_env() {
    "$VENV_DIR/bin/python" - <<'EOF'
import platform

import torch

print("python", platform.python_version())
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
EOF
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -L
    else
        echo "[setup] nvidia-smi not found (no GPU): skipped"
    fi
}

t_start=$(date +%s)
step "uv" install_uv
step "python $PY_VERSION" install_python
step "venv" make_venv
step "packages (uv pip sync)" sync_packages
step "env file" write_env_file
step "check" check_env
echo "[setup] total: $(( $(date +%s) - t_start ))s. Next: source $ENV_FILE"

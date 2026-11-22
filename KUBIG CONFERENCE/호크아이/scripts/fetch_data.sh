#!/usr/bin/env bash
# Download raw MMLandmarks tars (MD5 check, resume). Pod (Linux) only.
#
# Usage:
#   bash scripts/fetch_data.sh <split> <modality>
#   split    = train | query | index
#   modality = ground | satellite
# Example:
#   bash scripts/fetch_data.sh train ground
#
# Downloads go to raw_tmp from configs/paths.yaml.
# Spec: repo guide §4-2; guide_data §3 (streaming).
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/fetch_data.sh <split> <modality> [--paths FILE] [--check-source]" >&2
    exit 2
fi
split="$1"
modality="$2"
shift 2
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
exec python scripts/prepare_data.py --split "$split" --modality "$modality" "$@" --fetch-only

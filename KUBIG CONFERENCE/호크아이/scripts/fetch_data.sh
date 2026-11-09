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
echo "not implemented" >&2; exit 1

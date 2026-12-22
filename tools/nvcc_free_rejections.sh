#!/usr/bin/env bash
# Exercise build policy with the same environment as nvcc-free compat.
set -euo pipefail
work=$(mktemp -d "${TMPDIR:-/tmp}/tritium-rejections.XXXXXXXX")
trap '/usr/bin/rm -rf -- "$work"' EXIT
reject() {
  local mode=$1 message=$2
  shift 2
  if timeout 150 env "$@" bash tools/nvcc_free.sh "$mode" >"$work/result" 2>&1; then
    echo "unexpected success for $message" >&2
    exit 1
  fi
  grep -F "$message" "$work/result" || { tail -n 12 "$work/result" >&2; exit 1; }
}
reject compat "check-only builds cannot pass" TRITIUM_CHECK_ONLY=1
reject compat "NVCC-free gate blocked by kernels/tq2_0_add.cu" -u TRITIUM_TQ_OXIDE_PTX
reject compat "unrecognized decode ABI" TRITIUM_DECODE_COMPAT_PTX="$TRITIUM_EAT_OXIDE_PTX"
reject compat "unrecognized eat ABI" TRITIUM_EAT_OXIDE_PTX="$TRITIUM_QTEA_OXIDE_PTX"
reject rust "NVCC-free gate blocked by kernels/decode.cu" -u TRITIUM_GENERAL_OXIDE_PTX
reject rust "unrecognized decode ABI" TRITIUM_GENERAL_OXIDE_PTX="$TRITIUM_EAT_OXIDE_PTX"

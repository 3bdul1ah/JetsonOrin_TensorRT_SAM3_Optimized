#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JETSON_DIR="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)"

result="${1:-${JETSON_DIR}/output/result.json}"
output_name="$(basename -- "${2:-overlay.png}")"
[[ "${output_name,,}" == *.png ]] || output_name="${output_name}.png"
output="${JETSON_DIR}/output/${output_name}"
index="${3:-0}"

command -v jq >/dev/null 2>&1 || {
  echo "error: jq is required" >&2
  exit 1
}
command -v base64 >/dev/null 2>&1 || {
  echo "error: base64 is required" >&2
  exit 1
}
if [[ ! -r "${result}" ]]; then
  echo "error: result JSON does not exist or is not readable: ${result}" >&2
  exit 1
fi
if [[ ! "${index}" =~ ^[0-9]+$ ]]; then
  echo "error: detection index must be a non-negative integer" >&2
  exit 1
fi

count="$(jq -er '.count' "${result}")"
if (( index >= count )); then
  echo "error: detection index ${index} is unavailable; result count is ${count}" >&2
  exit 1
fi

mkdir -p -- "${JETSON_DIR}/output"

temporary="$(mktemp "${output}.tmp.XXXXXX")"
trap 'rm -f -- "${temporary}"' EXIT

jq -er --argjson index "${index}" \
  '.masks_png_base64[$index]' "${result}" |
  base64 --decode >"${temporary}"

mv -- "${temporary}" "${output}"
trap - EXIT
printf 'Overlay image saved: %s\n' "${output}"

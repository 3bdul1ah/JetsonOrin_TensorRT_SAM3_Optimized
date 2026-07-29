#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JETSON_DIR="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)"
API_URL="${ESAM3_API_URL:-http://127.0.0.1:${HOST_PORT:-8080}}"

image="${1:-${JETSON_DIR}/input/sample.jpg}"
prompt="${2:-dog}"
confidence="${3:-0.5}"
output_name="$(basename -- "${4:-result.json}")"
[[ "${output_name,,}" == *.json ]] || output_name="${output_name}.json"
output="${JETSON_DIR}/output/${output_name}"

if [[ "${image}" != /* && -f "${JETSON_DIR}/${image}" ]]; then
  image="${JETSON_DIR}/${image}"
fi
if [[ ! -r "${image}" ]]; then
  echo "error: image does not exist or is not readable: ${image}" >&2
  echo "usage: $0 [IMAGE] [PROMPT] [CONFIDENCE] [RESULT_JSON]" >&2
  exit 1
fi
if [[ -z "${prompt// }" ]]; then
  echo "error: prompt must not be blank" >&2
  exit 1
fi

"${SCRIPT_DIR}/health.sh" >/dev/null

mkdir -p -- "${JETSON_DIR}/output"

temporary="$(mktemp "${output}.tmp.XXXXXX")"
trap 'rm -f -- "${temporary}"' EXIT

curl --fail-with-body --silent --show-error --max-time 300 \
  -X POST "${API_URL}/v1/segment" \
  -F "image=@${image}" \
  -F "prompt=${prompt}" \
  -F "confidence=${confidence}" \
  -F "include_masks=true" \
  -o "${temporary}"

mv -- "${temporary}" "${output}"
trap - EXIT

printf 'Detection saved: %s\n' "${output}"
if command -v jq >/dev/null 2>&1; then
  jq '{count, scores, boxes_xyxy, timing_ms}' "${output}"
fi

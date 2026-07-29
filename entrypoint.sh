#!/usr/bin/env bash
set -Eeuo pipefail

umask 027

is_true() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

mkdir -p \
  "${ENGINE_CACHE_ROOT:-/engines}" \
  "${ENGINE_CACHE_ROOT:-/engines}/.tmp"

command_name="${1:-serve}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "${command_name}" in
  serve)
    python /app/runtime_config.py
    if [[ "${ESAM3_PRECISION:-fp16}" == "int8" ]] \
      && is_true "${AUTO_CALIBRATE_INT8:-0}"; then
      python /app/calibrate_int8.py --if-needed
    fi
    if is_true "${AUTO_BUILD_ENGINES:-1}"; then
      python /app/generate_engines.py --if-needed
    fi
    exec uvicorn service:app \
      --app-dir /app \
      --host 0.0.0.0 \
      --port 8080 \
      --workers 1 \
      --log-config /app/config/logging.json \
      "$@"
    ;;
  build-engines)
    exec python /app/generate_engines.py "$@"
    ;;
  calibrate-int8)
    exec python /app/calibrate_int8.py "$@"
    ;;
  infer)
    exec python /app/infer.py "$@"
    ;;
  doctor)
    exec python /app/runtime_config.py "$@"
    ;;
  *)
    exec "${command_name}" "$@"
    ;;
esac

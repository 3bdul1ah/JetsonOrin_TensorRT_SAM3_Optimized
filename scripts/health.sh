#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JETSON_DIR="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_FILE="${JETSON_DIR}/docker-compose.yml"
API_URL="${ESAM3_API_URL:-http://127.0.0.1:${HOST_PORT:-8080}}"

command -v docker >/dev/null 2>&1 || {
  echo "error: docker is not installed" >&2
  exit 1
}
command -v curl >/dev/null 2>&1 || {
  echo "error: curl is not installed" >&2
  exit 1
}

docker compose -f "${COMPOSE_FILE}" config --quiet

container_id="$(docker compose -f "${COMPOSE_FILE}" ps -q efficientsam3)"
if [[ -z "${container_id}" ]] ||
   [[ "$(docker inspect --format '{{.State.Running}}' "${container_id}")" != "true" ]]; then
  echo "error: Jetson API container is not running" >&2
  echo "start it with: docker compose -f ${COMPOSE_FILE} up -d --build efficientsam3" >&2
  exit 1
fi

response="$(curl --fail --silent --show-error --max-time 10 \
  "${API_URL}/health/ready")"
printf 'Jetson API ready at %s\n%s\n' "${API_URL}" "${response}"

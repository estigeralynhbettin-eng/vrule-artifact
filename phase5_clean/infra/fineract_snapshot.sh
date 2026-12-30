#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.fineract.yml"
PROJECT_NAME="${FINERACT_COMPOSE_PROJECT:-phase5_fineract}"
SNAPSHOT_DIR="${SCRIPT_DIR}/snapshots"
DB_CONTAINER="phase5-fineract-db"
APP_CONTAINER="phase5-fineract-app"
FINERACT_URL="${FINERACT_URL:-https://127.0.0.1:8443}"
PG_SUPERUSER="root"
PG_APPUSER="postgres"

mkdir -p "${SNAPSHOT_DIR}"

compose() {
  docker compose -p "${PROJECT_NAME}" -f "${COMPOSE_FILE}" "$@"
}

wait_ready() {
  local max_wait="${1:-180}"
  local start_ts
  start_ts="$(date +%s)"
  echo "[fineract_snapshot] Waiting for Apache Fineract at ${FINERACT_URL} (timeout=${max_wait}s)..."
  while true; do
    if curl -skf -u "mifos:password" -H "Fineract-Platform-TenantId: default" \
        "${FINERACT_URL}/fineract-provider/api/v1/offices" >/dev/null 2>&1; then
      local elapsed=$(( $(date +%s) - start_ts ))
      echo "[fineract_snapshot] Fineract API READY in ${elapsed}s."
      return 0
    fi
    local now_ts
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= max_wait )); then
      echo "[fineract_snapshot] ERROR: Fineract did not become ready within ${max_wait}s." >&2
      docker logs --tail 40 "${APP_CONTAINER}" >&2 || true
      return 1
    fi
    sleep 2
  done
}

cmd_start() {
  compose up -d
  wait_ready "${1:-180}"
}

cmd_stop() {
  compose stop
  echo "[fineract_snapshot] Containers stopped cleanly (volume preserved for fast restart)."
}

cmd_down() {
  compose down -v
  echo "[fineract_snapshot] Containers and volumes removed."
}

cmd_status() {
  compose ps
  if curl -skf -u "mifos:password" -H "Fineract-Platform-TenantId: default" \
      "${FINERACT_URL}/fineract-provider/api/v1/offices" >/dev/null 2>&1; then
    echo "[fineract_snapshot] API_HEALTH=READY"
  else
    echo "[fineract_snapshot] API_HEALTH=UNAVAILABLE"
  fi
}

cmd_dump() {
  local label="${1:-golden}"
  local tenants_dump="${SNAPSHOT_DIR}/${label}_fineract_tenants.dump"
  local default_dump="${SNAPSHOT_DIR}/${label}_fineract_default.dump"
  echo "[fineract_snapshot] Dumping PostgreSQL golden snapshot (${label})..."
  docker exec "${DB_CONTAINER}" pg_dump -U "${PG_SUPERUSER}" -Fc fineract_tenants > "${tenants_dump}"
  docker exec "${DB_CONTAINER}" pg_dump -U "${PG_SUPERUSER}" -Fc fineract_default > "${default_dump}"
  local t_size d_size t_sha d_sha
  t_size="$(wc -c < "${tenants_dump}")"
  d_size="$(wc -c < "${default_dump}")"
  t_sha="$(sha256sum "${tenants_dump}" | awk '{print $1}')"
  d_sha="$(sha256sum "${default_dump}" | awk '{print $1}')"
  cat > "${SNAPSHOT_DIR}/${label}_snapshot_meta.json" <<EOF
{
  "label": "${label}",
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "fineract_image": "${FINERACT_IMAGE:-ec/fineract:1.14.0}",
  "tenants_dump": "${label}_fineract_tenants.dump",
  "tenants_bytes": ${t_size},
  "tenants_sha256": "${t_sha}",
  "default_dump": "${label}_fineract_default.dump",
  "default_bytes": ${d_size},
  "default_sha256": "${d_sha}"
}
EOF
  echo "[fineract_snapshot] Snapshot saved: tenants=${t_size}B (${t_sha:0:12}), default=${d_size}B (${d_sha:0:12})"
}

cmd_restore() {
  local label="${1:-golden}"
  local tenants_dump="${SNAPSHOT_DIR}/${label}_fineract_tenants.dump"
  local default_dump="${SNAPSHOT_DIR}/${label}_fineract_default.dump"
  if [[ ! -f "${tenants_dump}" || ! -f "${default_dump}" ]]; then
    echo "[fineract_snapshot] ERROR: Snapshot files for '${label}' not found in ${SNAPSHOT_DIR}" >&2
    return 1
  fi
  local t0
  t0="$(date +%s)"
  echo "[fineract_snapshot] Stopping Fineract app container for clean DB restore..."
  compose up -d db
  compose stop fineract || true

  echo "[fineract_snapshot] Recreating fineract_tenants and fineract_default..."
  docker exec -i "${DB_CONTAINER}" psql -U "${PG_SUPERUSER}" -d postgres -v ON_ERROR_STOP=1 <<'SQL'
SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname IN ('fineract_tenants', 'fineract_default') AND pid <> pg_backend_pid();
DROP DATABASE IF EXISTS fineract_tenants;
DROP DATABASE IF EXISTS fineract_default;
CREATE DATABASE fineract_tenants OWNER postgres;
CREATE DATABASE fineract_default OWNER postgres;
GRANT ALL PRIVILEGES ON DATABASE fineract_tenants TO postgres;
GRANT ALL PRIVILEGES ON DATABASE fineract_default TO postgres;
SQL

  echo "[fineract_snapshot] Restoring pg_dump archives (${label})..."
  docker exec -i "${DB_CONTAINER}" pg_restore -U "${PG_SUPERUSER}" -d fineract_tenants --no-owner --role="${PG_APPUSER}" < "${tenants_dump}"
  docker exec -i "${DB_CONTAINER}" pg_restore -U "${PG_SUPERUSER}" -d fineract_default --no-owner --role="${PG_APPUSER}" < "${default_dump}"

  echo "[fineract_snapshot] Starting Fineract app container..."
  compose start fineract
  wait_ready 120
  local elapsed=$(( $(date +%s) - t0 ))
  echo "[fineract_snapshot] Restore + Fineract ready completed in ${elapsed}s."
}

ACTION="${1:-status}"
shift || true

case "${ACTION}" in
  start)   cmd_start "$@" ;;
  stop)    cmd_stop "$@" ;;
  down)    cmd_down "$@" ;;
  status)  cmd_status "$@" ;;
  wait)    wait_ready "$@" ;;
  dump)    cmd_dump "$@" ;;
  restore) cmd_restore "$@" ;;
  *)
    echo "Usage: $0 {start|stop|down|status|wait|dump [label]|restore [label]}" >&2
    exit 2
    ;;
esac

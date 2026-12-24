# Sourced by the scripts next to it: paths, compose, and a private temporary folder.
set -euo pipefail
umask 077 # a dump holds e-mail addresses and password hashes
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

dc() { docker compose --env-file .env -f infra/compose/compose.yml "$@"; }

# BACKUP_PYTHON="uv run python" uses the source tree instead of the api image.
transport() {
  if [[ -n "${BACKUP_PYTHON:-}" ]]; then
    $BACKUP_PYTHON -m birdsound_db.backup "$@"
  else
    dc run --rm --no-deps -T api python -m birdsound_db.backup "$@"
  fi
}

work="$(mktemp -d)"

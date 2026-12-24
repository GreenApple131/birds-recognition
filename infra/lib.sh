# shellcheck shell=bash
# Sourced by the scripts in infra/*/: paths, compose, and a private temporary folder.
set -euo pipefail
umask 077 # a dump holds e-mail addresses and password hashes
cd "$(dirname "${BASH_SOURCE[0]}")/.."

compose_files=(-f infra/compose/compose.yml)
# On the server .env has the domain of the site; COMPOSE_EXTRA is one more file, for tests.
if grep -q '^SITE_ADDRESS=.' .env; then compose_files+=(-f infra/compose/compose.prod.yml); fi
if [[ -n "${COMPOSE_EXTRA:-}" ]]; then compose_files+=(-f "$COMPOSE_EXTRA"); fi

dc() { docker compose --env-file .env "${compose_files[@]}" "$@"; }

# BACKUP_PYTHON="uv run python" uses the source tree instead of the api image.
transport() {
  if [[ -n "${BACKUP_PYTHON:-}" ]]; then
    $BACKUP_PYTHON -m birdsound_db.backup "$@"
  else
    dc run --rm --no-deps -T api python -m birdsound_db.backup "$@"
  fi
}

work="$(mktemp -d)" # removed at the end, however the script ends
trap 'rm -rf "$work"' EXIT

#!/usr/bin/env bash
# A backup that nobody has restored is a hope. This restores one into an empty throw-away
# Postgres and prints the rows per table: infra/backup/restore_check.sh [key], the newest by default.
# shellcheck source=infra/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib.sh"
name="birdsound-restore-$$"
trap 'docker rm -f "$name" > /dev/null 2>&1; rm -rf "$work"' EXIT

transport get "$@" > "$work/dump"
started=$SECONDS
image="$(dc config --images postgres)"
docker run -d --name "$name" -e POSTGRES_HOST_AUTH_METHOD=trust --network none "$image" > /dev/null
# over TCP: while the image initialises itself, the server answers on the socket only
until docker exec "$name" pg_isready -q -h 127.0.0.1 -U postgres; do sleep 1; done
docker exec -i "$name" pg_restore -U postgres -d postgres --no-owner --exit-on-error < "$work/dump"
docker exec -i "$name" psql -U postgres -At -F ' ' -v ON_ERROR_STOP=1 << 'SQL' | tee "$work/rows"
SELECT table_name, (xpath('/row/n/text()', query_to_xml(
  format('SELECT count(*) AS n FROM %I', table_name), false, true, '')))[1]::text
FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name;
SQL
grep -q '^alembic_version 1$' "$work/rows" || { echo "no schema in this backup" >&2; exit 1; }
echo "restored in $((SECONDS - started)) s"

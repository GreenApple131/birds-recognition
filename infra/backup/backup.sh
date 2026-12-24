#!/usr/bin/env bash
# Dump the database into the backup bucket. Nightly on the server, `make backup` by hand.
# shellcheck source=infra/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib.sh"

# A file first, not a pipe into the storage: a dump that broke off half way must not be stored.
# shellcheck disable=SC2016 # the variables belong to the container, not to this shell
dc exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB"' > "$work/dump"
dc exec -T postgres pg_restore --list < "$work/dump" > /dev/null
key="$(transport put < "$work/dump")"
echo "stored $key ($(wc -c < "$work/dump" | tr -d ' ') bytes)"

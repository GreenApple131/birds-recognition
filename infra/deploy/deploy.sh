#!/usr/bin/env bash
# Bring the server to a released version: infra/deploy/deploy.sh v1.2.0
# Runs on the server, in a checkout of that tag; .env holds the production values.
# To go back, run it with the previous version (migrations stay compatible with it).
# shellcheck source=infra/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib.sh"

version="${1:?which version? e.g. v1.2.0}"
export IMAGE_TAG="$version" # beats the value in .env, which is still the previous version

echo "== images of $version"
[[ -n "${SKIP_PULL:-}" ]] || dc pull --quiet api worker

if [[ -n "$(dc ps --status running --quiet postgres)" ]]; then
  echo "== backup before the migration"
  infra/backup/backup.sh
fi

echo "== migrate, api, beat, caddy"
dc up --detach --wait --wait-timeout 180 postgres redis
dc run --rm migrate
dc up --detach --no-deps --wait --wait-timeout 120 api beat
dc up --detach --no-deps --wait --wait-timeout 60 caddy

# The new worker first, then the old one: SIGTERM lets it finish the analysis it is busy with
# (stop_grace_period), and new tasks already go to the other one.
echo "== worker"
old="$(dc ps --quiet worker)"
if [[ -n "$old" ]]; then
  dc up --detach --no-deps --no-recreate --scale worker=2 --wait --wait-timeout 180 worker
  # shellcheck disable=SC2086 # one id per word
  docker stop $old > /dev/null
  # shellcheck disable=SC2086
  docker rm $old > /dev/null
else
  dc up --detach --no-deps --wait --wait-timeout 180 worker
fi

echo "== check"
if ! curl --fail --silent --show-error --retry 5 --retry-all-errors http://127.0.0.1:8000/ready; then
  # the very first installation: everything works, but nobody has registered a model yet
  missing="$(curl --silent http://127.0.0.1:8000/ready |
    python3 -c 'import json, sys; print(*[k for k, v in json.load(sys.stdin)["checks"].items() if not v])')"
  [[ "$missing" == "model" ]] || { echo "not ready: $missing" >&2; exit 1; }
  echo "no model yet: docs/10-ops-and-deploy.md, the first installation"
fi
echo
# from now on every other command (cron, backups, a restart by hand) uses this version
sed -i.old "s/^IMAGE_TAG=.*/IMAGE_TAG=$version/" .env && rm .env.old
echo "== $version is running"
docker image prune --force --all --filter "until=168h" > /dev/null

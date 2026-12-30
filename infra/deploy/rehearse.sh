#!/usr/bin/env bash
# Rehearsal of a deploy (P8-T5), for CI: install one "version", keep the worker busy, deploy the
# next one. Every analysis that was under way or waiting must end as "done".
# Needs the images birdsound-{api,worker}:ci and an .env with SITE_ADDRESS (see ci.yml): it
# replaces whatever the compose project runs, so do not start it next to your own stack.
# shellcheck source=infra/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib.sh"
[[ -n "${CI:-}" ]] || { echo "this is for CI, it would replace the running stack" >&2; exit 1; }
export SKIP_PULL=1 COMPOSE_EXTRA=infra/deploy/rehearsal.yml
compose_files+=(-f "$COMPOSE_EXTRA")

for app in api worker; do
  for version in v0.0.1 v0.0.2; do
    docker tag "birdsound-$app:ci" "ghcr.io/greenapple131/birdsound-$app:$version"
  done
done

echo "== first installation"
IMAGE_TAG=v0.0.1 dc up --detach --wait s3
IMAGE_TAG=v0.0.1 dc run --rm s3-init
infra/deploy/deploy.sh v0.0.1
uv run python -m birdsound_ml.export.register ml/models/dummy-0.0.1 --default

echo "== recordings of ten minutes"
ffmpeg -v error -f lavfi -i "sine=frequency=4000:duration=590" -b:a 64k "$work/long.mp3"
ids=()
for _ in 1 2 3 4 5 6; do
  ids+=("$(curl -fsS -F "file=@$work/long.mp3" http://127.0.0.1:8000/api/v1/recordings | python3 -c 'import json, sys; print(json.load(sys.stdin)["analysis_id"])')")
done

infra/deploy/deploy.sh v0.0.2

states() {
  for id in "${ids[@]}"; do
    curl -fsS "http://127.0.0.1:8000/api/v1/analyses/$id" | python3 -c 'import json, sys; print(json.load(sys.stdin)["status"])'
  done | sort | uniq -c | xargs
}
echo "== right after the deploy: $(states)"
for _ in $(seq 60); do
  [[ "$(states)" == "6 done" ]] && break
  sleep 2
done
echo "== at the end: $(states)"
[[ "$(states)" == "6 done" ]]

running="$(docker ps --filter "label=com.docker.compose.service=worker" --format '{{.Image}}')"
echo "== worker: $running"
[[ "$running" == "ghcr.io/greenapple131/birdsound-worker:v0.0.2" ]]
curl -fsSk --resolve localhost:8443:127.0.0.1 -o /dev/null https://localhost:8443/
echo "== rehearsal passed"

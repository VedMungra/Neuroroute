#!/usr/bin/env bash
# Build and start (or update) NeuroRoute on the server, then load the passage index.
# Run from the repository root on the VM:  bash deploy/up.sh
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || { echo "missing .env: copy it first (deploy/azure.md)"; exit 1; }
domain=$(grep -E '^DOMAIN=' .env | tail -1 | cut -d= -f2- | sed 's/#.*//' | tr -d ' "'"'")
case "$domain" in
  "" | localhost | 127.0.0.1)
    echo "DOMAIN in .env is '${domain:-empty}': set it to the VM's DNS name (deploy/azure.md, step 4)"
    exit 1 ;;
esac
sha256sum -c models/frozen.sha256

compose="docker compose -f docker-compose.yml -f docker-compose.prod.yml"
git pull --ff-only
$compose up -d --build

echo "waiting for the API..."
for _ in $(seq 1 60); do
  $compose exec -T api python -c \
    "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    >/dev/null 2>&1 && break
  sleep 2
done

# The passage index lives in the qdrant volume; load it once, or again with --reindex.
count=$($compose exec -T api python -c \
  "import json, urllib.request; print(json.load(urllib.request.urlopen(
  'http://qdrant:6333/collections/squad_passages'))['result']['points_count'])" 2>/dev/null || echo 0)
if [ "${1:-}" = "--reindex" ] || [ "$count" = "0" ]; then
  # Embeds in small batches (tools/retrieval.py), so it fits the API's 1.5 GB limit.
  echo "loading the passages into Qdrant: about 4 minutes on 2 CPUs, silent until done..."
  $compose run --rm -v "$PWD/data:/app/data:ro" api \
    uv run --no-sync python -m neuroroute.tools.load_index
fi

$compose ps
echo "open https://$domain"

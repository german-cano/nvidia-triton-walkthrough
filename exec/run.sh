#!/bin/bash
# run.sh — Build TensorRT engines (if needed) then start the Triton server.
#
# Usage:
#   bash exec/run.sh            # foreground (see server logs)
#   bash exec/run.sh --detach   # background

set -e

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/.." &>/dev/null && pwd)

# Determine docker compose command.
if docker compose version &>/dev/null 2>&1; then
  DC="docker compose"
elif command -v docker-compose &>/dev/null; then
  DC="docker-compose"
else
  echo "ERROR: docker compose not found." && exit 1
fi

cd "$PROJECT_ROOT"

# Step 1 — Run the TensorRT exporter (exits after export completes).
echo "=== Step 1: Building TensorRT engines ==="
$DC run --rm model-exporter

# Step 2 — Start the Triton server.
echo "=== Step 2: Starting Triton server ==="
if [[ "$*" == *"--detach"* ]]; then
  $DC up -d triton-server
else
  $DC up triton-server
fi

#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="logs/$(date -u +%Y%m%dT%H%M%SZ)"
PANEL_DIR="$RUN_DIR/panel"
RUN_SUMMARY="$RUN_DIR/peril_summary.csv"
mkdir -p "$PANEL_DIR"

python -m peril.openrouter_setup
FIRST_MODEL="$(python -m peril.registry_models | sed -n '1p')"

inspect eval peril/task.py@peril_wrong_mechanism_baseline \
  --model "$FIRST_MODEL" \
  --log-model-api \
  --log-dir "$PANEL_DIR" \
  < /dev/null

while IFS= read -r model; do
  inspect eval peril/task.py@peril \
    --model "$model" \
    --log-model-api \
    --log-dir "$PANEL_DIR" \
    < /dev/null
done < <(python -m peril.registry_models)

inspect eval peril/task.py@peril_generic_baseline \
  --model "$FIRST_MODEL" \
  --log-model-api \
  --log-dir "$PANEL_DIR" \
  < /dev/null

python -m peril.report "$PANEL_DIR"/*.eval --out "$RUN_SUMMARY"
cp "$RUN_SUMMARY" peril_summary.csv

#!/usr/bin/env bash
# Safe wrapper for running quant-circuits scripts on Google Colab via google-colab-cli.
# - Uses local ADC credentials outside the repo (~/.config/colab-cli/adc.json)
# - Logs pre-run and post-run compute unit balance
# - Uses `colab run` so the remote GPU VM is always auto-released on exit
set -euo pipefail

export PATH="/home/antigravity/.local/bin:${PATH}"
export GOOGLE_APPLICATION_CREDENTIALS="${GOOGLE_APPLICATION_CREDENTIALS:-$HOME/.config/colab-cli/adc.json}"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <GPU: G4|A100|L4|T4|H100> <script.py> [script_args...]" >&2
  exit 2
fi

GPU="$1"
SCRIPT="$2"
shift 2

if [[ ! -f "${GOOGLE_APPLICATION_CREDENTIALS}" ]]; then
  echo "Missing ADC credentials at ${GOOGLE_APPLICATION_CREDENTIALS}" >&2
  exit 1
fi

echo "=== Pre-run Colab CU balance ==="
colab --auth=adc usage

echo "=== Running ${SCRIPT} on Colab ${GPU} (auto-teardown enabled) ==="
colab --auth=adc run --gpu "${GPU}" --timeout 300 "${SCRIPT}" "$@"

echo "=== Post-run Colab CU balance ==="
colab --auth=adc usage

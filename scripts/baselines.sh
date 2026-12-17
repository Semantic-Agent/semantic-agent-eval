#!/usr/bin/env bash
# Answer every set in items/ without a model, as far as that can be done. Costs nothing.
#
#     scripts/baselines.sh            six runs side by side
#     scripts/baselines.sh 2          two

set -euo pipefail
cd "$(dirname "$0")/.."

for set in items/*/; do
    uv run semantic-agent-eval baseline "$set" --jobs "${1:-6}" | tail -n 1
done

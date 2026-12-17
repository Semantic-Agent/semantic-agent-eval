#!/usr/bin/env bash
# Score every answer there is, and write the tables:
#
#     results/overview.md                  does it work? Yes, partly or no, for every task
#     results/SET/report.md, scores.tsv    how well, for each set
#     results/summary.md                   the overview, and the first table of each set

set -euo pipefail
cd "$(dirname "$0")/.."

tables="$(mktemp)"
trap 'rm -f "$tables"' EXIT
for results in results/*/; do
    uv run semantic-agent-eval report "$results" > /dev/null
    {
        echo
        echo "## $(basename "$results")"
        echo
        grep -m 1 -A 20 "^| System" "$results/report.md" | sed '/^$/,$d'
    } >> "$tables"
done
uv run semantic-agent-eval overview > /dev/null
{
    cat results/overview.md
    echo
    echo "# How well"
    cat "$tables"
} > results/summary.md
cat results/overview.md
echo "The tables with the scores: results/summary.md"

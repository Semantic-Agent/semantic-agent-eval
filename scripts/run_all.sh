#!/usr/bin/env bash
# Answer every set in items/ with a model. THIS COSTS MONEY, or uses your plan.
#
#     scripts/run_all.sh haiku --of-each 1          does it work? One item of every kind
#     scripts/run_all.sh claude --repeats 3         everything, three times
#     scripts/run_all.sh claude --jobs 4            four runs side by side
#
# The first word is a model of config/models.toml. What follows goes to every
# "semantic-agent-eval run". It says first how many runs there will be, and asks once. It can be
# stopped with Ctrl-C and started again with the same words: what is done is passed over.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
    echo "Say which model: scripts/run_all.sh MODEL [options of 'semantic-agent-eval run']" >&2
    exit 1
fi
model="$1"
shift

sets=()
for set in items/*/; do
    # The tasks "review" and "export" ask no model: scripts/baselines.sh does them.
    grep -qE '"task": "(review|export)"' "$set/set.json" || sets+=("$set")
done
if [ ${#sets[@]} -eq 0 ]; then
    echo "There are no sets in items/. Make them first: scripts/make_sets.sh" >&2
    exit 1
fi

uv run semantic-agent-eval check --model "$model"
echo
total=0
for set in "${sets[@]}"; do
    line="$(uv run semantic-agent-eval run "$set" --model "$model" "$@" --dry-run | head -n 1)"
    echo "$line"
    open="$(sed -E 's/.*: ([0-9]+) runs to do.*/\1/' <<<"$line")"
    total=$((total + open))
done
echo
read -r -p "$total runs with '$model', in all. Go on? [y]es / [n]o: " answer
if [ "$answer" != "y" ] && [ "$answer" != "yes" ]; then
    echo "Nothing was sent."
    exit 0
fi

for set in "${sets[@]}"; do
    uv run semantic-agent-eval run "$set" --model "$model" "$@" --yes
done
echo "Next: scripts/reports.sh"

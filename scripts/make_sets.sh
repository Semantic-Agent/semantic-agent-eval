#!/usr/bin/env bash
# Make the standard sets of items, for every task. No model is asked.
#
#     scripts/make_sets.sh            with seed 1
#     scripts/make_sets.sh 2          with seed 2: other items of the same kinds
#
# A set that is there already is left as it is. Sets from CIDOC-CRM are made only if the
# settings say where it is (config/eval.local.toml).

set -euo pipefail
cd "$(dirname "$0")/.."
seed="${1:-1}"

make() {
    # A set that is there already, or an ontology that is not, must not stop the rest.
    local said
    said="$(uv run semantic-agent-eval make "$@" --seed "$seed" 2>&1 || true)"
    case "$said" in
        *"is there already"*) echo "There already: $*" ;;
        *) grep -m 1 -E "^(Made|Error)" <<< "$said" ;;
    esac
}

# Functions
make placement  --count 20
make placement  --count 20 --names plain
make placement  --count 15 --source pizza
make completion --count 30
make completion --count 30 --source pizza
make matching   --count 5
make matching   --count 5  --names plain
make editing    --count 21
make review     --count 30
make thesaurus  --count 5
make relations  --count 4
make handover   --count 2  --names plain
make export     --count 10
make control    --count 8
make records    --count 6

# Use cases
make quality    --count 5
make labels     --count 8  --source pizza --language pt
make memory     --count 15
make nightly    --count 3
make definitions --count 4
make retiring   --count 4
make release    --count 3
make languages  --count 3  --source pizza --language pt
make upkeep     --count 2
make requirements --count 3
make reuse      --count 3

# Downstream
make questions  --count 27
make sparql     --count 27
make claims     --count 30
make claims     --count 30 --source pizza
make search     --count 20
make columns    --count 3
make guide      --count 2

if uv run semantic-agent-eval check | grep -q "CIDOC-CRM: /"; then
    make placement  --count 15 --source crm
    make completion --count 30 --source crm
    make labels     --count 10 --source crm --language de
    make languages  --count 3  --source crm --language de
fi

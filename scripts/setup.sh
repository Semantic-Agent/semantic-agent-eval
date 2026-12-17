#!/usr/bin/env bash
# Set everything up: the evaluation itself, and semantic-agent in a clean environment of its own.
#
#     scripts/setup.sh
#
# It makes two Python environments in this folder:
#
#     .venv           this evaluation (uv.lock)
#     wheels/.venv    semantic-agent, from the wheel beside it, and nothing else
#
# An environment belongs to one machine, so run this on each. Both are called .venv because git
# and programs that keep folders in step are commonly told to leave that name out.
#
# wheels/.venv is made from nothing each time: what was in it is removed. The wheel must have the
# fingerprint that wheels/SHA256SUMS names, and every package it needs is installed at the exact
# version of wheels/requirements.txt. So the same tool is evaluated on every machine.
#
# To evaluate another version, put its wheel, its requirements.txt and its SHA256SUMS into
# wheels/ in place of these, and run this again (wheels/README.md).

set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv > /dev/null 2>&1; then
    echo "uv is not installed. Install it first: https://docs.astral.sh/uv/" >&2
    exit 1
fi

# ----- which wheel, and is it the right one? -----

wheels=()
while IFS= read -r found; do
    wheels+=("$found")
done < <(find wheels -maxdepth 1 -name 'semantic_agent-*.whl')
if [ "${#wheels[@]}" -ne 1 ]; then
    echo "wheels/ must hold exactly one wheel of semantic-agent; it holds ${#wheels[@]}." >&2
    exit 1
fi
wheel="$(basename "${wheels[0]}")"
named="$(awk -v wheel="$wheel" '$2 == wheel { print $1 }' wheels/SHA256SUMS)"
found="$(sha256sum "wheels/$wheel" | cut -d ' ' -f 1)"
if [ -z "$named" ]; then
    echo "wheels/SHA256SUMS names no fingerprint for $wheel." >&2
    exit 1
fi
if [ "$named" != "$found" ]; then
    echo "wheels/$wheel is not the wheel it should be. Its fingerprint is" >&2
    echo "    $found" >&2
    echo "and wheels/SHA256SUMS says" >&2
    echo "    $named" >&2
    exit 1
fi
echo "The wheel: $wheel, sha256 $found"

# ----- the evaluation itself -----

uv sync --locked --quiet
echo "The evaluation is in .venv."

# ----- semantic-agent, from nothing -----

# "--clear" removes an environment that is there. "sync" makes it hold exactly the list and the
# wheel, "--strict" checks that nothing they need is missing, and "--reinstall-package" keeps uv
# from taking another wheel of the same version from its store.
uv venv --clear --quiet --python 3.12 wheels/.venv
everything="$(mktemp)"
home="$(mktemp -d)"
trap 'rm -f "$everything"; rm -rf "$home"' EXIT
{
    cat wheels/requirements.txt
    echo "semantic-agent[anthropic,openai] @ file://$PWD/wheels/$wheel"
} > "$everything"
uv pip sync --quiet --strict --python wheels/.venv/bin/python \
    --reinstall-package semantic-agent "$everything"

# What was installed, for the records of every evaluation (project.py reads it).
echo "$found  $wheel" > wheels/.venv/INSTALLED_FROM

# The tool is asked in a settings folder of its own, so that nothing of yours is read or written.
version="$(SEMANTIC_AGENT_HOME="$home" wheels/.venv/bin/semantic-agent --version)"
echo "$version is in wheels/.venv, with $(uv pip list --quiet --python wheels/.venv/bin/python | tail -n +3 | wc -l) packages."
echo
echo "Next: uv run semantic-agent-eval check --model NAME"

# The version of Semantic-Agent that is evaluated

| File | Holds |
|---|---|
| `semantic_agent-*.whl` | the tool, ready to install; exactly one |
| `SHA256SUMS` | its fingerprint. `scripts/setup.sh` installs no other file under this name |
| `requirements.txt` | every package it needs, at an exact version |
| `BUILT_FROM.txt` | from which commit it was built |

The wheel is Semantic-Agent itself, and not part of this evaluation: the licence of this repository
does not cover it. Its terms are those of its own repository,
<https://github.com/Semantic-Agent/Semantic-Agent>.

`scripts/setup.sh` installs it into a clean environment, `.venv`, in this folder. An environment belongs
to one machine: run the script on each.

**To evaluate another version,** replace the four files, and run `scripts/setup.sh` again. In a copy
of the tool's repository, at the commit you want:

```bash
EVAL=/full/path/to/semantic-agent-eval
rm $EVAL/wheels/semantic_agent-*.whl
uv build --wheel --out-dir $EVAL/wheels
uv export --locked --no-dev --extra anthropic --extra openai --no-emit-project --no-hashes \
    > $EVAL/wheels/requirements.txt
git log -1 --format='built from commit %H%n%cs  %s' > $EVAL/wheels/BUILT_FROM.txt
rm -f $EVAL/wheels/.gitignore
cd $EVAL/wheels && sha256sum semantic_agent-*.whl > SHA256SUMS
```

Results of two versions are never mixed: each results folder knows the fingerprint of the wheel it
was made with, and refuses another.

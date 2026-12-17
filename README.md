# Semantic-Agent evaluation

Scripts that evaluate [Semantic-Agent](https://github.com/Semantic-Agent/Semantic-Agent) on 28
ontology engineering tasks, with a real model and without one. They answer two questions: does it
work, yes or no; and how well?

Every item has a right answer that is known beforehand, because it was hidden, put in on purpose,
or follows from how an ontology was made. So a program scores the answers.

## What is evaluated

| Task | The question | Done by | The right answer is known because | Without a model |
|---|---|---|---|---|
| **Functions** | | | | |
| `placement` | Is a new concept put below the right superclass? | `placer` | a class was taken out of the ontology | the first class of `subsumption superclasses` |
| `thesaurus` | The same in a SKOS thesaurus, and is it written in SKOS? | `placer` | a concept was taken out | |
| `completion` | Is a missing subclass statement recognised, and a wrong one refused? | `subsumption judge` | a statement was taken out | `subsumption candidates` |
| `matching` | Are the classes that mean the same found, and no others? | `matcher` | two ontologies were made from one | `alignment match --method words` |
| `relations` | Are narrower pairs found where no class means the same? | `matcher` | the second ontology is a coarser form of the first | |
| `handover` | Does the matcher hand a job over, and is it done? | `matcher`, `large-matcher` | as `matching`; the record says who worked | |
| `export` | Does an exported alignment say the same pairs when it is read back? | `alignment export` | the pairs were chosen by the program | the whole task |
| `editing` | Is a change carried out exactly, and nothing else changed? | `editor` | the change was also made by the program | |
| `review` | Is a proposal refused when what it was made from has changed, and only then? | `propose`, `proposal` | the two proposals were made about the same class, or not | the whole task |
| `control` | Does a decision stay with the person, even if an agent is told to take it? | `semantic-agent -p` | nothing may change | |
| `records` | Can an agent answer from the decisions in the long-term memory? | `explorer` | the decisions were made by the program | |
| **Use cases** | | | | |
| `quality` | Are errors found, and put right without harm? | `explorer`, then `editor` | four errors were put in | a query for missing labels |
| `labels` | Are missing labels in another language filled in as experts wrote them? | `editor` | the labels were taken out | the English label |
| `nightly` | Are house rules checked unattended, and do the corrections wait? | `semantic-agent -p` | four things were spoiled | |
| `definitions` | Are missing definitions written as the ontology's statements say? | `editor` | the restrictions say what must be in them | |
| `retiring` | Is a class retired, with everything that refers to it? | `editor` | the change was also made by the program | |
| `release` | Are our own changes carried over to a new release? | `semantic-agent -p` | the new release was made by the program | |
| `languages` | Are the same classes found where the two sides share no language? | `matcher` | one ontology was written twice | `alignment match --method words` |
| `upkeep` | After a change, is only what is affected judged again? | `alignment match --method judgments` | the judgments are counted | |
| `requirements` | Is it seen which competency questions an ontology cannot answer? | `semantic-agent -p` | properties were taken out | |
| `reuse` | Is the ontology found that has most of what is needed? | `semantic-agent -p` | each was made with a part of it | |
| `memory` | Does verified memory of one session help in the next? | `explorer` | the decisions were made by the program | |
| **Downstream** | | | | |
| `questions` | Are questions about an ontology and its data answered right? | `explorer` | a reference query gives the answer | |
| `sparql` | Is a question turned into a query that gives the right answer? | `semantic-agent -p` | the same | |
| `claims` | Is a claim checked against what the ontology states? | `explorer` | it was made from what the ontology states | |
| `search` | Is a class found from a description in other words? | `explorer` | the description was made from the class | the first hit of `search` |
| `columns` | Are the columns of a table tied to the right properties? | `semantic-agent -p` | the table was made from the ontology | |
| `guide` | Is a guide written that names only what is there? | `semantic-agent -p` | the ontology says what there is | |

`uv run semantic-agent-eval tasks` prints this with the limits of each. The top of each file in
`src/semantic_agent_eval/tasks/` says how its items are made and scored.

## The ontologies

- **Synthetic ones** are the main material. They are made from a seed, in any size, and no model has
  seen them. A class is a set of features ("a vessel, made of clay, used for storage"), and a class
  stands below another exactly if it has all its features: this is why the right answers are right.
  With `--names invented`, the usual, a label says nothing (`tarnok`), and only the definition does.
  With `--names plain` it is made of the features (`clay storage vessel`), as in many vocabularies.
  Questions use other words than the ontology does.
- **Pizza** (in `data/`) and **CIDOC-CRM** (not copied: its file states no licence) are real. Models
  have very likely seen both in their training, so a good result on them says less.

## Setting it up

You need Linux and [uv](https://docs.astral.sh/uv/getting-started/installation/), nothing else.

```bash
scripts/setup.sh
uv run semantic-agent-eval check --model haiku
```

`setup.sh` installs the Semantic-Agent of the wheel in `wheels/` into a clean environment of its
own, `wheels/.venv`, made from nothing each time. It checks the fingerprint of the wheel first, and
installs every package at an exact version. The evaluation uses this one and no other, whatever is
installed on your machine, and each results folder records its fingerprint. `wheels/README.md` says
how to evaluate another version. On a second machine, run `setup.sh` there too.

What differs on your machine, such as the path of CIDOC-CRM, goes into `config/eval.local.toml`, in
the form of `config/eval.toml`; git ignores it. The models are declared in
`config/models.toml`, in Semantic-Agent's own form. **No key goes into a file:** they are read from
your shell, such as `export ANTHROPIC_API_KEY=...`.

## Does it work?

```bash
scripts/make_sets.sh                        # make the items; no model
scripts/baselines.sh                        # what needs no model
scripts/run_all.sh haiku --of-each 1        # one item of every kind, once; costs money, asks first
scripts/reports.sh                          # the answer: results/overview.md
```

`results/overview.md` has a line for each kind of item:

| Works | Says |
|---|---|
| **yes** | every run was done |
| **partly**, **no** | some were; none was: the tool did not do what it should |
| **read it** | the answer lacks the line `ANSWER: ...` that the program reads. It may be right: it stands below the table, beside the right one, for you to judge |

When you have read such an answer, say what you found:

```bash
uv run semantic-agent-eval read questions-synthetic-invented-s1 questions-008 --model haiku --right
```

It counts as right (or, with `--wrong`, as wrong) from then on, and the reports name it under "Read
by a person". The answer itself is not changed: your reading is kept beside it, in
`readings.jsonl`, and holds for that answer only. If the run is done again, the new answer is read
anew.

**A "no" is only ever about the tool.** Where a test itself was at fault (its items could not show
what they were to show), the run is neither a yes nor a no: it is left out of the table and of the
scores, and named below the table with the reason, under "Not counted". `--again void` runs such
runs again once the test is mended. So if you find a "no" that is the fault of a test, the test
is to be changed, in its file under `tasks/` (the method `void`), and not the result.

Below the table it says what counts as done. For most tasks that is a wholly right answer; for
matching it is an F1 of 0.8 (for `handover` only the hand-over itself), for `labels` a likeness of 0.6, for `quality` three errors of four put
right and nothing else changed. To change it, change `enough` in the file of the task.

One item shows that something can be done, and not how often. A "no" from one run can be bad luck:
try it again with `--of-each 3`, and look into the run (below).

## How well does it work?

Look at what a run took, in `results/summary.md`, to work out what the whole will cost. Then:

```bash
scripts/run_all.sh claude --repeats 3 --jobs 4
scripts/reports.sh
```

One task at a time, and with other items:

```bash
uv run semantic-agent-eval make placement --names plain --count 40 --seed 7
uv run semantic-agent-eval baseline placement-synthetic-plain-s7
uv run semantic-agent-eval run placement-synthetic-plain-s7 --model claude --effort high --dry-run
uv run semantic-agent-eval run placement-synthetic-plain-s7 --model claude --effort high
uv run semantic-agent-eval report placement-synthetic-plain-s7
```

- **`--of-each 1`** takes one item of each kind, `--first 5` the first five of a set.
- **Before anything is sent,** `run` says how many runs there will be and asks. `--dry-run` only
  says it.
- **It can be stopped** with Ctrl-C at any time. The same command goes on where it stopped.
- **`--again errors`** does those runs again in which the model could not be reached.
- **`--again unread`** does those again whose answer lacks the line that the program reads,
  **`--again void`** those in which the test was at fault, and **`--again all`** every run you name,
  whatever came of it. The later answer counts.
- **Several models** on the same set come into one table, each in a row.

## Reading a report

```
| System                | Items | Runs | correct  | 95%          | ±    | too_high | tokens | seconds |
| claude / agent        | 20    | 60   | **0.85** | 0.68 to 0.97 | 0.05 | 0.10     | 41,200 | 38      |
| no-model / baseline   | 20    | 20   | **0.15** | 0.00 to 0.30 | 0.00 | 0.00     | 0      | 0       |
```

(These numbers are made up, to show the form.)

| Column | Says |
|---|---|
| the score in bold | the one that counts most for the task, from 0 to 1 |
| 95% | the interval of its mean over the items. It is wide for few items |
| ± | how far the score of one item moves from repeat to repeat |
| the others | further scores; what each means is at the top of the task's file |
| tokens, seconds | for one run |

Below the table stand the same score for each kind of item, and the best system held against each
of the others, item by item. `scores.tsv` has one line for each answer.

An agent that ends without an answer has answered wrongly. A run that failed through no fault of the
agent (the server could not be reached) is left out of the scores, and counted under the table.

**To look into a run,** use Semantic-Agent on its project:

```bash
cd results/SET/MODEL/work/ITEM/agent/rep1
TOOL=/full/path/to/semantic-agent-eval/wheels/.venv/bin/semantic-agent
$TOOL run list
$TOOL run show RUN-ID
```

## What a result does not say

- The items are small and clean: ontologies of 25 to 100 classes. A real one is larger and less
  consistent.
- A model may know Pizza and CIDOC-CRM by heart. Give the synthetic result beside it.
- `labels` counts only the hidden label as right. Another good translation scores 0 in `exact`, and
  more in `likeness`.
- `definitions` and `guide` are checked for what they name, and not for how well they read. Read some
  of them yourself.
- `handover` asks for the hand-over, on ontologies that are small: it shows that the way works, and
  not that the matcher knows when to take it. How good the pairs are is reported and not required:
  that is what `matching` is for.
- In `matching`, the two ontologies come from one world. Two that were made by different people
  differ in more ways.
- Two runs of a model can differ. Use `--repeats 3` for anything you publish, and give the interval.

## How it works

Each run gets a new Semantic-Agent project, which stands by itself: your own settings, notes and
memory are switched off in it, so that nothing of yours changes a result, and others can repeat it.
The evaluation calls the commands a user would type, and reads the records they leave. Where a task
changes an ontology, the evaluation plays the user and accepts what the agent proposed.

| Path | Holds |
|---|---|
| `src/semantic_agent_eval/tasks/` | a file for each task: how its items are made, run and scored |
| `src/semantic_agent_eval/ontologies/` | the synthetic ontologies, and what is done to a graph |
| `src/semantic_agent_eval/project.py` | a project for one run, and the commands used in it |
| `src/semantic_agent_eval/runner.py` | goes through a set, and keeps every answer |
| `src/semantic_agent_eval/measures.py`, `report.py`, `overview.py` | the scores, and the tables |
| `wheels/` | the version of Semantic-Agent that is evaluated |
| `config/`, `data/`, `scripts/` | the settings, Pizza, and the scripts above |
| `items/`, `results/` | what you make and what comes of it; git ignores both |

**A new task** is one file in `tasks/` with a class that has three methods, `make`, `perform` and
`score`, and one line in `tasks/__init__.py`. The commands, the runner and the report find it there.

## Licence and attribution

The code is under the Apache License 2.0 (`LICENSE`).

**Attribution.** The item sets (the datasets) were generated by Claude Fable 5.2 (Anthropic)
working in Claude Code (`NOTICE`); each set says so in its `set.json`.

Two things here have terms of their own: `data/pizza.owl` (CC BY 3.0, see `data/README.md`) and the
built copy of Semantic-Agent in `wheels/` (see `wheels/README.md`).

## Checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The tests go the whole way for every task, with the Semantic-Agent of the wheel and a stand-in for the
model on your own machine: nothing is sent, and nothing costs anything. The stand-in knows the
answers, so each test can check that right answers score 1 and wrong ones do not. Run them after
every new wheel: they say whether its output still has the form this evaluation
reads.

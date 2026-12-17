"""The command ``semantic-agent-eval``.

::

    semantic-agent-eval tasks                    what can be evaluated
    semantic-agent-eval check --model NAME       is everything there? Nothing is sent to a model
    semantic-agent-eval make TASK                make a set of items
    semantic-agent-eval baseline SET             answer it without a model
    semantic-agent-eval run SET --model NAME     answer it with a model: this costs money
    semantic-agent-eval report SET               score the answers, and write the tables
    semantic-agent-eval overview                 does it work? Yes, partly or no, for every task
    semantic-agent-eval read SET ITEM --model NAME --right
                                                 say what you found in an answer no program can read

Before anything is sent to a model, ``run`` says how many runs there will be and asks.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from semantic_agent_eval import __version__
from semantic_agent_eval.errors import EvalError
from semantic_agent_eval.items import ItemSet, load_set, save_set
from semantic_agent_eval.ontologies.sources import SOURCES
from semantic_agent_eval.ontologies.synthetic import NAMES
from semantic_agent_eval.overview import overview
from semantic_agent_eval.project import Model
from semantic_agent_eval.report import as_markdown, as_tsv, report_on
from semantic_agent_eval.runner import (
    WITHOUT_A_MODEL,
    Evaluation,
    read_results,
    unread_answer,
    write_reading,
)
from semantic_agent_eval.settings import Settings, load_settings
from semantic_agent_eval.tasks import TASKS, task_called
from semantic_agent_eval.tasks.base import Making
from semantic_agent_eval.tool import CommandFailed, Tool


def main(words: Sequence[str] | None = None) -> int:
    """Run the command; return its exit status."""

    options = _parser().parse_args(words)
    try:
        settings = load_settings()
        status: int = options.does(options, settings)
        return status
    except (EvalError, CommandFailed) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. What is done is kept: the same command goes on from here.")
        return 130


# ----- the commands ----------------------------------------------------------------------


def _tasks(_options: argparse.Namespace, settings: Settings) -> int:
    for group in ("function", "use case", "downstream"):
        print(f"\n{group.capitalize()}s" if group != "downstream" else "\nDownstream")
        for task in TASKS.values():
            if task.group != group:
                continue
            limits = settings.limits_for(task.name, task.limits)
            asks = [name for name, model in task.conditions.items() if model]
            print(f"  {task.name:<11} {task.question}")
            print(f"  {'':<11} done by: {task.done_by}; ontologies: {', '.join(task.sources)}")
            if asks:
                print(f"  {'':<11} at most {limits.steps} steps, {limits.seconds} s for a run")
            else:
                print(f"  {'':<11} asks no model")
    return 0


def _check(options: argparse.Namespace, settings: Settings) -> int:
    print(f"semantic-agent-eval {__version__}")
    tool = _tool(settings)
    print(f"the tool: {tool.version()}  ({' '.join(settings.command)})")
    print(f"its wheel: {tool.wheel() or 'not known: it was not installed by scripts/setup.sh'}")
    print(f"CIDOC-CRM: {settings.crm or 'not set (only needed for --source crm)'}")
    models = settings.models()
    print(f"models in {settings.models_file}: {', '.join(models)}")
    if options.model:
        _the_model(options, settings)
        table = models[options.model.split(":")[0]]
        variable = table.get("api_key_env") or {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
        }.get(table.get("provider", ""))
        if variable is None:
            print(f"model {options.model}: needs no key from the shell")
        elif os.environ.get(variable):
            print(f"model {options.model}: its key is in the shell ({variable})")
        else:
            print(f"model {options.model}: there is no key in the shell. Set {variable}.")
            return 1
    return 0


def _make(options: argparse.Namespace, settings: Settings) -> int:
    task = task_called(options.task)
    source = options.source or task.sources[0]
    if source not in task.sources:
        raise EvalError(f"{task.name} can be made from: {', '.join(task.sources)}, not {source}.")
    made_with = {"source": source, "seed": options.seed}
    name = [task.name, source]
    if source == "synthetic":
        made_with |= {"names": options.names, "size": options.size or task.size}
        name.append(options.names)
    if task.in_a_language:
        made_with["language"] = options.language
        name.append(options.language)
    folder = settings.root / "items" / (options.name or "-".join([*name, f"s{options.seed}"]))
    if (folder / "set.json").exists():
        raise EvalError(
            f"{folder} is there already. Answers may rest on it, so it is not replaced: give "
            "another --seed or --name, or remove the folder."
        )
    making = Making(
        folder=folder,
        source=source,
        names=options.names,
        seed=options.seed,
        count=options.count,
        size=options.size or task.size,
        language=options.language,
        root=settings.root,
        crm=settings.crm,
    )
    made = save_set(folder, task.name, made_with, task.make(making))
    print(f"Made {len(made.items)} items: {folder}")
    if len(made.items) < options.count:
        print(f"The ontology gives no more than that: {options.count} were asked for.")
    print(f"First item:\n  {made.items[0].goal}")
    return 0


def _baseline(options: argparse.Namespace, settings: Settings) -> int:
    items = _the_set(options.set, settings)
    if not any(not asks for asks in task_called(items.task).conditions.values()):
        print(f"{items.task} has no condition without a model.")
        return 0
    return _go(options, _evaluation(options, settings, items, None))


def _run(options: argparse.Namespace, settings: Settings) -> int:
    items = _the_set(options.set, settings)
    if not any(task_called(items.task).conditions.values()):
        raise EvalError(f"{items.task} asks no model: use 'semantic-agent-eval baseline'.")
    return _go(options, _evaluation(options, settings, items, _the_model(options, settings)))


def _go(options: argparse.Namespace, evaluation: Evaluation) -> int:
    """Say what will be done, ask if it costs money, and do it."""

    every = evaluation.jobs(getattr(options, "repeats", 1), options.first, options.of_each)
    jobs = evaluation.open_jobs(every, again=options.again or "")
    model, limits = evaluation.model, evaluation.limits
    print(f"{evaluation.items.name}: {len(jobs)} runs to do, {len(every) - len(jobs)} done.")
    if not jobs:
        return 0
    if model is not None:
        print(
            f"With the model {model.label}. Each run takes at most {limits.steps} steps and "
            f"{limits.seconds} seconds (a task with two agents: twice that). This is sent to the "
            "model's service, and costs money or uses your plan."
        )
        if options.dry_run:
            return 0
        if not options.yes and input("Go on? [y]es / [n]o: ").strip().lower() not in ("y", "yes"):
            print("Nothing was sent.")
            return 0
    evaluation.run(jobs, at_once=options.jobs, tell=lambda line: print(line, flush=True))
    print(f"Kept in {evaluation.folder}. Next: semantic-agent-eval report {evaluation.items.name}")
    return 0


def _report(options: argparse.Namespace, settings: Settings) -> int:
    results = _folder(options.set, settings.root / "results")
    report = report_on(results, settings.root / "items")
    text = as_markdown(report)
    (results / "report.md").write_text(text, encoding="utf-8")
    (results / "scores.tsv").write_text(as_tsv(report), encoding="utf-8")
    print(text)
    print(f"Written: {results / 'report.md'} and scores.tsv beside it.")
    return 0


def _read(options: argparse.Namespace, settings: Settings) -> int:
    """Keep what a person found in an answer that lacks the line a program reads."""

    items = _the_set(options.set, settings)
    task = task_called(items.task)
    folder = settings.root / "results" / items.name / options.model
    condition = options.condition or task.evaluated()
    found = [
        result
        for result in read_results(folder / "results.jsonl")
        if (result["item"], result["condition"], result["repeat"])
        == (options.item, condition, options.repeat)
    ]
    if not found:
        raise EvalError(
            f"{folder} has no answer to {options.item} in the condition '{condition}', "
            f"repeat {options.repeat}."
        )
    (result,) = found
    said = unread_answer(result) if task.by_a_line else ""
    if not said:
        raise EvalError(
            f"The answer to {options.item} needs no reading: a program can read it, and has."
        )
    item = next(item for item in items.items if item.id == options.item)
    print(f"Asked: {item.goal}\n\nRight: {item.gold}\n\nSaid: {said}\n")
    write_reading(folder, result, right=options.right, by=options.by)
    found_it = "right" if options.right else "wrong"
    print(f"Kept: {options.by} read it and found it {found_it}. The answer itself is unchanged.")
    print("Next: scripts/reports.sh")
    return 0


def _overview(_options: argparse.Namespace, settings: Settings) -> int:
    text = overview(settings.root / "results", settings.root / "items")
    (settings.root / "results" / "overview.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


# ----- what they share -------------------------------------------------------------------


def _tool(settings: Settings) -> Tool:
    return Tool(settings.command, settings.root / "results" / ".semantic-agent-home")


def _folder(named: str, usual: Path) -> Path:
    """Find the folder of a set: a path, or the name of one in the usual place."""

    as_path = Path(named)
    return as_path if as_path.is_dir() else usual / as_path.name


def _the_set(named: str, settings: Settings) -> ItemSet:
    return load_set(_folder(named, settings.root / "items").resolve())


def _the_model(options: argparse.Namespace, settings: Settings) -> Model:
    declared = settings.models()
    if options.model.split(":")[0] not in declared:
        raise EvalError(
            f"There is no model '{options.model}' in {settings.models_file}. It has: "
            f"{', '.join(declared)}."
        )
    return Model(options.model, options.effort)


def _evaluation(
    options: argparse.Namespace, settings: Settings, items: ItemSet, model: Model | None
) -> Evaluation:
    label = getattr(options, "name", None) or (model.label if model else WITHOUT_A_MODEL)
    return Evaluation(
        items=items,
        folder=(settings.root / "results" / items.name / label).resolve(),
        tool=_tool(settings),
        models_file=settings.models_file,
        model=model,
        limits=settings.limits_for(items.task, task_called(items.task).limits),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semantic-agent-eval",
        description="Evaluate Semantic-Agent on ontology engineering tasks.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    tasks = commands.add_parser("tasks", help="list what can be evaluated")
    tasks.set_defaults(does=_tasks)

    check = commands.add_parser("check", help="look whether everything is there; sends nothing")
    check.add_argument("--model", help="a model of config/models.toml: is its key there?")
    check.set_defaults(does=_check, effort=None)

    make = commands.add_parser("make", help="make a set of items")
    make.add_argument("task", metavar="TASK", help=", ".join(TASKS))
    make.add_argument("--source", choices=SOURCES, help="the ontology (default: the task's first)")
    make.add_argument("--count", type=_positive, default=20, help="how many items (20)")
    make.add_argument("--seed", type=int, default=1, help="another seed, other items (1)")
    make.add_argument("--size", type=_positive, help="classes of a synthetic ontology")
    make.add_argument(
        "--names", choices=NAMES, default="invented", help="labels of a synthetic ontology"
    )
    make.add_argument("--language", default="pt", help="for the tasks labels and languages (pt)")
    make.add_argument("--name", help="the name of the set (default: made of the above)")
    make.set_defaults(does=_make)

    def for_a_set(name: str, says: str) -> argparse.ArgumentParser:
        one = commands.add_parser(name, help=says)
        one.add_argument("set", metavar="SET", help="its folder, or its name in items/")
        return one

    baseline = for_a_set("baseline", "answer a set without a model")
    run = for_a_set("run", "answer a set with a model; asks first, as it costs money")
    run.add_argument("--model", required=True, help="a model of config/models.toml, by its name")
    run.add_argument("--effort", help="how hard it thinks (default: as its table says)")
    run.add_argument("--repeats", type=_positive, default=1, help="how often each item (1)")
    run.add_argument("--name", help="the name of the results folder (default: the model)")
    run.add_argument("--dry-run", action="store_true", help="say what would be run, and stop")
    run.add_argument("--yes", action="store_true", help="do not ask before sending")
    for one in (baseline, run):
        one.add_argument("--first", type=_positive, help="only the first so many items")
        one.add_argument(
            "--of-each", type=_positive, help="only so many items of each kind; 1: each kind once"
        )
        one.add_argument("--jobs", type=_positive, default=1, help="runs side by side (1)")
        one.add_argument(
            "--again",
            choices=["errors", "unread", "void", "all"],
            help="do runs again: those that failed, those whose answer cannot be read, those "
            "in which the test was at fault, or all of them",
        )
    baseline.set_defaults(does=_baseline)
    run.set_defaults(does=_run)

    report = for_a_set("report", "score the answers to a set, and write the tables")
    report.set_defaults(does=_report)

    read = for_a_set("read", "say what you found in an answer that no program can read")
    read.add_argument("item", metavar="ITEM", help="the item, such as questions-008")
    read.add_argument("--model", required=True, help="the name of the results folder")
    found = read.add_mutually_exclusive_group(required=True)
    found.add_argument("--right", action="store_true", help="the answer is right")
    found.add_argument("--wrong", dest="right", action="store_false", help="it is wrong")
    read.add_argument("--condition", help="the condition (default: the one that is evaluated)")
    read.add_argument("--repeat", type=_positive, default=1, help="which repeat (1)")
    read.add_argument("--by", default="a person", help="who read it (a person)")
    read.set_defaults(does=_read)

    over = commands.add_parser("overview", help="does it work? yes, partly or no, for every task")
    over.set_defaults(does=_overview)
    return parser


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("a number from 1 on")
    return number


if __name__ == "__main__":
    sys.exit(main())

"""Evaluation of Semantic-Agent on ontology engineering tasks.

An evaluation has four steps, and each can be repeated without the others:

1. **make**      items are made from an ontology; the right answer of each is known;
2. **run**       ``semantic-agent`` works on each item, in a project of its own;
   **baseline**  the same items are answered without a model;
3. **report**    the answers are scored and summed up.

How the files hang together::

    ontologies/   the material: synthetic ontologies, Pizza, CIDOC-CRM, and graph helpers
    tasks/        one file for each task: how its items are made, run and scored
    items.py      an item, and a set of items in a folder
    tool.py       the command semantic-agent, called from here
    project.py    a semantic-agent project for one run, and what can be done in it
    runner.py     goes through the items, keeps every answer, goes on where it stopped
    measures.py   precision and recall, means with their intervals, comparisons
    report.py     answers into scores, scores into tables
    cli.py        the command semantic-agent-eval
"""

__version__ = "0.1.0"

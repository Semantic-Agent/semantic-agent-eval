# Ontologies

| File | What it is | Licence |
|---|---|---|
| `pizza.owl` | the Pizza ontology, version 2.0.0, as Protégé distributes it (<https://protege.stanford.edu/ontologies/pizza/pizza.owl>), unchanged; SHA-256 `f1af596252f2e2a9f2df85bc64a9384dcf88a558084c25add5ffedca163ba45a` | CC BY 3.0, as the file states |

CIDOC-CRM 7.1.3 is not here, because its file states no licence. Get it from
<https://www.cidoc-crm.org/versions-of-the-cidoc-crm>, and write its path into
`config/eval.local.toml` (see `config/eval.toml`).

The synthetic ontologies are made by `src/semantic_agent_eval/ontologies/synthetic.py`.

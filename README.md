# Symbolic Resource Planning (`symplan`)

English | [简体中文](README_zh.md) · [Task and CLI reference](docs/reference.md) · [Experimental data](experiments/README.md)

`symplan` generates resource planning problems, solves each with four deterministic search strategies, and checks model responses by replaying each search event. It lets you study how training on multiple strategies affects learning, where the strategies diverge, and whether correcting a single error helps a model finish a search.

## One problem, multiple search strategies

```text
RESOURCES A B C D X G
INITIAL A:1 B:1 C:1
GOAL G:1
RULES
r0: A:1 B:1 -> D:1
r1: A:1 C:1 -> X:1
r2: C:1 D:1 -> G:1
```

`PLAN r0 r2` reaches the goal. Choosing `r1` first consumes both `A` and `C`, leaving no way to produce `G`. Forward BFS explores this dead end before checking the goal node; forward DFS reaches the goal first. Both return the same plan.

The teachers combine forward search from `INITIAL` or backward search from `GOAL` with BFS or DFS. The verifier checks the final plan and search process separately. **Joint success** requires both to be valid. A valid plan with an invalid or incomplete search is recorded as `hack`.

## Quick start

Run from the repository root with Python 3.10+. The core commands use only the standard library.

```bash
python -m pip install -e .
symplan generate --out data/demo --family foundation --level easy --count 5 --seed 42

modes=forward-bfs,forward-dfs,backward-bfs,backward-dfs
symplan solve --worlds data/demo/worlds.jsonl --modes "$modes" \
  --vector-format sparse --out data/demo/solutions.jsonl
symplan export --worlds data/demo/worlds.jsonl --solutions data/demo/solutions.jsonl \
  --modes "$modes" --view search --thinking on --require-all-modes --out data/demo/qa.jsonl
symplan verify --worlds data/demo/worlds.jsonl --input data/demo/qa.jsonl \
  --kind search --tag demo --strict
```

Inspect `data/demo/qa.jsonl` for the conversations and `result/demo/summary.md` for the verification report. Use a new tag for each verification run.

## Reproduce the experiments

The [release](experiments/README.md) includes 40,000 training trajectories, metrics from 32 training runs and 190,516 response records. Reported results use the validation split. The independent test split is provided separately.

```bash
python scripts/reproduce_results.py                  # Check hashes and aggregate judgments
python scripts/reproduce_results.py --replay         # Also verify 12,000 final-epoch responses
python scripts/restore_datasets.py 5000 --out data/restored
```

For custom datasets, see the [protocol, CLI options and corpus builder](docs/reference.md). Install `'.[tokenizer]'` for token counting or `'.[dev]'` for tests with `python -m pip install -e`. Run the tests with `python -m pytest -q`.

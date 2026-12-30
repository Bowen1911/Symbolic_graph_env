# Experimental data and reproduction

The release includes 40,000 teacher trajectories, step-level metrics from 32 completed training runs and 190,516 response records. All reported evaluations use the **validation** split or subsets of it. The independent test split is included for future experiments.

## Reproduce the tables

From the repository root, use Python 3.10+ and the standard library:

```bash
python scripts/reproduce_results.py
python scripts/reproduce_results.py --replay
```

Both commands check the SHA-256 values in [manifest.json](manifest.json), aggregate the saved judgments into CSV on stdout and compare all 72 scaling rows with [the recorded counts](scaling/checkpoints.csv). `--replay` also runs the rule verifier on the 12,000 original final-epoch responses and compares plan validity, search validity, `hack` and compatible modes. To save the CSV, redirect stdout to a file outside `experiments/`.

`outcomes.jsonl.gz` contains one record per response. Within each experiment the key is `(run, checkpoint, split, world_id, sample_idx)`. Here `split` identifies the evaluation condition. The original text is included only for the final scaling checkpoints, in `scaling/predictions_epoch6.jsonl.gz`. Join these predictions to the outcomes by `run` and `world_id` at epoch 6. The release omits model weights, optimizer state and infrastructure logs.

- **Joint success** requires both `search_valid` and `plan_valid`. A valid plan with an invalid search (`hack`) counts as a failure. `error` and `error_line` describe the first verifier issue. Truncated responses (`finish_reason=length`) remain in the denominator.
- **Coverage at eight samples** is `dual_worlds / worlds` for `coverage` rows. Each of 200 worlds needs at least one jointly correct BFS-only response and one jointly correct DFS-only response among eight samples. A response compatible with both contributes to neither exclusive count. `joint_rate` on those rows is the per-response success rate.
- Sampling used temperature 1, top-p 0.95 and a 65,536-token context. The evaluation seeds for scaling, strategy comparisons, local repair and correction supervision were 20261113, 20261117, 20261118 and 20261219 respectively. Some repair records lack a per-request seed. Repeated samples from a world are correlated.

## Restore the training files

```bash
# Check the three nested training files without writing uncompressed copies.
python scripts/restore_datasets.py 5000 10000 20000

# Write selected files to a local directory. Existing files are protected.
python scripts/restore_datasets.py 5000 20000 --out data/restored

# Check all ten fixed-token streams. Each would occupy roughly 1 GB on disk.
python scripts/restore_datasets.py bfs dfs mixed label U17 P29 U29 P43 U43 H17
```

The restorer checks the uncompressed bytes against the training input hashes. `datasets/train.jsonl.gz` preserves the original 20,000-world input order, with one sparse forward BFS and one sparse forward DFS trace per world (`structured-v2`, `search/on`). Filtering by `datasets/subsets/` restores the smaller runs. The `*.worlds.jsonl.gz` files define 20,000 training, 1,000 validation and 1,000 test worlds. Their construction groups are disjoint. World metadata includes witness plans; only the structured problem text belongs in a model prompt.

For the fixed-token runs the restorer uses the recorded assignments, seeded order and per-update sample counts. Each complete pass visits 20,000 worlds. For paired worlds the second pass swaps BFS and DFS. Training sequence lengths include one extra template token per example and four extra tokens for labeled prompts. `training_metrics.csv` uses one-based optimizer steps. The token-budget files distinguish full sequence tokens from supervised tokens; the four logical groups per update contain variable numbers of sequences.

## Experiments

| Directory | Responses | Truncated | Checkpoint unit |
|---|---:|---:|---|
| [Scaling](scaling/) | 72,000 | 4,107 | Epoch |
| [Strategy mixing](strategy_mixing/) | 30,400 | 144 | Optimizer step |
| [Strategy coverage](strategy_coverage/) | 46,000 | 155 | Optimizer step |
| [Local repair](local_repair/) | 9,204 | 107 | Epoch of source model |
| [Correction supervision](correction_supervision/) | 32,912 | 90 | Additional optimizer steps |

### Scaling

Each Qwen3 Base model was trained for six epochs with seed 17 and a global batch of 400 trajectories. Each checkpoint used one sample per validation world. Final joint successes out of 1,000:

| Model | 5,000 training worlds | 10,000 | 20,000 |
|---|---:|---:|---:|
| 0.6B | 295 | 670 | 870 |
| 4B | 549 | 815 | 991 |
| 8B | 531 | 967 | 982 |
| 14B | 674 | 969 | 992 |

At a fixed epoch, changing the number of training worlds also changes total tokens and updates. The recorded token counts include the native template overhead.

### Strategy mixing and coverage

The 4B runs use the same 20,000 training worlds and approximately 600 million full-sequence tokens over 600 updates. `bfs`, `dfs`, `mixed` and `label` use seed 17. The labeled run prepends `STRATEGY BFS` or `STRATEGY DFS` during both training and inference, with four samples per label for coverage. The other conditions use eight unlabeled samples. The learning rate follows token progress with 3% warmup and cosine decay.

`P` pairs the two strategies on every world, `U` fixes one strategy per world and `H` pairs half the worlds. The suffix is the training seed. `assignments.json.gz` records matched pairs and per-world assignments. **P17 reuses `strategy_mixing/mixed`**: its step-600 results appear there once, while its step-300 coverage appears in `strategy_coverage`. Mean step-600 coverage for P and U across seeds 17, 29 and 43 is 94.83% and 93.83%. The three paired differences are 0, 1 and 2 percentage points. The single H17 run is exploratory.

Coverage runs named by size and world count reuse the final scaling checkpoints (steps 150, 300 or 600). Their single-sample validation results are in `scaling` at epoch 6.

### Local repair

The 20,000-world epoch-2 checkpoints produced 767 eligible model–world cases on 552 validation worlds. Each first error confused NEW and DUP for the same rule. Conditions A, B and C provide the legal prefix alone, the correct event type, or the full corrected event, respectively. Each case has four continuations per condition. Compare conditions within a model and cluster by `world_id` for uncertainty estimates. These rates describe recovery on selected failures.

### Correction supervision

All ten runs start from the same 4B, 20,000-world epoch-2 checkpoint. The original checkpoint was separately evaluated once (`original_17`, step 0). The five objectives use seeds 17 and 29: a matched correct event (`random`), a stratified random error (`error`), a high-ranked error (`critical`), only the event type (`type`), or a complete trajectory (`full`). `selection.json` records the two error selection sets. The release includes selection IDs, training metrics and outcomes; it omits the tokenized correction prefixes and masks.

Each run has 1,000 independent generations, 200 worlds with eight coverage samples, and 98 fixed failure prefixes with four unassisted continuations (`diagnostic`). Average the two training seeds equally for each objective. Joint success from scratch was 81.90% for the original, 85.25% for `error` and 84.40% for `critical`. These results do not establish an advantage for high-ranked selection over random errors.

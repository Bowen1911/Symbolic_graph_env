"""Restore the recorded training streams without a model or tokenizer."""

import argparse
from contextlib import nullcontext
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from symplan.qa import target_hash

BASE = ROOT / "experiments"
DATA = BASE / "datasets"
SIZES = ("5000", "10000", "20000")
MIXING = ("bfs", "dfs", "mixed", "label")
PAIRING = ("U17", "P29", "U29", "P43", "U43", "H17")


def subset(size):
    ids = None
    if size != "20000":
        ids = set((DATA / "subsets" / f"train_{size}.txt").read_text().splitlines())
    with gzip.open(DATA / "train.jsonl.gz") as source:
        for line in source:
            if ids is None or json.loads(line)["world_id"] in ids:
                yield line


def schedule(assignments, name, seed):
    """Alternate paired examples on successive passes through the same worlds."""
    ids = sorted(assignments)
    paired = [w for w in ids if assignments[w].get(name, "paired") == "paired"]
    cycle = 0
    while True:
        order = ids.copy()
        random.Random(seed + cycle * 1000003).shuffle(order)
        choices = paired.copy()
        random.Random(seed + 71 + (cycle // 2) * 1000003).shuffle(choices)
        bfs = set(choices[:len(choices) // 2])
        for wid in order:
            mode = name if name in ("bfs", "dfs") else assignments[wid].get(name, "paired")
            if mode == "paired":
                mode = "bfs" if (wid in bfs) != bool(cycle % 2) else "dfs"
            yield wid, "forward-" + mode
        cycle += 1


def token_stream(name, folder, seed):
    with gzip.open(BASE / "strategy_coverage/assignments.json.gz") as f:
        choices = schedule(json.load(f), name, seed)
    bank = {}
    for row in map(json.loads, subset("20000")):
        wid, mode = row["world_id"], row["source_mode"]
        messages = row["messages"]
        length = row["token_lengths"]["total"] + 1
        if name == "label":
            messages[0]["content"] = f"STRATEGY {mode[8:].upper()}\n" + messages[0]["content"]
            length += 4
        # Preserve field order and original identifiers for byte-level comparisons.
        meta = dict(world_id=wid, group_id=wid, source_mode=mode, source_name=mode,
                    target_hash=target_hash(wid, *(m["content"] for m in messages)),
                    source_record_id=row["record_id"], record_id="", token_step=0,
                    expected_sequence_tokens=length, structure=row["structure"],
                    prompt_revision="structured-v2",
                    prompt_variant="w1-strategy-label-v1" if name == "label" else row["prompt_variant"])
        bank[wid, mode] = dict(messages=messages, metadata=meta)
    prefix = (f"w1_tokens_{name}_s17" if name in MIXING
              else f"sym_sft_q3_4b_acl_{name.lower()}_v1")
    i = 0
    with (folder / "training_metrics.csv").open() as f:
        for step in csv.DictReader(f):
            if step["run"] != name:
                continue
            for _ in range(int(step["records"])):
                record = bank[next(choices)]
                record["metadata"].update(record_id=f"{prefix}:{i}", token_step=int(step["step"]) - 1)
                yield (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                i += 1


def restore(name, output):
    if name in SIZES:
        expected = json.loads((DATA / "train_sha256.json").read_text())[name]
        lines = subset(name)
    else:
        folder = BASE / ("strategy_mixing" if name in MIXING else "strategy_coverage")
        config = json.loads((folder / "config.json").read_text())[name]
        expected = config["input_sha256"]
        lines = token_stream(name, folder, config["seed"])
    digest = hashlib.sha256()
    with tempfile.TemporaryFile(dir=output) if output else nullcontext() as f:
        for line in lines:
            digest.update(line)
            if output:
                f.write(line)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name}: training file SHA-256 mismatch")
        if output:
            f.seek(0)
            with (output / f"train_{name}.jsonl").open("xb") as dest:
                shutil.copyfileobj(f, dest)
    print(f"{name}: {expected} OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", choices=SIZES + MIXING + PAIRING)
    parser.add_argument("--out", type=Path, help="Write new JSONL files; default: check hashes only")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        restore(run, args.out)

"""Check the release, aggregate per-response results and optionally replay predictions."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from symplan import env, verify

BASE = ROOT / "experiments"


def records(path):
    with gzip.open(path) as f:
        yield from map(json.loads, f)


def aggregate(path, validation_ids):
    groups = defaultdict(dict)
    for r in records(path):
        key = r["run"], r["checkpoint"], r["split"]
        request = r["world_id"], r["sample_idx"]
        if request in groups[key] or request[0] not in validation_ids:
            raise ValueError(f"Invalid request: {key} {request}")
        groups[key][request] = r
    for (run, checkpoint, split), group in sorted(groups.items()):
        covered = {wid: set() for wid, _ in group}
        joint = plans = hacks = truncated = 0
        for (wid, _), r in group.items():
            plans += r["plan_valid"]
            hacks += r["hack"]
            truncated += r["finish_reason"] == "length"
            if r["search_valid"] and r["plan_valid"]:
                joint += 1
                modes = r["compatible_modes"] or []
                if modes in (["forward-bfs"], ["forward-dfs"]):
                    covered[wid].update(modes)
        dual = ""
        if split == "coverage":
            if len(covered) != 200 or len(group) != 1600 or any(
                (w, i) not in group for w in covered for i in range(8)
            ):
                raise ValueError(f"Incomplete coverage: {run} {checkpoint}")
            dual = sum(len(m) == 2 for m in covered.values())
        yield dict(run=run, checkpoint=checkpoint, split=split, worlds=len(covered),
                   n=len(group), joint=joint, plan=plans, hack=hacks, truncated=truncated,
                   joint_rate=f"{joint / len(group):.8f}", dual_worlds=dual)


def replay(worlds):
    folder = BASE / "scaling"
    expected = {(r["run"], r["world_id"]): r for r in records(folder / "outcomes.jsonl.gz")
                if r["checkpoint"] == 6}
    count = 0
    for r in records(folder / "predictions_epoch6.jsonl.gz"):
        key = r["run"], r["world_id"]
        old = expected.pop(key)
        result = verify.verify_record(worlds[r["world_id"]], r["text"], kind="search").to_dict()
        for field in ("plan_valid", "search_valid", "hack", "compatible_modes"):
            if result[field] != old[field]:
                raise ValueError(f"Replay mismatch for {key}: {field}")
        count += 1
    if expected:
        raise ValueError(f"{len(expected)} predictions missing")
    print(f"Replayed {count} predictions", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Verify all final scaling responses")
    args = parser.parse_args()
    manifest = json.loads((BASE / "manifest.json").read_text())
    for name, sha in manifest["sha256"].items():
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"SHA-256 mismatch: {name}")
    worlds = {w["world_id"]: env.World.from_dict(w)
              for w in records(BASE / "datasets/validation.worlds.jsonl.gz")}
    with (BASE / "scaling/checkpoints.csv").open() as f:
        scaling = {(r["run"], int(r["epoch"])): (int(r["n"]), int(r["successes"]))
                   for r in csv.DictReader(f)}
    results = []
    for name, n in manifest["responses"].items():
        rows = list(aggregate(BASE / name / "outcomes.jsonl.gz", worlds))
        if sum(r["n"] for r in rows) != n:
            raise ValueError(f"Response count mismatch: {name}")
        if name == "scaling":
            counts = {(r["run"], r["checkpoint"]): (r["n"], r["joint"]) for r in rows}
            if counts != scaling:
                raise ValueError("Scaling results differ from the original checkpoint table")
        results.extend(dict(experiment=name, **r) for r in rows)
    if args.replay:
        replay(worlds)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()

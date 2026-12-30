import gzip
import json

import pytest

from scripts.reproduce_results import aggregate
from scripts.restore_datasets import schedule


def test_pairing_preserves_fixed_modes_and_swaps_paired_worlds():
    assignments = {"a": {"U17": "bfs"}, "b": {"U17": "dfs"}, "c": {}, "d": {}}
    stream = schedule(assignments, "U17", 17)
    first, second = (dict(next(stream) for _ in assignments) for _ in range(2))
    for batch in (first, second):
        assert batch["a"] == "forward-bfs"
        assert batch["b"] == "forward-dfs"
        assert batch["c"] != batch["d"]
    assert first["c"] == second["d"]


def test_coverage_requires_two_distinct_exclusive_successes(tmp_path):
    path = tmp_path / "outcomes.jsonl.gz"
    worlds = set(range(200))
    with gzip.open(path, "wt") as f:
        for w in worlds:
            for i in range(8):
                modes = ["forward-bfs", "forward-dfs"]
                if w < 3 and i == 0:
                    modes = ["forward-bfs"]
                if w < 2 and i == 1:
                    modes = ["forward-dfs"]
                failed = w == 1 and i == 1
                row = dict(run="test", checkpoint=1, split="coverage", world_id=w,
                           sample_idx=i, compatible_modes=modes, plan_valid=True,
                           search_valid=not failed, hack=failed, finish_reason="stop")
                f.write(json.dumps(row) + "\n")
    result, = aggregate(path, worlds)
    assert result["dual_worlds"] == 1
    assert result["joint"] == 1599
    assert result["hack"] == 1
    with gzip.open(path, "at") as f:
        f.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Invalid request"):
        list(aggregate(path, worlds))

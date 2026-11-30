"""Exploratory shared-token-budget evaluation on the saved Qwen MATH-500 attempts."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "paper_brevity" / "data"
ARMS = ("base", "R", "S")
BUDGET = 1_000_000
REPEATS = 10_000


def read_attempts(arm):
    attempts = defaultdict(list)
    for seed in (0, 1):
        directory = DATA / "nc32_records" / f"agent_nc32_q4_{arm}_s{seed}"
        for shard in sorted(directory.glob("shard_*.jsonl")):
            for line in shard.read_text().splitlines():
                row = json.loads(line)
                records = list(zip(row["lens"], row["oks"], row["fins"], strict=True))
                if len(records) != 4:
                    raise ValueError(f"Expected four attempts for {row['task_id']} in {shard}")
                attempts[row["task_id"]].extend((n, ok and finished) for n, ok, finished in records)
    if len(attempts) != 500 or any(len(rows) != 8 for rows in attempts.values()):
        raise ValueError(f"Incomplete MATH-500 records for {arm}")
    return attempts


def main():
    records = {arm: read_attempts(arm) for arm in ARMS}
    ids = sorted(records["base"])
    if any(sorted(rows) != ids for rows in records.values()):
        raise ValueError("Mismatched problem sets")
    arrays = {arm: np.array([rows[key] for key in ids]) for arm, rows in records.items()}
    rng = np.random.default_rng(0)
    counts = {arm: [] for arm in ARMS}
    for _ in range(REPEATS):
        order = rng.permutation(len(ids))
        for arm, rows in arrays.items():
            draws = rng.integers(8, size=len(ids))
            lengths, correct = rows[order, draws].T
            within = lengths.cumsum() <= BUDGET
            counts[arm].append(correct[within].sum())

    # Bootstrap problems jointly across arms for the long-run throughput ratio.
    means = {arm: rows.mean(axis=1) for arm, rows in arrays.items()}
    def throughput(rows):
        return BUDGET * rows[:, 1].sum() / rows[:, 0].sum()

    diffs = []
    rng = np.random.default_rng(1)
    for _ in range(REPEATS):
        idx = rng.integers(len(ids), size=len(ids))
        diffs.append(throughput(means["S"][idx]) - throughput(means["R"][idx]))
    result = {
        "budget": BUDGET, "n_queues": REPEATS, "n_problems": len(ids),
        "mean_correct_per_finite_queue": {k: np.mean(v) for k, v in counts.items()},
        "long_run_correct_per_million_tokens": {k: throughput(v) for k, v in means.items()},
        "long_run_S_minus_R_ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
    }
    output = json.dumps(result, indent=2)
    (DATA / "natcomm_shared_budget.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()

"""Analyse the six new R1-Llama runs under PREREG_L8_MIXED_32K.md."""
import json
from pathlib import Path

import numpy as np


SEEDS = (2711, 2712)


def read_arm(arm, ids):
    seeds = []
    for seed in SEEDS:
        root = Path(f"runs_synth/agent_l832mix_{arm}_s{seed}")
        if not (root / "EVAL_DONE").is_file():
            raise ValueError(f"Incomplete run: {root}")
        records = {}
        for shard in sorted(root.glob("shard_*.jsonl")):
            for line in shard.read_text().splitlines():
                row = json.loads(line)
                key = row["task_id"]
                if key in records or any(len(row[f]) != 4 for f in ("lens", "oks", "fins")):
                    raise ValueError(f"Unexpected records for {key} in {root}")
                records[key] = list(zip(row["lens"], row["oks"], row["fins"]))
        if set(records) != set(ids):
            raise ValueError(f"IDs do not match: {root}")
        seeds.append(np.array([records[k] for k in ids]))
    return np.concatenate(seeds, axis=1)


def indices(n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(100):
        yield rng.integers(n, size=(100, n))


def interval(draws):
    return np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist()


def mixed(base, shortest, random, threshold):
    above = base[:, :, 0] > threshold
    mask = above.any(axis=1) & ~above.all(axis=1)
    n = int(mask.sum())
    out = dict(threshold=float(threshold), n_problems=n, n_per_arm=8*n)
    if n:
        s = shortest[mask, :, 0] > threshold
        r = random[mask, :, 0] > threshold
        diff = 100 * (s.mean(axis=1) - r.mean(axis=1))
        ci = interval([diff[i].mean(axis=1) for i in indices(n, 0)])
        out.update(S_long=int(s.sum()), R_long=int(r.sum()), delta_pp=diff.mean(),
                   ci95=ci, upper_below_zero=ci[1] < 0)
    return out


def main():
    ids = Path("synth/math/test500_ids.txt").read_text().split()
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError("Expected 500 unique evaluation IDs")
    base, s, r = [read_arm(a, ids) for a in ("base", "S", "R")]
    result = {"primary": mixed(base, s, r, np.median(base[:, :, 0])),
              "sensitivity": mixed(base, s, r, 3217)}
    correct = [(a[:, :, 1] * a[:, :, 2]).mean(axis=1) for a in (s, r)]
    lengths = [a[:, :, 0].mean(axis=1) for a in (s, r)]
    def throughput(i):
        return [1e6 * k[i].sum(axis=-1) / n[i].sum(axis=-1) for k, n in zip(correct, lengths)]
    acc_diff = 100 * (correct[0] - correct[1])
    acc_boot, throughput_boot = [], []
    for i in indices(len(ids), 1):
        acc_boot.append(acc_diff[i].mean(axis=1))
        a, b = throughput(i)
        throughput_boot.append(a - b)
    tp = throughput(np.arange(len(ids)))
    ci = interval(acc_boot)
    result["secondary"] = dict(accuracy_pct_SR=[100*k.mean() for k in correct],
                               accuracy_delta_pp=acc_diff.mean(), accuracy_ci95=ci,
                               accuracy_noninferior=ci[0] > -1, correct_per_million_SR=tp,
                               throughput_delta=tp[0]-tp[1], throughput_ci95=interval(throughput_boot))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

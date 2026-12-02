"""Prospective MATH transfer test. Run from the repository root."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


POOL = Path("synth/math/conf4500.jsonl")
IDS = Path("synth/math/phase1200_ids.txt")
FACTORS = {"dler": (4.340, 2788.5 / 1536.5),
           "arora_a02": (1.000, 2788.5 / 1272.5)}
BUDGETS = (1024, 2048, 4096, 8192)


def store_once(path, data):
    """Atomic creation, or verify identical contents on resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"{path} already contains different data")
    finally:
        os.unlink(tmp.name)


def select():
    groups = defaultdict(list)
    for line in POOL.read_text().splitlines():
        row = json.loads(line)
        groups[row["type"], row["level"]].append(row["id"])
    all_ids = [i for group in groups.values() for i in group]
    if len(set(all_ids)) != 4500 or len(all_ids) != 4500:
        raise ValueError("Expected 4500 distinct problem IDs")
    counts = {g: 1200 * len(items) // 4500 for g, items in groups.items()}
    ranked = sorted(groups, key=lambda g: (-(1200 * len(groups[g]) % 4500), g))
    for group in ranked[:1200 - sum(counts.values())]:
        counts[group] += 1
    def order(i):
        return sha256(("phase-transfer-20261201/" + i).encode()).digest()
    selected = sorted(i for g, items in groups.items() for i in sorted(items, key=order)[:counts[g]])
    store_once(IDS, ("\n".join(selected) + "\n").encode())


def read_arm(root, arm, ids, budgets):
    directory = root / f"agent_ncphase1200_{arm}"
    if not (directory / "FORCED_DONE").is_file():
        raise ValueError(f"Incomplete run {directory}")
    rows = np.full((len(ids), len(budgets), 4), np.nan)
    positions = {i: p for p, i in enumerate(ids)}
    with (directory / "forced.jsonl").open() as source:
        for line in source:
            r = json.loads(line)
            sample = int(r["k"])
            key = (positions[r["task_id"]], budgets.index(r["budget"]), sample)
            if sample not in range(4) or np.isfinite(rows[key]) or r["correct_t"] not in (0, 1):
                raise ValueError(f"Invalid record in {directory}: {key}")
            rows[key] = r["correct_t"]
    if not np.isfinite(rows).all():
        raise ValueError(f"Missing samples in {directory}")
    return rows.mean(axis=2) * 100


def predict(base, factor):
    log_budget = math.log2(factor)
    left = math.floor(log_budget)
    weight = log_budget - left
    if not 0 <= log_budget <= 3:
        raise ValueError("Prediction outside measured support")
    return (1 - weight) * base[..., left] + weight * base[..., math.ceil(log_budget)] - base[..., 0]


def save_json(path, data):
    store_once(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "predict", "score"))
    parser.add_argument("--root", type=Path, default=Path("runs_synth"))
    parser.add_argument("--out", type=Path, default=Path("paper_brevity/data/phase_transfer"))
    args = parser.parse_args()
    if args.stage == "select":
        select()
        return
    ids = IDS.read_text().splitlines()
    if len(ids) != 1200 or len(set(ids)) != 1200:
        raise ValueError("Expected 1200 unique frozen IDs")
    base = read_arm(args.root, "r1base", ids, BUDGETS)
    predictions = {arm: {name: float(predict(base.mean(axis=0), factor))
                         for name, factor in zip(("drift", "median"), factors)}
                   for arm, factors in FACTORS.items()}
    packet = dict(gains_points=predictions, factors=FACTORS,
                  ids_sha256=sha256(IDS.read_bytes()).hexdigest(),
                  baseline_by_budget=dict(zip(map(str, BUDGETS), base.mean(axis=0).tolist())))
    frozen = args.out / "predictions.json"
    if args.stage == "predict":
        save_json(frozen, packet)
        return
    if json.loads(frozen.read_text()) != json.loads(json.dumps(packet)):
        raise ValueError("Frozen predictions disagree with baseline")
    output = {}
    for arm, (drift, median) in FACTORS.items():
        obs = read_arm(args.root, arm, ids, (1024,))[:, 0] - base[:, 0]
        drift_res = obs - predict(base, drift)
        median_res = obs - predict(base, median)
        rng = np.random.default_rng(0)
        diffs = []
        for batch in range(100):
            idx = rng.integers(len(ids), size=(100, len(ids)))
            diffs.extend(abs(median_res[idx].mean(axis=1)) - abs(drift_res[idx].mean(axis=1)))
        ci = np.percentile(diffs, [2.5, 97.5])
        output[arm] = dict(observed_gain=float(obs.mean()), predictions=predictions[arm],
                           abs_error_drift=float(abs(drift_res.mean())),
                           abs_error_median=float(abs(median_res.mean())),
                           median_error_minus_drift_error=float(abs(median_res.mean()) - abs(drift_res.mean())),
                           ci95=ci.tolist(), supported=bool(ci[0] > 0 if arm == "dler" else ci[1] < 0))
    save_json(args.out / "result.json", output)


if __name__ == "__main__":
    main()

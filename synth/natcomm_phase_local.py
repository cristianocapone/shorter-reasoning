"""Exploratory CPU-only phase-model check on archived MMLU-Pro generations."""
import hashlib
import json
from pathlib import Path

import numpy as np

import natcomm_ext_mmlu_analysis as strict
import natcomm_ext_mmlu_lenient as lenient
from natcomm_phase_ddm import fit
from natcomm_phase_transfer import FACTORS

ROOT = Path("runs_synth_mmlu/runs_synth")
OUTPUT = Path("paper_brevity/data/natcomm_phase_local.json")
ARMS = ("r1base", *FACTORS)
BUDGETS = (1024, 2048, 4096, 8192, 16384)


def lengths(arm):
    data = {}
    folder = ROOT / f"agent_ncxm_{arm}_s0"
    for shard in sorted(folder.glob("shard_*.jsonl")):
        for line in shard.read_text().splitlines():
            row = json.loads(line)
            key = row["task_id"]
            if key in data or len(row["lens"]) != 4 or len(row["fins"]) != 4:
                raise ValueError(f"Unexpected samples at {key}")
            data[key] = (np.array(row["lens"]) / 1000, ~np.array(row["fins"], dtype=bool))
    return data


def rescaled_gain(curves, factor, t):
    target = factor * t
    if not BUDGETS[0] <= target <= BUDGETS[-1]:
        return None
    pos = np.log2(target / BUDGETS[0])
    left, right = int(np.floor(pos)), int(np.ceil(pos))
    w = pos - left
    return (1-w)*curves[:, left] + w*curves[:, right] - curves[:, BUDGETS.index(t)]


def compare(curves, arm, factors, t):
    base = curves["r1base"]
    actual = curves[arm][:, BUDGETS.index(t)] - base[:, BUDGETS.index(t)]
    preds = [rescaled_gain(base, k, t) for k in factors]
    result = {"observed_gain": float(actual.mean()),
              "predicted_gain": {name: None if p is None else float(p.mean())
                                 for name, p in zip(("drift", "median"), preds)}}
    if any(p is None for p in preds):
        return result
    drift_error, median_error = [actual - p for p in preds]
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(100):
        ix = rng.integers(len(actual), size=(100, len(actual)))
        draws.extend(abs(median_error[ix].mean(axis=1)) - abs(drift_error[ix].mean(axis=1)))
    result.update(median_error_minus_drift_error=float(abs(median_error.mean()) - abs(drift_error.mean())),
                  ci95=np.percentile(draws, (2.5, 97.5)).tolist())
    return result


def main():
    data = {arm: lengths(arm) for arm in ARMS}
    ids = sorted(data["r1base"])
    assert len(ids) == 500 and all(set(data[a]) == set(ids) for a in ARMS)
    ordered = sorted(ids, key=lambda x: hashlib.sha256(("phase-local-20261201/" + x).encode()).digest())
    train, test = ordered[:250], ordered[250:]
    fits = {a: fit(data[a], train) for a in ARMS}
    medians = {a: np.median([data[a][i][0] for i in train]) for a in ARMS}
    adapted = {a: (float(np.median(fits[a]["v"] / fits["r1base"]["v"])),
                   float(medians["r1base"] / medians[a])) for a in FACTORS}
    output = {"calibration_ids": train, "held_out_ids": test,
              "factor_order": ["drift", "median"], "results": {},
              "bootstrap": "10000 paired problem draws, seed 0, conditional on calibration factors",
              "factors": {"from_math": FACTORS, "from_mmlu_lengths": adapted}}
    for name, grade in (("boxed", strict.per_problem), ("explicit_letter", lenient.per_problem)):
        by_arm = {a: grade(ROOT, a, 24) for a in ARMS}
        for a in ARMS:
            assert set(by_arm[a]) == set(ids)
            expected = "natcomm_ext_mmlu" + ("_lenient" if name == "explicit_letter" else "")
            archived = json.loads((OUTPUT.parent / (expected + ".json")).read_text())["arms"][a]
            for t in BUDGETS:
                observed = np.mean([by_arm[a][i][t][2] for i in ids]) * 100
                if abs(observed - archived[str(t)]["forced"]) > 0.006:
                    raise ValueError(f"Archived accuracy mismatch: {name}, {a}, {t}")
        output["results"][name] = {}
        for case, factors, cohort in (("transfer_math_500", FACTORS, ids),
                                      ("local_calibration_250_test_250", adapted, test)):
            curves = {a: np.array([[by_arm[a][i][b][2] * 100 for b in BUDGETS] for i in cohort]) for a in ARMS}
            output["results"][name][case] = {
                a: {str(t): compare(curves, a, k, t) for t in (1024, 2048)}
                for a, k in factors.items()}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()

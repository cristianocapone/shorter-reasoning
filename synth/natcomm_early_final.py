"""Exploratory paired early/final outcomes on MATH-500, using existing 32k samples."""
from collections import Counter
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "paper_brevity" / "data"


def summarize(arm, budget):
    counts = Counter()
    seen = set()
    for seed in (0, 1):
        path = DATA / "nc32_records" / f"agent_nc32_q4_{arm}_s{seed}" / "forced.jsonl"
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["budget"] != budget:
                    continue
                key = (seed, row["task_id"], row["k"])
                if key in seen:
                    raise ValueError(f"Duplicate sample {key}")
                seen.add(key)
                if row["status"] == "forced" and row["finish_reason"] == "stop":
                    early, final = row["correct_t"], row["correct"]
                    if early not in (0, 1) or final not in (0, 1):
                        raise ValueError(f"Missing score for {key}")
                    counts[f"{int(early)}{int(final)}"] += 1
    if len(seen) != 4000 or len({k[1] for k in seen}) != 500:
        raise ValueError(f"Incomplete cohort for {arm} at {budget}")
    return {"total": len(seen), "eligible": sum(counts.values()), "early_final": dict(sorted(counts.items()))}


if __name__ == "__main__":
    results = {arm: {t: summarize(arm, t) for t in (4096, 8192)} for arm in ("base", "S", "R", "L")}
    (DATA / "natcomm_early_final.json").write_text(json.dumps(results, indent=2) + "\n")

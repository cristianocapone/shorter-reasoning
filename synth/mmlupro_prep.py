#!/usr/bin/env python3
"""Problem set for the out-of-domain test of published length-reduction methods (PREREG_EXT_MMLUPRO.md):
500 questions drawn with numpy default_rng(0) from the MMLU-Pro test split (TIGER-Lab/MMLU-Pro), categories physics,
chemistry, biology, computer science and engineering (no mathematics). Each question is written with its options
labelled (A), (B), ... and an instruction to answer with the letter; the reference answer is the letter.
    python3 synth/mmlupro_prep.py PATH/TO/test-00000.parquet
Writes synth/math/mmlupro_sci500.jsonl (id, problem, answer, level, type) and synth/math/mmlupro_sci500_ids.txt.
Grade with MATH_MC=1 (math_harvest.correct compares the letter in the last \\boxed{}).
"""
import json, sys
import numpy as np
import pyarrow.parquet as pq

CATS = ("physics", "chemistry", "biology", "computer science", "engineering")
LET = "ABCDEFGHIJ"
rows = [r for r in pq.read_table(sys.argv[1]).to_pylist() if r["category"] in CATS]
rows.sort(key=lambda r: int(r["question_id"]))
idx = np.random.default_rng(0).permutation(len(rows))[:500]
out = []
for i in sorted(idx):
    r = rows[i]
    opts = r["options"]
    if isinstance(opts, str):
        import ast
        opts = ast.literal_eval(opts)
    body = r["question"].strip() + "\n\nOptions:\n" + "\n".join(f"({LET[k]}) {o}" for k, o in enumerate(opts)) \
        + "\n\nAnswer with the letter of the correct option."
    out.append(dict(id=f"mp_{r['question_id']}", problem=body, answer=r["answer"].strip(), level=r["category"],
                    type=r["category"]))
with open("synth/math/mmlupro_sci500.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
open("synth/math/mmlupro_sci500_ids.txt", "w").write("\n".join(o["id"] for o in out) + "\n")
from collections import Counter
print(len(out), Counter(o["type"] for o in out), Counter(o["answer"] for o in out).most_common(3))

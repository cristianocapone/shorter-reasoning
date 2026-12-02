#!/usr/bin/env python3
"""EXPLORATORY sensitivity analysis of the MMLU-Pro test of published methods (not pre-registered; written 2026-12-01
after the pre-registered result was known). The pre-registered grader (MATH_MC=1) credits only an option letter in the
last \\boxed{}. Many answers state the letter without a box ("The correct answer is (C) ...", "**C) ...**",
"Answer: B"), so they were scored as wrong. Here every answer is graded leniently: the letter in the last \\boxed{} if
there is one, otherwise the last explicitly stated option letter in the answer part (text after the last </think>,
or the forced answer). Everything else (rows, budgets, scorings, contrasts, statistic D, bootstrap) is as in
synth/natcomm_ext_mmlu_analysis.py, whose functions are reused.

    python3 synth/natcomm_ext_mmlu_lenient.py [--root runs_synth] [--out paper_brevity/data/natcomm_ext_mmlu_lenient.json]
Needs the saved texts (shard_*.texts.jsonl.gz) and forced.jsonl (forced_text) of each arm.
"""
import argparse, glob, gzip, json, os, re, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import natcomm_ext_mmlu_analysis as A          # noqa: E402
from math_harvest import boxed, mc_letter      # noqa: E402

PATS = [re.compile(p, re.I | re.M) for p in (
    r"(?:answer|option|choice)\s*(?:is|would be|should be)?\s*[:\-]?\s*\**\s*\(\s*([A-J])\s*\)",
    r"(?:answer|option|choice)\s*(?:is|would be|should be)?\s*[:\-]?\s*\**\s*([A-J])(?![A-Za-z])",
    r"\*\*\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])",
    r"^\s*\(?\s*([A-J])\s*\)?\s*[.:)]?\s*$",
)]


def answer_part(text):
    return text.split("</think>")[-1] if "</think>" in text else text[-800:]


def lenient_letter(text):
    if text is None:
        return None
    part = answer_part(str(text))
    b = boxed(part)
    if b is not None:
        L = mc_letter(b)
        if L:
            return L
    best = None
    for p in PATS:
        for m in p.finditer(part):
            if best is None or m.start() > best[0]:
                best = (m.start(), m.group(1).upper())
    return best[1] if best else None


def per_problem(root, arm, nstop):
    texts, ref = {}, {}
    for f in glob.glob(f"{root}/agent_ncxm_{arm}_s0/shard_*.texts.jsonl.gz"):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            texts[(r["task_id"], str(r["k"]))] = r["text"]
            ref[r["task_id"]] = str(r["answer"]).strip().upper()
    acc = defaultdict(lambda: defaultdict(lambda: np.zeros(6)))
    agree = [0, 0]
    for line in open(f"{root}/agent_ncxm_{arm}_s0/forced.jsonl"):
        r = json.loads(line)
        st = r["status"]
        if st == "not_evaluable" or r["correct_t"] is None:
            continue
        fin = st == "finished"
        src = texts.get((r["task_id"], str(r["k"]))) if fin else r.get("forced_text")
        ok = lenient_letter(src) == ref[r["task_id"]]
        if r["correct_t"]:                     # strict-correct rows must stay correct
            agree[0] += ok; agree[1] += 1
        if fin:
            tok = r["n_tokens"]
        elif st == "forced":
            tok = r["prefix_tokens"] + (nstop or 0) + r["forced_tokens"]
        else:
            tok = r["prefix_tokens"] + r["forced_tokens"]
        acc[r["task_id"]][r["budget"]] += np.array([fin and ok, r["truncated_t"] or 0, ok, fin, tok, 1.0])
    print(f"{arm}: lenient agrees with strict on {agree[0]}/{agree[1]} strictly correct rows")
    return {t: {b: v[:5] / v[5] for b, v in bb.items()} for t, bb in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_synth")
    ap.add_argument("--out", default="paper_brevity/data/natcomm_ext_mmlu_lenient.json")
    a = ap.parse_args()
    A.per_problem = per_problem               # same analysis, lenient grading
    sys.argv = [sys.argv[0], "--root", a.root, "--out", a.out]
    A.main()
    res = json.load(open(a.out))
    res["note"] = "EXPLORATORY lenient grading (synth/natcomm_ext_mmlu_lenient.py); 'credited' column unchanged (strict)"
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

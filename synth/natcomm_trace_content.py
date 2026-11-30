#!/usr/bin/env python3
"""Exploratory (2026-11-27): what fills the long attempts? Per sample of the Qwen3-4B 32k generations (untouched, S, R, L,
seeds 0 and 1), from the saved texts: where the graded answer first appears (ans_tok, from the records), how many tokens
follow it, and how often the reasoning uses verification and redirection markers before and after that point.
Run on Leonardo from the repository root (reads runs_synth/agent_nc32_q4_<arm>_s<seed>/shard_*.{jsonl,texts.jsonl.gz}):
    python3 synth/natcomm_trace_content.py   -> paper_brevity/data/natcomm_trace_content.jsonl (one compact row per sample,
                                                no text) and a printed summary
"""
import glob, gzip, json, os, re, sys
from collections import defaultdict

ARMS = ("base", "S", "R", "L")
SEEDS = (0, 1)
MARKERS = {
    "wait": r"\bwait\b",
    "check": r"\b(let me|let's|i should|i'll|we should)\s+(double[- ]?check|check|verify|confirm|make sure)\b|\bdouble[- ]?check",
    "alternatively": r"\balternatively\b|\banother (way|approach|method)\b",
    "hmm": r"\bhmm+\b",
    "but": r"(?:^|[.!?]\s+)but\b",
}
RX = {k: re.compile(v, re.I | re.M) for k, v in MARKERS.items()}


def boxed_last(text):
    for part in ([text.split("</think>")[-1]] if "</think>" in text else []) + [text]:
        i = part.rfind("\\boxed")
        if i < 0:
            continue
        j = part.find("{", i)
        if j < 0:
            continue
        d = 0
        for k in range(j, len(part)):
            d += part[k] == "{"; d -= part[k] == "}"
            if d == 0:
                return part[j + 1:k]
    return None


def first_char_of_answer(text, ans):
    """Earliest character where the final boxed answer appears as a \\boxed{} or literally (simple, conservative)."""
    if not ans:
        return None
    best = None
    for m in re.finditer(re.escape("\\boxed{" + ans + "}"), text):
        best = m.start(); break
    lit = ans.strip()
    if lit:
        pat = re.compile(r"(?<![\w\\./^_])" + re.escape(lit) + r"(?![\w/^])")
        m = pat.search(text)
        if m and (best is None or m.start() < best):
            best = m.start()
    return best


def main():
    out = open("paper_brevity/data/natcomm_trace_content.jsonl", "w")
    summ = defaultdict(lambda: defaultdict(list))
    for arm in ARMS:
        for s in SEEDS:
            d = f"{os.environ.get('NC_ROOT', 'runs_synth')}/agent_nc32_q4_{arm}_s{s}"
            rec = {}
            for f in glob.glob(f"{d}/shard_*.jsonl"):
                for l in open(f):
                    r = json.loads(l)
                    for k in range(len(r["lens"])):
                        rec[(r["task_id"], k)] = dict(n=r["lens"][k], ok=r["oks"][k], fin=r["fins"][k],
                                                      ans_tok=(r.get("ans_tok") or [None] * len(r["lens"]))[k])
            n_txt = 0
            for f in glob.glob(f"{d}/shard_*.texts.jsonl.gz"):
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            t = json.loads(line)
                        except ValueError:
                            continue
                        key = (t["task_id"], t["k"])
                        if key not in rec:
                            continue
                        text = t["text"]; think = text.split("</think>")[0]
                        a = boxed_last(text); c = first_char_of_answer(think, a)
                        cut = c if c is not None else len(think)
                        row = dict(arm=arm, seed=s, task_id=key[0], k=key[1], **rec[key],
                                   chars=len(think), ans_char=c,
                                   **{f"{m}_before": len(RX[m].findall(think[:cut])) for m in MARKERS},
                                   **{f"{m}_after": len(RX[m].findall(think[cut:])) for m in MARKERS})
                        out.write(json.dumps(row) + "\n"); n_txt += 1
                        long_ = row["n"] > 3217
                        g = summ[(arm, "long" if long_ else "short")]
                        g["n"].append(row["n"])
                        if row["ans_tok"] is not None and row["ok"]:
                            g["ans_tok"].append(row["ans_tok"]); g["after_tok"].append(row["n"] - row["ans_tok"])
                        for m in MARKERS:
                            g[f"{m}_before"].append(row[f"{m}_before"]); g[f"{m}_after"].append(row[f"{m}_after"])
            print(arm, s, "texts matched:", n_txt, flush=True)
    out.close()
    import statistics as st
    for (arm, path), g in sorted(summ.items()):
        med = lambda v: st.median(v) if v else float("nan")
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        print(f"{arm:4s} {path:5s} n={len(g['n']):5d} median len {med(g['n']):7.0f} | correct: median first-answer tok "
              f"{med(g['ans_tok']):7.0f}, median tokens after {med(g['after_tok']):7.0f}, share after "
              f"{mean([a / (a + b) for a, b in zip(g['after_tok'], g['ans_tok']) if a + b > 0]):.2f} | "
              + " ".join(f"{m} {mean(g[m + '_before']):.1f}/{mean(g[m + '_after']):.1f}" for m in MARKERS))


if __name__ == "__main__":
    main()

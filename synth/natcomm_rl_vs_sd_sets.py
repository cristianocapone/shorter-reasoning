#!/usr/bin/env python3
"""Training sets for the RL-versus-self-distillation test (paper_brevity/natcomm/PREREG_RL_VS_SD.md).

From the saved texts of the harvest (R1-Distill-Qwen-1.5B on 2,000 MATH training problems, 16k cap):
  S     the verified solution with the fewest generated tokens (ties: lowest sample index)
  R     one verified solution per problem drawn with numpy default_rng(0), problems sorted by id
  sham  = S (trained with learning rate 0 for one step)
Verified = finish_reason 'stop' and graded correct. User message = the evaluation prompt (synth/math_harvest.py
PROMPT_DEFAULT); target = generated text, preceded by "<think>\\n" when the chat template's generation prompt does not
already end with it (the evaluation prefills it). Refuses to write if the tokenizer does not round-trip generated texts
(the transformers-5 space-dropping trap) or if a set file already exists with different content.
    python3 synth/natcomm_rl_vs_sd_sets.py --texts 'runs_synth/agent_ncsd_harv_s0/shard_*.texts.jsonl.gz' \
        --data synth/math/train2000.jsonl --tokenizer $EXT/deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B \
        --out-dir runs_synth/natcomm_sets
Writes <out-dir>/sd_{S,R,sham}.jsonl (records task_id, trajectories=[{rounds, tokens, turns}]) and sd_stats.json.
"""
import argparse, glob, gzip, hashlib, json, os, sys
from collections import defaultdict
import numpy as np

PROMPT_DEFAULT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def build(a):
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "math_harvest.py")).read()
    if 'PROMPT_DEFAULT = "{problem}\\n\\nPlease reason step by step, and put your final answer within \\\\boxed{{}}."' not in src:
        sys.exit("the evaluation prompt in synth/math_harvest.py differs from PROMPT_DEFAULT here: refusing")
    data = {json.loads(l)["id"]: json.loads(l) for l in open(a.data)}
    by = defaultdict(list)
    n_rows = 0
    for f in sorted(glob.glob(a.texts)):
        for line in gzip.open(f, "rt"):
            r = json.loads(line); n_rows += 1
            if r["finish_reason"] == "stop" and r["correct"]:
                by[r["task_id"]].append((int(r["n_tokens"]), int(r["k"]), r["text"]))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    probe = [t for v in list(by.values())[:20] for _, _, t in v[:1]]
    bad = [t for t in probe if tok.decode(tok(t, add_special_tokens=False)["input_ids"]) != t]
    if bad:
        sys.exit(f"tokenizer does not round-trip {len(bad)}/{len(probe)} texts (transformers-5 trap?): refusing")
    gen = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True,
                                  enable_thinking=True)
    prefix = "" if gen.endswith("<think>\n") else "<think>\n"
    rng = np.random.default_rng(0)
    sets = {"S": [], "R": []}
    for tid in sorted(by):
        v = sorted(by[tid])                                   # (tokens, k, text): fewest tokens, then lowest k
        pickR = v[int(rng.integers(len(v)))]
        for name, (ntok, k, text) in (("S", v[0]), ("R", pickR)):
            user = {"role": "user", "content": PROMPT_DEFAULT.format(problem=data[tid]["problem"])}
            sets[name].append(dict(task_id=tid, trajectories=[dict(rounds=1, tokens=ntok, k=k, turns=[
                user, {"role": "assistant", "content": prefix + text}])]))
    sets["sham"] = sets["S"]
    os.makedirs(a.out_dir, exist_ok=True)
    stats = dict(harvest_rows=n_rows, problems_in_data=len(data), problems_with_verified=len(by), think_prefix=bool(prefix),
                 generation_prompt_tail=gen[-40:])
    for name, recs in sets.items():
        path = os.path.join(a.out_dir, f"sd_{name}.jsonl")
        body = "".join(json.dumps(r) + "\n" for r in recs)
        if os.path.exists(path) and open(path).read() != body:
            sys.exit(f"{path} exists with different content: refusing to overwrite")
        open(path, "w").write(body)
        L = np.array([r["trajectories"][0]["tokens"] for r in recs])
        stats[name] = dict(examples=len(recs), target_tokens_mean=round(float(L.mean()), 1),
                           target_tokens_median=float(np.median(L)), target_tokens_p90=float(np.percentile(L, 90)),
                           sha256=hashlib.sha256(body.encode()).hexdigest())
    json.dump(stats, open(os.path.join(a.out_dir, "sd_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--out-dir", required=True)
    build(ap.parse_args())

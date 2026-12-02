"""Distil the code-loop teacher (Qwen3.8-27B) into a student (Qwen3.5-9B) with LoRA SFT on verified trajectories.

One training sample per assistant turn, reproducing exactly what the teacher saw and wrote:
  context = chat template of [system, user, (assistant visible text, user feedback)*] + generation prompt
            (earlier assistant turns WITHOUT their reasoning — the agent strips it from the history)
  target  = the teacher's raw completion for that turn (reasoning, `</think>`, visible answer + code) + <|im_end|>
Loss only on target tokens. Trajectories come from `synth/solve_agent.py --harvest` records (exact on demos AND test).

torchrun --nproc_per_node 4 distill/sft_student.py --model M --data 'runs_synth/agent_harv*/shard_*.jsonl' --out OUT
"""
import argparse, glob, json, math, os, random, re, time
import torch
import torch.distributed as dist


def visible(text):
    return text.split("</think>")[-1].strip() if "</think>" in text else text.strip()


def build_samples(paths, tok, max_len, tkw, shortest=False, max_traj_tokens=0, max_msg_tokens=0, per_task=1, select="shortest", task_cap=0, seed=0):
    samples, skipped, n_traj = [], 0, 0
    recs = []
    for p in paths:
        for line in open(p):
            if line.strip():
                recs.append(json.loads(line))
    if shortest:   # brevity self-distillation: per task keep the `per_task` cheapest verified trajectories (over all runs)
        cand = {}
        for r in recs:
            for tr in r.get("trajectories", []):
                if max_traj_tokens and tr.get("tokens", 0) > max_traj_tokens:
                    continue
                if max_msg_tokens and max(len(t["content"]) for t in tr["turns"] if t["role"] == "assistant") / 3.6 > max_msg_tokens:
                    continue                                           # "think less per message": every message short
                cand.setdefault(r["task_id"], []).append(tr)
        import random as _r
        rng = _r.Random(seed)
        if task_cap:   # control runs: same task set as brevity (tasks with a verified trajectory <= task_cap tokens)
            cand = {t: v for t, v in cand.items() if min(tr.get("tokens", 1e18) for tr in v) <= task_cap}
        def pick(v):
            v = sorted(v, key=lambda tr: tr.get("tokens", 1e18))
            if select == "longest":
                return v[::-1][:per_task]
            if select == "random":
                return rng.sample(v, min(per_task, len(v)))
            return v[:per_task]
        recs = [dict(task_id=tid, trajectories=pick(v)) for tid, v in sorted(cand.items())]
    for r in recs:
            for tr in r.get("trajectories", []):
                n_traj += 1
                turns = tr["turns"]
                hist = [] if (turns and turns[0]["role"] == "system") or os.environ.get("SFT_NO_SYS") else \
                    [{"role": "system", "content": "You are an expert at solving ARC (Abstraction and Reasoning Corpus) puzzles by writing Python."}]
                for m in turns:
                    if m["role"] == "assistant":
                        ctx = tok.apply_chat_template(hist, tokenize=True, add_generation_prompt=True, **tkw)
                        ctx = ctx["input_ids"] if hasattr(ctx, "keys") else ctx
                        tgt = tok(m["content"] + os.environ.get("SFT_END", "<|im_end|>\n"), add_special_tokens=False)["input_ids"]   # non-Qwen: SFT_END=<eos>
                        if len(ctx) + len(tgt) <= max_len:
                            samples.append((list(ctx), list(tgt), r["task_id"]))
                        else:
                            skipped += 1
                        hist.append({"role": "assistant", "content": visible(m["content"])})
                    else:
                        hist.append(m)
    return samples, skipped, n_traj


def chunked_loss(model, ids, tgt, n_ctx, chunk=2048):
    """Cross-entropy on the target tokens only, without materialising the full (seq x 248k-vocab) logits:
    run the decoder to the last hidden state, then project + CE in checkpointed chunks of target positions."""
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model()
    body = base.model if hasattr(base, "model") else base
    h = body(input_ids=ids, use_cache=False).last_hidden_state[0]      # (L, d)
    h = h[n_ctx - 1 : n_ctx - 1 + len(tgt)]                            # position i predicts token i+1
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else base.lm_head
    def piece(hc, yc):
        return torch.nn.functional.cross_entropy(head(hc).float(), yc.to(hc.device), reduction="sum")
    total = 0.0; h = h.to(head.weight.device)
    for i in range(0, len(tgt), chunk):
        total = total + checkpoint(piece, h[i : i + chunk], tgt[i : i + chunk], use_reentrant=False)
    return total / len(tgt)


def load_model(path, dtype, dequant=False, **kw):
    from transformers import AutoModelForCausalLM
    if dequant:   # compressed-tensors (W4A16) checkpoint dequantised to bf16 on load: train an adapter against the exact
        from transformers import CompressedTensorsConfig          # weights the quantised base will have at inference
        kw["quantization_config"] = CompressedTensorsConfig(run_compressed=False)
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa", **kw)
    except Exception as e:                                             # multimodal checkpoint: take the text model
        print("AutoModelForCausalLM failed:", type(e).__name__, str(e)[:200], flush=True)
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, attn_implementation="sdpa", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=24576); ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=64); ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="build the dataset and print stats only")
    ap.add_argument("--deadline-min", type=float, default=0, help="save a resumable checkpoint and exit after this many minutes")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--exclude-ids", default=None, help="file of task ids never to train on (the dev split)")
    ap.add_argument("--shortest-per-task", action="store_true", help="brevity SFT: keep one trajectory per task, the one with fewest tokens")
    ap.add_argument("--max-traj-tokens", type=int, default=0, help="drop verified trajectories longer than this (generated tokens)")
    ap.add_argument("--max-msg-tokens", type=int, default=0, help="drop trajectories with any assistant message longer than this (~chars/3.6)")
    ap.add_argument("--per-task", type=int, default=1, help="with --shortest-per-task: keep this many cheapest trajectories per task")
    ap.add_argument("--select", default="shortest", choices=["shortest", "random", "longest"], help="with --shortest-per-task: which verified trajectory per task (controls)")
    ap.add_argument("--task-cap", type=int, default=0, help="with --shortest-per-task: keep only tasks whose shortest verified trajectory has <= this many tokens")
    ap.add_argument("--model-parallel", action="store_true", help="one process, layers spread over all visible GPUs (model too big for one GPU)")
    ap.add_argument("--dequant", action="store_true", help="base is a compressed-tensors W4A16 checkpoint: dequantise to bf16 on load")
    a = ap.parse_args()
    ddp = "RANK" in os.environ
    if ddp:
        import datetime; dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2)); rank, world = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tkw = {"enable_thinking": True, "preserve_thinking": False}
    # --data: comma-separated globs; "glob@K" repeats those files K times (upweighting). Dev-set ids are refused.
    paths = []
    for spec in a.data.split(","):
        g, _, k = spec.rpartition("@") if "@" in spec else (spec, "", "1")
        paths += sorted(glob.glob(g)) * int(k)
    cache = os.path.join(a.out, "samples_cache.pt")                    # resumed chain jobs skip the (minutes-long) tokenisation
    if os.path.exists(cache):
        samples, skipped, n_traj = torch.load(cache, weights_only=False)
    else:
        samples, skipped, n_traj = build_samples(paths, tok, a.max_len, tkw, a.shortest_per_task, a.max_traj_tokens, a.max_msg_tokens, a.per_task, a.select, a.task_cap, a.seed)
        if rank == 0 and not a.dry:
            os.makedirs(a.out, exist_ok=True); torch.save((samples, skipped, n_traj), cache + ".tmp"); os.replace(cache + ".tmp", cache)
    if a.exclude_ids:
        bad = set(open(a.exclude_ids).read().split()); before = len(samples)
        samples = [x for x in samples if x[2] not in bad and x[2].split("_")[0] not in bad]
        if rank == 0: print(f"excluded {before - len(samples)} samples whose task (or NVARC seed) is in {a.exclude_ids}", flush=True)
    tasks = {s[2] for s in samples}; ntok = sum(len(s[1]) for s in samples); ctx = sum(len(s[0]) for s in samples)
    if rank == 0:
        print(f"{n_traj} trajectories from {len(tasks)} tasks -> {len(samples)} samples (skipped {skipped} > {a.max_len} tokens) | "
              f"target tokens {ntok/1e6:.1f}M, context tokens {ctx/1e6:.1f}M", flush=True)
    if a.dry:
        return
    random.Random(a.seed).shuffle(samples)
    n_total = len(samples)
    samples = samples[rank::world]
    if a.model_parallel:
        model = load_model(a.model, torch.bfloat16, dequant=a.dequant, device_map="auto")
        dev = next(model.parameters()).device
        if rank == 0: print("model parallel over", sorted({str(p.device) for p in model.parameters()}), flush=True)
    else:
        model = load_model(a.model, torch.bfloat16, dequant=a.dequant).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    from peft import LoraConfig, get_peft_model
    tm = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkvz", "in_proj_ba", "out_proj")
          if any(k.endswith(n) for k, _ in model.named_modules())]
    if a.seed:   # training replicates: the LoRA init follows the seed (seed 0 keeps torch's default, as in the original arms)
        torch.manual_seed(a.seed)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, target_modules=tm, task_type="CAUSAL_LM"))
    if rank == 0:
        model.print_trainable_parameters(); print("LoRA targets:", tm, flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps = a.max_steps or math.ceil(n_total * a.epochs / (a.accum * world))   # same on every rank (per-rank lengths differ by 1 -> deadlock)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ck = os.path.join(a.out, "resume"); start = 0
    if os.path.exists(os.path.join(ck, "state.pt")):                  # resume: LoRA weights + optimizer + schedule + data position
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(os.path.join(ck, "adapter_model.safetensors")))
        st = torch.load(os.path.join(ck, "state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"][rank] if isinstance(st["opt"], list) else st["opt"]); sched.load_state_dict(st["sched"]); start = st["step"]
        if rank == 0: print(f"resumed at step {start}/{steps}", flush=True)
    model.train(); t0 = time.time(); i = start * a.accum; run_loss = run_tok = 0.0

    def save_resume(step_done):
        if ddp: dist.barrier()
        if rank == 0:
            os.makedirs(ck, exist_ok=True); model.save_pretrained(ck)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step_done}, os.path.join(ck, "state.pt"))
            print(f"checkpoint saved at step {step_done}", flush=True)
        if ddp: dist.barrier()

    for step in range(start, steps):
        stop = torch.tensor([1.0 if (a.deadline_min and (time.time() - t0) / 60 > a.deadline_min) else 0.0], device=dev)
        if ddp:
            dist.broadcast(stop, src=0)                                # all ranks take rank 0's decision (else deadlock)
        if stop.item() > 0:
            save_resume(step)
            if ddp: dist.destroy_process_group()
            return
        for _ in range(a.accum):
            c, t, _ = samples[i % len(samples)]; i += 1
            ids = torch.tensor([c + t], device=dev); tgt = torch.tensor(t, device=dev)
            loss = chunked_loss(model, ids, tgt, len(c))
            (loss / a.accum).backward()
            run_loss += loss.item() * len(t); run_tok += len(t)
        if ddp and world > 1:
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if rank == 0 and (step % 5 == 0 or step == steps - 1):
            print(f"step {step+1}/{steps} | loss {run_loss/max(run_tok,1):.4f} | lr {sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s", flush=True)
            run_loss = run_tok = 0.0
        if rank == 0 and (step + 1) % 100 == 0:
            model.save_pretrained(a.out + "/adapter")
    save_resume(steps)
    if rank == 0 and a.no_merge:
        model.save_pretrained(a.out + "/adapter"); tok.save_pretrained(a.out + "/adapter"); print("DONE (no merge)", flush=True)
    elif rank == 0:
        model.save_pretrained(a.out + "/adapter"); tok.save_pretrained(a.out + "/adapter")
        print("merging LoRA into the base weights ...", flush=True)
        merged = model.merge_and_unload(); merged.save_pretrained(a.out + "/merged", safe_serialization=True); tok.save_pretrained(a.out + "/merged")
        for f in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja", "generation_config.json"):
            src = os.path.join(a.model, f)
            if os.path.exists(src) and not os.path.exists(os.path.join(a.out, "merged", f)):
                open(os.path.join(a.out, "merged", f), "wb").write(open(src, "rb").read())
        print("DONE", flush=True)
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()

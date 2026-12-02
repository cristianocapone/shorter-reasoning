#!/bin/bash
# RL versus self-distillation on the same starting model (pre-registration paper_brevity/natcomm/PREREG_RL_VS_SD.md;
# analysis synth/natcomm_rl_vs_sd_analysis.py). Minimal design: R1-Distill-Qwen-1.5B, harvest 1,000 MATH training
# problems at the 8k evaluation cap -> shortest (S) and random (R) sets -> LoRA students -> MATH-500 at 8k with the
# settings of run_natcomm_ext.sh -> analysis against the existing ncx_r1base_s0 / ncx_arora_a0_s0 censored at 8k.
#   prereg   write the SHA-256 of protocol, scripts, launcher and problem files with a UTC timestamp to logs/PREREG_RL_VS_SD.sha256
#   run      harvest; stops after it if it cost more than 60 CPUh (RLSD_GO=1 resumes past the gate, author's decision);
#            sets; training; evaluations; analysis
#   nohup bash leonardo/run_natcomm_rl_vs_sd.sh run > logs/run_natcomm_rl_vs_sd.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."; source leonardo/natcomm_lib.sh
LANE=${1:?lane: prereg | run}
EXT=$WORK/ccapone0/hf/ext; M=$EXT/deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B; SETS=runs_synth/natcomm_sets
NC_TIER=RLSD; NC_CAP_RLSD=${NC_CAP_RLSD:-150}
export SFT_NO_SYS=1 SFT_END="<｜end▁of▁sentence｜>" VLLM_DTYPE=bfloat16
SFT="--lora-r 32 --lora-alpha 64 --lr 5e-5 --accum 2 --no-merge"
FILES="paper_brevity/natcomm/PREREG_RL_VS_SD.md synth/natcomm_rl_vs_sd_sets.py synth/natcomm_rl_vs_sd_analysis.py
       synth/natcomm_phase_ddm.py synth/math_harvest.py synth/forced_answer.py distill/sft_student.py
       leonardo/run_natcomm_rl_vs_sd.sh synth/math/train2000.jsonl synth/math/train1000_sd_ids.txt
       synth/math/test500.jsonl synth/math/test500_ids.txt"
case $LANE in
prereg)
  f=logs/PREREG_RL_VS_SD.sha256
  [ -f "$f" ] && { nc_log "$f exists, not overwritten"; cat "$f"; exit 0; }
  for x in $FILES; do nc_need "$x" "pre-registered file" || exit 1; done
  for x in ncx_r1base_s0 ncx_arora_a0_s0; do nc_need "runs_synth/agent_$x/FORCED_DONE" "existing reference arm" || exit 1; done
  { date -u +%FT%TZ; for x in $FILES; do echo "$(nc_sha "$x")  $x"; done; } > "$f"
  cat "$f";;
run)
  nc_lock rlsd || exit 1
  [ -f logs/PREREG_RL_VS_SD.sha256 ] || { nc_log "run the prereg lane first"; exit 1; }
  for x in $FILES; do   # nothing may change after the hash
    grep -q "^$(nc_sha "$x")  $x$" logs/PREREG_RL_VS_SD.sha256 || { nc_log "$x changed after the pre-registration: stop"; exit 1; }
  done
  nc_preflight_eval synth/math_harvest.py || exit 1
  E_SOLVER=synth/math_harvest.py; E_K=4; E_TEMP=0.6; E_MAXTOK=8192; E_MAXLEN=10240; E_MODE=array
  E_TIME=${E_TIME:-02:00:00}; E_SLICE=${E_SLICE:-105}; E_TEXTS=1; E_EXTRA="--think-prefill --strip-bos --top-k -1"
  # 1. harvest (seed 0, 8k cap, saved texts)
  E_DATA=synth/math/train2000.jsonl; E_IDS=synth/math/train1000_sd_ids.txt; E_NSH=4
  nc_try nc_eval ncsd_harv_s0 "$M" 0 || exit 1
  h=$(nc_tag_cpuh ncsd_harv_s0); h=${h:-0}
  nc_log "harvest cost $h CPUh"
  if [ "${h%.*}" -gt 60 ] && [ "${RLSD_GO:-0}" != 1 ]; then
    nc_log "harvest cost above 60 CPUh: the author decides (relaunch with RLSD_GO=1 to continue)"; exit 0
  fi
  # 2. training sets (CPU)
  if [ ! -f "$SETS/sd_stats.json" ]; then
    NC_CPU_TAIL=30 nc_cpu sets_sd "$NC_PY synth/natcomm_rl_vs_sd_sets.py --texts 'runs_synth/agent_ncsd_harv_s0/shard_*.texts.jsonl.gz' --data synth/math/train2000.jsonl --tokenizer $M --out-dir $SETS" || exit 1
  fi
  # 3. students
  NC_SFT_MAXLEN=10240
  nc_try nc_student nc_sd_S "$M" "$SETS/sd_S.jsonl" "$SFT" || exit 1
  nc_try nc_student nc_sd_R "$M" "$SETS/sd_R.jsonl" "$SFT" || exit 1
  # 4. evaluations on MATH-500
  E_DATA=synth/math/test500.jsonl; E_IDS=synth/math/test500_ids.txt; E_NSH=2
  for a in S R; do
    nc_try nc_eval "ncsd_${a}_s0" "$NC_ST/nc_sd_$a/merged" 0 || continue
    nc_log "ncsd_${a}_s0: $(tail -2 runs_synth/agent_ncsd_${a}_s0/EVAL_DONE 2>/dev/null | head -1)"
  done
  # 5. analysis (only when every arm is complete)
  for a in S R; do nc_need "runs_synth/agent_ncsd_${a}_s0/EVAL_DONE" "arm $a" || exit 1; done
  NC_CPU_TAIL=60 nc_cpu rlsd_analysis "$NC_PY synth/natcomm_rl_vs_sd_analysis.py --out logs/rl_vs_sd.json" || exit 1
  nc_log "rl_vs_sd finished | RLSD spent $(nc_spent RLSD) CPUh (cap $NC_CAP_RLSD)";;
*) echo "unknown lane $LANE"; exit 1;;
esac

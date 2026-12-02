#!/bin/bash
# Self-distillation dose test (pre-registration paper_brevity/natcomm/PREREG_SD_DOSE.md; analysis
# synth/natcomm_sd_dose_analysis.py). Rounds 2 and 3 of harvest -> select -> one LoRA epoch for arms R and S, each
# continuing from the previous round's student (round 1 = nc_sd_R / nc_sd_S of run_natcomm_rl_vs_sd.sh); every student
# evaluated on MATH-500 at 8k.
#   prereg   SHA-256 of protocol, scripts, launcher and problem files with a UTC timestamp -> logs/PREREG_SD_DOSE.sha256
#   run      rounds 2-3 for R and S, evaluations, analysis
#   nohup bash leonardo/run_natcomm_sd_dose.sh run > logs/run_natcomm_sd_dose.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."; source leonardo/natcomm_lib.sh
LANE=${1:?lane: prereg | run}
NC_TIER=SDDOSE; NC_CAP_SDDOSE=${NC_CAP_SDDOSE:-90}
export SFT_NO_SYS=1 SFT_END="<｜end▁of▁sentence｜>" VLLM_DTYPE=bfloat16
SFT="--lora-r 32 --lora-alpha 64 --lr 5e-5 --accum 2 --no-merge"
TOK=$WORK/ccapone0/hf/ext/deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B
FILES="paper_brevity/natcomm/PREREG_SD_DOSE.md synth/natcomm_sd_dose_analysis.py synth/natcomm_rl_vs_sd_sets.py
       synth/natcomm_phase_ddm.py synth/math_harvest.py distill/sft_student.py leonardo/run_natcomm_sd_dose.sh
       synth/math/train2000.jsonl synth/math/train1000_sd_ids.txt synth/math/test500.jsonl synth/math/test500_ids.txt"
case $LANE in
prereg)
  f=logs/PREREG_SD_DOSE.sha256
  [ -f "$f" ] && { nc_log "$f exists, not overwritten"; cat "$f"; exit 0; }
  for x in $FILES; do nc_need "$x" "pre-registered file" || exit 1; done
  for a in R S; do nc_need "$NC_ST/nc_sd_$a/MERGE_DONE" "round-1 student $a" || exit 1
                   nc_need "runs_synth/agent_ncsd_${a}_s0/EVAL_DONE" "round-1 evaluation $a" || exit 1; done
  { date -u +%FT%TZ; for x in $FILES; do echo "$(nc_sha "$x")  $x"; done; } > "$f"
  cat "$f";;
run)
  nc_lock sddose || exit 1
  [ -f logs/PREREG_SD_DOSE.sha256 ] || { nc_log "run the prereg lane first"; exit 1; }
  for x in $FILES; do
    grep -q "^$(nc_sha "$x")  $x$" logs/PREREG_SD_DOSE.sha256 || { nc_log "$x changed after the pre-registration: stop"; exit 1; }
  done
  nc_preflight_eval synth/math_harvest.py || exit 1
  E_SOLVER=synth/math_harvest.py; E_K=4; E_TEMP=0.6; E_MAXTOK=8192; E_MAXLEN=10240; E_MODE=array
  E_TIME=${E_TIME:-02:00:00}; E_SLICE=${E_SLICE:-105}; E_TEXTS=1; E_EXTRA="--think-prefill --strip-bos --top-k -1"
  NC_SFT_MAXLEN=10240
  for r in 2 3; do
    for a in R S; do
      prev=$NC_ST/nc_sd_$a/merged; [ "$r" = 3 ] && prev=$NC_ST/nc_sd_${a}_r2/merged
      sel=$a
      # harvest by the previous student (seed r)
      E_DATA=synth/math/train2000.jsonl; E_IDS=synth/math/train1000_sd_ids.txt; E_NSH=4
      nc_try nc_eval "ncsd_harv_${a}_r$r" "$prev" "$r" || exit 1
      sets=runs_synth/natcomm_sets/sd_dose_${a}_r$r
      if [ ! -f "$sets/sd_stats.json" ]; then
        NC_CPU_TAIL=20 nc_cpu "sets_sd_${a}_r$r" "$NC_PY synth/natcomm_rl_vs_sd_sets.py --texts 'runs_synth/agent_ncsd_harv_${a}_r$r/shard_*.texts.jsonl.gz' --data synth/math/train2000.jsonl --tokenizer $TOK --out-dir $sets" || exit 1
      fi
      nc_try nc_student "nc_sd_${a}_r$r" "$prev" "$sets/sd_$sel.jsonl" "$SFT" || exit 1
      E_DATA=synth/math/test500.jsonl; E_IDS=synth/math/test500_ids.txt; E_NSH=2
      nc_try nc_eval "ncsd_${a}_r${r}_s0" "$NC_ST/nc_sd_${a}_r$r/merged" 0 || exit 1
      nc_log "ncsd_${a}_r${r}_s0: $(tail -2 runs_synth/agent_ncsd_${a}_r${r}_s0/EVAL_DONE 2>/dev/null | head -1)"
    done
  done
  nc_log "sd_dose generations finished | SDDOSE spent $(nc_spent SDDOSE) CPUh (cap $NC_CAP_SDDOSE); analysis runs where scipy is available"
  ;;
*) echo "unknown lane $LANE"; exit 1;;
esac

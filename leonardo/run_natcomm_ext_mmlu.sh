#!/bin/bash
# Out-of-domain replication of the published-methods test on 500 MMLU-Pro science questions
# (pre-registration paper_brevity/natcomm/PREREG_EXT_MMLUPRO.md; analysis synth/natcomm_ext_mmlu_analysis.py).
#   prereg  write the SHA-256 of the pre-registration, scripts, launcher and problem files with a UTC timestamp
#           to logs/PREREG_EXT_MMLUPRO.sha256
#   calib   r1base only (cost calibration: the author decides before anything else if its evaluation costs > 40 CPUh)
#   run     every arm: 16k evaluation (K=4, seed 0) then forced answers at 1k/2k/4k/8k/16k
#   nohup bash leonardo/run_natcomm_ext_mmlu.sh run > logs/run_natcomm_ext_mmlu.log 2>&1 &
cd "$(dirname "$0")/.."; source leonardo/natcomm_lib.sh
LANE=${1:?lane: prereg | calib | run}
EXT=$WORK/ccapone0/hf/ext
NC_TIER=BXM; NC_CAP_BXM=${NC_CAP_BXM:-150}
export MATH_MC=1                     # grade the option letter in the last \boxed{} (math_harvest.correct)
export VLLM_DTYPE=bfloat16
P_DSR="{problem} Let's think step by step and output the final answer within \\boxed{{}}."
model_of() {
  case $1 in
    r1base) echo deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B;;
    arora_a02) echo daman1209arora/alpha_0.2_DeepSeek-R1-Distill-Qwen-1.5B;;
    thinkprune) echo Shiyu-Lab/DeepSeek-R1-Distill-Qwen-1.5B-thinkprune-iter2k;;
    dler) echo nvidia/DLER-R1-1.5B-Research;;
    dsr) echo agentica-org/DeepScaleR-1.5B-Preview;;
    l1max4k) echo l3lab/L1-Qwen-1.5B-Max;;
  esac
}
ARMS="r1base arora_a02 thinkprune dler dsr l1max4k"
case $LANE in
prereg)
  f=logs/PREREG_EXT_MMLUPRO.sha256
  [ -f "$f" ] && { nc_log "$f exists, not overwritten"; cat "$f"; exit 0; }
  { date -u +%FT%TZ
    for x in paper_brevity/natcomm/PREREG_EXT_MMLUPRO.md synth/natcomm_ext_mmlu_analysis.py synth/math_harvest.py \
             synth/forced_answer.py synth/mmlupro_prep.py leonardo/run_natcomm_ext_mmlu.sh \
             synth/math/mmlupro_sci500.jsonl synth/math/mmlupro_sci500_ids.txt; do
      echo "$(nc_sha "$x")  $x"; done; } > "$f"
  cat "$f";;
calib|run)
  nc_lock "extm_$LANE" || exit 1
  [ -f logs/PREREG_EXT_MMLUPRO.sha256 ] || { nc_log "run the prereg lane first"; exit 1; }
  nc_preflight_eval synth/math_harvest.py || exit 1
  nc_preflight_forced || exit 1
  grep -q 'MATH_MC' synth/math_harvest.py || { nc_log "math_harvest.py lacks the MATH_MC checker"; exit 1; }
  E_SOLVER=synth/math_harvest.py; E_DATA=synth/math/mmlupro_sci500.jsonl; E_IDS=synth/math/mmlupro_sci500_ids.txt; E_K=4
  E_MAXTOK=16384; E_MAXLEN=18432; E_NSH=2; E_MODE=array; E_TIME=${E_TIME:-02:00:00}; E_SLICE=${E_SLICE:-105}; E_TEXTS=1
  E_TEMP=0.6; E_EXTRA="--think-prefill --strip-bos --top-k -1"
  FB=1024,2048,4096,8192,16384
  one() {  # ARM
    local arm=$1 id m
    id=$(model_of $arm); m=$EXT/${id//\//__}
    case $arm in
      dsr) export MATH_PROMPT="$P_DSR";;
      l1max4k) export MATH_PROMPT="$P_DSR Think for maximum 4096 tokens.";;
      *) unset MATH_PROMPT;;
    esac
    nc_log "ncxm_${arm}_s0: model $id, prompt ${MATH_PROMPT:-default}"
    nc_eval "ncxm_${arm}_s0" "$m" 0 || return 1
    nc_log "ncxm_${arm}_s0: $(tail -1 runs_synth/agent_ncxm_${arm}_s0/EVAL_DONE 2>/dev/null) | eval CPUh $(nc_tag_cpuh ncxm_${arm}_s0)"
    nc_forced "ncxm_${arm}_s0" "$m" "$FB"
  }
  if [ "$LANE" = calib ]; then one r1base; exit $?; fi
  if [ ! -f runs_synth/agent_ncxm_r1base_s0/FORCED_DONE ]; then nc_log "run the calib lane first"; exit 1; fi
  for arm in $ARMS; do nc_try one "$arm"; done
  nc_log "extm lane finished | BXM spent $(nc_spent BXM) CPUh (cap $NC_CAP_BXM)";;
*) echo "unknown lane $LANE"; exit 1;;
esac

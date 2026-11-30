#!/bin/bash
# Forced answers on R1-Distill-Llama-8B at 8k/16k/32k: untouched model vs shortest-replay student
# (pre-registration paper_brevity/natcomm/PREREG_L8_FORCED.md; analysis synth/natcomm_l8_forced_analysis.py).
# New 32k generations with saved texts (seed 2713; the replication saved no texts), then forced answers.
#   prereg  hash the pre-registration, scripts, launcher and problem files to logs/PREREG_L8_FORCED.sha256 (UTC timestamp)
#   run     untouched then shortest replay: evaluation (K=4, seed 2713, 32k) and forced answers at 8k/16k/32k
#   nohup bash leonardo/run_natcomm_l8_forced.sh run > logs/run_natcomm_l8_forced.log 2>&1 &
cd "$(dirname "$0")/.."; source leonardo/natcomm_lib.sh
LANE=${1:?lane: prereg | run}
NC_TIER=L8FZ; NC_CAP_L8FZ=${NC_CAP_L8FZ:-90}
base="$WORK/ccapone0/hf/r1_llama_8b"
case $LANE in
prereg)
  f=logs/PREREG_L8_FORCED.sha256
  [ -f "$f" ] && { nc_log "$f exists, not overwritten"; cat "$f"; exit 0; }
  { date -u +%FT%TZ
    for x in paper_brevity/natcomm/PREREG_L8_FORCED.md synth/natcomm_l8_forced_analysis.py synth/math_harvest.py \
             synth/forced_answer.py leonardo/run_natcomm_l8_forced.sh synth/math/test500.jsonl synth/math/test500_ids.txt; do
      echo "$(nc_sha "$x")  $x"; done; } > "$f"
  cat "$f";;
run)
  nc_lock l8fz || exit 1
  [ -f logs/PREREG_L8_FORCED.sha256 ] || { nc_log "run the prereg lane first"; exit 1; }
  unset MATH_MC MATH_PROMPT MATH_SAVE_TEXTS
  nc_preflight_eval synth/math_harvest.py || exit 1
  nc_preflight_forced || exit 1
  E_SOLVER=synth/math_harvest.py; E_DATA=synth/math/test500.jsonl; E_IDS=synth/math/test500_ids.txt; E_K=4; E_TEMP=0.6
  E_NSH=4; E_MODE=array; E_MAXTOK=32768; E_MAXLEN=34816; E_TIME=${E_TIME:-01:18:00}; E_SLICE=${E_SLICE:-75}
  E_TEXTS=1; E_EXTRA=""
  for arm in base S; do
    model="$NC_ST/mathl8_S/merged"; [ "$arm" = base ] && model="$base"
    tag="l8fz_${arm}_s2713"
    nc_try nc_eval "$tag" "$model" 2713
    nc_try nc_forced "$tag" "$model" 8192,16384,32768
  done
  nc_log "l8fz lane finished | L8FZ spent $(nc_spent L8FZ) CPUh (cap $NC_CAP_L8FZ)";;
*) echo "unknown lane $LANE"; exit 1;;
esac

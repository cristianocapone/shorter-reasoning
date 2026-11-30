#!/usr/bin/env bash
# Run once on a Leonardo login node from the synced project. Four GPUs at a time.
set -e
cd "$(dirname "$0")/.."
source leonardo/natcomm_lib.sh
nc_lock l832mix || exit 1
NC_TIER=L8MIX
NC_COST=logs/l832mix_cost.tsv
NC_CAP_L8MIX=250
E_DATA=synth/math/test500.jsonl
E_IDS=synth/math/test500_ids.txt
E_SOLVER=synth/math_harvest.py
E_K=4
E_TEMP=0.6
E_NSH=4
E_MODE=array
E_MAXTOK=32768
E_MAXLEN=34816
E_TIME=01:18:00
E_SLICE=75
E_TEXTS=""
E_EXTRA=""
E_MAXIT=1
unset MATH_PROMPT MATH_SAVE_TEXTS
base="$WORK/ccapone0/hf/r1_llama_8b"
nc_preflight_eval "$E_SOLVER"
for model in "$base" "$NC_ST/mathl8_S/merged" "$NC_ST/mathl8_R/merged"; do
    test -s "$model/config.json"
    compgen -G "$model/*.safetensors" >/dev/null
done
test "$(awk 'NF{n++} END{print n}' "$E_IDS")" = 500
manifest=logs/l832mix_prereg.sha256
files=(paper_brevity/natcomm/PREREG_L8_MIXED_32K.md synth/natcomm_l8_mixed.py
       leonardo/run_natcomm_l8_mixed32.sh leonardo/natcomm_lib.sh
       leonardo/job_natcomm_eval.slurm synth/natcomm_check.py synth/eval_common.py
       "$E_SOLVER" "$E_DATA" "$E_IDS")
if [[ -e "$manifest" ]]; then
    sha256sum --check "$manifest"
else
    if compgen -G 'runs_synth/agent_l832mix_*/shard_*.jsonl' >/dev/null; then
        echo "Found replication records without a protocol manifest" >&2
        exit 1
    fi
    sha256sum "${files[@]}" > "$manifest.tmp"
    mv "$manifest.tmp" "$manifest"
    date -u +%FT%TZ > logs/l832mix_prereg.utc
fi
for arm in base S R; do
    model="$NC_ST/mathl8_$arm/merged"
    if [[ "$arm" == base ]]; then model="$base"; fi
    for seed in 2711 2712; do
        tag="l832mix_${arm}_s$seed"
        if [[ -f "runs_synth/agent_$tag/EVAL_DONE" ]]; then continue; fi
        # Reserve exactly one four-shard allocation per tag across restarts.
        if ! mkdir "logs/locks/${tag}_allocation"; then
            echo "Allocation already reserved for $tag; inspect Slurm and records before recovery" >&2
            exit 1
        fi
        nc_eval "$tag" "$model" "$seed"
    done
done
"$NC_PY" synth/natcomm_l8_mixed.py > logs/l832mix_result.json.tmp
mv logs/l832mix_result.json.tmp logs/l832mix_result.json
nc_log "Replication complete. Actual billed CPUh: $(nc_spent L8MIX)"

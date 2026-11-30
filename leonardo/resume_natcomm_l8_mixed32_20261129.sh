#!/usr/bin/env bash
# Operational amendment after shard 0 of S/2711 reached its 75-minute slice.
# Run from Leonardo. The manifest and the original launcher remain archived.
set -e
cd "$(dirname "$0")/.."
source leonardo/natcomm_lib.sh
nc_lock l832mix || exit 1
sha256sum --check logs/l832mix_prereg.sha256
NC_TIER=L8MIX
NC_COST=logs/l832mix_cost.tsv
NC_CAP_L8MIX=250
E_DATA=synth/math/test500.jsonl
E_IDS=synth/math/test500_ids.txt
E_SOLVER=synth/math_harvest.py
E_NSH=4
E_K=4
E_TEMP=0.6
E_MODE=array
E_MAXLEN=34816
E_MAXTOK=32768
E_MAXIT=1
E_TEXTS=""
E_EXTRA=""
unset MATH_PROMPT MATH_SAVE_TEXTS
for seed in 2711 2712; do
    test -s "runs_synth/agent_l832mix_base_s$seed/EVAL_DONE"
done
for spec in S:2711 S:2712 R:2711 R:2712; do
    arm=${spec%:*}
    seed=${spec#*:}
    tag="l832mix_${arm}_s$seed"
    if [[ -s "runs_synth/agent_$tag/EVAL_DONE" ]]; then continue; fi
    E_TIME=01:45:00
    E_SLICE=102
    minutes=105
    if [[ "$spec" == S:2711 ]]; then
        E_TIME=00:30:00
        E_SLICE=27
        minutes=30
    fi
    status=$("$NC_PY3" synth/natcomm_check.py status "$tag" --ids "$E_IDS" --nsh "$E_NSH" --k "$E_K" --fields)
    eval "$status"
    test "$n_bad_fields" = 0
    if [[ "$complete" != 1 ]]; then
        IFS=: read -ra shards <<< "$incomplete"
        awk -F '\t' -v n="${#shards[@]}" -v m="$minutes" '
            $2 == "L8MIX" {used += $8}
            END {exit !(used + n * m * 8 / 60 + 0.02 <= 249.6)}
        ' "$NC_COST" || { nc_log "$tag exceeds the remaining budget"; exit 1; }
        mkdir "logs/locks/${tag}_nov29_allocation" || exit 1
    fi
    nc_eval "$tag" "$NC_ST/mathl8_$arm/merged" "$seed"
done
"$NC_PY" synth/natcomm_l8_mixed.py > logs/l832mix_result.json.tmp
mv logs/l832mix_result.json.tmp logs/l832mix_result.json
nc_log "Replication complete"

#!/bin/bash
# Run in the existing Leonardo NatComm checkout; stages are resumable.
cd "$(dirname "$0")/.." || exit 1
source leonardo/natcomm_lib.sh || exit 1
nc_lock phase1200 || exit 1
set -eo pipefail
module load python/3.11.7
NC_TIER=PHASE1200
export VLLM_DTYPE=bfloat16
unset MATH_MC MATH_PROMPT
E_SOLVER=synth/math_harvest.py
E_DATA=synth/math/conf4500.jsonl
E_IDS=synth/math/phase1200_ids.txt
E_K=4; E_NSH=4; E_MODE=array; E_TIME=02:00:00; E_SLICE=105; E_TEXTS=1
E_MAXLEN=18432; E_TEMP=0.6; E_EXTRA="--think-prefill --strip-bos --top-k -1"
output=paper_brevity/data/phase_transfer
manifest=logs/PREREG_PHASE_TRANSFER.sha256
commit_hashes() {
    local target=$1 stagefile
    shift
    if [[ -f $target ]]; then sha256sum --check "$target"; return; fi
    stagefile=$(mktemp "${target}.XXXXXX")
    { date -u '+# %Y-%m-%dT%H:%M:%SZ'; sha256sum "$@"; } > "$stagefile" || return 1
    ln "$stagefile" "$target" || return 1
    unlink "$stagefile"
}
if [[ ! -f $manifest ]]; then
    for arm in r1base dler arora_a02; do
        [[ ! -e runs_synth/agent_ncphase1200_$arm ]] || { echo "Existing transfer evaluation predates manifest"; exit 1; }
    done
    # Inspect the original completed-run metadata for prior evaluations on this pool.
    previous=$(find runs_synth -mindepth 2 -maxdepth 2 -name EVAL_DONE -exec grep -El 'data=[^ ]*(conf4500|phase1200)' {} + | xargs -r grep -El 'model=[^ ]*(DLER-R1-1.5B|alpha_0.2_DeepSeek-R1-Distill-Qwen-1.5B|deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B)') || :
    [[ -z $previous ]] || { echo "Prior matching evaluation: $previous"; exit 1; }
fi
printf '%s  %s\n' de470032a14662dea718bc95142649e3e0733264a91104f9971a0754c674bdd2 "$E_DATA" d7df5bcc572b85daa9b2c78d72c8ddf8e9107063589aced7097adb1fe9825f3c "$E_IDS" | sha256sum --check
sha256sum --check paper_brevity/data/phase_transfer/design.sha256
commit_hashes "$manifest" paper_brevity/natcomm/PREREG_PHASE_TRANSFER.md "$E_DATA" "$E_IDS" \
    synth/natcomm_phase_transfer.py "$E_SOLVER" synth/eval_common.py synth/forced_answer.py \
    leonardo/run_natcomm_phase_transfer.sh leonardo/natcomm_lib.sh leonardo/job_natcomm_eval.slurm leonardo/job_natcomm_forced.slurm
nc_preflight_eval "$E_SOLVER"
nc_preflight_forced
evaluate() {
    local model="$WORK/ccapone0/hf/ext/$2"
    E_MAXTOK=$3
    nc_eval "ncphase1200_$1" "$model" 0 || return 1
    nc_forced "ncphase1200_$1" "$model" "$4" || return 1
}
evaluate r1base deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B 8192 1024,2048,4096,8192
"$NC_PY" synth/natcomm_phase_transfer.py predict
commit_hashes logs/PHASE_TRANSFER_PREDICTIONS.sha256 "$output/predictions.json"
evaluate dler nvidia__DLER-R1-1.5B-Research 1024 1024
evaluate arora_a02 daman1209arora__alpha_0.2_DeepSeek-R1-Distill-Qwen-1.5B 1024 1024
"$NC_PY" synth/natcomm_phase_transfer.py score
cat "$output/result.json"

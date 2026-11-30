# Pre-registration: does a forced answer recover the long-budget deficit of the Llama-8B student?

Author: Cristiano Capone. Written 2026-11-30, before the generations below. Follows the pre-registered replication
`PREREG_L8_MIXED_32K.md`, whose results are known: at a 32,768-token cap, on MATH-500, the untouched
R1-Distill-Llama-8B answered 87.7% of attempts correctly and the shortest-replay student (S) 83.7%; the untouched model
finished 99.6% of its attempts within the cap and S 94.3%, and among finished attempts S was as often correct (88.8%
against 88.0%). That replication saved no texts, so forced answers need new generations. Before the first job, the
SHA-256 of this file, `synth/natcomm_l8_forced_analysis.py`, `synth/math_harvest.py`, `synth/forced_answer.py`, the
launcher `leonardo/run_natcomm_l8_forced.sh` and the problem and ID files are written with a UTC timestamp to
`logs/PREREG_L8_FORCED.sha256` on Leonardo; the scheduler records the submission times.

## Generation (fixed)
The untouched R1-Distill-Llama-8B and the existing run-1 shortest-replay student (`mathl8_S`), all 500 MATH-500
problems, sampling seed 2713 (new), four samples each, maximum 32,768 generated tokens, context 34,816, temperature 0.6,
top-p 0.95, top-k 20, the paper's prompt, grading and evaluation driver, with saved texts. Forced answers with
`synth/forced_answer.py` (unchanged) at 8,192, 16,384 and 32,768 tokens: Qwen's thinking-budget text, end-of-reasoning
marker, at most 1,024 answer tokens, the evaluation's sampling settings.

## Hypotheses and tests
Per problem, the mean over the four samples; paired bootstrap over problems (10,000 resamples, numpy `default_rng(0)`,
95% percentile interval, P = 2 min(share ≤ 0, share ≥ 0)).
- **H1 (primary).** At 32,768 tokens, the deficit of S relative to the untouched model is smaller with forced answers than
  with unfinished attempts scored as wrong: D = (forced S − forced untouched) − (cut S − cut untouched) > 0, P < 0.05.
- **H2 (risky).** At 32,768 tokens, with forced answers, S is non-inferior to the untouched model within 1 point: the lower
  end of the 95% interval of forced S − forced untouched is above −1 point.

## Secondary (reported; no multiplicity correction)
The same quantities at 8,192 and 16,384 tokens; finished shares; generated tokens with forced answers. Exploratory: what
the attempts that do not finish within 32k contain (for example repeated passages), described, not tested.

## Stopping rule and budget
Both evaluations and all forced answers complete before any contrast is computed; the launcher prints run-level
accuracies only. Operational interruptions may be resumed with the same settings. Hard cap 90 CPUh (launcher tier
L8FZ). No change of settings or analysis after the hash is recorded; deviations are reported.

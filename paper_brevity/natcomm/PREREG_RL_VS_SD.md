# Pre-registration: do reinforcement learning and self-distillation change the accumulation differently?

Author: Cristiano Capone. Written 2026-12-01, before any generation for this test. Before the first job, the SHA-256 of
this file, `synth/natcomm_rl_vs_sd_sets.py`, `synth/natcomm_rl_vs_sd_analysis.py`, `synth/natcomm_phase_ddm.py`,
`synth/math_harvest.py`, `synth/forced_answer.py`, `distill/sft_student.py`, the launcher
`leonardo/run_natcomm_rl_vs_sd.sh` and the problem and ID files (including `synth/math/train1000_sd_ids.txt`) are written with a UTC timestamp to
`logs/PREREG_RL_VS_SD.sha256` on Leonardo; the scheduler records the submission times.

## Background (known before this protocol)
In an exploratory first-passage description of reasoning lengths (Wald law, unit noise, one boundary per model, one drift
per problem; `synth/natcomm_phase_ddm.py`), published reinforcement-learning (RL) checkpoints that start from
DeepSeek-R1-Distill-Qwen-1.5B raised the drift relative to that model (RL without a length penalty, Arora and Zanette
alpha = 0: drift x1.80, 95% CI 1.62 to 2.00; boundary x1.12), while replay of a model's own verified solutions moved it
little (Qwen3-4B, shortest: drift x1.24, boundary x1.18; random: x1.11 and x1.09; R1-Distill-Llama-8B, shortest: drift
x1.03, boundary x0.91). The two kinds of training were applied to different models with different caps, so the contrast
is confounded by the model. This test applies replay to the same starting model as the RL checkpoints, with the same
evaluation, so that both are compared against the same reference on the same problems.

## Design (fixed)
- **Starting model**: DeepSeek-R1-Distill-Qwen-1.5B (the checkpoint and revision of `PREREG_EXTERNAL.md`), bfloat16.
- **Minimal design** (decided before any generation, to limit cost): 1,000 training problems, an 8,192-token cap for
  harvest and evaluation, arms S and R only, no sham and no forced answers. Refitting the existing arms with their 16k
  generations censored at 8k left the ratios essentially unchanged (RL without penalty: drift x1.80 at both caps,
  boundary x1.12 and x1.11; length penalty: drift x1.00, boundary x0.42 and x0.41; ThinkPrune: drift x2.76 and x2.61).
- **Harvest**: 1,000 of the 2,000 MATH training problems used for the other replay experiments, drawn with numpy
  `default_rng(0)` (permutation of the sorted IDs, first 1,000; `synth/math/train1000_sd_ids.txt`), four samples each,
  temperature 0.6, top-p 0.95, top-k disabled, sampling seed 0, cap **8,192** tokens (the evaluation cap, so that the
  students see solutions as long as those they will be evaluated at), the
  paper's prompt with the opening reasoning tag and a single BOS token (as in `PREREG_EXTERNAL.md`), saved texts.
  Verified = finished by itself within the cap and graded correct by `synth/math_harvest.py`.
- **Training sets** (`synth/natcomm_rl_vs_sd_sets.py`): for every training problem with at least one verified solution,
  S = the verified solution with the fewest generated tokens (ties: lowest sample index); R = one verified solution drawn
  with numpy `default_rng(0)` over problems sorted by ID. (The builder also writes a sham file, unused here.)
  The user message is the evaluation prompt; the target is the generated text, preceded by the opening reasoning tag when
  the chat template's generation prompt does not already end with it, and followed by the end-of-sentence token. The
  builder refuses to write the sets if decoding the tokenizer's encoding of a generated text does not return the text.
- **Fine-tuning**: LoRA rank 32, alpha 64, learning rate 5e-5, gradient accumulation 2, one epoch, maximum length 10,240,
  4 GPUs, no system prompt (`distill/sft_student.py`, unchanged).
- **Evaluation**: S and R on all 500 MATH-500 problems with the settings of `PREREG_EXTERNAL.md` (four samples, seed 0,
  temperature 0.6, top-p 0.95, top-k disabled, opening reasoning tag, single BOS, saved texts) except the cap, 8,192
  tokens.
- **Reference and RL arm**: the existing records of R1-Distill-Qwen-1.5B (`ncx_r1base_s0`) and of the RL checkpoint
  without a length penalty (`ncx_arora_a0_s0`) from the test of `PREREG_EXTERNAL.md`, same problems and settings; their
  16k generations are censored at 8,192 tokens (an attempt longer than 8,192 tokens or unfinished counts as cut at 8,192).

## Fit (fixed)
`synth/natcomm_phase_ddm.py` unchanged: lengths in thousands of tokens, attempts cut at 8,192 censored, profile maximum
likelihood on grids (361 log-spaced boundaries from 0.3 to 30, 301 log-spaced drifts from 0.01 to 30). For an arm X
against the reference: boundary ratio a_X / a_ref and drift ratio k_X = median over problems of v_X,p / v_ref,p.
Bootstrap: 10,000 resamples of the 500 problems with numpy `default_rng(0)`, the same resampled problems for all arms,
every arm refitted on each resample (profile over the same grids); 95% percentile intervals; P = 2 min(share <= 0,
share >= 0).

## Hypotheses
- **H1 (primary): RL changes the drift more than self-distillation.** log k_RL - log k_R > 0, where RL is the checkpoint
  without a length penalty and R is random replay (neither has a length objective), P < 0.05.
- **H2: shortest replay makes long attempts rarer on the same starting model.** On the problems on which the reference
  had attempts on both sides of its median length (median over its 2,000 attempts censored at 8,192, cut attempts counted at the cap),
  the share of attempts of S longer than that median is lower than that of R (paired bootstrap over those problems,
  10,000 resamples, `default_rng(0)`), P < 0.05. Same endpoint as `PREREG_L8_MIXED_32K.md`.

## Pipeline check
No sham in the minimal design. The zero-step pipeline checks of the Qwen3-4B and R1-Distill-Llama-8B replay experiments
were neutral; the training sets are built by a new script, which refuses to write if the tokenizer does not round-trip
generated texts or if the evaluation prompt differs. This is stated as a limit.

## Secondary (reported; no multiplicity correction)
Boundary ratios of every arm; log k_RL - log k_S; S against R in drift and boundary; accuracy at 8k with cut attempts
scored as wrong and the finished share for every arm; training-set statistics (problems with a verified solution, target
lengths of S and R).

## Stopping rule and budget
Harvest, training and evaluation complete before any contrast is computed; the launcher prints run-level
accuracies only. Operational interruptions are resumed with the same settings. Cost gate: if the harvest costs more than
60 CPUh, the author decides before training. Hard cap 150 CPUh (launcher tier RLSD). No change of settings or analysis
after the hash is recorded; deviations are reported.

## Limits stated in advance
One RL recipe against one replay recipe, one starting model, one domain. The RL checkpoint was trained by others with far
more compute than one LoRA epoch; a difference in drift may reflect the amount of training as well as its kind. The
first-passage description is a descriptive model with a unit-noise convention, not a mechanism shown to operate.

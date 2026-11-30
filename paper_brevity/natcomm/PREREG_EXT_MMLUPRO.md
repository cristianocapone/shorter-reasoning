# Pre-registration: published length-reduction methods outside mathematics (MMLU-Pro science)

Author: Cristiano Capone. Written 2026-11-30, before any of the models below was evaluated by us on these questions.
Out-of-domain replication of the pre-registered test of published methods (`PREREG_EXTERNAL.md`), whose result on
MATH-500 is known: the mean gain over the starting models at 4k and 8k fell from 10.1 points with cut attempts scored
as wrong to 1.0 point with forced answers (D = −9.1, 95% CI −10.5 to −7.9). Before the first evaluation job, the SHA-256
of this file, of the analysis script `synth/natcomm_ext_mmlu_analysis.py`, of `synth/math_harvest.py`,
`synth/forced_answer.py`, `synth/mmlupro_prep.py`, the launcher `leonardo/run_natcomm_ext_mmlu.sh` and the problem and
ID files are written with a UTC timestamp to `logs/PREREG_EXT_MMLUPRO.sha256` on Leonardo; the scheduler records the
job submission times.

## Question
Does the result hold outside mathematics? On multiple-choice science questions, is the accuracy gain of published
length-reduction methods over their starting models again much smaller when every model is forced to answer at the
budget than when cut attempts are scored as wrong?

## Questions (fixed)
500 questions from the MMLU-Pro test split (TIGER-Lab/MMLU-Pro), categories physics, chemistry, biology, computer
science and engineering (no mathematics category), drawn with numpy `default_rng(0)` from the eligible questions sorted
by `question_id` (`synth/mmlupro_prep.py`; 135 chemistry, 128 engineering, 122 physics, 66 biology, 49 computer
science). Each question is written with its options labelled (A)–(J) and the instruction "Answer with the letter of the
correct option."; the reference answer is the letter. Some of these questions involve calculation; none is from the
mathematics category.

## Models
As in `PREREG_EXTERNAL.md`, six of its eight arms: r1base (DeepSeek-R1-Distill-Qwen-1.5B), arora_a02 (length penalty
α = 0.2), thinkprune, dler, dsr (DeepScaleR-1.5B-Preview), l1max4k (L1-Qwen-1.5B-Max told a budget of 4,096 tokens).
Same checkpoints and revisions, bfloat16.

## Generation and forced answers
Identical to `PREREG_EXTERNAL.md`: 4 samples per question, sampling seed 0, temperature 0.6, top-p 0.95, top-k disabled,
16,384-token cap, each model's chat template with the opening reasoning tag and a single BOS token; the paper's prompt for
the R1 family, DeepScaleR's training prompt for dsr and l1max4k (with " Think for maximum 4096 tokens." for l1max4k).
Forced answers at 1,024, 2,048, 4,096, 8,192 and 16,384 tokens with Qwen's thinking-budget text, at most 1,024 answer
tokens. Grading: `MATH_MC=1`, the option letter at the start of the last `\boxed{}` (accepting forms such as C, (C),
C., \text{C}) must equal the reference letter; anything else is wrong.

## Primary hypothesis (H1) and test
Same statistic as `PREREG_EXTERNAL.md`: for the contrasts arora_a02 − r1base, thinkprune − r1base, dler − r1base and
l1max4k − dsr at budgets 4,096 and 8,192, D = per-question mean over the 8 cells of [forced(M) − forced(base)] −
[cut-as-wrong(M) − cut-as-wrong(base)], in points, averaged over questions; paired bootstrap over the 500 questions,
B = 10,000, numpy `default_rng(0)`, 95% percentile interval, P = 2 min(share ≤ 0, share ≥ 0). H1 is supported if D < 0
and P < 0.05. A result with D > 0 (P < 0.05) supports the opposite.

## Secondary (reported for every contrast and budget; no multiplicity correction)
Each contrast's gain under the three scorings with intervals; the cut-as-wrong split into finishing and quality terms;
relative tokens with forced answers; the mean gain of the three R1-Distill methods at 4k and 8k under both scorings.
Whether the 4k and 8k budgets bind on these questions (share of the starting models' attempts cut) is reported; if
fewer than 10% of r1base's attempts are cut at 8k, the 8k cells are reported as weakly informative.

## Stopping rule and budget
All six runs evaluated and forced to completion before any contrast is computed; the launcher prints each run's overall
accuracy only. r1base first as a cost calibration: if its evaluation costs more than 40 CPUh, the author decides before
anything else is submitted. Hard cap 150 CPUh (launcher tier BXM). Operational interruptions may be resumed with the same
settings. No change of models, prompts, settings, budgets, grading or analysis after the hash is recorded; deviations
are reported.

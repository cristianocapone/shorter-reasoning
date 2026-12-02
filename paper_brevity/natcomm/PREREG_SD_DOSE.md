# Pre-registration: does more self-distillation move the drift?

Author: Cristiano Capone. Written 2026-12-01, before any generation for this test. Before the first job, the SHA-256 of
this file, `synth/natcomm_sd_dose_analysis.py`, `synth/natcomm_rl_vs_sd_sets.py`, `synth/natcomm_phase_ddm.py`,
`synth/math_harvest.py`, `distill/sft_student.py`, the launcher `leonardo/run_natcomm_sd_dose.sh` and the problem and ID
files are written with a UTC timestamp to `logs/PREREG_SD_DOSE.sha256` on Leonardo.

## Background (known before this protocol)
In the pre-registered test `PREREG_RL_VS_SD.md` (R1-Distill-Qwen-1.5B, 8k cap), reinforcement learning without a length
penalty raised the first-passage drift by a factor of 1.80 (95% CI 1.62 to 2.00) relative to the starting model, while one
round of self-distillation (one LoRA epoch on the model's own verified solutions to 806 problems) left it at 1.00 for a
random (R) and 1.08 for the shortest (S) solution. An independent reading objected that one LoRA epoch is far less training
than the RL checkpoint received, so a small change in drift is expected. This test asks whether the drift moves when the
amount of self-distillation is tripled. It does not match the RL checkpoint's compute, which is not known to us; it
measures the dose response of self-distillation.

## Design (fixed)
Rounds 2 and 3 of self-distillation for each arm X in {R, S}, continuing from the round-1 students of `PREREG_RL_VS_SD.md`
(`nc_sd_R`, `nc_sd_S`). Round r (r = 2, 3): the round r-1 student of arm X solves the same 1,000 MATH training problems
(`synth/math/train1000_sd_ids.txt`) four times, sampling seed r, with the settings of `PREREG_RL_VS_SD.md` (temperature
0.6, top-p 0.95, top-k disabled, 8,192-token cap, opening reasoning tag, single BOS, saved texts); the training set is
built by `synth/natcomm_rl_vs_sd_sets.py` (unchanged) from that harvest, arm R taking its random set and arm S its
shortest set; the round r-1 student is fine-tuned on it with the same LoRA recipe (rank 32, alpha 64, learning rate 5e-5,
accumulation 2, one epoch, maximum length 10,240) and merged. Each round-2 and round-3 student is evaluated on MATH-500
with the settings of the round-1 students (four samples, seed 0, 8k cap).

## Analysis (fixed)
`synth/natcomm_sd_dose_analysis.py`: first-passage fit of `synth/natcomm_phase_ddm.py` (unchanged) for the reference,
the RL checkpoint (both censored at 8k) and the six students; drift and boundary ratios against the reference; joint
bootstrap over the 500 problems (10,000 resamples, numpy `default_rng(0)`, every arm refitted on each resample). The cluster's Python environment lacks scipy, so the analysis is run with this hashed script on a local copy of the
records, as for `PREREG_RL_VS_SD.md`.

- **H1 (primary).** Three rounds of random replay move the drift by less than half the RL checkpoint's log drift ratio:
  the upper end of the 95% interval of log k_R3 - log k_R1 is below log(1.80)/2 = 0.294. If the interval reaches 0.294,
  H1 is not supported and the self-distillation-changes-little claim is reported as dose-dependent.
- **H2.** After three rounds, the RL checkpoint still raises the drift more than random replay: log k_RL - log k_R3 > 0,
  P < 0.05.

## Secondary (reported; no multiplicity correction)
The same quantities for S; boundary ratios; long-attempt share on mixed-length problems for S3 against R3 (as in
`PREREG_RL_VS_SD.md`); accuracy with cut attempts scored as wrong and finished share at 8k for every round; training-set
sizes and target lengths per round.

## Stopping rule and budget
All four students trained and evaluated before any contrast is computed; the launcher prints run-level accuracies only.
Operational interruptions are resumed with the same settings. Hard cap 90 CPUh (launcher tier SDDOSE). No change of
settings or analysis after the hash is recorded; deviations are reported.

## Limits stated in advance
Three rounds of one LoRA epoch remain far below the compute of a reinforcement-learning run; a null H1 shows that the drift
does not grow with this dose, not that it never grows. One starting model, one domain, one training seed per round.

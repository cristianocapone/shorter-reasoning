# Does shorter reasoning mean better reasoning?

Code, pre-registrations, summary data and figure scripts for the manuscript

> C. Capone, *Does shorter reasoning mean better reasoning?* (submitted, 2026).

Language models' reasoning is shortened by reinforcement learning or by self-distillation on their own shortest
correct solutions. The paper describes reasoning length as a first-passage time (an accumulation that stops at a
boundary, as in models of human decisions) and finds that the two act differently: reinforcement learning makes models
progress faster or, with a length penalty, stop earlier, whereas self-distillation barely changes this dynamics, even
after three rounds, and makes long attempts rarer. A forced answer at the token limit shows what each buys: published
reinforcement-learning methods gain accuracy mostly by finishing in time, while self-distillation gives more correct
answers per token than random replay. Eight analyses and one amendment were pre-registered.

## Layout

| path | content |
|---|---|
| `paper_brevity/natcomm/` | manuscript (`main_v2.tex`, `main_v2.pdf`) and Supplementary Information (`si_v2.tex`, `si_v2.pdf`); pre-registrations `PREREG_*.md` |
| `paper_brevity/data/` | summary statistics behind every table and figure (`*.json`); SHA-256 hash logs of the pre-registrations and scheduler records (`prereg/`, `prereg_l8/`, `prereg_rlsd/`, `ext_runs/`, `phase_transfer/`, `PREREG_MATH4500_AMEND1.sha256`) |
| `paper_brevity/make_*.py`, `paper_brevity/figures/` | figure scripts and the figures they produce |
| `synth/` | harvesting, selection, fine-tuning sets, evaluation (`math_harvest.py`, `code_harvest.py`), forced answers (`forced_answer.py`) and analyses (`natcomm_*.py`, `paper_stats.py`) |
| `synth/math/` | the 4,500 MATH test problems of the pre-registered test (`synth/math_prep_conf.py`); MATH-500 and the training pool are rebuilt by `synth/math_prep.py` |
| `distill/sft_student.py` | LoRA fine-tuning of the replay students |
| `leonardo/` | Slurm launchers used on the CINECA Leonardo Booster cluster (`natcomm_lib.sh`, `run_natcomm_*.sh`, `job_natcomm_*.slurm`) |

## Pre-registered analyses

| analysis | pre-registration | analysis script | result |
|---|---|---|---|
| shortest vs random replay, 4,500 MATH problems | `PREREG_MATH4500.md` | `synth/natcomm_conf_analysis.py` | `paper_brevity/data/conf4500_result.json` |
| amendment: forced answers on the same generations | `PREREG_MATH4500_AMEND1.md` | `synth/natcomm_conf_forced_analysis.py` | `paper_brevity/data/conf4500_forced.json` |
| published length-reduction methods | `PREREG_EXTERNAL.md` | `synth/natcomm_ext_analysis.py` | `paper_brevity/data/natcomm_ext.json` |
| replication of the path effect on R1-Distill-Llama-8B | `PREREG_L8_MIXED_32K.md` | `synth/natcomm_l8_mixed.py` | `paper_brevity/data/l832mix_result.json` |
| published methods on MMLU-Pro science questions | `PREREG_EXT_MMLUPRO.md` | `synth/natcomm_ext_mmlu_analysis.py` | `paper_brevity/data/natcomm_ext_mmlu.json` |
| forced answers on R1-Distill-Llama-8B | `PREREG_L8_FORCED.md` | `synth/natcomm_l8_forced_analysis.py` | `paper_brevity/data/l8_forced.json` |
| reinforcement learning against self-distillation on one starting model | `PREREG_RL_VS_SD.md` | `synth/natcomm_rl_vs_sd_analysis.py` | `paper_brevity/data/rl_vs_sd.json` |
| three rounds of self-distillation (dose) | `PREREG_SD_DOSE.md` | `synth/natcomm_sd_dose_analysis.py` | `paper_brevity/data/sd_dose.json` |
| prospective test of the length-based predictions, 1,200 new problems | `PREREG_PHASE_TRANSFER.md` | `synth/natcomm_phase_transfer.py` | `paper_brevity/data/phase_transfer/result.json` |

The hashes of each pre-registration and of its scripts were logged with a UTC timestamp before the first job of each
analysis; the logs and the scheduler records are in `paper_brevity/data/`. The Methods of the manuscript list every
deviation.

## Reproducing

- Figures: `python paper_brevity/make_fig_split.py` (Fig. 1), `make_fig_phase_ddm.py` (Fig. 2), `make_fig_mechanisms.py`
  (Fig. 3), `make_cover_nc2.py` (Fig. 4), `make_fig_satf.py` (Fig. 5), `make_fig_ext.py` (Fig. 6), `make_fig_cap.py`
  (Fig. 7); some panels also read the per-sample records.
- First-passage description (Fig. 2): `synth/natcomm_phase_ddm.py`; selective-influence check
  `synth/natcomm_selective_influence.py`.
- Speed-only prediction of the forced-answer gains (Supplementary Note 8): `synth/natcomm_speed_only.py`.
- Exploratory mechanism analyses: shared-budget simulation `synth/natcomm_shared_budget.py` (Note 9); speed-accuracy
  functions `synth/natcomm_satf.py`, stopping lag `synth/natcomm_satf_stop.py`, two-path stopping model
  `synth/natcomm_threshold.py` (Note 10); where the final answer first appears `synth/natcomm_trace_content.py` (Note 11;
  needs the saved generations, available on request).
- Manuscript: in `paper_brevity/natcomm/`, compile `si_v2.tex` first, then `main_v2.tex` (pdflatex + bibtex).
- Analyses: the analysis scripts above run on the per-sample records (`runs_synth/agent_<tag>/`), which will be deposited
  at Zenodo with a DOI before publication (see the Data availability statement of the manuscript).
- Generation and fine-tuning require GPUs (vLLM, PEFT); the launchers in `leonardo/` document the exact settings.

## Licence

Code: MIT (`LICENSE`). Manuscript, figures and data: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).

## Acknowledgements

CINECA award under the ISCRA initiative (ISCRA Class C project LUCID, HP10CLEJAD) for computing resources on Leonardo
Booster; APE Lab, INFN, Sezione di Roma, for access to a server with eight NVIDIA V100 GPUs.

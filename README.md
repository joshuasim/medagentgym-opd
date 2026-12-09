# On-Policy Distillation for Medical Agent Reinforcement Learning in MedAgentGym

**A Controlled Comparison with GRPO**

Joshua Sim · Senior capstone project, NYU Shanghai (Data Science), Fall 2026 · Advisor: Prof. Qiaoyu Tan

**[Read the report (PDF)](report/Joshua_Sim_Capstone_Final_Report.pdf)**

This repo trains a multi-turn biomedical coding agent with on-policy distillation (OPD) and with GRPO, and compares them on the BioCoder tasks in [MedAgentGym](https://github.com/wshi83/MedAgentGym).

## Key findings

- **OPD is stable but stays at the SFT level.** No OPD run collapsed, but at the pre-chosen step 26 the two OPD seeds averaged **34 of 157** tasks, the same as the SFT starting point, and **37** after 52 steps, within noise. Neither available teacher beat the student on held-out training tasks, so OPD copied the teacher's style, not its accuracy.
- **GRPO learns more but collapses.** One seed reached **42** tasks at step 26 and **52–53** a few steps later, mostly by learning to fix code after a crash. Every seed eventually collapsed, and the three seeds in the report average **26**. The training reward gave no warning. The KL divergence to the SFT model rose first, but a fixed KL threshold did not work as a stopping rule.
- **Only 78 of 157 BioCoder test tasks can score an answer correctly.** 69 test tasks share a function with training, and about half of all agent failures are wrong answers that the environment never reports.
- **There is a reproduction gap.** The base model is reproduced (**21.7%** vs. the paper's 21.79%), but the best pre-chosen GRPO result is **26.8%**, against the paper's 37.40%. The authors' released checkpoints also score below their reported numbers in this harness. See also [MedAgentGym issue #1](https://github.com/wshi83/MedAgentGym/issues/1).

![Every RL run at the pre-chosen step-26 checkpoint](figures/fig_step26_runs.png)

*Every RL run at the pre-chosen step-26 checkpoint (BioCoder test tasks solved out of 157, training format). The shaded band is the SFT starting point plus or minus the measured run-to-run noise. GRPO's seeds range from 9 to 42; every OPD run stays inside the band.*

## Overview

MedAgentGym trains agents with supervised fine-tuning (SFT) followed by reinforcement learning, and its best method, GRPO, rewards only a correct final answer. OPD instead gives per-token feedback from a stronger teacher. MedAgentGym does not release its training code, so this repo:

1. **Audits the BioCoder benchmark**: it runs every reference solution to find which tasks can score an answer correctly.
2. **Rebuilds multi-turn RL in VeRL 0.9.0** around MedAgentGym's own prompt, parser, and code execution.
3. **Compares GRPO and OPD from the same SFT model** with identical rollouts, prompts, sampling, and evaluation. The only difference is the learning signal.

The student is Qwen2.5-7B-Instruct (LoRA rank 64), and the teacher is Qwen2.5-Coder-32B-Instruct.

## Main results

The table shows BioCoder test tasks solved at the step-26 checkpoint, which was fixed in advance. Scores are written all / valid / clean (out of 157 / 78 / 30), training prompt format, learning rate 3e-5. Run-to-run noise is about 4–5 tasks.

| Run | Solved |
|---|---|
| SFT (starting point) | 34 / 25 / 15 |
| GRPO seed 0 / 1 / 2 | 42 / 32 / 15, 26 / 20 / 10, 9 / 2 / 1 |
| OPD seed 0 / 1 | 32 / 23 / 12, 36 / 27 / 14 |
| OPD + task reward | 32 / 23 / 12 |

![Test accuracy over training](figures/fig_acc_curve.png)

*Test accuracy over training for GRPO seed 0, OPD seed 0 and OPD + task reward, all from the same SFT model. GRPO peaks at 52–53 tasks at steps 30–34 and collapses by step 38; OPD stays flat and is slightly higher at step 52. Points after step 26 are exploratory.*

Results that came in after the report was submitted (a fourth GRPO seed, the KL stopping rule, OPD + task reward at step 44, OPD with an external debugger, a Qwen2.5-72B teacher screen) are in [RESULTS_post_submission.md](RESULTS_post_submission.md).

## Repository layout

```
opd/biocoder_env.py          one BioCoder episode (MedAgentGym prompt, parser, validate_code)
opd/agent_loop.py            VeRL agent loop: generate -> run action -> append observation -> repeat
opd/agent_loop_extdbg.py     same, with an external debugger model
configs/                     agent-loop configs (default, format reward, external debugger)
train/                       SLURM scripts: sft.sbatch, run_rl.sbatch, eval_ckpt.sbatch, grpo.sh, opd.sh
scripts/check_tasks.py       benchmark audit: run each reference solution twice
scripts/check_free_credit.py benchmark audit: does a wrong function still get full credit?
scripts/eval_biocoder.py     evaluation on 157 / 78 / 30 tasks, both prompt formats
scripts/                     SFT data conversion, rollout and run analysis, LoRA merging, plots
data/checks/                 per-task audit results and valid-task lists
data/sft/, data/rl/          BioCoder-only SFT data and RL prompt sets
tests/                       CPU tests for the agent loop; replay of released trajectories
docker/                      Dockerfile adding pysam and centrosome to MedAgentGym's image
```

## Running

The scripts target a SLURM cluster with A100/H100/H200 GPUs (NYU Torch). Adjust `torch/env.sh` and the `#SBATCH` lines for other clusters. They also expect a clone of MedAgentGym next to this repo.

```bash
# 1. SFT warm-up (LoRA), then merge and evaluate
sbatch train/sft.sbatch

# 2. RL from the merged SFT model (set STUDENT_PATH)
METHOD=grpo RUN_NAME=grpo_s0 LR=3e-5 SEED=0 sbatch --gres=gpu:2 train/run_rl.sbatch
METHOD=opd  RUN_NAME=opd_s0  LR=3e-5 SEED=0 N_GPUS=1 TEACHER_GPUS=1 TEACHER_TP=1 \
  sbatch --partition=h200_public --gres=gpu:2 train/run_rl.sbatch
# OPD + task reward: add TASK_REWARD=1 to the OPD command

# 3. Evaluate a checkpoint (157 / 78 / 30 tasks, both prompt formats)
RUN_NAME=grpo_s0 STEP=26 sbatch train/eval_ckpt.sbatch
```

Resubmitting with the same `RUN_NAME` resumes from the latest checkpoint. The scripts set `PYTHONHASHSEED=0`, because Python's set ordering changes some tasks' expected output.

## Data

All data in this repo comes from BioCoder (CC-BY-4.0) or from MedAgentGym's public BioCoder trajectories.

The main results start from an SFT model trained on trajectories from seven MedAgentGym datasets. Three of those datasets (MIMIC-III, eICU, TREQS) are derived from credentialed PhysioNet databases. That data, and every model trained on it, is not included and will not be released. With your own PhysioNet access, `scripts/convert_sft_multi.py` rebuilds the set. Without it, `train/sft.sbatch` trains the BioCoder-only SFT model.

## Use of AI tools

I used Claude (Anthropic) to help write and debug the code in this repo, check analyses, and edit the report. I set the research question and hypotheses, made the decisions on which experiments to run and how to evaluate them, and checked the results against the training logs and evaluation outputs.

## Citation

If you use this code, please cite MedAgentGym:

```bibtex
@inproceedings{xu2025medagentgym,
  title     = {{MedAgentGym}: A Scalable Agentic Training Environment for Code-Centric Reasoning in Biomedical Data Science},
  author    = {Xu, Ran and Zhuang, Yuchen and Zhong, Yishan and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```

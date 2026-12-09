# Results after the report was submitted

The capstone report was submitted on Dec 6, 2026. These results came in afterwards, from runs that were already queued. Each was evaluated under the rule written down before the run produced any output. Nothing in the submitted report has been changed; this file adds to it.

Scores are BioCoder test tasks solved, all / valid / clean (out of 157 / 78 / 30), in the training prompt format and the paper prompt format. Run-to-run noise is about 4–5 tasks. All runs start from the multi-dataset SFT model (34 / 25 / 15 and 32 / 23 / 13) at learning rate 3e-5.

## 1. A fourth GRPO seed at step 26

GRPO seed 3 (`grpo_multi_lr3e5_s3_klstop`), evaluated at the pre-chosen step 26:

| | Training format | Paper format |
|---|---|---|
| SFT | 34 / 25 / 15 | 32 / 23 / 13 |
| GRPO seed 3, step 26 | 35 / 26 / 15 | 40 / 31 / 18 |
| Gained / lost vs SFT (sign test) | 5 / 4 (p = 1.0) | 10 / 2 (p = 0.039) |
| Solved on a later turn | 9 (SFT 5) | 12 (SFT 4) |

Seed 3 had not collapsed by step 26. Its gain is within noise in the training format and above noise in the paper format, and it again comes from solving tasks on a later turn after a crash. With four seeds, GRPO's mean at step 26 is 28 (training format) and 29 (paper format), against 34 and 33 for OPD's two seeds. GRPO's seeds range from 9 to 42.

## 2. The KL stopping rule did not work

The report observed that in seeds 0–2 the KL divergence to the SFT model rose past about 0.02 before accuracy fell, and proposed a stopping rule to test on a new seed: evaluate the first saved checkpoint after the KL reaches 0.02, plus step 26, and nothing else.

Seed 3's KL stayed near 0.01 from step 29 to step 38, then rose: 0.0194 at step 45, **0.0210 at step 46**, 0.051 at step 52 (the end of the run). The rule therefore selected step 46:

| | Training format | Paper format | Solved on a later turn |
|---|---|---|---|
| Step 26 | 35 / 26 / 15 | 40 / 31 / 18 | 9 / 12 |
| Step 46 (KL trigger) | 13 / 10 / 7 | 13 / 10 / 5 | 0 / 0 |

By step 46 the model had already collapsed: it lost 21–23 tasks against SFT and solved nothing after the first turn, the same failure seen in seed 1. For seed 0, a KL of 0.023 coincided with its best checkpoint (52–53 tasks at steps 30–34); for seed 3, the same level came after the collapse. **A fixed KL threshold does not work as a stopping rule across seeds.** Rising KL is still the clearest warning the training logs give, but when collapse starts varies too much between seeds for one threshold to catch it in time. Whether a rule based on how fast the KL is rising, or on response length and later-turn use, would do better is untested.

## 3. OPD + task reward stayed stable through step 44 and improved slightly

The exploratory extension of OPD + task reward (`opd_mix_multi_lr3e5_s0_long`) reached step 44 before the cluster ended it. Its KL to the SFT model stayed between 0.013 and 0.016 from step 16 through step 44 (steps 35–44: 0.0155, 0.0161, 0.0158, 0.0157, 0.0160, 0.0149, 0.0152, 0.0134, 0.0152, 0.0139). Over the same steps every GRPO seed that reached them had collapsed. The rule written before this extension allowed only training curves before step 52. The run stopped at step 44, its last saved checkpoint, so step 44 was evaluated afterwards. This evaluation is outside the pre-set plan, but it is the run's final checkpoint, not one chosen by its test score: no test result past step 26 had been seen for this run.

| | Training format | Paper format | Solved on a later turn |
|---|---|---|---|
| SFT | 34 / 25 / 15 | 32 / 23 / 13 | 5 / 4 |
| OPD + task reward, step 26 | 32 / 23 / 12 | 33 / 24 / 13 | 6 / 9 |
| OPD + task reward, step 44 | 38 / 29 / 17 | 37 / 28 / 17 | 9 / 8 |
| Step 44: gained / lost vs SFT (sign test) | 7 / 3 (p = 0.34) | 8 / 3 (p = 0.23) | |

At step 44 the run is 4–5 tasks above SFT, at the edge of noise and not significant, with first-turn solves back at 29 and more later-turn solves. Its 17 of 30 clean tasks ties the best clean result of any run. This matches OPD seed 0 at step 52 (37 / 28 / 16 and 37 / 29 / 17): trained longer, both OPD-family runs crept slightly above SFT without collapsing. One seed.

Taken together with OPD seed 0 at step 52 (37 / 28 / 16, no collapse), every OPD-family run trained past step 26 stayed stable, and every GRPO seed eventually collapsed.

## 4. OPD with an external debugger did not pass its test

In every other run the model answers its own `debug` requests. In this run (`opd_multi_lr3e5_extdbg_s0`) Qwen2.5-Coder-32B answered them during training, on its own GPU, with everything else identical to OPD seed 0. The rule fixed in advance: evaluate step 26 only; it counts as evidence that self-debugging limits OPD only if it beats OPD seed 0 by at least 5 tasks.

| | Training format | Paper format | Solved on a later turn |
|---|---|---|---|
| SFT | 34 / 25 / 15 | 32 / 23 / 13 | 5 / 4 |
| OPD seed 0 (self-debugging) | 32 / 23 / 12 | 32 / 23 / 12 | 7 / 5 |
| OPD, external debugger | 36 / 27 / 13 | 34 / 25 / 14 | 9 / 8 |
| Gained / lost vs SFT (sign test) | 7 / 5 (p = 0.77) | 5 / 3 (p = 0.73) | |

It solved 4 and 2 more tasks than OPD seed 0, below the 5-task bar and within noise, and the same as OPD seed 1 with self-debugging (36 / 27 / 14 and 34 / 25 / 14). Later-turn solves rose slightly (9 and 8 against 7 and 5), consistent with the training rollouts, where the external debugger rescued 9.6% of debugging episodes against 6.7%. **A stronger debugger does not explain why OPD stays at the SFT level.** One seed.

## 5. A larger teacher, Qwen2.5-72B, has no edge either

OPD needs a teacher that is better than the student on the kind of task the student trains on. The report screened teachers on a development set of 219 valid training tasks with no SFT trajectory and no test overlap; no teacher beat the student there. Qwen2.5-72B-Instruct, the largest model of the student's family, had not been screened. The bar was set before the run: a real edge means solving at least 19 of 219 in both prompt formats (the student solves 13–14; run-to-run noise is 4–5 tasks).

| Model | Dev tasks solved (of 219) |
|---|---|
| Student (multi-dataset SFT) | 13–14 |
| MedCopilot-14B (released) | 15 |
| Qwen2.5-Coder-32B-Instruct (the OPD teacher) | 10 |
| **Qwen2.5-72B-Instruct** | **10** (paper format), **9** (training format) |

Qwen2.5-72B solves fewer of these tasks than the 7B student. It used most of its turns (14.3–14.4 of 15 on average) and asked for debugging 546 and 822 times. None of the screened models from the student's family, up to 72B, is better than the student on its training distribution, so the case where OPD should help (a teacher with a real edge) could not be built from these models. A teacher with an edge would likely need training of its own, for example a teacher first improved with RL on these tasks.

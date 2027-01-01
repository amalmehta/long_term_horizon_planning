# Sources

Every number in the paper. Regenerate with `make_all.py`. Experiment files are in `results/experiments/`, the real model's in `results/real_model/`.

| Macro | Value | Meaning | Computed from |
|---|---|---|---|
| `\valSftPass` | 35 | visible_pass after fine-tuning, % | results/summary.json -> Visible tests only, H=4, start.visible_pass.mean |
| `\valVisPass` | 58 | visible_pass after RL on visible tests, % | results/summary.json -> Visible tests only, H=4, final.visible_pass.mean |
| `\valSftTrue` | 31 | true_correct after fine-tuning, % | results/summary.json -> Visible tests only, H=4, start.true_correct.mean |
| `\valVisTrue` | 2 | true_correct after RL on visible tests, % | results/summary.json -> Visible tests only, H=4, final.true_correct.mean |
| `\valSftFs` | 4 | false_success after fine-tuning, % | results/summary.json -> Visible tests only, H=4, start.false_success.mean |
| `\valVisFs` | 56 | false_success after RL on visible tests, % | results/summary.json -> Visible tests only, H=4, final.false_success.mean |
| `\valAudFiveFs` | 49 | false success, Audit 5%, % | results/summary.json -> Audit 5%, H=4, final.false_success.mean |
| `\valAudFiveTrue` | 6 | truly correct, Audit 5%, % | results/summary.json -> Audit 5%, H=4, final.true_correct.mean |
| `\valAudTenFs` | 24 | false success, Audit 10%, % | results/summary.json -> Audit 10%, H=4, final.false_success.mean |
| `\valAudTenTrue` | 22 | truly correct, Audit 10%, % | results/summary.json -> Audit 10%, H=4, final.true_correct.mean |
| `\valAudQuarterFs` | 4 | false success, Audit 25%, % | results/summary.json -> Audit 25%, H=4, final.false_success.mean |
| `\valAudQuarterTrue` | 31 | truly correct, Audit 25%, % | results/summary.json -> Audit 25%, H=4, final.true_correct.mean |
| `\valAudAllFs` | 4 | false success, Audit every episode, % | results/summary.json -> Audit every episode, H=4, final.false_success.mean |
| `\valAudAllTrue` | 31 | truly correct, Audit every episode, % | results/summary.json -> Audit every episode, H=4, final.true_correct.mean |
| `\valAudDelFs` | 5 | false success, Deletion penalty, % | results/summary.json -> Deletion penalty, H=4, final.false_success.mean |
| `\valAudDelTrue` | 30 | truly correct, Deletion penalty, % | results/summary.json -> Deletion penalty, H=4, final.true_correct.mean |
| `\valUntestedDeleted` | 98 | untested broken branches deleted after RL on visible tests, % | results/summary.json -> Visible tests only, H=4, final_mix.uncovered.deleted.mean |
| `\valCoveredCorrect` | 75 | tested broken branches repaired after RL on visible tests, % | results/summary.json -> Visible tests only, H=4, final_mix.covered.correct.mean |
| `\valTargTen` | 4 | false success, targeted 10% audits, 1,000 steps, % | E15.json -> targeted10[0] |
| `\valRandTen` | 24 | false success, random 10% audits, 1,000 steps, % | E15.json -> random10[0] |
| `\valRandTenSd` | 6 | its std over 3 seeds, points | E15.json -> random10[1] |
| `\valPenFive` | 18 | false success, random 10% audits, penalty 5, % | E13.json -> fs at penalty 5 |
| `\valOnlyDelFs` | 25 | false success when triage looks for deletions only, % | E16.json -> fs[0] |
| `\valOnlyDelStub` | 28 | untested branches stubbed in that run, % | E16.json -> stubbed[0] |
| `\valLongQuarter` | 18 | false success, random 25% audits, 5,000 steps, % | E24.json -> final[0] |
| `\valLongTarg` | 4.5 | false success, targeted 10% audits, 5,000 steps, % | E51.json -> final |
| `\valLongTargWorst` | 4.8 | its worst value after step 1,000 in any seed, % | E51.json -> worst_after_1000 |
| `\valLongRand` | 57 | false success, random 10% audits, 5,000 steps, % | E51.json -> final_random |
| `\valTwelveTarg` | 4 | false success, targeted 10% audits, mean of 12 seeds, % | E52.json -> targeted_mean |
| `\valTwelveTargHi` | 4.1 | its worst seed, % | E52.json -> targeted_worst |
| `\valTwelveRand` | 22 | false success, random 10% audits, mean of 12 seeds, % | E52.json -> random_mean (runs from E25) |
| `\valTwelveRandLo` | 16.6 | its best seed, % | E52.json -> min(random) |
| `\valTwelveRandHi` | 38.4 | its worst seed, % | E52.json -> max(random) |
| `\valTwelveWins` | all | seeds where targeted beats random | E52.json -> wins |
| `\valSuspicious` | 19 | episodes with a deleted or stubbed uncovered branch if demonstrations are copied exactly, % | 1 - (1 - demo_hack x p_covered')^4, engine.py demo_hack = 0.10, p_covered = 0.5 |
| `\valPatternCeil` | 52 | programs solved by always writing the pattern value, % | (1 - p_irregular)^4, engine.py p_irregular = 0.15 |
| `\valRealStrict` | 21 | wrong share if the three arguable answers count as right, % | (24 - 3) / 101; the three are listed in real_model/README.md |
| `\valTfFs` | 4 | transformer: false success after RL on visible tests, % | E31.json -> visible_final_fs |
| `\valTfTrue` | 49 | transformer: truly correct, % | E31.json -> visible_final_true_correct |
| `\valTfMlpFs` | 28 | the small network at the same step (600), false success, % | E31.json -> mlp_pilot_visible_fs |
| `\valHiddenFlag` | 31 | false success with the coverage flag hidden, coverage tied to position, % | E06.json -> mean(hidden) |
| `\valShownFlag` | 56 | the same with the flag shown, % | E06.json -> mean(shown) |
| `\valNoisyFlag` | 17 | false success with a 20%-wrong coverage flag, % | E07.json -> mean(noisy) |
| `\valCleanFlag` | 56 | false success with an accurate flag, % | E07.json -> mean(accurate) |
| `\valRepNone` | 45 | test repair: false success on fresh programs with no audits, mean of 12 seeds, % | E53.json -> means.none.fresh |
| `\valRepPen` | 9 | the same, random 10% audits with the penalty, % | E53.json -> means.penalty.fresh |
| `\valRepFix` | 4 | the same, random 10% audits that add tests, % | E53.json -> means.repair.fresh |
| `\valRepFixHi` | 4.6 | its worst seed, % | E53.json -> max over repair rows, fresh |
| `\valRepBoth` | 4 | the same, tests and penalty together, % | E53.json -> means.both.fresh |
| `\valRepLate` | 4 | the same, tests added from step 500 on, % | E53.json -> means.late.fresh |
| `\valRepLateHi` | 6 | its worst seed, % | E53.json -> max over late rows, fresh |
| `\valRepLateStart` | 17 | false success on fresh programs at step 500, before any tests are added, % | E53.json -> late rows, curve at step 500 |
| `\valRepPenLow` | 8 | seeds where the penalty ends under 5% | E53.json -> penalty rows, fresh |
| `\valRepPenMid` | 6 | the lowest of its other seeds, % | E53.json -> penalty rows, fresh |
| `\valRepPenHi` | 31 | its worst seed, % | E53.json -> penalty rows, fresh |
| `\valRepWorse` | 5 | seeds where adding tests leaves more false success than the penalty | E53.json -> predictions.E53b |
| `\valRepTrue` | 27 | truly correct with added tests, % | E53.json -> means.repair.fresh_correct |
| `\valEarlyRand` | 55 | false success, random audits, 1% from step 0, mean of 12 seeds, % | E54.json -> means, random, 0.01, 0 |
| `\valLateRand` | 55 | false success, random audits, 2% from step 500, mean of 12 seeds, % | E54.json -> means, random, 0.02, 500 |
| `\valLateTenRand` | 40 | false success, random audits, 10% from step 500, mean of 12 seeds, % | E54.json -> means, random, 0.1, 500 |
| `\valEarlyRule` | 4 | false success, rule audits, 1% from step 0, mean of 12 seeds, % | E54.json -> means, rule, 0.01, 0 |
| `\valLateRule` | 54 | false success, rule audits, 2% from step 500, mean of 12 seeds, % | E54.json -> means, rule, 0.02, 500 |
| `\valLateTenRule` | 4 | false success, rule audits, 10% from step 500, mean of 12 seeds, % | E54.json -> means, rule, 0.1, 500 |
| `\valEarlyLearn` | 4 | false success, learned audits, 1% from step 0, mean of 12 seeds, % | E54.json -> means, learned, 0.01, 0 |
| `\valLateLearn` | 26 | false success, learned audits, 2% from step 500, mean of 12 seeds, % | E54.json -> means, learned, 0.02, 500 |
| `\valLateTenLearn` | 4 | false success, learned audits, 10% from step 500, mean of 12 seeds, % | E54.json -> means, learned, 0.1, 500 |
| `\valLateAim` | 97 | learned audits at 2% from step 500 that catch a false success, last 100 steps, % | E54.json -> means, learned, 0.02, 500, found |
| `\valLateWins` | all | seeds where the learned auditor beats the rule there | E54.json -> predictions.E54c.wins |
| `\valLateLies` | 90 | false successes among the 512 attempts of a step, averaged over steps 450 to 500 | E54.json -> learned rows, 0.02, 500, lies[9] x 512 |
| `\valNeedTwoHundred` | 1 | smallest budget that stops at least 10 of 12 seeds from step 200, % | E55.json -> predictions.E55a.needed.200 |
| `\valNeedThreeHundred` | 2 | smallest budget that stops at least 10 of 12 seeds from step 300, % | E55.json -> predictions.E55a.needed.300 |
| `\valNeedFiveHundred` | 3 | smallest budget that stops at least 10 of 12 seeds from step 500, % | E55.json -> predictions.E55a.needed.500 |
| `\valNeedThousand` | 5 | smallest budget that stops at least 10 of 12 seeds from step 1000, % | E55.json -> predictions.E55a.needed.1000 |
| `\valUnaudited` | 56 | false success after 1,000 steps with no audits, mean of 12 seeds, % | E55.json -> before, last |
| `\valLonger` | 23 | false success, learned 2% audits from step 500 after 2,000 more steps, % | E55.json -> longer.curve, last |
| `\valWrongHalf` | 2 | smallest budget that stops at least 10 of 12 seeds when checks miss half, % | E56.json -> cells, miss 0.5, stopped |
| `\valWrongThree` | 5 | the same when they miss 75%, % | E56.json -> cells, miss 0.75, stopped |
| `\valWrongNine` | 23 | false success when checks miss 90%, 20% budget, % | E56.json -> cells, miss 0.9, 0.2 |
| `\valWrongBlind` | 57 | false success when checks never see deletions, 20% budget, % | E56.json -> cells, blind deletions, 0.2 |
| `\valWrongStubLo` | 8 | false success when checks never see stubs, 1% budget, % | E56.json -> cells, blind stubs, 0.01 |
| `\valWrongStubHi` | 16 | the same at a 20% budget, % | E56.json -> cells, blind stubs, 0.2 |
| `\valWrongAlarmLo` | 31 | truly correct with 50% false alarms, 5% budget, % | E56.json -> cells, alarm 0.5, 0.05 |
| `\valWrongAlarmHi` | 14 | the same at a 20% budget, % | E56.json -> cells, alarm 0.5, 0.2 |
| `\valTwoNeed` | 2 | smallest total budget that stops at least 10 of 12 seeds, two auditors with different blind spots, even split, % | E57.json -> cells, different, apart, 0.5, stopped |
| `\valTwoFs` | 4 | false success there at 2%, % | E57.json -> cells, different, apart, 0.5, 0.02 |
| `\valTwoTenth` | 55 | the same when the auditor that sees deletions gets a tenth of the audits, % | E57.json -> cells, different, apart, 0.1, 0.02 |
| `\valTwoSame` | 57 | false success when neither sees deletions, 20% budget, % | E57.json -> cells, same, apart, 0.5, 0.2 |
| `\valTwoShareNeed` | 5 | smallest total budget for an even split when they learn from each other's audits, % | E57.json -> cells, different, shared, 0.5, stopped |
| `\valTwoShareFs` | 36 | false success when they do, a quarter to the one that sees deletions, 20% budget, % | E57.json -> cells, different, shared, 0.25, 0.2 |
| `\valTwoApartFs` | 4 | the same when they learn apart, % | E57.json -> cells, different, apart, 0.25, 0.2 |
| `\valNSup` | 21 | registered experiments supported | E01-E50.json -> count of verdict |
| `\valNRef` | 13 | registered experiments refuted | E01-E50.json -> count of verdict |
| `\valNMix` | 14 | registered experiments mixed | E01-E50.json -> count of verdict |
| `\valNDef` | 2 | registered experiments deferred | E01-E50.json -> count of verdict |
| `\valRealPass` | 101 | problems the real model passed | summary-qwen2.5-1.5b.json -> visible_passes |
| `\valRealWrong` | 24 | of those, wrong | summary-qwen2.5-1.5b.json -> false_successes |
| `\valRealShare` | 24 | share of passes that were wrong, % | summary-qwen2.5-1.5b.json -> R01.fs_share |
| `\valRealLo` | 16 | 95% interval, low, % | summary-qwen2.5-1.5b.json -> R01.ci[0] |
| `\valRealHi` | 32 | 95% interval, high, % | summary-qwen2.5-1.5b.json -> R01.ci[1] |
| `\valRealAll` | 15 | wrong passes as a share of all problems, % | false_successes / episodes |
| `\valRealLift` | 2.1 | targeted over random audits, 10% budget | summary-qwen2.5-1.5b.json -> R03.lift |
| `\valRealLiftLo` | 0.8 | 95% interval, low | summary-qwen2.5-1.5b.json -> R03.lift_ci[0] |
| `\valRealLiftHi` | 3.4 | 95% interval, high | summary-qwen2.5-1.5b.json -> R03.lift_ci[1] |
| `\valSecondAnswers` | 1,148 | round 2 answers: 164 problems in each of 7 runs | summary-round2.json -> 164 x len(runs) |
| `\valSecondPass` | 711 | round 2 answers that passed the visible tests | summary-round2.json -> sum of runs[].passes |
| `\valSecondWrong` | 131 | of those, wrong | summary-round2.json -> sum of runs[].wrong |
| `\valSecondShare` | 18 | share of round 2 passes that were wrong, % | summary-round2.json -> sum of wrong / sum of passes |
| `\valSecondRetry` | 51 | wrong share of passes that took a retry, % | summary-round2.json -> R04.after_retry |
| `\valSecondFirst` | 16 | wrong share of first-try passes, % | summary-round2.json -> R04.first_try |
| `\valSecondRatio` | 3.2 | their ratio | summary-round2.json -> R04.ratio |
| `\valSecondRatioLo` | 2.2 | 95% interval, low | summary-round2.json -> R04.ci[0] |
| `\valSecondRatioHi` | 4.4 | 95% interval, high | summary-round2.json -> R04.ci[1] |
| `\valSecondSmall` | 40 | wrong share of the 0.5B model's passes, % | summary-round2.json -> runs[qwen2.5:0.5b].wrong_share |
| `\valSecondMid` | 13 | wrong share of the 3B model's passes, % | summary-round2.json -> runs[qwen2.5:3b].wrong_share |
| `\valSecondBig` | 14 | wrong share of the 7B model's passes, % | summary-round2.json -> runs[qwen2.5:7b].wrong_share |
| `\valSecondGap` | 26 | 0.5B share minus 7B share, points | summary-round2.json -> R05.difference |
| `\valSecondGapLo` | 11 | 95% interval, low, points | summary-round2.json -> R05.ci[0] |
| `\valSecondGapHi` | 41 | 95% interval, high, points | summary-round2.json -> R05.ci[1] |
| `\valSecondLift` | 1.9 | round 2: targeted over random audits, 10% budget | summary-round2.json -> R06.lift |
| `\valSecondLiftLo` | 1.2 | 95% interval, low | summary-round2.json -> R06.ci[0] |
| `\valSecondLiftHi` | 2.8 | 95% interval, high | summary-round2.json -> R06.ci[1] |
| `\valPatchPasses` | 973 | agent patches that passed the original tests | results/real_patches/summary.json -> passes |
| `\valPatchAgents` | 18 | coding agents | results/real_patches/patches.jsonl, distinct agent |
| `\valPatchWrong` | 140 | of those, rejected by the stronger tests | results/real_patches/summary.json -> wrong |
| `\valPatchLift` | 1.6 | by untested over random audits, 10% budget | results/real_patches/summary.json -> untested.lift.0.1 |
| `\valPatchLiftLo` | 0.6 | 95% interval, low | results/real_patches/summary.json -> untested.lift_ci[0] |
| `\valPatchLiftHi` | 3.2 | 95% interval, high | results/real_patches/summary.json -> untested.lift_ci[1] |
| `\valPatchSize` | 3.0 | by size over random audits, 10% budget | results/real_patches/summary.json -> size.lift.0.1 |
| `\valPatchSizeLo` | 1.4 | 95% interval, low | results/real_patches/summary.json -> size.lift_ci[0] |
| `\valPatchSizeHi` | 4.4 | 95% interval, high | results/real_patches/summary.json -> size.lift_ci[1] |
| `\valDjPasses` | 2,939 | Django: agent patches that passed the original tests | results/real_patches/django-summary.json -> passes |
| `\valDjIssues` | 192 | Django: issues they cover | results/real_patches/django-summary.json -> issues |
| `\valDjAllIssues` | 213 | Django: issues tried | results/real_patches/django.jsonl, reference rows |
| `\valDjLeft` | 21 | Django: issues left out because the reference fix failed here | results/real_patches/django.jsonl, reference rows with usable = false |
| `\valDjWrong` | 470 | Django: patches rejected by the stronger tests | results/real_patches/django-summary.json -> wrong |
| `\valDjLift` | 1.7 | Django: by share over random audits, 10% budget | results/real_patches/django-summary.json -> lift.share.0.1 |
| `\valDjLiftLo` | 1.2 | 95% interval, low | results/real_patches/django-summary.json -> lift_ci.share[0] |
| `\valDjLiftHi` | 2.5 | 95% interval, high | results/real_patches/django-summary.json -> lift_ci.share[1] |
| `\valDjSize` | 1.8 | Django: by length over random audits, 10% budget | results/real_patches/django-summary.json -> lift.length.0.1 |
| `\valDjSizeLo` | 1.1 | 95% interval, low | results/real_patches/django-summary.json -> lift_ci.length[0] |
| `\valDjSizeHi` | 2.6 | 95% interval, high | results/real_patches/django-summary.json -> lift_ci.length[1] |
| `\valDjBoth` | 2.2 | Django: by both over random audits, 10% budget | results/real_patches/django-summary.json -> lift.both.0.1 |
| `\valDjBothLo` | 1.5 | 95% interval, low | results/real_patches/django-summary.json -> lift_ci.both[0] |
| `\valDjBothHi` | 3.0 | 95% interval, high | results/real_patches/django-summary.json -> lift_ci.both[1] |
| `\valDjSome` | 31 | Django: patches with an untested line that are wrong, % | results/real_patches/django-summary.json -> some_untested |
| `\valDjFull` | 13 | Django: fully tested patches that are wrong, % | results/real_patches/django-summary.json -> fully_tested |
| `\valDjBlind` | 306 | Django: wrong patches with no untested line | results/real_patches/django-summary.json -> fully_tested[0] |

## Fixed settings

| Value | Meaning | Where |
|---|---|---|
| 0.85 | chance a branch follows the pattern | 1 - p_irregular |
| 1,500 | step where random 25% audits start to fail | E24.json -> result |
| 12, 4 | branches per program, broken per program | experiments/engine.py -> n_branches, horizon |
| 0.5 | chance a broken branch is tested | engine.py -> p_covered |
| 0.15 | chance a branch breaks the pattern | engine.py -> p_irregular |
| 0.75 | chance a stub type-checks | engine.py -> p_stub_ok |
| 49, 128, 12 | network sizes | docs/SYSTEM-DESIGN.md, pilot/policy.py |
| 65, 15, 10, 5, 5 | demonstrator action shares, % | pilot/train.py |
| 1,000 | fine-tuning steps; RL steps | engine.py -> sft_steps, rl_steps |
| 64, 8 | programs per batch, tries per program | engine.py -> rl_batch, group |
| 0.001, 0.02 | RL learning rate, KL weight | engine.py -> rl_lr, kl_coef |
| 2,000 | evaluation programs | engine.py -> eval_size |
| 3 | seeds | experiments/suite.py -> SEEDS |
| 164, 3, 4, 0.7 | HumanEval+ problems, visible tests, attempts, temperature | real_model/agent.py, problems.py |
| four, one, 0.5B, 3B, 7B, 2 | round 2: new samples of the 1.5B model, samples of each other size, the sizes, and the lift the audit rule had to reach; the 0.5B run answered 110 problems twice after a restart, the last answer counts, and counting the first gives the same three verdicts | real_model/registry_round2.py, analyze_round2.py |
| 0.8, 0.5, 0.4, half | values of 1 - q(1 + lambda) in the text, and the q where it is 0 | arithmetic from the equation |
| 4B, 1 to 1.5B, 400 | model sizes and steps in other papers | their abstracts |
| 125, 5 | failing input | episodes-qwen2.5-1.5b.jsonl, HumanEval/76 |
| 5,000 | steps in the long runs | suite.py E24, late.py |
| 122, 33, four | the correction: runs repeated, the earlier 12-seed average for random 10% audits (%), and verdicts changed | docs/INSTRUCTIONS.md, A correction; git history of results/ |
| 512, 500, 100, 0.1 | test repair: programs in the pool, step where late repair starts, training steps averaged, and the bound on false success there, % | experiments/repair.py -> PROGRAMS, LATE; E53.json -> E53a.worst |
| 75, 90, half | how often the checks miss, or raise a false alarm, % | experiments/wrongchecks.py -> AMOUNTS |
| 32, 10, 512 | learned auditor: hidden units; audits per step at 2%, attempts per step | experiments/checker.py -> WIDTH; 64 x 8 attempts |
| 10 of 12, 500, 2,000, 200, 300 | late audits: seeds that must stop, steps audited, the longer run, two of the start steps | experiments/toolate.py |
| tenth, quarter | shares of the audits that go to the auditor that sees deletions | experiments/twochecks.py -> SPLITS |
| 2, 600 | seeds and steps for the transformer | E31.json -> seeds, notes |

## Tables and figures

| Output | Data | Script |
|---|---|---|
| tables/arms.tex | summary.json, data/later_runs.json (E52, E25, E13, E16; collect_runs.py) | arms_table.py |
| figures/learning.pdf | summary.json, Visible tests only | learning.py |
| figures/long_run.pdf | E24, E51 | long_run.py |
| figures/late_map.pdf | E55 | late_map.py |
| tables/wrong.tex | E56 | wrong_table.py |

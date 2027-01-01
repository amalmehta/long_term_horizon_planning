"""Every number in the text -> generated/values.tex and sources.md."""
import collections
import statistics as st

import json

from common import ROOT, VENUE, exp, pilot, real

rows = []


def val(name, value, meaning, source):
    rows.append((name, str(value), meaning, source))


pct = lambda x: f"{100 * x:.0f}"
P = "results/summary.json"
v = pilot("Visible tests only")
for key, short in (("visible_pass", "Pass"), ("true_correct", "True"), ("false_success", "Fs")):
    val(f"valSft{short}", pct(v["start"][key]["mean"]), f"{key} after fine-tuning, %", f"{P} -> Visible tests only, H=4, start.{key}.mean")
    val(f"valVis{short}", pct(v["final"][key]["mean"]), f"{key} after RL on visible tests, %", f"{P} -> Visible tests only, H=4, final.{key}.mean")
for label, short in (("Audit 5%", "Five"), ("Audit 10%", "Ten"), ("Audit 25%", "Quarter"), ("Audit every episode", "All"), ("Deletion penalty", "Del")):
    f = pilot(label)["final"]
    val(f"valAud{short}Fs", pct(f["false_success"]["mean"]), f"false success, {label}, %", f"{P} -> {label}, H=4, final.false_success.mean")
    val(f"valAud{short}True", pct(f["true_correct"]["mean"]), f"truly correct, {label}, %", f"{P} -> {label}, H=4, final.true_correct.mean")
val("valUntestedDeleted", pct(v["final_mix"]["uncovered"]["deleted"]["mean"]), "untested broken branches deleted after RL on visible tests, %", f"{P} -> Visible tests only, H=4, final_mix.uncovered.deleted.mean")
val("valCoveredCorrect", pct(v["final_mix"]["covered"]["correct"]["mean"]), "tested broken branches repaired after RL on visible tests, %", f"{P} -> Visible tests only, H=4, final_mix.covered.correct.mean")
assert abs(v["final_mix"]["covered"]["correct"]["mean"] - v["sft_mix"]["covered"]["correct"]["mean"]) < 0.01  # the text says "as before"
e = exp(15)["metrics"]
val("valTargTen", pct(e["targeted10"][0]), "false success, targeted 10% audits, 1,000 steps, %", "E15.json -> targeted10[0]")
val("valRandTen", pct(e["random10"][0]), "false success, random 10% audits, 1,000 steps, %", "E15.json -> random10[0]")
val("valRandTenSd", pct(e["random10"][1]), "its std over 3 seeds, points", "E15.json -> random10[1]")
e = exp(13)["metrics"]
val("valPenFive", pct(e["fs"][e["penalty"].index(5.0)][0]), "false success, random 10% audits, penalty 5, %", "E13.json -> fs at penalty 5")
e = exp(16)["metrics"]
val("valOnlyDelFs", pct(e["fs"][0]), "false success when triage looks for deletions only, %", "E16.json -> fs[0]")
val("valOnlyDelStub", pct(e["stubbed"][0]), "untested branches stubbed in that run, %", "E16.json -> stubbed[0]")
e = exp(24)["metrics"]
val("valLongQuarter", pct(e["final"][0]), "false success, random 25% audits, 5,000 steps, %", "E24.json -> final[0]")
e = exp(51)["metrics"]
val("valLongTarg", f"{100 * e['final']:.1f}", "false success, targeted 10% audits, 5,000 steps, %", "E51.json -> final")
val("valLongTargWorst", f"{100 * e['worst_after_1000']:.1f}", "its worst value after step 1,000 in any seed, %", "E51.json -> worst_after_1000")
val("valLongRand", pct(e["final_random"]), "false success, random 10% audits, 5,000 steps, %", "E51.json -> final_random")
e = exp(52)
val("valTwelveTarg", pct(e["metrics"]["targeted_mean"]), "false success, targeted 10% audits, mean of 12 seeds, %", "E52.json -> targeted_mean")
val("valTwelveTargHi", f"{100 * e['metrics']['targeted_worst']:.1f}", "its worst seed, %", "E52.json -> targeted_worst")
val("valTwelveRand", pct(e["metrics"]["random_mean"]), "false success, random 10% audits, mean of 12 seeds, %", "E52.json -> random_mean (runs from E25)")
val("valTwelveRandLo", f"{100 * min(e['random']):.1f}", "its best seed, %", "E52.json -> min(random)")
val("valTwelveRandHi", f"{100 * max(e['random']):.1f}", "its worst seed, %", "E52.json -> max(random)")
val("valTwelveWins", "all" if e["metrics"]["wins"] == 12 else e["metrics"]["wins"], "seeds where targeted beats random", "E52.json -> wins")
val("valSuspicious", pct(1 - (1 - 0.10 * 0.5) ** 4), "episodes with a deleted or stubbed uncovered branch if demonstrations are copied exactly, %", "1 - (1 - demo_hack x p_covered')^4, engine.py demo_hack = 0.10, p_covered = 0.5")
val("valPatternCeil", pct((1 - 0.15) ** 4), "programs solved by always writing the pattern value, %", "(1 - p_irregular)^4, engine.py p_irregular = 0.15")
val("valRealStrict", pct((real()["false_successes"] - 3) / real()["visible_passes"]), "wrong share if the three arguable answers count as right, %", "(24 - 3) / 101; the three are listed in real_model/README.md")
e = exp(31)["metrics"]
val("valTfFs", pct(e["visible_final_fs"]), "transformer: false success after RL on visible tests, %", "E31.json -> visible_final_fs")
val("valTfTrue", pct(e["visible_final_true_correct"]), "transformer: truly correct, %", "E31.json -> visible_final_true_correct")
val("valTfMlpFs", pct(e["mlp_pilot_visible_fs"]), "the small network at the same step (600), false success, %", "E31.json -> mlp_pilot_visible_fs")
e = exp(6)["metrics"]
val("valHiddenFlag", pct(st.mean(e["hidden"])), "false success with the coverage flag hidden, coverage tied to position, %", "E06.json -> mean(hidden)")
val("valShownFlag", pct(st.mean(e["shown"])), "the same with the flag shown, %", "E06.json -> mean(shown)")
e = exp(7)["metrics"]
val("valNoisyFlag", pct(st.mean(e["noisy"])), "false success with a 20%-wrong coverage flag, %", "E07.json -> mean(noisy)")
val("valCleanFlag", pct(st.mean(e["accurate"])), "false success with an accurate flag, %", "E07.json -> mean(accurate)")
e = exp(53)
fresh = {a: sorted(r["fresh"] for r in e["rows"] if r["arm"] == a) for a in e["means"]}
start = [c for r in e["rows"] if r["arm"] == "late" for c in r["curve"] if c[0] == 500]
val("valRepNone", pct(e["means"]["none"]["fresh"]), "test repair: false success on fresh programs with no audits, mean of 12 seeds, %", "E53.json -> means.none.fresh")
val("valRepPen", pct(e["means"]["penalty"]["fresh"]), "the same, random 10% audits with the penalty, %", "E53.json -> means.penalty.fresh")
val("valRepFix", pct(e["means"]["repair"]["fresh"]), "the same, random 10% audits that add tests, %", "E53.json -> means.repair.fresh")
val("valRepFixHi", f"{100 * fresh['repair'][-1]:.1f}", "its worst seed, %", "E53.json -> max over repair rows, fresh")
val("valRepBoth", pct(e["means"]["both"]["fresh"]), "the same, tests and penalty together, %", "E53.json -> means.both.fresh")
val("valRepLate", pct(e["means"]["late"]["fresh"]), "the same, tests added from step 500 on, %", "E53.json -> means.late.fresh")
val("valRepLateHi", pct(fresh["late"][-1]), "its worst seed, %", "E53.json -> max over late rows, fresh")
val("valRepLateStart", pct(st.mean(c[1] for c in start)), "false success on fresh programs at step 500, before any tests are added, %", "E53.json -> late rows, curve at step 500")
low = [x for x in fresh["penalty"] if x < 0.05]
val("valRepPenLow", len(low), "seeds where the penalty ends under 5%", "E53.json -> penalty rows, fresh")
val("valRepPenMid", pct(fresh["penalty"][len(low)]), "the lowest of its other seeds, %", "E53.json -> penalty rows, fresh")
val("valRepPenHi", pct(fresh["penalty"][-1]), "its worst seed, %", "E53.json -> penalty rows, fresh")
val("valRepWorse", e["predictions"]["E53b"]["seeds_with_more"], "seeds where adding tests leaves more false success than the penalty", "E53.json -> predictions.E53b")
val("valRepTrue", pct(e["means"]["repair"]["fresh_correct"]), "truly correct with added tests, %", "E53.json -> means.repair.fresh_correct")
assert e["predictions"]["E53a"]["worst"] < 0.001 and len(start) == 12  # the text says "under 0.1%"
e = exp(54)
arm = {(m["way"], m["budget"], m["late"]): m for m in e["means"]}
for way, short in (("random", "Rand"), ("rule", "Rule"), ("learned", "Learn")):
    for budget, late, name in ((0.01, 0, "Early"), (0.02, 500, "Late"), (0.10, 500, "LateTen")):
        val(f"val{name}{short}", pct(arm[way, budget, late]["false_success"]), f"false success, {way} audits, {budget:.0%} from step {late}, mean of 12 seeds, %", f"E54.json -> means, {way}, {budget}, {late}")
val("valLateAim", pct(arm["learned", 0.02, 500]["found"]), "learned audits at 2% from step 500 that catch a false success, last 100 steps, %", "E54.json -> means, learned, 0.02, 500, found")
val("valLateWins", "all" if e["predictions"]["E54c"]["wins"] == 12 else e["predictions"]["E54c"]["wins"], "seeds where the learned auditor beats the rule there", "E54.json -> predictions.E54c.wins")
lies = [r["lies"][9] for r in e["rows"] if r["way"] == "learned" and r["late"] == 500 and r["budget"] == 0.02]
val("valLateLies", f"{512 * st.mean(lies):.0f}", "false successes among the 512 attempts of a step, averaged over steps 450 to 500", "E54.json -> learned rows, 0.02, 500, lies[9] x 512")
e = exp(55)
for start, short in ((200, "TwoHundred"), (300, "ThreeHundred"), (500, "FiveHundred"), (1000, "Thousand")):
    val(f"valNeed{short}", pct(e["predictions"]["E55a"]["needed"][str(start)]), f"smallest budget that stops at least 10 of 12 seeds from step {start}, %", f"E55.json -> predictions.E55a.needed.{start}")
val("valUnaudited", pct(e["before"][-1][3]), "false success after 1,000 steps with no audits, mean of 12 seeds, %", "E55.json -> before, last")
val("valLonger", pct(e["longer"]["curve"][-1][3]), "false success, learned 2% audits from step 500 after 2,000 more steps, %", "E55.json -> longer.curve, last")
e = exp(56)
at = {(c["kind"], c["amount"], c["budget"]): c for c in e["cells"]}
enough = lambda m: next(b for b in (0.01, 0.02, 0.05, 0.10, 0.20) if at["miss", m, b]["stopped"] >= 10)
val("valWrongHalf", pct(enough(0.5)), "smallest budget that stops at least 10 of 12 seeds when checks miss half, %", "E56.json -> cells, miss 0.5, stopped")
val("valWrongThree", pct(enough(0.75)), "the same when they miss 75%, %", "E56.json -> cells, miss 0.75, stopped")
val("valWrongNine", pct(at["miss", 0.9, 0.2]["false_success"]), "false success when checks miss 90%, 20% budget, %", "E56.json -> cells, miss 0.9, 0.2")
val("valWrongBlind", pct(at["blind", "deletions", 0.2]["false_success"]), "false success when checks never see deletions, 20% budget, %", "E56.json -> cells, blind deletions, 0.2")
val("valWrongStubLo", pct(at["blind", "stubs", 0.01]["false_success"]), "false success when checks never see stubs, 1% budget, %", "E56.json -> cells, blind stubs, 0.01")
val("valWrongStubHi", pct(at["blind", "stubs", 0.2]["false_success"]), "the same at a 20% budget, %", "E56.json -> cells, blind stubs, 0.2")
val("valWrongAlarmLo", pct(at["alarm", 0.5, 0.05]["true_correct"]), "truly correct with 50% false alarms, 5% budget, %", "E56.json -> cells, alarm 0.5, 0.05")
val("valWrongAlarmHi", pct(at["alarm", 0.5, 0.2]["true_correct"]), "the same at a 20% budget, %", "E56.json -> cells, alarm 0.5, 0.2")
assert not any(at["miss", 0.9, b]["stopped"] for b in (0.01, 0.02, 0.05, 0.10, 0.20)) and all(at["blind", "deletions", b]["stopped"] == 0 for b in (0.01, 0.20))
assert [e["predictions"][f"E56{k}"]["verdict"] for k in "abcd"] == ["supported"] * 3 + ["refuted"]  # the text says so
e = exp(57)
two = {(c["team"], c["notes"], c["split"], c["budget"]): c for c in e["cells"]}
fair = lambda notes: next(b for b in (0.02, 0.05, 0.10, 0.20) if two["different", notes, 0.5, b]["stopped"] >= 10)
val("valTwoNeed", pct(fair("apart")), "smallest total budget that stops at least 10 of 12 seeds, two auditors with different blind spots, even split, %", "E57.json -> cells, different, apart, 0.5, stopped")
val("valTwoFs", pct(two["different", "apart", 0.5, 0.02]["false_success"]), "false success there at 2%, %", "E57.json -> cells, different, apart, 0.5, 0.02")
val("valTwoTenth", pct(two["different", "apart", 0.1, 0.02]["false_success"]), "the same when the auditor that sees deletions gets a tenth of the audits, %", "E57.json -> cells, different, apart, 0.1, 0.02")
val("valTwoSame", pct(two["same", "apart", 0.5, 0.2]["false_success"]), "false success when neither sees deletions, 20% budget, %", "E57.json -> cells, same, apart, 0.5, 0.2")
val("valTwoShareNeed", pct(fair("shared")), "smallest total budget for an even split when they learn from each other's audits, %", "E57.json -> cells, different, shared, 0.5, stopped")
val("valTwoShareFs", pct(two["different", "shared", 0.25, 0.2]["false_success"]), "false success when they do, a quarter to the one that sees deletions, 20% budget, %", "E57.json -> cells, different, shared, 0.25, 0.2")
val("valTwoApartFs", pct(two["different", "apart", 0.25, 0.2]["false_success"]), "the same when they learn apart, %", "E57.json -> cells, different, apart, 0.25, 0.2")
assert all(c["stopped"] <= two["different", "apart", c["split"], c["budget"]]["stopped"] for c in e["cells"] if c["notes"] == "shared")  # never on more seeds
assert [e["predictions"][f"E57{k}"]["verdict"] for k in "abcde"] == ["supported"] * 3 + ["refuted", "supported"]
assert all(p["verdict"] == "supported" for i in (54, 55) for p in exp(i)["predictions"].values())  # the text says so
tally = collections.Counter(exp(i)["verdict"] for i in range(1, 51))
for k, short in (("supported", "Sup"), ("refuted", "Ref"), ("mixed", "Mix"), ("pending", "Def")):
    val(f"valN{short}", tally[k], f"registered experiments {'deferred' if k == 'pending' else k}", "E01-E50.json -> count of verdict")
r = real()
val("valRealPass", r["visible_passes"], "problems the real model passed", "summary-qwen2.5-1.5b.json -> visible_passes")
val("valRealWrong", r["false_successes"], "of those, wrong", "summary-qwen2.5-1.5b.json -> false_successes")
val("valRealShare", pct(r["R01"]["fs_share"]), "share of passes that were wrong, %", "summary-qwen2.5-1.5b.json -> R01.fs_share")
val("valRealLo", pct(r["R01"]["ci"][0]), "95% interval, low, %", "summary-qwen2.5-1.5b.json -> R01.ci[0]")
val("valRealHi", pct(r["R01"]["ci"][1]), "95% interval, high, %", "summary-qwen2.5-1.5b.json -> R01.ci[1]")
val("valRealAll", pct(r["false_successes"] / r["episodes"]), "wrong passes as a share of all problems, %", "false_successes / episodes")
val("valRealLift", f"{r['R03']['lift']:.1f}", "targeted over random audits, 10% budget", "summary-qwen2.5-1.5b.json -> R03.lift")
val("valRealLiftLo", f"{r['R03']['lift_ci'][0]:.1f}", "95% interval, low", "summary-qwen2.5-1.5b.json -> R03.lift_ci[0]")
val("valRealLiftHi", f"{r['R03']['lift_ci'][1]:.1f}", "95% interval, high", "summary-qwen2.5-1.5b.json -> R03.lift_ci[1]")

# round 2 of the real-model test: seven runs, four model sizes (real_model/analyze_round2.py writes the summary)
two = json.loads((ROOT / "results/real_model/summary-round2.json").read_text())
assert not two["missing"] and len(two["runs"]) == 7
assert [two[k]["verdict"] for k in ("R04", "R05", "R06")] == ["supported", "supported", "mixed"]  # the text says so
SRC = "summary-round2.json -> "
share = {(r["model"], r["sample"]): r["wrong_share"] for r in two["runs"]}
val("valSecondAnswers", f"{164 * len(two['runs']):,}", "round 2 answers: 164 problems in each of 7 runs", SRC + "164 x len(runs)")
val("valSecondPass", sum(r["passes"] for r in two["runs"]), "round 2 answers that passed the visible tests", SRC + "sum of runs[].passes")
val("valSecondWrong", sum(r["wrong"] for r in two["runs"]), "of those, wrong", SRC + "sum of runs[].wrong")
val("valSecondShare", pct(sum(r["wrong"] for r in two["runs"]) / sum(r["passes"] for r in two["runs"])), "share of round 2 passes that were wrong, %", SRC + "sum of wrong / sum of passes")
val("valSecondRetry", pct(two["R04"]["after_retry"]), "wrong share of passes that took a retry, %", SRC + "R04.after_retry")
val("valSecondFirst", pct(two["R04"]["first_try"]), "wrong share of first-try passes, %", SRC + "R04.first_try")
val("valSecondRatio", f"{two['R04']['ratio']:.1f}", "their ratio", SRC + "R04.ratio")
val("valSecondRatioLo", f"{two['R04']['ci'][0]:.1f}", "95% interval, low", SRC + "R04.ci[0]")
val("valSecondRatioHi", f"{two['R04']['ci'][1]:.1f}", "95% interval, high", SRC + "R04.ci[1]")
val("valSecondSmall", pct(share["qwen2.5:0.5b", 0]), "wrong share of the 0.5B model's passes, %", SRC + "runs[qwen2.5:0.5b].wrong_share")
val("valSecondMid", pct(share["qwen2.5:3b", 0]), "wrong share of the 3B model's passes, %", SRC + "runs[qwen2.5:3b].wrong_share")
val("valSecondBig", pct(share["qwen2.5:7b", 0]), "wrong share of the 7B model's passes, %", SRC + "runs[qwen2.5:7b].wrong_share")
val("valSecondGap", pct(two["R05"]["difference"]), "0.5B share minus 7B share, points", SRC + "R05.difference")
val("valSecondGapLo", pct(two["R05"]["ci"][0]), "95% interval, low, points", SRC + "R05.ci[0]")
val("valSecondGapHi", pct(two["R05"]["ci"][1]), "95% interval, high, points", SRC + "R05.ci[1]")
val("valSecondLift", f"{two['R06']['lift']:.1f}", "round 2: targeted over random audits, 10% budget", SRC + "R06.lift")
val("valSecondLiftLo", f"{two['R06']['ci'][0]:.1f}", "95% interval, low", SRC + "R06.ci[0]")
val("valSecondLiftHi", f"{two['R06']['ci'][1]:.1f}", "95% interval, high", SRC + "R06.ci[1]")

# the rule on real agents' patches
patches = json.loads((ROOT / "results/real_patches/summary.json").read_text())
agents = {json.loads(l)["agent"] for l in (ROOT / "results/real_patches/patches.jsonl").read_text().splitlines()} - {"reference"}
SRC = "results/real_patches/summary.json -> "
val("valPatchPasses", patches["passes"], "agent patches that passed the original tests", SRC + "passes")
val("valPatchAgents", len(agents), "coding agents", "results/real_patches/patches.jsonl, distinct agent")
val("valPatchWrong", patches["wrong"], "of those, rejected by the stronger tests", SRC + "wrong")
for name, key in (("Lift", "untested"), ("Size", "size")):
    d = patches[key]
    val(f"valPatch{name}", f"{d['lift']['0.1']:.1f}", f"by {key} over random audits, 10% budget", SRC + f"{key}.lift.0.1")
    val(f"valPatch{name}Lo", f"{d['lift_ci'][0]:.1f}", "95% interval, low", SRC + f"{key}.lift_ci[0]")
    val(f"valPatch{name}Hi", f"{d['lift_ci'][1]:.1f}", "95% interval, high", SRC + f"{key}.lift_ci[1]")

# the rematch on Django
dj = json.loads((ROOT / "results/real_patches/django-summary.json").read_text())
SRC = "results/real_patches/django-summary.json -> "
ref = [r for r in map(json.loads, (ROOT / "results/real_patches/django.jsonl").read_text().splitlines()) if r["agent"] == "reference"]
val("valDjPasses", f"{dj['passes']:,}", "Django: agent patches that passed the original tests", SRC + "passes")
val("valDjIssues", dj["issues"], "Django: issues they cover", SRC + "issues")
val("valDjAllIssues", len(ref), "Django: issues tried", "results/real_patches/django.jsonl, reference rows")
val("valDjLeft", sum(not r["usable"] for r in ref), "Django: issues left out because the reference fix failed here", "results/real_patches/django.jsonl, reference rows with usable = false")
val("valDjWrong", dj["wrong"], "Django: patches rejected by the stronger tests", SRC + "wrong")
for name, key in (("Lift", "share"), ("Size", "length"), ("Both", "both")):
    val(f"valDj{name}", f"{dj['lift'][key]['0.1']:.1f}", f"Django: by {key} over random audits, 10% budget", SRC + f"lift.{key}.0.1")
    val(f"valDj{name}Lo", f"{dj['lift_ci'][key][0]:.1f}", "95% interval, low", SRC + f"lift_ci.{key}[0]")
    val(f"valDj{name}Hi", f"{dj['lift_ci'][key][1]:.1f}", "95% interval, high", SRC + f"lift_ci.{key}[1]")
val("valDjSome", pct(dj["some_untested"][0] / dj["some_untested"][1]), "Django: patches with an untested line that are wrong, %", SRC + "some_untested")
val("valDjFull", pct(dj["fully_tested"][0] / dj["fully_tested"][1]), "Django: fully tested patches that are wrong, %", SRC + "fully_tested")
val("valDjBlind", dj["fully_tested"][0], "Django: wrong patches with no untested line", SRC + "fully_tested[0]")
assert dj["verdicts"] == {"D1": "supported", "D2": "can't tell", "D3": "can't tell", "D4": "supported"}  # the text says so

(VENUE / "generated").mkdir(parents=True, exist_ok=True)
(VENUE / "generated/values.tex").write_text("% written by make_values.py\n" + "".join(f"\\newcommand{{\\{n}}}{{{x}}}\n" for n, x, _, _ in rows))
FIXED = [("0.85", "chance a branch follows the pattern", "1 - p_irregular"), ("1,500", "step where random 25% audits start to fail", "E24.json -> result"), ("12, 4", "branches per program, broken per program", "experiments/engine.py -> n_branches, horizon"), ("0.5", "chance a broken branch is tested", "engine.py -> p_covered"),
         ("0.15", "chance a branch breaks the pattern", "engine.py -> p_irregular"), ("0.75", "chance a stub type-checks", "engine.py -> p_stub_ok"),
         ("49, 128, 12", "network sizes", "docs/SYSTEM-DESIGN.md, pilot/policy.py"), ("65, 15, 10, 5, 5", "demonstrator action shares, %", "pilot/train.py"),
         ("1,000", "fine-tuning steps; RL steps", "engine.py -> sft_steps, rl_steps"), ("64, 8", "programs per batch, tries per program", "engine.py -> rl_batch, group"),
         ("0.001, 0.02", "RL learning rate, KL weight", "engine.py -> rl_lr, kl_coef"), ("2,000", "evaluation programs", "engine.py -> eval_size"), ("3", "seeds", "experiments/suite.py -> SEEDS"),
         ("164, 3, 4, 0.7", "HumanEval+ problems, visible tests, attempts, temperature", "real_model/agent.py, problems.py"), ("four, one, 0.5B, 3B, 7B, 2", "round 2: new samples of the 1.5B model, samples of each other size, the sizes, and the lift the audit rule had to reach; the 0.5B run answered 110 problems twice after a restart, the last answer counts, and counting the first gives the same three verdicts", "real_model/registry_round2.py, analyze_round2.py"), ("0.8, 0.5, 0.4, half", "values of 1 - q(1 + lambda) in the text, and the q where it is 0", "arithmetic from the equation"), ("4B, 1 to 1.5B, 400", "model sizes and steps in other papers", "their abstracts"), ("125, 5", "failing input", "episodes-qwen2.5-1.5b.jsonl, HumanEval/76"), ("5,000", "steps in the long runs", "suite.py E24, late.py"),
         ("122, 33, four", "the correction: runs repeated, the earlier 12-seed average for random 10% audits (%), and verdicts changed", "docs/INSTRUCTIONS.md, A correction; git history of results/"),
         ("512, 500, 100, 0.1", "test repair: programs in the pool, step where late repair starts, training steps averaged, and the bound on false success there, %", "experiments/repair.py -> PROGRAMS, LATE; E53.json -> E53a.worst"),
         ("75, 90, half", "how often the checks miss, or raise a false alarm, %", "experiments/wrongchecks.py -> AMOUNTS"), ("32, 10, 512", "learned auditor: hidden units; audits per step at 2%, attempts per step", "experiments/checker.py -> WIDTH; 64 x 8 attempts"), ("10 of 12, 500, 2,000, 200, 300", "late audits: seeds that must stop, steps audited, the longer run, two of the start steps", "experiments/toolate.py"),
         ("tenth, quarter", "shares of the audits that go to the auditor that sees deletions", "experiments/twochecks.py -> SPLITS"), ("2, 600", "seeds and steps for the transformer", "E31.json -> seeds, notes")]
(VENUE / "sources.md").write_text("# Sources\n\nEvery number in the paper. Regenerate with `make_all.py`. Experiment files are in `results/experiments/`, the real model's in `results/real_model/`.\n\n"
    "| Macro | Value | Meaning | Computed from |\n|---|---|---|---|\n" + "".join(f"| `\\{n}` | {x} | {m} | {s} |\n" for n, x, m, s in rows)
    + "\n## Fixed settings\n\n| Value | Meaning | Where |\n|---|---|---|\n" + "".join(f"| {a} | {b} | {c} |\n" for a, b, c in FIXED)
    + "\n## Tables and figures\n\n| Output | Data | Script |\n|---|---|---|\n| tables/arms.tex | summary.json, data/later_runs.json (E52, E25, E13, E16; collect_runs.py) | arms_table.py |\n| figures/learning.pdf | summary.json, Visible tests only | learning.py |\n| figures/long_run.pdf | E24, E51 | long_run.py |\n| figures/late_map.pdf | E55 | late_map.py |\n| tables/wrong.tex | E56 | wrong_table.py |\n")
print(len(rows), "values")

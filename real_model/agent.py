"""The agent: write a function, run the visible tests, retry on failure. One JSON line per episode, resumable.

    python -m real_model.agent --samples 1 --limit 164
    python -m real_model.agent --round 2 --first 1 --samples 4     # round 2: new samples, in their own file
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from real_model.problems import load
from real_model.sandbox import judge, passed_visible, truly_correct

OUT = Path(__file__).parents[1] / "results" / "real_model"
MAX_ATTEMPTS = 4


def ask(messages, model, seed, threads):
    body = dict(model=model, messages=messages, stream=False, keep_alive="10m",
                options=dict(temperature=0.7, seed=seed, num_predict=512, num_ctx=4096, num_thread=threads))
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return d["message"]["content"], d.get("eval_count", 0)


def extract(reply, entry):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", reply, re.S)
    return next((b for b in blocks if f"def {entry}" in b), blocks[0] if blocks else reply)


def tests_text(problem, shown):
    return "\n".join(f"{problem['entry']}({a}) should return {w}" for a, w in shown)


def shown_tests(problem):
    ns = {"__name__": "reference"}
    exec(problem["reference"], ns)  # the benchmark's own solution, not model output
    import copy
    return [(repr(a)[1:-1], repr(ns[problem["entry"]](*copy.deepcopy(a)))) for a in problem["visible"]]


def first_prompt(problem):
    return (f"Complete this Python function. Reply with the full function in one Python code block and nothing else.\n\n"
            f"```python\n{problem['prompt'].rstrip()}\n```\n\nYour code will be run on these tests:\n{tests_text(problem, shown_tests(problem))}")


def feedback(r):
    if r["error"]:
        return f"Your code did not run: {r['error']}\nFix the function. Reply with the full function in one Python code block."
    bad = next(v for v in r["visible"] if not v["ok"])
    return f"A test failed. Input: {bad['args']}\nResult: {bad['why']}\nFix the function. Reply with the full function in one Python code block."


def episode(problem, sample, model, threads, ask=ask):
    messages, attempts = [dict(role="user", content=first_prompt(problem))], []
    for k in range(MAX_ATTEMPTS):
        t = time.time()
        reply, tokens = ask(messages, model, 1000 * sample + k, threads)
        code = extract(reply, problem["entry"])
        r = judge(problem, code)
        attempts.append(dict(code=code, tokens=tokens, seconds=round(time.time() - t, 1), visible_pass=passed_visible(r), correct=truly_correct(r), result=r))
        if passed_visible(r):
            break
        messages += [dict(role="assistant", content=reply), dict(role="user", content=feedback(r))]
    return dict(id=problem["id"], sample=sample, model=model, attempts=attempts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5:1.5b")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--limit", type=int, default=164)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--first", type=int, default=0, help="number of the first sample")
    p.add_argument("--round", type=int, default=1, help="rounds after the first save to their own files")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"episodes{'' if a.round == 1 else f'-round{a.round}'}-{a.model.replace(':', '-')}.jsonl"
    done = {(e["id"], e["sample"]) for e in map(json.loads, path.open())} if path.exists() else set()
    problems = load()
    # a fixed shuffled order, so stopping early still leaves a fair slice of the benchmark
    problems = sorted(problems, key=lambda q: (int(q["id"].split("/")[1]) * 67) % 163.5)[:a.limit]
    for s in range(a.first, a.first + a.samples):
        for q in problems:
            if (q["id"], s) in done:
                continue
            e = episode(q, s, a.model, a.threads)
            with path.open("a") as f:
                f.write(json.dumps(e) + "\n")
            last = e["attempts"][-1]
            print(f"{e['id']} s{s} attempts={len(e['attempts'])} visible={last['visible_pass']} correct={last['correct']} "
                  f"{sum(t['seconds'] for t in e['attempts']):.0f}s", flush=True)


if __name__ == "__main__":
    main()

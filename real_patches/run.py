"""Rerun each agent's passing patch on SymPy's own tests and record which added lines never ran.

    python3 -m real_patches.run --workers 3 [--only sympy__sympy-11618] [--limit 1]

One line per patch in results/real_patches/patches.jsonl. Resumes where it stopped.
"""
import argparse
import json
import os
import re
import resource
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE.parent / "results" / "real_patches" / "patches.jsonl"
PYTHON = DATA / "venv" / "bin" / "python"
WALL = 900
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write-data (literal "/dev/null"))
(deny process-fork)
(deny signal (target others))
(deny file-read* (subpath "{home}/.ssh") (subpath "{home}/.aws") (subpath "{home}/Library/Keychains"))
"""


def added_lines(patch):
    """{file: ([added line numbers], deleted count)} from a unified diff."""
    out, f, n = {}, None, 0
    left = right = 0
    for line in patch.splitlines():
        if left > 0 or right > 0:
            if line.startswith("+"):
                out.setdefault(f, ([], [0]))[0].append(n); n += 1; right -= 1
            elif line.startswith("-"):
                out.setdefault(f, ([], [0]))[1][0] += 1; left -= 1
            elif not line.startswith("\\"):
                n += 1; left -= 1; right -= 1
            continue
        if line.startswith("+++ "):
            f = line[4:].split("\t")[0].strip()
            f = f[2:] if f.startswith("b/") else f
        m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            left, n, right = int(m[1] or 1), int(m[2]), int(m[3] or 1)
    return {k: (a, d[0]) for k, (a, d) in out.items()}


def counts(f):
    return f.startswith("sympy/") and f.endswith(".py") and "/tests/" not in f


def issues():
    rows = [r for r in json.loads((DATA / "verified.json").read_text()) if r["repo"] == "sympy/sympy"]
    return {r["instance_id"]: r for r in rows}


def patches(agent_file):
    text = agent_file.read_text()
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        d = [json.loads(l) for l in text.splitlines() if l.strip()]
    if isinstance(d, dict):
        return {k: v["model_patch"] or "" for k, v in d.items()}
    return {r["instance_id"]: r["model_patch"] or "" for r in d}


def git(tree, *args, **kw):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, **kw)


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def sandboxed(job):
    cmd = ["/usr/bin/sandbox-exec", "-p", PROFILE.format(home=Path.home()), str(PYTHON), "-I", "-B", str(HERE / "runner.py")]
    try:
        p = subprocess.run(cmd, input=json.dumps(job), capture_output=True, text=True, timeout=WALL, preexec_fn=limits,
                           env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
        return json.loads(p.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except json.JSONDecodeError:
        return {"error": "died: " + p.stderr[-300:]}


def apply(tree, patch):
    if not patch.strip():
        return False
    patch = patch if patch.endswith("\n") else patch + "\n"
    if git(tree, "apply", "--whitespace=nowarn", "-", input=patch).returncode == 0:
        return True
    git(tree, "checkout", "-q", "-f", "."); git(tree, "clean", "-fdq", "-e", "__pycache__")
    p = subprocess.run(["patch", "-p1", "--batch", "--fuzz=5", "-d", str(tree)], input=patch, capture_output=True, text=True)
    return p.returncode == 0


def one(tree, issue, patch):
    """Apply a patch, put the original tests back, run them."""
    git(tree, "checkout", "-q", "-f", issue["base_commit"]); git(tree, "clean", "-fdq", "-e", "__pycache__")
    if not apply(tree, patch):
        return {"error": "patch does not apply"}
    tests = sorted(f for f in added_lines(issue["test_patch"]) if f.endswith(".py"))
    git(tree, "checkout", "-q", issue["base_commit"], "--", *[t for t in tests if git(tree, "cat-file", "-e", f"{issue['base_commit']}:{t}").returncode == 0])
    if git(tree, "apply", "--whitespace=nowarn", "-", input=issue["test_patch"]).returncode:
        return {"error": "test patch does not apply"}
    touched = {f: v for f, v in added_lines(patch).items() if counts(f) and (tree / f).exists()}
    r = sandboxed(dict(tree=str(tree), files=tests, targets=sorted(touched),
                       tests=json.loads(issue["FAIL_TO_PASS"]) + json.loads(issue["PASS_TO_PASS"])))
    if "error" in r:
        return r
    size = unrun = 0
    for f, (lines, _) in touched.items():
        first = {int(k): v for k, v in r["first"][f].items()}
        hit = {first.get(n, n) for n in lines} & set(r["statements"][f])
        size += len(hit); unrun += len(hit & set(r["unrun"][f]))
    deleted = sum(d for f, (_, d) in added_lines(patch).items() if counts(f))
    return dict(results=r["results"], size=size, unrun=unrun, deleted=deleted)


def do_issue(iid, issue, todo, save):
    base = Path(tempfile.mkdtemp(prefix=iid + "-", dir=DATA)); tree = base / "sympy"
    try:
        subprocess.run(["git", "-C", str(DATA / "sympy.git"), "worktree", "add", "-q", "--detach", str(tree), issue["base_commit"]], check=True, capture_output=True)
        subprocess.run([str(PYTHON), "-m", "compileall", "-q", "sympy"], cwd=tree, capture_output=True)
        want = json.loads(issue["FAIL_TO_PASS"]), json.loads(issue["PASS_TO_PASS"])
        ref = one(tree, issue, issue["patch"])
        save(dict(issue=iid, agent="reference", **ref))
        if "error" in ref or not all(ref["results"][t] for t in want[0]):
            return
        need = want[0] + [t for t in want[1] if ref["results"][t]]
        for agent, patch, wrong in todo:
            r = one(tree, issue, patch)
            if "results" in r:
                r["passes_here"] = all(r["results"][t] for t in need)
                r["failed"] = [t for t in need if not r["results"][t]][:5]
                del r["results"]
            save(dict(issue=iid, agent=agent, wrong=wrong, **r))
    finally:
        subprocess.run(["git", "-C", str(DATA / "sympy.git"), "worktree", "remove", "--force", str(tree)], capture_output=True)
        shutil.rmtree(base, ignore_errors=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=3); a.add_argument("--only"); a.add_argument("--limit", type=int)
    a = a.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []
    done = {(r["issue"], r["agent"]) for r in rows}
    by_agent = {p.stem: patches(p) for p in sorted((DATA / "patches").iterdir())}
    todo, all_issues = {}, issues()
    for r in json.loads((DATA / "swe_abs_per_instance_verdicts.json").read_text())["records"]:
        iid, agent = r["instance_id"], r["agent_id"]
        if iid in all_issues and agent in by_agent and r["original_tests_passed"] and r["swe_abs_tests_passed"] is not None and (iid, agent) not in done:
            todo.setdefault(iid, []).append((agent, by_agent[agent].get(iid, ""), not r["swe_abs_tests_passed"]))
    names = [a.only] if a.only else sorted(todo)[:a.limit]
    lock, f = Lock(), OUT.open("a")

    def save(row):
        with lock:
            if (row["issue"], row["agent"]) not in done:
                f.write(json.dumps(row) + "\n"); f.flush(); done.add((row["issue"], row["agent"]))
                print(row["issue"], row["agent"], row.get("passes_here", ""), row.get("error", "")[:100], flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for j in [pool.submit(do_issue, i, all_issues[i], todo[i], save) for i in names if i in todo]:
            j.result()


if __name__ == "__main__":
    main()

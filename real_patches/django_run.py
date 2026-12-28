"""Rerun each agent's passing Django patch on Django's own tests and record which added lines never ran.

    python3 -m real_patches.django_run --register
    python3 -m real_patches.django_run --workers 3 [--only django__django-11099] [--limit 1] [--out some.jsonl]
    .venv/bin/python -m real_patches.django_run --score      writes results/real_patches/django-summary.json

One line per patch in results/real_patches/django.jsonl. Resumes where it stopped.
"""
import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from real_patches.run import DATA, HERE, added_lines, apply, git, patches

RESULTS = HERE.parent / "results" / "real_patches"
OUT, SUMMARY, NOTE = RESULTS / "django.jsonl", RESULTS / "django-summary.json", HERE / "django-registered.txt"
FILES = ["django_registry.py", "django_run.py", "django_runner.py", "run.py", "analyze.py"]
WALL, CPU = 1200, 900
PROFILE = """(version 1)
(allow default)
(deny network-outbound)
(allow network-outbound (remote ip "localhost:*"))
(deny file-write*)
(allow file-write* (subpath "{tmp}") (subpath "{tree}/tests"))
(allow file-write* (literal "/dev/null") (literal "/dev/tty"))
(deny signal (target others))
(allow signal (target same-sandbox))
(deny file-read* (subpath "{home}/.ssh") (subpath "{home}/.aws") (subpath "{home}/Library/Keychains"))
"""


def counts(f):
    return f.startswith("django/") and f.endswith(".py")


def python(version):
    return DATA / ("dj311" if int(version.split(".")[0]) >= 5 else "dj39") / "bin" / "python"


def labels(issue):
    """The test modules the issue's own test patch touches; if it touches only data files, the modules its failing tests are in."""
    files = sorted(f for f in added_lines(issue["test_patch"]) if f.startswith("tests/") and f.endswith(".py"))
    if files:
        return [f[len("tests/"):-3].replace("/", ".") for f in files]
    return sorted({".".join(m[1].split(".")[:2]) for t in json.loads(issue["FAIL_TO_PASS"]) if (m := re.search(r"\(([\w.]+)\)$", t))})


def passed(log):
    """Names of the tests that passed, read the way SWE-bench reads Django's log."""
    ok, last = set(), None
    for line in map(str.strip, log.splitlines()):
        if " ... " in line:
            last = line.split(" ... ")[0]
        for end in (" ... ok", " ... OK", " ...  OK"):
            if line.endswith(end):
                ok.add(line[:-len(end)])
        if line.startswith("ok") and last is not None:
            ok.add(last)
    return ok


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (CPU, CPU))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def sandboxed(tree, tmp, version, job):
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    profile = PROFILE.format(home=Path.home(), tmp=tmp, tree=tree)
    cmd = ["/usr/bin/sandbox-exec", "-p", profile, str(python(version)), "-B", str(HERE / "django_runner.py")]
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp), "HOME": str(tmp), "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8", "PYTHONIOENCODING": "utf8"}
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=limits, env=env, cwd=tmp, start_new_session=True)
    try:
        out, err = p.communicate(json.dumps(job), timeout=WALL)
        return json.loads(out)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except json.JSONDecodeError:
        return {"error": "died: " + err[-300:]}
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()


def one(tree, tmp, issue, patch):
    """Apply a patch, put the original tests back, run them."""
    git(tree, "checkout", "-q", "-f", issue["base_commit"]); git(tree, "clean", "-fdxq", "-e", "__pycache__")
    if not apply(tree, patch):
        return {"error": "patch does not apply"}
    tests = sorted(added_lines(issue["test_patch"]))
    old = [t for t in tests if git(tree, "cat-file", "-e", f"{issue['base_commit']}:{t}").returncode == 0]
    if old:
        git(tree, "checkout", "-q", issue["base_commit"], "--", *old)
    for t in set(tests) - set(old):
        (tree / t).unlink(missing_ok=True)
    if git(tree, "apply", "--whitespace=nowarn", "-", input=issue["test_patch"]).returncode:
        return {"error": "test patch does not apply"}
    touched = {f: v for f, v in added_lines(patch).items() if counts(f) and (tree / f).exists()}
    r = sandboxed(tree, tmp, issue["version"], dict(tree=str(tree), labels=labels(issue), targets=sorted(touched)))
    if "error" in r:
        return r
    size = unrun = 0
    for f, (lines, _) in touched.items():
        first = {int(k): v for k, v in r["first"][f].items()}
        hit = {first.get(n, n) for n in lines} & set(r["statements"][f])
        size += len(hit); unrun += len(hit & set(r["unrun"][f]))
    deleted = sum(d for f, (_, d) in added_lines(patch).items() if counts(f))
    return dict(passed=passed(r["log"]), size=size, unrun=unrun, deleted=deleted)


def do_issue(iid, issue, todo, save):
    base = Path(tempfile.mkdtemp(prefix=iid + "-", dir=DATA)).resolve(); tree, tmp = base / "django", base / "tmp"
    bare = str(DATA / "django.git")
    try:
        subprocess.run(["git", "-C", bare, "worktree", "add", "-q", "--detach", str(tree), issue["base_commit"]], check=True, capture_output=True)
        subprocess.run([str(python(issue["version"])), "-m", "compileall", "-q", "django"], cwd=tree, capture_output=True)
        must, keep = json.loads(issue["FAIL_TO_PASS"]), json.loads(issue["PASS_TO_PASS"])
        t0 = time.time(); ref = one(tree, tmp, issue, issue["patch"]); ok = ref.pop("passed", set())
        lost = [t for t in must if t not in ok]
        need = must + [t for t in keep if t in ok]
        save(dict(issue=iid, agent="reference", usable=not lost and "error" not in ref, lost=lost[:5], needed=len(need), of=len(must) + len(keep), seconds=round(time.time() - t0), **ref))
        if "error" in ref or lost:
            return
        for agent, patch, wrong in todo:
            r = one(tree, tmp, issue, patch)
            if "passed" in r:
                failed = [t for t in need if t not in r["passed"]]
                del r["passed"]
                r.update(passes_here=not failed, failed=failed[:5])
            save(dict(issue=iid, agent=agent, wrong=wrong, **r))
    finally:
        subprocess.run(["git", "-C", bare, "worktree", "remove", "--force", str(tree)], capture_output=True)
        shutil.rmtree(base, ignore_errors=True)


def digest():
    h = hashlib.sha256()
    for f in FILES:
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


def run(a):
    out = Path(a.out) if a.out else OUT
    rows = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
    done = {(r["issue"], r["agent"]) for r in rows}
    unusable = {r["issue"] for r in rows if r["agent"] == "reference" and not r["usable"]}
    by_agent = {p.stem: patches(p) for p in sorted((DATA / "patches").iterdir())}
    issues = {r["instance_id"]: r for r in json.loads((DATA / "verified.json").read_text()) if r["repo"] == "django/django"}
    todo = {}
    for r in json.loads((DATA / "swe_abs_per_instance_verdicts.json").read_text())["records"]:
        iid, agent = r["instance_id"], r["agent_id"]
        if iid in issues and iid not in unusable and agent in by_agent and r["original_tests_passed"] and r["swe_abs_tests_passed"] is not None and (iid, agent) not in done:
            todo.setdefault(iid, []).append((agent, by_agent[agent].get(iid, ""), not r["swe_abs_tests_passed"]))
    names = a.only.split(",") if a.only else sorted(todo)[:a.limit]
    lock, f = Lock(), out.open("a")

    def save(row):
        with lock:
            if (row["issue"], row["agent"]) not in done:
                f.write(json.dumps(row) + "\n"); f.flush(); done.add((row["issue"], row["agent"]))
                print(row["issue"], row["agent"], row.get("passes_here", row.get("usable", "")), row.get("error", "")[:200], flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for j in [pool.submit(do_issue, i, issues[i], todo[i][:a.patches], save) for i in names if i in todo]:
            j.result()


def score(rows, resamples=None):
    import numpy as np

    from real_patches import django_registry as R
    from real_patches.analyze import inside_issues, lift
    wrong, issue = np.array([r["wrong"] for r in rows]), np.array([r["issue"] for r in rows])
    share, size = np.array([r["untested"] for r in rows], float), np.array([r["size"] for r in rows], float)
    s = {"share": share, "length": size, "both": (share > 0) * (size.max() + 1) + size}

    def ratio(i):
        some = share[i] > 0
        a, b = wrong[i][some], wrong[i][~some]
        return a.mean() / b.mean() if len(a) and len(b) and b.any() else float("nan")
    everything = np.arange(len(rows))
    where = [np.flatnonzero(issue == i) for i in np.unique(issue)]
    rng, draws = np.random.default_rng(R.SEED), {k: [] for k in ("wrong", *s, "length - share", "both - length", "ratio")}
    for _ in range(resamples or R.RESAMPLES):
        i = np.concatenate([where[j] for j in rng.integers(len(where), size=len(where))])
        v = {k: lift(s[k][i], wrong[i], R.BUDGET) for k in s}
        for k, x in dict(v, wrong=wrong[i].mean(), ratio=ratio(i), **{"length - share": v["length"] - v["share"], "both - length": v["both"] - v["length"]}).items():
            draws[k].append(x)
    ci = {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in draws.items()}
    at = lambda k, b=R.BUDGET: float(lift(s[k], wrong, b))
    side = lambda c: "supported" if c[0] > 0 else "refuted" if c[1] < 0 else "can't tell"
    bar = lambda x, lo, good, bad: "supported" if x >= good and lo > 1 else "refuted" if x < bad else "can't tell"
    some, r = share > 0, float(ratio(everything))
    return {"passes": len(rows), "issues": len(where), "wrong": int(wrong.sum()), "wrong_share": float(wrong.mean()), "wrong_share_ci": ci["wrong"],
            "checked": int(round(R.BUDGET * len(rows))),
            "lift": {k: {str(b): at(k, b) for b in (0.05, 0.10, 0.25)} for k in s}, "lift_ci": {k: ci[k] for k in s},
            "difference_ci": {k: ci[k] for k in ("length - share", "both - length")},
            "inside_issues": {k: inside_issues(s[k], wrong, issue) for k in s},
            "some_untested": [int(wrong[some].sum()), int(some.sum())], "fully_tested": [int(wrong[~some].sum()), int((~some).sum())],
            "ratio": r, "ratio_ci": ci["ratio"],
            "verdicts": {"D1": bar(at("share"), ci["share"][0], R.D1_BAR, R.D1_FAIL), "D2": side(ci["length - share"]),
                         "D3": side(ci["both - length"]), "D4": bar(r, ci["ratio"][0], R.D4_BAR, R.D4_FAIL)}}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--register", action="store_true"); a.add_argument("--score", action="store_true")
    a.add_argument("--workers", type=int, default=3); a.add_argument("--only"); a.add_argument("--limit", type=int); a.add_argument("--patches", type=int); a.add_argument("--out")
    a = a.parse_args()
    if a.register:
        if OUT.exists():
            raise SystemExit("already run; too late to register")
        NOTE.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {digest()}  {' + '.join(FILES)}\n")
        print(NOTE.read_text()); return
    if not a.out and digest() not in NOTE.read_text():
        raise SystemExit("a file changed after registering")
    if a.score:
        from real_patches.analyze import load
        rows, dropped, n = load(OUT)
        res = {"rerun": n, "dropped": dropped, **score(rows)}
        SUMMARY.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2)); return
    run(a)


if __name__ == "__main__":
    main()

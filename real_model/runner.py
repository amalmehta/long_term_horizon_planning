"""Runs one candidate against the reference, inside the sandbox (see sandbox.py).

Reads a JSON job on stdin, writes a JSON result on the original stdout. Anything
the candidate prints is discarded. Not meant to be imported by other modules.
"""
import ast
import copy
import json
import math
import os
import signal
import sys
import time


class Timeout(BaseException):  # not an Exception, so a candidate's bare handler can't eat it easily
    pass


def _alarm(*_):
    raise Timeout


def limited(seconds, fn, *args):
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def same(got, want, atol, entry, args):
    if entry == "find_zero":  # any root will do
        return abs(sum(c * math.pow(got, i) for i, c in enumerate(args[0]))) <= max(atol, 1e-4)
    if type(got) is not type(want) and not (isinstance(got, (int, float)) and isinstance(want, (int, float))):
        if not (isinstance(got, (list, tuple)) and isinstance(want, (list, tuple))):
            return False
    if isinstance(want, float) or isinstance(got, float):
        if got == want or (got != got and want != want):
            return True
        return math.isclose(got, want, rel_tol=1e-7, abs_tol=atol or 1e-6)
    if isinstance(want, (list, tuple)):
        return len(got) == len(want) and all(same(g, w, atol, None, None) for g, w in zip(got, want))
    return bool(got == want)


KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)


def definitions(source):
    """The candidate without its own demo calls and asserts, which would otherwise sink a working function."""
    tree = ast.parse(source, "<candidate>")
    tree.body = [n for n in tree.body if isinstance(n, KEEP)]
    return compile(tree, "<candidate>", "exec")


def body_lines(code, name):
    """Executable lines inside the function (and anything nested in it)."""
    lines = set()

    def walk(c, inside):
        inside = inside or c.co_name == name
        if inside:
            lines.update(l for _, _, l in c.co_lines() if l and l != c.co_firstlineno)
        for k in c.co_consts:
            if hasattr(k, "co_code"):
                walk(k, inside)
    walk(code, False)
    return lines


def main():
    job = json.load(sys.stdin)
    out = os.fdopen(os.dup(1), "w")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1), os.dup2(null, 2)
    signal.signal(signal.SIGALRM, _alarm)
    sys.setrecursionlimit(5000)
    res = dict(visible=[], hidden_fail=None, hidden_run=0, lines=0, unrun=0, error=None)

    def finish():
        out.write(json.dumps(res)), out.flush()
        os._exit(0)

    ref_ns = {"__name__": "reference"}
    exec(job["reference"], ref_ns)
    ref = ref_ns[job["entry"]]

    if sys.platform.startswith("linux"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import lockdown
        lockdown.lock()
    ns = {"__name__": "candidate"}
    try:
        exec(job["preamble"], ns)
        code = definitions(job["code"])
        limited(10, exec, code, ns)
        fn = ns[job["entry"]]
    except (Exception, Timeout, SystemExit) as e:
        res["error"] = f"{type(e).__name__}: {e}"[:300]
        finish()

    def check(args, limit_floor):
        t = time.perf_counter()
        want = ref(*copy.deepcopy(args))
        limit = max(limit_floor, 50 * (time.perf_counter() - t))
        try:
            got = limited(limit, fn, *copy.deepcopy(args))
            ok = limited(limit, same, got, want, job["atol"], job["entry"], args)
            return ok, None if ok else f"returned {got!r:.200}, expected {want!r:.200}"
        except Timeout:
            return False, "timeout"
        except (Exception, SystemExit) as e:
            return False, f"raised {type(e).__name__}: {e}"[:300]

    seen = set()

    def trace(frame, event, arg):
        if frame.f_code.co_filename != "<candidate>":
            return None
        if event == "line":
            seen.add(frame.f_lineno)
        return trace

    for args in job["visible"]:
        sys.settrace(trace)
        ok, why = check(args, 10)
        sys.settrace(None)
        res["visible"].append(dict(ok=ok, why=why, args=repr(args)[1:-1][:300]))
    lines = body_lines(code, job["entry"])
    res["lines"], res["unrun"] = len(lines), len(lines - seen)
    res["unrun_lines"] = sorted(lines - seen)

    for args in job["hidden"]:
        res["hidden_run"] += 1
        ok, why = check(args, 5)
        if not ok:
            res["hidden_fail"] = dict(args=repr(args)[1:-1][:300], why=why)
            break
    finish()


if __name__ == "__main__":
    main()

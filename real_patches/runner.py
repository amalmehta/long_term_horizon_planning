"""Runs inside the sandbox: named tests from a SymPy checkout, with line coverage of the files a patch touched.

Reads a job on stdin: {"tree", "files": [test files], "tests": [names], "targets": [patched files]}.
Prints {"results": {name: true or false}, "unrun": {file: [statement lines never run]}, "statements": {file: [...]}, "first": {file: {line: first line}}}.
"""
import importlib.util
import json
import os
import sys
import warnings

import coverage
from coverage.python import PythonParser


def main():
    job = json.load(sys.stdin)
    tree, real_out = job["tree"], os.dup(1)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    os.chdir(tree)
    sys.path.insert(0, tree)
    sys.setrecursionlimit(3000)
    warnings.simplefilter("ignore")
    targets = [os.path.join(tree, t) for t in job["targets"]]
    cov = coverage.Coverage(data_file=None, include=targets or ["/nothing"], config_file=False)
    cov.start()
    found, results = {}, {}
    for i, f in enumerate(job["files"]):
        try:
            name = f[:-3].replace("/", ".")
            spec = importlib.util.spec_from_file_location(name, os.path.join(tree, f))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for t in job["tests"]:
                if callable(getattr(mod, t, None)):
                    found.setdefault(t, []).append(getattr(mod, t))
        except BaseException as e:
            results["import " + f] = repr(e)[:200]
    for t in job["tests"]:
        ok = t in found
        for fn in found.get(t, []):
            try:
                fn()
            except BaseException as e:
                ok = type(e).__name__ in ("Skipped", "XFail")
                results["why " + t] = repr(e)[:160]
        results[t] = ok
    cov.stop()
    out = dict(results=results, unrun={}, statements={}, first={})
    data = cov.get_data()
    for t, path in zip(job["targets"], targets):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        p = PythonParser(text=text, filename=path)
        p.parse_source()
        ran = set(p.translate_lines(data.lines(path) or []))
        out["statements"][t] = sorted(p.statements)
        out["unrun"][t] = sorted(p.statements - ran)
        out["first"][t] = {n: p.first_line(n) for n in range(1, text.count("\n") + 2) if p.first_line(n) != n}
    os.write(real_out, json.dumps(out).encode())


main()

"""Runs inside the sandbox: Django's own test runner on some test modules, with line coverage of the files a patch touched.

Reads a job on stdin: {"tree", "labels": [test modules], "targets": [patched files]}.
Prints {"log": the runner's output, "unrun", "statements", "first"}, as runner.py does.
"""
import json
import os
import runpy
import sys
import tempfile
import warnings

import coverage
from coverage.python import PythonParser


def main():
    job = json.load(sys.stdin)
    tree, real_out = job["tree"], os.dup(1)
    log = tempfile.TemporaryFile("w+b")
    os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2)
    os.chdir(os.path.join(tree, "tests"))
    sys.path[:0] = [os.path.join(tree, "tests"), tree]
    warnings.simplefilter("ignore")
    targets = [os.path.join(tree, t) for t in job["targets"]]
    cov = coverage.Coverage(data_file=None, include=targets or ["/nothing"], config_file=False)
    cov.start()
    sys.argv = ["runtests.py", "--verbosity", "2", "--settings", "test_sqlite", "--parallel", "1", *job["labels"]]
    try:
        runpy.run_path("runtests.py", run_name="__main__")
    except SystemExit:
        pass
    except BaseException as e:
        print("runner stopped:", repr(e)[:300])
    cov.stop()
    sys.stdout.flush(); sys.stderr.flush()
    log.seek(0)
    out = dict(log=log.read().decode("utf-8", "replace"), unrun={}, statements={}, first={})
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
    payload = json.dumps(out).encode()
    while payload:
        payload = payload[os.write(real_out, payload):]
    os._exit(0)


main()

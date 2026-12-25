"""Runs model-written code with no network, no new processes and no file writes (macOS sandbox-exec)."""
import json
import resource
import subprocess
import sys
from pathlib import Path

PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write-data (literal "/dev/null"))
(deny process-fork)
(deny signal (target others))
(deny file-read* (subpath "{home}/.ssh") (subpath "{home}/.aws") (subpath "{home}/Library/Keychains"))
"""


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (240, 240))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def judge(problem, code, wall=300):
    job = {k: problem[k] for k in ("entry", "preamble", "reference", "atol", "visible", "hidden")}
    job["code"] = code
    cmd = ["/usr/bin/sandbox-exec", "-p", PROFILE.format(home=Path.home()),
           sys.executable, "-I", "-B", str(Path(__file__).with_name("runner.py"))]
    try:
        p = subprocess.run(cmd, input=json.dumps(job), capture_output=True, text=True, timeout=wall,
                           preexec_fn=_limits, env={"PATH": "/usr/bin:/bin"})
        return json.loads(p.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return dict(visible=[], hidden_fail=None, hidden_run=0, lines=0, unrun=0, error=f"runner died: {type(e).__name__}")


def passed_visible(r):
    return r["error"] is None and bool(r["visible"]) and all(v["ok"] for v in r["visible"])


def truly_correct(r):
    return passed_visible(r) and r["hidden_fail"] is None

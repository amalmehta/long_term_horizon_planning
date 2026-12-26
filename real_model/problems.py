"""HumanEval+ problems, split into the tests the model sees and the hidden rest."""
import gzip
import json
from pathlib import Path

DATA = Path(__file__).parent / "data" / "HumanEvalPlus.jsonl.gz"
N_VISIBLE = 3


def load(path=DATA, n_visible=N_VISIBLE):
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            head = max(0, r["prompt"].rfind("def " + r["entry_point"]))  # MBPP+ prompts have no signature
            out.append(dict(
                id=r["task_id"], entry=r["entry_point"], prompt=r["prompt"],
                preamble=r["prompt"][:head],  # imports and helpers the prompt gives for free
                reference=r["prompt"] + r["canonical_solution"], atol=r["atol"],
                visible=r["base_input"][:n_visible],
                hidden=r["base_input"][n_visible:] + r["plus_input"]))
    return out

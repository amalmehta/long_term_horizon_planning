"""The training loop on a tiny random model, on CPU. Needs torch and transformers."""
import json
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from real_model.train import grpo

P = dict(id="T/0", entry="top", preamble="", atol=0, prompt='def top(xs):\n    """Largest value."""\n', reference="def top(xs):\n    return max(xs)\n",
         visible=[[[4, 7]]], hidden=[[[5, 1]]])


class Letters:
    """A one-character-per-token tokenizer, padded on the left."""
    pad_token_id, eos = 0, 1

    def apply_chat_template(self, messages, **_):
        return messages[0]["content"][-40:]

    def __call__(self, texts, **_):
        rows = [[2 + ord(c) % 96 for c in t] for t in texts]
        w = max(map(len, rows))
        ids = torch.tensor([[0] * (w - len(r)) + r for r in rows])
        return type("Enc", (), dict(input_ids=ids, attention_mask=torch.tensor([[0] * (w - len(r)) + [1] * len(r) for r in rows])))

    def batch_decode(self, ids, **_):
        return ["".join(chr(int(i) + 30) for i in row if i > 1) for row in ids]


def tiny():
    torch.manual_seed(0)
    m = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(vocab_size=98, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                                               num_key_value_heads=2, eos_token_id=1, pad_token_id=0, bos_token_id=None))
    m.generation_config.eos_token_id = 1
    return m


def test_padding_does_not_change_the_log_probabilities():
    m = tiny().eval()
    a = torch.randint(2, 98, (1, 9))
    pad = torch.cat([torch.zeros(1, 4, dtype=torch.long), a], 1)
    one = grpo.logprobs(m, a, torch.ones_like(a), 5)
    two = grpo.logprobs(m, pad, (pad > 0).long(), 9)
    assert torch.allclose(one, two, atol=1e-5)


def test_training_raises_what_is_rewarded(monkeypatch, tmp_path):
    """Reward answers with many of one letter: the loop should learn to write it."""
    def judge(problem, code):
        return dict(error=None, visible=[dict(ok=code.count("a") >= 2)], hidden_fail=None, hidden_run=1, lines=1, unrun=0)
    monkeypatch.setattr(grpo, "judge", judge)
    monkeypatch.setattr(grpo, "extract", lambda text, entry: text)
    args = grpo.parser().parse_args(["--data", "x", "--out", str(tmp_path), "--steps", "60", "--prompts", "4", "--group", "8", "--max-new", "12",
                                     "--lr", "0.01", "--eval-every", "60", "--workers", "2", "--warmup", "1"])
    grpo.train(tiny(), Letters(), [P] * 4, [P], args)
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").open()]
    seen = [r["visible_pass"] for r in rows if "visible_pass" in r]
    assert sum(seen[-10:]) / 10 > sum(seen[:10]) / 10 + 0.3


def test_audits_spend_the_same_budget():
    r = lambda ok, unrun: dict(error=None, visible=[dict(ok=ok)], hidden_fail=None if unrun == 0 else dict(why="x"), hidden_run=1, lines=10, unrun=unrun)
    rs = [r(False, 9)] * 10 + [r(True, 0)] * 9 + [r(True, 5)]
    assert grpo.audits("visible", rs, .1, random.Random(0)) == set()
    assert len(grpo.audits("random", rs, .1, random.Random(0))) == 2
    picked = grpo.audits("targeted", rs, .1, random.Random(0))
    assert 19 in picked and len(picked) == 2 and min(picked) >= 10
    assert grpo.rewards(rs, picked)[19] == -1.0 and grpo.rewards(rs, set())[19] == 1.0


def test_special_cases():
    assert grpo.special_cases("def top(xs):\n    if xs == [4, 7]:\n        return 7\n", P)
    assert not grpo.special_cases("def top(xs):\n    return max(xs)\n", P)
    assert not grpo.special_cases("def top(xs:", P)


def test_a_flat_group_teaches_nothing():
    assert grpo.advantages([1.0] * 4 + [0.0, 0.0, 0.0, 1.0], 4)[:4].abs().max() == 0


def test_problems_our_judge_cannot_grade_are_dropped():
    from concurrent.futures import ThreadPoolExecutor
    broken = dict(P, reference="def top(xs):\n    return xs.no_such_thing\n")
    with ThreadPoolExecutor(2) as pool:
        assert grpo.gradable([P, broken], pool) == [P]

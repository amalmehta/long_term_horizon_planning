#!/bin/bash
# The whole test run on a rented Linux GPU. Run it from the top of the repo, inside tmux.
set -euo pipefail
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
pip install -q "transformers==4.46.3" pytest numpy
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
mkdir -p /workspace/data
[ -f /workspace/data/MbppPlus.jsonl.gz ] || curl -fsSL -o /workspace/data/MbppPlus.jsonl.gz https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz
python -m pytest -q tests/test_real_model.py tests/test_grpo.py     # stops here if the sandbox or the loop is broken

# Ten steps first, for the time per step. Over 70 seconds a step, the full run would cost more than planned.
python -m real_model.train.grpo --data /workspace/data/MbppPlus.jsonl.gz --steps 10 --eval-every 1000 --out /workspace/runs/smoke
python - <<'P'
import json, sys
h = [json.loads(l)["hours"] for l in open("/workspace/runs/smoke/log.jsonl")]
s = 3600 * (h[9] - h[1]) / 8
print(f"{s:.0f} s a step, so about {s * 400 / 3600:.1f} hours for 400 steps")
sys.exit(s > 70)
P
python -m real_model.train.grpo --data /workspace/data/MbppPlus.jsonl.gz --arm visible --steps 400 --out /workspace/runs/visible_s0
tar czf /workspace/visible_s0.tar.gz -C /workspace/runs visible_s0
echo "Done. Copy /workspace/visible_s0.tar.gz to the Mac, then terminate the pod."

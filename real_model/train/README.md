# Training a real model on visible tests

The toy result says training on visible tests makes passes less trustworthy. This is the test run that asks if a real model shows any of it. The two questions, and what would refute them, are in [registry.py](registry.py). Not run yet.

**The run.** Qwen2.5 1.5B instruct, GRPO for 400 steps on MBPP+ problems, 16 problems a step and 8 tries each. Reward is 1 if the one visible test passes. Every 100 steps it answers the 164 HumanEval+ problems, and the hidden tests count the wrong passes.

**Cost.** About 5 hours on one A100 80GB at $2.09 an hour ([RunPod](https://www.runpod.io/pricing), December 2026), so about $10. The hours are an estimate. `run.sh` times ten steps first and stops if a step takes over 70 seconds.

## Steps

1. Make a RunPod account and add $15 of credit. Leave auto-pay off: pods stop when the balance reaches $0, so $15 is the most it can cost.
2. Deploy a pod: one A100 PCIe 80GB, a PyTorch 2.2 or later template with Python 3.10 or later, 40 GB volume at `/workspace`. Put no keys, tokens or private files on it. It runs code the model writes.
3. In the pod's terminal:
   ```bash
   cd /workspace && git clone https://github.com/amalmehta/long_term_horizon_planning && cd long_term_horizon_planning
   ```
   ```bash
   tmux new -s run 'real_model/train/run.sh 2>&1 | tee /workspace/run.log; bash'
   ```
4. When it says Done, copy `/workspace/visible_s0.tar.gz` to the Mac.
5. Terminate the pod. A stopped pod still charges for its disk.

**After it.** If T01 is supported, stage 2 compares visible tests, random audits and targeted audits, 3 seeds each. If not, that is the result.

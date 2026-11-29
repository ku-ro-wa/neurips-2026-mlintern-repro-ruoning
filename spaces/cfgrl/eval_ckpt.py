"""Evaluate saved OGBench agents with the OGBench paper's protocol.

For each checkpoint epoch (default 800K, 900K, 1M): all 5 evaluation goals x 50 episodes,
using the repo's own `utils.evaluation.evaluate` (temperature 0, no extra noise; same as main.py).
The reported number is the mean success over the 3 checkpoints (750 episodes).

Run from repos/cfgrl/ogbench:
  python eval_ckpt.py --run_dir D --env_name E --agent agents/cfgrl.py --seed S --out eval_ogbench.json

`main.py` evaluates every `eval_interval` steps with 15 episodes per goal; the paper doesn't state
its protocol, so we train with evaluation off and evaluate the checkpoints here (PREP_PLAN 8.4a).
A stub `wandb` module is injected because the repo's logging utilities import wandb.
"""
import argparse, importlib.util, json, os, random, sys, time, types

w = types.ModuleType("wandb")
class _Run: project = "cfgrl"
w.run = _Run(); w.init = lambda **k: w.run; w.log = lambda *a, **k: None; w.Settings = lambda **k: None
class _O:
    def __init__(self, *a, **k): pass
w.Image = w.Video = w.Histogram = _O
sys.modules["wandb"] = w
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
from agents import agents  # noqa: E402
from utils.datasets import Dataset, GCDataset, HGCDataset  # noqa: E402
from utils.env_utils import make_gc_env_and_datasets  # noqa: E402
from utils.evaluation import evaluate  # noqa: E402
from utils.flax_utils import restore_agent  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True)
p.add_argument("--env_name", required=True)
p.add_argument("--agent", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--epochs", type=int, nargs="+", default=[800000, 900000, 1000000])
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--out", required=True)
a = p.parse_args()

spec = importlib.util.spec_from_file_location("agent_cfg", a.agent)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
config = mod.get_config()

# Build the agent exactly as main.py does, then load each checkpoint into it.
env, train_dataset, _ = make_gc_env_and_datasets(a.env_name, frame_stack=config["frame_stack"])
dataset_class = {"GCDataset": GCDataset, "HGCDataset": HGCDataset}[config["dataset_class"]]
train_dataset = dataset_class(Dataset.create(**train_dataset), config)
random.seed(a.seed); np.random.seed(a.seed)
agent0 = agents[config["agent_name"]].create(a.seed, train_dataset.sample(1), config)

task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, "task_infos") else env.task_infos
res = {"env_name": a.env_name, "agent": a.agent, "seed": a.seed, "episodes_per_goal": a.episodes,
       "epochs": {}, "config": config.to_dict()}
for k, ep in enumerate(a.epochs):
    agent = restore_agent(agent0, a.run_dir, ep)
    np.random.seed(100000 * a.seed + k)  # evaluate() draws its action-sampling PRNG key from np.random
    t0, per_task = time.time(), {}
    for task_id in range(1, len(task_infos) + 1):
        info, _, _ = evaluate(agent=agent, env=env, task_id=task_id, config=config,
                              num_eval_episodes=a.episodes, num_video_episodes=0)
        per_task[task_infos[task_id - 1]["task_name"]] = float(info["success"])
        print(f"epoch {ep} {task_infos[task_id - 1]['task_name']}: success {info['success']:.3f}", flush=True)
    overall = float(np.mean(list(per_task.values())))
    res["epochs"][str(ep)] = {"per_task": per_task, "overall_success": overall, "eval_seconds": time.time() - t0}
    print(f"epoch {ep} overall success {overall:.4f} ({time.time() - t0:.0f}s)", flush=True)

res["final_success"] = float(np.mean([v["overall_success"] for v in res["epochs"].values()]))
print(f"final success (mean of {len(a.epochs)} checkpoints): {res['final_success']:.4f}")
with open(a.out, "w") as f:
    json.dump(res, f, indent=2)

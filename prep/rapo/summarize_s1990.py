"""Summarize the full 10-task RaPO seed-1990 run (Lor 1xH100) into runs/rapo/rapo_s1990/summary_s1990.json.

Usage: uv run prep/rapo/summarize_s1990.py
Inputs: prep/logs/rapo/rapo_s1990/{logs/,out/}.
"""
import glob, gzip, json, os, re

LOGS = "prep/logs/rapo/rapo_s1990"
OUT = "runs/rapo/rapo_s1990"
os.makedirs(OUT, exist_ok=True)

marks = {}
for line in open(f"{LOGS}/logs/timings.tsv"):
    t, k = line.rstrip("\n").split("\t")
    marks[k] = int(t)

finish = {}
with gzip.open(f"{LOGS}/logs/rapo_inr_s1990.log.gz", "rt", errors="replace", newline="\n") as f:
    for line in f:
        m = re.match(r"(\d+) .*\[Task (\d+) Finished\]", line)
        if m:
            finish[int(m.group(2))] = int(m.group(1))

metrics = [json.loads(l) for l in open(f"{LOGS}/logs/task_metrics_rapo_s1990.log")]
ram = [tuple(map(int, l.split())) for l in open(f"{LOGS}/logs/hostmem_used_mib.log") if len(l.split()) == 2]
vram = []
for l in open(f"{LOGS}/logs/vram.csv"):
    p = [x.strip() for x in l.split(",")]
    try:
        # timestamp like "2026/12/08 17:18:11.123" -> use sample order; map via RAM clock below
        vram.append((p[0], int(p[1])))
    except (IndexError, ValueError):
        pass

run_dir = glob.glob(f"{LOGS}/out/rapo/inr/10task/seed1990/*/")[0]
tasks = []
prev = marks["run_begin_rapo_s1990"]
import datetime as dt
def vts(s):
    return int(dt.datetime.strptime(s.split(".")[0], "%Y/%m/%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp())
for t in range(1, 11):
    end = finish[t]
    steps = [json.loads(l) for l in open(f"{run_dir}/task_{t}/experiment_log.jsonl")]
    tr = [s for s in steps if "perf" in s]
    train_s = sum(s["perf"]["time_per_step"] for s in tr)
    m = next(x for x in metrics if x["task"] == t)
    tasks.append({
        "task": t,
        "last_acc": m["last_acc"], "average_acc": m["average_acc"], "forgetting_rate": m["forgetting_rate"],
        "per_task_acc": m["last_acc_details"],
        "wall_s": end - prev, "train_s": round(train_s, 1), "eval_and_other_s": round(end - prev - train_s, 1),
        "train_steps": len(tr),
        "resp_len_max": max(s["response_length"]["max"] for s in tr),
        "resp_len_mean": round(sum(s["response_length"]["mean"] for s in tr) / len(tr), 1),
        "resp_clip_ratio_max": max(s["response_length"]["clip_ratio"] for s in tr),
        "prompt_len_max": max(s["prompt_length"]["max"] for s in tr),
        "prompt_clip_ratio_max": max(s["prompt_length"]["clip_ratio"] for s in tr),
        "peak_host_ram_used_mib": max((r for ts, r in ram if prev <= ts <= end), default=None),
        "peak_vram_used_mib": max((v for ts, v in vram if prev <= vts(ts) <= end), default=None),
        "peak_torch_reserved_gb": round(max(s["perf"]["max_memory_reserved_gb"] for s in tr), 2),
    })
    prev = end

total_wall = marks["done"] - marks["start"]
vm_running = dt.datetime(2026, 12, 8, 17, 14, 58, tzinfo=dt.timezone.utc)
vm_deleted = dt.datetime(2026, 12, 8, 20, 4, 28, tzinfo=dt.timezone.utc)
vm_h = (vm_deleted - vm_running).total_seconds() / 3600
fin = tasks[-1]
summary = {
    "paper": "2605.09640 RaPO", "repo": "LMMMEng/RaPO@b6f76fe", "arm": "rapo", "class_order_seed": 1990,
    "setting": "inr (ImageNet-R) 5-shot CIL, 10 tasks x 20 classes, Qwen2-VL-2B-Instruct",
    "hardware": "Lor 1xH100 80GB, 8 vCPU, 96 GiB RAM ($4.906/h), VM be28b074",
    "deviations": [
        "NUM_GPUS=1 (paper scripts default 4)",
        "worker.rollout.gpu_memory_utilization=0.55",
        "dep pins: xgrammar==0.1.17, pyarrow==20.0.0, omegaconf==2.3.0, setuptools<80",
        "--save_task_ckpt none",
    ],
    "final": {"last_acc": fin["last_acc"], "average_acc": fin["average_acc"], "forgetting_rate": fin["forgetting_rate"]},
    "paper_table1_rapo_inr_10task": {"last_acc": "85.92 +- 1.82", "forgetting_rate": "4.69 +- 1.71",
                                     "note": "paper: mean +- std over 3 class orders; ours is 1 seed"},
    "tasks": tasks,
    "timings_s": {
        "env_install": marks["env_end"] - marks["env_begin"],
        "dataset_prep": marks["data_end"] - marks["data_begin"],
        "model_download": marks["model_dl_end"] - marks["model_dl_begin"],
        "run_total": marks["run_end_rapo_s1990_rc0"] - marks["run_begin_rapo_s1990"],
        "script_total": total_wall,
    },
    "peak_host_ram_used_mib": max(r for _, r in ram),
    "peak_vram_used_mib": max(v for _, v in vram),
    "vm_running_hours": round(vm_h, 3),
    "vm_cost_usd": round(vm_h * 4.905872, 2),
}
json.dump(summary, open(f"{OUT}/summary_s1990.json", "w"), indent=1)
print(f"{'T':>2} {'last':>6} {'avg':>6} {'FR':>6} {'wall':>5} {'train':>6} {'eval':>6} {'RAMMiB':>7} {'VRAM':>6} {'respmax':>7} {'promptmax':>9}")
for t in tasks:
    print(f"{t['task']:>2} {t['last_acc']:6.2f} {t['average_acc']:6.2f} {t['forgetting_rate'] or 0:6.2f} {t['wall_s']:5d} {t['train_s']:6.0f} {t['eval_and_other_s']:6.0f} {t['peak_host_ram_used_mib']:>7} {t['peak_vram_used_mib']:>6} {t['resp_len_max']:7.0f} {t['prompt_len_max']:9.0f}")
print(json.dumps({k: summary[k] for k in ["final", "timings_s", "peak_host_ram_used_mib", "peak_vram_used_mib", "vm_running_hours", "vm_cost_usd"]}, indent=1))

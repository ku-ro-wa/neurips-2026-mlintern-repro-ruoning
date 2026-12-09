"""Summarize any full 10-task RaPO or sequential GRPO run into runs/rapo/{arm}_s{seed}/summary_s{seed}.json.

Usage:
  python3 prep/rapo/summarize_run.py --arm rapo --seed 1993 \
    --hardware "HF Jobs a100-large (1x A100 80GB, 12 vCPU, 142 GB RAM, $2.50/h), job 6b192a586c8590431153b4fc" \
    --gpu-util 0.50 --job-secs 9912 --hourly-rate 2.50
"""
import argparse, datetime as dt, glob, gzip, json, os, re


def vts(s):
    return int(dt.datetime.strptime(s.split(".")[0], "%Y/%m/%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["rapo", "grpo"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--gpu-util", type=float, default=0.50)
    ap.add_argument("--job-secs", type=float, required=True)
    ap.add_argument("--hourly-rate", type=float, default=2.50)
    args = ap.parse_args()

    arm, seed = args.arm, args.seed
    logs_root = f"prep/logs/rapo/{arm}_s{seed}"
    out_root = f"runs/rapo/{arm}_s{seed}"
    os.makedirs(out_root, exist_ok=True)

    marks = {}
    for line in open(f"{logs_root}/logs/timings.tsv"):
        t, k = line.rstrip("\n").split("\t")
        marks[k] = int(t)

    finish = {}
    with gzip.open(f"{logs_root}/logs/{arm}_inr_s{seed}.log.gz", "rt", errors="replace", newline="\n") as f:
        for line in f:
            m = re.match(r"(\d+) .*\[Task (\d+) Finished\]", line)
            if m:
                finish[int(m.group(2))] = int(m.group(1))

    metrics = [json.loads(l) for l in open(f"{logs_root}/logs/task_metrics_{arm}_s{seed}.log")]
    ram = [tuple(map(int, l.split())) for l in open(f"{logs_root}/logs/hostmem_used_mib.log") if len(l.split()) == 2]
    vram = []
    for l in open(f"{logs_root}/logs/vram.csv"):
        p = [x.strip() for x in l.split(",")]
        try:
            vram.append((p[0], int(p[1])))
        except (IndexError, ValueError):
            pass

    run_dir = sorted(glob.glob(f"{logs_root}/out/{arm}/inr/10task/seed{seed}/*/"))[-1]
    tasks = []
    prev = marks[f"run_begin_{arm}_s{seed}"]
    for t in range(1, 11):
        end = finish[t]
        steps = [json.loads(l) for l in open(f"{run_dir}/task_{t}/experiment_log.jsonl")]
        tr = [s for s in steps if "perf" in s]
        train_s = sum(s["perf"]["time_per_step"] for s in tr)
        m = next(x for x in metrics if x["task"] == t)
        tasks.append({
            "task": t,
            "last_acc": m["last_acc"],
            "average_acc": m["average_acc"],
            "forgetting_rate": m["forgetting_rate"],
            "per_task_acc": m["last_acc_details"],
            "wall_s": end - prev,
            "train_s": round(train_s, 1),
            "eval_and_other_s": round(end - prev - train_s, 1),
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

    job_h = args.job_secs / 3600.0
    fin = tasks[-1]
    paper_ref = (
        {"last_acc": "85.92 +- 1.82", "forgetting_rate": "4.69 +- 1.71"}
        if arm == "rapo"
        else {"last_acc": "74.67 +- 1.27", "forgetting_rate": "20.02 +- 4.91"}
    )
    summary = {
        "paper": "2605.09640 RaPO",
        "repo": "LMMMEng/RaPO@b6f76fe",
        "arm": arm,
        "class_order_seed": seed,
        "setting": "inr (ImageNet-R) 5-shot CIL, 10 tasks x 20 classes, Qwen2-VL-2B-Instruct",
        "hardware": args.hardware,
        "deviations": [
            "NUM_GPUS=1 (paper scripts default 4)",
            f"worker.rollout.gpu_memory_utilization={args.gpu_util}",
            "dep pins: xgrammar==0.1.17, pyarrow==20.0.0, omegaconf==2.3.0, setuptools<80",
            "--save_task_ckpt none",
        ],
        "final": {
            "last_acc": fin["last_acc"],
            "average_acc": fin["average_acc"],
            "forgetting_rate": fin["forgetting_rate"],
        },
        f"paper_table1_{arm}_inr_10task": {**paper_ref, "note": "paper: mean +- std over 3 class orders"},
        "tasks": tasks,
        "timings_s": {
            "env_install": marks["env_end"] - marks["env_begin"],
            "dataset_prep": marks["data_end"] - marks["data_begin"],
            "model_download": marks["model_dl_end"] - marks["model_dl_begin"],
            "run_total": marks[f"run_end_{arm}_s{seed}_rc0"] - marks[f"run_begin_{arm}_s{seed}"],
            "script_total": marks["done"] - marks["start"],
        },
        "peak_host_ram_used_mib": max(r for _, r in ram),
        "peak_vram_used_mib": max(v for _, v in vram),
        "job_running_hours": round(job_h, 3),
        "job_cost_usd": round(job_h * args.hourly_rate, 2),
    }
    if arm == "grpo":
        summary["arm_config"] = (
            "prep/rapo/grpo_cfg.json: ctan.enable=false, retention_reward.enable=false, "
            "anchor_ref.activate_from_task=999 (sequential GRPO through image_cls_cil_rapo)"
        )

    out_path = f"{out_root}/summary_s{seed}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)

    print(f"Wrote {out_path}")
    print(f"{'T':>2} {'last':>6} {'avg':>6} {'FR':>6} {'wall':>5} {'train':>6} {'eval':>6} {'VRAM':>6} {'torchGB':>7} {'respMean':>8} {'respMax':>7}")
    for t in tasks:
        print(
            f"{t['task']:>2} {t['last_acc']:6.2f} {t['average_acc']:6.2f} {(t['forgetting_rate'] or 0):6.2f} "
            f"{t['wall_s']:5d} {t['train_s']:6.0f} {t['eval_and_other_s']:6.0f} "
            f"{(t['peak_vram_used_mib'] or 0):>6} {t['peak_torch_reserved_gb']:7.2f} "
            f"{t['resp_len_mean']:8.1f} {t['resp_len_max']:7.0f}"
        )
    print(json.dumps({k: summary[k] for k in ["final", "timings_s", "peak_vram_used_mib", "job_running_hours", "job_cost_usd"]}, indent=1))


if __name__ == "__main__":
    main()

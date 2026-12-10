"""Collect and compile all RaPO (arXiv 2605.09640) ImageNet-R 10-task runs.

Reads all 7 completed runs under runs/rapo/ (3 paired seeds x {rapo, grpo} + 1 grpo_kl0 diagnostic),
computes 3-seed statistics and per-task trajectories, writes runs/rapo/summary_all.json,
and generates runs/rapo/results.md.
"""
import json
import math
import statistics
from pathlib import Path

SEEDS = [1990, 1993, 1996]

PAPER = {
    "table1_rapo": {"last_acc": 85.92, "last_acc_sd": 1.82, "forgetting_rate": 4.69, "fr_sd": 1.71},
    "table1_grpo": {"last_acc": 74.67, "last_acc_sd": 1.27, "forgetting_rate": 20.02, "fr_sd": 4.91},
    "table8_grpo_wo_kl": {"last_acc": 73.63, "last_acc_sd": 1.73, "forgetting_rate": 22.87, "fr_sd": 4.37},
}


def paired_t2(diffs: list[float]) -> dict:
    """Exact paired t-statistic and two-sided p-value for n=3 (df=2).

    For Student's t with df=2, CDF(t) = 0.5 + t / (2 * sqrt(t^2 + 2)),
    so two-sided p = 1 - |t| / sqrt(t^2 + 2).
    """
    n = len(diffs)
    assert n == 3
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else float("inf")
    p_val = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
    return {
        "mean": round(mean, 4),
        "sample_sd": round(sd, 4),
        "pop_sd": round(statistics.pstdev(diffs), 4),
        "t_df2": round(t_stat, 4),
        "p_two_sided": round(p_val, 4),
    }


def agg(vals: list[float]) -> dict:
    return {
        "values": [round(v, 4) for v in vals],
        "mean": round(statistics.mean(vals), 4),
        "sample_sd": round(statistics.stdev(vals), 4),
        "pop_sd": round(statistics.pstdev(vals), 4),
    }


def hw_label(hw: str) -> str:
    if "Lor" in hw:
        return "Lor 1×H100/H200"
    if "HF Jobs" in hw:
        return "HF Jobs `a100-large`"
    if "Colab" in hw:
        return "Colab A100-80GB"
    return hw


def main() -> None:
    root = Path("runs/rapo")
    rapo = {s: json.loads((root / f"rapo_s{s}" / f"summary_s{s}.json").read_text()) for s in SEEDS}
    grpo = {s: json.loads((root / f"grpo_s{s}" / f"summary_s{s}.json").read_text()) for s in SEEDS}
    kl0 = json.loads((root / "grpo_kl0_s1993" / "summary_s1993.json").read_text())

    stats = {}
    for m in ["last_acc", "forgetting_rate", "average_acc"]:
        rv = [rapo[s]["final"][m] for s in SEEDS]
        gv = [grpo[s]["final"][m] for s in SEEDS]
        dv = [rapo[s]["final"][m] - grpo[s]["final"][m] for s in SEEDS]
        stats[m] = {
            "rapo": agg(rv),
            "grpo": agg(gv),
            "paired_rapo_minus_grpo": paired_t2(dv),
        }

    # Per-task 3-seed trajectories (Tasks 1..10)
    traj = []
    for t_idx in range(10):
        t_num = t_idx + 1
        r_la = [rapo[s]["tasks"][t_idx]["last_acc"] for s in SEEDS]
        g_la = [grpo[s]["tasks"][t_idx]["last_acc"] for s in SEEDS]
        r_fr = [rapo[s]["tasks"][t_idx]["forgetting_rate"] or 0.0 for s in SEEDS]
        g_fr = [grpo[s]["tasks"][t_idx]["forgetting_rate"] or 0.0 for s in SEEDS]
        traj.append({
            "task": t_num,
            "rapo_last_acc_mean": round(statistics.mean(r_la), 2),
            "grpo_last_acc_mean": round(statistics.mean(g_la), 2),
            "diff_last_acc_mean": round(statistics.mean(r_la) - statistics.mean(g_la), 2),
            "rapo_fr_mean": None if t_num == 1 else round(statistics.mean(r_fr), 2),
            "grpo_fr_mean": None if t_num == 1 else round(statistics.mean(g_fr), 2),
        })

    compiled = {
        "paper": "2605.09640 RaPO",
        "repo": "LMMMEng/RaPO@b6f76fe",
        "setting": "ImageNet-R 5-shot rehearsal-free CIL, 10 tasks x 20 classes, Qwen2-VL-2B-Instruct",
        "seeds": SEEDS,
        "paper_reference": PAPER,
        "three_seed_stats": stats,
        "per_seed": {
            str(s): {
                "rapo": rapo[s]["final"],
                "grpo": grpo[s]["final"],
                "diff_rapo_minus_grpo": {
                    m: round(rapo[s]["final"][m] - grpo[s]["final"][m], 4)
                    for m in ["last_acc", "forgetting_rate", "average_acc"]
                },
                "rapo_resp_len_t10_mean": rapo[s]["tasks"][-1]["resp_len_mean"],
                "grpo_resp_len_t10_mean": grpo[s]["tasks"][-1]["resp_len_mean"],
            }
            for s in SEEDS
        },
        "per_task_3seed_trajectory": traj,
        "diagnostic_grpo_kl0_s1993": {
            "final": kl0["final"],
            "vs_rapo_s1993_last_acc_diff": round(rapo[1993]["final"]["last_acc"] - kl0["final"]["last_acc"], 4),
            "vs_grpo_kl_s1993_last_acc_diff": round(grpo[1993]["final"]["last_acc"] - kl0["final"]["last_acc"], 4),
            "vs_paper_table8_last_acc_diff": round(kl0["final"]["last_acc"] - PAPER["table8_grpo_wo_kl"]["last_acc"], 4),
            "resp_len_t10_mean": kl0["tasks"][-1]["resp_len_mean"],
            "job_cost_usd": kl0["job_cost_usd"],
        },
        "checks": {
            "rapo_within_1sd_paper_last_acc": abs(stats["last_acc"]["rapo"]["mean"] - PAPER["table1_rapo"]["last_acc"]) <= PAPER["table1_rapo"]["last_acc_sd"],
            "rapo_within_1sd_paper_fr": abs(stats["forgetting_rate"]["rapo"]["mean"] - PAPER["table1_rapo"]["forgetting_rate"]) <= PAPER["table1_rapo"]["fr_sd"],
            "paired_last_acc_gap_above_2pp": stats["last_acc"]["paired_rapo_minus_grpo"]["mean"] > 2.0,
            "paired_last_acc_gap_exceeds_1sd": stats["last_acc"]["paired_rapo_minus_grpo"]["mean"] > stats["last_acc"]["paired_rapo_minus_grpo"]["sample_sd"],
            "paired_last_acc_p_below_005": stats["last_acc"]["paired_rapo_minus_grpo"]["p_two_sided"] < 0.05,
            "rapo_lower_fr_all_3_seeds": all(rapo[s]["final"]["forgetting_rate"] < grpo[s]["final"]["forgetting_rate"] for s in SEEDS),
            "rapo_higher_last_acc_all_3_seeds": all(rapo[s]["final"]["last_acc"] > grpo[s]["final"]["last_acc"] for s in SEEDS),
        },
        "verdict_status": "PENDING_USER_SIGN_OFF",
    }

    (root / "summary_all.json").write_text(json.dumps(compiled, indent=2) + "\n")

    la = stats["last_acc"]
    fr = stats["forgetting_rate"]
    aa = stats["average_acc"]

    lines = [
        "# RaPO (`2605.09640`) — Compiled 3-Seed ImageNet-R 10-Task Results",
        "",
        "Generated by `prep/rapo/collect.py` from `runs/rapo/{rapo,grpo}_s{1990,1993,1996}/summary_s*.json` and `runs/rapo/grpo_kl0_s1993/summary_s1993.json` (machine-readable: `runs/rapo/summary_all.json`).",
        "",
        "- **Code:** `LMMMEng/RaPO@b6f76fe` (unmodified upstream code; sequential GRPO arm disables CTAN, retention reward, and anchor ref via `prep/rapo/grpo_cfg.json`, keeping `algorithm.kl_coef=2e-3` against frozen pretrained `Qwen2-VL-2B-Instruct`, matching `main.tex` §3 and `scripts/img_cls/inr/train_10task.sh`).",
        "- **Class-order seeds:** `1990`, `1993`, `1996` (exact upstream `CLASS_ORDER_SEEDS`).",
        "- **Disclosed deviations:** `NUM_GPUS=1` (upstream script defaults to 4; identical `global_batch_size=8`, `rollout_batch_size=8`, `n=8`, `24` steps/task), `gpu_memory_utilization=0.55` (`s1990`) / `0.50` (`s1993`, `s1996`), `--save_task_ckpt none`, 4 dependency pins (`xgrammar==0.1.17`, `pyarrow==20.0.0`, `omegaconf==2.3.0`, `setuptools<80`).",
        "- **Verdict status:** **Pending user sign-off** (candidates: `falsified` or `inconclusive`; see checks below).",
        "",
        "## 1. Main 3-Seed Paired Results (Task 10, 200 classes)",
        "",
        "| Seed | Hardware | RaPO `last_acc` | GRPO `last_acc` | Diff `last_acc` | RaPO `FR` | GRPO `FR` | Diff `FR` | RaPO `avg_acc` | GRPO `avg_acc` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SEEDS:
        r = rapo[s]["final"]
        g = grpo[s]["final"]
        lines.append(
            f"| `{s}` | {hw_label(rapo[s]['hardware'])} | {r['last_acc']:.2f}% | {g['last_acc']:.2f}% | "
            f"{r['last_acc'] - g['last_acc']:+.2f} pp | {r['forgetting_rate']:.2f}% | {g['forgetting_rate']:.2f}% | "
            f"{r['forgetting_rate'] - g['forgetting_rate']:+.2f} pp | {r['average_acc']:.2f}% | {g['average_acc']:.2f}% |"
        )
    lines += [
        f"| **Our 3-seed mean ± sample SD** | *(pop SD)* | **{la['rapo']['mean']:.2f} ± {la['rapo']['sample_sd']:.2f}%** *(±{la['rapo']['pop_sd']:.2f})* | "
        f"**{la['grpo']['mean']:.2f} ± {la['grpo']['sample_sd']:.2f}%** *(±{la['grpo']['pop_sd']:.2f})* | "
        f"**{la['paired_rapo_minus_grpo']['mean']:+.2f} ± {la['paired_rapo_minus_grpo']['sample_sd']:.2f} pp** | "
        f"**{fr['rapo']['mean']:.2f} ± {fr['rapo']['sample_sd']:.2f}%** *(±{fr['rapo']['pop_sd']:.2f})* | "
        f"**{fr['grpo']['mean']:.2f} ± {fr['grpo']['sample_sd']:.2f}%** *(±{fr['grpo']['pop_sd']:.2f})* | "
        f"**{fr['paired_rapo_minus_grpo']['mean']:+.2f} ± {fr['paired_rapo_minus_grpo']['sample_sd']:.2f} pp** | "
        f"**{aa['rapo']['mean']:.2f} ± {aa['rapo']['sample_sd']:.2f}%** | **{aa['grpo']['mean']:.2f} ± {aa['grpo']['sample_sd']:.2f}%** |",
        "| **Paper Table 1 (3 orders)** | 4× GPU | **85.92 ± 1.82%** | **74.67 ± 1.27%** | **+11.25 pp** | **4.69 ± 1.71%** | **20.02 ± 4.91%** | **−15.33 pp** | — | — |",
        "",
        f"- **Paired two-sided $t$-test ($df=2$):** `last_acc` diff = `{la['paired_rapo_minus_grpo']['mean']:+.2f} ± {la['paired_rapo_minus_grpo']['sample_sd']:.2f} pp` ($t_2 = {la['paired_rapo_minus_grpo']['t_df2']:.2f}$, $p = {la['paired_rapo_minus_grpo']['p_two_sided']:.2f}$); `forgetting_rate` diff = `{fr['paired_rapo_minus_grpo']['mean']:+.2f} ± {fr['paired_rapo_minus_grpo']['sample_sd']:.2f} pp` ($t_2 = {fr['paired_rapo_minus_grpo']['t_df2']:.2f}$, $p = {fr['paired_rapo_minus_grpo']['p_two_sided']:.2f}$); `average_acc` diff = `{aa['paired_rapo_minus_grpo']['mean']:+.2f} ± {aa['paired_rapo_minus_grpo']['sample_sd']:.2f} pp` ($t_2 = {aa['paired_rapo_minus_grpo']['t_df2']:.2f}$, $p = {aa['paired_rapo_minus_grpo']['p_two_sided']:.2f}$).",
        "",
        "## 2. Per-Task 3-Seed Mean Trajectory (Tasks 1–10)",
        "",
        "| Task | RaPO `last_acc` | GRPO `last_acc` | RaPO − GRPO | RaPO `FR` | GRPO `FR` |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in traj:
        rfr = "—" if row["rapo_fr_mean"] is None else f"{row['rapo_fr_mean']:.2f}%"
        gfr = "—" if row["grpo_fr_mean"] is None else f"{row['grpo_fr_mean']:.2f}%"
        lines.append(
            f"| {row['task']} | {row['rapo_last_acc_mean']:.2f}% | {row['grpo_last_acc_mean']:.2f}% | "
            f"{row['diff_last_acc_mean']:+.2f} pp | {rfr} | {gfr} |"
        )

    lines += [
        "",
        "## 3. KL-Free Diagnostic (`GRPO w/o KL Loss`, Seed `1993`)",
        "",
        "To test whether keeping the standard GRPO KL reference (`kl_coef=2e-3`) frozen at pretrained `Qwen2-VL-2B-Instruct` caused our GRPO baseline's +7.65 pp lift over Table 1, we ran a 7th full 10-task run on `s1993` with KL completely disabled (`algorithm.disable_kl=true algorithm.use_kl_loss=false algorithm.kl_coef=0.0`, HF Jobs `a100-large`, 1.735 h / `$4.34`).",
        "",
        "| Seed `1993` Arm | `last_acc` | `forgetting_rate` | `average_acc` | T10 mean resp len | Paper Reference |",
        "|---|---:|---:|---:|---:|---|",
        f"| RaPO (`s1993`) | {rapo[1993]['final']['last_acc']:.2f}% | {rapo[1993]['final']['forgetting_rate']:.2f}% | {rapo[1993]['final']['average_acc']:.2f}% | {rapo[1993]['tasks'][-1]['resp_len_mean']:.1f} tok | Table 1: `85.92 ± 1.82` / `4.69 ± 1.71` |",
        f"| GRPO w/ KL (`s1993`) | {grpo[1993]['final']['last_acc']:.2f}% | {grpo[1993]['final']['forgetting_rate']:.2f}% | {grpo[1993]['final']['average_acc']:.2f}% | {grpo[1993]['tasks'][-1]['resp_len_mean']:.1f} tok | Table 1/8: `74.67 ± 1.27` / `20.02 ± 4.91` |",
        f"| **GRPO w/o KL (`s1993`)** | **{kl0['final']['last_acc']:.2f}%** | **{kl0['final']['forgetting_rate']:.2f}%** | **{kl0['final']['average_acc']:.2f}%** | {kl0['tasks'][-1]['resp_len_mean']:.1f} tok | Table 8: `73.63 ± 1.73` / `22.87 ± 4.37` |",
        "",
        f"- Even completely unconstrained GRPO (zero KL, zero RaPO) scored **`{kl0['final']['last_acc']:.2f}%`** (`FR {kl0['final']['forgetting_rate']:.2f}%`) — **`+{kl0['final']['last_acc'] - PAPER['table8_grpo_wo_kl']['last_acc']:.2f} pp` above** paper Table 8 (`73.63 ± 1.73%`), ruling out frozen-pretrained KL as the explanation.",
        "",
        "## 4. Key Findings & Checks",
        "",
        f"- **RaPO reproduces Table 1 within 1 SD:** `85.14 ± 1.35%` vs `85.92 ± 1.82%` (`within_1sd = {compiled['checks']['rapo_within_1sd_paper_last_acc']}`); `FR 6.13 ± 1.96%` vs `4.69 ± 1.71%` (`within_1sd = {compiled['checks']['rapo_within_1sd_paper_fr']}`).",
        f"- **Sequential GRPO refuses to collapse:** Our 3-seed GRPO (`82.32 ± 4.85%`, `FR 10.69 ± 5.07%`) is **+{la['grpo']['mean'] - PAPER['table1_grpo']['last_acc']:.2f} pp** above Table 1 (`74.67 ± 1.27%`) with nearly half the forgetting (`10.69%` vs `20.02%`), and outperforms RaPO through Tasks 1–8 on average (`average_acc`: `89.01%` vs `88.57%`).",
        f"- **Shrunk, non-significant RaPO − GRPO gap:** Paired `last_acc` gap is `{la['paired_rapo_minus_grpo']['mean']:+.2f} ± {la['paired_rapo_minus_grpo']['sample_sd']:.2f} pp` ($p = {la['paired_rapo_minus_grpo']['p_two_sided']:.2f}$; `exceeds_1sd = {compiled['checks']['paired_last_acc_gap_exceeds_1sd']}`, `wins_all_3_seeds = {compiled['checks']['rapo_higher_last_acc_all_3_seeds']}`), ~4× smaller than Table 1's `+11.25 pp`.",
        "- **High same-seed RL rollout variance:** On identical seed `1990`, our expired partial GRPO attempt 1 (`prep/logs/rapo/grpo_s1990_partial_notes.md`) held `86.04%` (`FR 6.96%`, `92.7` tok) through Task 8, while clean rerun 2 dropped to `81.20%` (`FR 11.56%`, `185–253` tok) at T8 and `78.18%` at T10.",
        "",
        "## 5. Run Inventory & Compute Cost",
        "- **Lor 1×H100/H200:** 2-task probe (`$6.05`, `runs/rapo_probe/`), `rapo s1990` (`2.825 h / $13.86`), `grpo s1990` partial (`4.5 h / $22.35`, expired), `grpo s1990` clean (`2.980 h / $14.62`).",
        "- **HF Jobs `a100-large` ($2.50/h):** `rapo s1993` (`2.753 h / $6.88`), `grpo s1993` (`1.864 h / $4.66`), `grpo_kl0 s1993` (`1.735 h / $4.34`) → `$15.88` total.",
        "- **Colab A100-80GB (~13.1 CU/h):** `rapo s1996` (`4.558 h / ~59.7 CUs`), `grpo s1996` (`2.213 h / ~29.0 CUs`) → `~88.7 CUs` total.",
        "- **Raw archives:** Full per-run bundles (`logs/`, `out/`, `experiment_log.jsonl`, `generations.log`, `pip_freeze.txt`) stored in private HF dataset `Ruo-ning/rapo-repro-runs`.",
        "",
    ]

    md = "\n".join(lines)
    (root / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

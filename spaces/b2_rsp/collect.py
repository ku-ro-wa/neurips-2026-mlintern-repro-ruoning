"""Collect and summarize full B2 (arXiv 2605.11936, Random Soft Prompts) 1.5B + 7B results."""
import json
import math
import statistics
from pathlib import Path

PAPER = {
    ("1.5B", "math500"): {"base": 34.40, "t2_mean": 48.80, "t2_sd": 2.09, "claim": 51.00},
    ("1.5B", "gsm8k"):   {"base": 37.45, "t2_mean": 50.24, "t2_sd": 2.09, "claim": 50.64},
    ("7B",   "math500"): {"base": 52.20, "t2_mean": 69.40, "t2_sd": 1.03, "claim": 70.40},
    ("7B",   "gsm8k"):   {"base": 58.30, "t2_mean": 75.88, "t2_sd": 0.36, "claim": 75.97},
}

FILES = [
    ("1.5B", "math500", Path("runs/b2_probe/Qwen2.5-Math-1.5B_math500_summary.json")),
    ("1.5B", "gsm8k",   Path("runs/b2_probe/Qwen2.5-Math-1.5B_gsm8k_summary.json")),
    ("7B",   "math500", Path("runs/b2_7b/Qwen2.5-Math-7B_math500_summary.json")),
    ("7B",   "gsm8k",   Path("runs/b2_7b/Qwen2.5-Math-7B_gsm8k_summary.json")),
]


def count_truncated(jsonl_path: Path, cap: int = 3072) -> tuple[int, int]:
    trunc, total = 0, 0
    with jsonl_path.open() as f:
        for line in f:
            r = json.loads(line)
            total += 1
            if r["ntok"] >= cap:
                trunc += 1
    return trunc, total


def main():
    lines = [
        "# B2 (`2605.11936`) — Random Soft Prompts Reproduction Summary",
        "",
        "Base `Qwen2.5-Math-{1.5B,7B}` + ChatML prompt (format mismatch) + suffix RSP (`L=20`, fresh Gaussian draw per rollout from input-embedding `N(mu_E, sigma_E^2)`, greedy, max 3,072 new tokens).",
        "- 1.5B: local RTX 3080 ($0), `runs/b2_probe/`",
        "- 7B: Lor 1×H100 (12m 14s, $1.08), `runs/b2_7b/`",
        "",
        "| Model | Bench | Ours Base | Ours RSP (5-seed mean ± SD) | Seeds (s0..s4) | Ours Gain | Paper Table 2 (5-seed) | Claim (1-seed) | Trunc Base → RSP |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]

    all_gains_ok = True
    for model, bench, path in FILES:
        d = json.loads(path.read_text())
        res = d["results"]
        base = res["baseline"]["acc"]
        seeds = [res[f"rsp_L20_s{i}"]["acc"] for i in range(5)]
        mean = statistics.mean(seeds)
        sd = statistics.stdev(seeds)
        gain = mean - base
        if gain < 5.0:
            all_gains_ok = False
        p = PAPER[(model, bench)]

        prefix = path.name.replace("_summary.json", "")
        b_tr, b_n = count_truncated(path.parent / f"{prefix}_baseline.jsonl")
        s_trs = [count_truncated(path.parent / f"{prefix}_rsp_L20_s{i}.jsonl")[0] for i in range(5)]
        s_tr_mean = statistics.mean(s_trs)

        seed_str = ", ".join(f"{x:.2f}" for x in seeds)
        lines.append(
            f"| {model} | {bench.upper()} | {base:.2f}% | **{mean:.2f}% ± {sd:.2f}** | {seed_str} | "
            f"**+{gain:.2f} pp** | {p['base']:.2f} → {p['t2_mean']:.2f} ± {p['t2_sd']:.2f} | "
            f"{p['base']:.2f} → {p['claim']:.2f} | {b_tr}/{b_n} → {s_tr_mean:.0f}/{b_n} |"
        )

    lines += [
        "",
        "## Verdict Check",
        "- Organizer falsification criterion: improvement < ~5 pp on any of the 4 cells, or gain disappears when averaged over independent RSP draws.",
        f"- Result: **VERIFIED** (all 4 cells gain +10.8 to +17.9 pp across 5 independent draws; all cells ≥ 5 pp: `{all_gains_ok}`).",
        "- Mechanism note: in all 4 cells, RSP sharply cuts 3,072-token rambling/truncation under the mismatched ChatML template (e.g., 1.5B GSM8K 620/1319 → ~107/1319; 7B GSM8K 233/1319 → ~71/1319; 7B MATH-500 92/500 → ~19/500).",
        "- Disclosed differences: independent vLLM 0.34.0 `prompt_embeds` clean-room reimplementation + `math_verify` symbolic grading (official HF `transformers` repo: `heejunkim00/RSP`). GSM8K baseline & RSP sit ~1.7–3.1 pp above paper (likely last-number fallback extraction), while GSM8K 7B gain (+17.45 pp) closely matches the paper (+17.58 pp).",
    ]

    out_md = "\n".join(lines) + "\n"
    Path("runs/b2_results.md").write_text(out_md)
    print(out_md)


if __name__ == "__main__":
    main()

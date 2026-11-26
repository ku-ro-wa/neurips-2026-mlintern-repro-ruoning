"""Collect per-run CRPS from status_H*_seed*.json and compare with the paper (Table 5).

Usage: python collect.py <logs_dir> <out_dir>
Writes <out_dir>/results.json and <out_dir>/results.md.
Pre-registered checks (PREP_PLAN.md 2.1; organizer falsification criterion):
  (a) horizon-averaged CRPS clearly below K2VAE's 0.221 (falsified if above ~0.20);
  (b) at H=96 and H=192, KGO not within one K2VAE std of K2VAE's mean.
"""
import json, statistics, sys
from pathlib import Path

PAPER_KGO = {96: (0.134, 0.001), 192: (0.155, 0.002), 336: (0.173, 0.002), 720: (0.177, 0.002)}
PAPER_K2VAE = {96: (0.162, 0.009), 192: (0.186, 0.018), 336: (0.257, 0.023), 720: (0.280, 0.014)}

logs, out = Path(sys.argv[1]), Path(sys.argv[2])
runs = {}
for f in sorted(logs.glob("status_H*_seed*.json")):
    d = json.loads(f.read_text())
    if d.get("state") == "completed":
        runs.setdefault(d["prediction_length"], {})[d["seed"]] = d["metrics"]["test_CRPS"]

rows, means = [], {}
for h in sorted(PAPER_KGO):
    v = list(runs.get(h, {}).values())
    m = statistics.mean(v) if v else None
    sd = statistics.stdev(v) if len(v) > 1 else None
    means[h] = m
    rows.append({"horizon": h, "n_seeds": len(v), "per_seed": runs.get(h, {}), "ours_mean": m, "ours_std": sd,
                 "paper_kgo": PAPER_KGO[h], "paper_k2vae": PAPER_K2VAE[h]})

complete = all(means[h] is not None for h in PAPER_KGO)
avg = statistics.mean(means.values()) if complete else None
checks = {}
if complete:
    checks["a_avg_below_0.20"] = avg < 0.20
    checks["b_outside_1sd_K2VAE_H96_H192"] = all(
        means[h] < PAPER_K2VAE[h][0] - PAPER_K2VAE[h][1] for h in (96, 192))
res = {"rows": rows, "horizon_avg_ours": avg, "horizon_avg_paper_kgo": 0.160,
       "horizon_avg_paper_k2vae": 0.221, "checks": checks}
(out / "results.json").write_text(json.dumps(res, indent=2))

f = lambda x: "–" if x is None else f"{x:.4f}"
md = ["| H | seeds | ours mean ± std | paper KGO | paper K2VAE (published) |", "|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['horizon']} | {r['n_seeds']} | {f(r['ours_mean'])} ± {f(r['ours_std'])} | "
              f"{r['paper_kgo'][0]} ± {r['paper_kgo'][1]} | {r['paper_k2vae'][0]} ± {r['paper_k2vae'][1]} |")
md.append(f"\nHorizon average: ours {f(avg)}, paper KGO 0.160, K2VAE 0.221.")
md.append(f"Checks: {checks or 'incomplete grid; no verdict checks'}")
(out / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

"""Heuristic triage of the "standard" claims in Neurips-2026-MLIntern-Repro/papers.

Scores each claim on four axes and writes triage.csv (sorted best-first):
  compute  - can it plausibly run on a 10GB RTX 3080 / a cheap cloud session?
  code     - is there a known public code repo (PwC repo or GitHub link on arXiv)?
  data     - is the data public/synthetic, or private/credentialed/human-study?
  crisp    - is the claim a specific, checkable number (vs. a fuzzy trend)?

Fetched metadata is cached under .cache/ (pwc/, repos/, arx/). Keyword scores are
rough signals for a shortlist, not verdicts: read the paper before committing.
"""

import glob
import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset

CACHE = Path(".cache")
PWC_API = "https://paperswithcode.co/api/v1"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sfL", "--max-time", "60", url, "-o", str(dest)], check=False)


def load_claims() -> pd.DataFrame:
    ds = load_dataset("Neurips-2026-MLIntern-Repro/papers", split="train").remove_columns(["image"])
    df = ds.to_pandas()
    return df[df.difficulty == "standard"].reset_index(drop=True)


def code_links(ids: list[str]) -> dict[str, list[str]]:
    links: dict[str, list[str]] = {i: [] for i in ids}
    # Papers with Code: official repos.
    for i in ids:
        fetch(f"{PWC_API}/papers/{i}", CACHE / "pwc" / f"{i}.json")
        p = CACHE / "pwc" / f"{i}.json"
        if not p.exists():
            continue
        meta = json.loads(p.read_text())
        if meta.get("code_repository_count"):
            fetch(f"{PWC_API}/papers/{meta['id']}/repositories", CACHE / "repos" / f"{i}.json")
            r = CACHE / "repos" / f"{i}.json"
            if r.exists():
                links[i] += [x["url"] for x in json.loads(r.read_text())]
    # arXiv abstracts + comments: GitHub links.
    for n in range(0, len(ids), 100):
        dest = CACHE / "arx" / f"batch_{n:04d}.xml"
        if not dest.exists():
            fetch(f"http://export.arxiv.org/api/query?id_list={','.join(ids[n:n + 100])}&max_results=100", dest)
            time.sleep(3)
    for f in glob.glob(str(CACHE / "arx" / "*.xml")):
        for entry in Path(f).read_text().split("<entry>")[1:]:
            m = re.search(r"arxiv\.org/abs/([\d.]+?)(v\d+)?</id>", entry)
            if not m or m.group(1) not in links:
                continue
            for url in re.findall(r"https?://github\.com/[\w.-]+/[\w.-]+", entry):
                url = url.rstrip(".")
                if url not in links[m.group(1)]:
                    links[m.group(1)].append(url)
    return links


# (pattern, weight). Matched case-insensitively against method/background/claim/metric/comparison.
HEAVY = [
    (r"\b(1[3-9]|[2-9]\d|\d{3,})\s?B\b", -3),  # >=13B-parameter models
    (r"\b[7-9]\s?B\b", -1.5),  # 7-9B: inference ok-ish quantized, training not
    (r"\bpre-?train(ing|ed)? (a |the )?(model )?from scratch", -2),
    (r"\bImageNet(-1k|-21k)?\b", -1.5),
    (r"\b(A100|H100|H200|TPU)s?\b", -1.5),
    (r"\b(GRPO|PPO|RLHF|DPO)\b", -1),
    (r"\bvideo (generation|diffusion)|text-to-video\b", -2),
    (r"\b(GPT-4|GPT-5|Claude|Gemini|o1|o3)\b", -1),  # paid APIs
    (r"\bLLaVA|vision-language model|VLM\b", -1),
    (r"\b(trillion|billions? of) tokens\b", -2),
    (r"\bLAION|Common Crawl|C4 pretraining|The Pile\b", -1.5),
]
LIGHT = [
    (r"\bsynthetic\b", 1),
    (r"\b(MNIST|CIFAR-?10|CIFAR-?100|Fashion-MNIST|SVHN|UCI|OpenML|tabular)\b", 1),
    (r"\b(toy|small-scale|lightweight|closed-form|convex|linear regression|logistic regression)\b", 1),
    (r"\b(conformal|bandit|kernel|Gaussian process|random forest|XGBoost)\b", 1),
    (r"\bCPU\b", 1),
    (r"\b(GPT-2|ResNet-18|ResNet-20|MLP|small transformer|0\.\d\s?B|\d{2,3}M (parameters|params))\b", 1),
]
DATA_BAD = [
    (r"\b(proprietary|in-house|internal dataset|private dataset|not publicly available)\b", -2),
    (r"\b(MIMIC|UK Biobank|clinical records|EHR|patient data)\b", -1.5),
    (r"\b(user study|human study|human evaluation|human raters|annotators)\b", -1),
    (r"\b(real robot|physical robot|hardware experiment|wet-lab)\b", -2),
]
FUZZY = [
    (r"\b(qualitatively|visually|appears|looks|tends? to|generally|roughly|comparable)\b", -0.5),
    (r"\b(trend|scales?|correlat\w+|curve)\b", -0.3),
]


def score(text: str, rules: list[tuple[str, float]]) -> tuple[float, list[str]]:
    total, hits = 0.0, []
    for pat, w in rules:
        m = re.search(pat, text, re.I)
        if m:
            total += w
            hits.append(m.group(0))
    return total, hits


def main() -> None:
    df = load_claims()
    links = code_links(df.arxiv_id.tolist())
    rows = []
    for _, r in df.iterrows():
        text = " ".join(str(r[c]) for c in ["background", "method", "claim", "metric", "comparison"])
        heavy, heavy_hits = score(text, HEAVY)
        light, light_hits = score(text, LIGHT)
        data, data_hits = score(text, DATA_BAD)
        fuzzy, _ = score(str(r.claim), FUZZY)
        n_numbers = len(re.findall(r"\d+\.\d+|\d+%", str(r.claim)))
        crisp = min(n_numbers, 6) / 2 + fuzzy + (-1 if r.image_kind == "figure" else 0)
        compute = max(heavy, -4) + min(light, 2)
        code = 2 if links[r.arxiv_id] else 0
        rows.append({
            "arxiv_id": r.arxiv_id,
            "title": r.title,
            "total": round(compute * 1.5 + code + data + crisp, 2),
            "compute": round(compute, 2),
            "code": code,
            "data": data,
            "crisp": round(crisp, 2),
            "code_links": " ".join(links[r.arxiv_id]),
            "heavy_hits": ", ".join(heavy_hits),
            "light_hits": ", ".join(light_hits),
            "data_hits": ", ".join(data_hits),
            "image_kind": r.image_kind,
            "track": r.track,
            "claim": r.claim,
            "claim_source": r.claim_source,
            "metric": r.metric,
            "falsification_criterion": r.falsification_criterion,
            "method": r.method,
            "arxiv_url": r.arxiv_url,
        })
    out = pd.DataFrame(rows).sort_values("total", ascending=False)
    out.to_csv("triage.csv", index=False)
    print(f"wrote triage.csv ({len(out)} rows); {(out.code > 0).sum()} with known code links")
    print(out[["arxiv_id", "total", "compute", "code", "data", "crisp", "title"]].head(40).to_string(index=False))


if __name__ == "__main__":
    main()

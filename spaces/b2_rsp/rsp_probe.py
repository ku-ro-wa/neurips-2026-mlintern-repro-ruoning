# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["vllm==0.34.0", "datasets", "sympy", "math-verify[antlr4_13_2]"]
# ///
"""Cheap probe of arXiv 2605.11936 (Random Soft Prompts), base Qwen2.5-Math + ChatML, suffix RSP.

Independent clean-room vLLM reimplementation from the paper's appendix (official HF repo: https://github.com/heejunkim00/RSP):
- prompt (ChatML, base model = format mismatch):
  <|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n
  <|im_start|>user\n{question}[RSP: L embeddings]<|im_end|>\n<|im_start|>assistant\n
- RSP h_j ~ N(mu_E 1, sigma_E^2 I), mu_E / sigma_E = mean / std over all entries of the input
  embedding matrix; a fresh draw per problem (per rollout); greedy decoding, max 3072 new tokens.
- grading: extraction fallback chain (Minerva "final answer is $..$. I hope", last non-empty
  \\boxed{}, "the answer is", "final answer is", last number), normalisation, then exact string /
  math.isclose(rel_tol=1e-4) / symbolic equivalence (here via math_verify, which wraps SymPy).
Differences: vLLM instead of the authors' HF pipeline; symbolic check via math_verify.

Usage: uv run prep/b2_rsp/rsp_probe.py --model Qwen/Qwen2.5-Math-1.5B --bench math500 \
           --seeds -1 0 --L 20 --out runs/b2_probe   (seed -1 = baseline, no RSP)
"""
import argparse, gc, json, math, os, re, time

import torch
from datasets import load_dataset

SYS = "Please reason step by step, and put your final answer within \\boxed{}."


def load_bench(name, limit):
    if name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [(r["problem"], r["answer"]) for r in ds]
    elif name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in ds]
    else:
        raise ValueError(name)
    return items[:limit] if limit else items


# ---------- grading ----------
def last_boxed(s):
    out, i = None, 0
    while True:
        j = s.find("\\boxed", i)
        if j < 0:
            return out
        k = s.find("{", j)
        if k < 0:
            return out
        depth, m = 0, k
        while m < len(s):
            if s[m] == "{":
                depth += 1
            elif s[m] == "}":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        inner = s[k + 1:m].strip()
        if inner:
            out = inner
        i = m + 1


def extract(s):
    m = re.search(r"final answer is \$(.+?)\$\. I hope", s)
    if m:
        return m.group(1)
    b = last_boxed(s)
    if b:
        return b
    for pat in (r"the answer is[:\s]*(.+)", r"final answer is[:\s]*(.+)"):
        m = re.findall(pat, s, flags=re.I)
        if m:
            return m[-1].strip().split("\n")[0].rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
    return nums[-1].replace(",", "") if nums else None


UNITS = (r"degrees?|cm|centimeters?|meters?|m|km|inches|inch|feet|foot|ft|units?|square units|sq units|"
         r"dollars?|cents?|hours?|minutes?|seconds?|days?|miles?|mph|pounds?|ounces?")


def norm(a):
    a = a.replace("$", "").replace("\\left", "").replace("\\right", "")
    a = re.sub(r"\\(?:text|mbox|mathrm)\{\s*(?:"+UNITS+r")\s*\}", "", a)  # unit strings
    a = re.sub(r"\\(?:text|textbf|mbox|mathrm)\{([^{}]*)\}", r"\1", a)  # unwrap other text
    a = a.replace("\\!", "").replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    return a.strip().rstrip(".").replace(" ", "")


def correct(pred, gold):
    if pred is None:
        return False
    p, g = norm(pred), norm(gold)
    if p == g:
        return True
    try:
        if math.isclose(float(p.replace(",", "")), float(g.replace(",", "")), rel_tol=1e-4):
            return True
    except ValueError:
        pass
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + g + "$"), parse("$" + p + "$")))
    except Exception:
        return False


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--bench", default="math500")
    ap.add_argument("--seeds", type=int, nargs="+", default=[-1, 0])
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=3072)
    ap.add_argument("--gpu_util", type=float, default=0.5)
    ap.add_argument("--out", default="runs/b2_probe")
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(a.model)
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    W = hf.get_input_embeddings().weight.detach().clone()
    del hf
    gc.collect()
    Wf = W.float()
    mu, sd = Wf.mean().item(), Wf.std().item()
    print(f"embedding {tuple(W.shape)} mu_E={mu:.6g} sigma_E={sd:.6g}", flush=True)

    items = load_bench(a.bench, a.limit)
    head = [tok(f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{q}", add_special_tokens=False).input_ids
            for q, _ in items]
    tail = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).input_ids

    llm = LLM(a.model, dtype="bfloat16", enable_prompt_embeds=True, gpu_memory_utilization=a.gpu_util,
              max_model_len=4096, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new)

    summary_path = f"{a.out}/{os.path.basename(a.model)}_{a.bench}_summary.json"
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f).get("results", {})
    for seed in a.seeds:
        tag = "baseline" if seed < 0 else f"rsp_L{a.L}_s{seed}"
        jsonl_path = f"{a.out}/{os.path.basename(a.model)}_{a.bench}_{tag}.jsonl"
        if a.skip_existing and os.path.exists(jsonl_path) and tag in summary:
            print(f"{a.bench} {tag}: skipping (already exists)", flush=True)
            continue
        prompts = []
        for i, h in enumerate(head):
            parts = [W[torch.tensor(h)]]
            if seed >= 0:
                g = torch.Generator().manual_seed(seed * 1_000_003 + i)
                parts.append((mu + sd * torch.randn(a.L, W.shape[1], generator=g)).to(W.dtype))
            parts.append(W[torch.tensor(tail)])
            prompts.append({"prompt_embeds": torch.cat(parts)})
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        dt = time.time() - t0
        recs, n_ok, ntok = [], 0, 0
        for (q, gold), o in zip(items, outs):
            text = o.outputs[0].text
            pred = extract(text)
            ok = correct(pred, gold)
            n_ok += ok
            ntok += len(o.outputs[0].token_ids)
            recs.append({"gold": gold, "pred": pred, "ok": ok, "ntok": len(o.outputs[0].token_ids), "text": text})
        acc = 100 * n_ok / len(items)
        summary[tag] = {"acc": acc, "n": len(items), "secs": round(dt, 1), "gen_tokens": ntok}
        print(f"{a.bench} {tag}: acc {acc:.2f}% ({n_ok}/{len(items)}) {dt:.0f}s {ntok} tokens", flush=True)
        with open(jsonl_path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        with open(summary_path, "w") as f:
            json.dump({"args": vars(a), "mu_E": mu, "sigma_E": sd, "results": summary}, f, indent=1)


if __name__ == "__main__":
    main()

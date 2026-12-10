"""Quick check: does LLaDA-8B-Base give identical Top-k+ADAS outputs at bs=1 vs bs=4 (different prompt lengths)?"""
import sys
import time
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, sys.argv[1])
from attention_guided_sampling import generate_attention_discounted

MODEL = "GSAI-ML/LLaDA-8B-Base"
PROMPTS = [
    "def add(a, b):\n    \"\"\"Return sum of a and b.\"\"\"\n",
    "def fib(n):\n    \"\"\"Return the n-th Fibonacci number where fib(0)=0, fib(1)=1.\n    Example:\n    >>> fib(5)\n    5\n    \"\"\"\n",
    "Question: What is 17 * 23?\nAnswer:",
    "def is_palindrome(s: str) -> bool:\n    \"\"\"Check if s reads the same forwards and backwards.\"\"\"\n",
]

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()

common = dict(
    steps=8,
    gen_length=64,
    block_length=64,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336,
    attention_discount_alpha=40.0,
    attention_discount_mode="candidate_to_selected",
    attention_discount_score_rule="additive",
    attention_discount_selected_uncertainty="confidence_gap",
    attention_discount_aggregation="sequential",
    attention_capture_aggregation="last_layer_mean",
    sampler_variant="attention_discounted",
    pad_to_max_seq_len=False,
    max_seq_len=4096,
    pad_token_id=tok.pad_token_id or 0,
)

# bs=1
t0 = time.time()
outs_bs1 = []
for p in PROMPTS:
    enc = tok([p], add_special_tokens=False, padding=True, return_attention_mask=True, return_tensors="pt")
    inp = enc["input_ids"].to("cuda")
    mask = enc["attention_mask"].to("cuda")
    out = generate_attention_discounted(model, inp, attention_mask=mask, **common)
    outs_bs1.append(out[0, inp.shape[1]:].tolist())
dt1 = time.time() - t0

# bs=4 (left-padded)
t0 = time.time()
enc = tok(PROMPTS, add_special_tokens=False, padding=True, return_attention_mask=True, return_tensors="pt")
inp = enc["input_ids"].to("cuda")
mask = enc["attention_mask"].to("cuda")
out4 = generate_attention_discounted(model, inp, attention_mask=mask, **common)
outs_bs4 = [out4[i, inp.shape[1]:].tolist() for i in range(len(PROMPTS))]
dt4 = time.time() - t0

exact = sum(a == b for a, b in zip(outs_bs1, outs_bs4))
tok_match = sum(sum(x == y for x, y in zip(a, b)) for a, b in zip(outs_bs1, outs_bs4))
total_toks = sum(len(a) for a in outs_bs1)
print(f"BATCH_EQUIV: exact={exact}/{len(PROMPTS)} tok_match={tok_match}/{total_toks} bs1={dt1:.2f}s bs4={dt4:.2f}s", flush=True)
if exact < len(PROMPTS):
    for i, (a, b) in enumerate(zip(outs_bs1, outs_bs4)):
        if a != b:
            print(f"  diff[{i}]: bs1={tok.decode(a[:20])!r} vs bs4={tok.decode(b[:20])!r}", flush=True)

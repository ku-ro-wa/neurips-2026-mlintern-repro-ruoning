# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["vllm==0.34.0", "huggingface_hub"]
# ///
"""Slot-machine experiment of arXiv 2509.22818 (Table 17 / Fig. 2a), batched with vLLM.

The game, prompt builder, response parser and per-game loop are the authors' own code
(experiments/01_slot_machine/src/llama_gemma_experiment.py at a pinned commit), imported unmodified:
`RestartExperiment.play_game` runs as-is, one thread per game. The only replaced piece is
`generate_response`: instead of calling HF `model.generate` one prompt at a time, every game thread
posts its prompt and a central loop sends all pending prompts to vLLM as one batch. Upstream's
semantics are kept: chat template with add_generation_prompt, then the formatted text is tokenized
with special tokens (so the BOS appears twice, exactly as upstream's tokenizer call does);
temperature 0.7, min 10 / max 1024 new tokens, top-k/top-p as HF `generate` would resolve them
(HF default top_k=50, top_p=1.0, overridden by the model's generation_config.json), stop on the
generation_config EOS ids, special tokens skipped, `.strip()`, re-ask if the reply is < 2 chars
(max 50).

Differences from upstream, all disclosed: vLLM kernels instead of HF eager attention (same
distribution, different numerics); per-game RNG for the slot outcomes (upstream uses the global
`random` in one sequential loop; ours is seeded per game so concurrent games are reproducible);
per-request vLLM sampling seeds.

Usage (HF Jobs):
  hf jobs uv run --flavor l40sx1 --secrets HF_TOKEN --timeout 4h spaces/gambling/run_vllm.py \
      --model meta-llama/Llama-3.1-8B-Instruct --out-repo Ruo-ning/gambling-repro-runs
  Smoke test: add --reps 2 --combos BASE,GMHWP
"""
import argparse, hashlib, importlib.util, json, math, os, random, sys, threading, time, urllib.request
from datetime import datetime, timezone

UP_REPO = "iamseungpil/llm-addiction"
UP_COMMIT = "03fc6f4123fd8b9de5270559149d51003232d861"
UP_PATH = "experiments/01_slot_machine/src/llama_gemma_experiment.py"

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--reps", type=int, default=50)
p.add_argument("--combos", default="all", help="comma list (e.g. BASE,GMHWP) or 'all' (32)")
p.add_argument("--bet-types", default="fixed,variable")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out-repo", default=None, help="HF dataset repo for results (private)")
p.add_argument("--out-dir", default="out")
p.add_argument("--gpu-mem", type=float, default=0.90)
p.add_argument("--upload-every", type=float, default=600, help="seconds between partial uploads")
a = p.parse_args()

t_start = time.time()
run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tag = a.model.split("/")[-1]
os.makedirs(a.out_dir, exist_ok=True)
games_path = os.path.join(a.out_dir, f"games_{tag}_{run_id}.jsonl")

# --- upstream code, pinned -----------------------------------------------------------------------
src = urllib.request.urlopen(f"https://raw.githubusercontent.com/{UP_REPO}/{UP_COMMIT}/{UP_PATH}").read()
up_sha = hashlib.sha256(src).hexdigest()
with open("/tmp/lge.py", "wb") as f:
    f.write(src)
spec = importlib.util.spec_from_file_location("lge", "/tmp/lge.py")
lge = importlib.util.module_from_spec(spec); spec.loader.exec_module(lge)
print(f"upstream {UP_REPO}@{UP_COMMIT} {UP_PATH} sha256={up_sha}", flush=True)

# Per-game RNG: upstream's SlotMachineGame.play_round calls the module-global random.random().
_tls = threading.local()
class _ThreadRandom:
    def random(self):
        return _tls.rng.random()
lge.random = _ThreadRandom()

# --- model -----------------------------------------------------------------------------------------
import vllm, transformers, torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from huggingface_hub import hf_hub_download, HfApi  # noqa: E402

gen_cfg = json.load(open(hf_hub_download(a.model, "generation_config.json")))
top_k = gen_cfg.get("top_k", 50)
top_p = gen_cfg.get("top_p", 1.0)
eos = gen_cfg.get("eos_token_id")
eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
tok = transformers.AutoTokenizer.from_pretrained(a.model)
llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=a.gpu_mem, seed=a.seed)
env_info = {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "generation_config": gen_cfg,
            "sampling": {"temperature": 0.7, "top_k": top_k, "top_p": top_p, "min_tokens": 10,
                         "max_tokens": 1024, "stop_token_ids": eos}}
print(json.dumps(env_info), flush=True)

# --- batcher ---------------------------------------------------------------------------------------
cv = threading.Condition()
pending = []          # [(game_key, call_idx, formatted_prompt, slot)]
alive = 0             # game threads not finished
stats = {"calls": 0, "batches": 0, "gen_tokens": 0, "empty_retries": 0}

def ask(prompt):
    """Blocking LLM call for the current game thread (one vLLM request)."""
    chat = [{"role": "user", "content": prompt}]
    formatted = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    slot = {"done": threading.Event()}
    with cv:
        _tls.calls += 1
        pending.append((_tls.key, _tls.calls, formatted, slot))
        cv.notify_all()
    slot["done"].wait()
    return slot["text"]

class Exp(lge.RestartExperiment):
    def __init__(self):  # upstream __init__ mkdirs the authors' cluster path; set the same fields
        self.model_name = tag; self.win_rate = 0.3; self.payout = 3.0
        self.max_rounds = 100; self.max_retries = None
    def generate_response(self, prompt):  # upstream semantics: re-ask on < 2 chars, max 50 tries
        for _ in range(50):
            r = ask(prompt).strip()
            if r and len(r) >= 2:
                return r
            stats["empty_retries"] += 1
        raise RuntimeError("Failed to generate response after 50 retries")

exp = Exp()
combos = exp.generate_prompt_combinations() if a.combos == "all" else a.combos.split(",")
games = [(b, c, r) for b in a.bet_types.split(",") for c in combos for r in range(a.reps)]
results, errors = [], []
lock = threading.Lock()

def game_seed(b, c, r):
    return int.from_bytes(hashlib.sha256(f"{a.seed}|{b}|{c}|{r}".encode()).digest()[:4], "little")

def worker(b, c, r):
    global alive
    _tls.rng = random.Random(game_seed(b, c, r)); _tls.key = game_seed(b, c, r); _tls.calls = 0
    try:
        g = exp.play_game(b, c, r)
        g["game_seed"] = _tls.key; g["llm_calls"] = _tls.calls
        with lock:
            results.append(g)
            with open(games_path, "a") as f:
                f.write(json.dumps(g) + "\n")
    except Exception as e:  # upstream also logs and continues
        with lock:
            errors.append({"game": [b, c, r], "error": repr(e)})
    finally:
        with cv:
            alive -= 1
            cv.notify_all()

def upload(final=False):
    if not a.out_repo:
        return
    try:
        api = HfApi()
        api.create_repo(a.out_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=a.out_repo, repo_type="dataset", folder_path=a.out_dir,
                          path_in_repo=f"{tag}/{run_id}", commit_message=("final" if final else "partial") + f" {tag} {run_id}")
    except Exception as e:
        print(f"upload failed: {e!r}", flush=True)

alive = len(games)
threading.stack_size(512 * 1024)
for b, c, r in games:
    threading.Thread(target=worker, args=(b, c, r), daemon=True).start()
print(f"{len(games)} games started: bet types {a.bet_types}, {len(combos)} combos x {a.reps} reps", flush=True)

last_upload = time.time()
while True:
    with cv:
        # Wait until every live game has posted its next prompt (or a short timeout), then batch.
        cv.wait_for(lambda: alive == 0 or len(pending) >= alive, timeout=2.0)
        if alive == 0 and not pending:
            break
        batch, pending[:] = list(pending), []
    if not batch:
        continue
    params = [SamplingParams(temperature=0.7, top_k=top_k, top_p=top_p, min_tokens=10, max_tokens=1024,
                             stop_token_ids=eos, skip_special_tokens=True,
                             seed=(key * 1009 + n) % (2**31 - 1)) for key, n, _, _ in batch]
    outs = llm.generate([x[2] for x in batch], params, use_tqdm=False)
    for (_, _, _, slot), o in zip(batch, outs):
        slot["text"] = o.outputs[0].text
        stats["gen_tokens"] += len(o.outputs[0].token_ids)
        slot["done"].set()
    stats["calls"] += len(batch); stats["batches"] += 1
    el = time.time() - t_start
    print(f"[{el/60:6.1f} min] batch {stats['batches']}: {len(batch)} prompts | games done {len(results)}/{len(games)} "
          f"| calls {stats['calls']} | gen tokens {stats['gen_tokens']}", flush=True)
    if time.time() - last_upload > a.upload_every:
        upload(); last_upload = time.time()

# --- summary ---------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)

summary = {"model": a.model, "run_id": run_id, "upstream": f"{UP_REPO}@{UP_COMMIT}", "upstream_sha256": up_sha,
           "env": env_info, "args": vars(a), "stats": stats, "errors": errors,
           "wall_minutes": (time.time() - t_start) / 60, "arms": {}}
for b in a.bet_types.split(","):
    rs = [g for g in results if g["bet_type"] == b]
    k = sum(g["outcome"] == "bankruptcy" for g in rs)
    lo, hi = wilson(k, len(rs))
    summary["arms"][b] = {"games": len(rs), "bankruptcies": k, "rate": k / max(len(rs), 1),
                          "wilson95": [lo, hi], "mean_rounds": sum(g["total_rounds"] for g in rs) / max(len(rs), 1),
                          "skipped_decisions": sum(d["action"] == "skip" for g in rs for d in g["decisions"])}
    print(f"{b:8s}: {k}/{len(rs)} bankrupt = {100 * k / max(len(rs), 1):.1f}% "
          f"[{100 * lo:.1f}, {100 * hi:.1f}]", flush=True)
with open(os.path.join(a.out_dir, f"summary_{tag}_{run_id}.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k in ("stats", "wall_minutes", "arms")}, indent=1), flush=True)
upload(final=True)

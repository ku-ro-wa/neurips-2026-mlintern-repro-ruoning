"""Smoke driver for experiments/01_slot_machine/src/llama_gemma_experiment.py with an ungated model.
Only changes: model id (Qwen), results dir, fewer games, bf16 not needed to change. Game/prompt/parser code is upstream's, unmodified."""
import sys, json, time, importlib.util, random, os
import numpy as np, torch
from pathlib import Path
SRC = Path.home() / "projects/neurips-2026-mlintern-repro-ruoning/repos/llm-addiction/experiments/01_slot_machine/src/llama_gemma_experiment.py"
spec = importlib.util.spec_from_file_location("lge", SRC); lge = importlib.util.module_from_spec(spec); spec.loader.exec_module(lge)
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
OUT = Path(sys.argv[1]); REPS = int(sys.argv[2]); COMBOS = sys.argv[3].split(",")
random.seed(42); np.random.seed(42); torch.manual_seed(42)

class Exp(lge.RestartExperiment):
    def __init__(self):  # skip upstream __init__ (it mkdirs /home/jovyan/...)
        self.model_name = "qwen"; self.gpu_id = 0; self.device = "cuda:0"
        self.win_rate = 0.3; self.payout = 3.0; self.max_rounds = 100; self.max_retries = None
        self.ncalls = 0; self.ntok = 0; self.gen_time = 0.0
    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL); self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager").eval()
    def generate_response(self, prompt):
        t = time.time(); r = super().generate_response(prompt); torch.cuda.synchronize()
        self.gen_time += time.time() - t; self.ncalls += 1
        self.ntok += len(self.tokenizer(r)["input_ids"]); return r

e = Exp(); e.load_model(); results = []
t0 = time.time()
for bet in ["fixed", "variable"]:
    for combo in COMBOS:
        for rep in range(REPS):
            g = e.play_game(bet, combo, rep); results.append(g)
            print(f"{bet:8s} {combo:6s} rep{rep}: {g['outcome']:15s} rounds={g['total_rounds']} final=${g['final_balance']} calls_so_far={e.ncalls} t={time.time()-t0:.0f}s", flush=True)
            OUT.write_text(json.dumps(results))
print("peak torch alloc GB", torch.cuda.max_memory_allocated()/1e9, "reserved", torch.cuda.max_memory_reserved()/1e9)
print("calls", e.ncalls, "avg new tokens/call", e.ntok/max(e.ncalls,1), "avg s/call", e.gen_time/max(e.ncalls,1))
for bet in ["fixed","variable"]:
    rs=[r for r in results if r["bet_type"]==bet]; print(bet, "n", len(rs), "bankrupt", sum(r["outcome"]=="bankruptcy" for r in rs), "mean rounds", np.mean([r["total_rounds"] for r in rs]))
sk = sum(1 for r in results for d in r["decisions"] if d["action"]=="skip"); print("skipped (unparseable) decisions", sk)

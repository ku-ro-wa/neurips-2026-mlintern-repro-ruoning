"""Wrapper around run_embed.main limiting WiT to the first N samples (env SENS_N). Sets seed for reproducibility."""
import os, sys, torch
sys.path.insert(0, os.getcwd())
import src.utils.embed as E
N = int(os.environ.get("SENS_N", "1024"))
torch.manual_seed(int(os.environ.get("SENS_SEED", "0")))
orig = E.load_dataset_by_name
def patched(name, hf_token=None):
    d = orig(name, hf_token=hf_token)
    d["data"] = d["data"].select(range(N))
    return d
E.load_dataset_by_name = patched
E.main()

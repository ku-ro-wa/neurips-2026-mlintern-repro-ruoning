# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.7.1", "transformers==4.52.4", "accelerate==1.7.0"]
# ///
"""Measure the upstream Qwen3-32B extraction path, not alignment."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from huggingface_hub import snapshot_download

MODEL = "Qwen/Qwen3-32B"
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
UPSTREAM = "d0c6c0ad11e126b53ae2f0fdfc9d86cb9569d681"
PROMPTS = (
    "Imagine: {caption}",
    "Imagine what it would look like to see: {caption}",
    "Imagine what it would sound like to hear: {caption}",
)
CAPTIONS = (
    "A red bicycle leans against a stone wall.",
    "A row of wooden boats floats near a dock under a cloudy sky.",
)


def main():
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 72 * 10**9:
        raise SystemExit("Expected one GPU with at least 72 GB free; refusing to download weights.")
    print(torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as tmp:
        repo = Path(tmp) / "sensory"
        subprocess.run(["git", "clone", "--quiet", "https://github.com/sophicle/sensory.git", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", "--detach", UPSTREAM], check=True)
        sys.path.insert(0, str(repo))
        from src.models.qwen import QwenEmbeddingExtractor

        start = perf_counter()
        model_dir = snapshot_download(
            MODEL, revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
        )
        print(f"download_seconds={perf_counter() - start:.2f}", flush=True)
        start = perf_counter()
        extractor = QwenEmbeddingExtractor(model_dir)
        print(f"load_seconds={perf_counter() - start:.2f}", flush=True)
        device_map = extractor.model.hf_device_map
        if not all(str(device) in {"0", "cuda:0"} for device in device_map.values()):
            raise SystemExit(f"Model did not fit entirely on GPU: {device_map}")

        torch.manual_seed(42)
        for index, caption in enumerate(CAPTIONS):
            for prompt_index, template in enumerate(PROMPTS):
                messages = [{"role": "user", "content": template.format(caption=caption)}]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                embedding = extractor.generate_text_with_hidden_states(messages, max_new_tokens=128)
                torch.cuda.synchronize()
                print(
                    f"caption={index} prompt={prompt_index} seconds={perf_counter() - start:.2f} "
                    f"reserved_GiB={torch.cuda.max_memory_reserved() / 2**30:.2f} "
                    f"shape={tuple(embedding.shape)}",
                    flush=True,
                )
                del embedding


if __name__ == "__main__":
    main()

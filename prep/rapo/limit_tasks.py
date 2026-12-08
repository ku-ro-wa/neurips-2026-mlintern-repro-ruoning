"""Run the RaPO CIL entrypoint unchanged, optionally stopping after the first N tasks.

Upstream (LMMMEng/RaPO @ b6f76fe) has no CLI flag to limit the number of tasks. Rather than
editing upstream code, this wrapper monkeypatches `image_cls_cil._chunk_classes` (called by
`image_cls_cil_rapo._run_cil` via the module attribute at call time) so it returns only the
first RAPO_MAX_TASKS class splits. The full class order is still built from
--class_order_seed exactly as upstream, so tasks 1..N are identical to a full run's tasks 1..N.

Usage (from the RaPO repo root, PYTHONPATH=repo root):
    RAPO_MAX_TASKS=2 python /path/to/limit_tasks.py <same args as image_cls_cil_rapo>
RAPO_MAX_TASKS unset or 0 -> no limit (full run).
"""

import os
import sys
import time

import examples.baselines.img_cls_cil.image_cls_cil as base
import examples.baselines.img_cls_cil.image_cls_cil_rapo as rapo

MAX_TASKS = int(os.environ.get("RAPO_MAX_TASKS", "0") or 0)

if MAX_TASKS > 0:
    _orig_chunk = base._chunk_classes

    def _limited_chunk(*args, **kwargs):
        splits = _orig_chunk(*args, **kwargs)
        print(f"[probe] RAPO_MAX_TASKS={MAX_TASKS}: running {min(MAX_TASKS, len(splits))} of {len(splits)} tasks", flush=True)
        return splits[:MAX_TASKS]

    base._chunk_classes = _limited_chunk

if __name__ == "__main__":
    sys.argv[0] = rapo.__file__
    t0 = time.time()
    import torch

    torch.cuda.empty_cache()
    rapo.main()
    print(f"[probe] driver wall time {time.time() - t0:.1f}s", flush=True)

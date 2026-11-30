# Live claim catalog check — 2026-11-30

Checked the [organizer Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers) against `PREP_PLAN.md` §2. All five selected papers are present. No changes to the running queue or experiment criteria.

| Paper | What the live card asks for | What our runs cover |
|---|---|---|
| [KGO](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2611.04760) | Task text says train KGO **and** K2VAE on the same splits, four horizons and five seeds. Falsification text still compares with the published K2VAE numbers. | 20 KGO runs against the published baseline, plus an A10G spot check. No matched K2VAE rerun. |
| [Truth compression](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2603.11749) | Four seeds at 86M, random vs. coherent and length-matched; claim still includes the smaller model numbers. | All covered. |
| [DP-LoRA](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2510.01137) | Five runs per arm at steps 200/400; logical batch 2,000 and matched settings. | Queue targets this scope with a smaller physical batch and more accumulation to fit the 3080. |
| [CFGRL](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2505.23458) | The [add-on card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/blob/main/data/x/p/2505.23458.json) says evaluate the **same** flat flow policy at guidance weights 3 and 1, retain Gaussian GCBC. It cites v2 Table 2. | The queue reproduces the table's CFGRL vs. separately trained Flow GCBC comparison on both mazes and Gaussian GCBC on pointmaze. In the pinned code, CFGRL trains with 10% goal dropout; Flow GCBC does not. A same-checkpoint w=1 ablation is therefore an additional test, not a relabeling of Flow GCBC. It can use the saved CFGRL checkpoints without retraining. |
| [Gambling](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2509.22818) | Headline covers six models; falsification text refers to an individual rerun model. | Independent full-size Llama and Gemma reruns only. The six-model audit uses the authors’ released outputs and is not an independent rerun. |

## Office hours — Dec 1, 09:00 PT / Dec 2, 01:00 UTC+8

Time from the user’s announcement. Send questions asynchronously if attending live is inconvenient:

1. **CFGRL:** Does reproducing the published Table 2 comparison against a separately trained Flow GCBC baseline count, or do you also want a paired w=1 vs. w=3 evaluation of the same CFGRL checkpoints? Is Gaussian GCBC needed on both mazes?
2. **KGO:** Is comparing the four-horizon, five-seed KGO rerun against published K2VAE sufficient, as the falsification text suggests, or must K2VAE also be retrained?
3. **Gambling:** Can we submit a scoped two-model reproduction with full runs for Llama and Gemma plus a six-model audit, without claiming an independent replication of all six models?

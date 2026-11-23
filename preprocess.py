from datasets import load_dataset

ds = load_dataset("Neurips-2026-MLIntern-Repro/papers", split="train").remove_columns(["image"])
df = ds.to_pandas()
df = df[df.difficulty != "harder"]
df[["arxiv_id","title","claim","metric","presentation"]].to_csv("cands.csv", index=False)

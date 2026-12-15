import os
import sys

import pandas as pd

base = "/content/drive/MyDrive/text-summarization-project"
sys.path.append(os.path.join(base, "src"))
from evaluation import mean_rouge, unsupported_terms

df = pd.read_csv(os.path.join(base, "results", "generated_summaries", "all_methods.csv"))
for col in ["article", "reference", "generated"]:
    df[col] = df[col].fillna("")

rows = []
for method, g in df.groupby("method"):
    avg = mean_rouge(g["generated"], g["reference"])
    flagged = [len(unsupported_terms(p, a)) > 0 for p, a in zip(g["generated"], g["article"])]
    rows.append({"method": method, **avg, "auto_flag_rate": round(sum(flagged) / len(flagged), 3)})

out = pd.DataFrame(rows).sort_values("rougeL", ascending=False)
path = os.path.join(base, "results", "rouge_scores", "rouge_by_method.csv")
os.makedirs(os.path.dirname(path), exist_ok=True)
out.to_csv(path, index=False)
print(out.to_string(index=False))
print("Saved to", path)

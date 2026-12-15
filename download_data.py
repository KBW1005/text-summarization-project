

from datasets import load_dataset
import pandas as pd

# Load news dataset in streaming mode
dataset = load_dataset(
    "abisee/cnn_dailymail",
    "3.0.0",
    split="train",
    streaming=True
)

articles = []

for i, item in enumerate(dataset):
    articles.append({
        "id": i + 1,
        "article": item["article"],
        "reference_summary": item["highlights"]
    })

    if len(articles) == 100:
        break

df = pd.DataFrame(articles)

df.to_csv(
    "data/raw/articles.csv",
    index=False
)

print("Dataset downloaded successfully!")
print("Total articles:", len(df))
print(df.head())

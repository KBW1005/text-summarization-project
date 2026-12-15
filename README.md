# Text Summarization Project

This project compares extractive and abstractive methods for summarizing news articles, using the CNN/DailyMail dataset. It evaluates each method with ROUGE, a human rating of 15 samples, a hallucination check, and a latency test.

## Methods

- **Lead-3 (extractive baseline):** the first three sentences of the article.
- **TextRank (extractive):** keeps the three most central sentences, ranked with TF-IDF similarity and PageRank.
- **DistilBART, BART-large, and Pegasus (abstractive):** pre-trained Hugging Face models. Long articles are split into overlapping token chunks, summarized, and merged.

## Project structure

```
data/            Raw and processed data, references (not tracked by Git)
notebooks/       Experiment notebook (summarization_experiment.ipynb)
results/         Generated summaries and scores (not tracked by Git)
src/
  preprocessing.py   Boilerplate and duplicate removal, sentence splitting
  extractive.py      Lead-3 and TextRank
  abstractive.py     Model loading, chunk-and-merge summarization
  evaluation.py      ROUGE scores, hallucination check
app.py               Streamlit demo
download_data.py     Downloads the CNN/DailyMail dataset
evaluate_models.py   Computes ROUGE per method from the saved summaries
evaluation_report.md Results, success checks, and recommendation
```

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing the results

1. Run `download_data.py` to fetch the dataset into `data/raw/`.
2. Open `notebooks/summarization_experiment.ipynb` in Google Colab with a T4 GPU runtime.
3. Run the cells in order: imports, corpus, tuning, test evaluation.
4. Run `evaluate_models.py` to produce `results/rouge_scores/rouge_by_method.csv`.

The notebook saves all generated summaries to `results/`, which Git ignores.

## Running the demo

```bash
streamlit run app.py
```

The first run downloads the selected model, which can take several minutes. BART-large and Pegasus are large, so a GPU is recommended. Lead-3 and TextRank run on any machine.

## Results summary

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| BART-large | 0.4411 | 0.2213 | 0.3236 |
| DistilBART | 0.4417 | 0.2121 | 0.3136 |
| Pegasus | 0.4263 | 0.2048 | 0.3067 |
| Lead-3 | 0.3994 | 0.1753 | 0.2582 |
| TextRank | 0.3131 | 0.1169 | 0.2000 |

BART-large beats the lead-3 baseline by 6.5 ROUGE-L points. In a single-rater human check of 15 summaries, none contained an unsupported fact. Full details and limitations are in `evaluation_report.md`.

## Limitations

- CNN/DailyMail is news, not public policy, so results may not transfer.
- The human rating used one rater.
- Hyperparameters were tuned with DistilBART and reused for the other models.
- Latency on the T4 GPU and CPU must be checked and reported in `evaluation_report.md`.

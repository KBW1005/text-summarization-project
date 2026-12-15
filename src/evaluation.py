import re
import pandas as pd
from rouge_score import rouge_scorer

_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def rouge_scores(predictions, references):
    """Per-row ROUGE scores plus their averages."""
    rows = []
    for pred, ref in zip(predictions, references):
        s = _scorer.score(ref, pred)
        rows.append({m: round(s[m].fmeasure, 4) for m in s})
    df = pd.DataFrame(rows)
    return df, df.mean().round(4).to_dict()


def mean_rouge(preds, refs):
    """Average ROUGE-1, ROUGE-2 and ROUGE-L F-measures."""
    _, avg = rouge_scores(preds, refs)
    return avg


def unsupported_terms(summary, article):
    """Numbers and capitalized names in the summary that do not appear in the article."""
    a = str(article).lower()
    terms = re.findall(r"\b\d[\d,.%]*\b|\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", str(summary))
    return [t for t in terms if t.lower() not in a]

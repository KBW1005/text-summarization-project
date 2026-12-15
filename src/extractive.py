import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import split_sents


def lead3(text, n=3):
    """Baseline: first n sentences."""
    return " ".join(split_sents(text)[:n])


def textrank(text, n=3):
    """TextRank: keep the n most central sentences, in original order."""
    sents = split_sents(text)
    if len(sents) <= n:
        return " ".join(sents)
    X = TfidfVectorizer().fit_transform(sents)
    sim = (X * X.T).toarray()
    np.fill_diagonal(sim, 0)
    scores = nx.pagerank(nx.from_numpy_array(sim))
    top = sorted(sorted(scores, key=scores.get, reverse=True)[:n])
    return " ".join(sents[i] for i in top)

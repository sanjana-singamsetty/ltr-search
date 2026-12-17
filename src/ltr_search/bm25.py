"""BM25 over separate title and body fields with sparse matrices (no search server needed)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(s: str) -> list[str]:
    toks = [t for t in TOKEN.findall(s.lower()) if t not in ENGLISH_STOP_WORDS]
    return [_stem(t) for t in toks]


def _stem(t: str) -> str:
    """Tiny suffix stripper (plural / -ing / -ed), enough to merge 'statins'/'statin'."""
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


@dataclass
class FieldIndex:
    tf: sp.csr_matrix  # docs x vocab term counts
    dl: np.ndarray
    avgdl: float
    idf: np.ndarray


@dataclass
class BM25Index:
    vocab: dict
    title: FieldIndex
    body: FieldIndex
    n_docs: int

    def qvec(self, q: str) -> np.ndarray:
        ids = [self.vocab[t] for t in tokenize(q) if t in self.vocab]
        return np.unique(np.array(ids, dtype=np.int64))

    def field_scores(self, f: FieldIndex, terms: np.ndarray, k1: float, b: float) -> np.ndarray:
        if len(terms) == 0:
            return np.zeros(self.n_docs)
        tf = f.tf[:, terms].toarray()
        denom = tf + k1 * (1 - b + b * f.dl[:, None] / f.avgdl)
        return ((tf * (k1 + 1)) / np.maximum(denom, 1e-9) * f.idf[terms][None, :]).sum(axis=1)

    def score(self, q: str, w_title: float = 1.0, w_body: float = 1.0, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        t = self.qvec(q)
        return w_title * self.field_scores(self.title, t, k1, b) + w_body * self.field_scores(self.body, t, k1, b)


def _field(cv: CountVectorizer, texts) -> FieldIndex:
    tf = cv.transform(texts).tocsr().astype(np.float32)
    dl = np.asarray(tf.sum(axis=1)).ravel()
    df = np.asarray((tf > 0).sum(axis=0)).ravel()
    n = tf.shape[0]
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    return FieldIndex(tf, dl, float(dl.mean() or 1.0), idf)


def build(docs) -> BM25Index:
    cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    cv.fit(list(docs["title"]) + list(docs["text"]))
    return BM25Index(cv.vocabulary_, _field(cv, docs["title"]), _field(cv, docs["text"]), len(docs))

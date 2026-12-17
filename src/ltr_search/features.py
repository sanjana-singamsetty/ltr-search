"""Query-document features for the reranker. All computed from the query text and the document only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .bm25 import BM25Index, tokenize

FEATURES = [
    "bm25_title", "bm25_body", "bm25_combined", "bm25_rank", "title_coverage", "body_coverage",
    "idf_coverage_body", "query_in_title", "title_len", "body_len", "tfidf_cos_title", "tfidf_cos_body",
    "char_cos", "n_query_terms",
]


@dataclass
class Featurizer:
    index: BM25Index
    params: dict  # tuned BM25: w_title, w_body, k1, b
    word: TfidfVectorizer
    char: TfidfVectorizer
    T_title: object
    T_body: object
    C_doc: object
    titles: list
    title_len: np.ndarray
    body_len: np.ndarray

    def retrieve(self, q: str, k: int = 100):
        s = self.index.score(q, **self.params)
        top = np.argsort(-s, kind="stable")[:k]
        return top, s[top]

    def features(self, q: str, cand: np.ndarray, comb: np.ndarray) -> np.ndarray:
        p = self.params
        terms = self.index.qvec(q)
        bt = self.index.field_scores(self.index.title, terms, p["k1"], p["b"])[cand] if len(terms) else np.zeros(len(cand))
        bb = self.index.field_scores(self.index.body, terms, p["k1"], p["b"])[cand] if len(terms) else np.zeros(len(cand))
        if len(terms):
            ht = (self.index.title.tf[cand][:, terms] > 0).toarray()
            hb = (self.index.body.tf[cand][:, terms] > 0).toarray()
            idf = self.index.body.idf[terms]
            cov_t, cov_b = ht.mean(axis=1), hb.mean(axis=1)
            idf_cov = (hb * idf).sum(axis=1) / max(idf.sum(), 1e-9)
        else:
            cov_t = cov_b = idf_cov = np.zeros(len(cand))
        ql = q.lower().strip()
        in_title = np.array([1.0 if ql and ql in self.titles[i].lower() else 0.0 for i in cand])
        qw = self.word.transform([q])
        qc = self.char.transform([q])
        cos_t = (self.T_title[cand] @ qw.T).toarray().ravel()
        cos_b = (self.T_body[cand] @ qw.T).toarray().ravel()
        cos_c = (self.C_doc[cand] @ qc.T).toarray().ravel()
        return np.column_stack([
            bt, bb, comb, np.arange(len(cand)), cov_t, cov_b, idf_cov, in_title,
            self.title_len[cand], self.body_len[cand], cos_t, cos_b, cos_c, np.full(len(cand), len(terms)),
        ]).astype(np.float32)


def build_featurizer(docs, index: BM25Index, params: dict) -> Featurizer:
    word = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
    word.fit(list(docs["title"]) + list(docs["text"]))
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    full = (docs["title"] + " " + docs["text"]).tolist()
    char.fit(full)
    return Featurizer(index, params, word, char, word.transform(docs["title"]), word.transform(docs["text"]),
                      char.transform(full), docs["title"].tolist(),
                      np.asarray(index.title.dl, dtype=np.float32), np.asarray(index.body.dl, dtype=np.float32))

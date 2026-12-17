import pandas as pd

from ltr_search.bm25 import build, tokenize
from ltr_search.metrics import mrr, ndcg_at_k


def test_ndcg_and_mrr():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], rel) == 1.0
    assert ndcg_at_k(["c", "b", "a"], rel) < 1.0
    assert mrr(["c", "b"], rel) == 0.5


def test_bm25_prefers_matching_title():
    docs = pd.DataFrame({"doc_id": ["1", "2"], "title": ["statin therapy and cancer", "vitamin d"],
                         "text": ["about statins", "sunlight and bones"]})
    idx = build(docs)
    s = idx.score("statins cancer")
    assert s[0] > s[1]
    assert tokenize("Statins") == tokenize("statin")

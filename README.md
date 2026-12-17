# ltr-search: learning to rank on top of BM25

A small search engine over NFCorpus (BEIR: 3,633 medical abstracts, human graded relevance)
with BM25 tuned on dev queries, a LightGBM LambdaRank reranker over 14 lexical features, and an off-the-shelf
MiniLM cross-encoder (22M params, ONNX, no torch) used zero-shot and as an extra ranker feature. Train/dev/test are
NFCorpus's own query splits; the test queries are scored once.

## Results (323 test queries, from `reports/REPORT.md`)

| System | NDCG@10 | MRR | lift vs tuned BM25 |
|---|---|---|---|
| BM25 tuned on dev | 0.3273 | 0.5272 | – |
| LambdaRank, lexical features | 0.3333 | 0.5370 | +1.8% |
| MiniLM cross-encoder, zero-shot | 0.3385 | 0.5724 | +3.4% |
| LambdaRank + cross-encoder feature | 0.3396 | 0.5590 | +3.8% |

- The ≥ +10% NDCG@10 target is **not** met; the LambdaRank lift's 95% CI is [-1.0%, +4.5%].
- LambdaRank reranks 100 candidates in 2.5 ms (target ≤ 50 ms, pass); the cross-encoder needs
  1399 ms on a laptop CPU.
- The cross-encoder rows were trained on 244 of the 2,590 train queries (scoring all of them takes about an
  hour); the report includes the same-subset LambdaRank row for a fair comparison.
- Not done from the TODO: own relevance labels and LLM pre-labels with kappa (human NFCorpus labels stand in).

## Install and run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q
.venv/bin/ltr all     # download NFCorpus (2.4 MB) + cross-encoder (91 MB) -> BM25 tuning -> LambdaRank -> cross-encoder -> ONNX -> report
```

Cross-encoder scores are cached in `data/cache/ce/`; uncached train queries are skipped, so a first run uses the
cached subset only. Demo: `cd space && python3 -m http.server` (pick a query, compare the BM25 and LambdaRank orders).


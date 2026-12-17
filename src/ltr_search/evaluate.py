"""BM25 tuning (dev), LambdaRank training (train) and tuning (dev), one held-out test evaluation."""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from .bm25 import build
from .data import download, load
from .features import FEATURES, build_featurizer
from .metrics import mrr, ndcg_at_k, recall_at_k

K = 100
BM25_GRID = {"w_title": [0.0, 0.5, 1.0, 2.0, 3.0], "k1": [0.9, 1.2, 1.5, 2.0], "b": [0.3, 0.5, 0.75, 0.9]}
LTR_GRID = [{"num_leaves": nl, "min_child_samples": mc} for nl in (7, 15, 31) for mc in (20, 100)]


def _queries(qrels, queries, split):
    return [q for q in qrels[split] if q in queries and any(v > 0 for v in qrels[split][q].values())]


def eval_rankings(rankings: dict, rel: dict) -> dict:
    n = [ndcg_at_k(r, rel[q]) for q, r in rankings.items()]
    m = [mrr(r, rel[q]) for q, r in rankings.items()]
    return {"ndcg@10": float(np.mean(n)), "mrr": float(np.mean(m)), "n_queries": len(n), "per_query_ndcg": dict(zip(rankings, n))}


def tune_bm25(index, docs, queries, qrels, log=print):
    ids = docs["doc_id"].to_numpy()
    dev = _queries(qrels, queries, "dev")
    grid = []
    for wt, k1, b in itertools.product(*BM25_GRID.values()):
        p = {"w_title": wt, "w_body": 1.0, "k1": k1, "b": b}
        r = {q: list(ids[np.argsort(-index.score(queries[q], **p), kind="stable")[:K]]) for q in dev}
        e = eval_rankings(r, qrels["dev"])
        grid.append({**p, "dev_ndcg@10": e["ndcg@10"]})
    best = max(grid, key=lambda g: g["dev_ndcg@10"])
    log(f"BM25 tuned on dev: {best}")
    return {k: best[k] for k in ("w_title", "w_body", "k1", "b")}, grid


def build_set(fz, ids, queries, rels, qs):
    X, y, groups, cands = [], [], [], {}
    for q in qs:
        cand, comb = fz.retrieve(queries[q], K)
        X.append(fz.features(queries[q], cand, comb))
        y.append(np.array([rels[q].get(ids[i], 0) for i in cand]))
        groups.append(len(cand))
        cands[q] = cand
    return np.vstack(X), np.concatenate(y), groups, cands


def rerank(model, X, groups, cands, ids):
    out, o = {}, 0
    s = model.predict(X)
    for (q, cand), g in zip(cands.items(), groups):
        order = np.argsort(-s[o:o + g], kind="stable")
        out[q] = list(ids[cand[order]])
        o += g
    return out


def run(raw: Path, results: Path, log=print):
    from lightgbm import LGBMRanker

    t0 = time.time()
    docs, queries, qrels = load(download(raw))
    ids = docs["doc_id"].to_numpy()
    index = build(docs)
    default = {"w_title": 1.0, "w_body": 1.0, "k1": 1.2, "b": 0.75}
    params, bm_grid = tune_bm25(index, docs, queries, qrels, log)
    fz = build_featurizer(docs, index, params)
    sets = {s: build_set(fz, ids, queries, qrels[s], _queries(qrels, queries, s)) for s in ("train", "dev", "test")}
    log(f"feature sets built {time.time() - t0:.0f}s: " + ", ".join(f"{s} {len(v[2])} queries" for s, v in sets.items()))

    Xtr, ytr, gtr, _ = sets["train"]
    Xdv, ydv, gdv, cdv = sets["dev"]
    grid, best = [], None
    for g in LTR_GRID:
        m = LGBMRanker(objective="lambdarank", n_estimators=1000, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, random_state=0, verbose=-1, **g)
        from lightgbm import early_stopping

        m.fit(Xtr, ytr, group=gtr, eval_set=[(Xdv, ydv)], eval_group=[gdv], eval_at=[10],
              callbacks=[early_stopping(50, verbose=False)])
        e = eval_rankings(rerank(m, Xdv, gdv, cdv, ids), qrels["dev"])["ndcg@10"]
        grid.append({**g, "best_iteration": int(m.best_iteration_), "dev_ndcg@10": e})
        log(f"  LTR {g} iters {m.best_iteration_} dev ndcg@10 {e:.4f}")
        if best is None or e > best[0]:
            best = (e, g, m)
    _, g_best, model = best

    Xte, yte, gte, cte = sets["test"]
    test_q = list(cte)
    bm_default = {q: list(ids[np.argsort(-index.score(queries[q], **default), kind="stable")[:K]]) for q in test_q}
    bm_tuned = {q: list(ids[c]) for q, c in cte.items()}
    ltr = rerank(model, Xte, gte, cte, ids)
    res = {
        "corpus": {"docs": int(len(docs)), "queries": {s: len(sets[s][2]) for s in sets}},
        "bm25": {"default": default, "tuned": params, "grid_dev": bm_grid},
        "ltr": {"chosen": g_best, "grid_dev": grid, "features": FEATURES,
                "importance_gain": dict(zip(FEATURES, map(float, model.booster_.feature_importance("gain"))))},
        "test": {"bm25_default": eval_rankings(bm_default, qrels["test"]), "bm25_tuned": eval_rankings(bm_tuned, qrels["test"]),
                 "lambdarank": eval_rankings(ltr, qrels["test"])},
        "recall@100_test": float(np.mean([recall_at_k(bm_tuned[q], qrels["test"][q]) for q in test_q])),
    }
    b, l = res["test"]["bm25_tuned"]["ndcg@10"], res["test"]["lambdarank"]["ndcg@10"]
    res["lift_ndcg@10_pct"] = 100 * (l - b) / b
    # paired bootstrap over test queries for the lift
    rnd = np.random.default_rng(0)
    pb = np.array([res["test"]["bm25_tuned"]["per_query_ndcg"][q] for q in test_q])
    pl = np.array([res["test"]["lambdarank"]["per_query_ndcg"][q] for q in test_q])
    boots = []
    for _ in range(2000):
        i = rnd.integers(0, len(test_q), len(test_q))
        boots.append(100 * (pl[i].mean() - pb[i].mean()) / pb[i].mean())
    res["lift_ci95_pct"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    res["queries_better_worse_same"] = [int((pl > pb).sum()), int((pl < pb).sum()), int((pl == pb).sum())]
    # latency: features + model for 100 candidates (retrieval excluded), single thread
    model.set_params(n_jobs=1)
    lat = []
    for q in test_q[:200]:
        cand, comb = fz.retrieve(queries[q], K)
        t = time.perf_counter()
        s = model.predict(fz.features(queries[q], cand, comb))
        np.argsort(-s)
        lat.append(1000 * (time.perf_counter() - t))
    res["latency_ms_100_candidates"] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "n": len(lat)}
    # examples: biggest gain and biggest loss
    d = pl - pb
    ex = []
    for tag, j in (("gain", int(np.argmax(d))), ("loss", int(np.argmin(d)))):
        q = test_q[j]
        title = dict(zip(ids, docs["title"]))
        ex.append({"kind": tag, "query": queries[q], "ndcg_bm25": float(pb[j]), "ndcg_ltr": float(pl[j]),
                   "bm25_top5": [(title[x], qrels["test"][q].get(x, 0)) for x in bm_tuned[q][:5]],
                   "ltr_top5": [(title[x], qrels["test"][q].get(x, 0)) for x in ltr[q][:5]]})
    res["examples"] = ex
    # ---- cross-encoder: zero-shot reranker, and as one extra LambdaRank feature
    ce_res = cross_encoder_stage(fz, ids, queries, qrels, sets, docs, log)
    if ce_res:
        res["cross_encoder"] = ce_res
    res["runtime_sec"] = round(time.time() - t0, 1)
    results.mkdir(parents=True, exist_ok=True)
    slim = json.loads(json.dumps(res, default=float))
    for k in slim["test"]:
        slim["test"][k].pop("per_query_ndcg")
    for k in slim.get("cross_encoder", {}).get("test", {}):
        slim["cross_encoder"]["test"][k].pop("per_query_ndcg", None)
    (results / "results.json").write_text(json.dumps(slim, indent=1))
    log(json.dumps({k: slim[k] for k in ("test", "lift_ndcg@10_pct", "lift_ci95_pct", "latency_ms_100_candidates", "queries_better_worse_same")}, indent=1))
    return res, model, fz, sets, docs, queries, qrels


CE_DIR = Path("data/models/ms-marco-MiniLM-L6-v2")
CE_CACHE = Path("data/cache/ce")


def cross_encoder_stage(fz, ids, queries, qrels, sets, docs, log=print, max_train_queries=None):
    """Zero-shot MiniLM cross-encoder over the same 100 BM25 candidates, and LambdaRank with the cross-encoder
    score as an extra feature. Train queries without cached scores are scored now unless max_train_queries
    limits them; the train subset used is recorded."""
    from lightgbm import LGBMRanker, early_stopping

    from .cross_encoder import CrossEncoder, cached_scores, fetch

    ce = CrossEncoder(fetch(CE_DIR))
    texts = (docs["title"] + ". " + docs["text"]).tolist()

    def ce_for(split, limit=None):
        X, y, g, cands = sets[split]
        qs = list(cands)
        if limit is not None:
            qs = [q for q in qs if (CE_CACHE / f"{q}.npz").exists()][:limit]
        cols, keep = [], []
        o = 0
        offsets = {}
        for q, gg in zip(cands, g):
            offsets[q] = (o, gg)
            o += gg
        for q in qs:
            a, gg = offsets[q]
            keep.append(np.arange(a, a + gg))
            cols.append(cached_scores(ce, CE_CACHE, q, queries[q], cands[q], texts))
        idx = np.concatenate(keep)
        return X[idx], y[idx], [offsets[q][1] for q in qs], {q: cands[q] for q in qs}, np.concatenate(cols)

    Xte, yte, gte, cte, ste = ce_for("test")
    Xdv, ydv, gdv, cdv, sdv = ce_for("dev")
    cached_train = [q for q in sets["train"][3] if (CE_CACHE / f"{q}.npz").exists()]
    n_tr = len(cached_train) if max_train_queries is None else min(max_train_queries, len(cached_train))
    Xtr, ytr, gtr, ctr, s_tr = ce_for("train", limit=n_tr)
    log(f"cross-encoder: {len(ctr)} train queries with scores")

    def rank_by(scores, cands, groups):
        out, o = {}, 0
        for (q, cand), g in zip(cands.items(), groups):
            out[q] = list(ids[cand[np.argsort(-scores[o:o + g], kind="stable")]])
            o += g
        return out

    res = {"model": "cross-encoder/ms-marco-MiniLM-L6-v2 (ONNX, 22M params, zero-shot)", "train_queries_used": len(ctr), "test": {}}
    res["test"]["cross_encoder_zero_shot"] = eval_rankings(rank_by(ste, cte, gte), qrels["test"])
    for tag, add in (("lambdarank_same_subset", False), ("lambdarank_plus_ce", True)):
        A = (lambda X, s: np.column_stack([X, s])) if add else (lambda X, s: X)
        m = LGBMRanker(objective="lambdarank", n_estimators=1000, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
        m.fit(A(Xtr, s_tr), ytr, group=gtr, eval_set=[(A(Xdv, sdv), ydv)], eval_group=[gdv], eval_at=[10],
              callbacks=[early_stopping(50, verbose=False)])
        res["test"][tag] = eval_rankings(rank_by(m.predict(A(Xte, ste)), cte, gte), qrels["test"])
        res[f"{tag}_dev_ndcg@10"] = eval_rankings(rank_by(m.predict(A(Xdv, sdv)), cdv, gdv), qrels["dev"])["ndcg@10"]
    # latency of the cross-encoder for 100 candidates (single query, all cores)
    lat = []
    for q in list(cte)[:20]:
        t = time.perf_counter()
        ce.score(queries[q], [texts[i] for i in cte[q]])
        lat.append(1000 * (time.perf_counter() - t))
    res["ce_latency_ms_100_candidates"] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "n": len(lat)}
    for k, v in res["test"].items():
        log(f"  {k}: ndcg@10 {v['ndcg@10']:.4f} mrr {v['mrr']:.4f}")
    return res

"""NFCorpus (BEIR): 3.6k medical documents (title + abstract), natural-language queries with graded human
relevance (1 = relevant, 2 = highly relevant) and fixed train / dev / test query splits."""
from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"


def download(raw: Path) -> Path:
    root = raw / "nfcorpus"
    if (root / "corpus.jsonl").exists():
        return root
    raw.mkdir(parents=True, exist_ok=True)
    z = raw / "nfcorpus.zip"
    if not z.exists():
        urllib.request.urlretrieve(URL, z)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(raw)
    return root


def load(root: Path):
    docs = pd.read_json(root / "corpus.jsonl", lines=True)[["_id", "title", "text"]].rename(columns={"_id": "doc_id"})
    docs["title"] = docs["title"].fillna("")
    docs["text"] = docs["text"].fillna("")
    queries = {}
    with open(root / "queries.jsonl") as fh:
        for line in fh:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]
    qrels = {}
    for split in ("train", "dev", "test"):
        df = pd.read_csv(root / "qrels" / f"{split}.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
        rel: dict[str, dict[str, int]] = {}
        for q, d, s in df.itertuples(index=False):
            rel.setdefault(q, {})[d] = int(s)
        qrels[split] = rel
    return docs, queries, qrels

"""Off-the-shelf cross-encoder (cross-encoder/ms-marco-MiniLM-L6-v2, 22M params, ONNX) as a zero-shot
reranker and as one extra feature for LambdaRank. Runs with onnxruntime + tokenizers, no torch.
Scores are cached per query in data/cache/ce/ so the 3k-query feature build runs once."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}
MAX_LEN = 160


def fetch(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        if not (dest / name).exists():
            urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}", dest / name)
    return dest


class CrossEncoder:
    def __init__(self, model_dir: Path, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(MAX_LEN)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]

    def score(self, q: str, passages: list[str], batch: int = 50) -> np.ndarray:
        out = []
        for i in range(0, len(passages), batch):
            enc = self.tok.encode_batch([(q, p) for p in passages[i:i + batch]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                    "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
            out.append(self.sess.run(None, {k: feed[k] for k in self.inputs})[0][:, 0])
        return np.concatenate(out) if out else np.zeros(0)


def cached_scores(ce: CrossEncoder, cache: Path, qid: str, q: str, cand: np.ndarray, texts: list[str]) -> np.ndarray:
    p = cache / f"{qid}.npz"
    if p.exists():
        d = np.load(p)
        if np.array_equal(d["cand"], cand):
            return d["s"]
    s = ce.score(q, [texts[i] for i in cand]).astype(np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(p, cand=cand, s=s)
    return s

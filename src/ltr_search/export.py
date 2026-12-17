"""ONNX export of the shipped LambdaRank model (features only) with a parity check, plus demo data."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .features import FEATURES
from .metrics import ndcg_at_k


def run(root: Path, model, sets, docs, queries, qrels, n_demo: int = 60):
    import onnxruntime as ort
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    art, space = root / "artifacts", root / "space"
    art.mkdir(exist_ok=True)
    space.mkdir(exist_ok=True)
    import lightgbm as lgb
    import re

    # onnxmltools has no 'lambdarank' objective; a ranker's score is the raw sum of its trees, exactly what a
    # regression booster with identity output computes, so relabel the objective and convert that.
    txt = model.booster_.model_to_string()
    txt = re.sub(r"objective=lambdarank[^\n]*", "objective=regression", txt).replace("[objective: lambdarank]", "[objective: regression]")
    onx = convert_lightgbm(lgb.Booster(model_str=txt), initial_types=[("X", FloatTensorType([None, len(FEATURES)]))], target_opset=15)
    p = art / "lambdarank.onnx"
    p.write_bytes(onx.SerializeToString())
    X, y, g, cands = sets["test"]
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    po = np.asarray(s.run(None, {s.get_inputs()[0].name: X.astype(np.float32)})[0]).ravel()
    diff = float(np.max(np.abs(po - model.predict(X))))
    ids = docs["doc_id"].to_numpy()
    titles = docs["title"].tolist()
    demo, o = [], 0
    for (q, cand), gg in zip(cands.items(), g):
        rel = qrels["test"][q]
        if len(demo) < n_demo and sum(v > 0 for v in rel.values()) >= 3:
            demo.append({"q": queries[q], "docs": [{"t": titles[i][:140], "r": rel.get(ids[i], 0), "x": [round(float(v), 5) for v in X[o + j]]}
                                                  for j, i in enumerate(cand[:30])],
                         "ideal": sorted(rel.values(), reverse=True)[:10]})
        o += gg
    (space / "data.json").write_text(json.dumps({"features": FEATURES, "queries": demo}, separators=(",", ":")))
    shutil.copy(p, space / "lambdarank.onnx")
    out = {"bytes": p.stat().st_size, "max_abs_diff": diff, "parity_ok": diff < 1e-4, "demo_queries": len(demo)}
    (root / "results" / "export.json").write_text(json.dumps(out, indent=1))
    print("export", out)
    return out

"""ltr CLI: all = download NFCorpus -> tune BM25 -> LambdaRank -> cross-encoder stage -> ONNX -> report."""
import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ltr")
    ap.add_argument("cmd", choices=["all", "evaluate", "report"])
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd in ("all", "evaluate"):
        from .evaluate import run
        from .export import run as export

        res, model, fz, sets, docs, queries, qrels = run(root / "data" / "raw", root / "results")
        if not export(root, model, sets, docs, queries, qrels)["parity_ok"]:
            return 3
    if a.cmd in ("all", "report"):
        from .report import run as report

        report(root / "results", root / "reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

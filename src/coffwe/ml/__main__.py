"""Phase 4 M6: classical ML.

uv run python -m coffwe.ml factory [--seeds 30] [--workers 6]   simulate and build datasets
uv run python -m coffwe.ml train [task ...]                     fit the ladders, score them
uv run python -m coffwe.ml report                               write the model report
"""

import argparse

from coffwe.ml import factory, models


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m coffwe.ml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("factory")
    f.add_argument("--seeds", type=int, default=30)
    f.add_argument("--workers", type=int, default=6)
    t = sub.add_parser("train")
    t.add_argument("tasks", nargs="*", help=", ".join(models.TASKS))
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "factory":
        factory.run_factory(a.seeds, a.workers)
    elif a.cmd == "train":
        models.train(a.tasks or None)
    else:
        from coffwe.ml import report

        print(report.write())


if __name__ == "__main__":
    main()

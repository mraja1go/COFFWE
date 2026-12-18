"""Phase 4 M9: end-to-end validation.

uv run python -m coffwe.validate run [--days 90] [--speed 1800]   the fresh full-pipeline run
uv run python -m coffwe.validate report                           grade it (and the live estate)
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m coffwe.validate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--days", type=int, default=90)
    r.add_argument("--speed", type=float, default=1800.0)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "run":
        from coffwe.validate.run import run

        print(run(a.days, a.speed))
    else:
        from coffwe.validate.report import write

        print(write())


if __name__ == "__main__":
    main()

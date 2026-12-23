"""Phase 4 M9: end-to-end validation.

uv run python -m coffwe.validate run [--days 90] [--speed 1800]   the fresh full-pipeline run
uv run python -m coffwe.validate run --arm brains --stepped       Phase 5: one arm, stepped clock
uv run python -m coffwe.validate report                           grade it (and the live estate)
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m coffwe.validate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--days", type=int, default=90)
    r.add_argument("--speed", type=float, default=1800.0)
    r.add_argument(
        "--arm", choices=["baseline", "brains"], help="Phase 5: one arm of the paired run"
    )
    r.add_argument("--seed", type=int, default=None, help="Phase 5: another seed (own DB, folder)")
    r.add_argument(
        "--stepped",
        action="store_true",
        help="the clock moves an hour when everyone is done with the last (ignores --speed)",
    )
    r.add_argument(
        "--warmup", type=float, default=5.0, help="Phase 5: estate days before the brains go on"
    )
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "run":
        from coffwe.validate.run import configure, run

        configure(a.arm, a.seed)
        print(run(a.days, a.speed, a.stepped, a.warmup))
    else:
        from coffwe.validate.report import write

        print(write())


if __name__ == "__main__":
    main()

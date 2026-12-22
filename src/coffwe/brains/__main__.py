"""uv run python -m coffwe.brains run        the brains' service (started by the live estate)
uv run python -m coffwe.brains evaluate   Phase 5 M4: the paired runs, brains vs baseline
"""

import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        from coffwe.brains.runner import main

        main()
    elif sys.argv[1:2] == ["evaluate"]:
        from coffwe.brains.evaluate import write

        seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
        print(write(seed))
    else:
        print(__doc__)

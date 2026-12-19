"""uv run python -m coffwe.brains run   the brains' service (started by the live estate)"""

import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        from coffwe.brains.runner import main

        main()
    else:
        print(__doc__)

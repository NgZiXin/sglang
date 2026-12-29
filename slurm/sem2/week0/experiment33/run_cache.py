"""Override lambda in the selected baseline in both parent and worker."""
import os
import sys
from pathlib import Path

SIGNAL = os.environ.get("TOKEN_SIGNAL", "absolute")
BASE = {"absolute": "experiment26", "relative": "experiment28"}[SIGNAL]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / BASE))
from time_cache import SCALES

ORIGINAL = SCALES.copy()


def configure(value, alpha):
    if alpha not in ORIGINAL or not 0 < value < ORIGINAL[alpha]:
        raise ValueError(f"Expected alpha 0.5 or 1 and a lower lambda than {ORIGINAL}")
    SCALES[alpha] = value
    os.environ["TOKEN_ALPHA"] = str(alpha)


if __name__ in ("__main__", "__mp_main__"):
    configure(float(os.environ["TOKEN_LAMBDA"]), float(os.environ["TOKEN_ALPHA"]))
    from generate import install
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

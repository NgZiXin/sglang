"""Experiment 10: accumulated velocity with online recalibration."""

import sys
from pathlib import Path

# Support direct execution by Slurm and worker processes spawned by SGLang.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment9.token_teacache_runner import TokenTeaCache as WarmupCache, install


class TokenTeaCache(WarmupCache):
    online_recalibration = True


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

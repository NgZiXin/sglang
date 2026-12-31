"""Run SGLang's built-in vanilla TeaCache with a custom threshold."""

from __future__ import annotations

import os


def install() -> None:
    if os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", "0") == "0":
        import sys

        sys.modules.setdefault("deep_gemm", None)

    # Avoid FlashInfer RoPE JIT failing on cluster nodes without nvcc / CUDA_HOME.
    # Setting flashinfer_apply_rope_inplace = None triggers SGLang's built-in PyTorch fallback.
    import shutil

    has_cuda_toolkit = shutil.which("nvcc") is not None or os.path.isdir(
        os.environ.get("CUDA_HOME", "/usr/local/cuda")
    )
    if not has_cuda_toolkit:
        from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
            utils as rotary_utils,
        )

        rotary_utils.flashinfer_apply_rope_inplace = None

    thresh = float(os.environ.get("TEACACHE_THRESH", "0.04"))

    from sglang.multimodal_gen.configs.sample import wan as wan_cfg

    orig_cls = wan_cfg.WanT2V_1_3B_SamplingParams
    if getattr(orig_cls.__post_init__, "_teacache_thresh_patched", False):
        return

    orig_post_init = orig_cls.__post_init__

    def patched_post_init(self) -> None:
        orig_post_init(self)
        if self.teacache_params is not None:
            self.teacache_params.teacache_thresh = thresh

    patched_post_init._teacache_thresh_patched = True
    orig_cls.__post_init__ = patched_post_init


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

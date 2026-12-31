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

    # Fix SGLang's off-by-1 CFG reset bug in TeaCacheMixin._get_teacache_context:
    # WanTransformer3DModel calls _get_teacache_context() before updating
    # self.is_cfg_negative, so on step 0's uncond branch it resets self.cnt
    # back to 0 and wipes cond's cache, desyncing cond/uncond across steps 5..44.
    from sglang.multimodal_gen.runtime.cache.teacache import (
        TeaCacheContext,
        TeaCacheMixin,
    )

    if getattr(TeaCacheMixin._get_teacache_context, "_cfg_reset_patched", False):
        return

    def patched_get_teacache_context(self) -> TeaCacheContext | None:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context,
        )

        forward_context = get_forward_context()
        forward_batch = forward_context.forward_batch

        if (
            forward_batch is None
            or not forward_batch.enable_teacache
            or forward_batch.teacache_params is None
        ):
            return None

        teacache_params = forward_batch.teacache_params
        current_timestep = forward_context.current_timestep
        num_inference_steps = forward_batch.num_inference_steps
        do_cfg = forward_batch.do_classifier_free_guidance
        is_cfg_negative = forward_batch.is_cfg_negative

        # Use the incoming branch flag instead of stale self.is_cfg_negative
        if current_timestep == 0 and not is_cfg_negative:
            self.reset_teacache_state()

        return TeaCacheContext(
            current_timestep=current_timestep,
            num_inference_steps=num_inference_steps,
            do_cfg=do_cfg,
            is_cfg_negative=is_cfg_negative,
            teacache_thresh=teacache_params.teacache_thresh,
            coefficients=teacache_params.get_coefficients(),
            teacache_params=teacache_params,
        )

    patched_get_teacache_context._cfg_reset_patched = True
    TeaCacheMixin._get_teacache_context = patched_get_teacache_context


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

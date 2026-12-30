"""Token-wise TeaCache experiment runner for Wan 2.1 T2V 1.3B (single GPU, separate CFG calls).

No runtime source edits are required: this script monkey-patches
``WanTransformer3DModel.forward`` at startup (including in spawned workers)
and records sensitivity, accumulator, active-mask, and timing telemetry.
"""

from __future__ import annotations

import csv
import functools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Wan 2.1 T2V 1.3B TeaCache coefficients from
# sglang/multimodal_gen/configs/sample/wan.py
WAN_1_3B_COEFFS_RET = [
    -5.21862437e04,
    9.23041404e03,
    -5.28275948e02,
    1.36987616e01,
    -4.99875664e-02,
]
WAN_1_3B_COEFFS_NO_RET = [
    2.39676752e03,
    -1.31110545e03,
    2.01331979e02,
    -8.29855975e00,
    1.37887774e-01,
]


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return float(val) if val not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val in (None, ""):
        return default
    return val.strip().lower() in ("1", "true", "yes", "y", "on")


def _build_rope_cache(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            cos.to(dtype=torch.float32).contiguous(),
            sin.to(dtype=torch.float32).contiguous(),
        ],
        dim=-1,
    )


def _apply_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    use_flashinfer: bool,
    apply_flashinfer_fn,
    apply_eager_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_flashinfer and query.shape == key.shape and cos_sin_cache is not None:
        return apply_flashinfer_fn(query, key, cos_sin_cache, is_neox=False)
    q_out = apply_eager_fn(query, cos, sin, is_neox_style=False)
    k_out = apply_eager_fn(key, cos, sin, is_neox_style=False)
    return q_out, k_out


def _token_teacache_block_forward(
    block,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    kv_slot: list[torch.Tensor | None],
    active_idx: torch.Tensor | None,
    use_flashinfer: bool,
    apply_flashinfer_fn,
    apply_eager_fn,
) -> torch.Tensor:
    """Run one WanTransformerBlock on all tokens (active_idx=None) or active tokens only.

    Always caches post-RoPE (K, V) in ``kv_slot`` ([K_all, V_all]) and performs
    rectangular self-attention O(A * N) when ``active_idx`` is provided.
    """
    if hidden_states.dim() == 4:
        hidden_states = hidden_states.squeeze(1)
    orig_dtype = hidden_states.dtype

    # Wan 2.1 temb: [B, 6, inner_dim]
    e = block.scale_shift_table + temb.float()
    (
        shift_msa,
        scale_msa,
        gate_msa,
        c_shift_msa,
        c_scale_msa,
        c_gate_msa,
    ) = e.chunk(6, dim=1)

    # 1. Self-attention projections (on active tokens only if partial)
    norm_hidden_states = block.norm1(hidden_states, shift_msa, scale_msa)
    query, _ = block.to_q(norm_hidden_states)
    key, _ = block.to_k(norm_hidden_states)
    value, _ = block.to_v(norm_hidden_states)

    if block.norm_q is not None:
        query = block.norm_q(query)
    if block.norm_k is not None:
        key = block.norm_k(key)

    query = query.squeeze(1).unflatten(2, (block.local_num_heads, block.dim_head))
    key = key.squeeze(1).unflatten(2, (block.local_num_heads, block.dim_head))
    value = value.squeeze(1).unflatten(2, (block.local_num_heads, block.dim_head))

    # Apply 3D RoPE using original token positions before caching K
    query, key = _apply_rope(
        query,
        key,
        cos,
        sin,
        cos_sin_cache,
        use_flashinfer,
        apply_flashinfer_fn,
        apply_eager_fn,
    )

    if active_idx is None:
        # Full pass: store fresh post-RoPE K, V cache
        k_all = key.contiguous()
        v_all = value.contiguous()
        kv_slot[0] = k_all
        kv_slot[1] = v_all
    else:
        # Partial pass: scatter fresh active K, V into cached [1, N, H, D]
        k_all, v_all = kv_slot[0], kv_slot[1]
        if k_all is None or v_all is None:
            raise RuntimeError("KV cache is empty during partial token forward pass")
        k_all[:, active_idx, :, :] = key
        v_all[:, active_idx, :, :] = value

    # Rectangular self-attention: Q is [1, A, H, D], K/V are [1, N, H, D] -> O(A * N)
    q_sdpa = query.transpose(1, 2)
    k_sdpa = k_all.transpose(1, 2)
    v_sdpa = v_all.transpose(1, 2)
    attn_output = F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa, is_causal=False
    ).transpose(1, 2)

    attn_output = attn_output.flatten(2)
    attn_output, _ = block.to_out(attn_output)
    attn_output = attn_output.squeeze(1)

    null_shift = null_scale = torch.zeros(
        (1,), device=hidden_states.device, dtype=hidden_states.dtype
    )
    norm_hidden_states, hidden_states = block.self_attn_residual_norm(
        hidden_states, attn_output, gate_msa, null_shift, null_scale
    )
    norm_hidden_states = norm_hidden_states.to(orig_dtype)
    hidden_states = hidden_states.to(orig_dtype)

    # 2. Cross-attention (active tokens only)
    attn_output = block.attn2(
        norm_hidden_states, context=encoder_hidden_states, context_lens=None
    )
    norm_hidden_states, hidden_states = block.cross_attn_residual_norm(
        hidden_states, attn_output, 1, c_shift_msa, c_scale_msa
    )
    norm_hidden_states = norm_hidden_states.to(orig_dtype)
    hidden_states = hidden_states.to(orig_dtype)

    # 3. Feed-forward (active tokens only)
    ff_output = block.ffn(norm_hidden_states)
    hidden_states = block.mlp_residual(ff_output, c_gate_msa, hidden_states)
    hidden_states = hidden_states.to(orig_dtype)
    return hidden_states


class TokenTeaCacheController:
    def __init__(self) -> None:
        self.out_dir = Path(os.environ["TOKEN_TEACACHE_DIR"])
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.warmup_steps = _env_int("TOKEN_TEA_WARMUP_STEPS", 10)
        self.sens_start_step = _env_int("TOKEN_TEA_SENS_START_STEP", 2)
        self.tau = _env_float("TOKEN_TEA_THRESH", 0.08)
        self.s_min = _env_float("TOKEN_TEA_S_MIN", 1e-3)
        self.s_max = _env_float("TOKEN_TEA_S_MAX", 1.0)
        self.use_ret_steps = _env_bool("TOKEN_TEA_USE_RET_STEPS", True)
        self.start_skipping = _env_int("TOKEN_TEA_START_SKIPPING", 5)
        self.full_fallback_frac = _env_float("TOKEN_TEA_FULL_FALLBACK_FRAC", 1.0)
        self.eps = 1e-8

        self.coefficients = (
            WAN_1_3B_COEFFS_RET if self.use_ret_steps else WAN_1_3B_COEFFS_NO_RET
        )
        self.poly = np.poly1d(self.coefficients)

        # Shared state across cond/uncond CFG branches
        self.num_tokens: int | None = None
        self.num_layers: int | None = None
        self.prev_mod_inp: torch.Tensor | None = None
        self.E_global: float = 0.0
        self.E: torch.Tensor | None = None
        self.s_raw: torch.Tensor | None = None
        self.s: torch.Tensor | None = None

        self.sens_samples: list[torch.Tensor] = []
        self.sens_sample_steps: list[int] = []
        self.prev_v: torch.Tensor | None = None
        self.prev_was_calc: bool = False

        # Per-branch CFG caches
        self.R_prev: dict[str, torch.Tensor | None] = {"cond": None, "uncond": None}
        self.KV_cache: dict[str, list[list[torch.Tensor | None]]] = {
            "cond": [],
            "uncond": [],
        }

        # Per-step shared decision state (set on cond, reused on uncond)
        self._cur_step: int = -1
        self._cur_phase: str = "warmup"
        self._cur_mode: str = "full"
        self._cur_raw_rel_l1: float = float("nan")
        self._cur_delta_t: float = float("nan")
        self._cur_active_idx: torch.Tensor | None = None
        self._cur_timings: dict[str, float] = {}
        self._cur_cond_vel_rel_change: float = float("nan")
        self._cur_cond_out: torch.Tensor | None = None
        self._cur_was_calc: bool = False
        self._seen_branches: set[str] = set()

        # Recorded logs
        self.step_rows: list[dict] = []
        self.partial_steps: list[int] = []
        self.partial_active_masks: list[np.ndarray] = []
        self.partial_E_snapshots: list[np.ndarray] = []
        self.config_written = False

    def _init_caches(self, num_tokens: int, num_layers: int, device: torch.device) -> None:
        self.num_tokens = num_tokens
        self.num_layers = num_layers
        self.E = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        self.s = torch.ones(num_tokens, dtype=torch.float32, device=device)
        for b in ("cond", "uncond"):
            self.KV_cache[b] = [[None, None] for _ in range(num_layers)]

    def _compute_delta(self, mod_inp: torch.Tensor) -> tuple[float, float]:
        if self.prev_mod_inp is None:
            return float("nan"), float("inf")
        rel_l1 = (
            (mod_inp.float() - self.prev_mod_inp.float()).abs().mean()
            / self.prev_mod_inp.float().abs().mean().clamp_min(self.eps)
        ).item()
        raw_poly = float(self.poly(rel_l1))
        delta_t = max(raw_poly, 0.0)
        return rel_l1, delta_t

    def _write_config(self, num_inference_steps: int, grid_shape: tuple[int, int, int]) -> None:
        if self.config_written:
            return
        cfg = {
            "warmup_steps": self.warmup_steps,
            "sens_start_step": self.sens_start_step,
            "tau": self.tau,
            "s_min": self.s_min,
            "s_max": self.s_max,
            "use_ret_steps": self.use_ret_steps,
            "start_skipping": self.start_skipping,
            "full_fallback_frac": self.full_fallback_frac,
            "coefficients": self.coefficients,
            "num_inference_steps": num_inference_steps,
            "num_tokens": self.num_tokens,
            "num_layers": self.num_layers,
            "latent_patch_grid": list(grid_shape),
            "guidance_scale": os.environ.get("TOKEN_TEA_CFG"),
            "seed": os.environ.get("TOKEN_TEA_SEED"),
            "prompt": os.environ.get("TOKEN_TEA_PROMPT"),
        }
        with (self.out_dir / "config.json").open("w") as f:
            json.dump(cfg, f, indent=2)
        self.config_written = True

    def _finalize_sensitivity(self) -> None:
        assert self.num_tokens is not None and self.E is not None
        if len(self.sens_samples) > 0:
            stacked = torch.stack(self.sens_samples, dim=0)  # [S, N]
            s_raw = stacked.mean(dim=0)
            s_clamped = s_raw.clamp(min=self.s_min, max=self.s_max)
            samples_np = stacked.cpu().numpy().astype(np.float32)
        else:
            s_raw = torch.ones(self.num_tokens, dtype=torch.float32, device=self.E.device)
            s_clamped = s_raw.clone()
            samples_np = np.zeros((0, self.num_tokens), dtype=np.float32)

        self.s_raw = s_raw
        self.s = s_clamped
        self.E.zero_()

        np.savez(
            self.out_dir / "sensitivity.npz",
            s_raw=s_raw.cpu().numpy().astype(np.float32),
            s_clamped=s_clamped.cpu().numpy().astype(np.float32),
            s_samples=samples_np,
            s_sample_steps=np.array(self.sens_sample_steps, dtype=np.int32),
            num_warmup_pairs=np.array([len(self.sens_samples)], dtype=np.int32),
        )

        # Quick summary stats
        frac_floor = float((s_clamped <= self.s_min + 1e-12).float().mean().item())
        frac_cap = float((s_clamped >= self.s_max - 1e-12).float().mean().item())
        print(
            f"[TokenTeaCache] Finalized sensitivity from {len(self.sens_samples)} pairs: "
            f"raw mean={s_raw.mean().item():.4f} median={s_raw.median().item():.4f} "
            f"min={s_raw.min().item():.4f} max={s_raw.max().item():.4f} | "
            f"clamped mean={s_clamped.mean().item():.4f} "
            f"at_floor={frac_floor:.2%} at_cap={frac_cap:.2%}",
            flush=True,
        )

    def _flush_step(self) -> None:
        assert self.num_tokens is not None and self.E is not None
        step = self._cur_step
        phase = self._cur_phase
        mode = self._cur_mode

        if phase == "warmup":
            active_count = self.num_tokens if mode == "full" else 0
            e_vals = torch.tensor([self.E_global], dtype=torch.float32)
        else:
            if mode == "full":
                active_count = self.num_tokens
            elif mode == "skip":
                active_count = 0
            else:
                assert self._cur_active_idx is not None
                active_count = int(self._cur_active_idx.numel())
            e_vals = self.E.detach().float().cpu()

        cond_ms = self._cur_timings.get("cond", 0.0)
        uncond_ms = self._cur_timings.get("uncond", 0.0)

        row = {
            "step": step,
            "phase": phase,
            "mode": mode,
            "raw_rel_l1": self._cur_raw_rel_l1,
            "delta_t": self._cur_delta_t,
            "active_count": active_count,
            "active_frac": active_count / self.num_tokens,
            "E_mean": float(e_vals.mean().item()),
            "E_min": float(e_vals.min().item()),
            "E_p50": float(torch.quantile(e_vals, 0.5).item()),
            "E_p90": float(torch.quantile(e_vals, 0.9).item()),
            "E_max": float(e_vals.max().item()),
            "cond_ms": cond_ms,
            "uncond_ms": uncond_ms,
            "total_ms": cond_ms + uncond_ms,
            "cond_vel_rel_change": self._cur_cond_vel_rel_change,
        }
        self.step_rows.append(row)

        # Reset accumulator for active tokens ONLY after both branches ran
        if phase == "selective" and self._cur_active_idx is not None:
            if mode == "full":
                self.E.zero_()
            elif self._cur_active_idx.numel() > 0:
                self.E[self._cur_active_idx] = 0.0

        # Collect warmup sensitivity on consecutive full-compute pairs
        if phase == "warmup":
            if (
                self._cur_was_calc
                and self.prev_was_calc
                and step >= self.sens_start_step
                and math.isfinite(self._cur_delta_t)
                and self._cur_delta_t > self.eps
                and self._cur_cond_out is not None
                and self.prev_v is not None
            ):
                cur_v = self._cur_cond_out.float()
                prev_v = self.prev_v.float()
                token_rel_dv = (cur_v - prev_v).abs().mean(dim=-1) / (
                    prev_v.abs().mean(dim=-1).clamp_min(self.eps)
                )
                token_rel_dv = token_rel_dv.squeeze(0)  # [N]
                self.sens_samples.append(token_rel_dv / (self._cur_delta_t + self.eps))
                self.sens_sample_steps.append(step)

            if self._cur_was_calc and self._cur_cond_out is not None:
                self.prev_v = self._cur_cond_out.detach().clone()
            self.prev_was_calc = self._cur_was_calc

            if step == self.warmup_steps:
                self._finalize_sensitivity()

        self._seen_branches.clear()
        self._cur_timings.clear()

    def _save_all_logs(self) -> None:
        if not self.step_rows:
            return
        csv_path = self.out_dir / "steps.csv"
        fieldnames = list(self.step_rows[0].keys())
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.step_rows)

        if self.partial_steps:
            np.savez_compressed(
                self.out_dir / "per_step_arrays.npz",
                steps=np.array(self.partial_steps, dtype=np.int32),
                active_masks=np.stack(self.partial_active_masks, axis=0),
                E_snapshots=np.stack(self.partial_E_snapshots, axis=0),
            )

        mean_active = float(np.mean([r["active_frac"] for r in self.step_rows]))
        total_ms = float(np.sum([r["total_ms"] for r in self.step_rows]))
        selective_rows = [r for r in self.step_rows if r["phase"] == "selective"]
        mean_sel_active = (
            float(np.mean([r["active_frac"] for r in selective_rows]))
            if selective_rows
            else float("nan")
        )
        print(
            f"[TokenTeaCache] Saved {len(self.step_rows)} steps to {self.out_dir} | "
            f"mean_active_frac={mean_active:.3f} "
            f"selective_mean_active_frac={mean_sel_active:.3f} "
            f"total_dit_s={total_ms / 1000.0:.2f}s",
            flush=True,
        )

    @torch.no_grad()
    def forward(
        self,
        model,
        original_forward,
        ctx,
        use_flashinfer: bool,
        apply_flashinfer_fn,
        apply_eager_fn,
        hidden_states: torch.Tensor,
        encoder_hidden_states,
        timestep: torch.LongTensor,
        encoder_hidden_states_image=None,
        guidance=None,
        **kwargs,
    ) -> torch.Tensor:
        batch = ctx.forward_batch
        if batch is not None and batch.is_warmup:
            return original_forward(
                model,
                hidden_states,
                encoder_hidden_states,
                timestep,
                encoder_hidden_states_image=encoder_hidden_states_image,
                guidance=guidance,
                **kwargs,
            )

        branch = "uncond" if (batch is not None and batch.is_cfg_negative) else "cond"
        step = int(ctx.current_timestep) + 1
        num_steps = int(batch.num_inference_steps) if batch is not None else 50

        if branch in self._seen_branches:
            raise RuntimeError(f"Duplicate branch {branch!r} in step {step}")

        orig_dtype = hidden_states.dtype
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]
        if (
            isinstance(encoder_hidden_states_image, list)
            and len(encoder_hidden_states_image) > 0
        ):
            encoder_hidden_states_image = encoder_hidden_states_image[0]
        else:
            encoder_hidden_states_image = None

        batch_size, _num_channels, num_frames, height, width = hidden_states.shape
        if batch_size != 1:
            raise ValueError(f"Expected batch_size=1, got {batch_size}")

        p_t, p_h, p_w = model.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        freqs_cos, freqs_sin = model.rotary_emb.forward_from_grid(
            (post_patch_num_frames, post_patch_height, post_patch_width),
            shard_dim=0,
            start_frame=0,
            device=hidden_states.device,
        )
        freqs_cos = freqs_cos.float()
        freqs_sin = freqs_sin.float()

        hidden_states = model.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()
        seq_len = hidden_states.shape[1]

        if self.num_tokens is None:
            self._init_caches(seq_len, len(model.blocks), hidden_states.device)
            self._write_config(
                num_steps, (post_patch_num_frames, post_patch_height, post_patch_width)
            )

        if timestep.dim() == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()
        else:
            ts_seq_len = None

        (
            temb,
            timestep_proj,
            encoder_hidden_states,
            encoder_hidden_states_image,
        ) = model.condition_embedder(
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            timestep_seq_len=ts_seq_len,
        )
        if ts_seq_len is not None:
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat(
                [encoder_hidden_states_image, encoder_hidden_states], dim=1
            )
        encoder_hidden_states = encoder_hidden_states.to(orig_dtype)

        # Shared decision on the cond branch
        if branch == "cond":
            self._cur_step = step
            self._cur_cond_vel_rel_change = float("nan")
            mod_inp = timestep_proj if self.use_ret_steps else temb
            raw_rel_l1, delta_t = self._compute_delta(mod_inp)
            self.prev_mod_inp = mod_inp.detach().clone()
            self._cur_raw_rel_l1 = raw_rel_l1
            self._cur_delta_t = delta_t

            if step <= self.warmup_steps:
                self._cur_phase = "warmup"
                is_forced = step <= self.start_skipping or self.R_prev["cond"] is None
                if is_forced or (self.E_global + delta_t >= self.tau):
                    self._cur_mode = "full"
                    self._cur_active_idx = None
                    self._cur_was_calc = True
                    self.E_global = 0.0
                else:
                    self._cur_mode = "skip"
                    self._cur_active_idx = None
                    self._cur_was_calc = False
                    self.E_global += delta_t
            else:
                self._cur_phase = "selective"
                assert self.E is not None and self.s is not None
                self.E += self.s * delta_t
                active_idx = (self.E >= self.tau).nonzero(as_tuple=True)[0]
                n_act = int(active_idx.numel())

                # Snapshot BEFORE reset so we see exact trigger values
                self.partial_steps.append(step)
                self.partial_active_masks.append(
                    (self.E >= self.tau).cpu().numpy().astype(np.uint8)
                )
                self.partial_E_snapshots.append(
                    self.E.detach().float().cpu().numpy().astype(np.float16)
                )

                if n_act == 0:
                    self._cur_mode = "skip"
                    self._cur_active_idx = active_idx
                elif n_act == self.num_tokens or (
                    n_act / self.num_tokens >= self.full_fallback_frac
                ):
                    self._cur_mode = "full"
                    self._cur_active_idx = None
                else:
                    self._cur_mode = "partial"
                    self._cur_active_idx = active_idx
                self._cur_was_calc = n_act > 0

        # Execute DiT blocks for this branch
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        original_hidden_states = hidden_states
        mode = self._cur_mode
        active_idx = self._cur_active_idx

        if mode == "skip":
            residual = self.R_prev[branch]
            assert residual is not None
            hidden_states = original_hidden_states + residual
        elif mode == "full":
            rope_cache = _build_rope_cache(freqs_cos, freqs_sin) if use_flashinfer else None
            h = original_hidden_states
            for l_idx, block in enumerate(model.blocks):
                h = _token_teacache_block_forward(
                    block=block,
                    hidden_states=h,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=timestep_proj,
                    cos=freqs_cos,
                    sin=freqs_sin,
                    cos_sin_cache=rope_cache,
                    kv_slot=self.KV_cache[branch][l_idx],
                    active_idx=None,
                    use_flashinfer=use_flashinfer,
                    apply_flashinfer_fn=apply_flashinfer_fn,
                    apply_eager_fn=apply_eager_fn,
                )
            self.R_prev[branch] = (h - original_hidden_states).detach()
            hidden_states = h
        else:
            assert active_idx is not None
            cos_a = freqs_cos[active_idx]
            sin_a = freqs_sin[active_idx]
            rope_cache_a = _build_rope_cache(cos_a, sin_a) if use_flashinfer else None
            h_in_a = original_hidden_states[:, active_idx, :]
            h = h_in_a
            for l_idx, block in enumerate(model.blocks):
                h = _token_teacache_block_forward(
                    block=block,
                    hidden_states=h,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=timestep_proj,
                    cos=cos_a,
                    sin=sin_a,
                    cos_sin_cache=rope_cache_a,
                    kv_slot=self.KV_cache[branch][l_idx],
                    active_idx=active_idx,
                    use_flashinfer=use_flashinfer,
                    apply_flashinfer_fn=apply_flashinfer_fn,
                    apply_eager_fn=apply_eager_fn,
                )
            residual = self.R_prev[branch]
            assert residual is not None
            residual[:, active_idx, :] = (h - h_in_a).detach()
            hidden_states = original_hidden_states + residual

        torch.cuda.synchronize()
        self._cur_timings[branch] = (time.perf_counter() - t0) * 1000.0
        model.cnt += 1

        # Output norm, projection & unpatchify (all N tokens)
        if temb.dim() == 3:
            shift, scale = (
                model.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)
            ).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (model.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

        hidden_states = model.norm_out(hidden_states, shift, scale)
        hidden_states, _ = model.proj_out(hidden_states)

        if branch == "cond":
            if self.prev_v is not None and mode != "skip":
                cur_v = hidden_states.float()
                prev_v = self.prev_v.float()
                self._cur_cond_vel_rel_change = float(
                    (
                        (cur_v - prev_v).abs().mean()
                        / prev_v.abs().mean().clamp_min(self.eps)
                    ).item()
                )
            self._cur_cond_out = hidden_states.detach()

        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        self._seen_branches.add(branch)
        if len(self._seen_branches) == 2:
            self._flush_step()
            if step == num_steps:
                self._save_all_logs()

        return output


def install() -> None:
    # Avoid deep_gemm's import-time assert(cuda_home is not None) when JIT DeepGEMM
    # is disabled and CUDA_HOME is not set in the job environment.
    if os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", "0") == "0":
        import sys

        sys.modules.setdefault("deep_gemm", None)

    from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
        _apply_rotary_emb,
        apply_flashinfer_rope_qk_inplace,
    )
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformer3DModel,
        get_forward_context,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    use_flashinfer = current_platform.is_cuda()
    original = WanTransformer3DModel.forward
    controller = TokenTeaCacheController()

    @functools.wraps(original)
    def wrapped(
        model,
        hidden_states,
        encoder_hidden_states,
        timestep,
        encoder_hidden_states_image=None,
        guidance=None,
        **kwargs,
    ):
        return controller.forward(
            model=model,
            original_forward=original,
            ctx=get_forward_context(),
            use_flashinfer=use_flashinfer,
            apply_flashinfer_fn=apply_flashinfer_rope_qk_inplace,
            apply_eager_fn=_apply_rotary_emb,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            encoder_hidden_states_image=encoder_hidden_states_image,
            guidance=guidance,
            **kwargs,
        )

    WanTransformer3DModel.forward = wrapped


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

"""Token-wise TeaCache experiment 9 runner for Wan 2.1 T2V 1.3B.

Copy of experiment 6 that takes the per-token maximum over warmup samples in each branch. Keeps a **shared** active mask and accumulator across
``cond`` and ``uncond`` CFG branches, while estimating sensitivity from both
branches and combining them via ``TOKEN_TEA_SENS_COMBINE`` (default: ``cfg``):
- ``cfg``:  normalized CFG weights ``(|w| * s_cond + |w-1| * s_uncond) / (|w| + |w-1|)``
- ``mean``: ``0.5 * (s_cond + s_uncond)``
- ``max``:  ``torch.maximum(s_cond, s_uncond)``
- ``cond``: ``s_cond`` (matches experiment 3)

Keeps periodic full KV/residual refresh every ``TOKEN_TEA_FULL_REFRESH_INTERVAL``
steps after warmup (default ``8`` -> steps 18, 26, 34, 42, 50 when warmup=10),
without updating sensitivity during the selective phase.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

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

BRANCHES = ("cond", "uncond")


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


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


class TokenTeaCache:
    def __init__(self, steps: int, out_dir: Path) -> None:
        self.steps = steps
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.warmup_steps = _env_int("TOKEN_TEA_WARMUP_STEPS", 10)
        self.sens_start_step = _env_int("TOKEN_TEA_SENS_START_STEP", 5)
        self.tau = _env_float("TOKEN_TEA_THRESH", 0.04)
        self.s_min = _env_float("TOKEN_TEA_S_MIN", 1e-3)
        self.s_max = _env_float("TOKEN_TEA_S_MAX", 1.0)
        self.use_ret_steps = _env_bool("TOKEN_TEA_USE_RET_STEPS", True)
        self.start_skipping = _env_int("TOKEN_TEA_START_SKIPPING", 5)
        self.full_fallback_frac = _env_float("TOKEN_TEA_FULL_FALLBACK_FRAC", 1.0)
        self.full_refresh_interval = _env_int("TOKEN_TEA_FULL_REFRESH_INTERVAL", 8)
        self.guidance_scale = _env_float("TOKEN_TEA_CFG", 6.0)
        self.sens_combine = os.environ.get("TOKEN_TEA_SENS_COMBINE", "cfg").strip().lower()
        if self.sens_combine not in ("cfg", "mean", "max", "cond"):
            raise ValueError(f"Unsupported TOKEN_TEA_SENS_COMBINE={self.sens_combine!r}")
        self.eps = 1e-8

        self.coefficients = (
            WAN_1_3B_COEFFS_RET if self.use_ret_steps else WAN_1_3B_COEFFS_NO_RET
        )
        self.poly = np.poly1d(self.coefficients)

        # Shared state across cond/uncond CFG branches
        self.t = 0  # 0-indexed denoising step
        self.n: int | None = None
        self.prev_mod_inp: torch.Tensor | None = None
        self.E_global: float = 0.0
        self.E: torch.Tensor | None = None
        self.s_raw: torch.Tensor | None = None
        self.s: torch.Tensor | None = None

        self.sens_samples: dict[str, list[torch.Tensor]] = {b: [] for b in BRANCHES}
        self.sens_sample_steps: list[int] = []
        self.sens_sample_prev_steps: list[int] = []
        self.sens_sample_deltas: list[float] = []
        self.prev_v: dict[str, torch.Tensor | None] = {b: None for b in BRANCHES}
        self.prev_calc_step: int | None = None
        self.delta_since_prev_calc: float = 0.0

        # Per-branch caches
        self.kv: dict[tuple[object, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self.residual: dict[str, torch.Tensor] = {}

        # Per-step state
        self.pending: dict[str, dict] = {}
        self.branch = "cond"
        self.phase = "warmup"
        self.mode = "full"
        self.periodic_refresh = False
        self.ids: torch.Tensor | None = None  # None means full pass
        self.active = 0
        self.promoted = False
        self.raw_rel_l1 = float("nan")
        self.delta_t = float("nan")
        self.raw: torch.Tensor | None = None
        self.freqs: tuple[torch.Tensor, ...] | None = None
        self.rope: torch.Tensor | None = None
        self._cur_mod_inp: torch.Tensor | None = None
        self._cur_t0 = 0.0

        # Telemetry
        self.rows: list[dict] = []
        self.partial_steps: list[int] = []
        self.partial_active_masks: list[np.ndarray] = []
        self.partial_E_snapshots: list[np.ndarray] = []

    def _compute_delta(self, mod_inp: torch.Tensor) -> tuple[float, float]:
        if self.prev_mod_inp is None:
            return float("nan"), float("inf")
        rel_l1 = (
            (mod_inp.float() - self.prev_mod_inp.float()).abs().mean()
            / self.prev_mod_inp.float().abs().mean().clamp_min(self.eps)
        ).item()
        delta_t = max(float(self.poly(rel_l1)), 0.0)
        return rel_l1, delta_t

    def _select(self, x: torch.Tensor) -> None:
        count = x.shape[1]
        if self.n is None:
            if count < 2:
                raise ValueError("Expected at least two tokens")
            self.n = count
            self.E = torch.zeros(count, dtype=torch.float32, device=x.device)
            self.s = torch.ones(count, dtype=torch.float32, device=x.device)
        if self.n != count or self.t >= self.steps:
            raise RuntimeError("Unexpected token grid or extra timestep")

        step = self.t + 1
        assert self._cur_mod_inp is not None
        raw_rel_l1, delta_t = self._compute_delta(self._cur_mod_inp)
        self.prev_mod_inp = self._cur_mod_inp.detach().clone()
        self.raw_rel_l1 = raw_rel_l1
        self.delta_t = delta_t
        self.promoted = False
        self.periodic_refresh = False

        if step <= self.warmup_steps:
            self.phase = "warmup"
            is_forced = step <= self.start_skipping or "cond" not in self.residual
            if is_forced or (self.E_global + delta_t >= self.tau):
                self.mode = "full"
                self.ids = None
                self.active = count
                self.E_global = 0.0
            else:
                self.mode = "skip"
                self.ids = None
                self.active = 0
                self.E_global += delta_t
            return

        self.phase = "selective"
        assert self.E is not None and self.s is not None
        self.E += self.s * delta_t

        is_periodic_refresh = (
            self.full_refresh_interval > 0
            and (step - self.warmup_steps) % self.full_refresh_interval == 0
        )

        if is_periodic_refresh:
            self.periodic_refresh = True
            self.mode = "full"
            self.ids = None
            self.active = count
            # Snapshot BEFORE reset so we can inspect exact pre-refresh accumulator values.
            self.partial_steps.append(step)
            self.partial_active_masks.append(np.ones(count, dtype=np.uint8))
            self.partial_E_snapshots.append(
                self.E.detach().float().cpu().numpy().astype(np.float16)
            )
            return

        ids = (self.E >= self.tau).nonzero().flatten()

        # Wan squeezes dim 1 before splitting heads; avoid a singleton active set.
        if ids.numel() == 1:
            extra = self.E.index_fill(0, ids, -1.0).argmax().view(1)
            ids = torch.cat((ids, extra)).sort().values
            self.promoted = True

        # Snapshot BEFORE reset so we can inspect exact trigger values
        mask = torch.zeros(count, dtype=torch.uint8, device=x.device)
        if ids.numel() > 0:
            mask[ids] = 1
        self.partial_steps.append(step)
        self.partial_active_masks.append(mask.cpu().numpy())
        self.partial_E_snapshots.append(
            self.E.detach().float().cpu().numpy().astype(np.float16)
        )

        n_act = int(ids.numel())
        if n_act == 0:
            self.mode = "skip"
            self.ids = ids
            self.active = 0
        elif n_act == count or (n_act / count >= self.full_fallback_frac):
            self.mode = "full"
            self.ids = None
            self.active = count
        else:
            self.mode = "partial"
            self.ids = ids
            self.active = n_act

    def _take(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.ids is None else x.index_select(1, self.ids)

    def _finalize_sensitivity(self) -> None:
        assert self.n is not None and self.E is not None
        branch_raw: dict[str, torch.Tensor] = {}
        branch_samples_np: dict[str, np.ndarray] = {}

        for b in BRANCHES:
            if len(self.sens_samples[b]) > 0:
                stacked = torch.stack(self.sens_samples[b], dim=0)  # [S, N]
                branch_raw[b] = stacked.amax(dim=0)
                branch_samples_np[b] = stacked.cpu().numpy().astype(np.float32)
            else:
                branch_raw[b] = torch.ones(self.n, dtype=torch.float32, device=self.E.device)
                branch_samples_np[b] = np.zeros((0, self.n), dtype=np.float32)

        if self.sens_combine == "cfg":
            w_c = abs(self.guidance_scale)
            w_u = abs(self.guidance_scale - 1.0)
            denom = w_c + w_u
            w_c, w_u = (w_c / denom, w_u / denom) if denom > 0 else (0.5, 0.5)
            s_raw = w_c * branch_raw["cond"] + w_u * branch_raw["uncond"]
            combine_info = f"cfg({w_c:.3f}/{w_u:.3f}, w={self.guidance_scale:g})"
        elif self.sens_combine == "mean":
            s_raw = 0.5 * (branch_raw["cond"] + branch_raw["uncond"])
            combine_info = "mean"
        elif self.sens_combine == "max":
            s_raw = torch.maximum(branch_raw["cond"], branch_raw["uncond"])
            combine_info = "max"
        else:
            s_raw = branch_raw["cond"]
            combine_info = "cond"

        s_clamped = s_raw.clamp(min=self.s_min, max=self.s_max)
        self.s_raw = s_raw
        self.s = s_clamped
        self.E.zero_()

        np.savez(
            self.out_dir / "sensitivity.npz",
            s_raw=s_raw.cpu().numpy().astype(np.float32),
            s_clamped=s_clamped.cpu().numpy().astype(np.float32),
            cond_s_raw=branch_raw["cond"].cpu().numpy().astype(np.float32),
            uncond_s_raw=branch_raw["uncond"].cpu().numpy().astype(np.float32),
            cond_s_samples=branch_samples_np["cond"],
            uncond_s_samples=branch_samples_np["uncond"],
            s_sample_steps=np.array(self.sens_sample_steps, dtype=np.int32),
            s_sample_prev_steps=np.array(self.sens_sample_prev_steps, dtype=np.int32),
            s_sample_deltas=np.array(self.sens_sample_deltas, dtype=np.float32),
            num_warmup_pairs=np.array([len(self.sens_sample_steps)], dtype=np.int32),
        )

        frac_floor = float((s_clamped <= self.s_min + 1e-12).float().mean().item())
        frac_cap = float((s_clamped >= self.s_max - 1e-12).float().mean().item())
        pairs_str = ", ".join(
            f"{p}->{c}" for p, c in zip(self.sens_sample_prev_steps, self.sens_sample_steps)
        )
        c_raw = branch_raw["cond"].cpu().numpy()
        u_raw = branch_raw["uncond"].cpu().numpy()
        corr_raw = float(np.corrcoef(c_raw, u_raw)[0, 1]) if c_raw.std() > 0 and u_raw.std() > 0 else float("nan")
        print(
            f"[TokenTeaCache] Finalized shared sensitivity ({combine_info}) from "
            f"{len(self.sens_sample_steps)} pairs [{pairs_str}]: "
            f"cond_raw_mean={c_raw.mean():.4f} uncond_raw_mean={u_raw.mean():.4f} corr={corr_raw:.4f} | "
            f"combined raw mean={s_raw.mean().item():.4f} median={s_raw.median().item():.4f} "
            f"min={s_raw.min().item():.4f} max={s_raw.max().item():.4f} | "
            f"clamped mean={s_clamped.mean().item():.4f} "
            f"at_floor={frac_floor:.2%} at_cap={frac_cap:.2%}",
            flush=True,
        )

    def _on_condition_embed(self, module, args, result) -> None:
        if not self.pending:
            temb, timestep_proj = result[0], result[1]
            self._cur_mod_inp = timestep_proj if self.use_ret_steps else temb

    def _on_attention(self, module, args):
        q, k, v = args
        key = (module, self.branch)
        if q.shape[1] != self.active or k.shape[1] != self.active or v.shape[1] != self.active:
            raise RuntimeError(
                f"Unexpected active QKV shape: q={q.shape}, k={k.shape}, v={v.shape}, active={self.active}"
            )
        if self.ids is None:
            if key not in self.kv:
                self.kv[key] = (k.detach().clone(), v.detach().clone())
            else:
                self.kv[key][0].copy_(k)
                self.kv[key][1].copy_(v)
            return None
        # K is already rotated at its original video position by Wan's own block.
        ck, cv = self.kv[key]
        ck.index_copy_(1, self.ids, k)
        cv.index_copy_(1, self.ids, v)
        return q, ck, cv

    def _start(self, x: torch.Tensor, branch: str, freqs, rope) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != 1 or branch in self.pending:
            raise RuntimeError(f"Expected one video and separate CFG calls, got {x.shape=} {branch=}")
        if not self.pending:
            self._select(x)
        self.branch = branch
        self.raw = x
        if self.ids is not None and self.active:
            self.freqs = tuple(v.index_select(0, self.ids) for v in freqs)
            self.rope = None if rope is None else rope.index_select(0, self.ids)
        torch.cuda.synchronize()
        self._cur_t0 = time.perf_counter()
        return self._take(x)

    def _merge(self, out: torch.Tensor) -> torch.Tensor:
        raw = self.raw
        b = self.branch
        assert raw is not None
        if self.active == 0:
            merged = raw + self.residual[b]
        else:
            base = self._take(raw)
            fresh = out - base
            if b in self.residual:
                cache = self.residual[b]
                if self.ids is None:
                    cache.copy_(fresh)
                else:
                    cache.index_copy_(1, self.ids, fresh)
            else:
                self.residual[b] = fresh.detach().clone()
            if self.ids is None:
                merged = out
            else:
                merged = raw + self.residual[b]
                merged.index_copy_(1, self.ids, out)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - self._cur_t0) * 1000.0
        self.pending[b] = {"ms": elapsed_ms}
        return merged

    def _on_projected(self, module, args, result) -> None:
        if self.branch in self.pending:
            self.pending[self.branch]["out"] = result[0].detach()
        if len(self.pending) == 2:
            self._commit()

    def _commit(self) -> None:
        assert self.n is not None and self.E is not None
        step = self.t + 1
        cur_was_calc = self.active > 0
        cond_out = self.pending["cond"].get("out")
        cond_vel_rel = float("nan")

        if self.prev_v["cond"] is not None and cur_was_calc and cond_out is not None:
            cur_v = cond_out.float()
            prev_v = self.prev_v["cond"].float()
            cond_vel_rel = float(
                (
                    (cur_v - prev_v).abs().mean()
                    / prev_v.abs().mean().clamp_min(self.eps)
                ).item()
            )

        if self.phase == "warmup":
            e_vals = torch.tensor([self.E_global], dtype=torch.float32)
        else:
            e_vals = self.E.detach().float().cpu()

        cond_ms = self.pending["cond"]["ms"]
        uncond_ms = self.pending["uncond"]["ms"]
        self.rows.append(
            {
                "step": step,
                "phase": self.phase,
                "mode": self.mode,
                "periodic_refresh": int(self.periodic_refresh),
                "raw_rel_l1": self.raw_rel_l1,
                "delta_t": self.delta_t,
                "active_count": self.active,
                "active_frac": self.active / self.n,
                "promoted": int(self.promoted),
                "E_mean": float(e_vals.mean().item()),
                "E_min": float(e_vals.min().item()),
                "E_p50": float(torch.quantile(e_vals, 0.5).item()),
                "E_p90": float(torch.quantile(e_vals, 0.9).item()),
                "E_max": float(e_vals.max().item()),
                "cond_ms": cond_ms,
                "uncond_ms": uncond_ms,
                "total_ms": cond_ms + uncond_ms,
                "cond_vel_rel_change": cond_vel_rel,
            }
        )

        # Reset accumulator for active tokens ONLY after both CFG branches finished
        if self.phase == "selective":
            if self.mode == "full":
                self.E.zero_()
            elif self.ids is not None and self.ids.numel() > 0:
                self.E[self.ids] = 0.0

        # Collect warmup sensitivity for both cond and uncond between successive
        # full-compute steps, accumulating delta_t across skipped steps in between.
        # Sensitivity is NOT updated during selective-phase periodic refreshes.
        if self.phase == "warmup":
            if self.prev_calc_step is not None and math.isfinite(self.delta_t):
                self.delta_since_prev_calc += self.delta_t

            if cur_was_calc:
                can_sample = (
                    step >= self.sens_start_step
                    and self.prev_calc_step is not None
                    and math.isfinite(self.delta_since_prev_calc)
                    and self.delta_since_prev_calc > self.eps
                    and all(
                        self.prev_v[b] is not None and self.pending[b].get("out") is not None
                        for b in BRANCHES
                    )
                )
                if can_sample:
                    for b in BRANCHES:
                        cur_v = self.pending[b]["out"].float()
                        prev_v = self.prev_v[b].float()
                        token_rel_dv = (cur_v - prev_v).abs().mean(dim=-1) / (
                            prev_v.abs().mean(dim=-1).clamp_min(self.eps)
                        )
                        self.sens_samples[b].append(
                            token_rel_dv.squeeze(0) / (self.delta_since_prev_calc + self.eps)
                        )
                    self.sens_sample_steps.append(step)
                    self.sens_sample_prev_steps.append(self.prev_calc_step)
                    self.sens_sample_deltas.append(self.delta_since_prev_calc)

                for b in BRANCHES:
                    out_b = self.pending[b].get("out")
                    if out_b is not None:
                        self.prev_v[b] = out_b.detach().clone()
                self.prev_calc_step = step
                self.delta_since_prev_calc = 0.0

            if step == self.warmup_steps:
                self._finalize_sensitivity()
        else:
            if cur_was_calc:
                for b in BRANCHES:
                    out_b = self.pending[b].get("out")
                    if out_b is not None:
                        self.prev_v[b] = out_b.detach().clone()

        self.raw = self.freqs = self.rope = self._cur_mod_inp = None
        self.pending.clear()
        self.t += 1

    def _wrap_block(self, original, first: bool, final: bool, branch_fn):
        def forward(
            hidden_states,
            encoder_hidden_states,
            temb,
            freqs_cis,
            rope_cos_sin_cache=None,
        ):
            if temb.ndim != 3:
                raise ValueError("Expected per-video Wan2.1 timestep modulation")
            x = hidden_states
            if first:
                x = self._start(x, branch_fn(), freqs_cis, rope_cos_sin_cache)
            if self.active:
                sparse = self.ids is not None
                x = original(
                    x,
                    encoder_hidden_states,
                    temb,
                    self.freqs if sparse else freqs_cis,
                    rope_cos_sin_cache=self.rope if sparse else rope_cos_sin_cache,
                )
            return self._merge(x) if final else x

        return forward

    def save_outputs(self, grid_shape: tuple[int, int, int], num_layers: int) -> None:
        refresh_steps = [r["step"] for r in self.rows if r["periodic_refresh"]]
        cfg = {
            "warmup_steps": self.warmup_steps,
            "sens_start_step": self.sens_start_step,
            "sens_reduction": "max",
            "tau": self.tau,
            "s_min": self.s_min,
            "s_max": self.s_max,
            "use_ret_steps": self.use_ret_steps,
            "start_skipping": self.start_skipping,
            "full_fallback_frac": self.full_fallback_frac,
            "full_refresh_interval": self.full_refresh_interval,
            "periodic_refresh_steps": refresh_steps,
            "sens_combine": self.sens_combine,
            "coefficients": self.coefficients,
            "num_inference_steps": self.steps,
            "num_tokens": self.n,
            "num_layers": num_layers,
            "latent_patch_grid": list(grid_shape),
            "guidance_scale": os.environ.get("TOKEN_TEA_CFG"),
            "seed": os.environ.get("TOKEN_TEA_SEED"),
            "prompt": os.environ.get("TOKEN_TEA_PROMPT"),
        }
        (self.out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        _write_csv(self.out_dir / "steps.csv", self.rows)

        if self.partial_steps:
            np.savez_compressed(
                self.out_dir / "per_step_arrays.npz",
                steps=np.array(self.partial_steps, dtype=np.int32),
                active_masks=np.stack(self.partial_active_masks, axis=0),
                E_snapshots=np.stack(self.partial_E_snapshots, axis=0),
            )

        mean_active = float(np.mean([r["active_frac"] for r in self.rows]))
        total_ms = float(np.sum([r["total_ms"] for r in self.rows]))
        sel = [r for r in self.rows if r["phase"] == "selective"]
        mean_sel = float(np.mean([r["active_frac"] for r in sel])) if sel else float("nan")
        print(
            f"[TokenTeaCache] Saved {len(self.rows)} steps to {self.out_dir} | "
            f"sens_combine={self.sens_combine} "
            f"mean_active_frac={mean_active:.3f} "
            f"selective_mean_active_frac={mean_sel:.3f} "
            f"periodic_refreshes={refresh_steps} "
            f"total_dit_s={total_ms / 1000.0:.2f}s",
            flush=True,
        )

    @contextmanager
    def install(self, model, branch_fn):
        handles, restore = [], []
        try:
            handles.append(
                model.condition_embedder.register_forward_hook(self._on_condition_embed)
            )
            for i, block in enumerate(model.blocks):
                restore.append((block, block.__dict__.get("forward")))
                block.forward = self._wrap_block(
                    block.forward, i == 0, i == len(model.blocks) - 1, branch_fn
                )
                handles.append(block.attn1.register_forward_pre_hook(self._on_attention))
            handles.append(model.proj_out.register_forward_hook(self._on_projected))
            yield
            if self.t != self.steps or self.pending or len(self.kv) != 2 * len(model.blocks):
                raise RuntimeError(
                    f"Incomplete run: t={self.t}/{self.steps}, pending={list(self.pending)}, kv={len(self.kv)}"
                )
        finally:
            for handle in handles:
                handle.remove()
            for block, old in restore:
                if old is None:
                    del block.forward
                else:
                    block.forward = old
            self.kv.clear()
            self.residual.clear()
            self.pending.clear()


def _validate(stage, batch, args) -> None:
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    model = stage.transformer
    if (
        not isinstance(model, WanTransformer3DModel)
        or model.hidden_size != 1536
        or len(model.blocks) != 30
        or tuple(model.patch_size) != (1, 2, 2)
        or stage.transformer_2 is not None
        or batch.latents.shape[0] != 1
    ):
        raise ValueError("Use one Wan2.1 T2V 1.3B video")
    if (
        args.num_gpus != 1
        or args.enable_cfg_parallel
        or args.enable_torch_compile
        or args.enable_breakable_cuda_graph
        or args.dit_cpu_offload
        or args.dit_layerwise_offload
        or stage.attn_backend.get_enum() != AttentionBackendEnum.FA
    ):
        raise ValueError("Requires single GPU, eager resident transformer and FlashAttention")
    if (
        batch.enable_teacache
        or batch.enable_spectrum
        or stage._cache_dit_requested()
        or batch.rollout
        or (getattr(batch, "progressive_mode", None) or "fullres") != "fullres"
    ):
        raise ValueError("Disable other caches, rollout and progressive resolution")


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
    if _env_bool("TOKEN_TEA_DISABLE_FLASHINFER_ROPE", not has_cuda_toolkit):
        from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
            utils as rotary_utils,
        )

        rotary_utils.flashinfer_apply_rope_inplace = None

    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage

    original = DenoisingStage._denoise
    if getattr(original, "_token_teacache_experiment", False):
        return

    @torch.no_grad()
    def denoise(stage, batch, server_args):
        if batch.is_warmup:
            return original(stage, batch, server_args)
        _validate(stage, batch, server_args)
        out_dir = Path(os.environ["TOKEN_TEACACHE_DIR"])
        steps = batch.num_inference_steps
        lat = batch.latents
        p_t, p_h, p_w = stage.transformer.patch_size
        grid = (lat.shape[2] // p_t, lat.shape[3] // p_h, lat.shape[4] // p_w)

        controller = TokenTeaCache(steps=steps, out_dir=out_dir)
        torch.cuda.reset_peak_memory_stats()
        with controller.install(
            stage.transformer,
            lambda: "uncond" if batch.is_cfg_negative else "cond",
        ):
            result = original(stage, batch, server_args)
        controller.save_outputs(grid_shape=grid, num_layers=len(stage.transformer.blocks))
        return result

    denoise._token_teacache_experiment = True
    DenoisingStage._denoise = denoise


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

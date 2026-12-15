"""Dense CHAI diagnostics, reusing experiment8's injection and mask helpers.

Only NumPy is required to import this module and test the drift calculation.
The probe class is constructed lazily after PyTorch is imported by the runner.
"""

import importlib.util
from pathlib import Path
from types import MethodType

import numpy as np


def load_experiment8():
    path = Path(__file__).resolve().parents[1] / "experiment8" / "chai_hsa_runtime.py"
    spec = importlib.util.spec_from_file_location("_experiment10_shared_chai", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load experiment8 helpers: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entity_token_positions(tokenizer, prompt, entity):
    """Resolve one exact tokenized phrase; reject ambiguous or truncated matches."""
    ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
    phrase = tokenizer(entity, add_special_tokens=False)["input_ids"]
    starts = [i for i in range(len(ids) - len(phrase) + 1)
              if ids[i:i + len(phrase)] == phrase]
    if not phrase or len(starts) != 1:
        raise ValueError(f"Expected exactly one tokenized {entity!r} in {prompt!r}; matches={starts}")
    return list(range(starts[0], starts[0] + len(phrase))), tokenizer.convert_ids_to_tokens(ids)


def region_drift(current, reference, new_mask, epsilon=1e-8, chunk_tokens=256):
    """Exact region mean L1 and reference-normalized L1, reduced in chunks.

    Q arrays are [video tokens, heads, head dimension]. P95 is taken over
    per-token relative L1 values, not over individual Q elements. Empty regions
    have null metrics so an all-active mask cannot appear to give zero drift.
    """
    if (current.ndim != 3 or current.shape != reference.shape
            or new_mask.shape != (current.shape[0],) or new_mask.dtype != np.bool_):
        raise ValueError("Expected matching [tokens, heads, dim] arrays and a boolean token mask")
    if min(current.shape) < 1 or epsilon <= 0 or chunk_tokens < 1:
        raise ValueError("Q dimensions, epsilon and chunk size must be positive")
    token_l1 = np.empty(current.shape[0], dtype=np.float64)
    token_reference = np.empty_like(token_l1)
    for start in range(0, len(token_l1), chunk_tokens):
        end = start + chunk_tokens
        q = current[start:end].astype(np.float32, copy=False)
        old = reference[start:end].astype(np.float32, copy=False)
        token_l1[start:end] = np.abs(q - old).mean(axis=(1, 2), dtype=np.float64)
        token_reference[start:end] = np.abs(old).mean(axis=(1, 2), dtype=np.float64)
    if not (np.isfinite(token_l1).all() and np.isfinite(token_reference).all()):
        raise ValueError("Nonfinite Q values or differences")
    rows = []
    for name, selected in (("new", new_mask), ("reuse", ~new_mask)):
        count = int(selected.sum())
        row = dict(region=name, tokens=count, mean_l1=None, mean_abs_reference=None,
                   relative_l1=None, p95_token_relative_l1=None)
        if count:
            mean_l1 = float(token_l1[selected].mean())
            mean_reference = float(token_reference[selected].mean())
            row.update(
                mean_l1=mean_l1, mean_abs_reference=mean_reference,
                relative_l1=mean_l1 / max(mean_reference, epsilon),
                p95_token_relative_l1=float(np.percentile(
                    token_l1[selected] / np.maximum(token_reference[selected], epsilon), 95)),
            )
        rows.append(row)
    return rows


def make_probe_class(shared):
    """Extend only dense-mode diagnostics; use experiment8's stock dense solver."""
    import torch

    class QDriftExperiment(shared.ChaiHSAExperiment):
        def __init__(self, output_dir, positions, args, writer, csv_file):
            super().__init__(output_dir, positions, args.mask_layers,
                             car_fraction=args.attention_mass,
                             score_chunk=args.score_chunk,
                             head_stride=args.mask_head_stride)
            self.probe_layers = set(layer - 1 for layer in args.probe_layers)
            self.mask_step = args.mask_step
            self.probe_end_step = args.probe_end_step
            self.writer, self.csv_file = writer, csv_file

        def begin_run(self, mode):
            super().begin_run(mode)
            self.previous_q, self.anchor_q, self.current_q = {}, {}, {}
            self.frozen_mask = None
            self.mask_summary = None
            self.drift_rows = 0
            self.probed_steps = []

        def self_attention_hook(self, index):
            inherited = super().self_attention_hook(index)

            def hook(module, args):
                # Preserve matching-sigma, branch-specific source K/V replacement.
                result = inherited(module, args)
                step = self.step + 1
                if (self.mode == "dense" and index in self.probe_layers
                        and self.mask_step - 1 <= step <= self.probe_end_step):
                    q = args[0]  # attn1 input: post-QK-norm and post-RoPE.
                    if q.shape[0] != 1 or q.shape[1] != self.num_tokens:
                        raise RuntimeError("Q drift requires batch size 1 and the full video grid")
                    key = (index, bool(self.context().forward_batch.is_cfg_negative))
                    if key in self.current_q:
                        raise RuntimeError(f"Duplicate Q probe at step {step}: {key}")
                    # CPU snapshots avoid retaining extra full-grid Q tensors on GPU.
                    # copy=True also makes CPU tests independent of later mutations.
                    self.current_q[key] = q.detach().to(
                        device="cpu", dtype=torch.float32, copy=True).numpy()[0]
                return result
            return hook

        def cross_attention_hook(self, index):
            def hook(module, args):
                if (self.mode == "dense" and self.step + 1 == self.mask_step
                        and not bool(self.context().forward_batch.is_cfg_negative)):
                    q, k, _ = args
                    scores = shared.car_attention_scores(
                        q, k, self.car_positions, self.score_chunk, self.head_stride)
                    self.score_sum = scores if self.score_sum is None else self.score_sum + scores
                    self.score_count += 1
                return None
            return hook

        def finish_probe(self):
            step = self.step + 1
            expected = {(layer, negative) for layer in self.probe_layers
                        for negative in (False, True)}
            if set(self.current_q) != expected:
                raise RuntimeError(f"Incomplete Q probes at step {step}")
            if step == self.mask_step:
                if self.score_count != len(self.mask_layers):
                    raise RuntimeError("Incomplete positive-branch cross-attention mask probes")
                scores = self.score_sum / self.score_count
                mask = shared.select_car_mask(scores, self.grid, self.car_fractions[0])
                weights = shared.normalized_spatial_attention(scores, self.grid)
                self.frozen_mask = mask.cpu().numpy().copy()
                self.anchor_q = self.current_q
                np.savez_compressed(
                    self.output_dir / "frozen_mask.npz",
                    scores=scores.reshape(self.grid).float().cpu().numpy(),
                    normalized_spatial_attention=weights.cpu().numpy(),
                    mask=self.frozen_mask.reshape(self.grid),
                )
                self.mask_summary = dict(
                    step=step, grid=list(self.grid), new_tokens=int(mask.sum()),
                    reuse_tokens=int((~mask).sum()), total_tokens=self.num_tokens,
                    new_fraction=float(mask.float().mean()),
                    requested_attention_mass=self.car_fractions[0],
                    selected_tokens_per_frame=mask.reshape(self.grid).flatten(1).sum(1).cpu().tolist(),
                    retained_mass_per_frame=(weights * mask.reshape(self.grid)).flatten(1).sum(1).cpu().tolist(),
                    zero_score_frames=(scores.reshape(self.grid[0], -1).sum(1) == 0).nonzero(as_tuple=True)[0].cpu().tolist(),
                )
                print(f"Frozen mask at step {step}: new={self.mask_summary['new_tokens']} "
                      f"reuse={self.mask_summary['reuse_tokens']} tokens", flush=True)
                if not self.mask_summary["reuse_tokens"]:
                    print("Mask covers every token; reuse-region drift will be empty. "
                          "Try a lower --attention-mass in a subsequent run.", flush=True)
            if self.frozen_mask is not None:
                sigmas = self.source_signature[1]
                for (layer, negative), q in sorted(self.current_q.items()):
                    for label, reference_step, snapshots in (
                        ("previous", step - 1, self.previous_q),
                        ("anchor", self.mask_step, self.anchor_q),
                    ):
                        for metrics in region_drift(q, snapshots[(layer, negative)], self.frozen_mask):
                            self.writer.writerow(dict(
                                step=step, sigma=sigmas[step - 1], layer=layer + 1,
                                branch="negative" if negative else "positive",
                                reference=label, reference_step=reference_step,
                                reference_sigma=sigmas[reference_step - 1],
                                sigma_gap=abs(sigmas[step - 1] - sigmas[reference_step - 1]),
                                mask_step=self.mask_step, total_tokens=self.num_tokens,
                                **metrics,
                            ))
                            self.drift_rows += 1
                self.probed_steps.append(step)
                self.csv_file.flush()
                print(f"Q drift: finished step {step}/{self.probe_end_step}", flush=True)
            self.previous_q = self.current_q
            self.current_q = {}
            if step == self.probe_end_step:
                self.previous_q, self.anchor_q = {}, {}
            self.score_sum = None

        def install(self, stage):
            if not self.probe_layers or max(self.probe_layers) >= len(stage.transformer.blocks):
                raise ValueError("Probe layers are outside the model")
            super().install(stage)
            inherited_step = stage._run_denoising_step
            experiment = self

            def diagnostic_step(bound_stage, ctx, step, batch, server_args):
                result = inherited_step(ctx, step, batch, server_args)
                if (experiment.mode == "dense" and experiment.mask_step - 1
                        <= step.step_index + 1 <= experiment.probe_end_step):
                    experiment.finish_probe()
                return result
            stage._run_denoising_step = MethodType(diagnostic_step, stage)

        def audit(self, num_layers):
            report = super().audit(num_layers)
            if self.mode == "dense":
                if self.probed_steps != list(range(self.mask_step, self.probe_end_step + 1)):
                    raise RuntimeError("Q-drift collection did not finish")
                expected_rows = len(self.probed_steps) * len(self.probe_layers) * 2 * 2 * 2
                if self.drift_rows != expected_rows:
                    raise RuntimeError("Unexpected drift CSV row count")
                report.update(frozen_mask=self.mask_summary, drift_rows=self.drift_rows,
                              probed_steps=self.probed_steps)
            return report

        def close(self):
            self.previous_q, self.anchor_q, self.current_q = {}, {}, {}
            self.score_sum = None
            super().close()

    return QDriftExperiment

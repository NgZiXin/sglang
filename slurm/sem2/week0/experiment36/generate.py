"""Experiment 36. Read-only interventions on dense Wan self-attention."""
import csv
import functools
import os
from pathlib import Path

import numpy as np
import torch

ANCHORS = (15, 20, 25)
GAPS = (1, 2, 4, 6, 8, 10)
LIMIT = 0.10
N = 21 * 30 * 52

# x0,y0,x1,y1 in half-resolution video frames 0,4,...,80.
BOXES = [
    (96, 40, 264, 184),
    (96, 40, 264, 176),
    (96, 32, 256, 168),
    (96, 32, 248, 168),
    (96, 32, 240, 168),
    (96, 32, 240, 168),
    (96, 24, 232, 160),
    (96, 24, 224, 160),
    (88, 32, 216, 168),
    (96, 56, 208, 176),
    (96, 80, 208, 200),
    (88, 96, 192, 208),
    (80, 104, 176, 216),
    (72, 112, 152, 216),
    (64, 128, 136, 224),
    (48, 136, 120, 224),
    (56, 144, 112, 216),
    (72, 136, 120, 208),
    (96, 136, 144, 200),
    (128, 128, 176, 192),
    (152, 128, 192, 184),
]


def regions():
    horse = np.zeros((21, 30, 52), bool)
    for i, (x, y, r, b) in enumerate(BOXES):
        horse[i, y//8:b//8, x//8:r//8] = True
    background = np.zeros_like(horse)
    background[:, :, 39:] = True
    return background.ravel(), horse.ravel()


def interventions(error, anchor, step):
    """Full groups plus paired, equal-size source sets with identical held-out queries."""
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite CFG error")
    bg, horse = regions()
    low = error <= LIMIT
    rng = np.random.default_rng([42, anchor, step])
    for left, right, a, b in [('background', 'horse_box', bg, horse),
                               ('low_cfg', 'high_cfg', low, ~low)]:
        count = min(a.sum(), b.sum(), len(error)//4)
        if not count:
            raise ValueError(f"Empty source group at {anchor}->{step}")
        pair = []
        for name, mask in [(left, a), (right, b)]:
            yield name, mask, ~mask
            chosen = np.zeros_like(mask)
            chosen[rng.choice(np.flatnonzero(mask), count, replace=False)] = True
            pair.append(chosen)
        shared = ~(pair[0] | pair[1])
        for name, mask in zip((left, right), pair):
            yield name + '_matched', mask, shared


def as_numpy(x):
    # AMP can return BF16 even for a dot product of FP32 inputs.
    return x.detach().float().cpu().numpy()


def token_l1(x):
    return x.float().abs().flatten(2).mean(-1)[0]


def relative(now, old):
    return token_l1(now.float() - old.float()) / token_l1(old).clamp_min(1e-8)


def swap(now, old, mask):
    return torch.where(mask.view(1, -1, 1, 1), old, now)


def guided_error(c, u):
    return token_l1(u + 6 * (c - u))


class Probe:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.history = {}
        self.pending = {}
        self.rows = []
        self.step = 0

    @torch.no_grad()
    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        step = int(ctx.current_timestep) + 1
        branch = 'uncond' if batch.is_cfg_negative else 'cond'
        if step != self.step + 1 or branch in self.pending:
            raise RuntimeError("Expected a separate CFG pair per step")
        if (batch.enable_teacache or batch.enable_spectrum or len(model.blocks) != 30
                or batch.num_inference_steps != 50 or tuple(batch.latents.shape[2:]) != (21,60,104)):
            raise ValueError("Expected dense 50-step Wan 1.3B")
        anchors = [a for a in ANCHORS if step-a in GAPS]
        data = {}
        if anchors or step in ANCHORS:
            data = self.capture(model, run, anchors, branch, step)
            result = data.pop('result')
        else:
            result = run()
        self.pending[branch] = data
        if len(self.pending) == 2:
            for a in anchors:
                self.measure(model, a, step)
                if step-a == max(GAPS):
                    del self.history[a]
            if step in ANCHORS:
                self.history[step] = {
                    b: (d['residual'], [(k, v) for q,k,v,o in d['layers']])
                    for b,d in self.pending.items()}
            self.pending.clear()
            self.step = step
            if step == 50:
                self.save()
        return result

    def capture(self, model, run, anchors, branch, step):
        states, layers, handles = {}, [], []

        def first(m, args):
            states['x'] = args[0].clone()

        def attention(m, args, output):
            q, k, v = args
            if (q.shape != k.shape or q.shape != v.shape or q.shape[0:2] != (1, N)
                    or q.ndim != 4 or q.element_size() != 2 or output.shape != q.shape
                    or m is not model.blocks[len(layers)].attn1):
                raise RuntimeError("Unexpected attention layout or order")
            layers.append((q.clone() if anchors else None, k.clone(), v.clone(),
                           output.clone() if anchors else None))

        def last(m, args, output):
            states['last'] = output.clone()

        def params(m, args):
            states['params'] = args[1:]

        def exact(m, args, output):
            states['exact'] = output[0].float().clone()

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(first))
            for block in model.blocks:
                handles.append(block.attn1.register_forward_hook(attention))
            handles.append(model.blocks[-1].register_forward_hook(last))
            handles.append(model.norm_out.register_forward_pre_hook(params))
            handles.append(model.proj_out.register_forward_hook(exact))
            result = run()
        finally:
            for h in handles:
                h.remove()
        if len(layers) != len(model.blocks):
            raise RuntimeError("Incomplete attention capture")

        def head(x):
            return model.proj_out(model.norm_out(x, *states['params']))[0].float()

        if step == ANCHORS[0]:
            torch.testing.assert_close(head(states['last']), states['exact'])
        changes = {a: states['exact'] - head(states['x'] + self.history[a][branch][0])
                   for a in anchors}
        return dict(result=result, layers=layers, changes=changes,
                    residual=states['last'] - states['x'] if step in ANCHORS else None)

    def measure(self, model, anchor, step):
        error = guided_error(*(self.pending[b]['changes'][anchor] for b in ('cond','uncond')))
        groups = list(interventions(as_numpy(error), anchor, step))
        sources, queries = [torch.as_tensor(np.stack(masks), device=error.device)
                            for masks in zip(*[g[1:] for g in groups])]
        weights = sources.float() / sources.sum(1, keepdim=True)
        query_weights = queries.float() / queries.sum(1, keepdim=True)
        # For region swaps also measure just the opposite region.
        bg, horse = regions()
        opposite = torch.as_tensor(np.stack([horse, bg]), device=error.device).float()
        opposite /= opposite.sum(1, keepdim=True)
        metadata, stats = [], []
        for branch, data in self.pending.items():
            for i, (q,k,v,dense) in enumerate(data['layers']):
                attention = model.blocks[i].attn1
                old_k, old_v = self.history[anchor][branch][1][i]
                if anchor == ANCHORS[0] and step == anchor + 1:
                    torch.testing.assert_close(attention(q,k,v), dense)
                changes = torch.stack([error, relative(k,old_k), relative(v,old_v)])
                with torch.autocast(device_type=error.device.type, enabled=False):
                    means = weights @ changes.T
                base = token_l1(dense)
                for j, (name, src, dst) in enumerate(groups):
                    mixed = attention(q, swap(k,old_k,sources[j]), swap(v,old_v,sources[j]))
                    diff = token_l1(mixed.float() - dense.float())
                    w = query_weights[j]
                    stats.append(torch.cat((means[j], torch.stack([
                        w.dot(diff), w.dot(diff) / w.dot(base).clamp_min(1e-8)]))))
                    target = None
                    if name.startswith(('background', 'horse_box')):
                        region = opposite[int(name.startswith('horse_box'))]
                        target = region.dot(diff) / region.dot(base).clamp_min(1e-8)
                    metadata.append(dict(opposite_rel=target, anchor=anchor, step=step, gap=step-anchor,
                                         branch=branch, layer=i+1, source=name,
                                         n_source=int(src.sum()), n_query=int(dst.sum())))
        cross = [row['opposite_rel'] for row in metadata if row['opposite_rel'] is not None]
        cross = as_numpy(torch.stack(cross))
        if not np.isfinite(cross).all():
            raise RuntimeError("Invalid opposite region measurement")
        it = iter(cross.tolist())
        for row in metadata:
            if row['opposite_rel'] is not None:
                row['opposite_rel'] = next(it)
        values = as_numpy(torch.stack(stats))
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite measurements")
        keys = ('cfg_mae','k_rel','v_rel','attention_mae','attention_rel')
        for row, numbers in zip(metadata, values):
            self.rows.append(dict(**row, **dict(zip(keys, numbers.tolist()))))
        print(f"Measured {anchor}->{step} across both branches and all layers", flush=True)

    def save(self):
        if len(self.rows) != len(ANCHORS)*len(GAPS)*30*2*8 or self.history:
            raise RuntimeError("Incomplete KV experiment")
        with (self.folder/'layers.csv').open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)


def install():
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformer3DModel, get_forward_context)
    original = WanTransformer3DModel.forward
    probe = Probe(os.environ['TOKEN_RUN'])

    @functools.wraps(original)
    def wrapped(model, *args, **kwargs):
        return probe.record(model, get_forward_context(), lambda: original(model,*args,**kwargs))
    WanTransformer3DModel.forward = wrapped


if __name__ in ('__main__', '__mp_main__') and 'TOKEN_RUN' in os.environ:
    install()
if __name__ == '__main__':
    from sglang.cli.main import main
    main()

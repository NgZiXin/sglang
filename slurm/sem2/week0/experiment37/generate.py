"""Experiment 37. Read-only interventions on dense Wan self-attention."""
import csv
import functools
import os
from pathlib import Path

import numpy as np
import torch

ANCHORS = (15, 20, 25)
GAPS = (1, 2, 4, 6, 8, 10)
N = 21 * 30 * 52
QUERIES = 512
POLICIES = ('random', 'history_cfg', 'small_old_v', 'large_old_v',
            'large_current_v', 'large_old_layer15', 'large_old_consensus',
            'low_current_influence')


def rank(x):
    """Zero-based average ranks, preserving ties."""
    if not np.isfinite(x).all():
        raise ValueError("Non-finite ranking input")
    _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts+1)/2)[idx].astype(np.float64)


def rho(a, b):
    a, b = a-a.mean(), b-b.mean()
    scale = np.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum() / scale) if scale else 0.


def pick(score, held, count):
    pool = np.ones(len(score), bool)
    pool[held] = False
    ids = np.flatnonzero(pool)
    if len(ids) < count:
        raise ValueError("Insufficient source tokens")
    chosen = ids[np.argsort(score[ids], kind='stable')[:count]]
    mask = np.zeros(len(score), bool)
    mask[chosen] = True
    return mask


def incoming(q,k):
    """Mean probability received from sampled queries across all heads."""
    keys = k.transpose(1,2).float()
    mass = torch.zeros(k.shape[1], device=k.device, dtype=torch.float32)
    for chunk in q.transpose(1,2).split(64, dim=2):
        scores = (chunk.float() @ keys.transpose(-2,-1)) * (k.shape[-1]**-0.5)
        mass += scores.softmax(-1).sum((0,1,2))
    return mass / (q.shape[1]*q.shape[2])


def attention(q,k,v):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)


def norm(v):
    return torch.linalg.vector_norm(v[0].float().flatten(1), dim=1)


def as_numpy(x):
    # AMP can return BF16 even for a dot product of FP32 inputs.
    return x.detach().float().cpu().numpy()


def token_l1(x):
    return x.float().abs().flatten(2).mean(-1)[0]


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
        self.correlations = []
        self.before = {}
        self.hist_cfg = {}
        self.held = np.random.default_rng(37).choice(N, QUERIES, replace=False)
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
        if anchors or step in ANCHORS or step+1 in ANCHORS:
            data = self.capture(model, run, anchors, branch, step)
            result = data.pop('result')
        else:
            result = run()
        self.pending[branch] = data
        if len(self.pending) == 2:
            if step in ANCHORS:
                self.hist_cfg[step] = as_numpy(guided_error(*(
                    self.pending[b]['prior'] for b in ('cond','uncond'))))
                self.before.clear()
            if step+1 in ANCHORS:
                self.before = {b:d['residual'] for b,d in self.pending.items()}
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
            for block in (model.blocks if anchors or step in ANCHORS else []):
                handles.append(block.attn1.register_forward_hook(attention))
            handles.append(model.blocks[-1].register_forward_hook(last))
            handles.append(model.norm_out.register_forward_pre_hook(params))
            handles.append(model.proj_out.register_forward_hook(exact))
            result = run()
        finally:
            for h in handles:
                h.remove()
        if (anchors or step in ANCHORS) and len(layers) != len(model.blocks):
            raise RuntimeError("Incomplete attention capture")

        def head(x):
            return model.proj_out(model.norm_out(x, *states['params']))[0].float()

        if step == ANCHORS[0]:
            torch.testing.assert_close(head(states['last']), states['exact'])
        changes = {a: states['exact'] - head(states['x'] + self.history[a][branch][0])
                   for a in anchors}
        prior = (states['exact'] - head(states['x'] + self.before[branch])
                 if step in ANCHORS else None)
        return dict(result=result, layers=layers, changes=changes, prior=prior,
                    residual=states['last'] - states['x'])


    def measure(self, model, anchor, step):
        device = self.pending['cond']['layers'][0][0].device
        with torch.autocast(device_type=device.type, enabled=False):
            self.evaluate(anchor, step, device)

    def evaluate(self, anchor, step, device):
        gap = step-anchor
        held = torch.as_tensor(self.held, device=device)
        historical = self.hist_cfg[anchor]
        actual = as_numpy(guided_error(*(self.pending[b]['changes'][anchor]
                                         for b in ('cond','uncond'))))
        if not np.isfinite(actual).all() or not np.isfinite(historical).all():
            raise ValueError("Non-finite CFG")
        random = np.random.default_rng([37,anchor,step]).random(N)
        old_ranks = {}
        for b in self.pending:
            vs = as_numpy(torch.stack([norm(v) for k,v in self.history[anchor][b][1]]))
            old_ranks[b] = np.stack([rank(x) for x in vs])
        shared = (old_ranks['cond'] + old_ranks['uncond'])/2
        consensus = shared.mean(0)
        if anchor == ANCHORS[1] and gap == 4:
            np.savetxt(self.folder/'layer_ranks.csv', np.corrcoef(shared), delimiter=',',
                       fmt='%.6f')
        for b, data in self.pending.items():
            metrics = []
            for i, (q,k,v,dense) in enumerate(data['layers']):
                sampled = q.index_select(1,held)
                old_k, old_v = self.history[anchor][b][1][i]
                signals = as_numpy(torch.stack([norm(v),incoming(sampled,k),norm(old_v)]))
                now, influence, old = signals
                current_rank, influence_rank = rank(now), rank(influence)
                past = old_ranks[b][i]
                info = dict(anchor=anchor, step=step, gap=gap, branch=b, layer=i+1)
                self.correlations.append(dict(**info,
                    v_vs_influence=rho(current_rank,influence_rank),
                    old_v_vs_influence=rho(past,influence_rank),
                    old_vs_current_v=rho(past,current_rank),
                    layer15_vs_layer=rho(shared[14],past),
                    consensus_vs_layer=rho(consensus,past)))
                if anchor == ANCHORS[1] and gap == 4 and b == 'cond' and i in (0,14,29):
                    np.savez_compressed(self.folder/f'maps_layer{i+1}.npz',
                        old_v=old, current_v=now, influence=influence,
                        history_cfg=historical, actual_cfg=actual, held=self.held)
                scores = [random,historical,past,-past,-current_rank,-shared[14],
                          -consensus,influence]
                masks = np.stack([pick(x,self.held,N//4) for x in scores])
                mask_tensor = torch.as_tensor(masks, device=device)
                fresh = attention(sampled,k,v)
                ref = dense.index_select(1,held).float()
                baseline = ref.abs().mean().clamp_min(1e-8)
                check = (fresh.float()-ref).abs().mean()/baseline
                for j, policy in enumerate(POLICIES):
                    mask = mask_tensor[j]
                    mixed = attention(sampled, swap(k,old_k,mask), swap(v,old_v,mask))
                    diff = (mixed.float()-fresh.float()).abs().mean()
                    metrics.append(torch.stack([diff, diff/baseline, check]))
                    self.rows.append(dict(**info, policy=policy, n_source=N//4,
                        n_query=QUERIES, source_cfg=float(actual[masks[j]].mean()),
                        incoming_mass=float(influence[masks[j]].sum())))
            values = as_numpy(torch.stack(metrics))
            if not np.isfinite(values).all() or values[:,2].max() > .02:
                raise RuntimeError(f"Check sampled attention against dense: {values[:,2].max()}")
            for row, vals in zip(self.rows[-len(metrics):],values):
                row.update(zip(('attention_mae','attention_rel','fresh_check'),vals.tolist()))
        print(f"Probed {anchor}->{step}",flush=True)

    def save(self):
        count = len(ANCHORS)*len(GAPS)*30*2
        if (len(self.rows)!=count*len(POLICIES) or len(self.correlations)!=count
                or self.history or self.before):
            raise RuntimeError("Incomplete V probe")
        for name, rows in [('layers',self.rows), ('correlations',self.correlations)]:
            with (self.folder/(name+'.csv')).open('w',newline='') as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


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

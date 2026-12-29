"""Experiment 38. Read-only interventions on dense Wan self-attention."""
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
PAST = (1, 4)
LAYERS = 30
BRANCHES = ('cond','uncond')
BEFORE = {a-h for a in ANCHORS for h in PAST}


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


def attention(q,k,v):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)


def as_numpy(x):
    # AMP can return BF16 even for a dot product of FP32 inputs.
    return x.detach().float().cpu().numpy()


def token_l1(x):
    return x.float().abs().flatten(2).mean(-1)[0]


def swap(now, old, mask):
    return torch.where(mask.view(1, -1, 1, 1), old, now)


def guided_error(c, u):
    return token_l1(u + 6 * (c - u))


def drift(x, old):
    return token_l1(x.float()-old.float()) / token_l1(old).clamp_min(1e-8)


def signals(cfg, kv, random):
    # Each score defines one shared source mask for every layer and CFG branch.
    scores = {'random': random, 'history_cfg': cfg}
    for name, change in zip(('k','v'),kv):
        scores[name+'_mean'] = change.mean(0)
        for layer, values in enumerate(change,1):
            scores[f'{name}_{layer:02}'] = values
    return scores


class Probe:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.history = {}
        self.pending = {}
        self.rows = []
        self.correlations = []
        self.before = {}
        self.inputs = {}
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
        if (batch.enable_teacache or batch.enable_spectrum or len(model.blocks) != LAYERS
                or batch.num_inference_steps != 50 or tuple(batch.latents.shape[2:]) != (21,60,104)):
            raise ValueError("Expected dense 50-step Wan 1.3B")
        anchors = [a for a in ANCHORS if step-a in GAPS]
        data = {}
        if anchors or step in ANCHORS or step in BEFORE:
            data = self.capture(model, run, anchors, branch, step)
            result = data.pop('result')
        else:
            result = run()
        self.pending[branch] = data
        if len(self.pending) == 2:
            if step in ANCHORS:
                self.prepare(step)
            for a in anchors:
                self.measure(a, step)
                if step-a == max(GAPS):
                    del self.history[a], self.inputs[a]
            if step in BEFORE or step in ANCHORS:
                # Offload pre-anchor KV to host RAM until the anchor is reached.
                host = step in BEFORE
                snapshot = {}
                for b,d in self.pending.items():
                    pairs = [(k.cpu(),v.cpu()) if host else (k,v) for q,k,v,o in d['layers']]
                    snapshot[b] = (d['residual'], pairs)
                if host:
                    self.before[step] = snapshot
                else:
                    self.history[step] = snapshot
            self.pending.clear()
            self.step = step
            if step == 50:
                self.save()
        return result

    def capture(self, model, run, anchors, branch, step):
        states, layers, handles = {}, [], []
        held = None

        def first(m, args):
            states['x'] = args[0].clone()

        def attention(m, args, output):
            nonlocal held
            q, k, v = args
            if held is None:
                held = torch.as_tensor(self.held, device=q.device)
            if (q.shape != k.shape or q.shape != v.shape or q.shape[0:2] != (1, N)
                    or q.ndim != 4 or q.element_size() != 2 or output.shape != q.shape
                    or m is not model.blocks[len(layers)].attn1):
                raise RuntimeError("Unexpected attention layout or order")
            layers.append((q.index_select(1,held) if anchors else None, k.clone(), v.clone(),
                           output.index_select(1,held) if anchors else None))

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
        prior = {h: states['exact']-head(states['x']+self.before[step-h][branch][0])
                 for h in PAST} if step in ANCHORS else {}
        return dict(result=result,layers=layers,changes=changes,prior=prior,
                    residual=states['last']-states['x'])

    def changes(self, snapshot):
        parts = []
        for b in BRANCHES:
            values = []
            for i, (_,k,v,_) in enumerate(self.pending[b]['layers']):
                old_k,old_v = snapshot[b][1][i]
                values.append(torch.stack((drift(k,old_k.to(k.device)),
                                           drift(v,old_v.to(v.device)))))
            parts.append(torch.stack(values,1))
        return as_numpy(torch.stack(parts).mean(0))

    def prepare(self, anchor):
        self.inputs[anchor] = {}
        random = np.random.default_rng([38,anchor]).random(N)
        for h in PAST:
            cfg = as_numpy(guided_error(*(self.pending[b]['prior'][h] for b in BRANCHES)))
            kv = self.changes(self.before.pop(anchor-h))
            scores = signals(cfg,kv,random)
            ranks = {name:rank(x) for name,x in scores.items()}
            masks = np.stack([pick(x,self.held,N//4) for x in scores.values()])
            self.inputs[anchor][h] = (ranks,masks)
            np.savez_compressed(self.folder/f'past_{anchor}_{h}.npz',
                                cfg=cfg,k=kv[0],v=kv[1],held=self.held)

    def measure(self, anchor, step):
        device = self.pending['cond']['layers'][0][0].device
        with torch.autocast(device_type=device.type, enabled=False):
            self.evaluate(anchor, step, device)

    def evaluate(self, anchor, step, device):
        old = self.history[anchor]
        gap = step-anchor
        actual = as_numpy(guided_error(*(self.pending[b]['changes'][anchor] for b in BRANCHES)))
        future = self.changes(old)
        np.savez_compressed(self.folder/f'future_{anchor}_{gap}.npz',
                            cfg=actual,k=future[0],v=future[1])
        future_ranks = [[rank(layer) for layer in kind] for kind in future]
        targets = {'cfg':actual,'k':future[0].mean(0),'v':future[1].mean(0)}
        target_ranks = {key:rank(x) for key,x in targets.items()}
        groups, plans = [], []
        for h,(ranks,masks) in self.inputs[anchor].items():
            for (name,past),mask in zip(ranks.items(),masks):
                info = dict(anchor=anchor,step=step,gap=gap,history=h,policy=name)
                scores = {f'rho_{key}':rho(past,x) for key,x in target_ranks.items()}
                if name[0] in 'kv' and name[-2:].isdigit():
                    scores['rho_same_layer'] = rho(past,future_ranks[int(name[0]=='v')][int(name[-2:])-1])
                else:
                    scores['rho_same_layer'] = ''
                selected = {f'future_{key}':float(x[mask].mean()) for key,x in targets.items()}
                self.correlations.append(dict(**info,**scores,**selected,
                    safe_fraction=float((actual[mask]<=0.10).mean())))
                groups.append((h,name))
            plans.append(masks)
        source = torch.as_tensor(np.concatenate(plans),device=device)
        metrics = []
        for branch in BRANCHES:
            for i,(q,k,v,dense) in enumerate(self.pending[branch]['layers']):
                old_k,old_v = old[branch][1][i]
                fresh = attention(q,k,v).float()
                baseline = dense.float().abs().mean().clamp_min(1e-8)
                check = (fresh-dense.float()).abs().mean()/baseline
                for j,(h,policy) in enumerate(groups):
                    mixed = attention(q,swap(k,old_k,source[j]),swap(v,old_v,source[j]))
                    diff = (mixed.float()-fresh).abs().mean()
                    metrics.append(torch.stack([diff,diff/baseline,check]))
                    self.rows.append(dict(anchor=anchor,step=step,gap=gap,history=h,
                        policy=policy,branch=branch,layer=i+1))
        values = as_numpy(torch.stack(metrics))
        if not np.isfinite(values).all() or values[:,2].max() > .02:
            raise RuntimeError(f"Check sampled attention against dense: {values[:,2].max()}")
        for row,vals in zip(self.rows[-len(metrics):],values):
            row.update(zip(('attention_mae','attention_rel','fresh_check'),vals.tolist()))
        print(f"Measured {anchor}->{step}",flush=True)

    def save(self):
        count = len(ANCHORS)*len(GAPS)*len(PAST)*(4+2*LAYERS)
        if (len(self.rows)!=count*LAYERS*2 or len(self.correlations)!=count
                or self.history or self.before or self.inputs):
            raise RuntimeError("Incomplete KV history probe")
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

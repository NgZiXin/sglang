"""Experiment 39. Factorial Wan time/latent swaps and held-out KV corrections."""
import csv
import functools
import os
from pathlib import Path

import numpy as np
import torch

ANCHORS = (15, 20, 25)
GAPS = (1, 2, 4, 6, 8, 10)
N, LAYERS, QUERIES = 32760, 30, 512
SAMPLES = (16, 64, 256, 512)
BRANCHES = ('cond','uncond')


def rotated_keys(k, rope):
    from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import (
        apply_flashinfer_rope_qk_inplace,
    )
    # The paired rotary kernel needs a separate Q buffer. No skipped Q projection.
    _, k = apply_flashinfer_rope_qk_inplace(torch.zeros_like(k), k, rope, is_neox=False)
    return k


def project(block, x, temb, rope):
    if block.tp_rmsnorm or temb.ndim != 3:
        raise ValueError("Expected single-GPU Wan 2.1 modulation")
    shift, scale = (block.scale_shift_table + temb.float()).chunk(6, dim=1)[:2]
    h = block.norm1(x, shift, scale)
    k, _ = block.to_k(h)
    v, _ = block.to_v(h)
    if block.norm_k is not None:
        k = block.norm_k(k)
    shape = (block.local_num_heads, block.dim_head)
    # Retain the sequence dimension even for a single skipped position.
    k = k.unflatten(2, shape)
    v = v.unflatten(2, shape)
    return rotated_keys(k, rope), v



def partition(n, queries, samples):
    ids = np.random.default_rng(39).permutation(n)
    if n//4 + queries + samples > n:
        raise ValueError("Overlapping query, calibration and stale sets")
    return ids[:n//4], ids[n//4:n//4+queries], ids[-samples:]


def run_block(block, x, context, time, freqs, rope):
    """Return a shadow block output and its native post-RoPE KV."""
    kv = []
    def save(module, args):
        kv.extend(t.clone() for t in args[1:3])
    handle = block.attn1.register_forward_pre_hook(save)
    try:
        y = block(x, context, time, freqs, rope_cos_sin_cache=rope)
    finally:
        handle.remove()
    if len(kv) != 2:
        raise RuntimeError("Expected one self-attention")
    return y, tuple(kv)


def effects(a,b,c,d):
    """A=old, B=time only, C=input only, D=fresh. Symmetric signed attribution."""
    delta = d-a
    time = b-a
    other = c-a
    interaction = delta-time-other
    energy = delta.square().mean()
    share = ((time+0.5*interaction)*delta).mean()/energy.clamp_min(1e-20)
    shared = delta.mean(1).square().mean()/energy.clamp_min(1e-20)
    scale = a.abs().mean().clamp_min(1e-12)
    return torch.stack([x.abs().mean()/scale for x in
                        (delta,time,other,interaction,d-b,d-c)] +
                       [share,shared,energy])


def attention(q,k,v):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)


EFFECT_KEYS = ('drift','time_only','input_only','interaction','after_time',
               'after_input','time_share','shared_energy','energy')
ERROR_KEYS = ('k_rel','v_rel','attention_rel','attention_mae','fresh_check')


def append_rows(rows, metadata, values, keys):
    array = torch.stack(values).detach().float().cpu().numpy()
    if not np.isfinite(array).all():
        raise RuntimeError("Non-finite probe data")
    for meta,nums in zip(metadata,array.tolist(),strict=True):
        rows.append(dict(**meta,**dict(zip(keys,nums,strict=True))))
    return array


class Probe:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.history = {}
        self.step = 0
        self.seen = set()
        self.rows, self.effects = [], []
        self.ids = partition(N,QUERIES,max(SAMPLES))

    @torch.no_grad()
    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        step = int(ctx.current_timestep)+1
        branch = 'uncond' if batch.is_cfg_negative else 'cond'
        if step != self.step+1 or branch in self.seen:
            raise RuntimeError("Expected one CFG pair per step")
        if (batch.enable_teacache or batch.enable_spectrum or len(model.blocks)!=LAYERS
                or batch.num_inference_steps!=50 or tuple(batch.latents.shape[2:])!=(21,60,104)):
            raise ValueError("Expected dense 50-step Wan 1.3B")
        anchors = [a for a in ANCHORS if step-a in GAPS]
        if anchors or step in ANCHORS:
            result, data = self.capture(model,run,bool(anchors))
            for a in anchors:
                old = self.history[a,branch]
                self.measure(model, old, data, a, step, branch)
                if step-a == max(GAPS):
                    del self.history[a,branch]
            if step in ANCHORS:
                # Keep only layer inputs, projected timestep and text context.
                self.history[step,branch] = (data['hidden'],data['time'],data['context'])
        else:
            result = run()
        self.seen.add(branch)
        if len(self.seen)==2:
            self.seen.clear()
            self.step = step
            if step == 50:
                self.save()
        return result

    def capture(self,model,run,target):
        data = dict(hidden=[],dense=[])
        handles = []
        def before(block,args,kwargs):
            x,context,time,freqs = args[:4]
            if block is not model.blocks[len(data['hidden'])] or time.ndim!=3:
                raise RuntimeError("Unexpected Wan block inputs")
            if not data['hidden']:
                rope = kwargs.get('rope_cos_sin_cache')
                if rope is None:
                    rope = torch.cat(freqs,dim=-1).float().contiguous()
                data.update(context=context.clone(),time=time.clone(),freqs=freqs,rope=rope,
                            ids=tuple(torch.as_tensor(t,device=x.device) for t in self.ids))
            data['hidden'].append(x.clone())

        def after(module,args,out):
            q,k,v = args
            if (module is not model.blocks[len(data['dense'])].attn1 or q.ndim!=4
                    or q.shape[:2]!=(1,N) or k.shape!=q.shape or v.shape!=q.shape
                    or out.shape!=q.shape or q.element_size()!=2):
                raise RuntimeError("Unexpected attention shape or order")
            held = data['ids'][1]
            data['dense'].append((q.index_select(1,held), k.clone(),v.clone(),
                                  out.index_select(1,held)))
        try:
            for block in model.blocks:
                handles.append(block.register_forward_pre_hook(before,with_kwargs=True))
                if target:
                    handles.append(block.attn1.register_forward_hook(after))
            result = run()
        finally:
            for h in handles:
                h.remove()
        if len(data['hidden'])!=LAYERS or (target and len(data['dense'])!=LAYERS):
            raise RuntimeError("Incomplete dense capture")
        return result,data

    def measure(self,model,old,data,a,step,branch):
        old_hidden,old_time,old_context = old
        time,context = data['time'],data['context']
        torch.testing.assert_close(old_context,context)
        rope,freqs = data['rope'],data['freqs']
        stale,held,cal = data['ids']
        xb,xc = old_hidden[0].clone(),data['hidden'][0].clone()
        meta,values,details,terms = [],[],[],[]
        for i,block in enumerate(model.blocks):
            info = dict(anchor=a,step=step,gap=step-a,branch=branch,layer=i+1)
            q,k,v,reference = data['dense'][i]
            d = (k,v)
            # A is exactly the previous dense layer input under its own time.
            original = project(block,old_hidden[i],old_time,rope)
            b = project(block,old_hidden[i],time,rope)
            c = project(block,data['hidden'][i],old_time,rope)
            # Run two whole trajectories from block 1. No writes to scheduler.
            xb,full_b = run_block(block,xb,context,time,freqs,rope)
            xc,full_c = run_block(block,xc,context,old_time,freqs,rope)
            if a==ANCHORS[0] and step==a+1:
                replay = project(block,data['hidden'][i],time,rope)
                for actual,expected in zip(replay,d):
                    torch.testing.assert_close(actual,expected)
            if i==0:
                for actual,expected in zip(b+c,full_b+full_c):
                    torch.testing.assert_close(actual,expected)
            with torch.autocast(device_type=q.device.type,enabled=False):
                for kind,pair1,pair2 in [('local',b,c),('stack',full_b,full_c)]:
                    for j,feature in enumerate(('K','V')):
                        details.append(dict(**info,scope=kind,feature=feature))
                        terms.append(effects(original[j].float(),pair1[j].float(),
                                             pair2[j].float(),d[j].float()))
                fresh = attention(q,k,v).float()
                base = reference.float().abs().mean().clamp_min(1e-12)
                check = (fresh-reference.float()).abs().mean()/base
                target = tuple(t.index_select(1,stale).float() for t in d)
                scales = [t.abs().mean().clamp_min(1e-12) for t in target]

                def evaluate(name, candidate):
                    mixed,errs = [],[]
                    for j,x in enumerate(candidate):
                        y = x.to(d[j].dtype)
                        mixed.append(d[j].index_copy(1,stale,y))
                        errs.append((y.float()-target[j]).abs().mean()/scales[j])
                    diff = (attention(q,*mixed).float()-fresh).abs().mean()
                    meta.append(dict(**info,policy=name))
                    values.append(torch.stack([*errs,diff/base,diff,check]))

                for name,pair in [('stale',original),('local_time',b),('local_input',c),
                                  ('stack_time',full_b),('stack_input',full_c)]:
                    evaluate(name,[x.index_select(1,stale) for x in pair])
                previous = [x.index_select(1,stale).float() for x in original]
                sampled = [now.index_select(1,cal).float()-past.index_select(1,cal).float()
                           for now,past in zip(d,original)]
                for count in SAMPLES:
                    evaluate(f'shift_{count}', [x+r[:,:count].mean(1,keepdim=True)
                                               for x,r in zip(previous,sampled)])
                evaluate('shift_oracle', [x+(now.float()-past.float()).mean(1,keepdim=True)
                                          for x,now,past in zip(previous,d,original)])
        append_rows(self.effects,details,terms,EFFECT_KEYS)
        array = append_rows(self.rows,meta,values,ERROR_KEYS)
        if array[:,-1].max()>.02:
            raise RuntimeError("Sampled fresh attention disagrees with native output")
        print(f"Measured {branch} {a}->{step}",flush=True)

    def save(self):
        n = len(ANCHORS)*len(GAPS)*LAYERS*len(BRANCHES)
        if self.history or len(self.rows)!=n*(6+len(SAMPLES)) or len(self.effects)!=4*n:
            raise RuntimeError("Incomplete time probe")
        for name,rows in [('layers',self.rows),('effects',self.effects)]:
            with (self.folder/(name+'.csv')).open('w',newline='') as fp:
                writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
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

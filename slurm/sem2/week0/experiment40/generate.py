"""Experiment 40. Read-only Wan block residual and KV replay diagnostics."""
import csv
import functools
import os
from pathlib import Path

import numpy as np
import torch

ANCHORS = (15, 20, 25)
GAPS = (1, 2, 4, 6, 8, 10)
N, LAYERS, QUERIES = 32760, 30, 512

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



def partition(n, queries):
    ids = np.random.default_rng(39).permutation(n)
    if n//4 + queries > n:
        raise ValueError("Overlapping query and stale sets")
    return ids[:n//4], ids[n//4:n//4+queries]


def attention(q,k,v):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)


COMPONENTS = ('hidden','cumulative','block','sa_raw','sa_gated','cross',
              'ffn_raw','ffn_gated','sa_regated','ffn_regated')
POLICIES = ('stale_kv','cached_hidden','cumulative','old_gates','current_gates',
            'refresh_cross','refresh_ffn','refresh_both','oracle_sa')
METRICS = ('input_rel','output_rel','k_rel','v_rel','attention_rel','attention_mae','fresh_check')


def relative(x, ref):
    return (x.float()-ref.float()).abs().mean()/ref.float().abs().mean().clamp_min(1e-9)


def compare(old, new, block_delta, project_share=False):
    old, new = old.float(), new.float()
    change = new-old
    mag = change.abs().mean(-1)[0]
    denom = old.abs().mean(-1)[0]
    ratio = mag / denom.clamp_min(1e-9)
    common = (mag.mean(),denom.mean(),(ratio < .10).float().mean())
    share = ((change*block_delta).mean()/block_delta.square().mean().clamp_min(1e-18)
             if project_share else mag.new_zeros(()))
    return torch.stack((*common,share)), ratio


def component_pairs(x0,x,y,raw,prev0,px,py,praw):
    sa,gs,ca,ff,gf = raw
    ps,pg,pc,pf,pgf = praw
    yield py, y
    yield py.float()-prev0.float(), y.float()-x0.float()
    yield py.float()-px.float(), y.float()-x.float()
    yield ps,sa
    yield ps.float()*pg,sa.float()*gs
    yield pc,ca
    yield pf,ff
    yield pf.float()*pgf,ff.float()*gf
    yield ps.float()*gs,sa.float()*gs
    yield pf.float()*gf,ff.float()*gf


def advance(block,hidden,context,time,old,now,policy):
    """Apply a candidate update to the skipped positions only."""
    sa,gs,ca,ff,gf = old
    if policy != 'old_gates':
        gs,gf = now[1],now[4]
    if policy=='oracle_sa':
        sa = now[0]
    shift,scale=(block.scale_shift_table+time.float()).chunk(6,dim=1)[3:5]
    zero=hidden.new_zeros((1,))
    norm,h=block.self_attn_residual_norm(hidden,sa,gs,zero,zero)
    if policy in ('refresh_cross','refresh_both'):
        ca=block.attn2(norm.to(hidden.dtype),context=context,context_lens=None)
    norm,h=block.cross_attn_residual_norm(h.to(hidden.dtype),ca,1,shift,scale)
    if policy in ('refresh_ffn','refresh_both'):
        ff=block.ffn(norm.to(hidden.dtype))
    return block.mlp_residual(ff,gf,h.to(hidden.dtype)).to(hidden.dtype)


def subset(raw,ids):
    return tuple(t.index_select(1,ids) if j in (0,2,3) else t
                 for j,t in enumerate(raw))


class Probe:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.step, self.seen = 0,set()
        self.history = {}
        self.rows,self.components = [],[]
        self.ids = partition(N,QUERIES)

    @torch.no_grad()
    def record(self,model,ctx,run):
        batch=ctx.forward_batch
        if batch.is_warmup:
            return run()
        t=int(ctx.current_timestep)+1
        b='uncond' if batch.is_cfg_negative else 'cond'
        if t!=self.step+1 or b in self.seen:
            raise RuntimeError("Unexpected CFG call order")
        if (batch.enable_teacache or batch.enable_spectrum or len(model.blocks)!=LAYERS
                or batch.num_inference_steps!=50 or tuple(batch.latents.shape[2:])!=(21,60,104)):
            raise ValueError("Expected dense 50-step Wan 1.3B")
        anchors=[a for a in ANCHORS if t-a in GAPS]
        if anchors or t in ANCHORS:
            result=self.instrument(model,run,t,b,anchors)
        else:
            result=run()
        self.seen.add(b)
        if len(self.seen)==2:
            self.seen.clear()
            self.step=t
            if t==50:
                self.save()
        return result

    def instrument(self,model,run,t,b,anchors):
        hooks,buffer,states=[],{},{}
        index=0
        shadow=False
        old_states={a:dict(x0=self.history[a,b,-1],x=self.history[a,b,-1],paths={},
                           stats=[],errors=[],maps=[]) for a in anchors}

        def inputs(name,which):
            def grab(module,args):
                if not shadow:
                    for key,j in zip(name,which):
                        buffer[key]=args[j].detach().clone()
            return grab

        def attention_hook(module,args,out):
            if shadow:
                return
            q,k,v=args
            if q.ndim!=4 or q.shape[:2]!=(1,N) or q.element_size()!=2 or out.shape!=q.shape:
                raise RuntimeError("Expected unsharded half precision attention")
            if 'ids' not in states:
                states['ids']=tuple(torch.as_tensor(ids,device=q.device) for ids in self.ids)
            held=states['ids'][1]
            buffer['attention']=(q.index_select(1,held),k,v,out.index_select(1,held))

        def done(block,args,kwargs,y):
            nonlocal index,shadow
            if block is not model.blocks[index]:
                raise RuntimeError("Unexpected block order")
            x,context,time,freqs=args[:4]
            if x.ndim==4:
                x=x.squeeze(1)
            if x.shape!=y.shape or x.shape[:2]!=(1,N):
                raise RuntimeError("Unexpected hidden state layout")
            raw=tuple(buffer[name] for name in ('sa','gs','ca','ff','gf'))
            if index==0:
                states['x0']=x.clone()
                if t in ANCHORS:
                    self.history[t,b,-1]=states['x0']
                rope=kwargs.get('rope_cos_sin_cache')
                states['rope']=rope if rope is not None else torch.cat(freqs,dim=-1).float().contiguous()
            shadow=True
            try:
                for a,state in old_states.items():
                    key=(a,b,index)
                    prev=self.history.pop(key) if t-a==max(GAPS) else self.history[key]
                    self.measure(block,index,context,time,states,buffer['attention'],
                                 x,y,raw,prev,state,a,t)
            finally:
                shadow=False
            if t in ANCHORS:
                self.history[t,b,index]=(y.clone(),raw,time.clone())
            buffer.clear()
            index+=1

        try:
            for block in model.blocks:
                if anchors:
                    hooks.append(block.attn1.register_forward_hook(attention_hook))
                hooks.append(block.self_attn_residual_norm.register_forward_pre_hook(inputs(('sa','gs'),(1,2))))
                hooks.append(block.cross_attn_residual_norm.register_forward_pre_hook(inputs(('ca',),(1,))))
                hooks.append(block.mlp_residual.register_forward_pre_hook(inputs(('ff','gf'),(0,1))))
                hooks.append(block.register_forward_hook(done,with_kwargs=True))
            result=run()
        finally:
            for h in hooks:
                h.remove()
        if index!=LAYERS:
            raise RuntimeError("Incomplete block capture")
        for a,state in old_states.items():
            self.finish(state,a,t,b)
            if t-a==max(GAPS):
                del self.history[a,b,-1]
        return result

    def measure(self,block,i,context,time,states,dense,x,y,raw,prev,state,a,t):
        py,praw,ptime=prev
        px=state['x']
        q,k,v,ref=dense
        stale,held=states['ids']
        rope=states['rope'].index_select(0,stale)
        def take(z):
            return z.index_select(1,stale)
        block_delta=(y.float()-x.float())-(py.float()-px.float())
        maps=[]
        for name,pair in zip(COMPONENTS,component_pairs(states['x0'],x,y,raw,state['x0'],px,py,praw),strict=True):
            summary,ratios=compare(*pair,block_delta,name in ('sa_gated','cross','ffn_gated'))
            state['stats'].append(summary)
            maps.append(ratios)
        state['maps'].append(torch.stack(maps))
        old,now=subset(praw,stale),subset(raw,stale)
        cx,cy,ox,oy=map(take,(x,y,px,py))
        if i==0:
            state['origin']=ox
            state['initial']=cx
        init,origin=state['initial'],state['origin']
        target_k,target_v=take(k),take(v)
        with torch.autocast(device_type=q.device.type,enabled=False):
            fresh=attention(q,k,v).float()
            check=relative(fresh,ref)
        if a==ANCHORS[0] and t==a+1:
            # The subset projection must preserve video positions.
            rk,rv=project(block,cx,time,rope)
            for z,r in ((rk,target_k),(rv,target_v)):
                if relative(z,r).item()>.005:
                    raise RuntimeError("Subset projection disagrees with dense KV")
        for policy in POLICIES:
            if policy in ('cached_hidden','stale_kv'):
                h,out=ox,oy
            elif policy=='cumulative':
                h,out=init+(ox-origin),init+(oy-origin)
            else:
                h=state['paths'].get(policy,init)
                out=advance(block,h,context,time,old,now,policy)
                state['paths'][policy]=out
            sk,sv=project(block,h,ptime if policy=='stale_kv' else time,rope)
            with torch.autocast(device_type=q.device.type,enabled=False):
                mixed=attention(q,k.index_copy(1,stale,sk),v.index_copy(1,stale,sv)).float()
                state['errors'].append(torch.stack([relative(h,cx),relative(out,cy),
                    relative(sk,target_k),relative(sv,target_v),relative(mixed,fresh),
                    (mixed-fresh).abs().mean(),check]))
        state['x']=py

    def finish(self,state,a,t,b):
        def array(items):
            result=torch.stack(items).detach().float().cpu().numpy()
            if not np.isfinite(result).all():
                raise RuntimeError("Non-finite results")
            return result
        stats=array(state['stats']).reshape(LAYERS,len(COMPONENTS),4)
        errors=array(state['errors']).reshape(LAYERS,len(POLICIES),len(METRICS))
        if errors[:,:,-1].max()>.02:
            raise RuntimeError("Sampled attention disagrees with dense")
        ratios=array(state['maps'])
        p50,p90=np.percentile(ratios,[50,90],axis=-1)
        for i in range(LAYERS):
            info=dict(anchor=a,step=t,gap=t-a,branch=b,layer=i+1)
            for j,name in enumerate(COMPONENTS):
                mag,base,small,share=stats[i,j].tolist()
                self.components.append(dict(**info,component=name,mae=mag,reference=base,
                    drift=mag/max(base,1e-9),median_rel=p50[i,j],p90_rel=p90[i,j],
                    below_10=small,block_share=share if name in ('sa_gated','cross','ffn_gated') else ''))
            for name,values in zip(POLICIES,errors[i],strict=True):
                self.rows.append(dict(**info,policy=name,**dict(zip(METRICS,values.tolist()))))
        # Retain per-token mean and worst layer, avoiding raw hidden-state dumps.
        np.savez_compressed(self.folder/f'drift_{a}_{t}_{b}.npz',
            components=np.array(COMPONENTS),mean=ratios.mean(0),worst=ratios.max(0),
            stale=self.ids[0],queries=self.ids[1])
        print(f"Measured {a}->{t} {b}",flush=True)

    def save(self):
        n=len(ANCHORS)*len(GAPS)*LAYERS*len(BRANCHES)
        if self.history or len(self.rows)!=n*len(POLICIES) or len(self.components)!=n*len(COMPONENTS):
            raise RuntimeError("Incomplete hidden-state probe")
        for name,rows in [('layers',self.rows),('components',self.components)]:
            with (self.folder/(name+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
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

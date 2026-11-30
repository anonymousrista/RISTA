"""Controlled input-only stress tests. Never call these genuine temporal OOD.

Synthetic intervention changes historical PREFIX items, never the held-out target.
The coherent variant is embedding-neighborhood perturbation (a diagnostic, not
proof of naturally evolving user interests). Deterministic per event and seed.
"""
import hashlib
import torch
import torch.nn.functional as F


def stable_seed(seed, event_key):
    return int.from_bytes(hashlib.sha256(f'{seed}:{event_key}'.encode()).digest()[:8],'little')%(2**63-1)


def perturb_history(seq, length, n_items, mode, seed, event_key, embedding=None, strength=2, pre_normalized=False):
    if mode=='none':return seq.clone()
    out=seq.clone();length=int(length)
    if length<3:return out
    gen=torch.Generator(device='cpu').manual_seed(stable_seed(seed,event_key))
    if mode=='mixed':mode=('noise','coherent')[int(torch.randint(0,2,(1,),generator=gen))]
    if mode=='noise':
        at=length-1
        val=int(torch.randint(1,n_items,(1,),generator=gen))
        out[at]=val if val!=int(seq[at]) else (val % (n_items-1))+1
    elif mode=='coherent':
        if embedding is None:raise ValueError('coherent perturbation requires item embedding')
        k=min(length-1,max(2,strength),n_items-1)
        emb=embedding if pre_normalized else F.normalize(embedding[1:].detach().float().cpu(),dim=-1)
        earlier=seq[:max(1,length-k)].long().cpu()
        old=F.normalize(emb[earlier[earlier>0]-1].mean(0),dim=0)
        sims=emb@old
        # choose a semantically distinct prototype from bottom 25% similarity
        pool=torch.topk(sims,k=min(max(1,n_items//4),64),largest=False).indices
        anchor=int(pool[torch.randint(0,pool.numel(),(1,),generator=gen)])
        neighbors=torch.topk(emb@emb[anchor],k=min(k+5,emb.size(0))).indices+1
        ids=neighbors[:k].to(out.device)
        out[length-k:length]=ids
    else:raise ValueError('Unknown synthetic mode: '+mode)
    return out

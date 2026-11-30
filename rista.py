"""RISTA v2: fast, stateless, leakage-safe test-time representation adaptation.

We update temporary per-row state residuals, not pretrained network weights.
The adaptation task predicts the last *observed* item from its preceding history.
At no time does this module read RecBole's unknown POS_ITEM_ID.
Analytical first-order gradients match the cross-entropy and teacher->student KL
objectives, without building a Torch autograd graph at evaluation time.
"""
from dataclasses import dataclass
from typing import Dict, Tuple
import torch
import torch.nn.functional as F

STRATEGIES = ('no_tta', 'vanilla', 'shift_only', 'reliability', 'rista')

@dataclass(frozen=True)
class RISTASettings:
    window: int = 3
    min_stable: int = 3
    shift_tau: float = .15
    temperature: float = .10
    tta_lr: float = .15
    tta_steps: int = 3
    stable_lambda: float = .30
    max_delta_norm: float = 2.0
    tta_candidates: int = 0   # 0 = exact full-vocabulary CE + KL; >0 = sampled approximate gradients
    candidate_seed: int = 2022
    min_gate: float = 0.01

    def __post_init__(self):
        if self.window < 1 or self.min_stable < 1:
            raise ValueError('window and min_stable must be >= 1')
        if self.temperature <= 0 or self.tta_lr < 0 or self.tta_steps < 0:
            raise ValueError('Invalid adaptation hyperparameters')
        if self.max_delta_norm <= 0 or self.stable_lambda < 0:
            raise ValueError('Invalid regularization hyperparameters')
        if self.tta_candidates < 0 or not (0 <= self.min_gate <= 1):
            raise ValueError('tta_candidates or min_gate invalid')


def _masked_pool(emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.unsqueeze(-1).to(emb.dtype)
    return (emb * w).sum(1) / w.sum(1).clamp_min(1.0)


@torch.no_grad()
def temporal_evidence(item_ids, lengths, item_embedding, settings: RISTASettings) -> Dict[str, torch.Tensor]:
    """Old / mid / recent windows; assume RIGHT padded item sequences as RecBole does.

    Shift distance alone is not reliability; consistency of the mid/recent shift
    directions relative to the old window supplies temporal evidence.
    """
    if item_ids.ndim != 2 or lengths.ndim != 1:
        raise ValueError('Expected [B,T] item IDs and [B] lengths')
    bsz, width = item_ids.shape
    if lengths.shape[0] != bsz or (lengths > width).any() or (lengths < 0).any():
        raise ValueError('Invalid sequence lengths')
    if (item_ids < 0).any() or (item_ids >= item_embedding.shape[0]).any():
        raise ValueError('Found item id outside real-item embedding vocabulary')
    w = settings.window
    pos = torch.arange(width, device=item_ids.device)[None, :]
    len2 = lengths.long()[:, None]
    old_mask = (pos < len2 - 2*w) & (item_ids != 0)
    mid_mask = (pos >= len2-2*w) & (pos < len2-w) & (item_ids != 0)
    new_mask = (pos >= len2-w) & (pos < len2) & (item_ids != 0)
    emb = F.embedding(item_ids, item_embedding)
    old, mid, new = (_masked_pool(emb, m) for m in (old_mask,mid_mask,new_mask))
    shift = (1 - F.cosine_similarity(old, (mid + new)*.5, dim=-1, eps=1e-8)).clamp(0,2)
    d1, d2 = mid-old, new-old
    consistency = F.cosine_similarity(d1, d2, dim=-1, eps=1e-8).clamp(-1,1)
    eligible = lengths >= 2*w+settings.min_stable
    shifted = torch.sigmoid((shift-settings.shift_tau)/settings.temperature)
    shifted = torch.where(eligible, shifted, torch.zeros_like(shifted))
    return {'shift':shift, 'consistency':consistency, 'shift_gate':shifted,
            'reliability_gate':shifted*consistency.clamp(0,1), 'eligible':eligible}


def observed_prefix_task(item_ids: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Uses input observed history x[:n] ONLY: x[:n-1] predicts x[n-1]."""
    if item_ids.ndim != 2 or lengths.ndim != 1 or (lengths < 1).any() or (lengths > item_ids.shape[1]).any():
        raise ValueError('Invalid history or lengths')
    row = torch.arange(item_ids.size(0), device=item_ids.device)
    last = lengths.long()-1
    pseudo_target = item_ids[row,last].clone()
    prefix = item_ids.clone()
    prefix[row,last] = 0
    eligible = lengths >= 2
    return prefix, (lengths.long()-1).clamp(min=1), pseudo_target, eligible


@torch.no_grad()
def choose_candidates(n_items:int, pseudo_target:torch.Tensor, count:int, seed:int) -> torch.Tensor:
    """Same candidates for all users in a batch: exact (0) or fixed-seed sampled.

    Never samples item 0 (padding), and never accesses actual next-item labels.
    Count is a lower bound if there are more distinct observed pseudo labels.
    """
    if n_items <= 1: raise ValueError('No candidate items')
    targets = torch.unique(pseudo_target.detach().cpu().long())
    targets = targets[(targets > 0) & (targets < n_items)]
    if count <= 0 or count >= n_items-1:
        return torch.arange(1,n_items, device=pseudo_target.device)
    count = max(count, len(targets))
    gen = torch.Generator(device='cpu').manual_seed(int(seed) % (2**63-1))
    # Sub-linear sampler for large catalogs; fall back to randperm for near-full sampling.
    if count > (n_items-1)*.4:
        available = torch.ones(n_items,dtype=torch.bool)
        available[0]=False;available[targets]=False
        negatives = torch.nonzero(available).squeeze(-1)
        idx = torch.randperm(negatives.numel(),generator=gen)[:count-len(targets)]
        return torch.sort(torch.cat([targets,negatives[idx]])).values.to(pseudo_target.device)
    selected = set(targets.tolist())
    while len(selected) < count:
        need = count-len(selected)
        draws = torch.randint(1,n_items,(max(16,need*2),),generator=gen)
        for item in draws.tolist():
            selected.add(item)
            if len(selected)>=count:break
    return torch.tensor(sorted(selected),device=pseudo_target.device,dtype=torch.long)



@torch.no_grad()
def analytic_state_gradient(prefix_state, delta, pseudo_target, embeddings, weights,
                            old_state=None, stable_lambda:float=0., selected_ids=None):
    """Exact CE and KL gradients when selected_ids covers the whole real catalog.

    If selected_ids is a subset, CE and KL are computed *within that subset*;
    this is NOT equivalent to exact full-vocabulary optimization.
    Returns B x D, independent by sample; zero gradient for weight==0 at delta=0.
    """
    # Compute in fp32 even if backbone has mixed precision.
    e = embeddings.float()
    state = prefix_state.float()
    delta = delta.float()
    p = pseudo_target.long()
    if selected_ids is not None:
        if e.ndim != 2 or selected_ids.ndim != 1:
            raise ValueError('selected_ids with shared embeddings must be 1D')
        e = e[selected_ids.long()]
        target_idx = torch.searchsorted(selected_ids.long(), p)
        if (target_idx >= selected_ids.numel()).any() or not torch.equal(selected_ids[target_idx],p):
            raise ValueError('Candidate set must contain pseudo targets')
    else:
        target_idx = p
    if e.ndim == 2:
        student = F.softmax((state+delta) @ e.T, -1)
        grad = weights[:,None].float() * (student @ e - e[target_idx])
        if old_state is not None and stable_lambda > 0:
            teacher = F.softmax(old_state.float() @ e.T, -1)
            regularized = F.softmax((old_state.float()+delta) @ e.T, -1)
            grad = grad + (stable_lambda*(1-weights.float()))[:,None] * ((regularized-teacher) @ e)
        return grad
    if e.ndim == 3:
        # Per-user candidate lists: sampled adaptation stays independent of other rows.
        if e.shape[0] != state.shape[0]:raise ValueError('Candidate row mismatch')
        if (target_idx >= e.shape[1]).any() or (target_idx < 0).any():raise ValueError('Invalid local targets')
        row = torch.arange(e.shape[0],device=e.device)
        student = F.softmax(torch.einsum('bd,bkd->bk',state+delta,e),-1)
        grad = weights[:,None].float() * (
            torch.einsum('bk,bkd->bd',student,e) - e[row,target_idx])
        if old_state is not None and stable_lambda > 0:
            teacher = F.softmax(torch.einsum('bd,bkd->bk',old_state.float(),e),-1)
            regularized = F.softmax(torch.einsum('bd,bkd->bk',old_state.float()+delta,e),-1)
            grad += (stable_lambda*(1-weights.float()))[:,None] * (
                torch.einsum('bk,bkd->bd',regularized-teacher,e))
        return grad
    raise ValueError('Expected 2D shared embeddings or 3D per-row candidate embeddings')



class RISTAController:
    """Frozen RecBole backbone + row-independent temporary state adaptation."""
    def __init__(self, backbone, settings: RISTASettings, record_diagnostics=False):
        self.model=backbone
        self.settings=settings
        self.record_diagnostics=record_diagnostics
        self.last_diagnostics={}
        self.reset_stats()

    def reset_stats(self):
        self.stats = {'users':0, 'weight_sum':0., 'shift_sum':0., 'updated_users':0,
                      'mean_delta_norm_sum':0., 'adaptation_candidate_count_sum':0.}

    def _stable_history(self, seq, lengths):
        stable_len = (lengths.long()-2*self.settings.window).clamp(min=1)
        pos = torch.arange(seq.shape[1], device=seq.device)[None,:]
        return seq.masked_fill(pos>=stable_len[:,None],0),stable_len

    @torch.no_grad()
    def predict(self, interaction, strategy: str):
        if strategy not in STRATEGIES:
            raise ValueError(f'Unknown strategy {strategy}')
        if self.model.training:
            raise RuntimeError('RISTA evaluation requires model.eval()')
        seq = interaction[self.model.ITEM_SEQ]
        lengths = interaction[self.model.ITEM_SEQ_LEN].long()
        # Do NOT read interaction[self.model.POS_ITEM_ID].
        embedding = self.model.item_embedding.weight[:self.model.n_items].detach().float()
        state = self.model.forward(seq,lengths).detach().float()
        if state.shape[-1] != embedding.shape[-1]:
            raise RuntimeError('Incompatible backbone hidden state and item embedding dimensions')
        self.last_diagnostics = {}
        if strategy == 'no_tta' or self.settings.tta_steps == 0:
            # E5: baseline must not pay for evidence or additional encodes.
            weights = torch.zeros_like(lengths, dtype=torch.float32)
            self._stats({'shift': weights}, weights, 0., 0)
            self._record(None, weights, torch.zeros_like(state), lengths)
            return state @ embedding.T
        evidence = temporal_evidence(seq,lengths,embedding,self.settings)
        if strategy == 'vanilla':
            weights = torch.ones_like(evidence['shift_gate'])
        elif strategy == 'shift_only':
            weights = evidence['shift_gate']
        else:
            weights = evidence['reliability_gate']
        weights = weights * (lengths>=2).to(weights.dtype)
        active = weights > self.settings.min_gate
        if not active.any():
            self._stats(evidence,weights,0.,0)
            self._record(evidence,weights,torch.zeros_like(state),lengths)
            return state @ embedding.T
        # Compute expensive prefix encodes ONLY for sequences selected for adaptation.
        prefix, prefix_len, pseudo_target, _ = observed_prefix_task(seq[active],lengths[active])
        pseudo = pseudo_target.long()
        if (pseudo <= 0).any():
            raise ValueError('Observed pseudo-target cannot be padding')
        prefix_state = self.model.forward(prefix,prefix_len).detach().float()
        w = weights[active].detach().float()
        old_state = None
        if strategy == 'rista' and self.settings.stable_lambda > 0:
            stable_seq, stable_len = self._stable_history(seq[active],lengths[active])
            old_state = self.model.forward(stable_seq,stable_len).detach().float()
        # Fixed-size deterministic per-row candidates avoid cross-user dependencies.
        # Exact (0) full-softmax path does NOT depend on batch composition either.
        if self.settings.tta_candidates <= 0 or self.settings.tta_candidates >= self.model.n_items-1:
            candidate_ids = None
            active_emb = embedding[1:]
            pseudo_local = pseudo-1
            n_candidates = active_emb.shape[0]
        else:
            per_row = [choose_candidates(self.model.n_items, pseudo[i:i+1],
                           self.settings.tta_candidates,
                           self.settings.candidate_seed+int(pseudo[i])*31+int(lengths[active][i])*17)
                       for i in range(pseudo.shape[0])]
            candidate_ids = torch.stack(per_row,dim=0)
            active_emb = embedding[candidate_ids]
            pseudo_local = torch.searchsorted(candidate_ids,pseudo.unsqueeze(-1)).squeeze(-1)
            if not torch.equal(candidate_ids.gather(1,pseudo_local[:,None]).squeeze(1),pseudo):
                raise AssertionError('Pseudo target missing from sample-specific candidate set')
            n_candidates = candidate_ids.shape[1]

        delta = torch.zeros_like(prefix_state, dtype=torch.float32)
        for _ in range(self.settings.tta_steps):
            grad = analytic_state_gradient(prefix_state,delta,pseudo_local,active_emb,w,
                                           old_state,self.settings.stable_lambda if strategy=='rista' else 0.)
            delta = delta - self.settings.tta_lr*grad
            norm = delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)
            delta = delta * (self.settings.max_delta_norm/norm).clamp(max=1.)
        adjusted = state.clone()
        adjusted[active] += delta
        full_delta = torch.zeros_like(state)
        full_delta[active] = delta
        self._record(evidence,weights,full_delta,lengths)
        self._stats(evidence,weights,float(delta.norm(dim=-1).sum()),n_candidates)
        return adjusted @ embedding.T

    def _record(self, evidence, weights, delta, lengths):
        if not self.record_diagnostics:
            return
        nan = torch.full_like(weights, float('nan'))
        active = weights > self.settings.min_gate
        self.last_diagnostics = {
            'shift': (evidence['shift'] if evidence else nan).detach(),
            'consistency': (evidence['consistency'] if evidence else nan).detach(),
            'shift_gate': (evidence['shift_gate'] if evidence else nan).detach(),
            'adaptation_weight': weights.detach(),
            'delta_norm': delta.norm(dim=-1).detach(),
            'update_steps': active.long() * self.settings.tta_steps,
            'history_length': lengths.detach(),
        }

    def _stats(self,evidence,weights,norm_sum,items):
        self.stats['users']+=weights.numel()
        self.stats['weight_sum']+=float(weights.sum())
        self.stats['shift_sum']+=float(evidence['shift'].sum())
        self.stats['updated_users']+=int((weights>self.settings.min_gate).sum())
        self.stats['mean_delta_norm_sum']+=norm_sum
        self.stats['adaptation_candidate_count_sum']+=items

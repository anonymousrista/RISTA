"""Leakage-aware held-out evaluation, using only the frozen training vocabulary.

Protocol: each future event can be appended to history *after* its prediction;
validation history is available during later test because it precedes test.
Scores are full catalog. T2ARec LOO matches RecBole's sequential full-sort
evaluation, which excludes padding but does not mask previously seen items.
Legacy global-time evaluation retains its historical seen-item mask.
Unknown future items/users are skipped.
"""
from collections import defaultdict
from bisect import bisect_left
from pathlib import Path
import csv
import json
import math
import time

import torch
from rista import RISTAController
from utils.split_temporal import read_inter
from utils.t2arec_protocol import read_inter as read_t2arec_inter
from utils.synthetic import perturb_history

TOPKS=(5,10,20)


def event_stream(manifest,split,uid_map,iid_map,max_seq, synthetic='none',seed=2022,emb=None,synthetic_strength=2):
    if split not in ('valid','test'):raise ValueError('split must be valid or test')
    train=list(read_inter(manifest['paths']['train']))
    valid=list(read_inter(manifest['paths']['valid']))
    test=list(read_inter(manifest['paths']['test'])) if split=='test' else []
    # original order is arbitrary within equal timestamps; do not allow events with
    # exactly equal timestamps to enter each other's prefix (time ties are grouped).
    rows=[(u,i,t, 'train' if t<manifest['valid_start'] else
           ('valid' if t<manifest['test_start'] else 'test'), order)
          for order,(u,i,t) in enumerate(train+valid+test)]
    rows.sort(key=lambda v:(v[2],v[4]))
    normalized_emb=(torch.nn.functional.normalize(emb[1:].detach().float().cpu(),dim=-1)
                    if synthetic in ('coherent','mixed') else None)
    histories=defaultdict(list)
    count=defaultdict(int)
    target_name='valid' if split=='valid' else 'test'
    index=0
    last_t=None; staged=[]
    for row in rows+[('__END__','__END__',float('inf'),'end',-1)]:
        if last_t is not None and row[2]!=last_t:
            # evaluate events using strictly earlier timestamps; then admit ties
            for u,i,t,phase,_ in staged:
                if phase==target_name:
                    count['future_total']+=1
                    if u not in uid_map:count['oov_user']+=1;continue
                    if i not in iid_map:count['oov_target']+=1;continue
                    hist=histories[u]
                    if not hist:count['no_history']+=1;continue
                    origin=hist[-max_seq:]
                    seq=torch.zeros(max_seq,dtype=torch.long)
                    seq[:len(origin)]=torch.tensor(origin,dtype=torch.long)
                    target=iid_map[i]
                    index+=1
                    original=seq.clone()
                    if synthetic!='none':
                        seq=perturb_history(seq,len(origin),len(iid_map),synthetic,seed,f'{u}|{i}|{t}|{index}',
                                            embedding=normalized_emb,pre_normalized=True,strength=synthetic_strength)
                    yield {'user':u,'item':i,'timestamp':t,'sequence':seq,'original':original,
                           'length':len(origin),'target':target,'repeat':target in hist,'event_index':index},count
            for u,i,t,phase,_ in staged:
                if u in uid_map and i in iid_map:
                    histories[u].append(iid_map[i])
                else:count['history_oov_excluded']+=1
            staged=[]
        if row[3]=='end':break
        staged.append(row);last_t=row[2]



def t2arec_event_stream(manifest,split,uid_map,iid_map,max_seq,
                        synthetic='none',seed=2022,emb=None,synthetic_strength=2):
    """Paper LOO: exactly one held-out event per user and split.

    Validation input: train prefix. Test input: train + observed validation
    interaction. Never includes the current test target. User histories are
    chronological even if different users' heldout events interleave in time.
    """
    if split not in ('valid','test'):raise ValueError('Expected valid/test')
    prior=defaultdict(list)
    stats=defaultdict(int)
    for user,item,t,idx in read_t2arec_inter(manifest['paths']['train']):
        if item in iid_map:prior[user].append(iid_map[item])
        else:stats['history_oov_excluded']+=1
    if split=='test':
        for user,item,t,idx in read_t2arec_inter(manifest['paths']['valid']):
            if item in iid_map:prior[user].append(iid_map[item])
            else:stats['history_oov_excluded']+=1
    events=list(read_t2arec_inter(manifest['paths'][split]))
    events.sort(key=lambda x:(x[2],x[0],x[3]))
    boundaries=manifest['test_time_segments']['boundary_inclusive_timestamps']
    normalized_emb=(torch.nn.functional.normalize(emb[1:].detach().float().cpu(),dim=-1)
                    if synthetic in ('coherent','mixed') else None)
    for idx,(u,i,t,original_idx) in enumerate(events,1):
        stats['split_total']+=1
        if u not in uid_map:stats['oov_user']+=1;continue
        if i not in iid_map:stats['oov_target']+=1;continue
        hist=prior[u]
        if not hist:stats['no_history']+=1;continue
        origin=hist[-max_seq:]
        seq=torch.zeros(max_seq,dtype=torch.long)
        seq[:len(origin)]=torch.tensor(origin,dtype=torch.long)
        target=iid_map[i]
        original=seq.clone()
        if synthetic!='none':
            seq=perturb_history(seq,len(origin),len(iid_map),synthetic,seed,
                  f'{split}|{u}|{i}|{t}|{idx}',embedding=normalized_emb,pre_normalized=True,strength=synthetic_strength)
        # Test segments follow Figure 2 and do not affect training/validation splits.
        bucket=f'T{bisect_left(boundaries,t)+1}' if split=='test' else 'ALL'
        yield {'user':u,'item':i,'timestamp':t,'sequence':seq,'original':original,
               'length':len(origin),'target':target,'repeat':target in hist,
               'event_index':idx,'segment':bucket},stats


def _rank_metrics(rank, row):
    result={}
    for k in TOPKS:
        hit=int(rank<=k)
        result[f'hit@{k}']=hit
        result[f'ndcg@{k}']=float(1/math.log2(rank+1)) if hit else 0.
        result[f'mrr@{k}']=1/rank if hit else 0.
    return result


def _mask_scores_for_rank(score, original, length, target, protocol):
    """Apply the candidate policy used by the matching evaluation protocol."""
    score = score.clone()
    score[0] = -torch.inf
    if protocol == 'global_temporal_v3':
        seen = set(original[:length].tolist()) - {0, target}
        if seen:
            score[list(seen)] = -torch.inf
    return score


def temporal_evaluate(model,settings,manifest_path,split,strategies,batch_size=64,
                      synthetic='none',synthetic_seed=2022,per_event_path=None,max_events=0,synthetic_strength=2):
    from utils.runner_extensions import load_protocol
    manifest,_=load_protocol(manifest_path)
    if manifest.get('protocol') not in ('global_temporal_v3','t2arec_loo_v1'):
        raise ValueError('Unsupported protocol for heldout evaluation')
    dataset=getattr(model,'_rista_training_dataset',None)
    if dataset is None:raise ValueError('Pass the train-fitted RecBole Dataset via model._rista_training_dataset')
    uid_map=dataset.field2token_id[dataset.uid_field]
    iid_map=dataset.field2token_id[dataset.iid_field]
    model.eval();device=next(model.parameters()).device
    max_seq=int(model.max_seq_length) if hasattr(model,'max_seq_length') else int(dataset.config['MAX_ITEM_LIST_LENGTH'])
    bsz=batch_size
    controller=RISTAController(model,settings,record_diagnostics=per_event_path is not None)
    per_event_path=Path(per_event_path) if per_event_path else None
    sink=per_event_path.open('w',encoding='utf-8',newline='') if per_event_path else None
    writer=None
    tally={s:defaultdict(float) for s in strategies}
    totals={s:0 for s in strategies}
    segment_tally={s:defaultdict(lambda:defaultdict(float)) for s in strategies}
    segment_total={s:defaultdict(int) for s in strategies}
    eval_time={s:0. for s in strategies}
    stats={}
    records=[];counts=defaultdict(int)
    embedding=model.item_embedding.weight[:model.n_items].detach().float()

    def flush():
        nonlocal writer
        if not records:return
        seq=torch.stack([r['sequence'] for r in records]).to(device)
        lens=torch.tensor([r['length'] for r in records],device=device,dtype=torch.long)
        labels=[r['target'] for r in records]
        interaction={model.ITEM_SEQ:seq,model.ITEM_SEQ_LEN:lens}
        # direct per-row full-sort, NEVER allow currently-held-out label as a feature
        for strategy in strategies:
            controller.reset_stats()
            if device.type=='cuda':torch.cuda.synchronize(device)
            before=time.perf_counter()
            with torch.no_grad():scores=controller.predict(interaction,strategy)
            if device.type=='cuda':torch.cuda.synchronize(device)
            diagnostics={k:v.cpu().tolist() for k,v in controller.last_diagnostics.items()}
            # RecBole sequential full-sort masks padding only; legacy temporal
            # evaluation also excludes observed items except a repeat target.
            for row_idx,r in enumerate(records):
                score=_mask_scores_for_rank(scores[row_idx],r['original'],r['length'],
                                            r['target'],manifest['protocol'])
                target=labels[row_idx]
                v=score[target].item()
                # deterministic tie-break by ascending item ID, full-catalog rank
                rank=int(((score>v) | ((score==v) & (torch.arange(score.numel(),device=device)<target))).sum())+1
                metrics=_rank_metrics(rank,r)
                for k,val in metrics.items():tally[strategy][k]+=val
                totals[strategy]+=1
                segment=r.get('segment','ALL')
                for k,val in metrics.items():segment_tally[strategy][segment][k]+=val
                segment_total[strategy][segment]+=1
                if sink:
                    out={'strategy':strategy,'event_index':r['event_index'],'user':r['user'],
                         'timestamp':r['timestamp'],'target':r['item'],
                         'synthetic':synthetic,'segment':segment,'rank':rank,'repeat_target':r['repeat'],
                         'modified_history_items':int((r['sequence']!=r['original']).sum()),
                         **{k:v[row_idx] for k,v in diagnostics.items()},**metrics}
                    if writer is None: writer=csv.DictWriter(sink,fieldnames=list(out));writer.writeheader()
                    writer.writerow(out)
            if device.type=='cuda':torch.cuda.synchronize(device)
            eval_time[strategy]+=time.perf_counter()-before
            summary=stats.setdefault(strategy,defaultdict(float))
            for key,value in controller.stats.items():summary[key]+=float(value)
        records.clear()

    try:
        event_generator=(t2arec_event_stream if manifest['protocol']=='t2arec_loo_v1' else event_stream)
        for ev,count in event_generator(manifest,split,uid_map,iid_map,max_seq,synthetic,synthetic_seed,embedding,synthetic_strength):
            records.append(ev);counts=count
            if len(records)>=bsz:flush()
            if max_events and sum(totals.values())//len(strategies)+len(records)>=max_events:break
        flush()
    finally:
        if sink:sink.close()
    if not sum(totals.values()):raise RuntimeError('No warm-start future interactions evaluated; audit temporal split and train-only filtering.')
    rows=[]
    for strategy in strategies:
        n=totals[strategy];s=stats.get(strategy,{})
        row={'protocol':manifest['protocol'],'phase':split,'dataset':manifest['source_dataset'],
             'segment':'ALL',
             'backbone':model.__class__.__name__,'strategy':strategy,
             'synthetic':synthetic,'evaluated_events':n,'eval_seconds':eval_time[strategy],
             'events_per_second':n/max(eval_time[strategy],1e-9),
             'updated_fraction':s.get('updated_users',0)/max(1,n),
             'avg_adaptation_weight':s.get('weight_sum',0)/max(1,n),
             'avg_shift':s.get('shift_sum',0)/max(1,n),
             'mean_delta_norm':s.get('mean_delta_norm_sum',0)/max(1,n),
             **{k:v/n for k,v in tally[strategy].items()},
             **{k:int(v) for k,v in counts.items()}}
        rows.append(row)
        if manifest['protocol']=='t2arec_loo_v1' and split=='test':
            for segment in ('T1','T2','T3','T4'):
                ns=segment_total[strategy][segment]
                if ns==0:continue
                sr=row.copy()
                sr.update({'segment':segment,'evaluated_events':ns,
                           'eval_seconds':None,'events_per_second':None,
                           'updated_fraction':None,'avg_adaptation_weight':None,
                           'avg_shift':None,'mean_delta_norm':None,
                           **{k:v/ns for k,v in segment_tally[strategy][segment].items()}})
                rows.append(sr)
    return rows

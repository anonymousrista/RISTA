"""T2ARec-paper-aligned chronological leave-one-out protocol.

Based on T2ARec §5.1: interactions are ordered by user timestamp;
for each eligible user, train=all but last two, valid=penultimate,
test=last. This release uses iterative user/item 5-core filtering.

Figure 2 is a *diagnostic*, NOT a different train/valid/test split:
sort held-out test events by timestamp into four near-equal-count
segments, keeping equal timestamps in the same segment.

Tie-policy: when a user has multiple events at the same second,
keep the file's original row order. No fake time or inferred ordering.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA = ['user_id:token','item_id:token','timestamp:float']


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
    return h.hexdigest()


def read_inter(path):
    with open(path,encoding='utf-8',newline='') as f:
        rdr=csv.DictReader(f,delimiter='\t')
        names={name.split(':',1)[0]:name for name in rdr.fieldnames or []}
        for field in ('user_id','item_id','timestamp'):
            if field not in names:raise ValueError(f'Missing required RecBole field {field}: {path}')
        for n,row in enumerate(rdr):
            u=row[names['user_id']].strip();i=row[names['item_id']].strip()
            if not u or not i:raise ValueError(f'Empty user/item in source line {n+2}')
            t=float(row[names['timestamp']])
            if not math.isfinite(t):raise ValueError(f'Nonfinite timestamp at line {n+2}')
            yield u,i,t,n


def k_core(rows,min_user,min_item):
    """Reproducible iterative k-core. Does not infer additional events."""
    rows=list(rows)
    audit=[]
    for j in range(1000):
        ucnt=Counter(x[0] for x in rows)
        icnt=Counter(x[1] for x in rows)
        reduced=[x for x in rows if ucnt[x[0]]>=min_user and icnt[x[1]]>=min_item]
        audit.append({'iteration':j+1,'before':len(rows),'after':len(reduced)})
        if len(reduced)==len(rows):break
        rows=reduced
    else:raise RuntimeError('k-core did not converge')
    return rows,audit


def test_time_segments(test_times,num_segments=4):
    """Timestamp-ordered approximate equal-count test partition, never break ties."""
    counts=Counter(float(t) for t in test_times)
    if len(counts)<num_segments:
        raise ValueError(f'Only {len(counts)} distinct test timestamps, cannot construct {num_segments} ordered segments')
    values=sorted(counts)
    total=sum(counts.values());current=0;start=0
    boundaries=[];per_segment=[]
    for k in range(1,num_segments):
        remaining=num_segments-k
        goal=total*k/num_segments
        candidates=[]
        count_after=current
        for idx in range(start,len(values)-remaining):
            count_after+=counts[values[idx]]
            candidates.append((abs(count_after-goal),idx,count_after))
            if count_after>=goal:break
        _,idx,count_after=min(candidates,key=lambda c:(c[0],c[1]))
        boundaries.append(values[idx])  # inclusive end of segment
        per_segment.append(count_after-current)
        current=count_after;start=idx+1
    per_segment.append(total-current)
    if any(n==0 for n in per_segment):raise ValueError('Empty test timestamp segment')
    return {'boundary_inclusive_timestamps':boundaries,'counts':per_segment,
            'rule':'sort held-out users test events globally by real timestamps; 4 near-equal-count groups, ties not split'}


def create_split(source,out,name,min_user=10,min_item=10):
    source=Path(source).resolve();out=Path(out).resolve()
    if not source.is_file():raise FileNotFoundError(source)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a NEW empty protocol directory: {out}')
    if min_user<3 or min_item<1:raise ValueError('Invalid k-core thresholds')
    original=list(read_inter(source))
    filtered,audit=k_core(original,min_user,min_item)
    if not filtered:raise ValueError('No interactions left after k-core')
    # Stable source row order breaks within-user equal-timestamp ties.
    filtered.sort(key=lambda r:(r[0],r[2],r[3]))
    groups=defaultdict(list)
    for row in filtered:groups[row[0]].append(row)
    if min(len(v) for v in groups.values())<3:raise ValueError('User with <3 interactions after filtering')
    train=[];valid=[];test=[];tie_valid=0;tie_test=0;tie_count=0
    for user,events in groups.items():
        train.extend(events[:-2]);valid.append(events[-2]);test.append(events[-1])
        tie_valid+=int(events[-3][2]==events[-2][2]);tie_test+=int(events[-2][2]==events[-1][2])
        tie_count+=len(events)-len(set(e[2] for e in events))
    segments=test_time_segments([e[2] for e in test])
    out.mkdir(parents=True,exist_ok=True)
    clean_name=f'{name}_t2arec'
    recbole_dir=out/'recbole'/clean_name
    recbole_dir.mkdir(parents=True,exist_ok=True)
    paths={'full':recbole_dir/f'{clean_name}.inter',
           'train':out/'audit_train.inter',
           'valid':out/'audit_valid.inter',
           'test':out/'audit_test.inter'}
    def write_file(dest,rows):
        with dest.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(SCHEMA)
            for u,i,t,n in rows:w.writerow((u,i,repr(t)))
    write_file(paths['full'],filtered)
    for key,values in [('train',train),('valid',valid),('test',test)]:write_file(paths[key],values)
    # Strictly check per-user assignment after writing. All data is visible only
    # through full .inter to RecBole; its TO+LS manages the model's train/valid/test.
    assert len(train)+len(valid)+len(test)==len(filtered)
    assert len(valid)==len(test)==len(groups)
    manifest={'protocol':'t2arec_loo_v1','dataset':clean_name,'source_dataset':name,
        'source_path':os.path.relpath(source,out),'source_sha256':sha256(source),
        'recbole_root':'recbole',
        'paths':{k:str(p.relative_to(out)) for k,p in paths.items()},
        'count':{'source':len(original),'full':len(filtered),'train':len(train),'valid':len(valid),'test':len(test)},
        'n_users':len(groups),'n_items':len({row[1] for row in filtered}),
        'repaired_sha256':sha256(paths['full']),
        'audit_sha256':{k:sha256(paths[k]) for k in ('train','valid','test')},
        'min_user':min_user,'min_item':min_item,'k_core_audit':audit,
        'timestamp_tie_policy':'source row order within the SAME user and timestamp; raw timestamp unchanged',
        'timestamp_tie_event_pairs':tie_count,
        'valid_boundary_tied_users':tie_valid,
        'test_boundary_tied_users':tie_test,
        'test_time_segments':segments,
        'recbole_eval_args':{'order':'TO','split':{'LS':'valid_and_test'},'mode':'full'},
        'notes':['T2ARec §5.1 user-level chronological leave-one-out: last two events are valid and test.',
                 'Figure 2 four ordered test segments are a diagnostic, NOT global-time holdout.',
                 'RecBole must load full .inter, not audit_train.inter, to avoid double LOO.',
                 'Timestamp ties have ambiguous real order; source order is deterministic, never invent timestamps.']}
    dest=out/'manifest.json'
    dest.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    return dest


def main():
    p=argparse.ArgumentParser(description='Repair order / k-core and build paper-aligned T2ARec LOO protocol')
    p.add_argument('--source',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--min_user',type=int,default=10)
    p.add_argument('--min_item',type=int,default=10)
    a=p.parse_args();path=create_split(a.source,a.out,a.name,a.min_user,a.min_item)
    m=json.loads(path.read_text())
    print('T2AREC_LOO_MANIFEST',path)
    print(json.dumps({k:m[k] for k in ('count','n_users','n_items','timestamp_tie_event_pairs','valid_boundary_tied_users','test_boundary_tied_users','test_time_segments')},indent=2))


if __name__=='__main__':main()

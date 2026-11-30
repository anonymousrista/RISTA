"""Construct a *global timestamp* train/validation/test dataset with frozen train vocab.

Only train.inter is supplied to RecBole. The future CSVs are evaluation-only.
The train-only fields are deliberately limited to uid, iid and timestamp.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FIELDS=('user_id','item_id','timestamp')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as fh:
        for part in iter(lambda:fh.read(1048576),b''):h.update(part)
    return h.hexdigest()


def read_inter(path):
    with open(path,encoding='utf-8',newline='') as fh:
        reader=csv.DictReader(fh,delimiter='\t')
        if reader.fieldnames is None: raise ValueError('Empty .inter')
        fields={name.split(':')[0]:name for name in reader.fieldnames}
        if not set(FIELDS)<=set(fields):raise ValueError('Missing RecBole fields: '+str(set(FIELDS)-set(fields)))
        for r in reader:
            yield r[fields['user_id']],r[fields['item_id']],float(r[fields['timestamp']])


def create_split(source, destination, name, valid_fraction=.10, test_fraction=.10, min_train_events=5):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if not (0<valid_fraction<.5 and 0<test_fraction<.5 and valid_fraction+test_fraction<.5):
        raise ValueError('Set fractions between 0 and .5, sum < .5')
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Destination must be a fresh, empty folder: '+str(destination))
    rows=list(read_inter(source))
    if len(rows)<100:raise ValueError('Too few interactions for a global split')
    times=np.array([r[2] for r in rows],dtype=np.float64)
    if not np.isfinite(times).all():raise ValueError('NaN/inf timestamps are forbidden')
    # pick quantile boundaries *between distinct timestamps*, keeping ties in one split
    sorted_t=np.sort(times)
    v_idx=int(len(rows)*(1-test_fraction-valid_fraction))
    t_idx=int(len(rows)*(1-test_fraction))
    valid_start=float(sorted_t[v_idx]);test_start=float(sorted_t[t_idx])
    if valid_start>=test_start:raise ValueError('Insufficient unique timestamps at cutoffs')
    destination.mkdir(parents=True,exist_ok=True)
    dataset_name=f'{name}_temporal'
    train_dir=destination/'recbole'/dataset_name;train_dir.mkdir(parents=True)
    paths={
        'train':train_dir/f'{dataset_name}.inter',
        'valid':destination/'valid_events.tsv',
        'test':destination/'test_events.tsv'}
    writers={};handles=[];counts={'train':0,'valid':0,'test':0}
    try:
        for label,fp in paths.items():
            f=fp.open('w',encoding='utf-8',newline='');handles.append(f)
            w=csv.writer(f,delimiter='\t');w.writerow(['user_id:token','item_id:token','timestamp:float'])
            writers[label]=w
        for user,item,t in rows:
            label='train' if t<valid_start else ('valid' if t<test_start else 'test')
            writers[label].writerow([user,item,format(t,'.15g')]);counts[label]+=1
    finally:
        for fh in handles:fh.close()
    train_users={u for u,i,t in rows if t<valid_start}
    train_items={i for u,i,t in rows if t<valid_start}
    valid_rows=[(u,i) for u,i,t in rows if valid_start<=t<test_start]
    test_rows=[(u,i) for u,i,t in rows if t>=test_start]
    overlaps=lambda pairs:{'known_users':sum(u in train_users for u,i in pairs),
                           'known_items':sum(i in train_items for u,i in pairs),
                           'warm_events':sum(u in train_users and i in train_items for u,i in pairs)}
    manifest={'protocol':'global_temporal_v3','dataset':dataset_name,'source_dataset':name,
        'source_path':str(source),'source_sha256':sha256(source),
        'paths':{k:str(p.resolve()) for k,p in paths.items()},
        'recbole_root':str((destination/'recbole').resolve()),
        'valid_start':valid_start,'test_start':test_start,
        'count':counts,'warm_coverage':{'valid':overlaps(valid_rows),'test':overlaps(test_rows)},
        'min_train_events_requested':min_train_events,
        'notes':'RecBole may apply train-only k-core filters; future OOV events are counted and skipped. Train-only internal LS controls checkpoint selection.'}
    out=destination/'manifest.json';out.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    return out


def main():
    p=argparse.ArgumentParser(description='Global chronological split (NO FUTURE IN TRAIN FILE)')
    p.add_argument('--source',required=True,help='RecBole .inter from local disk')
    p.add_argument('--out',required=True,help='NEW empty destination directory')
    p.add_argument('--name',required=True,help='Original dataset name, e.g. ml-1m')
    p.add_argument('--valid_fraction',type=float,default=.10)
    p.add_argument('--test_fraction',type=float,default=.10)
    a=p.parse_args()
    out=create_split(a.source,a.out,a.name,a.valid_fraction,a.test_fraction)
    print('GLOBAL_TEMPORAL_MANIFEST',out)
    print(out.read_text())

if __name__=='__main__':main()

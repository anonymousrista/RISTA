"""V3 integration helpers and explicit, fail-closed protocol compatibility checks."""
from pathlib import Path
import json
import hashlib


def load_protocol(path):
    """Load a portable, manifest-relative protocol for copied server deployments."""
    if not path:raise ValueError('Paper protocol requires --split_manifest')
    p=Path(path).resolve();m=json.loads(p.read_text(encoding='utf-8'))
    if m.get('protocol') not in ('global_temporal_v3','t2arec_loo_v1'):
        raise ValueError('Unknown protocol file')
    keys=('full','train','valid','test') if m['protocol']=='t2arec_loo_v1' else ('train','valid','test')
    for key in keys:
        candidate=Path(m['paths'][key])
        # Relative paths travel with manifest. Existing absolute paths support legacy v3 files.
        resolved=(p.parent/candidate).resolve() if not candidate.is_absolute() else candidate
        if not resolved.exists():raise FileNotFoundError(resolved)
        m['paths'][key]=str(resolved)
    if m['protocol']=='t2arec_loo_v1' and 'repaired_sha256' in m:
        if fingerprint(m['paths']['full'])!=m['repaired_sha256']:
            raise ValueError('Repaired RecBole full .inter changed since paper split was generated')
        for split,digest in m.get('audit_sha256',{}).items():
            if fingerprint(m['paths'][split])!=digest:
                raise ValueError(f'{split} audit split changed since paper split was generated')
    root=Path(m['recbole_root'])
    m['recbole_root']=str((p.parent/root).resolve() if not root.is_absolute() else root)
    return m,p


def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def ensure_identity(checkpoint,protocol,train_file=None,manifest=None,allow_untracked=False,train_mode=None,backbone=None,seed=None):
    """Prevent loading a different train-only vocabulary against a pretraining checkpoint."""
    check=Path(checkpoint).resolve()
    meta=check.parent/'training_identity.json'
    if not meta.exists():
        if allow_untracked:return
        raise ValueError('Missing checkpoint identity sidecar: '+str(meta))
    stored=json.loads(meta.read_text(encoding='utf-8'))
    if stored.get('protocol')!=protocol:raise ValueError('Checkpoint protocol mismatch')
    for field,value in [('train_mode',train_mode),('backbone',backbone),('seed',seed)]:
        if value is not None and stored.get(field)!=value:raise ValueError(f'Checkpoint identity mismatch for {field}: saved={stored.get(field)}, requested={value}')
    if train_file is not None and stored.get('train_sha256')!=fingerprint(train_file):
        raise ValueError('Training .inter content changed after checkpoint creation')
    if manifest and stored.get('source_sha256')!=manifest.get('source_sha256'):
        raise ValueError('Source dataset fingerprint does not match checkpoint')
    return stored

"""Train SASRec and evaluate ML-100K with and without RISTA."""
import argparse, json, time, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', nargs='?', default='run', choices=['run', 'prepare', 'train', 'evaluate'])
    ap.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    ap.add_argument('--seed', type=int, default=2022, choices=range(2022, 2027))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--phase', choices=['valid', 'test'], default='test')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    if a.action in ('prepare', 'run'):
        subprocess.run([sys.executable, '-m', 'utils.prepare_data', '--download'], cwd=ROOT, check=True)
        if a.action == 'prepare':
            return
    if a.action == 'run':
        base = a.output or ROOT / 'outputs' / f'seed_{a.seed}'
        common = ['--seed', str(a.seed), '--device', a.device, '--config', str(a.config.resolve())]
        subprocess.run([sys.executable, str(ROOT / 'main.py'), 'train', *common, '--output', str(base / 'train')], check=True)
        subprocess.run([sys.executable, str(ROOT / 'main.py'), 'evaluate', *common, '--checkpoint', str(base / 'train/model.pth'), '--phase', a.phase, '--output', str(base / 'evaluate')], check=True)
        return
    import yaml
    import torch
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.model.sequential_recommender import SASRec
    from recbole.trainer import Trainer
    from recbole.utils import init_seed
    from rista import RISTASettings
    from utils.runner_extensions import load_protocol, fingerprint
    from utils.temporal_eval import temporal_evaluate
    settings_all = yaml.safe_load(a.config.read_text())
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if a.device == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA unavailable: use --device cpu')
    out = a.output or ROOT / 'outputs' / f'{a.action}_{a.seed}_{a.phase}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    mp = ROOT / 'data' / 'protocol' / 'manifest.json'
    (m, _) = load_protocol(mp)
    cfg = settings_all['training'].copy()
    cfg.update(seed=a.seed, data_path=m['recbole_root'], checkpoint_dir=str(out / 'checkpoints'), use_gpu=a.device == 'cuda', gpu_id=0)
    c = Config(model=SASRec, config_dict=cfg)
    init_seed(a.seed, True)
    dataset = create_dataset(c)
    (train, valid, _) = data_preparation(c, dataset)
    init_seed(a.seed + c['local_rank'], True)
    model = SASRec(c, train.dataset).to(c['device'])
    start = time.time()
    if a.action == 'train':
        trainer = Trainer(c, model)
        (score, metrics) = trainer.fit(train, valid, saved=True, show_progress=False)
        blob = torch.load(trainer.saved_model_file, map_location='cpu', weights_only=False)
        torch.save({'state_dict': blob['state_dict']}, out / 'model.pth')
        result = {'portable_checkpoint': str(out / 'model.pth'), 'seed': a.seed, 'best_valid_score': score, 'valid_metrics': metrics, 'checkpoint': trainer.saved_model_file, 'seconds': time.time() - start}
    else:
        ck = a.checkpoint or ROOT / 'outputs' / f'seed_{a.seed}' / 'train' / 'model.pth'
        blob = torch.load(ck, map_location='cpu', weights_only=True)
        model.load_state_dict(blob['state_dict'])
        model.eval()
        model.requires_grad_(False)
        model._rista_training_dataset = train.dataset
        settings = settings_all['rista'].copy()
        settings['candidate_seed'] = a.seed
        rows = temporal_evaluate(model, RISTASettings(**settings), mp, a.phase, ('no_tta', 'rista'), batch_size=settings_all['evaluation_batch_size'], per_event_path=out / 'events.csv')
        result = {'seed': a.seed, 'checkpoint_sha256': fingerprint(ck), 'data_sha256': m['repaired_sha256'], 'settings': settings, 'rows': rows, 'seconds': time.time() - start}
    (out / 'result.json').write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))
if __name__ == '__main__':
    main()

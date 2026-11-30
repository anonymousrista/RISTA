# RISTA

RISTA: Reliability-Guided Interest Shift Adaptation for Sequential Recommendation

## Run

Use Python 3.10 and a compatible PyTorch/CUDA installation.

```bash
pip install -r requirements.txt
python main.py
```

This downloads ML-100K from GroupLens, prepares the data, trains SASRec, and evaluates the same checkpoint with and without RISTA. 

For the five seeds:

```bash
for seed in 2022 2023 2024 2025 2026; do
  python main.py --seed "$seed"
done
```

To evaluate an existing checkpoint without training:

```bash
python main.py prepare
python main.py evaluate --checkpoint outputs/seed_2022/train/model.pth --output outputs/check_2022
```

Change training and adaptation settings in `config.yaml`. `main.py` is the entry point, `rista.py` contains the method, and `utils/` contains data and evaluation helpers. No pretrained weights are distributed. Fresh training may differ across environments.

##main results

Test mean ± sample standard deviation over seeds 2022–2026.

| Model | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|---|---|
| SASRec  | 0.0649 ± 0.0083 | 0.1192 ± 0.0118 | 0.2076 ± 0.0341 | 0.0374 ± 0.0054 | 0.0548 ± 0.0063 | 0.0771 ± 0.0113 |
| SASRec + RISTA | 0.0776 ± 0.0070 | 0.1446 ± 0.0117 | 0.2433 ± 0.0159 | 0.0469 ± 0.0038 | 0.0682 ± 0.0054 | 0.0930 ± 0.0065 |

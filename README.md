# RISTA

SASRec + RISTA on MovieLens-100K. RISTA freezes the trained backbone and adapts a temporary state residual using observed history, without the prediction target.

## Run

Use Python 3.10 and a compatible PyTorch/CUDA installation.

```bash
pip install -r requirements.txt
python main.py
```

This downloads ML-100K from GroupLens, prepares the data, trains SASRec, and evaluates the same checkpoint with and without RISTA. Results and per-event scores are saved in `outputs/seed_2022/`. Use `--device cpu` without CUDA. Nonempty output directories are not overwritten.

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

## Protocol and main results

ML-100K: iterative 5-core, maximum sequence length 50, user-level chronological leave-one-out, full-catalog ranking (padding excluded; observed real items retained). Timestamp ties retain source order. After filtering: 943 users, 1,349 items, 99,287 interactions; Train/Valid/Test = 97,401/943/943. Data is downloaded from its original provider; see `THIRD_PARTY_NOTICES.md`.

Test mean ± sample standard deviation over seeds 2022–2026; one complete configuration supplies all six metrics. Per-seed records are in `results.json`.

| Model | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|---|---|
| SASRec (original reference) | 0.0649 ± 0.0083 | 0.1192 ± 0.0118 | 0.2076 ± 0.0341 | 0.0374 ± 0.0054 | 0.0548 ± 0.0063 | 0.0771 ± 0.0113 |
| SASRec + RISTA (selected configuration) | 0.0776 ± 0.0070 | 0.1446 ± 0.0117 | 0.2433 ± 0.0159 | 0.0469 ± 0.0038 | 0.0682 ± 0.0054 | 0.0930 ± 0.0065 |

The original SASRec row uses batch 512 / learning rate 0.0001; SASRec + RISTA uses batch 256 / learning rate 0.001. This main-table comparison includes backbone tuning and historical Test-informed selection, so it does not isolate adaptation gain. The evaluator also reports No-TTA from the same checkpoint. The release includes main results only.

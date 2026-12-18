# Kazakhstani Banking App Reviews Classifier (KZ / RU / Mixed)

Multiclass sentiment and topic classification for Kazakhstani banking app reviews (`positive`, `app_bug`, `transactions`, `service_conditions`). Models are trained strictly on non-Kaspi banks (**Halyk, Forte, BCC, Freedom, Bereke**) and evaluated once on a manually labeled, leakage-free **Kaspi.kz** held-out test set to measure real cross-bank and multilingual (Russian / Kazakh / Code-switched) generalization.

## Labeling Guidelines
- **`positive`** — overall praise or satisfaction without a concrete complaint.
- **`app_bug`** — crashes, freezes, login/verification failures, and UI/UX defects.
- **`transactions`** — failed transfers, payments, QR/ATM issues, and missing or delayed funds.
- **`service_conditions`** — fees, commissions, cashback/bonuses, credit/installment terms, and customer support.
- **Priority rule:** If a review combines general praise with a concrete complaint (e.g., *"great app, but commissions are too high"*), the complaint category takes priority over `positive`.

## Trained Weights & One-Cell Inference Demo
- **Trained Weights (`mdistilbert_ft_weighted`):** [Download from Google Drive (`mdistilbert_ft_weighted_weights.zip`, 480 MB)](https://drive.google.com/file/d/1wWNoWtsydgDFFo7Pxo3g7j40x_oqmyxE/view?usp=sharing)
- **One-Cell Inference Demo:** Open [`demo_inference.ipynb`](demo_inference.ipynb) and run the single cell — it automatically downloads the weights, unpacks them, and classifies Russian, Kazakh, and mixed-language banking reviews.

## Dataset & Leakage Prevention
- **Train / Val pool:** 564 non-Kaspi reviews (`data/train.csv`: 451, `data/val.csv`: 113) split 80/20 via `StratifiedGroupKFold` grouped by `author_hash` (**0** author overlap).
- **Held-out Test set:** 117 manually labeled Kaspi.kz reviews (`data/test.csv`), verified for **0** exact or near-duplicate overlap (`TF-IDF cosine > 0.85`) against train/val.
- **Class imbalance:** `app_bug` (191 train / 47 val), `positive` (124 / 31), `service_conditions` (70 / 18), `transactions` (66 / 17).
- **PII & hygiene:** Personal identifiers (phone numbers, card-like sequences, emails) are masked prior to modeling.
- **AI-use statement:** Draft labels for the non-Kaspi training/validation pool were assisted by AI batch pre-labeling with manual review; `data/test.csv` was manually labeled and frozen prior to model training. All experiments, training runs, and error analyses were executed directly on the project pipeline.

## Final Comparison (Selected Strictly by `val_macro_f1`)

All checkpoints and the final model were selected strictly on `val_macro_f1` before running a single held-out evaluation on `data/test.csv`. Best values per column are highlighted in **bold**.

| Run | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Test F1 (RU) | Test F1 (KZ) | Test Acc (Mixed, n=14) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mdistilbert_ft_weighted` | **0.6352** | 0.7080 | **0.5747** | 0.6154 | **0.5879** | 0.5997 | 0.5000 |
| `bilstm_base` | 0.6346 | 0.6991 | 0.4465 | 0.5556 | 0.4822 | 0.3963 | 0.5714 |
| `mdistilbert_maxlen32` | 0.6258 | 0.7080 | 0.5439 | 0.5897 | 0.4836 | **0.6469** | 0.5000 |
| `mdistilbert_ft_s42` | 0.6177 | 0.7080 | 0.4722 | 0.5299 | 0.4581 | 0.5083 | 0.5000 |
| `mdistilbert_ft_s123` | 0.6161 | **0.7168** | 0.5556 | **0.6239** | 0.5308 | 0.5772 | 0.6429 |
| `bilstm_weighted` | 0.6159 | 0.6637 | 0.5374 | 0.6068 | 0.5353 | 0.4750 | **0.8571** |
| `mdistilbert_high_lr` | 0.5903 | 0.6903 | 0.5395 | 0.5812 | 0.4738 | 0.6149 | 0.6429 |
| `mdistilbert_frozen` | 0.5069 | 0.5929 | 0.3551 | 0.4103 | 0.4222 | 0.2479 | 0.2857 |

## Key Findings & Error Analysis (`mdistilbert_ft_weighted`, 45/117 errors)
- **Class weighting is the main performance driver:** Balanced `CrossEntropyLoss` lifted Test Macro-F1 from `0.4722` to `0.5747` (`+10.25 pp`) for `mDistilBERT` and from `0.4465` to `0.5374` (`+9.09 pp`) for `BiLSTM`.
- **Cross-bank & Kazakh transfer:** Subword representations in `mDistilBERT` outperformed `bilstm_base` on unseen Kaspi.kz reviews by `+12.82 pp` Macro-F1 overall (`0.5747` vs `0.4465`) and `+20.34 pp` F1 on Kazakh reviews (`0.5997` vs `0.3963`).
- **Frozen encoder negative result:** Freezing the pretrained backbone (`mdistilbert_frozen`) degraded Test Macro-F1 to `0.3551` (and `0.2479` on Kazakh), confirming full fine-tuning is required for domain adaptation.
- **Seed variance & hyperparameters:** Without class weighting, changing the random seed (`s42` vs `s123`) caused noticeable test variance (`0.4722` vs `0.5556`) due to the small training set (`n=451`), while a high learning rate (`3e-4`) hurt validation performance (`0.5903`).
- **Primary error modes on Kaspi.kz:**
  1. **"Praise + but" structure (`service_conditions` → `positive`):** Reviews containing strong positive words alongside fee/bonus complaints (e.g., *"% бонус маленький, а так все операций отлично и удобно"*, *"Комиссия басқа банктерден көп демесең жақсы 👍"*).
  2. **UX vs. transaction boundary (`transactions` ↔ `app_bug`):** Payment or transfer constraints phrased as feature/UI requests (e.g., minimum transfer threshold, missing Samsung Wallet, ATM screen prompt).
  3. **Out-of-domain Kaspi entities:** Bank-specific services unseen during training (e.g., voice assistant *"Руслан"* misclassified as `app_bug`, installment terms misclassified as `transactions`).

## Visual Results

### Validation Curves
![Validation Curves](experiments/plots/val_curves.png)

### Confusion Matrices (Held-Out Kaspi.kz Test)
![Confusion Matrix — mDistilBERT Weighted](experiments/plots/cm_mdistilbert_ft_weighted.png)
![Confusion Matrix — BiLSTM Baseline](experiments/plots/cm_bilstm_base.png)

## Project Structure
- `data/` — `train.csv`, `val.csv`, `test.csv`
- `scripts/` — scraping, preprocessing, and leak-free split scripts
- `src/` — `utils.py`, `train_lstm.py`, `train_transformer.py`, `evaluate.py`
- `experiments/` — per-run configs, training histories, metrics, plots (`plots/`), `summary_results.csv`, and error analysis CSVs
- `predictions/` — per-run test predictions
- `train_colab.ipynb` — reproducible Google Colab (T4 GPU) training notebook
- `requirements.txt` — Python dependencies
- `demo_inference.ipynb` — one-cell inference demo loading the trained Google Drive weights

## How to Reproduce
```bash
pip install -r requirements.txt

# 1. Baseline: BiLSTM from scratch
python src/train_lstm.py --run_name bilstm_base --epochs 20 --seed 42
python src/train_lstm.py --run_name bilstm_weighted --epochs 20 --use_class_weights --seed 42

# 2. Primary model: mDistilBERT full fine-tuning & ablations
python src/train_transformer.py --run_name mdistilbert_ft_weighted --epochs 6 --lr 3e-5 --max_len 160 --use_class_weights --seed 42
python src/train_transformer.py --run_name mdistilbert_ft_s42 --epochs 6 --lr 3e-5 --max_len 160 --seed 42
python src/train_transformer.py --run_name mdistilbert_ft_s123 --epochs 6 --lr 3e-5 --max_len 160 --seed 123
python src/train_transformer.py --run_name mdistilbert_frozen --epochs 8 --lr 1e-3 --max_len 160 --freeze_encoder --seed 42
python src/train_transformer.py --run_name mdistilbert_high_lr --epochs 6 --lr 3e-4 --max_len 160 --seed 42
python src/train_transformer.py --run_name mdistilbert_maxlen32 --epochs 6 --lr 3e-5 --max_len 32 --seed 42

# 3. Single held-out evaluation on Kaspi.kz + plots & error analysis
python src/evaluate.py
```
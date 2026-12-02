# Deep Learning for Sequential Data

This repository contains two independent tasks. Run training commands from the repository root. For GPU training, use a Colab GPU runtime; Task 2 uses TensorFlow and Task 3 uses PyTorch.

## Repository structure

```text
data/
├── raw/                         # Source datasets (not tracked)
└── processed/
    ├── electricity_utc.csv      # Task 2 data
    └── orand_car/               # Task 3 arrays, manifests, and config
notebooks/
├── t2_inspect_EDA.ipynb
├── t2_preprocessing.py
├── t3_orand_EDA.ipynb
├── t3_orand_preprocess.py
├── models/                      # Model definitions
└── train/                       # Training scripts
outputs/
├── t2_electricity_gru/
└── t3_cnn_bilstm_seq2seq/
```

## Task 2 — Electricity forecasting

Forecast the next five hourly `Consumption` values from the previous 168 hours of electricity demand and generation data. The processed dataset is `data/processed/electricity_utc.csv`; preprocessing uses chronological train/validation/test splits.

Train the GRU encoder-decoder with attention, or disable attention:

```bash
python -m notebooks.train.t2_train_gru
python -m notebooks.train.t2_train_gru --no-attention
```

The script saves model checkpoints and training plots under `outputs/t2_electricity_gru/`, then prints test metrics for the model and seasonal-naive baseline.

### Test results

| Model | R² | NSE | MAE (MWh) | RMSE (MWh) |
|---|---:|---:|---:|---:|
| Baseline | 0.7021 | 0.7021 | 348.22 | 521.56|
| With attention | 0.9232 | 0.9232 | 199.42 | 264.87 |
| Without attention | 0.9017 | 0.9017 | 213.79 | 299.66 |

## Task 3 — ORAND-CAR digit recognition

Recognize handwritten digit strings (2–8 digits) in ORAND-CAR check images using a CNN-BiLSTM encoder-decoder, with or without attention. Preprocessed arrays are stored with Git LFS (about 658 MB total).

### Prepare data in Colab

Select a GPU runtime, then clone the repository and fetch the LFS files:

```python
!git clone https://github.com/nhung112/dl-seqforecast.git
%cd /content/dl-seqforecast
!git lfs install
!git lfs pull
```

If the preprocessed `.npy` files are unavailable, regenerate them:

```bash
python -m notebooks.t3_orand_preprocess
```

This requires the original ORAND-CAR images under `data/raw/ORAND-CAR-2014/`; raw images are not included in the repository. If the metadata is missing too, run `notebooks/t3_orand_EDA.ipynb` first.

### Train and results

```bash
python -m notebooks.train.t3_train_cnn_bilstm_attention
python -m notebooks.train.t3_train_cnn_bilstm_attention --no-attention
```

Results are saved under `outputs/t3_cnn_bilstm_seq2seq/`. The current test results for seed 42 are:

| Model | Test EMA | Test CER |
|---|---:|---:|
| With attention | 89.36% | 2.51% |
| Without attention | 73.78% | 8.23% |

EMA is exact-match accuracy; CER is character error rate. Retraining may produce different results, especially if preprocessing is rerun and creates a new split.

ORAND-CAR-2014 is licensed under CC BY-NC-ND 4.0. Review the dataset license before using or redistributing it.

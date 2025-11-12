# 🧠 Sequence Modeling Experiments for Sentiment Classification

> *Comparing RNN, LSTM, and BiLSTM architectures with different hyperparameters to analyze their impact on text classification performance.*

---

### 📘 Overview
This project was completed as part of **DATA 641 – Deep Learning for Data Science** at the **University of Maryland**.  
It explores how architecture type, activation function, optimizer choice, sequence length, and gradient clipping affect model performance on a sentiment classification task.

All experiments were implemented in **TensorFlow 2 / Keras** and evaluated under a controlled, reproducible setup.

---

### Key Features
- Unified experimental framework (`run_experiments.py`)
- Automatic results logging (`.csv`, `.md`)
- Reproducibility via fixed random seeds
- Hardware and environment snapshot (`results/hardware.txt`)
- Visualization utilities for:
  - Accuracy / F1 vs Sequence Length  
  - Training Loss vs Epochs (best & worst)

---

## 📂 Project Structure

```text
Data641-Assignment3/
│
├── scripts/
│   ├── preprocess.py
│   ├── models.py
│   ├── run_experiments.py
│   ├── plot_results.py
│   ├── plot_loss_curves.py
│   └── hardware_report.py
│
├── results/
│   ├── metrics.csv
│   ├── metrics.md
│   ├── hardware.txt
│   └── plots/
│       ├── acc_f1_vs_seqlen.png
│       ├── loss_best_model.png
│       └── loss_worst_model.png
│
└── README.md


---

### 🚀 How to Run

#### Create & activate environment
```bash
conda create -n dl-env python=3.10 -y
conda activate dl-env
pip install tensorflow numpy pandas scikit-learn matplotlib psutil tabulate

### Run experiments

python scripts/run_experiments.py --which architecture --epochs 3 --export-md
python scripts/run_experiments.py --which activation --epochs 3 --export-md
python scripts/run_experiments.py --which optimizer  --epochs 3 --export-md
python scripts/run_experiments.py --which seqlen     --epochs 3 --export-md
python scripts/run_experiments.py --which clip       --epochs 3 --export-md

#### Generate plots & hardware report

python scripts/plot_results.py
python scripts/plot_loss_curves.py
python scripts/hardware_report.py

### Results Summary

| Factor               | Model  | Activation | Optimizer | Seq Len |  Clip |   Accuracy |   F1 Macro | Time/Epoch (s) |
| :------------------- | :----- | :--------- | :-------- | :-----: | :---: | ---------: | ---------: | -------------: |
| **SeqLen**           | LSTM   | tanh       | Adam      | **100** | False | **0.8359** | **0.8359** |          16.25 |
| SeqLen               | LSTM   | tanh       | Adam      |    25   | False |     0.7411 |     0.7395 |          10.88 |
| **Optimizer**        | LSTM   | tanh       | RMSprop   |    50   | False | **0.8088** | **0.8088** |          13.69 |
| Optimizer            | LSTM   | tanh       | Adam      |    50   | False |     0.7902 |     0.7897 |          12.34 |
| Optimizer            | LSTM   | tanh       | SGD       |    50   | False |     0.5029 |     0.3465 |           8.94 |
| **Activation**       | LSTM   | Sigmoid    | Adam      |    50   | False | **0.8044** | **0.8044** |        2176.64 |
| Activation           | LSTM   | ReLU       | Adam      |    50   | False |     0.6042 |     0.5516 |        2006.53 |
| **Architecture**     | BiLSTM | tanh       | Adam      |    50   | False | **0.7808** | **0.7785** |          88.44 |
| Architecture         | RNN    | tanh       | Adam      |    50   | False |     0.7454 |     0.7420 |        1449.86 |
| **Stability (Clip)** | LSTM   | tanh       | Adam      |    50   |  True |     0.7939 |     0.7939 |          13.06 |

### Quick Insights

✅ Best Overall Model: LSTM (tanh, Adam, SeqLen = 100) — Acc = 0.836, F1 = 0.836

🧩 Optimizers: RMSprop ≈ Adam ≫ SGD

🧠 Activations: Sigmoid & Tanh stable; ReLU unstable in recurrent units

🔁 Architectures: BiLSTM improves over RNN but slightly behind tuned LSTM

🧷 Gradient Clipping: Adds stability; accuracy nearly identical to unclipped

### Hardware & Environment

{
  "platform": "macOS-15.6-arm64",
  "machine": "Apple M3 (16 GB RAM)",
  "tensorflow_version": "2.16.2",
  "gpu": "Metal backend"
}

#### Reproducibility

import torch, random, numpy as np
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


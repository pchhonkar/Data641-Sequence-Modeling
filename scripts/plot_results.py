# scripts/plot_results.py
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

Path("results/plots").mkdir(parents=True, exist_ok=True)
df = pd.read_csv("results/metrics.csv")

# Filter to just the SeqLen sweep rows
seq_df = df[df["Factor"]=="SeqLen"].copy()
if seq_df.empty:
    print("No SeqLen results found. Run: python scripts/run_experiments.py --which seqlen --epochs 3")
    raise SystemExit

# Sort by SeqLen for nicer plots
seq_df = seq_df.sort_values("SeqLen")

# Accuracy vs Sequence Length
plt.figure()
plt.plot(seq_df["SeqLen"], seq_df["Accuracy"], marker="o")
plt.title("Accuracy vs Sequence Length")
plt.xlabel("Sequence Length")
plt.ylabel("Accuracy")
plt.grid(True, alpha=0.3)
plt.savefig("results/plots/accuracy_vs_seqlen.png", bbox_inches="tight")

# F1 vs Sequence Length
plt.figure()
plt.plot(seq_df["SeqLen"], seq_df["F1_macro"], marker="o")
plt.title("Macro F1 vs Sequence Length")
plt.xlabel("Sequence Length")
plt.ylabel("Macro F1")
plt.grid(True, alpha=0.3)
plt.savefig("results/plots/f1_vs_seqlen.png", bbox_inches="tight")

print("Saved plots to results/plots/")

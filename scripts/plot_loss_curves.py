# scripts/plot_loss_curves.py
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

metrics = pd.read_csv("results/metrics.csv")
hist_dir = Path("results/histories")
Path("results/plots").mkdir(parents=True, exist_ok=True)

if metrics.empty or not hist_dir.exists():
    print("Missing metrics or histories. Run experiments first.")
    raise SystemExit

# Define "best" and "worst" by Accuracy then F1 as tiebreaker
best_row = metrics.sort_values(["Accuracy", "F1_macro"], ascending=[False, False]).iloc[0]
worst_row = metrics.sort_values(["Accuracy", "F1_macro"], ascending=[True, True]).iloc[0]

def plot_loss_for_run(run_row, tag):
    run_id = run_row["RunID"]
    hist_path = hist_dir / f"{run_id}.csv"
    if not hist_path.exists():
        print(f"History not found for {run_id}")
        return
    hist = pd.read_csv(hist_path)
    # Training Loss
    plt.figure()
    plt.plot(hist["loss"], marker="o", label="train loss")
    if "val_loss" in hist.columns:
        plt.plot(hist["val_loss"], marker="o", label="val loss")
    title = f"{tag} Loss vs Epochs\n{run_row['Model']} | act={run_row['Activation']} | opt={run_row['Optimizer']} | L={int(run_row['SeqLen'])} | clip={bool(run_row['Clip'])}"
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    out = Path("results/plots") / f"loss_{tag.lower().replace(' ','_')}.png"
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")

plot_loss_for_run(best_row, "Best Model")
plot_loss_for_run(worst_row, "Worst Model")

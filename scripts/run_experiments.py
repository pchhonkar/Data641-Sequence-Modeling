# scripts/run_experiments.py
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import argparse, time, random
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import tensorflow as tf

from scripts.preprocess import load_and_tokenize
from scripts.models import build_model

BASELINE = {
    "model_type": "LSTM",
    "activation": "tanh",
    "optimizer": "adam",
    "seq_len": 50,
    "clip": False,
}

def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    tf.random.set_seed(seed)

def _run_id(cfg):
    return f"{cfg['model_type']}_{cfg['activation']}_{cfg['optimizer']}_L{cfg['seq_len']}_clip{int(cfg['clip'])}"

def train_eval(cfg, epochs=3, batch_size=32, dropout=0.5, hidden_size=64, small=False):
    print(f"\n>>> TRAINING CFG: {cfg} | epochs={epochs}, batch={batch_size}, small={small}")

    # load data
    X_train, y_train, X_test, y_test, _ = load_and_tokenize(maxlen=cfg["seq_len"])

    
    X_train = np.asarray(X_train, dtype=np.int32)
    X_test  = np.asarray(X_test,  dtype=np.int32)
    y_train = np.asarray(y_train, dtype=np.float32)
    y_test  = np.asarray(y_test,  dtype=np.float32)

    if small:
        X_train, y_train = X_train[:5000], y_train[:5000]
        X_test,  y_test  = X_test[:2000],  y_test[:2000]

    clipnorm = 1.0 if cfg["clip"] else None

    model = build_model(
        model_type=cfg["model_type"],
        activation=cfg["activation"],
        optimizer=cfg["optimizer"],
        input_length=cfg["seq_len"],  
        vocab_size=10_000,
        embed_dim=100,
        hidden_size=hidden_size,
        dropout=dropout,
        clipnorm=clipnorm,
    )

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size, epochs=epochs,
        validation_split=0.2, verbose=1
    )
    dur = time.time() - t0
    tpe = dur / max(1, epochs)

    y_prob = model.predict(X_test, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    print(f">>> DONE: acc={acc:.4f}, f1_macro={f1m:.4f}, time/epoch={tpe:.2f}s")

    # save per-epoch history for plotting
    run_id = _run_id(cfg)
    hist_dir = Path("results/histories"); hist_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history.history).to_csv(hist_dir / f"{run_id}.csv", index=False)

    return acc, f1m, tpe, run_id

def df_to_markdown(df: pd.DataFrame) -> str:
    out = df[["Model","Activation","Optimizer","SeqLen","Clip","Accuracy","F1_macro","Time_per_epoch_s"]].copy()
    out["Clip"] = out["Clip"].map({True:"Yes", False:"No"})
    out = out.rename(columns={"SeqLen":"Seq Length","F1_macro":"F1","Time_per_epoch_s":"Epoch Time (s)"})
    for c in ["Accuracy","F1","Epoch Time (s)"]:
        out[c] = out[c].astype(float).round(4 if c!="Epoch Time (s)" else 1)
    return out.to_markdown(index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--which", type=str, default="architecture",
                        choices=["architecture","activation","optimizer","seqlen","clip","all"])
    parser.add_argument("--export-md", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    Path("results").mkdir(parents=True, exist_ok=True)

    
    out_csv = Path("results/metrics.csv")
    existing = set()
    rows = []
    if out_csv.exists():
        try:
            df_prev = pd.read_csv(out_csv)
            for rid in df_prev.get("RunID", []):
                existing.add(rid)
            rows.extend(df_prev.to_dict(orient="records"))
            print(f"Resuming with {len(existing)} existing runs found.")
        except Exception:
            pass

    def run_and_log(factor_name, cfg):
        rid = _run_id(cfg)
        if rid in existing:
            print(f">>> SKIP (already done): {rid}")
            return
        acc, f1m, tpe, run_id = train_eval(cfg, args.epochs, args.batch, args.dropout, args.hidden, args.small)
        row = {
            "Factor": factor_name,
            "Model": cfg["model_type"],
            "Activation": cfg["activation"],
            "Optimizer": cfg["optimizer"],
            "SeqLen": cfg["seq_len"],
            "Clip": cfg["clip"],
            "Accuracy": acc,
            "F1_macro": f1m,
            "Time_per_epoch_s": tpe,
            "RunID": run_id,
        }
        rows.append(row)
        # incremental save after each run
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        if args.export_md:
            Path("results").mkdir(exist_ok=True)
            Path("results/metrics.md").write_text(df_to_markdown(pd.DataFrame(rows)))

    # sweeps
    if args.which in ("architecture","all"):
        for arch in ["RNN", "LSTM", "BiLSTM"]:
            cfg = {**BASELINE, "model_type": arch}
            run_and_log("Architecture", cfg)

    if args.which in ("activation","all"):
        for act in ["sigmoid","relu","tanh"]:
            cfg = {**BASELINE, "activation": act}
            run_and_log("Activation", cfg)

    if args.which in ("optimizer","all"):
        for opt in ["adam","sgd","rmsprop"]:
            cfg = {**BASELINE, "optimizer": opt}
            run_and_log("Optimizer", cfg)

    if args.which in ("seqlen","all"):
        for L in [25, 50, 100]:
            cfg = {**BASELINE, "seq_len": L}
            run_and_log("SeqLen", cfg)

    if args.which in ("clip","all"):
        for on in [False, True]:
            cfg = {**BASELINE, "clip": on}
            run_and_log("Stability(clip)", cfg)

    print(f"\n Metrics saved to {out_csv.resolve()}")
    if args.export_md and out_csv.exists():
        print(f"Markdown table saved to {Path('results/metrics.md').resolve()}")

if __name__ == "__main__":
    main()

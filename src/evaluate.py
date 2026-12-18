import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_lstm import BiLSTMClassifier, ReviewLSTMDataset
from train_transformer import ReviewHFDataset
from utils import ID2LABEL, LABEL2ID, LABELS, compute_metrics, save_json


@torch.no_grad()
def predict_run(run_dir, test_df, device):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    if cfg["model_type"] == "bilstm":
        with open(os.path.join(run_dir, "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        ds = ReviewLSTMDataset(test_df["text"], None, vocab, cfg["max_len"])
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        model = BiLSTMClassifier(
            vocab_size=cfg["vocab_size"],
            emb_dim=cfg["emb_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout=cfg["dropout"],
            num_classes=len(LABELS),
        ).to(device)
        model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device))
        model.eval()
        probs_all = []
        for batch in loader:
            logits = model(batch["input_ids"].to(device), batch["mask"].to(device))
            probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())
    else:
        best_dir = os.path.join(run_dir, "best_model")
        tokenizer = AutoTokenizer.from_pretrained(best_dir)
        model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
        model.eval()
        ds = ReviewHFDataset(test_df["text"], None, tokenizer, cfg["max_len"])
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        probs_all = []
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())

    probs = np.vstack(probs_all)
    preds = probs.argmax(axis=-1)
    confs = probs.max(axis=-1)
    return preds, confs


def plot_cm(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=25, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_curves(run_dirs, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, rdir in run_dirs.items():
        hpath = os.path.join(rdir, "history.json")
        if not os.path.exists(hpath):
            continue
        with open(hpath, encoding="utf-8") as f:
            hist = json.load(f)
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["loss"] for h in hist], marker="o", label=name)
        axes[1].plot(ep, [h["macro_f1"] for h in hist], marker="o", label=name)
    axes[0].set_title("Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv("data/test.csv", encoding="utf-8-sig")
    y_true = np.array([LABEL2ID[l] for l in test_df["label"]])

    os.makedirs("predictions", exist_ok=True)
    os.makedirs("experiments/plots", exist_ok=True)

    run_names = sorted(
        d for d in os.listdir("experiments")
        if os.path.isfile(os.path.join("experiments", d, "config.json"))
    )

    summary = []
    all_preds = {}

    for run_name in run_names:
        rdir = os.path.join("experiments", run_name)
        with open(os.path.join(rdir, "val_metrics.json"), encoding="utf-8") as f:
            val_m = json.load(f)

        preds, confs = predict_run(rdir, test_df, device)
        all_preds[run_name] = (preds, confs)
        test_m = compute_metrics(y_true, preds)

        # Метрики по языковым группам (для mixed < 20 считаем accuracy + count, не F1)
        lang_stats = {}
        for lg in ["ru", "kz", "mixed"]:
            idx = (test_df["lang"] == lg).values
            n_lg = int(idx.sum())
            if n_lg >= 20:
                m_lg = compute_metrics(y_true[idx], preds[idx])
                lang_stats[f"test_f1_{lg}"] = round(m_lg["macro_f1"], 4)
                lang_stats[f"test_acc_{lg}"] = round(m_lg["accuracy"], 4)
            else:
                lang_stats[f"test_acc_{lg}_n{n_lg}"] = round(float((y_true[idx] == preds[idx]).mean()), 4)

        save_json({"overall": test_m, "by_lang": lang_stats}, os.path.join(rdir, "test_metrics.json"))

        pred_df = test_df[["id", "text", "lang", "label"]].copy()
        pred_df["pred_label"] = [ID2LABEL[p] for p in preds]
        pred_df["confidence"] = np.round(confs, 4)
        pred_df["correct"] = pred_df["label"] == pred_df["pred_label"]
        pred_df.to_csv(f"predictions/{run_name}_test_preds.csv", index=False, encoding="utf-8-sig")

        row = {
            "run_name": run_name,
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "val_acc": round(val_m["accuracy"], 4),
            "test_macro_f1": round(test_m["macro_f1"], 4),
            "test_acc": round(test_m["accuracy"], 4),
            **lang_stats,
        }
        summary.append(row)

    summary_df = pd.DataFrame(summary).sort_values("val_macro_f1", ascending=False)
    summary_df.to_csv("experiments/summary_results.csv", index=False, encoding="utf-8-sig")
    print("\n=== FINAL COMPARISON (sorted strictly by Val Macro-F1) ===")
    print(summary_df.to_string(index=False))

    # Строим графики и выгрузку ошибок для лучшей модели (выбранной строго по Val) и базового BiLSTM
    best_run = summary_df.iloc[0]["run_name"]
    for target in set([best_run] + [r for r in run_names if r.startswith("bilstm_base")]):
        preds, confs = all_preds[target]
        plot_cm(
            y_true,
            preds,
            f"Confusion Matrix (Kaspi Test) — {target}",
            f"experiments/plots/cm_{target}.png",
        )
        err_df = test_df[["id", "text", "lang", "label"]].copy()
        err_df["pred_label"] = [ID2LABEL[p] for p in preds]
        err_df["confidence"] = np.round(confs, 4)
        err_df = err_df[err_df["label"] != err_df["pred_label"]].sort_values("confidence", ascending=False)
        err_df.to_csv(f"experiments/error_analysis_{target}.csv", index=False, encoding="utf-8-sig")

    selected_curves = {r: os.path.join("experiments", r) for r in run_names}
    plot_curves(selected_curves, "experiments/plots/val_curves.png")
    print(f"\nBest Val-selected run: {best_run}")
    print("Saved plots to experiments/plots/ and error analysis CSVs to experiments/.")


if __name__ == "__main__":
    main()
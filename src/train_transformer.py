import argparse
import os

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from utils import LABEL2ID, LABELS, compute_metrics, get_class_weights, save_json, set_seed


class ReviewHFDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=160):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = list(labels) if labels is not None else None

    def __len__(self):
        return self.encodings["input_ids"].size(0)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, preds, trues = 0.0, [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y = batch["labels"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        trues.extend(y.cpu().tolist())
    metrics = compute_metrics(trues, preds)
    metrics["loss"] = total_loss / len(trues)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--model_name", type=str, default="distilbert-base-multilingual-cased")
    p.add_argument("--max_len", type=int, default=160)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--use_class_weights", action="store_true")
    p.add_argument("--freeze_encoder", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv("data/train.csv", encoding="utf-8-sig")
    val_df = pd.read_csv("data/val.csv", encoding="utf-8-sig")
    y_train = [LABEL2ID[l] for l in train_df["label"]]
    y_val = [LABEL2ID[l] for l in val_df["label"]]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = ReviewHFDataset(train_df["text"], y_train, tokenizer, args.max_len)
    val_ds = ReviewHFDataset(val_df["text"], y_val, tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS)
    ).to(device)

    if args.freeze_encoder:
        for param in model.base_model.parameters():
            param.requires_grad = False

    weights = get_class_weights(y_train, device) if args.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    out_dir = os.path.join("experiments", args.run_name)
    best_dir = os.path.join(out_dir, "best_model")
    os.makedirs(out_dir, exist_ok=True)

    best_f1 = -1.0
    best_metrics = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item() * len(y)

        tr_loss /= len(train_ds)
        val_metrics = evaluate_loader(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, **val_metrics})
        print(
            f"[{args.run_name}] Epoch {epoch:02d}/{args.epochs} | "
            f"tr_loss={tr_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_metrics = val_metrics
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    config = vars(args)
    config["model_type"] = "transformer"
    save_json(config, os.path.join(out_dir, "config.json"))
    save_json(history, os.path.join(out_dir, "history.json"))
    save_json(best_metrics, os.path.join(out_dir, "val_metrics.json"))
    print(f"--> Best {args.run_name} Val Macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
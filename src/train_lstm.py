import argparse
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from utils import LABEL2ID, LABELS, compute_metrics, get_class_weights, save_json, set_seed

TOKEN_RE = re.compile(r"[а-яёәіңғүұқөһa-z0-9]+", re.IGNORECASE)


def tokenize(text: str):
    return TOKEN_RE.findall(str(text).lower())


def build_vocab(texts, min_freq=2, max_vocab=15000):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, freq in counter.most_common(max_vocab):
        if freq >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict, max_len: int):
    tokens = tokenize(text)[:max_len]
    ids = [vocab.get(t, 1) for t in tokens]
    if not ids:
        ids = [1]
    mask = [1] * len(ids)
    pad_len = max_len - len(ids)
    if pad_len > 0:
        ids += [0] * pad_len
        mask += [0] * pad_len
    return ids, mask


class ReviewLSTMDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=128):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids, mask = encode_text(self.texts[idx], self.vocab, self.max_len)
        item = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "mask": torch.tensor(mask, dtype=torch.float32),
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden_dim=128, num_layers=2, dropout=0.3, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, num_classes),
        )

    def forward(self, input_ids, mask):
        x = self.emb_drop(self.embedding(input_ids))
        out, _ = self.lstm(x)
        m = mask.unsqueeze(-1)
        mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        max_pool = out.masked_fill(m == 0, -1e9).max(dim=1).values
        feat = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(feat)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, preds, trues = 0.0, [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["mask"].to(device)
        y = batch["label"].to(device)
        logits = model(ids, mask)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        trues.extend(y.cpu().tolist())
    metrics = compute_metrics(trues, preds)
    metrics["loss"] = total_loss / len(trues)
    return metrics, preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--emb_dim", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--use_class_weights", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv("data/train.csv", encoding="utf-8-sig")
    val_df = pd.read_csv("data/val.csv", encoding="utf-8-sig")
    y_train = [LABEL2ID[l] for l in train_df["label"]]
    y_val = [LABEL2ID[l] for l in val_df["label"]]

    vocab = build_vocab(train_df["text"], min_freq=2)
    train_ds = ReviewLSTMDataset(train_df["text"], y_train, vocab, args.max_len)
    val_ds = ReviewLSTMDataset(val_df["text"], y_val, vocab, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        num_classes=len(LABELS),
    ).to(device)

    weights = get_class_weights(y_train, device) if args.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    out_dir = os.path.join("experiments", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    save_json(vocab, os.path.join(out_dir, "vocab.json"))

    best_f1 = -1.0
    best_metrics = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["mask"].to(device)
            y = batch["label"].to(device)
            logits = model(ids, mask)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(y)

        tr_loss /= len(train_ds)
        val_metrics, _ = evaluate_loader(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, **val_metrics})
        print(
            f"[{args.run_name}] Epoch {epoch:02d}/{args.epochs} | "
            f"tr_loss={tr_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_metrics = val_metrics
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))

    config = vars(args)
    config["model_type"] = "bilstm"
    config["vocab_size"] = len(vocab)
    save_json(config, os.path.join(out_dir, "config.json"))
    save_json(history, os.path.join(out_dir, "history.json"))
    save_json(best_metrics, os.path.join(out_dir, "val_metrics.json"))
    print(f"--> Best {args.run_name} Val Macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
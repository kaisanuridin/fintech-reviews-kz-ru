import json
import os
import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

LABELS = ["positive", "app_bug", "transactions", "service_conditions"]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(LABELS)}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_class_weights(y_ids, device):
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=np.array(y_ids),
    )
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_metrics(y_true, y_pred):
    per_class = f1_score(
        y_true, y_pred, labels=list(range(len(LABELS))), average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_f1": {LABELS[i]: float(per_class[i]) for i in range(len(LABELS))},
    }


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
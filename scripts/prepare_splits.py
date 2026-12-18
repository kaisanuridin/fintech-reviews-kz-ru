import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

ALLOWED_LABELS = {"positive", "app_bug", "transactions", "service_conditions"}

def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().strip())

pool = pd.read_csv("data/train_pool.csv", encoding="utf-8-sig")
labels = pd.read_csv("data/labels_raw.csv", encoding="utf-8-sig")
test_df = pd.read_csv("data/test.csv", encoding="utf-8-sig")

labels["label"] = labels["label"].astype(str).str.strip()
labels = labels.drop_duplicates(subset=["row_id"], keep="last")

df = pool.merge(labels, on="row_id", how="inner")
df = df[df["label"].isin(ALLOWED_LABELS)].copy()
df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

# Доп. проверка на PII и точные дубликаты
df = df[~df["text"].str.contains(r"\+?\d[\d\-\s\(\)]{8,}", regex=True)]
df["norm"] = df["text"].map(norm)
df = df.drop_duplicates(subset=["norm"])

# Исключаем любые точные и near-duplicate пересечения с test.csv
test_norms = set(test_df["text"].map(norm))
df = df[~df["norm"].isin(test_norms)].reset_index(drop=True)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
all_texts = list(df["norm"]) + list(test_df["text"].map(norm))
X = vec.fit_transform(all_texts)
sim = cosine_similarity(X[: len(df)], X[len(df) :])
max_sim = sim.max(axis=1)
near_dups = (max_sim > 0.85).sum()
df = df[max_sim <= 0.85].drop(columns=["norm"]).reset_index(drop=True)

# Сплит 80/20 с сохранением баланса классов и без пересечения авторов
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, val_idx = next(sgkf.split(df, df["label"], groups=df["author_hash"]))

train_df = df.iloc[train_idx].copy().reset_index(drop=True)
val_df = df.iloc[val_idx].copy().reset_index(drop=True)

train_df.insert(0, "id", range(1, len(train_df) + 1))
val_df.insert(0, "id", range(1, len(val_df) + 1))

cols = ["id", "text", "label", "source", "author_hash"]
train_df[cols].to_csv("data/train.csv", index=False, encoding="utf-8-sig")
val_df[cols].to_csv("data/val.csv", index=False, encoding="utf-8-sig")

author_overlap = len(set(train_df["author_hash"]) & set(val_df["author_hash"]))
print(f"Removed near-duplicates vs test (>0.85): {near_dups}")
print(f"Author overlap between train & val: {author_overlap}")
print(f"Saved -> train: {len(train_df)} | val: {len(val_df)} | total: {len(train_df) + len(val_df)}")
print("\nTrain class distribution:\n", train_df["label"].value_counts())
print("\nVal class distribution:\n", val_df["label"].value_counts())
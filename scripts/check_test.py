import re
import pandas as pd

df = pd.read_csv("data/test.csv", encoding="utf-8-sig")
allowed_labels = {"positive", "app_bug", "transactions", "service_conditions"}
allowed_langs = {"ru", "kz", "mixed"}

assert list(df.columns) == ["id", "text", "lang", "label", "source"], f"Wrong columns: {list(df.columns)}"
assert df.isna().sum().sum() == 0, "Found empty/NaN cells!"
assert set(df["label"]).issubset(allowed_labels), f"Unknown labels: {set(df['label']) - allowed_labels}"
assert set(df["lang"]).issubset(allowed_langs), f"Unknown langs: {set(df['lang']) - allowed_langs}"

norm = df["text"].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
dups = norm.duplicated().sum()
pii_hits = df["text"].str.contains(r"\+?\d[\d\-\s\(\)]{8,}", regex=True).sum()

print(f"Total: {len(df)} | Duplicates: {dups} | Potential PII: {pii_hits}")
print("\nBy lang:\n", df["lang"].value_counts())
print("\nBy label:\n", df["label"].value_counts())
print("\nCross-tab:\n", pd.crosstab(df["lang"], df["label"]))

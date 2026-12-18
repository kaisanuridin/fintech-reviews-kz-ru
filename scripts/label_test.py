import os
import re
import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

RAW_PATH = "data/raw_test_backup.csv"
TEST_PATH = "data/test.csv"

LABELS = {
    "1": "positive",
    "2": "app_bug",
    "3": "transactions",
    "4": "service_conditions",
}
LANGS = {"r": "ru", "k": "kz", "m": "mixed"}

raw_df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

if os.path.exists(TEST_PATH) and os.path.getsize(TEST_PATH) > 30:
    test_df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
else:
    test_df = pd.DataFrame(columns=["id", "text", "lang", "label", "source"])

def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().strip())

seen_texts = set(test_df["text"].map(norm)) if len(test_df) > 0 else set()
next_id = int(test_df["id"].max()) + 1 if len(test_df) > 0 else 1

print("Controls -> Label: [1] positive | [2] app_bug | [3] transactions | [4] service_conditions | [s] skip | [q] quit")
print("Controls -> Lang : [r] ru | [k] kz | [m] mixed\n")

for _, row in raw_df.iterrows():
    text = re.sub(r"\s+", " ", str(row["raw_text"]).strip())
    if norm(text) in seen_texts:
        continue
    if re.search(r"\+?\d[\d\-\s\(\)]{8,}", text):
        continue

    print("=" * 70)
    print(f"Labeled so far: {len(test_df)} | Langs: {test_df['lang'].value_counts().to_dict()} | Labels: {test_df['label'].value_counts().to_dict()}")
    print(f"[Rating: {row['score']}*] {text}")

    while True:
        cmd = input("Label (1/2/3/4, s=skip, q=quit): ").strip().lower()
        if cmd in ("1", "2", "3", "4", "s", "q"):
            break
    if cmd == "q":
        break
    if cmd == "s":
        continue

    while True:
        lg = input("Lang (r=ru, k=kz, m=mixed): ").strip().lower()
        if lg in LANGS:
            break

    new_row = {
        "id": next_id,
        "text": text,
        "lang": LANGS[lg],
        "label": LABELS[cmd],
        "source": "gplay_kaspi",
    }
    test_df = pd.concat([test_df, pd.DataFrame([new_row])], ignore_index=True)
    test_df.to_csv(TEST_PATH, index=False, encoding="utf-8-sig")
    seen_texts.add(norm(text))
    next_id += 1

print(f"\nDone! Total labeled in {TEST_PATH}: {len(test_df)}")

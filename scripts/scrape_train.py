import hashlib
import re
import time
import pandas as pd
from google_play_scraper import search, reviews, Sort

QUERIES = [
    "Halyk Kazakhstan",
    "Forte Bank Kazakhstan",
    "bcc.kz",
    "Freedom Banker",
    "Bereke Bank",
]

def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().strip())

# Загружаем тексты теста, чтобы исключить любые совпадения
test_df = pd.read_csv("data/test.csv", encoding="utf-8-sig")
test_norms = set(test_df["text"].map(norm))

app_ids = []
for q in QUERIES:
    hits = search(q, lang="ru", country="kz", n_hits=3)
    for h in hits:
        aid = h.get("appId", "")
        if aid and "kaspi" not in aid.lower() and aid not in app_ids:
            print(f"Found: {h.get('title')} -> {aid}")
            app_ids.append(aid)
            break
    time.sleep(1.0)

rows = []
for app_id in app_ids:
    for lang in ["kk", "ru"]:
        result, _ = reviews(
            app_id,
            lang=lang,
            country="kz",
            sort=Sort.NEWEST,
            count=250,
        )
        for r in result:
            text = re.sub(r"\s+", " ", (r.get("content") or "").strip())
            if len(text.split()) < 4:
                continue
            if norm(text) in test_norms:
                continue
            # Фильтруем телефоны/номера карт
            if re.search(r"\+?\d[\d\-\s\(\)]{8,}", text):
                continue
            author = (r.get("userName") or "anon").strip()
            author_hash = hashlib.sha256(author.encode("utf-8")).hexdigest()[:12]
            rows.append({
                "author_hash": author_hash,
                "score": r.get("score"),
                "source": f"gplay:{app_id}",
                "text": text,
            })
        time.sleep(1.5)

df = pd.DataFrame(rows)
df["norm"] = df["text"].map(norm)
df = df.drop_duplicates(subset=["norm"]).drop(columns=["norm"])

# Перемешиваем, отдавая приоритет отзывам с 1-3 звёздами (жалобы) и части 5-звёздочных
neg = df[df["score"] <= 3].sample(frac=1, random_state=42)
pos = df[df["score"] >= 4].sample(frac=1, random_state=42)
balanced = pd.concat([neg, pos.head(len(neg) // 2)], ignore_index=True).sample(frac=1, random_state=42)

balanced.to_csv("data/raw_scraped_gplay.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved {len(balanced)} unique non-Kaspi reviews to data/raw_scraped_gplay.csv")
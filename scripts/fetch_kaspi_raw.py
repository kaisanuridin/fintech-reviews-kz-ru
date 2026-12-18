import time
import pandas as pd
from google_play_scraper import reviews, Sort

APP_ID = "kz.kaspi.mobile"  # проверь id= на странице Kaspi.kz в Google Play

rows = []
for lang in ["ru", "kk"]:
    result, _ = reviews(
        APP_ID,
        lang=lang,
        country="kz",
        sort=Sort.NEWEST,
        count=300,
    )
    for r in result:
        text = (r.get("content") or "").replace("\n", " ").replace("\r", " ").strip()
        if len(text.split()) >= 3:
            rows.append({
                "author": r.get("userName") or "anon",
                "date": str(r.get("at") or ""),
                "score": r.get("score"),
                "app": APP_ID,
                "raw_text": text,
            })
    time.sleep(1.5)

df = pd.DataFrame(rows)
df["norm"] = df["raw_text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
df = df.drop_duplicates(subset=["norm"]).drop_duplicates(subset=["author"]).drop(columns=["norm"])
df.insert(0, "id", range(1, len(df) + 1))
df.to_csv("data/raw_test_backup.csv", index=False, encoding="utf-8-sig")
print(f"Saved {len(df)} unique raw reviews to data/raw_test_backup.csv")

import pandas as pd

df = pd.read_csv("data/raw_scraped_gplay.csv", encoding="utf-8-sig")

kz_pattern = r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]"
is_kz = df["text"].str.contains(kz_pattern, regex=True, na=False)

kz_df = df[is_kz].sample(frac=1, random_state=42)
ru_df = df[~is_kz].sample(frac=1, random_state=42)

print(f"Total pool: {len(df)} | With KZ letters: {len(kz_df)} | Other (mostly RU): {len(ru_df)}")

pool = pd.concat([kz_df.head(400), ru_df.head(400)], ignore_index=True)
pool = pool.sample(frac=1, random_state=42).reset_index(drop=True)
pool.insert(0, "row_id", range(1, len(pool) + 1))
pool.to_csv("data/train_pool.csv", index=False, encoding="utf-8-sig")

batch_size = 200
for i in range(0, len(pool), batch_size):
    chunk = pool.iloc[i : i + batch_size]
    b_num = i // batch_size + 1
    fname = f"data/batch_{b_num}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for _, r in chunk.iterrows():
            txt = str(r["text"]).replace("\n", " ").replace("|", " ")[:300]
            f.write(f"{r['row_id']}|{r['score']}|{txt}\n")
    print(f"Created {fname} ({len(chunk)} rows)")
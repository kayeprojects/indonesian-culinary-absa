import csv, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

rows = 0
biz = set()
review_ids = set()
counts = {}
if (ROOT / "data/raw/culinary_reviews_raw.csv").exists():
    with open(ROOT / "data/raw/culinary_reviews_raw.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows += 1
            pid = r.get("place_id", "")
            biz.add(pid)
            counts[pid] = counts.get(pid, 0) + 1
            review_ids.add(r.get("review_id", ""))
print(f"Existing CSV: {rows} reviews, {len(biz)} businesses")
print(f"Unique review_ids: {len(review_ids)}")

if (ROOT / "logs/collection_progress.json").exists():
    with open(ROOT / "logs/collection_progress.json", "r") as f:
        p = json.load(f)
    print(f"Progress: {len(p.get('processed_ids', []))} processed")

if (ROOT / "logs/collection_log.csv").exists():
    stats = {}
    resolved_urls = {}
    with open(ROOT / "logs/collection_log.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = r.get("status", "")
            stats[s] = stats.get(s, 0) + 1
    print(f"Log status: {stats}")

buckets = {"1-5": 0, "6-10": 0, "11-20": 0, "21-50": 0, "50+": 0}
for c in counts.values():
    if c <= 5:
        buckets["1-5"] += 1
    elif c <= 10:
        buckets["6-10"] += 1
    elif c <= 20:
        buckets["11-20"] += 1
    elif c <= 50:
        buckets["21-50"] += 1
    else:
        buckets["50+"] += 1
print(f"Distribution: {buckets}")
if counts:
    print(f"Max reviews per biz: {max(counts.values())}")
    print(f"Avg reviews per biz: {sum(counts.values())/len(counts):.1f}")

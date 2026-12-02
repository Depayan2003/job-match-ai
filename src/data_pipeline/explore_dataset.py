import pandas as pd
from pathlib import Path
from collections import Counter

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = ROOT_DIR / "data" / "raw" / "jobs.csv"

CHUNK_SIZE = 100_000

columns_to_read = [
    "search_position",
    "search_city",
    "search_country",
    "first_seen",
    "job_title",
    "job_type",
    "job_level"
]

counters = {
    column: Counter()
    for column in columns_to_read
    if column != "first_seen"
}

date_min = None
date_max = None
total_records = 0

print("Exploring dataset in chunks...")

for chunk in pd.read_csv(
    RAW_FILE,
    usecols=columns_to_read,
    chunksize=CHUNK_SIZE
):

    total_records += len(chunk)

    for column in counters:
        values = (
            chunk[column]
            .fillna("Missing")
            .astype(str)
            .str.strip()
        )

        counters[column].update(values)

    dates = pd.to_datetime(
        chunk["first_seen"],
        errors="coerce",
        utc=True
    )

    chunk_min = dates.min()
    chunk_max = dates.max()

    if pd.notna(chunk_min):
        date_min = (
            chunk_min if date_min is None
            else min(date_min, chunk_min)
        )

    if pd.notna(chunk_max):
        date_max = (
            chunk_max if date_max is None
            else max(date_max, chunk_max)
        )

print("\nTotal records:", f"{total_records:,}")

print("\n" + "=" * 60)
print("DATE RANGE")
print("=" * 60)

print("Earliest:", date_min)
print("Latest:", date_max)

for column, counter in counters.items():

    print("\n" + "=" * 60)
    print(f"TOP VALUES: {column}")
    print("=" * 60)

    for value, count in counter.most_common(20):
        print(f"{value[:55]:55} {count:,}")

print("\nExploration completed!")

from pathlib import Path
import pandas as pd
import json


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "jobs_clean.csv"
STATS_PATH = PROJECT_ROOT / "data" / "processed" / "pipeline_stats.json"


def inspect_processed_data():

    df = pd.read_csv(DATA_PATH)

    print("=" * 50)
    print("PROCESSED DATASET REPORT")
    print("=" * 50)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate job IDs:")
    print(df["job_id"].duplicated().sum())

    print("\nShort descriptions:")
    print(df["short_description"].sum())

    print("\nDescription length statistics:")
    print(df["description_length"].describe())

    print("\nSample search text:")
    print(df["search_text"].iloc[0][:1000])

    print("\nPipeline statistics:")
    with open(STATS_PATH, "r", encoding="utf-8") as file:
        stats = json.load(file)

    print(json.dumps(stats, indent=4))


if __name__ == "__main__":
    inspect_processed_data()
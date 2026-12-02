
from pathlib import Path
import hashlib
import json
import re
import html

import pandas as pd


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "clean_jobs.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "jobs_clean.csv"
STATS_PATH = PROJECT_ROOT / "data" / "processed" / "pipeline_stats.json"


# --------------------------------------------------
# 2. Text cleaning utility
# --------------------------------------------------

def clean_text(value):
    """
    Clean text by:
    - Handling missing values
    - Decoding HTML entities
    - Removing HTML tags
    - Normalizing whitespace
    """

    if pd.isna(value):
        return ""

    text = str(value)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 3. Generate stable job IDs
# --------------------------------------------------

def generate_job_id(row):
    """
    Generate a reproducible ID using the job link.

    If the link is unavailable, use source ID and
    other identifying fields as a fallback.
    """

    link = clean_text(row.get("link", ""))

    if link:
        identifier = link.lower()
    else:
        identifier = "|".join([
            clean_text(row.get("id", "")),
            clean_text(row.get("title", "")),
            clean_text(row.get("company", "")),
            clean_text(row.get("location", ""))
        ]).lower()

    return hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()[:16]


# --------------------------------------------------
# 4. Main preprocessing pipeline
# --------------------------------------------------

def preprocess_jobs():

    print("Starting JobMatch AI preprocessing...")

    # Create processed directory if it doesn't exist
    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load raw dataset
    df = pd.read_csv(RAW_DATA_PATH)

    initial_records = len(df)

    print(f"Loaded {initial_records} records.")

    # --------------------------------------------------
    # 5. Validate required columns
    # --------------------------------------------------

    required_columns = [
        "id",
        "title",
        "company",
        "location",
        "link",
        "source",
        "date_posted",
        "description"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------
    # 6. Keep only useful columns
    # --------------------------------------------------

    df = df[required_columns].copy()

    # --------------------------------------------------
    # 7. Clean text columns
    # --------------------------------------------------

    text_columns = [
        "title",
        "company",
        "location",
        "link",
        "source",
        "description"
    ]

    for column in text_columns:
        df[column] = df[column].apply(clean_text)

    # --------------------------------------------------
    # 8. Handle missing values
    # --------------------------------------------------

    df["company"] = df["company"].replace("", "Unknown")
    df["location"] = df["location"].replace("", "Unknown")
    df["source"] = df["source"].replace("", "Unknown")

    # --------------------------------------------------
    # 9. Parse posting dates
    # --------------------------------------------------

    df["date_posted"] = pd.to_datetime(
        df["date_posted"],
        errors="coerce",
        utc=True
    )

    # --------------------------------------------------
    # 10. Remove empty descriptions
    # --------------------------------------------------

    empty_description_mask = (
        df["description"].str.strip() == ""
    )

    removed_empty_descriptions = int(
        empty_description_mask.sum()
    )

    df = df.loc[
        ~empty_description_mask
    ].copy()

    # --------------------------------------------------
    # 11. Flag short descriptions
    # --------------------------------------------------

    df["description_length"] = (
        df["description"].str.len()
    )

    df["short_description"] = (
        df["description_length"] < 100
    )

    # --------------------------------------------------
    # 12. Generate stable job IDs
    # --------------------------------------------------

    df["job_id"] = df.apply(
        generate_job_id,
        axis=1
    )

    # Ensure generated IDs are unique
    if df["job_id"].duplicated().any():
        raise ValueError(
            "Duplicate job IDs detected. "
            "Investigate duplicate job links or source IDs."
        )

    # --------------------------------------------------
    # 13. Build search text
    # --------------------------------------------------

    df["search_text"] = (
        "Job Title: " + df["title"] + "\n"
        + "Company: " + df["company"] + "\n"
        + "Location: " + df["location"] + "\n"
        + "Job Description: " + df["description"]
    )

    # --------------------------------------------------
    # 14. Format dates for CSV
    # --------------------------------------------------

    df["date_posted"] = df["date_posted"].dt.strftime(
        "%Y-%m-%d"
    )

    # --------------------------------------------------
    # 15. Arrange final columns
    # --------------------------------------------------

    final_columns = [
        "job_id",
        "id",
        "title",
        "company",
        "location",
        "link",
        "source",
        "date_posted",
        "description",
        "description_length",
        "short_description",
        "search_text"
    ]

    df = df[final_columns]

    # --------------------------------------------------
    # 16. Save processed dataset
    # --------------------------------------------------

    df.to_csv(
        PROCESSED_DATA_PATH,
        index=False,
        encoding="utf-8"
    )

    # --------------------------------------------------
    # 17. Generate pipeline statistics
    # --------------------------------------------------

    stats = {
        "initial_records": int(initial_records),
        "processed_records": int(len(df)),
        "removed_empty_descriptions": int(
            removed_empty_descriptions
        ),
        "short_descriptions": int(
            df["short_description"].sum()
        ),
        "missing_dates": int(
            df["date_posted"].isna().sum()
        ),
        "unique_job_ids": int(
            df["job_id"].nunique()
        ),
        "average_description_length": round(
            float(df["description_length"].mean()), 2
        )
    }

    with open(
        STATS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            stats,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 18. Display results
    # --------------------------------------------------

    print("\nPreprocessing completed!")

    print("\nPipeline Statistics:")
    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nProcessed dataset saved to:")
    print(PROCESSED_DATA_PATH)

    print("\nStatistics saved to:")
    print(STATS_PATH)


# --------------------------------------------------
# 19. Execute pipeline
# --------------------------------------------------

if __name__ == "__main__":
    preprocess_jobs()
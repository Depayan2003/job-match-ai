
import pandas as pd
import json
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = ROOT_DIR / "data" / "raw" / "jobs.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

REPORT_FILE = OUTPUT_DIR / "data_quality_report.json"


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

def load_data():

    print("Loading dataset for analysis...")

    df = pd.read_csv(RAW_FILE)

    print(f"Total records: {len(df):,}")

    return df


# --------------------------------------------------
# 3. Missing value analysis
# --------------------------------------------------

def analyze_missing_values(df):

    missing = df.isna().sum()

    missing_report = {}

    for column in df.columns:

        missing_count = int(missing[column])

        missing_percentage = (
            missing_count / len(df) * 100
            if len(df) > 0
            else 0
        )

        missing_report[column] = {
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_percentage, 2
            )
        }

    return missing_report


# --------------------------------------------------
# 4. Duplicate analysis
# --------------------------------------------------

def analyze_duplicates(df):

    results = {}

    if "job_link" in df.columns:

        links = df["job_link"].fillna("").astype(str).str.strip()

        valid_links = links[links != ""]

        results["records_with_missing_job_link"] = int(
            (links == "").sum()
        )

        results["unique_nonempty_job_links"] = int(
            valid_links.nunique()
        )

        results["duplicate_job_link_records"] = int(
            valid_links.duplicated().sum()
        )

    if all(
        column in df.columns
        for column in ["job_title", "company", "job_location"]
    ):

        identity_df = df[
            ["job_title", "company", "job_location"]
        ].fillna("").astype(str)

        identity_df = identity_df.apply(
            lambda column: column.str.strip().str.lower()
        )

        identity_duplicates = identity_df.duplicated(
            keep="first"
        )

        results["duplicate_title_company_location_records"] = int(
            identity_duplicates.sum()
        )

    return results


# --------------------------------------------------
# 5. Unique value analysis
# --------------------------------------------------

def analyze_unique_values(df):

    columns = [
        "job_title",
        "company",
        "job_location",
        "search_city",
        "search_country",
        "job_level",
        "job_type"
    ]

    results = {}

    for column in columns:

        if column in df.columns:

            results[column] = int(
                df[column].nunique(dropna=True)
            )

    return results


# --------------------------------------------------
# 6. Frequency analysis
# --------------------------------------------------

def analyze_top_values(df):

    columns = [
        "job_title",
        "company",
        "job_location",
        "search_country",
        "job_level",
        "job_type"
    ]

    results = {}

    for column in columns:

        if column in df.columns:

            top_values = (
                df[column]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(20)
            )

            results[column] = {
                str(key): int(value)
                for key, value in top_values.items()
            }

    return results


# --------------------------------------------------
# 7. Generate report
# --------------------------------------------------

def generate_report(df):

    report = {

        "total_records": int(len(df)),

        "missing_values": analyze_missing_values(df),

        "duplicates": analyze_duplicates(df),

        "unique_values": analyze_unique_values(df),

        "top_values": analyze_top_values(df)

    }

    return report


# --------------------------------------------------
# 8. Main
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    print("\nAnalyzing missing values...")
    print("Analyzing duplicates...")
    print("Analyzing unique values...")
    print("Analyzing distributions...")

    report = generate_report(df)

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAnalysis completed!")

    print(f"Report saved at: {REPORT_FILE}")

    print("\nTotal records:")
    print(f"{report['total_records']:,}")

    print("\nDuplicate analysis:")
    print(
        json.dumps(
            report["duplicates"],
            indent=4
        )
    )

    print("\nUnique values:")
    print(
        json.dumps(
            report["unique_values"],
            indent=4
        )
    )


if __name__ == "__main__":
    main()
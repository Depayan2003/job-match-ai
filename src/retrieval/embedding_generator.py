
from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "jobs_clean.csv"

EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"

EMBEDDINGS_FILE = EMBEDDINGS_DIR / "job_embeddings.npy"
JOB_IDS_FILE = EMBEDDINGS_DIR / "job_ids.npy"


# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def generate_embeddings():

    print("Loading processed jobs...")

    df = pd.read_csv(DATA_FILE)

    # Use the preprocessed search text
    texts = df["search_text"].fillna("").tolist()
    job_ids = df["job_id"].astype(str).tolist()

    print(f"Loaded {len(texts)} jobs.")

    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating job embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Create output directory
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    # Save embeddings and corresponding IDs
    np.save(EMBEDDINGS_FILE, embeddings)
    np.save(JOB_IDS_FILE, np.array(job_ids))

    print("\n========== EMBEDDING GENERATION COMPLETE ==========")

    print(f"Number of jobs: {len(job_ids)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embeddings saved to: {EMBEDDINGS_FILE}")
    print(f"Job IDs saved to: {JOB_IDS_FILE}")


if __name__ == "__main__":
    generate_embeddings()
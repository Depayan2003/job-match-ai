
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "jobs_clean.csv"

EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "embeddings" / "job_embeddings.npy"
JOB_IDS_FILE = PROJECT_ROOT / "data" / "embeddings" / "job_ids.npy"


# Model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticJobRetriever:

    def __init__(self):

        print("Loading processed jobs...")

        self.jobs_df = pd.read_csv(DATA_FILE)

        print("Loading saved embeddings...")

        self.embeddings = np.load(EMBEDDINGS_FILE)
        self.job_ids = np.load(JOB_IDS_FILE, allow_pickle=True)

        # Load embedding model
        print(f"Loading embedding model: {MODEL_NAME}")

        self.model = SentenceTransformer(MODEL_NAME)

        # Ensure job IDs and embeddings are aligned
        if len(self.job_ids) != len(self.embeddings):
            raise ValueError(
                "Mismatch between job IDs and embeddings."
            )

        # Create job ID to embedding index mapping
        self.id_to_index = {
            str(job_id): index
            for index, job_id in enumerate(self.job_ids)
        }

        # Ensure dataset and embedding IDs match
        dataset_ids = set(self.jobs_df["job_id"].astype(str))
        embedding_ids = set(self.id_to_index.keys())

        if dataset_ids != embedding_ids:
            raise ValueError(
                "Mismatch between dataset job IDs and embedding job IDs."
            )

        print(
            f"Semantic index created for "
            f"{len(self.embeddings)} jobs."
        )


    def search(self, query, top_k=10):

        # Generate query embedding
        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Calculate cosine similarity
        scores = self.embeddings @ query_embedding

        # Get top K indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Retrieve corresponding job IDs
        retrieved_ids = [
            str(self.job_ids[index])
            for index in top_indices
        ]

        # Get similarity scores
        retrieved_scores = scores[top_indices]

        # Create results dataframe
        results = self.jobs_df.copy()

        results["job_id"] = results["job_id"].astype(str)

        results = results[
            results["job_id"].isin(retrieved_ids)
        ].copy()

        # Map scores to jobs
        score_mapping = {
            job_id: float(score)
            for job_id, score in zip(
                retrieved_ids,
                retrieved_scores
            )
        }

        results["semantic_score"] = results["job_id"].map(
            score_mapping
        )

        # Sort according to semantic ranking
        results = results.sort_values(
            by="semantic_score",
            ascending=False
        )

        return results.head(top_k).reset_index(drop=True)
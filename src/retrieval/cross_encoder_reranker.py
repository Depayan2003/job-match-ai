from pathlib import Path

import pandas as pd
from sentence_transformers import CrossEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "jobs_clean.csv"


class CrossEncoderReranker:

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):

        print("Loading processed jobs for reranking...")

        self.jobs = pd.read_csv(DATA_FILE)

        self.job_lookup = {
            str(row["job_id"]): row
            for _, row in self.jobs.iterrows()
        }

        print(f"Loaded {len(self.job_lookup)} jobs.")

        print(f"Loading Cross-Encoder model: {model_name}")

        self.model = CrossEncoder(model_name)

        print("Cross-Encoder model loaded.")

    def rerank(self, query, candidate_jobs, top_k=10):

        if candidate_jobs.empty:
            return candidate_jobs

        pairs = []

        for _, job in candidate_jobs.iterrows():

            job_id = str(job["job_id"])

            job_data = self.job_lookup.get(job_id)

            if job_data is None:
                description = ""
            else:
                description = str(job_data.get("description", ""))

            job_text = (
                f"Title: {job.get('title', '')}\n"
                f"Company: {job.get('company', '')}\n"
                f"Location: {job.get('location', '')}\n"
                f"Description: {description}"
            )

            pairs.append((query, job_text))

        print(f"Reranking {len(pairs)} candidate jobs...")

        scores = self.model.predict(pairs)

        reranked = candidate_jobs.copy()

        reranked["cross_encoder_score"] = scores

        reranked = reranked.sort_values(
            by="cross_encoder_score",
            ascending=False
        )

        return reranked.head(top_k).reset_index(drop=True)

from pathlib import Path
import re

import pandas as pd
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "jobs_clean.csv"
)


# --------------------------------------------------
# 2. Tokenization
# --------------------------------------------------

def tokenize(text):
    """
    Convert text into lowercase tokens.

    Example:
    'Python, SQL and Machine Learning'
    becomes:
    ['python', 'sql', 'and', 'machine', 'learning']
    """

    text = str(text).lower()

    tokens = re.findall(
        r"[a-zA-Z0-9][a-zA-Z0-9+#.]*",
        text
    )

    return tokens


# --------------------------------------------------
# 3. BM25 Retriever
# --------------------------------------------------

class BM25JobRetriever:

    def __init__(self):

        print("Loading processed jobs...")

        self.df = pd.read_csv(DATA_PATH)

        # Documents to be searched
        self.documents = self.df["search_text"].tolist()

        # Tokenize every job document
        self.tokenized_documents = [
            tokenize(document)
            for document in self.documents
        ]

        # Build BM25 index
        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

        print(
            f"BM25 index created for "
            f"{len(self.documents)} jobs."
        )

    # --------------------------------------------------
    # 4. Search
    # --------------------------------------------------

    def search(self, query, top_k=10):

        # Tokenize user query
        tokenized_query = tokenize(query)

        # Calculate BM25 scores
        scores = self.bm25.get_scores(
            tokenized_query
        )

        # Get indices of highest scores
        ranked_indices = scores.argsort()[::-1]

        # Keep top K results
        ranked_indices = ranked_indices[:top_k]

        results = self.df.iloc[
            ranked_indices
        ].copy()

        results["bm25_score"] = scores[
            ranked_indices
        ]

        return results[
            [
                "job_id",
                "title",
                "company",
                "location",
                "date_posted",
                "link",
                "bm25_score"
            ]
        ]


# --------------------------------------------------
# 5. Test the retriever
# --------------------------------------------------

if __name__ == "__main__":

    retriever = BM25JobRetriever()

    query = input(
        "\nEnter your job search query: "
    )

    results = retriever.search(
        query,
        top_k=10
    )

    print("\nTop matching jobs:\n")

    for rank, (_, job) in enumerate(
        results.iterrows(),
        start=1
    ):

        print(f"Rank: {rank}")
        print(f"Title: {job['title']}")
        print(f"Company: {job['company']}")
        print(f"Location: {job['location']}")
        print(f"BM25 Score: {job['bm25_score']:.4f}")
        print(f"Job Link: {job['link']}")
        print("-" * 60)
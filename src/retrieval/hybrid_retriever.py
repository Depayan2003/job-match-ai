import pandas as pd

from src.retrieval.bm25_retriever import BM25JobRetriever
from src.retrieval.semantic_retriever import SemanticJobRetriever


class HybridJobRetriever:

    def __init__(self, rrf_k=60):

        self.bm25_retriever = BM25JobRetriever()
        self.semantic_retriever = SemanticJobRetriever()

        self.rrf_k = rrf_k

    def search(self, query, top_k=10, candidate_k=50):

        # Step 1: Retrieve candidates from both retrievers
        bm25_results = self.bm25_retriever.search(
            query,
            top_k=candidate_k
        )

        semantic_results = self.semantic_retriever.search(
            query,
            top_k=candidate_k
        )

        # Step 2: Assign ranks
        bm25_results = bm25_results.reset_index(drop=True)
        semantic_results = semantic_results.reset_index(drop=True)

        bm25_results["bm25_rank"] = range(1, len(bm25_results) + 1)
        semantic_results["semantic_rank"] = range(1, len(semantic_results) + 1)

        # Step 3: Combine the two result sets
        combined = pd.concat(
            [bm25_results, semantic_results],
            ignore_index=True
        )

        # Step 4: Aggregate duplicate job IDs
        combined = combined.groupby("job_id", as_index=False).agg(
            {
                "title": "first",
                "company": "first",
                "location": "first",
                "date_posted": "first",
                "link": "first",
                "bm25_score": "max",
                "semantic_score": "max",
                "bm25_rank": "min",
                "semantic_rank": "min"
            }
        )

        # Step 5: Calculate Reciprocal Rank Fusion score
        combined["rrf_score"] = (
            1 / (self.rrf_k + combined["bm25_rank"].fillna(candidate_k + 1))
            +
            1 / (self.rrf_k + combined["semantic_rank"].fillna(candidate_k + 1))
        )

        # Step 6: Sort by the hybrid score
        combined = combined.sort_values(
            by="rrf_score",
            ascending=False
        )

        # Step 7: Return top-k results
        return combined.head(top_k).reset_index(drop=True)
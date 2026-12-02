from src.retrieval.hybrid_retriever import HybridJobRetriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker


class JobSearchEngine:

    def __init__(self):

        print("Initializing Job Search Engine...")

        self.hybrid_retriever = HybridJobRetriever()
        self.reranker = CrossEncoderReranker()

        print("Job Search Engine initialized successfully.")

    def search(self, query, top_k=10, candidate_k=50):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        # Stage 1: Hybrid retrieval
        candidates = self.hybrid_retriever.search(
            query=query,
            top_k=candidate_k,
            candidate_k=candidate_k
        )

        # Stage 2: Cross-Encoder reranking
        results = self.reranker.rerank(
            query=query,
            candidate_jobs=candidates,
            top_k=top_k
        )

        return results
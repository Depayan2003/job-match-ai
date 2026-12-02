# JobMatch AI

### AI-Powered Job Recommendation and Matching Platform

JobMatch AI is an intelligent job recommendation platform designed to help candidates discover relevant job opportunities based on their skills, experience, and job-related requirements.

The platform combines **keyword-based retrieval, semantic search, and neural reranking** to improve job discovery and ranking. It uses a hybrid retrieval architecture that integrates BM25 and Sentence Transformers, followed by Reciprocal Rank Fusion (RRF) and Cross-Encoder reranking.

---

## Key Features

- **Intelligent Job Search:** Search for relevant job opportunities using natural-language queries.
- **Keyword-Based Retrieval:** Uses BM25 to identify jobs matching important keywords and terms.
- **Semantic Search:** Uses Sentence Transformers to identify jobs based on contextual and semantic similarity.
- **Hybrid Retrieval:** Combines BM25 and semantic search results using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Re-evaluates retrieved candidates to improve the final ranking.
- **User Authentication:** Supports user registration and login.
- **Saved Jobs:** Allows authenticated users to save and manage interesting job opportunities.
- **Job Information:** Displays job titles, companies, locations, posting dates, and application links.

---

## System Architecture

JobMatch AI follows a client-server architecture with a dedicated frontend, backend, and database.

```text
                 USER
                   |
                   v
          Next.js Frontend
                   |
             REST API Calls
                   |
                   v
            FastAPI Backend
                   |
          +--------+--------+
          |                 |
          v                 v
     Authentication     Job Search Engine
          |                 |
          |          +------+------+
          |          |             |
          |          v             v
          |        BM25       Semantic Search
          |          |             |
          |          +------+------+
          |                 |
          |                 v
          |           RRF Fusion
          |                 |
          |                 v
          |          Cross-Encoder
          |             Reranking
          |                 |
          |                 v
          |          Ranked Results
          |                 |
          +--------+--------+
                   |
                   v
              MongoDB Atlas
```

---

## Hybrid Job Retrieval Pipeline

The core of JobMatch AI is its multi-stage retrieval pipeline.

### 1. BM25 Retrieval

BM25 (Best Matching 25) is a probabilistic information retrieval algorithm used to retrieve jobs based on keyword relevance.

It considers:
- Term frequency (TF).
- Inverse document frequency (IDF).
- Document length normalization.

This helps identify jobs containing relevant skills, technologies, and keywords.

### 2. Semantic Retrieval

Semantic search uses the Sentence Transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts job descriptions and user queries into dense vector embeddings.

Cosine similarity is used to measure semantic relevance between the query and job descriptions.

Unlike keyword-based search, semantic retrieval can identify relevant jobs even when the exact query terms are not present.

### 3. Reciprocal Rank Fusion (RRF)

The results from BM25 and semantic retrieval are combined using Reciprocal Rank Fusion.

The RRF score is calculated as:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) represents a job document.
- \(R\) represents the retrieval systems.
- \(rank_r(d)\) represents the document's rank in a retrieval system.
- \(k\) is a constant used to control rank contribution.

This combines the strengths of keyword-based and semantic retrieval.

### 4. Cross-Encoder Reranking

The retrieved candidates are further evaluated using:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The Cross-Encoder jointly processes the search query and job description to calculate a relevance score.

The candidates are then reordered based on these scores to improve the final ranking.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | Next.js, React |
| Backend | Python, FastAPI |
| Database | MongoDB Atlas |
| Keyword Retrieval | BM25, rank-bm25 |
| Semantic Retrieval | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Reranking Model | ms-marco-MiniLM-L-6-v2 |
| Data Processing | Pandas, NumPy |
| Version Control | Git, GitHub |
| Frontend Deployment | Vercel |
| Backend Deployment | Deployment configuration in progress |

---

## Project Repositories

The project is maintained using two separate GitHub repositories.

**Frontend Repository**

https://github.com/Depayan2003/job-match-ai-frontend

**Backend Repository**

https://github.com/Depayan2003/job-match-ai

---

## Project Structure

### Backend

```text
job-match-ai/
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── database/
│   │   └── mongodb.py
│   │
│   └── retrieval/
│       ├── bm25_retriever.py
│       ├── semantic_retriever.py
│       ├── hybrid_retriever.py
│       ├── cross_encoder_reranker.py
│       └── search_engine.py
│
├── data/
│   ├── processed/
│   │   └── jobs_clean.csv
│   │
│   └── embeddings/
│       ├── job_embeddings.npy
│       └── job_ids.npy
│
├── requirements.txt
├── .python-version
└── README.md
```

### Frontend

```text
job-match-ai-frontend/
│
├── app/
├── components/
├── lib/
├── public/
├── package.json
├── next.config.js
└── README.md
```

*The directory structures above show the main project components; additional files and folders may be present.*

---

## Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- MongoDB Atlas account
- Git

### 1. Clone the repositories

```bash
git clone https://github.com/Depayan2003/job-match-ai.git

git clone https://github.com/Depayan2003/job-match-ai-frontend.git
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd job-match-ai
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the backend environment variables in a `.env` file using the variable names expected by the application.

Start the FastAPI server:

```bash
uvicorn src.api.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 3. Frontend Setup

Navigate to the frontend directory:

```bash
cd job-match-ai-frontend
```

Install dependencies:

```bash
npm install
```

Configure the frontend environment variables, including the backend API URL.

Start the development server:

```bash
npm run dev
```

Frontend:

`http://localhost:3000`

---

## Database

MongoDB Atlas is used for persistent application data.

It supports the application's database requirements, including user authentication and saved job information.

The MongoDB connection is configured through backend environment variables.

---

## Deployment

The intended deployment architecture is:

| Component | Platform |
|---|---|
| Frontend | Vercel |
| Backend | Cloud hosting with sufficient memory |
| Database | MongoDB Atlas |

The backend requires sufficient RAM because it loads PyTorch-based Sentence Transformer and Cross-Encoder models.

---

## Future Improvements

- Resume-based job matching.
- Personalized job recommendations.
- Advanced filtering based on skills, experience, and location.
- Job recommendation explanations.
- Improved retrieval evaluation and ranking optimization.
- Model optimization to reduce inference latency and memory consumption.

---

## Author

**Depayan Debnath**

B.Tech – Information Technology

University of Calcutta

GitHub: https://github.com/Depayan2003

Portfolio: https://depayan.vercel.app

---

## License

This project is developed for educational and portfolio purposes.

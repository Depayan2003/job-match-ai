import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from src.database.mongodb import connect_db, close_db, db
from src.retrieval.search_engine import JobSearchEngine
from src.auth.register import router as auth_router

from src.auth.dependencies import get_current_user
from fastapi import Depends

from src.api.saved_jobs import router as saved_jobs_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_db()
    app.state.db = db

    yield

    await close_db()


app = FastAPI(
    title="JobMatch AI",
    description="AI-powered job search and ranking system",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(saved_jobs_router)

search_engine = JobSearchEngine()


@app.get("/")
def home():
    return {"message": "JobMatch AI API is running"}


@app.get("/search")
def search_jobs(q: str = Query(..., min_length=1), top_k: int = 10):
    results = search_engine.search(
        query=q,
        top_k=top_k,
        candidate_k=50
    )

    jobs = json.loads(results.to_json(orient="records"))

    return {
        "query": q,
        "total_results": len(jobs),
        "jobs": jobs
    }


@app.get("/db-status")
async def database_status():
    await app.state.db.command("ping")
    return {"database": "connected"}


@app.get("/auth/me")
async def get_profile(current_user: dict = Depends(get_current_user)):
    return {
        "id": str(current_user["_id"]),
        "name": current_user["name"],
        "email": current_user["email"]
    }

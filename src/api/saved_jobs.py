
from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from src.auth.dependencies import get_current_user

router = APIRouter(prefix="/jobs", tags=["Saved Jobs"])


class SaveJobRequest(BaseModel):
    job_id: str = Field(min_length=1)
    title: str
    company: str
    location: str = ""
    date_posted: str = ""
    link: str


@router.post("/save")
async def save_job(
    payload: SaveJobRequest,
    request: Request,
    current_user: dict = Depends(get_current_user)
):
    db = request.app.state.db
    saved_jobs_collection = db["saved_jobs"]

    user_id = current_user["_id"]

    existing_job = await saved_jobs_collection.find_one({
        "user_id": user_id,
        "job_id": payload.job_id
    })

    if existing_job:
        return {"message": "Job already saved."}

    saved_job = {
        "user_id": user_id,
        "job_id": payload.job_id,
        "title": payload.title,
        "company": payload.company,
        "location": payload.location,
        "date_posted": payload.date_posted,
        "link": payload.link,
        "saved_at": datetime.now(timezone.utc)
    }

    await saved_jobs_collection.insert_one(saved_job)

    return {"message": "Job saved successfully!"}


@router.get("/saved")
async def get_saved_jobs(
    request: Request,
    current_user: dict = Depends(get_current_user)
):
    db = request.app.state.db

    cursor = db["saved_jobs"].find(
        {"user_id": current_user["_id"]}
    ).sort("saved_at", -1)

    saved_jobs = await cursor.to_list(length=100)

    for job in saved_jobs:
        job["_id"] = str(job["_id"])
        job["user_id"] = str(job["user_id"])

    return {
        "total": len(saved_jobs),
        "jobs": saved_jobs
    }


@router.delete("/saved/{job_id}")
async def remove_saved_job(
    job_id: str,
    request: Request,
    current_user: dict = Depends(get_current_user)
):
    db = request.app.state.db

    result = await db["saved_jobs"].delete_one({
        "user_id": current_user["_id"],
        "job_id": job_id
    })

    if result.deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Saved job not found."
        )

    return {"message": "Job removed from saved jobs."}

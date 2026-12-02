
import os

from dotenv import load_dotenv
from pymongo import AsyncMongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "jobmatch_ai")

if not MONGODB_URI:
    raise ValueError("MONGODB_URI is not configured")

client = AsyncMongoClient(MONGODB_URI)

db = client[DATABASE_NAME]


async def connect_db():
    await client.admin.command("ping")
    print("Connected to MongoDB successfully!")


async def close_db():
    await client.close()
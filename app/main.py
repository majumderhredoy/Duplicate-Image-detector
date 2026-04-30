import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from config import settings

app = FastAPI(
    title       = "Image Duplicate Detector",
    description = "Detects duplicate delivery images using hashing + AI",
    version     = "1.0.0"
)

# Allow all origins (for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# Register routes
app.include_router(router, prefix="/api/v1")

@app.get("/")
async def root():
    return {
        "message": "Image Duplicate Detector API",
        "docs"   : "/docs",
        "health" : "/api/v1/health"
    }
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from app.core.service import image_service

router = APIRouter()


@router.post("/upload")
async def upload_image(
    file        : UploadFile = File(...),
    user_id     : str        = Form(...),
    delivery_id : str        = Form(...)
):
    """
    Upload a delivery image for duplicate detection.

    - **file**: The image file (jpg, png, etc.)
    - **user_id**: ID of the delivery agent
    - **delivery_id**: ID of the delivery

    Returns:
    - **status**: accepted / flagged / rejected
    - **similarity_score**: how similar to existing image (0.0 to 1.0)
    - **matched_image_id**: which image it matched (if duplicate)
    """

    # ── Validate file type ───────────────────────────────────
    allowed_types = ["image/jpeg", "image/png", "image/jpg", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code = 400,
            detail      = f"Invalid file type: {file.content_type}. Use JPG or PNG."
        )

    # ── Read image bytes ─────────────────────────────────────
    image_bytes = await file.read()

    # ── Validate file size (max 10MB) ────────────────────────
    max_size = 10 * 1024 * 1024   # 10MB in bytes
    if len(image_bytes) > max_size:
        raise HTTPException(
            status_code = 400,
            detail      = "File too large. Maximum size is 10MB."
        )

    # ── Process through detection pipeline ──────────────────
    try:
        result = image_service.process_upload(
            image_bytes = image_bytes,
            user_id     = user_id,
            delivery_id = delivery_id,
            image_url   = file.filename or ""
        )
    except Exception as e:
        raise HTTPException(
            status_code = 500,
            detail      = f"Processing error: {str(e)}"
        )

    # ── Return appropriate HTTP status code ──────────────────
    http_status = 200 if result["status"] == "accepted" else 409

    return JSONResponse(
        status_code = http_status,
        content     = result
    )


@router.get("/stats")
async def get_stats():
    """Get system statistics - total images, FAISS index size."""
    return image_service.get_stats()


@router.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "message": "Image duplicate detector is running!"}
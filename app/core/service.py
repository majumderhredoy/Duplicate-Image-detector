import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import uuid
import numpy as np
from datetime import datetime
from app.core.detector import detector, DetectionResult
from app.core.database import db
from app.core.embedder import embedder
from app.core.faiss_index import faiss_index


class ImageService:
    """
    Main service that handles the full image upload pipeline:
    1. Check for duplicates
    2. Save to database if unique
    3. Add to FAISS index
    """

    def process_upload(self,
                       image_bytes: bytes,
                       user_id: str,
                       delivery_id: str,
                       image_url: str = "") -> dict:
        """
        Full pipeline for one uploaded image.
        Returns a response dict ready for the API.
        """

        # ── Step 1: Get all existing records for comparison ─────
        existing_records = db.get_all_records()

        # ── Step 2: Run duplicate detection ─────────────────────
        result: DetectionResult = detector.detect(image_bytes, existing_records)

        # ── Step 3: If accepted → save to DB and FAISS ──────────
        if result.status == "accepted":
            image_id  = str(uuid.uuid4())   # Generate unique ID
            embedding = embedder.get_embedding_from_bytes(image_bytes)

            # Save to database
            db.add_image(
                image_id    = image_id,
                user_id     = user_id,
                delivery_id = delivery_id,
                sha256      = result.sha256,
                phash       = result.phash,
                embedding   = embedding,
                image_url   = image_url,
                status      = "accepted"
            )

            # Add to FAISS index
            faiss_index.add(embedding, image_id)
            faiss_index.save()

            return {
                "status"           : "accepted",
                "message"          : "Image accepted and stored",
                "image_id"         : image_id,
                "similarity_score" : 0.0,
                "matched_image_id" : None,
                "stage"            : "none",
                "timestamp"        : datetime.utcnow().isoformat()
            }

        # ── Step 4: If flagged/rejected → return reason ─────────
        return {
            "status"           : result.status,
            "message"          : result.reason,
            "image_id"         : None,
            "similarity_score" : result.similarity_score,
            "matched_image_id" : result.matched_image_id,
            "stage"            : result.stage,
            "timestamp"        : datetime.utcnow().isoformat()
        }

    def get_stats(self) -> dict:
        """Return system statistics."""
        return {
            "total_images_in_db"   : db.get_total_count(),
            "total_images_in_faiss": faiss_index.get_total(),
            "embedding_dimension"  : faiss_index.dimension
        }


# Global instance
image_service = ImageService()
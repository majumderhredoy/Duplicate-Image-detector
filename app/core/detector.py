import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
from dataclasses import dataclass
from typing import Optional
from app.core.hasher import (
    compute_sha256,
    compute_phash_from_pil,
    hamming_distance,
    is_exact_duplicate,
    is_perceptual_duplicate
)
from app.core.embedder import embedder
from app.core.faiss_index import faiss_index
from config import settings


@dataclass
class DetectionResult:
    """Result returned after checking an image."""
    status: str                        # "accepted", "flagged", "rejected"
    reason: str                        # Why this decision was made
    similarity_score: float            # 0.0 to 1.0
    matched_image_id: Optional[str]    # Which image it matched (if any)
    sha256: str                        # Hash of uploaded image
    phash: str                         # Perceptual hash
    stage: str                         # Which stage caught it


class DuplicateDetector:
    """
    3-stage duplicate detection system.
    Stage 1: Exact match (SHA-256)
    Stage 2: Visual match (pHash)
    Stage 3: Deep similarity (FAISS + embeddings)
    """

    def __init__(self):
        self.embedder    = embedder
        self.faiss_index = faiss_index
        print("Duplicate Detector ready!")

    def detect(self,
               image_bytes: bytes,
               existing_records: list) -> DetectionResult:
        """
        Main detection function.
        image_bytes    : raw bytes of uploaded image
        existing_records: list of dicts with keys: image_id, sha256, phash
        """
        from PIL import Image
        import io

        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # ── Compute all signatures ──────────────────────────────
        sha256 = compute_sha256(image_bytes)
        phash  = compute_phash_from_pil(pil_img)

        # ── STAGE 1: Exact Duplicate (SHA-256) ──────────────────
        for record in existing_records:
            if is_exact_duplicate(sha256, record["sha256"]):
                return DetectionResult(
                    status           = "rejected",
                    reason           = "Exact duplicate image detected",
                    similarity_score = 1.0,
                    matched_image_id = record["image_id"],
                    sha256           = sha256,
                    phash            = phash,
                    stage            = "sha256"
                )

        # ── STAGE 2: Perceptual Duplicate (pHash) ───────────────
        for record in existing_records:
            distance = hamming_distance(phash, record["phash"])
            if distance <= settings.PHASH_THRESHOLD:
                score = 1.0 - (distance / 64.0)   # Normalize to 0-1
                return DetectionResult(
                    status           = "flagged",
                    reason           = f"Visually similar image (pHash distance: {distance})",
                    similarity_score = round(score, 4),
                    matched_image_id = record["image_id"],
                    sha256           = sha256,
                    phash            = phash,
                    stage            = "phash"
                )

        # ── STAGE 3: Embedding Similarity (FAISS) ───────────────
        embedding = self.embedder.get_embedding_from_bytes(image_bytes)
        results   = self.faiss_index.search(embedding, top_k=1)

        if results:
            top_match  = results[0]
            distance   = top_match["distance"]

            # Only flag if distance is very small (near identical)
            # L2 distance: 0.0 = identical, higher = more different
            if distance < 0.05:
                similarity = 1.0 / (1.0 + distance)
                return DetectionResult(
                    status           = "flagged",
                    reason           = f"Deep embedding similarity detected",
                    similarity_score = round(similarity, 4),
                    matched_image_id = top_match["image_id"],
                    sha256           = sha256,
                    phash            = phash,
                    stage            = "embedding"
                )

        # ── All stages passed → Image is unique ─────────────────
        return DetectionResult(
            status           = "accepted",
            reason           = "Image is unique",
            similarity_score = 0.0,
            matched_image_id = None,
            sha256           = sha256,
            phash            = phash,
            stage            = "none"
        )

    def register_image(self, image_id: str,
                       embedding: np.ndarray) -> None:
        """Add accepted image to FAISS index."""
        self.faiss_index.add(embedding, image_id)
        self.faiss_index.save()


# Global instance
detector = DuplicateDetector()
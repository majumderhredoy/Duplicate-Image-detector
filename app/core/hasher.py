import hashlib
import imagehash
from PIL import Image
import numpy as np
from config import settings


def compute_sha256(image_bytes: bytes) -> str:
    """
    Compute SHA-256 hash from raw image bytes.
    Same image = always same hash. Even 1 pixel different = totally different hash.
    """
    return hashlib.sha256(image_bytes).hexdigest()


def compute_sha256_from_path(image_path: str) -> str:
    """Compute SHA-256 hash directly from image file path."""
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    return compute_sha256(image_bytes)


def compute_phash(image_path: str) -> str:
    """
    Compute Perceptual Hash (pHash) from image file.
    Similar images = very close hash values (small Hamming distance).
    """
    img = Image.open(image_path).convert("RGB")
    ph = imagehash.phash(img)
    return str(ph)


def compute_phash_from_pil(pil_image: Image.Image) -> str:
    """Compute pHash from a PIL Image object."""
    ph = imagehash.phash(pil_image)
    return str(ph)


def hamming_distance(hash1: str, hash2: str) -> int:
    """
    Calculate Hamming distance between two pHash strings.
    0   = identical images
    1-5 = very similar (edited/compressed)
    6+  = different images
    """
    h1 = imagehash.hex_to_hash(hash1)
    h2 = imagehash.hex_to_hash(hash2)
    return h1 - h2


def is_exact_duplicate(hash1: str, hash2: str) -> bool:
    """Check if two SHA-256 hashes are identical."""
    return hash1 == hash2


def is_perceptual_duplicate(hash1: str, hash2: str,
                            threshold: int = settings.PHASH_THRESHOLD) -> bool:
    """
    Check if two images are perceptually similar.
    Returns True if Hamming distance <= threshold.
    """
    distance = hamming_distance(hash1, hash2)
    return distance <= threshold
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from dotenv import load_dotenv

load_dotenv()

class Config:
    # --- Image Processing ---
    IMAGE_SIZE = (224, 224)         # Resize all images to this
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD  = [0.229, 0.224, 0.225]

    # --- Hashing Thresholds ---
    PHASH_THRESHOLD = 8             # Hamming distance (lower = stricter)

    # --- Embedding Similarity ---
    COSINE_THRESHOLD = 0.98         # Cosine similarity (higher = stricter)

    # --- FAISS ---
    EMBEDDING_DIM = 512             # ResNet18 output size
    FAISS_TOP_K   = 5               # How many similar images to search

    # --- Database ---
    DATABASE_URL = "sqlite:///./data/images.db"

    # --- Storage ---
    UPLOAD_DIR   = "data/uploads"
    MODEL_DIR    = "data/models"
    BEST_MODEL   = "data/models/best.pt"

    # --- Google Drive ---
    GDRIVE_MODEL_PATH = os.getenv("GDRIVE_MODEL_PATH", "")

    # --- API ---
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    DEBUG    = True


# Single instance used everywhere
settings = Config()
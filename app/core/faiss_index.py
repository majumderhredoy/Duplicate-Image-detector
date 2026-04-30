import faiss
import numpy as np
import pickle
import os
from pathlib import Path
from config import settings


class FAISSIndex:
    """
    Manages a FAISS index for fast similarity search.
    Think of it as a smart filing cabinet that finds similar images instantly.
    """

    def __init__(self):
        self.dimension   = settings.EMBEDDING_DIM   # 512 for ResNet18
        self.index       = self._create_index()
        self.image_ids   = []   # Tracks which image_id each embedding belongs to
        self.index_path  = os.path.join(settings.MODEL_DIR, "faiss.index")
        self.ids_path    = os.path.join(settings.MODEL_DIR, "faiss_ids.pkl")
        print(f"FAISS index ready. Dimension: {self.dimension}")

    def _create_index(self) -> faiss.Index:
        """Create a flat L2 index (exact search, great for < 100k images)."""
        index = faiss.IndexFlatL2(self.dimension)
        return index

    def add(self, embedding: np.ndarray, image_id: str) -> None:
        """
        Add one image embedding to the index.
        embedding: numpy array of shape (512,)
        image_id: unique identifier string
        """
        emb = embedding.astype(np.float32).reshape(1, -1)
        self.index.add(emb)
        self.image_ids.append(image_id)

    def search(self, embedding: np.ndarray, top_k: int = settings.FAISS_TOP_K):
        """
        Find top_k most similar images to the given embedding.
        Returns list of (image_id, distance) tuples.
        """
        if self.index.ntotal == 0:
            return []   # Index is empty, nothing to search

        emb = embedding.astype(np.float32).reshape(1, -1)
        top_k = min(top_k, self.index.ntotal)   # Can't search more than we have

        distances, indices = self.index.search(emb, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:   # -1 means no result found
                results.append({
                    "image_id": self.image_ids[idx],
                    "distance": float(dist)
                })
        return results

    def save(self) -> None:
        """Save index to disk so we don't lose it on restart."""
        Path(settings.MODEL_DIR).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.ids_path, "wb") as f:
            pickle.dump(self.image_ids, f)
        print(f"FAISS index saved. Total images: {self.index.ntotal}")

    def load(self) -> bool:
        """Load index from disk. Returns True if successful."""
        if os.path.exists(self.index_path) and os.path.exists(self.ids_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.ids_path, "rb") as f:
                self.image_ids = pickle.load(f)
            print(f"FAISS index loaded. Total images: {self.index.ntotal}")
            return True
        print("No saved FAISS index found. Starting fresh.")
        return False

    def get_total(self) -> int:
        """Return total number of images in index."""
        return self.index.ntotal


# Global instance
faiss_index = FAISSIndex()
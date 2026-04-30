import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from app.core.image_loader import preprocess_for_model, load_image_from_bytes
from config import settings


class ResNetEmbedder:
    """
    Uses pretrained ResNet18 to convert images into 512-dimensional vectors.
    These vectors capture the visual 'meaning' of an image.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = self._load_model()
        print(f"Embedder ready on: {self.device}")

    def _load_model(self) -> nn.Module:
        """Load ResNet18 and remove the final classification layer."""
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Remove last layer → now outputs 512-dim embedding instead of 1000 classes
        model = nn.Sequential(*list(model.children())[:-1])
        model.eval()
        model.to(self.device)
        return model

    def get_embedding(self, image_path: str) -> np.ndarray:
        """
        Convert image file to 512-dimensional embedding vector.
        """
        tensor = preprocess_for_model(image_path)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            embedding = self.model(tensor)

        # Flatten: (1, 512, 1, 1) → (512,)
        embedding = embedding.squeeze().cpu().numpy()
        return embedding

    def get_embedding_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        """
        Convert raw image bytes to embedding (used in API).
        """
        import io
        import tempfile
        import os
        from PIL import Image

        # Save bytes to temp file then process
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        try:
            embedding = self.get_embedding(tmp_path)
        finally:
            os.unlink(tmp_path)  # Clean up temp file

        return embedding

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        1.0 = identical, 0.0 = completely different
        """
        emb1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
        emb2 = emb2 / (np.linalg.norm(emb2) + 1e-8)
        return float(np.dot(emb1, emb2))

    def is_similar(self, emb1: np.ndarray, emb2: np.ndarray,
                   threshold: float = settings.COSINE_THRESHOLD) -> bool:
        """Check if two embeddings are similar enough to be duplicates."""
        score = self.cosine_similarity(emb1, emb2)
        return score >= threshold


# Global instance — created once, reused everywhere
embedder = ResNetEmbedder()
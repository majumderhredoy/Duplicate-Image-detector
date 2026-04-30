import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from app.models.siamese_network import SiameseNetwork
from config import settings


class TrainedModelInference:
    """
    Uses the trained best.pt Siamese Network for embeddings.
    If best.pt doesn't exist → falls back to plain ResNet18.
    System always works either way!
    """

    def __init__(self):
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model     = None
        self.model_type = "resnet"   # Default fallback
        self.transform = self._build_transform()
        self._load_model()

    def _build_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]
            )
        ])

    def _load_model(self):
        """
        Try to load trained best.pt.
        Fall back to plain ResNet18 if not found.
        """
        model_path = settings.BEST_MODEL

        if os.path.exists(model_path):
            try:
                self.model = SiameseNetwork(embedding_dim=256)
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device)
                )
                self.model.eval()
                self.model.to(self.device)
                self.model_type = "siamese"
                print(f"Trained model loaded: {model_path}")
            except Exception as e:
                print(f"Could not load trained model: {e}")
                self._load_resnet_fallback()
        else:
            print("No trained model found. Using ResNet18 fallback.")
            self._load_resnet_fallback()

    def _load_resnet_fallback(self):
        """Load plain ResNet18 as fallback."""
        import torch.nn as nn
        from torchvision import models
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model.eval()
        self.model.to(self.device)
        self.model_type = "resnet"
        print("Using ResNet18 fallback embedder.")

    def get_embedding(self, image_path: str) -> np.ndarray:
        """Get embedding from image file path."""
        img    = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return self._forward(tensor)

    def get_embedding_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Get embedding from raw image bytes (used in API)."""
        import io
        img    = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return self._forward(tensor)

    def _forward(self, tensor: torch.Tensor) -> np.ndarray:
        """Run forward pass and return numpy embedding."""
        with torch.no_grad():
            if self.model_type == "siamese":
                embedding = self.model.forward_one(tensor)
                embedding = embedding.squeeze().cpu().numpy()
            else:
                embedding = self.model(tensor)
                embedding = embedding.squeeze().cpu().numpy()

        # L2 normalize
        norm = np.linalg.norm(embedding) + 1e-8
        return embedding / norm

    def cosine_similarity(self,
                          emb1: np.ndarray,
                          emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        return float(np.dot(emb1, emb2))

    def get_model_info(self) -> dict:
        """Return info about which model is being used."""
        return {
            "model_type"   : self.model_type,
            "model_path"   : settings.BEST_MODEL,
            "model_exists" : os.path.exists(settings.BEST_MODEL),
            "device"       : str(self.device)
        }


# Global instance — used everywhere
inference_model = TrainedModelInference()
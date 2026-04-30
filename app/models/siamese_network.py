import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torchvision import models


class SiameseNetwork(nn.Module):
    """
    Siamese Network for image similarity learning.

    Think of it like training twins to recognize each other.
    Two images go in → network decides if they are the same or different.

    Architecture:
    - Shared ResNet18 backbone (same weights for both images)
    - Custom embedding head
    - Outputs 256-dimensional embedding vector
    """

    def __init__(self, embedding_dim: int = 256):
        super(SiameseNetwork, self).__init__()

        self.embedding_dim = embedding_dim

        # ── Backbone: ResNet18 (pretrained) ─────────────────────
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Remove last fully connected layer
        # ResNet18 output: 512 features → we add our own head
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # ── Embedding Head ───────────────────────────────────────
        # 512 → 256 dimensional embedding
        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pass ONE image through the network.
        Returns normalized embedding vector.
        """
        features  = self.backbone(x)        # (batch, 512, 1, 1)
        embedding = self.embedding_head(features)  # (batch, 256)

        # L2 normalize — makes all embeddings unit length
        # This makes cosine similarity = dot product
        embedding = nn.functional.normalize(embedding, p=2, dim=1)
        return embedding

    def forward(self, img1: torch.Tensor,
                img2: torch.Tensor):
        """
        Pass TWO images through the network.
        Returns embeddings for both images.
        """
        emb1 = self.forward_one(img1)
        emb2 = self.forward_one(img2)
        return emb1, emb2


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Network training.

    - Same images (label=1)     → push embeddings CLOSER together
    - Different images (label=0) → push embeddings FURTHER apart

    margin: minimum distance we want between different images
    """

    def __init__(self, margin: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, emb1: torch.Tensor,
                emb2: torch.Tensor,
                label: torch.Tensor) -> torch.Tensor:
        """
        emb1, emb2: embedding vectors (batch_size, embedding_dim)
        label: 1 = same image pair, 0 = different image pair
        """
        # Euclidean distance between embeddings
        distance = nn.functional.pairwise_distance(emb1, emb2)

        # Contrastive loss formula
        loss = (
            label * distance.pow(2) +                              # Same pair → minimize distance
            (1 - label) * torch.clamp(self.margin - distance, min=0).pow(2)  # Different pair → maximize distance
        )
        return loss.mean()


def get_model(embedding_dim: int = 256) -> SiameseNetwork:
    """Create and return a new Siamese Network."""
    return SiameseNetwork(embedding_dim=embedding_dim)


def load_model(model_path: str,
               embedding_dim: int = 256) -> SiameseNetwork:
    """Load a saved Siamese Network from disk."""
    model = SiameseNetwork(embedding_dim=embedding_dim)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    print(f"Model loaded from: {model_path}")
    return model
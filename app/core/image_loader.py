import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from pathlib import Path
from config import settings


def load_image_cv2(image_path: str) -> np.ndarray:
    """Load image using OpenCV and convert to RGB."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_image_pil(image_path: str) -> Image.Image:
    """Load image using Pillow."""
    img = Image.open(image_path).convert("RGB")
    return img


def resize_image(img: np.ndarray, size: tuple = settings.IMAGE_SIZE) -> np.ndarray:
    """Resize image to target size."""
    return cv2.resize(img, size)


def preprocess_for_model(image_path: str) -> torch.Tensor:
    """
    Full pipeline: Load → Resize → Normalize → Tensor
    Ready for deep learning model input.
    """
    transform = transforms.Compose([
        transforms.Resize(settings.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=settings.NORMALIZE_MEAN,
            std=settings.NORMALIZE_STD
        )
    ])

    img = load_image_pil(image_path)
    tensor = transform(img)
    tensor = tensor.unsqueeze(0)  # Add batch dimension: (1, 3, 224, 224)
    return tensor


def load_image_from_bytes(image_bytes: bytes) -> tuple:
    """
    Load image from raw bytes (used in API uploads).
    Returns both numpy array and PIL image.
    """
    import io
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Convert PIL to numpy for OpenCV operations
    np_img = np.array(pil_img)

    return pil_img, np_img


def save_image(img: np.ndarray, save_path: str) -> None:
    """Save numpy image to disk."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img_bgr)
    print(f"Image saved to: {save_path}")
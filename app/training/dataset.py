import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SiameseDataset(Dataset):
    """
    Dataset that creates image PAIRS for Siamese Network training.

    For each pair:
    - Label 1 = same image (with augmentation applied)
    - Label 0 = different images

    This teaches the network what 'same' and 'different' looks like.
    """

    def __init__(self, image_dir: str, transform=None):
        self.image_dir  = Path(image_dir)
        self.transform  = transform or self._default_transform()
        self.aug_transform = self._augmentation_transform()

        # Collect all image files
        extensions = [".jpg", ".jpeg", ".png", ".webp"]
        self.images = []
        for ext in extensions:
            self.images.extend(list(self.image_dir.glob(f"*{ext}")))
            self.images.extend(list(self.image_dir.glob(f"**/*{ext}")))

        # Remove duplicates
        self.images = list(set(self.images))
        print(f"Dataset loaded: {len(self.images)} images found")

    def _default_transform(self):
        """Standard preprocessing transform."""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]
            )
        ])

    def _augmentation_transform(self):
        """
        Heavy augmentation to simulate real-world edits.
        Same image but: rotated, cropped, brightened, etc.
        """
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        # 2x dataset size: half same pairs, half different pairs
        return len(self.images) * 2

    def __getitem__(self, idx):
        """
        Returns: (img1, img2, label)
        label = 1.0 → same pair
        label = 0.0 → different pair
        """
        # Even index → same pair, Odd index → different pair
        if idx % 2 == 0:
            return self._get_same_pair()
        else:
            return self._get_different_pair()

    def _get_same_pair(self):
        """
        Same image pair: original + augmented version.
        Label = 1.0
        """
        img_path = random.choice(self.images)
        img      = Image.open(img_path).convert("RGB")

        img1 = self.transform(img)
        img2 = self.aug_transform(img)   # Augmented version

        return img1, img2, torch.tensor(1.0)

    def _get_different_pair(self):
        """
        Different image pair: two randomly chosen different images.
        Label = 0.0
        """
        if len(self.images) < 2:
            # If only one image, use heavy augmentation as "different"
            img_path = self.images[0]
            img      = Image.open(img_path).convert("RGB")
            img1     = self.transform(img)
            img2     = self.aug_transform(img)
            return img1, img2, torch.tensor(0.0)

        idx1, idx2 = random.sample(range(len(self.images)), 2)
        img1 = Image.open(self.images[idx1]).convert("RGB")
        img2 = Image.open(self.images[idx2]).convert("RGB")

        return (
            self.transform(img1),
            self.transform(img2),
            torch.tensor(0.0)
        )


def create_sample_images(output_dir: str, num_images: int = 20):
    """
    Create sample training images with different colors and shapes.
    Used when you don't have real training data.
    """
    import numpy as np
    from PIL import ImageDraw

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    colors = [
        "red", "blue", "green", "yellow", "purple",
        "orange", "pink", "cyan", "brown", "gray"
    ]

    for i in range(num_images):
        color = colors[i % len(colors)]
        img   = Image.new("RGB", (300, 300), color=color)
        draw  = ImageDraw.Draw(img)

        # Draw different shapes on each image
        x = random.randint(50, 200)
        y = random.randint(50, 200)
        draw.ellipse([x-30, y-30, x+30, y+30], fill="white")
        draw.rectangle([100, 100, 200, 200],
                       outline="black", width=3)

        save_path = os.path.join(output_dir, f"sample_{i:03d}.jpg")
        img.save(save_path)

    print(f"Created {num_images} sample images in: {output_dir}")
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from app.models.siamese_network import SiameseNetwork, ContrastiveLoss
from app.training.dataset import SiameseDataset
from config import settings


def train_model(
    image_dir  : str   = "data/sample_images",
    epochs     : int   = 10,
    batch_size : int   = 8,
    lr         : float = 0.001,
    save_dir   : str   = "data/models"
):
    """
    Full training pipeline for the Siamese Network.

    Steps:
    1. Load dataset
    2. Split into train/validation
    3. Train for N epochs
    4. Save best model as best.pt
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # ── 1. Dataset ───────────────────────────────────────────
    full_dataset = SiameseDataset(image_dir)

    if len(full_dataset) < 4:
        print("Not enough images! Need at least 2 images.")
        return

    # 80% train, 20% validation
    val_size   = max(1, int(0.2 * len(full_dataset)))
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    print(f"Train samples: {train_size} | Val samples: {val_size}")

    # ── 2. Model, Loss, Optimizer ────────────────────────────
    model     = SiameseNetwork(embedding_dim=256).to(device)
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=5, gamma=0.5
    )

    # ── 3. Training Loop ─────────────────────────────────────
    best_val_loss = float("inf")
    best_model_path = os.path.join(save_dir, "best.pt")
    history = []

    print("\n--- Starting Training ---")
    print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>8} | {'Best':>5}")
    print("-" * 40)

    for epoch in range(1, epochs + 1):

        # ── Train phase ──────────────────────────────────────
        model.train()
        train_loss = 0.0

        for img1, img2, labels in train_loader:
            img1   = img1.to(device)
            img2   = img2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            emb1, emb2 = model(img1, img2)
            loss       = criterion(emb1, emb2, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validation phase ─────────────────────────────────
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for img1, img2, labels in val_loader:
                img1   = img1.to(device)
                img2   = img2.to(device)
                labels = labels.to(device)

                emb1, emb2 = model(img1, img2)
                loss       = criterion(emb1, emb2, labels)
                val_loss  += loss.item()

        val_loss /= len(val_loader)
        scheduler.step()

        # ── Save best model ───────────────────────────────────
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)

        history.append({
            "epoch"     : epoch,
            "train_loss": round(train_loss, 4),
            "val_loss"  : round(val_loss, 4)
        })

        print(
            f"{epoch:>5} | {train_loss:>10.4f} | "
            f"{val_loss:>8.4f} | {'✓' if is_best else ''}"
        )

    print("\n--- Training Complete ---")
    print(f"Best val loss : {best_val_loss:.4f}")
    print(f"Model saved to: {best_model_path}")
    return history


if __name__ == "__main__":
    history = train_model(
        image_dir  = "data/sample_images",
        epochs     = 10,
        batch_size = 8,
        lr         = 0.001
    )
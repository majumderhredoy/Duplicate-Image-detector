readme = """# Image Duplicate Detector

A production-ready system to detect duplicate delivery images using hashing + AI.

## How It Works

The system uses 3 stages:
1. SHA-256 Hash - detects exact duplicates instantly
2. pHash - detects visually similar images
3. Deep Embeddings + FAISS - detects edited/cropped duplicates using AI

## Project Structure
image-duplicate-detector/
├── app/
│   ├── core/
│   │   ├── image_loader.py   # Image loading and preprocessing
│   │   ├── hasher.py         # SHA-256 and pHash
│   │   ├── embedder.py       # ResNet18 embeddings
│   │   ├── faiss_index.py    # FAISS similarity search
│   │   ├── detector.py       # 3-stage detection logic
│   │   ├── database.py       # SQLite database
│   │   └── service.py        # Main service layer
│   ├── api/
│   │   └── routes.py         # FastAPI endpoints
│   ├── models/
│   │   ├── siamese_network.py # Trainable AI model
│   │   └── inference.py      # Model inference
│   ├── training/
│   │   ├── dataset.py        # Training data preparation
│   │   └── trainer.py        # Training script
│   └── main.py               # FastAPI app
├── data/
│   ├── models/               # Saved models (best.pt)
│   ├── uploads/              # Uploaded images
│   └── sample_images/        # Sample training images
├── tests/
│   └── test_detection.py     # Full system tests
├── config.py                 # All settings
├── Dockerfile                # Docker container
├── requirements.txt          # Python dependencies
└── README.md                 # This file

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the API server
```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Open API docs
http://localhost:8000/docs
 
 ## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/v1/upload | Upload image for duplicate check |
| GET | /api/v1/stats | Get system statistics |
| GET | /api/v1/health | Health check |

## Upload Response

```json
{
  "status": "accepted | flagged | rejected",
  "message": "Image accepted and stored",
  "image_id": "uuid-here",
  "similarity_score": 0.0,
  "matched_image_id": null,
  "stage": "none | sha256 | phash | embedding",
  "timestamp": "2026-01-01T00:00:00"
}
```

## Train the AI Model

```bash
python -m app.training.trainer
```

The best model is saved to `data/models/best.pt` automatically.

## Run Tests

```bash
python -m tests.test_detection
```

Expected: 5/5 tests passing

## Run with Docker

```bash
docker build -t image-duplicate-detector .
docker run -p 8000:8000 image-duplicate-detector
```

## Configuration

Edit `config.py` to change:
* `PHASH_THRESHOLD` - perceptual hash sensitivity (default: 8)
* `COSINE_THRESHOLD` - embedding similarity threshold (default: 0.98)
* `FAISS_TOP_K` - number of similar images to search (default: 5)

## Tech Stack

* Python 3.12
* FastAPI - REST API
* PyTorch + ResNet18 - Deep learning embeddings
* FAISS - Fast similarity search
* imagehash - Perceptual hashing
* OpenCV + Pillow - Image processing
* SQLAlchemy + SQLite - Database
"""

with open('README.md', 'w', encoding='utf-8') as f:
    f.write(readme)

print('README.md written!')


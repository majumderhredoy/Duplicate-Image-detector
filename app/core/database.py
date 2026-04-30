import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import numpy as np
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, String,
    Float, DateTime, Text, Integer
)
from sqlalchemy.orm import declarative_base, sessionmaker
from config import settings

Base = declarative_base()


class ImageRecord(Base):
    """
    Database table for storing image metadata.
    One row = one uploaded image.
    """
    __tablename__ = "images"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    image_id    = Column(String, unique=True, nullable=False)
    user_id     = Column(String, nullable=False)
    delivery_id = Column(String, nullable=False)
    timestamp   = Column(DateTime, default=datetime.utcnow)
    sha256      = Column(String, nullable=False)
    phash       = Column(String, nullable=False)
    embedding   = Column(Text, nullable=True)   # Stored as JSON string
    image_url   = Column(String, nullable=True)
    status      = Column(String, default="accepted")


class Database:
    """Handles all database operations."""

    def __init__(self):
        # Create data directory if not exists
        os.makedirs("data", exist_ok=True)

        self.engine  = create_engine(
            settings.DATABASE_URL,
            connect_args={"check_same_thread": False}
        )
        self.Session = sessionmaker(bind=self.engine)
        self._create_tables()
        print("Database ready!")

    def _create_tables(self):
        """Create tables if they don't exist yet."""
        Base.metadata.create_all(self.engine)

    def add_image(self,
                  image_id: str,
                  user_id: str,
                  delivery_id: str,
                  sha256: str,
                  phash: str,
                  embedding: np.ndarray,
                  image_url: str = "",
                  status: str = "accepted") -> ImageRecord:
        """Save a new image record to database."""
        session = self.Session()
        try:
            record = ImageRecord(
                image_id    = image_id,
                user_id     = user_id,
                delivery_id = delivery_id,
                sha256      = sha256,
                phash       = phash,
                embedding   = json.dumps(embedding.tolist()),
                image_url   = image_url,
                status      = status,
                timestamp   = datetime.utcnow()
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record
        finally:
            session.close()

    def get_all_records(self) -> list:
        """
        Get all image records as list of dicts.
        Used by detector for SHA-256 and pHash comparisons.
        """
        session = self.Session()
        try:
            rows = session.query(ImageRecord).all()
            return [
                {
                    "image_id"   : r.image_id,
                    "user_id"    : r.user_id,
                    "delivery_id": r.delivery_id,
                    "sha256"     : r.sha256,
                    "phash"      : r.phash,
                    "status"     : r.status,
                    "timestamp"  : str(r.timestamp)
                }
                for r in rows
            ]
        finally:
            session.close()

    def get_by_image_id(self, image_id: str) -> dict:
        """Find one image record by its ID."""
        session = self.Session()
        try:
            row = session.query(ImageRecord).filter_by(image_id=image_id).first()
            if not row:
                return None
            return {
                "image_id"   : row.image_id,
                "user_id"    : row.user_id,
                "delivery_id": row.delivery_id,
                "sha256"     : row.sha256,
                "phash"      : row.phash,
                "status"     : row.status,
                "timestamp"  : str(row.timestamp)
            }
        finally:
            session.close()

    def get_total_count(self) -> int:
        """Return total number of images stored."""
        session = self.Session()
        try:
            return session.query(ImageRecord).count()
        finally:
            session.close()


# Global instance
db = Database()
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import io
import time
import pandas as pd
from PIL import Image
from app.core.faiss_index import faiss_index

st.set_page_config(page_title="Image Duplicate Detector", page_icon="🔍", layout="centered")
st.title("🔍 Delivery Image Duplicate Detector")
st.markdown("Upload a delivery photo to check if it is a duplicate.")

@st.cache_resource
def load_system():
    from app.core.service import image_service
    from app.core.database import db
    return image_service, db

try:
    image_service, db = load_system()
    system_loaded = True
except Exception as e:
    st.error(f"System error: {e}")
    system_loaded = False

if system_loaded:
    with st.sidebar:
        st.header("📊 System Stats")
        stats = image_service.get_stats()
        st.metric("Total Images in DB", stats["total_images_in_db"])
        st.metric("Images in FAISS Index", stats["total_images_in_faiss"])
        st.divider()
        st.header("⚙️ Detection Stages")
        st.markdown("1. 🔐 **SHA-256** — Exact match")
        st.markdown("2. 👁️ **pHash** — Visual similarity")
        st.markdown("3. 🧠 **AI Embedding** — Deep similarity")
        if st.button("🔄 Refresh Stats"):
            st.rerun()

        st.divider()
        st.header("🗑️ Reset Database")
        if st.button("🗑️ Clear All Images", type="primary"):
            try:
                # Dispose DB connections
                db.engine.dispose()
                import time
                time.sleep(0.3)
                # Delete files
                for f in ["data/images.db",
                          "data/models/faiss.index",
                          "data/models/faiss_ids.pkl"]:
                    if os.path.exists(f):
                        os.remove(f)
                # Reinitialize
                db.__init__()
                faiss_index.__init__()
                # Clear streamlit cache
                st.cache_resource.clear()
                st.success("✅ Database cleared!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.subheader("📤 Upload Image")
    col1, col2 = st.columns(2)
    with col1:
        user_id = st.text_input("User ID", value="user_001")
    with col2:
        delivery_id = st.text_input("Delivery ID", value="del_001")

    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        image_bytes = uploaded_file.read()
        pil_image = Image.open(io.BytesIO(image_bytes))
        st.divider()
        st.subheader("🖼️ Uploaded Image")
        st.image(pil_image, width=300)

        if st.button("🔍 Check for Duplicates", type="primary"):
            st.divider()
            st.subheader("🔬 Running Detection...")
            progress = st.progress(0)
            progress.progress(20, text="Stage 1: SHA-256 hash check...")
            time.sleep(0.4)
            progress.progress(50, text="Stage 2: Perceptual hash check...")
            time.sleep(0.4)
            progress.progress(80, text="Stage 3: AI embedding check...")
            time.sleep(0.4)
            progress.progress(100, text="Done!")
            time.sleep(0.3)
            progress.empty()

            result = image_service.process_upload(
                image_bytes=image_bytes,
                user_id=user_id,
                delivery_id=delivery_id,
                image_url=uploaded_file.name
            )

            st.divider()
            st.subheader("📋 Result")

            if result["status"] == "accepted":
                st.success("✅ Image Accepted and Saved!")
                st.balloons()
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Status", "✅ Accepted")
                with col2:
                    st.metric("Similarity Score", "0.0%")
                st.info(f"💾 Saved with ID: {result['image_id']}")

            elif result["status"] == "flagged":
                st.warning("⚠️ WARNING! Similar Image Detected!")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Status", "⚠️ Flagged")
                    st.metric("Similarity", f"{result['similarity_score']:.0%}")
                with col2:
                    st.metric("Stage", result["stage"].upper())
                st.error(f"🚫 Image NOT saved! {result['message']}")
                st.warning(f"Matched image ID: {result['matched_image_id']}")

            elif result["status"] == "rejected":
                st.error("🚫 WARNING! Exact Duplicate Detected!")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Status", "❌ Rejected")
                    st.metric("Similarity", "100%")
                with col2:
                    st.metric("Stage", result["stage"].upper())
                st.error(f"🚫 Image NOT saved! {result['message']}")
                st.warning(f"Matched image ID: {result['matched_image_id']}")

            with st.expander("🔍 Full Detection Details"):
                st.json(result)

    st.divider()
    st.subheader("🗄️ Saved Images Database")
    records = db.get_all_records()
    if records:
        df = pd.DataFrame(records)[["image_id", "user_id", "delivery_id", "status", "timestamp"]]
        df["image_id"] = df["image_id"].str[:8] + "..."
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No images saved yet. Upload one above!")

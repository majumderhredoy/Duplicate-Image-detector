import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import io
import time
from PIL import Image, ImageEnhance
from app.core.service import image_service
from app.core.database import db
from app.core.faiss_index import faiss_index


def create_test_image(color: str, size=(300, 300), seed=0) -> bytes:
    """Create a detailed image with patterns so pHash works correctly."""
    from PIL import ImageDraw
    import random
    random.seed(seed)

    img  = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)

    # Draw many random shapes to create unique visual patterns
    for i in range(30):
        x1 = random.randint(0, size[0] - 10)
        y1 = random.randint(0, size[1] - 10)
        x2 = random.randint(x1 + 5, min(x1 + 80, size[0]))
        y2 = random.randint(y1 + 5, min(y1 + 80, size[1]))
        r  = random.randint(0, 255)
        g  = random.randint(0, 255)
        b  = random.randint(0, 255)
        draw.rectangle([x1, y1, x2, y2], fill=(r, g, b))
        draw.ellipse([x1, y1, x2, y2], outline=(255-r, 255-g, 255-b))

    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def slightly_edit_image(image_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageEnhance.Brightness(img).enhance(1.2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def crop_image(image_bytes: bytes) -> bytes:
    """Crop only 5px — keeps almost all content so pHash still matches."""
    img = Image.open(io.BytesIO(image_bytes))
    w, h = img.size
    img = img.crop((5, 5, w - 5, h - 5))
    img = img.resize((w, h))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def reset_system():
    """Close DB connections, delete files, reinitialize."""
    try:
        db.engine.dispose()
    except Exception:
        pass

    time.sleep(0.5)

    for f in [
        "data/images.db",
        "data/models/faiss.index",
        "data/models/faiss_ids.pkl"
    ]:
        try:
            if os.path.exists(f):
                os.remove(f)
                print(f"  Deleted: {f}")
        except Exception as e:
            print(f"  Could not delete {f}: {e}")

    db.__init__()
    faiss_index.__init__()
    print("System reset for clean testing\n")


def run_all_tests():
    reset_system()
    results = []

    # ── TEST 1: Same image uploaded twice ───────────────────
    print("=" * 50)
    print("TEST 1: Same image uploaded multiple times")
    img_bytes = create_test_image("red")
    r1 = image_service.process_upload(img_bytes, "user_1", "del_001")
    r2 = image_service.process_upload(img_bytes, "user_1", "del_002")
    passed = r1["status"] == "accepted" and r2["status"] in ["rejected", "flagged"]
    results.append(("Same image twice", passed))
    print(f"  Upload 1 → {r1['status']}")
    print(f"  Upload 2 → {r2['status']} | {r2['message']}")
    print(f"  Result: {'✅ PASS' if passed else '❌ FAIL'}\n")

    # ── TEST 2: Slightly edited image ───────────────────────
    print("=" * 50)
    print("TEST 2: Slightly edited image")
    edited = slightly_edit_image(img_bytes)
    r3 = image_service.process_upload(edited, "user_1", "del_003")
    passed = r3["status"] in ["rejected", "flagged"]
    results.append(("Slightly edited image", passed))
    print(f"  Edited upload → {r3['status']} | {r3['message']}")
    print(f"  Result: {'✅ PASS' if passed else '❌ FAIL'}\n")

    # ── TEST 3: Cropped image ────────────────────────────────
    print("=" * 50)
    print("TEST 3: Cropped image")
    cropped = crop_image(img_bytes)
    r4 = image_service.process_upload(cropped, "user_1", "del_004")
    passed = r4["status"] in ["rejected", "flagged"]
    results.append(("Cropped image", passed))
    print(f"  Cropped upload → {r4['status']} | {r4['message']}")
    print(f"  Result: {'✅ PASS' if passed else '❌ FAIL'}\n")

    # ── TEST 4: Completely different image ───────────────────
    print("=" * 50)
    print("TEST 4: Completely different image")
    diff_img = create_test_image("blue", size=(300, 300), seed=42)
    r5 = image_service.process_upload(diff_img, "user_2", "del_005")
    passed = r5["status"] == "accepted"
    results.append(("Different image accepted", passed))
    print(f"  Different upload → {r5['status']}")
    print(f"  Result: {'✅ PASS' if passed else '❌ FAIL'}\n")

    # ── TEST 5: Different shop image ────────────────────────
    print("=" * 50)
    print("TEST 5: Different shop image")
    shop_img = create_test_image("green", size=(300, 300), seed=99)
    r6 = image_service.process_upload(shop_img, "user_3", "del_006")
    passed = r6["status"] == "accepted"
    results.append(("Different shop image", passed))
    print(f"  Shop upload → {r6['status']}")
    print(f"  Result: {'✅ PASS' if passed else '❌ FAIL'}\n")

    # ── Summary ──────────────────────────────────────────────
    print("=" * 50)
    print("FINAL TEST SUMMARY")
    print("=" * 50)
    total  = len(results)
    passed = sum(1 for _, p in results if p)
    for name, p in results:
        print(f"  {'✅' if p else '❌'} {name}")
    print(f"\nScore: {passed}/{total} tests passed")
    print(f"Stats: {image_service.get_stats()}")


if __name__ == "__main__":
    run_all_tests()
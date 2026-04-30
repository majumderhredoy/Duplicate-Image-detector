import urllib.request
import json

BASE_URL = "http://localhost:8000/api/v1"

def test_health():
    r = urllib.request.urlopen(f"{BASE_URL}/health")
    print("Health:", json.loads(r.read()))

def test_upload(filepath, user_id, delivery_id):
    with open(filepath, "rb") as f:
        img_data = f.read()

    boundary = "boundary123"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="user_id"\r\n\r\n{user_id}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="delivery_id"\r\n\r\n{delivery_id}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode() + img_data + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(f"{BASE_URL}/upload", data=body)
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

    try:
        r = urllib.request.urlopen(req)
        return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())

if __name__ == "__main__":
    test_health()

    print("\n--- Upload 1 (should be accepted) ---")
    r1 = test_upload("data/sample_images/test.jpg", "user_001", "del_001")
    print(r1)

    print("\n--- Upload 2 same image (should be rejected) ---")
    r2 = test_upload("data/sample_images/test.jpg", "user_001", "del_002")
    print(r2)
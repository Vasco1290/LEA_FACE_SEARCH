import os
import json
import cv2
import numpy as np
import faiss

from face_engine.engine import app

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIR = os.path.join(BASE_DIR, "image")
EMBED_PATH = os.path.join(BASE_DIR, "embeddings.npy")
INDEX_PATH = os.path.join(BASE_DIR, "faiss.index")
META_PATH = os.path.join(BASE_DIR, "metadata.json")


# ---------------- BUILD DATABASE ----------------
def build_database():
    embeddings = []
    metadata = []

    print("[INFO] Building face database...\n")

    for person_id in os.listdir(IMAGE_DIR):
        person_path = os.path.join(IMAGE_DIR, person_id)

        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"[SKIP] Cannot read image: {img_path}")
                    continue

                faces = app.get(img)

                if len(faces) == 0:
                    print(f"[SKIP] No face detected: {person_id}/{img_name}")
                    continue

                # Take the largest face
                face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                embedding = face.embedding.astype("float32")

                embeddings.append(embedding)
                metadata.append({
                    "person_id": person_id,
                    "image": img_name
                })

                print(f"[OK] {person_id}/{img_name}")

            except Exception as e:
                print(f"[ERROR] {img_path} -> {e}")

    if len(embeddings) == 0:
        raise RuntimeError("❌ No faces found. Database is empty.")

    embeddings = np.array(embeddings, dtype="float32")

    # ---------------- SAVE ----------------
    np.save(EMBED_PATH, embeddings)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)

    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n[SUCCESS] Database built successfully!")
    print("Total faces indexed:", len(embeddings))


# ---------------- ENTRY POINT ----------------
if __name__ == "__main__":
    build_database()

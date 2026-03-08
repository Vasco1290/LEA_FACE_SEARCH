import os
import json
import cv2
import numpy as np
import faiss
from collections import defaultdict
from insightface.app import FaceAnalysis

# ==========================
# PATH CONFIG
# ==========================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DB_DIR = os.path.join(BASE_DIR, "database")
IMAGE_DB_DIR = os.path.join(DB_DIR, "image")

EMBED_PATH = os.path.join(DB_DIR, "embeddings.npy")
INDEX_PATH = os.path.join(DB_DIR, "faiss.index")
META_PATH = os.path.join(DB_DIR, "metadata.json")

UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

# ==========================
# LOAD FACE ENGINE
# ==========================
print("[INFO] Loading Face Engine...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))

print("[SUCCESS] Face Engine Loaded")

# ==========================
# LOAD DATABASE
# ==========================
def load_database():
    if not os.path.exists(EMBED_PATH):
        raise FileNotFoundError("embeddings.npy not found")

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("faiss.index not found")

    if not os.path.exists(META_PATH):
        raise FileNotFoundError("metadata.json not found")

    embeddings = np.load(EMBED_PATH)
    index = faiss.read_index(INDEX_PATH)

    with open(META_PATH, "r") as f:
        metadata = json.load(f)

    return embeddings, index, metadata


# ==========================
# EXTRACT QUERY EMBEDDING
# ==========================
def extract_query_embedding(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Query image not found: {image_path}")

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Failed to read image")

    faces = app.get(img)

    if len(faces) == 0:
        raise Exception("No face detected in query image")

    # Take most confident face
    face = sorted(faces, key=lambda x: x.det_score, reverse=True)[0]

    return face.embedding.astype("float32")


# ==========================
# SEARCH FUNCTION
# ==========================
def search_face(query_image_path, top_k=10):
    embeddings, index, metadata = load_database()

    query_embedding = extract_query_embedding(query_image_path)
    query_embedding = np.expand_dims(query_embedding, axis=0)

    distances, indices = index.search(query_embedding, top_k)

    grouped_results = defaultdict(list)

    for idx, dist in zip(indices[0], distances[0]):
        entry = metadata[idx]

        person_id = entry["person_id"]
        image_path = entry["image"]

        grouped_results[person_id].append({
            "image": image_path,
            "distance": float(dist)
        })

    # Rank persons by best (lowest) distance
    ranked_results = sorted(
        grouped_results.items(),
        key=lambda x: min(hit["distance"] for hit in x[1])
    )

    return ranked_results


# ==========================
# TEST RUN (STEP 4)
# ==========================
if __name__ == "__main__":
    query_image = os.path.join(UPLOADS_DIR, "query.jpeg")

    print("\n[INFO] Running face search...")
    results = search_face(query_image, top_k=10)

    print("\n========== SEARCH RESULTS ==========\n")

    for person_id, matches in results:
        best_distance = min(m["distance"] for m in matches)

        print(f"PERSON: {person_id}")
        print(f"BEST DISTANCE: {best_distance:.4f}")

        for m in matches:
            print(f"  └─ {m['image']}  (dist={m['distance']:.4f})")

        print("----------------------------------")

    print("\n[✓] Search complete")

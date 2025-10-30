from flask import Flask, request, jsonify
import faiss
import numpy as np
import pickle
import requests
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app) # Enable CORS for all routes

# === File paths ===
INDEX_FILE = "index.faiss"
META_FILE = "metadata.pkl"

# === Initialize FAISS index ===
if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "rb") as f:
        metadata = pickle.load(f)
else:
    index = None
    metadata = []

# === Helper: Generate embedding using local Ollama ===
def get_embedding(text):
    try:
        res = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": "nomic-embed-text", "prompt": text},
            timeout=30
        ).json()
        if "embedding" not in res:
            return None, f"Ollama response missing 'embedding' key. Full response: {res}"
        return np.array(res["embedding"], dtype="float32"), None
    except requests.exceptions.ConnectionError:
        error_msg = "Error: Ollama server is not reachable. Please ensure Ollama is running and the 'nomic-embed-text' model is downloaded."
        print(error_msg)
        return None, error_msg
    except Exception as e:
        error_msg = f"An unexpected error occurred during embedding generation: {e}"
        print(error_msg)
        return None, error_msg

# === Route: Add a new page ===
@app.route("/add_page", methods=["POST"])
def add_page():
    global index, metadata
    data = request.json
    url = data["url"]
    content = data["content"]

    emb, error_msg = get_embedding(content)
    if emb is None:
        return jsonify({"error": error_msg}), 500
    dim = emb.shape[0]

    # Initialize index if not exists
    if index is None:
        index = faiss.IndexFlatL2(dim)

    index.add(np.array([emb]))
    metadata.append({"url": url, "content": content})

    # Save index and metadata
    faiss.write_index(index, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)

    return jsonify({"message": "Page added successfully", "url": url})

# === Route: Semantic search ===
@app.route("/search", methods=["POST"])
def search():
    query = request.json["query"]
    print(f"Received search query: {query}")
    q_emb, error_msg = get_embedding(query)
    if q_emb is None:
        return jsonify({"error": error_msg}), 500
    q_emb = q_emb.reshape(1, -1)
    print(f"Query embedding (first 5 values): {q_emb[0][:5]}")

    if index is None or len(metadata) == 0:
        return jsonify({"message": "No indexed pages yet. Add some pages first."}), 200

    D, I = index.search(q_emb, k=min(5, len(metadata)))
    results = []
    print("Search Results:")
    for i, idx in enumerate(I[0]):
        result_url = metadata[idx]["url"]
        result_snippet = metadata[idx]["content"][:300]
        result_score = float(D[0][i])
        print(f"  - URL: {result_url}, Score: {result_score}, Snippet: {result_snippet}")
        results.append({
            "url": result_url,
            "score": result_score,
            "snippet": result_snippet
        })

    return jsonify(results)

if __name__ == "__main__":
    app.run(port=5000, debug=True)
    
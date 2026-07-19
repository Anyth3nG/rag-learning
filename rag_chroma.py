"""
RAG example using Chroma as a real (persistent) vector database.

Key difference from the numpy version:
- Chunks are embedded ONCE and stored on disk in a Chroma collection.
- Re-running the script on the same file reuses the stored embeddings
  instead of re-embedding everything from scratch every time.
- Chroma handles the similarity search internally (no manual cosine
  similarity code needed).

Setup:
    pip install anthropic sentence-transformers chromadb --break-system-packages
    export ANTHROPIC_API_KEY="your-key-here"

Run:
    python3 rag_chroma.py odyssey.txt
"""

import sys
import os
import hashlib
import chromadb
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic

CHUNK_SIZE = 500
TOP_K = 10
DB_PATH = "./chroma_db"  # folder where Chroma persists data to disk


def chunk_text(text, chunk_size=CHUNK_SIZE):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) < chunk_size:
            current += p + "\n\n"
        else:
            if current:
                chunks.append(current.strip())
            current = p + "\n\n"
    if current:
        chunks.append(current.strip())
    return chunks


def get_collection_name(filepath):
    """Derive a stable collection name from the file's path + content hash.
    This way, if the file changes, we get a fresh collection instead of
    silently reusing stale embeddings."""
    with open(filepath, "rb") as f:
        content_hash = hashlib.md5(f.read()).hexdigest()[:8]
    base_name = os.path.splitext(os.path.basename(filepath))[0]
    return f"{base_name}_{content_hash}"


class EmbeddingFunction:
    """Wraps sentence-transformers so Chroma can call it internally."""
    def __init__(self, model):
        self.model = model

    def __call__(self, input):
        return self.model.encode(input).tolist()

    def name(self):
        return "sentence-transformers-all-MiniLM-L6-v2"


def generate_answer(client, question, retrieved_chunks):
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""Answer the question using ONLY the context below.
If the context doesn't contain the answer, say so.

Context:
{context}

Question: {question}"""

    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 rag_chroma.py <path_to_text_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    collection_name = get_collection_name(filepath)

    print("Loading embedding model...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embedding_fn = EmbeddingFunction(embed_model)

    chroma_client = chromadb.PersistentClient(path=DB_PATH)

    existing_collections = [c.name for c in chroma_client.list_collections()]

    if collection_name in existing_collections:
        print(f"Found existing embeddings for this exact file — reusing them (no re-embedding).")
        collection = chroma_client.get_collection(
            name=collection_name, embedding_function=embedding_fn
        )
    else:
        print("No existing embeddings found for this file — embedding now...")
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)
        print(f"Created {len(chunks)} chunks")

        collection = chroma_client.create_collection(
            name=collection_name, embedding_function=embedding_fn
        )

        # Chroma needs a unique string ID per chunk
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        collection.add(documents=chunks, ids=ids)
        print("Chunks embedded and stored in Chroma.")

    client = Anthropic()

    print(f"\nReady. Ask questions about {filepath} (type 'quit' to exit).\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        results = collection.query(query_texts=[question], n_results=TOP_K)
        retrieved_chunks = results["documents"][0]
        distances = results["distances"][0]

        print("\n--- Retrieved chunks ---")
        for i, (chunk, dist) in enumerate(zip(retrieved_chunks, distances), 1):
            preview = chunk[:100].replace("\n", " ")
            print(f"[{i}] distance={dist:.3f}  {preview}...")
        print("------------------------\n")

        answer = generate_answer(client, question, retrieved_chunks)
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()
"""
Minimal RAG (Retrieval-Augmented Generation) example.

What this script does:
1. Reads a text file
2. Splits it into chunks
3. Embeds each chunk into a vector (using a free local model)
4. Stores the vectors in a simple in-memory list (no database needed for this scale)
5. On a question: embeds the question, finds the most similar chunks,
   and sends them + the question to Claude to generate an answer

Setup:
    pip install anthropic sentence-transformers numpy --break-system-packages

    export ANTHROPIC_API_KEY="your-key-here"

Run:
    python mini_rag.py your_document.txt
"""

import sys
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic

CHUNK_SIZE = 500  # characters per chunk
TOP_K = 10         # how many chunks to retrieve per question


def chunk_text(text, chunk_size=CHUNK_SIZE):
    """Split text into rough chunks, breaking on paragraph boundaries where possible."""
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


def embed_chunks(model, chunks):
    """Turn each text chunk into a vector."""
    return model.encode(chunks)


def retrieve_top_chunks(model, chunks, chunk_vectors, question, top_k=TOP_K):
    """Embed the question, then find the most similar chunks via cosine similarity."""
    question_vector = model.encode([question])[0]

    # cosine similarity between question and every chunk
    similarities = np.dot(chunk_vectors, question_vector) / (
        np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(question_vector)
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(chunks[i], similarities[i]) for i in top_indices]


def generate_answer(client, question, retrieved_chunks):
    """Send the question + retrieved context to Claude for a grounded answer."""
    context = "\n\n---\n\n".join(chunk for chunk, score in retrieved_chunks)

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
        print("Usage: python mini_rag.py <path_to_text_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    print("Loading embedding model...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Chunking document...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")

    print("Embedding chunks...")
    chunk_vectors = embed_chunks(embed_model, chunks)

    client = Anthropic()  # reads ANTHROPIC_API_KEY from environment

    print("\nReady. Ask questions about the document (type 'quit' to exit).\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        top_chunks = retrieve_top_chunks(embed_model, chunks, chunk_vectors, question)

        print("\n--- Retrieved chunks ---")
        for i, (chunk, score) in enumerate(top_chunks, 1):
            preview = chunk[:120].replace("\n", " ")
            print(f"[{i}] score={score:.3f}  {preview}...")
        print("------------------------\n")

        answer = generate_answer(client, question, top_chunks)
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()
"""
Diagnostic: find out exactly where a specific chunk ranks for a given question.

Run:
    python3 debug_retrieval.py odyssey.txt
"""

import sys
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 500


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


def main():
    filepath = sys.argv[1]
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks\n")

    # Find the chunk(s) that contain our known target text
    target_keyword = "Cicones"
    target_indices = [i for i, c in enumerate(chunks) if target_keyword in c]
    if not target_indices:
        print(f"Couldn't find '{target_keyword}' in any chunk — check chunking.")
        return

    print(f"'{target_keyword}' found in chunk(s): {target_indices}\n")

    chunk_vectors = model.encode(chunks)

    question = "after odysseus set out home after the trojan war what was the first island he and his crew came across"
    question_vector = model.encode([question])[0]

    similarities = np.dot(chunk_vectors, question_vector) / (
        np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(question_vector)
    )

    # Rank every chunk by similarity, find where our target chunk lands
    ranking = np.argsort(similarities)[::-1]
    rank_lookup = {chunk_idx: rank for rank, chunk_idx in enumerate(ranking, 1)}

    for target_idx in target_indices:
        score = similarities[target_idx]
        rank = rank_lookup[target_idx]
        print(f"Chunk {target_idx} (contains '{target_keyword}'):")
        print(f"  Rank: {rank} out of {len(chunks)}")
        print(f"  Score: {score:.3f}")
        print(f"  Preview: {chunks[target_idx][:150]}...\n")

    print("Top 6 chunks for comparison:")
    for rank, idx in enumerate(ranking[:6], 1):
        preview = chunks[idx][:80].replace("\n", " ")
        print(f"  [{rank}] score={similarities[idx]:.3f}  chunk {idx}: {preview}...")


if __name__ == "__main__":
    main()
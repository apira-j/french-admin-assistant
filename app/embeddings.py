"""Turn every chunk into a vector once, and save the vectors to disk.

Run:  python -m app.embeddings
If it stops halfway, run it again: it continues where it stopped.
"""

import hashlib
from pathlib import Path

import numpy as np

from app.llm import EMBED_MODEL

VECTORS_FILE = Path("data/vectors.npz")
BATCH_SIZE = 32


def chunk_text(chunk):
    return f"{chunk['title']}\n{chunk['text']}"


def fingerprint(chunks):
    """A short code that changes when the chunks or the embedding model change."""
    return hashlib.sha256("\n".join([EMBED_MODEL, *(chunk_text(c) for c in chunks)]).encode()).hexdigest()


def normalize(vectors):
    """Give every vector length 1, so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def save(path, vectors, code):
    temporary = path.with_name("partial-" + path.name)
    np.savez(temporary, vectors=np.asarray(vectors, dtype=np.float16), code=code)
    temporary.replace(path)


def load_saved(path, code):
    """Return saved vectors, or None if they are missing or belong to other chunks."""
    if not path.exists():
        return None
    with np.load(path) as saved:
        return saved["vectors"] if str(saved["code"]) == code else None


def build_vectors(chunks, embed, path=VECTORS_FILE, save_every=20):
    code = fingerprint(chunks)
    saved = load_saved(path, code)
    vectors = [] if saved is None else list(saved)
    for number, start in enumerate(range(len(vectors), len(chunks), BATCH_SIZE), 1):
        batch = chunks[start:start + BATCH_SIZE]
        vectors.extend(normalize(embed([chunk_text(c) for c in batch])))
        if number % save_every == 0:
            save(path, vectors, code)
            print(f"{len(vectors)} / {len(chunks)}")
    save(path, vectors, code)
    return np.asarray(vectors, dtype=np.float32)


def load_vectors(chunks, path=VECTORS_FILE):
    vectors = load_saved(path, fingerprint(chunks))
    if vectors is None or len(vectors) != len(chunks):
        raise RuntimeError("Vectors are missing or out of date. Run: python -m app.embeddings")
    return vectors.astype(np.float32)


if __name__ == "__main__":
    from app.ingest import load_chunks
    from app.llm import embed, start_usage

    used = start_usage()
    all_chunks = load_chunks()
    build_vectors(all_chunks, embed)
    print(f"Saved {len(all_chunks)} vectors to {VECTORS_FILE}. Tokens used: {used['embed_tokens']}")

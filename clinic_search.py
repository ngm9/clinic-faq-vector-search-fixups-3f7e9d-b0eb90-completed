"""Clinic FAQ helper: local vector search over the clinic handbook.

The handbook is split into passages, each passage becomes an embedding, and
the passages live in a Qdrant collection that runs inside this process
(local mode: no server, no network). A staff question is answered with the
closest passages, assembled into a short block of text with a source label
for each passage.

Command line:
    python3 clinic_search.py index [HANDBOOK_JSON]
    python3 clinic_search.py ask "question" [--department NAME] [--top-k N]
"""
import argparse
import json
import os
import re
import sys
import uuid
import zlib
from typing import Dict, List, Optional

import numpy as np
from qdrant_client import QdrantClient, models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CURRENT_HANDBOOK = os.path.join(DATA_DIR, "policy_docs_v2.json")
INDEX_PATH = os.path.join(DATA_DIR, "qdrant_index")

COLLECTION = "clinic_passages"
DIM = 256
CHUNK_SIZE = 160
CHUNK_OVERLAP = 40
CONTEXT_BUDGET = 700

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "if", "in", "is", "it", "my", "of", "on", "or", "our", "should", "the", "their", "there",
    "they", "this", "to", "what", "when", "where", "which", "who", "will", "with", "you", "your",
    "we", "me", "get", "has", "have", "any", "after", "before", "long", "much", "many",
}


# ---------------------------------------------------------------- documents

def load_documents(path: str = CURRENT_HANDBOOK) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)["documents"]


# ----------------------------------------------------------------- chunking

def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_END.split(text or "") if s.strip()]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Pack whole sentences into passages of about chunk_size characters.

    Each passage after the first starts with the last sentence of the one
    before it, so a rule that sits on a join is never split across two
    unrelated fragments.
    """
    sentences = split_sentences(text)
    chunks: List[str] = []
    start, carried = 0, False
    while start < len(sentences):
        end = start + 1
        size = len(sentences[start])
        if carried:
            size += 1 + len(sentences[end])
            end += 1
        while end < len(sentences) and size + 1 + len(sentences[end]) <= chunk_size:
            size += 1 + len(sentences[end])
            end += 1
        chunks.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        carried = overlap > 0
        start = end - 1 if carried else end
    return chunks


def chunk_documents(documents: List[Dict], chunk_size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    results = []
    for doc in documents:
        for index, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            results.append({
                "doc_id": doc["doc_id"],
                "section": doc.get("section", ""),
                "department": doc.get("department", ""),
                "superseded_by": doc.get("superseded_by"),
                "chunk_index": index,
                "text": piece,
            })
    return results



# ---------------------------------------------------------------- embedding

def _terms(text: str) -> List[str]:
    words = []
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if word in _STOP_WORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


def embed(text: str) -> np.ndarray:
    """Hashed character-trigram counts of the meaningful words in text."""
    vector = np.zeros(DIM, dtype=np.float32)
    for word in _terms(text):
        padded = f" {word} "
        for i in range(len(padded) - 2):
            vector[zlib.crc32(padded[i:i + 3].encode("utf-8")) % DIM] += 1.0
    return vector


# -------------------------------------------------------------------- store

class VectorStore:
    def __init__(self, path: Optional[str] = None):
        self.client = QdrantClient(path=path) if path else QdrantClient(location=":memory:")
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(size=DIM, distance=models.Distance.DOT),
            )

    def add(self, chunk: Dict, vector: np.ndarray) -> None:
        self.client.upsert(
            collection_name=COLLECTION,
            points=[models.PointStruct(
                id=str(uuid.uuid4()),
                vector=np.asarray(vector, dtype=np.float32).tolist(),
                payload={
                    "doc_id": chunk["doc_id"],
                    "chunk_index": chunk["chunk_index"],
                    "section": chunk.get("section", ""),
                    "department": chunk.get("department", ""),
                    "superseded": bool(chunk.get("superseded_by")),
                    "superseded_by": chunk.get("superseded_by"),
                    "text": chunk["text"],
                },
            )],
        )

    def count(self) -> int:
        return self.client.count(collection_name=COLLECTION, exact=True).count

    def rows(self, department: Optional[str] = None) -> List[Dict]:
        flt = None
        if department is not None:
            flt = models.Filter(must=[models.FieldCondition(
                key="department", match=models.MatchValue(value=department))])
        points, _ = self.client.scroll(collection_name=COLLECTION, scroll_filter=flt,
                                       limit=10_000, with_vectors=True)
        return [{**p.payload, "embedding": np.asarray(p.vector, dtype=np.float32)} for p in points]

    def close(self) -> None:
        self.client.close()


# ----------------------------------------------------------------- indexing

def index_documents(store: VectorStore, documents: List[Dict]) -> int:
    """Index the handbook. `documents` is the complete, current set of policies.

    Called again whenever a new edition of the handbook is published.
    Returns the number of passages written.
    """
    store.client.delete_collection(COLLECTION)
    store.client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=DIM, distance=models.Distance.DOT
        )
    )
    chunks = chunk_documents(documents)
    for chunk in chunks:
        store.add(chunk, embed(chunk["text"]))
    return len(chunks)


def build_index(path: str = INDEX_PATH, handbook: str = CURRENT_HANDBOOK) -> VectorStore:
    store = VectorStore(path)
    index_documents(store, load_documents(handbook))
    return store


# ---------------------------------------------------------------- retrieval

def search(store: VectorStore, query: str, top_k: int = 3,
           department: Optional[str] = None) -> List[Dict]:
    query_vec = embed(query)
    if top_k <= 0 or not query_vec.any():
        return []
    flt = models.Filter(
        must_not=[models.FieldCondition(
            key="superseded",
            match=models.MatchValue(value=True))],
    )

    if department is not None:
        flt.must = [models.FieldCondition(
            key="department",
            match=models.MatchValue(value=department)
        )]
    hits = store.client.query_points(
        collection_name=COLLECTION,
        query=query_vec.tolist(),
        query_filter=flt,
        limit=top_k,
        with_payload=True,
    ).points
    results = [{**hit.payload, "score": float(hit.score)} for hit in hits if hit.score > 0]
    if department is not None:
        results = [item for item in results if item["department"] == department]
    return results


# ------------------------------------------------------------------ context

def format_citation(item: Dict) -> str:
    return "[{}:{}]".format(item.get("doc_id", ""), item.get("section", ""))


def _merge(items: List[Dict]) -> str:
    """Join passages of one document in reading order, keeping shared text once."""
    sentences: List[str] = []
    for item in sorted(items, key=lambda r: r.get("chunk_index", 0)):
        for sentence in split_sentences(item["text"]):
            if sentence not in sentences:
                sentences.append(sentence)
    return " ".join(sentences)


def build_context(results: List[Dict], max_chars: int = CONTEXT_BUDGET) -> str:
    """One cited block per source document, best match first, within max_chars.

    Passages are included whole or not at all: when a document's block does
    not fit, its weakest passages are dropped before the block is.
    """
    order: List[str] = []
    grouped: Dict[str, List[Dict]] = {}
    for item in results:
        if item["doc_id"] not in grouped:
            order.append(item["doc_id"])
            grouped[item["doc_id"]] = []
        if all(item.get("chunk_index") != seen.get("chunk_index") for seen in grouped[item["doc_id"]]):
            grouped[item["doc_id"]].append(item)

    blocks: List[str] = []
    used = 0
    for doc_id in order:
        items = list(grouped[doc_id])
        sep = 2 if blocks else 0
        block = ""
        while items:
            block = format_citation(items[0]) + " " + _merge(items)
            if used + sep + len(block) <= max_chars:
                break
            items.remove(min(items, key=lambda r: r.get("score", 0.0)))
        if not items:
            continue
        blocks.append(block)
        used += sep + len(block)
    return "\n\n".join(blocks)


# ------------------------------------------------------------------- answer

def answer_query(query: Optional[str], top_k: int = 3, department: Optional[str] = None,
                 store: Optional[VectorStore] = None, max_chars: int = CONTEXT_BUDGET) -> Dict:
    query_text = "" if query is None else str(query)
    if not query_text.strip() or top_k <= 0:
        return {"query": query_text, "results": [], "context": "", "found": False}
    own_store = store is None
    if own_store:
        store = VectorStore(INDEX_PATH)
        if store.count() == 0:
            index_documents(store, load_documents())
    try:
        results = search(store, query_text, top_k=top_k, department=department)
    finally:
        if own_store:
            store.close()
    return {
        "query": query_text,
        "results": results,
        "context": build_context(results, max_chars=max_chars),
        "found": bool(results),
    }


# ---------------------------------------------------------------------- cli

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clinic FAQ helper")
    sub = parser.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index", help="index a handbook edition into the local collection")
    idx.add_argument("handbook", nargs="?", default=CURRENT_HANDBOOK)
    ask = sub.add_parser("ask", help="answer a staff question")
    ask.add_argument("question")
    ask.add_argument("--department")
    ask.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    if args.command == "index":
        store = VectorStore(INDEX_PATH)
        try:
            written = index_documents(store, load_documents(args.handbook))
            print(f"indexed {written} passages from {os.path.basename(args.handbook)}; "
                  f"collection now holds {store.count()} points")
        finally:
            store.close()
        return 0

    result = answer_query(args.question, top_k=args.top_k, department=args.department)
    if not result["found"]:
        print("No relevant policy found.")
        return 0
    for item in result["results"]:
        print(f"{item['score']:.3f}  {item['doc_id']}#{item['chunk_index']}  ({item['department']})")
    print()
    print(result["context"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

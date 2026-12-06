"""rag.py -- chunking, Chroma index, retrieval and grounded policy answers."""
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32          # default only; part_d_task4.py calibrates and passes its own value
EMBEDDER_NAME = None
GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer using only the context below. "
                   "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."
_DEFAULT = {}


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters starting every size-overlap characters.

    A start position is used only while start + overlap < len(text).
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policies():
    """Return {file name: text} for the policy files, sorted by name."""
    return {n: open(os.path.join(POLICY_DIR, n)).read() for n in sorted(os.listdir(POLICY_DIR)) if n.endswith(".txt")}


def get_embedding_function():
    """Return the sentence-transformers MiniLM embedder, or Chroma's ONNX build of the same model."""
    global EMBEDDER_NAME
    try:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        EMBEDDER_NAME = "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
    except Exception:
        ef = embedding_functions.ONNXMiniLM_L6_V2()
        EMBEDDER_NAME = "ONNXMiniLM_L6_V2"
    return ef


class PolicyIndex:
    """An in-memory Chroma collection (cosine distance) of policy chunks."""

    def __init__(self, size=400, overlap=60, ef=None):
        """Chunk the policy files, embed them and store them with {source, chunk} metadata."""
        self.ef = ef or get_embedding_function()
        client = chromadb.Client()
        name = f"policies_{size}_{overlap}"
        try:
            client.delete_collection(name)
        except Exception:
            pass
        try:
            self.col = client.create_collection(name=name, embedding_function=self.ef,
                                                configuration={"hnsw": {"space": "cosine"}})
        except Exception:
            self.col = client.create_collection(name=name, embedding_function=self.ef,
                                                metadata={"hnsw:space": "cosine"})
        self.docs, self.meta, self.ids = [], [], []
        for src, text in load_policies().items():
            for i, ch in enumerate(chunk_text(text, size, overlap)):
                self.docs.append(ch); self.meta.append({"source": src, "chunk": i}); self.ids.append(f"{src}::{i}")
        self.col.add(ids=self.ids, documents=self.docs, metadatas=self.meta)

    def retrieve(self, query, k=3):
        """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text."""
        r = self.col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
        return [{"source": m["source"], "similarity": 1 - d, "text": doc}
                for doc, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def get_index():
    """Return the cached default 400/60 index, building it on first use."""
    if "idx" not in _DEFAULT:
        _DEFAULT["idx"] = PolicyIndex(400, 60)
    return _DEFAULT["idx"]


def retrieve(query, k=3, index=None):
    """Retrieve the top-k policy chunks for a query (default index: chunk size 400, overlap 60)."""
    return (index or get_index()).retrieve(query, k)


def format_context(hits):
    """Format chunks as '[file name]' on its own line followed by the text, separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, index=None, threshold=THRESHOLD):
    """Grounded answer: reject below the similarity threshold without calling the model, else answer from context."""
    hits = retrieve(question, 3, index)
    if hits[0]["similarity"] < threshold:
        return {"answer": FALLBACK, "sources": [], "top1_similarity": hits[0]["similarity"]}
    msgs = [{"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user", "content": f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"}]
    return {"answer": call_llm(msgs), "sources": sorted({h["source"] for h in hits}),
            "top1_similarity": hits[0]["similarity"]}


def ungrounded_answer(question):
    """Ask the model with no grounding instruction and no threshold."""
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}])

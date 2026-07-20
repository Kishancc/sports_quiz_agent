"""
ChromaDB operations: initializing the persistent client, populating the
collection with offline sports facts, and querying it by sport + semantic
similarity. This module is the *only* place that talks to ChromaDB.
"""

# --- Optional sqlite3 compatibility shim -----------------------------------
# Some Linux distros ship an sqlite3 version older than what ChromaDB needs.
# If that happens, `pip install pysqlite3-binary` and this shim swaps it in
# automatically before chromadb is imported anywhere.
try:
    import pysqlite3  # type: ignore
    import sys
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass
# -----------------------------------------------------------------------------

import json
import os
from typing import List

import chromadb
from chromadb.utils import embedding_functions

from src.config import CHROMA_DB_PATH, CHROMA_COLLECTION_NAME, SPORTS_FACTS_PATH

_client = None
_embedding_fn = None


def get_chroma_client():
    """Returns a singleton persistent ChromaDB client saving to disk."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return _client


def get_embedding_function():
    """Returns a singleton embedding function (downloads a small MiniLM
    model the first time it's used, then reuses it)."""
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = embedding_functions.DefaultEmbeddingFunction()
    return _embedding_fn


def get_collection():
    """Gets (or creates) the sports_history collection."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        embedding_function=get_embedding_function(),
    )


def setup_and_populate_db(json_file_path: str = SPORTS_FACTS_PATH, force_reload: bool = False):
    """
    Reads the offline JSON facts, creates the collection if needed, and
    populates it. Safe to call on every app startup: it only inserts data
    once (or again if the underlying fact count changed / force_reload=True).
    """
    collection = get_collection()

    if not os.path.exists(json_file_path):
        print(f"[database] Warning: fact file not found at {json_file_path}")
        return collection

    with open(json_file_path, "r", encoding="utf-8") as f:
        facts_list = json.load(f)

    if collection.count() == len(facts_list) and not force_reload:
        print(f"[database] Already populated with {collection.count()} facts.")
        return collection

    if force_reload and collection.count() > 0:
        # Wipe and rebuild so edits to sports_facts.json are picked up.
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)

    documents, metadata_list, ids = [], [], []
    for idx, item in enumerate(facts_list):
        documents.append(item["fact"])
        metadata_list.append({"sport": item["sport"]})
        ids.append(f"fact_{idx}")

    if documents:
        collection.add(documents=documents, metadatas=metadata_list, ids=ids)
        print(f"[database] Vectorized and stored {len(documents)} facts.")

    return collection


def query_historic_facts(sport: str, query_text: str, n_results: int = 3) -> List[str]:
    """
    Queries ChromaDB for the facts most semantically similar to query_text,
    filtered to only the selected sport via metadata.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    n_results = min(n_results, collection.count())
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results,
        where={"sport": sport},
    )
    return results.get("documents", [[]])[0]


def list_available_sports() -> List[str]:
    """Returns the distinct sports currently stored in the collection."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    metadatas = collection.get()["metadatas"]
    return sorted({m["sport"] for m in metadatas if "sport" in m})

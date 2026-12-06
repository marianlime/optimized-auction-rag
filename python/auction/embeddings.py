"""
Semantic retrieval: item embeddings and vector search.

Uses sentence-transformers with BGE-small-en-v1.5. The 384 dimensions are not
arbitrary - they match the item_vec and bundle_vec columns in the schema, so
vectors can be written straight to Postgres and searched with pgvector.

The model is loaded lazily and then cached. That matters because most of the
codebase never needs it, and importing torch is slow. Anything that only talks
to the database stays cheap.

render_item is the single place an item is turned into text for embedding. It
deliberately excludes the SKU. A stock code carries no meaning for an embedding
model, so putting it in only adds noise to the vector.
"""

import numpy as np

from auction import config

_MODEL = None
_MODEL_NAME = config.EMBEDDING_MODEL


def get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def render_item(item) -> str:
    """
    One canonical line per item. The same string is embedded and (later)
    shown in prompts, keeping retrieval and reasoning consistent.
    """
    name = item.get("name") or ""
    description = item.get("description") or ""
    reserve = item.get("reserve_cents") or 0
    return f"{name} | {description} | reserve £{reserve / 100:.2f}"


def embed_texts(texts, normalize=True):
    """Encode a list of strings to a (n, 384) float32 array."""
    model = get_model()
    vecs = model.encode(
        list(texts),
        normalize_embeddings=normalize,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype=np.float32)


def embed_item(item):
    return embed_texts([render_item(item)])[0]


def embed_profile(bidder, normalize=True):
    """Query vector for a bidder: its natural-language profile only.

    Deliberately uses the profile text a proxy is allowed to see — never
    the hidden interests list or valuation.
    """
    return embed_texts([bidder["profile"]], normalize=normalize)[0]


def make_inmemory_semantic_ranker(items):
    """
    Build a full-ranking semantic retriever over `items` for the benchmark.
    Item texts are embedded once; each call ranks all items by cosine
    similarity to the bidder's profile vector (both L2-normalized, so the
    dot product is cosine). Returns a rank_fn(items, bidder) -> ranked list.
    """
    item_vecs = embed_texts([render_item(item) for item in items])  # (N, 384)

    def rank_fn(_items, bidder):
        query = embed_profile(bidder)
        sims = item_vecs @ query
        order = np.argsort(-sims)
        return [items[i] for i in order]

    return rank_fn


def backfill_item_vectors(conn, auction_id: int, batch_size: int = 128) -> int:
    """
    Embed every active item of an auction and write item_vec. Idempotent;
    re-run after catalogue changes. Returns the number of items embedded.
    """
    from auction.retrieval import list_items

    items = list_items(conn, auction_id)
    if not items:
        return 0

    texts = [render_item(item) for item in items]
    vectors = embed_texts(texts)

    with conn.cursor() as cur:
        for item, vec in zip(items, vectors):
            cur.execute(
                "UPDATE auction_items SET item_vec = %s WHERE item_id = %s",
                (vec, item["item_id"]),
            )
    conn.commit()
    return len(items)

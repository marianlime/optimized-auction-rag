from auction.bitmask import mask_from_bitstring


def list_items(conn, auction_id: int):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT item_id, bit_index, sku, name, description, reserve_cents,
                   category, spec
            FROM auction_items
            WHERE auction_id = %s
              AND active = true
            ORDER BY bit_index
            """,
            (auction_id,),
        )
        rows = cur.fetchall()

    return [
        {
            "item_id": row[0],
            "bit_index": row[1],
            "sku": row[2],
            "name": row[3],
            "description": row[4],
            "reserve_cents": row[5],
            "category": row[6],
            "spec": row[7],
        }
        for row in rows
    ]


def keyword_retrieve_items(conn, auction_id: int, query: str, limit: int = 8):
    """
    Early retrieval baseline before real embeddings.
    This is useful for showing progress before the full RAG layer.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT item_id, bit_index, sku, name, description, reserve_cents
            FROM auction_items
            WHERE auction_id = %s
              AND active = true
              AND (
                name ILIKE %s
                OR description ILIKE %s
                OR sku ILIKE %s
              )
            ORDER BY bit_index
            LIMIT %s
            """,
            (auction_id, f"%{query}%", f"%{query}%", f"%{query}%", limit),
        )
        rows = cur.fetchall()

    return [
        {
            "item_id": row[0],
            "bit_index": row[1],
            "sku": row[2],
            "name": row[3],
            "description": row[4],
            "reserve_cents": row[5],
        }
        for row in rows
    ]


def load_bids(conn, auction_id: int):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT bid_id, bidder_id, price_cents, item_mask, xor_group
            FROM auction_bids
            WHERE auction_id = %s
              AND active = true
              AND status = 'accepted'
            ORDER BY price_cents DESC
            """,
            (auction_id,),
        )
        rows = cur.fetchall()

    return [
        {
            "bid_id": row[0],
            "bidder_id": row[1],
            "price_cents": row[2],
            "item_mask": mask_from_bitstring(str(row[3])),
            # A row written before 008 ran has no group. Fall back to the
            # bidder, which is the exclusivity key the solver used anyway, so
            # an un-migrated book still produces the same allocation.
            "xor_group": row[1] if row[4] is None else row[4],
        }
        for row in rows
    ]
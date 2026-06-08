from auction.bitmask import build_mask

def get_bit_indexes(conn, auction_id: int, item_ids: list[int]) -> list[int]:
  with conn.cursor() as cur:
    cur.execute(
      """
      SELECT item_id, bit_index
      FROM auction_items
      WHERE auction_id = %s
        AND item_id = ANY(%s)
        AND active = true
      """,
      (auction_id, item_ids)
    )
    rows = cur.fetchall()
  if len(rows) != len(item_ids):
    found = {row[0] for row in rows}
    missing = [item_id for item_id in item_ids if item_id not in found]
    raise ValueError(f"Missing item_ids for auction {auction_id}: {missing}")

  return [row[1] for row in rows]

def build_bid_mask_from_item_ids(conn, auction_id: int, item_ids: list[int]) -> str:
  bit_indexes = get_bit_indexes(conn, auction_id, item_ids)
  return build_mask(bit_indexes)

def insert_bid(conn, auction_id: int, bidder_id: int, price_cents: int, item_ids: list[int]) -> int:
  item_mask = build_bid_mask_from_item_ids(conn, auction_id, item_ids)
  with conn.cursor() as cur:
    cur.execute(
      """
      INSERT INTO auction_bids(
        auction_id,
        bidder_id, 
        price_cents, 
        item_mask
      )
      VALUES (%s, %s, %s, %s::bit(256))
      RETURNING bid_id
      """,
      (auction_id, bidder_id, price_cents, item_mask),
    )
    return cur.fetchone()[0]
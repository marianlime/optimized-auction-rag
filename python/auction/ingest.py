"""
Getting bids into the book.

Two ways in, and the difference matters:

  insert_bid -> low level. Writes a bid with no checks at all
  submit_bid -> the gate. Validates first, and records the outcome either way

Everything an agent produces should go through submit_bid. Rejected bids are
still written to the database, marked rejected and tagged with their reason
codes, because how often an agent fails and why is part of the result rather
than an error to discard.
"""

from auction.bitmask import build_mask, mask_to_bitstring
from auction.retrieval import list_items
from auction.validation import validate_bid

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

def build_bid_mask_from_item_ids(conn, auction_id: int, item_ids: list[int]) -> int:
  bit_indexes = get_bit_indexes(conn, auction_id, item_ids)
  return build_mask(bit_indexes)

def committed_exposure_breakdown(conn, auction_id: int, bidder_id: int) -> dict:
  """
  What this bidder could still be made to pay, and what a naive count thinks.

  exposure_cents is the real figure: the highest-priced accepted bid in each
  xor_group, summed across groups. At most one bid per group can win, so a
  bidder offering five alternatives at £1,000 is liable for £1,000, not
  £5,000.

  cumulative_cents is the old rule, which summed every accepted bid. It is
  kept because the difference is worth reporting rather than quietly fixing:
  it shows how much the gate was over-counting, and lets a run demonstrate
  that no published result moved.

  Important: the per-group figure is the one the budget check uses. Summing
  mutually exclusive alternatives charged a bidder for bundles it could never
  win at once, which produced BUDGET_EXCEEDED rejections that look like agent
  failures in the rejection-rate metric but are an accounting artifact.

  Returns {"exposure_cents", "cumulative_cents", "overcount_cents"}.
  """
  with conn.cursor() as cur:
    cur.execute(
      """
      SELECT
        COALESCE(SUM(group_max), 0),
        COALESCE(SUM(group_total), 0)
      FROM (
        SELECT
          MAX(price_cents) AS group_max,
          SUM(price_cents) AS group_total
        FROM auction_bids
        WHERE auction_id = %s
          AND bidder_id = %s
          AND active = true
          AND status = 'accepted'
        GROUP BY COALESCE(xor_group, bidder_id)
      ) g
      """,
      (auction_id, bidder_id),
    )
    exposure, cumulative = cur.fetchone()

  return {
    "exposure_cents": exposure,
    "cumulative_cents": cumulative,
    "overcount_cents": cumulative - exposure,
  }

def committed_exposure_cents(conn, auction_id: int, bidder_id: int) -> int:
  """
  What this bidder has already committed on accepted bids, counted per
  xor_group. See committed_exposure_breakdown for why, and for the old figure.
  """
  return committed_exposure_breakdown(conn, auction_id, bidder_id)["exposure_cents"]

def resolve_xor_group(bidder_id: int, xor_group=None) -> int:
  """
  Which alternative-set a bid belongs to.

  Bids sharing an xor_group are mutually exclusive, so at most one of them can
  win. Bids in different groups can win together.

    group given -> use it
    no group    -> the bidder is their own group

  Important: that fallback is the old one-bundle-per-bidder rule expressed in
  the new key. A caller that knows nothing about XOR groups therefore keeps
  precisely the behaviour it had before the column existed. This is not a
  default for convenience. It is what makes the column a no-op until something
  deliberately uses it.
  """
  return bidder_id if xor_group is None else xor_group

def insert_raw_bid(conn, auction_id: int, bidder_id: int, price_cents: int,
                   item_mask: int, status: str, reject_reasons=None,
                   xor_group=None) -> int:
  with conn.cursor() as cur:
    cur.execute(
      """
      INSERT INTO auction_bids(
        auction_id,
        bidder_id,
        price_cents,
        item_mask,
        status,
        reject_reasons,
        xor_group
      )
      VALUES (%s, %s, %s, %s::bit(256), %s, %s, %s)
      RETURNING bid_id
      """,
      (auction_id, bidder_id, price_cents, mask_to_bitstring(item_mask),
       status, reject_reasons, resolve_xor_group(bidder_id, xor_group)),
    )
    return cur.fetchone()[0]

def insert_bid(conn, auction_id: int, bidder_id: int, price_cents: int, item_ids: list[int]) -> int:
  """Low-level insert without validation. Prefer submit_bid."""
  item_mask = build_bid_mask_from_item_ids(conn, auction_id, item_ids)
  return insert_raw_bid(conn, auction_id, bidder_id, price_cents, item_mask, "accepted")

def submit_bid(conn, auction_id: int, bidder: dict, item_ids: list[int],
               price_cents: int, shown_item_ids=None, max_bundle_size=None,
               enforce_reserve=True, xor_group=None) -> dict:
  """
  The validation gate. Every proxy action enters the book through here.

  Valid bids are stored as accepted. Invalid ones are stored too, marked
  rejected and tagged with their reason codes, because rejection rates are
  measurements. Only accepted bids reach the solver, so a bad bid can never
  affect an allocation.

  shown_item_ids:
    list -> the retrieval window this bidder saw. Anything outside it is a
            hallucination. Always pass this for an LLM proxy
    None -> skip the provenance check, for the full-catalogue reference case

  xor_group:
    value -> this bid is one alternative in that set. At most one bid in the
             set can win, so this is how a proxy offers "either A or B"
    None  -> the bidder is their own group, which is the old
             one-bundle-per-bidder behaviour. Pass nothing and nothing changes
  """
  catalogue = list_items(conn, auction_id)
  exposure = committed_exposure_breakdown(conn, auction_id, bidder["bidder_id"])
  committed = exposure["exposure_cents"]

  result = validate_bid(
    item_ids=item_ids,
    price_cents=price_cents,
    bidder=bidder,
    catalogue_items=catalogue,
    shown_item_ids=shown_item_ids,
    committed_cents=committed,
    max_bundle_size=max_bundle_size,
    enforce_reserve=enforce_reserve,
  )

  # Rejected bids may reference unknown items; mask what actually exists.
  known_ids = {item["item_id"] for item in catalogue}
  maskable_ids = [i for i in set(item_ids) if i in known_ids]
  item_mask = build_bid_mask_from_item_ids(conn, auction_id, maskable_ids) if maskable_ids else 0

  status = "accepted" if result["valid"] else "rejected"
  reasons = [v["code"] for v in result["violations"]] or None

  # Resolved here rather than left to insert_raw_bid, so the value we return
  # is the group the row actually carries.
  group = resolve_xor_group(bidder["bidder_id"], xor_group)

  bid_id = insert_raw_bid(
    conn, auction_id, bidder["bidder_id"], price_cents, item_mask, status, reasons,
    xor_group=group
  )

  return {
    "bid_id": bid_id,
    "status": status,
    "xor_group": group,
    "violations": result["violations"],
    # Exposure as it stood before this bid, both ways of counting it.
    "exposure": exposure,
  }

def rejection_stats(conn, auction_id: int) -> dict:
  """
  Rejection counts broken down by reason code.

  The breakdown is the useful part, not the total. A run where agents mostly
  hit the budget ceiling and a run where they mostly invent items are failing
  in completely different ways, and only the reason codes tell them apart.
  """
  with conn.cursor() as cur:
    cur.execute(
      """
      SELECT reason, COUNT(*)
      FROM auction_bids, unnest(reject_reasons) AS reason
      WHERE auction_id = %s
        AND status = 'rejected'
      GROUP BY reason
      ORDER BY COUNT(*) DESC
      """,
      (auction_id,),
    )
    by_reason = dict(cur.fetchall())

    cur.execute(
      """
      SELECT status, COUNT(*)
      FROM auction_bids
      WHERE auction_id = %s
      GROUP BY status
      """,
      (auction_id,),
    )
    by_status = dict(cur.fetchall())

  total = sum(by_status.values())

  return {
    "total_bids": total,
    "accepted": by_status.get("accepted", 0),
    "rejected": by_status.get("rejected", 0),
    "rejection_rate": by_status.get("rejected", 0) / total if total else 0.0,
    "by_reason": by_reason,
  }

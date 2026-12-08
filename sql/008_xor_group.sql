-- XOR groups: somewhere for a bid to say which alternative-set it belongs to.
--
-- Until now exclusivity was keyed on bidder_id, so a bidder could win at most
-- one bundle. That conflated two separate things: who is bidding, and which
-- bundles are mutually exclusive alternatives. A bidder who genuinely wants
-- two disjoint bundles (OR-of-XOR) had no way to say so, because the book had
-- nowhere to write it down.
--
-- xor_group separates them:
--
--   bids sharing an xor_group -> at most one of them can win  (XOR)
--   bids in different groups  -> they can win together        (OR)
--
-- Important: this migration changes no behaviour. The backfill sets
-- xor_group = bidder_id on every existing bid, which is the old
-- one-bundle-per-bidder rule written in the new key. Every allocation,
-- payment, figure and test stays exactly as it was.
--
-- Nullable on purpose. A writer that knows nothing about groups still
-- produces a usable row, and the reader falls back to bidder_id. The column
-- is an addition to the bidding language, not a new requirement on callers.

ALTER TABLE auction_bids
  ADD COLUMN IF NOT EXISTS xor_group bigint;

-- Pre-existing rows, and anything written before the writer was updated.
UPDATE auction_bids
   SET xor_group = bidder_id
 WHERE xor_group IS NULL;

-- The solver's exclusivity key, so grouping accepted bids stays cheap once
-- the WDP stops scanning on bidder_id.
CREATE INDEX IF NOT EXISTS idx_auction_bids_xor_group
  ON auction_bids (auction_id, xor_group)
  WHERE active AND status = 'accepted';

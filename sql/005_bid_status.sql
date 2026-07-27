-- Bid validation gate: rejected bids are recorded, not discarded.
-- Rejection reasons are experiment metrics (e.g. hallucinated-item rate
-- is a focus-decay signal for LLM proxies).

ALTER TABLE auction_bids
  ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'accepted',
  ADD COLUMN IF NOT EXISTS reject_reasons text[];

ALTER TABLE auction_bids
  DROP CONSTRAINT IF EXISTS auction_bids_status_check;

ALTER TABLE auction_bids
  ADD CONSTRAINT auction_bids_status_check
  CHECK (status IN ('accepted', 'rejected'));

-- Accepted bids must have a positive price, but rejected bids are kept
-- as records even when the price itself was the violation.
ALTER TABLE auction_bids
  DROP CONSTRAINT IF EXISTS auction_bids_price_cents_check;

ALTER TABLE auction_bids
  ADD CONSTRAINT auction_bids_price_cents_check
  CHECK (status = 'rejected' OR price_cents > 0);

CREATE INDEX IF NOT EXISTS idx_auction_bids_accepted
  ON auction_bids (auction_id)
  WHERE active AND status = 'accepted';

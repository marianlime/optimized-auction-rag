CREATE TABLE IF NOT EXISTS auctions (
  auction_id      bigserial PRIMARY KEY,
  title           text NOT NULL,
  status          text NOT NULL DEFAULT 'draft',
  created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS auction_items (
  item_id         bigserial PRIMARY KEY,
  auction_id      bigint NOT NULL REFERENCES auctions(auction_id) ON DELETE CASCADE,
  bit_index       smallint NOT NULL CHECK (bit_index >= 0 AND bit_index < 256),
  sku             text,
  name            text NOT NULL,
  description     text,
  reserve_cents   bigint,
  active          boolean NOT NULL DEFAULT true,
  created_at      timestamptz NOT NULL DEFAULT now(),

  UNIQUE (auction_id, bit_index),
  UNIQUE (auction_id, sku)
);

CREATE TABLE IF NOT EXISTS auction_bids (
  auction_id      bigint NOT NULL REFERENCES auctions(auction_id) ON DELETE CASCADE,
  bid_id          bigserial PRIMARY KEY,
  bidder_id       bigint NOT NULL,
  price_cents     bigint NOT NULL CHECK (price_cents > 0),
  item_mask       bit(256) NOT NULL,
  bundle_vec      vector(384),
  active          boolean NOT NULL DEFAULT true,
  created_at      timestamptz NOT NULL DEFAULT now()
);

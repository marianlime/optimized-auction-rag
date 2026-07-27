-- Semantic retrieval: per-item embedding on the catalogue.
-- Mirrors the existing bundle_vec(384) on auction_bids. 384 dims matches
-- sentence-transformers BGE-small / MiniLM output.

ALTER TABLE auction_items
  ADD COLUMN IF NOT EXISTS item_vec vector(384);

-- HNSW index for cosine ANN. Built now; populated by the embedding backfill.
CREATE INDEX IF NOT EXISTS idx_auction_items_vec
  ON auction_items
  USING hnsw (item_vec vector_cosine_ops);

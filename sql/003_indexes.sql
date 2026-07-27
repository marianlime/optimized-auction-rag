CREATE INDEX IF NOT EXISTS auction_items_auction_bit_idx
    ON auction_items (auction_id, bit_index);

CREATE INDEX IF NOT EXISTS auction_items_auction_active_idx
    ON auction_items (auction_id, active);

CREATE INDEX IF NOT EXISTS auction_bids_lookup_idx
    ON auction_bids (auction_id, active, bidder_id);

CREATE INDEX IF NOT EXISTS auction_bids_mask_hnsw
    ON auction_bids
    USING hnsw (item_mask bit_hamming_ops);

CREATE INDEX IF NOT EXISTS auction_bids_vec_hnsw
    ON auction_bids
    USING hnsw (bundle_vec vector_cosine_ops);
-- Option A: decouple ground-truth relevance from the retrievable listing.
--
-- category / spec are HIDDEN ground-truth fields that drive the valuation
-- (via matching.item_text). name / description remain the natural-language
-- listing a retriever sees. Paraphrasing the listing away from the keyword
-- vocabulary is what lets semantic retrieval beat lexical retrieval on merit.
--
-- Nullable, so pre-existing items (the 28-item demo auction) keep behaving
-- exactly as before: item_text() falls back to name/description when spec
-- is NULL.

ALTER TABLE auction_items
  ADD COLUMN IF NOT EXISTS category text,
  ADD COLUMN IF NOT EXISTS spec text;

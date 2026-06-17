from itertools import combinations
from auction.valuation import value_bundle
from auction.matching import score_item_for_bidder

def retrieve_items_by_profile(items, bidder, limit=8):
  """
  Simple RAG style retriever
  
  Not final embedding retriever yet.
  """
  
  scored = []
  
  for item in items:
    score = score_item_for_bidder(item, bidder)
    scored.append((score, item))
    
    scored.sort(
        key=lambda pair: (pair[0], pair[1]["reserve_cents"] or 0),
        reverse=True,
    )
  
  return [item for score, item in scored if score > 0][:limit]



def generate_candidate_bundles(items, max_bundle_size=3):
  bundles = []
  
  for size in range(1, max_bundle_size + 1):
    for bundle in combinations(items, size):
      bundles.append(list(bundle))
      
  return bundles


def proxy_best_bid(bidder, candidate_items, max_bundle_size=3):
  """
  Proxy turns retrieved items into a structured TARGET_BUNDLE action.
  """
  best_bundle = None
  best_value = 0
  
  for bundle in generate_candidate_bundles(candidate_items, max_bundle_size):
    value = value_bundle(bidder, bundle)
    
    if value > best_value:
      best_value = value
      best_bundle = bundle
    
  if not best_bundle:
      return {
        "action": "CHECK",
        "bidder_id": bidder["bidder_id"],
        "question": "No sufficiently relevant bundle was found.",
      }
  return {
    "action": "TARGET_BUNDLE",
    "bidder_id": bidder["bidder_id"],
    "item_ids": [item["item_id"] for item in best_bundle],
    "item_names": [item["name"] for item in best_bundle],
    "valuation_cents": best_value,
  }

def full_catalogue_proxy_bid(bidder, all_items, max_bundle_size=3):
  return proxy_best_bid(bidder, all_items, max_bundle_size)

def rag_proxy_bid(bidder, all_items, top_k=8, max_bundle_size=3):
  retrieved = retrieve_items_by_profile(all_items, bidder, limit=top_k)
  action = proxy_best_bid(bidder, retrieved, max_bundle_size)
  
  
  action["retrieved_count"] = len(retrieved)
  action["retrieved_item_ids"] = [item["item_id"] for item in retrieved]
  action["retrieved_item_names"] = [item["name"] for item in retrieved]
  
  return action

from itertools import combinations
from auction.valuation import value_bundle
from auction.matching import relevance_lexical

def retrieve_items_by_profile(items, bidder, limit=8):
  """
  Simple RAG style retriever
  
  Not final embedding retriever yet.
  """
  
  scored = []
  
  for item in items:
    score = relevance_lexical(item, bidder)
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

def proxy_disjoint_bundles(bidder, candidate_items, max_bundle_size=3, max_groups=2):
  """
  Proxy asks for several independent bundles instead of just its best one.

  proxy_best_bid returns the single highest-valued bundle. This returns up to
  max_groups bundles that share no items, taken greedily best-first. Each one
  becomes its own xor_group, so the bidder is saying "I want this bundle AND
  that one", not "either this or that".

  The disjointness test is what makes the groups meaningful. Two bundles are
  only worth asking for separately if neither needs the other's items.
  Anything overlapping is an alternative rather than an addition, and belongs
  in one group.

  Returns a list of actions, so max_groups=1 gives the same single bundle
  proxy_best_bid would have chosen.
  """
  valued = []

  for bundle in generate_candidate_bundles(candidate_items, max_bundle_size):
    value = value_bundle(bidder, bundle)

    if value > 0:
      valued.append((value, bundle))

  # Key on the value alone. The bundles are lists of dicts and are not
  # orderable, so a tuple comparison would break on ties.
  valued.sort(key=lambda pair: pair[0], reverse=True)

  chosen = []
  used_item_ids = set()

  for value, bundle in valued:
    item_ids = {item["item_id"] for item in bundle}

    if item_ids & used_item_ids:
      continue

    chosen.append((value, bundle))
    used_item_ids |= item_ids

    if len(chosen) >= max_groups:
      break

  if not chosen:
    return [{
      "action": "CHECK",
      "bidder_id": bidder["bidder_id"],
      "question": "No sufficiently relevant bundle was found.",
    }]

  return [{
    "action": "TARGET_BUNDLE",
    "bidder_id": bidder["bidder_id"],
    "group_index": group_index,
    "item_ids": [item["item_id"] for item in bundle],
    "item_names": [item["name"] for item in bundle],
    "valuation_cents": value,
  } for group_index, (value, bundle) in enumerate(chosen)]


def rag_proxy_disjoint_bundles(bidder, all_items, top_k=8, max_bundle_size=3,
                               max_groups=2):
  """proxy_disjoint_bundles over the retrieved window rather than everything."""
  retrieved = retrieve_items_by_profile(all_items, bidder, limit=top_k)
  actions = proxy_disjoint_bundles(bidder, retrieved, max_bundle_size, max_groups)

  for action in actions:
    action["retrieved_count"] = len(retrieved)
    action["retrieved_item_ids"] = [item["item_id"] for item in retrieved]
    action["retrieved_item_names"] = [item["name"] for item in retrieved]

  return actions


def full_catalogue_proxy_bid(bidder, all_items, max_bundle_size=3):
  return proxy_best_bid(bidder, all_items, max_bundle_size)

def rag_proxy_bid(bidder, all_items, top_k=8, max_bundle_size=3):
  retrieved = retrieve_items_by_profile(all_items, bidder, limit=top_k)
  action = proxy_best_bid(bidder, retrieved, max_bundle_size)
  
  
  action["retrieved_count"] = len(retrieved)
  action["retrieved_item_ids"] = [item["item_id"] for item in retrieved]
  action["retrieved_item_names"] = [item["name"] for item in retrieved]
  
  return action

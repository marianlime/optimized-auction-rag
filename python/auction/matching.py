"""
Relevance matching.

This file draws the line between what is true and what is visible, and most of
the experiment's validity rests on it staying drawn.

  item_text            -> hidden. Feeds the valuation
  item_display_text    -> the listing a retriever or an agent can see
  score_item_for_bidder-> ground-truth relevance, built from `interests`
  relevance_lexical    -> what a lexical retriever can work out on its own,
                          built from `profile`

The rule is simple: anything scoring a retriever reads only visible text, and
anything defining truth reads only hidden text. Crossing that line was a real
bug at one point - the lexical retriever was scoring items against the hidden
interests list, which is the answer key, so it was not being tested at all.

Trade vocabulary is matched through KEYWORD_ALIASES rather than exact words,
because a listing says "PowerEdge" where a buyer says "server".
"""

import re

from auction.config import LEXICAL_MIN_TERM_LENGTH

KEYWORD_ALIASES = {
    "server": ["server", "poweredge", "proliant", "supermicro", "ucs"],
    "servers": ["server", "poweredge", "proliant", "supermicro", "ucs"],
    "ram": ["ram", "memory", "ddr4", "ecc", "dimm"],
    "memory": ["ram", "memory", "ddr4", "ecc", "dimm"],
    "cpu": ["cpu", "xeon", "processor"],
    "cpus": ["cpu", "xeon", "processor"],
    "nic": ["nic", "network card", "gbe", "sfp", "ethernet"],
    "nics": ["nic", "network card", "gbe", "sfp", "ethernet"],
    "network": ["switch", "router", "nic", "ethernet", "gbe", "sfp"],
    "switch": ["switch", "cisco", "juniper"],
    "switches": ["switch", "cisco", "juniper"],
    "router": ["router"],
    "rack": ["rack", "42u", "24u", "rail"],
    "ups": ["ups"],
    "pdu": ["pdu", "power distribution"],
    "storage": ["storage", "nas", "netapp", "disk", "drive", "ssd", "shelf"],
    "nas": ["nas", "synology", "rackstation"],
    "disk": ["disk", "drive", "sas", "sata"],
    "drive": ["disk", "drive", "sas", "sata"],
    "ssd": ["ssd"],
    "psu": ["psu", "power supply", "redundant"],
    "psus": ["psu", "power supply", "redundant"],
    "fan": ["fan"],
    "fans": ["fan"],
    "motherboard": ["motherboard", "board"],
    "raid": ["raid", "controller"],
}


def item_text(item) -> str:
    """
    The text the valuation is computed from. Hidden.

    Uses `spec` when the item has one, since that holds the canonical category
    keywords. Falls back to the listing fields when it does not, which is how
    the original 28-item auction still behaves the way it always did.

    Important:
    no retriever may call this. A retriever gets item_display_text and nothing
    else. If retrieval could read this, it would be reading the answer key.
    """
    spec = item.get("spec")
    if spec:
        return f"{item.get('sku', '')} {spec}".lower()
    return f"{item.get('sku', '')} {item.get('name', '')} {item.get('description', '')}".lower()


def item_display_text(item) -> str:
    """The listing, and only the listing. This is all a retriever ever sees."""
    return f"{item.get('name', '')} {item.get('description', '')}".lower()


def aliases_for_interest(interest: str):
    key = interest.lower().replace("'", "").strip()
    return KEYWORD_ALIASES.get(key, [key])


def _score_against(text: str, bidder) -> int:
    score = 0
    for interest in bidder["interests"]:
        for alias in aliases_for_interest(interest):
            if alias in text:
                score += 1
    return score


def score_item_for_bidder(item, bidder) -> int:
    """
    Ground-truth relevance of an item to a bidder. Hidden.

    Counts how many of the bidder's interests the item hits, so the result is
    graded rather than yes/no. That grading feeds straight into value_bundle:
    an item matching three interests is worth more than one matching a single
    interest.
    """
    return _score_against(item_text(item), bidder)


# Function words carry no retrieval signal. Dropping them stops every item
# matching on "the" and "that", which would flatten the lexical baseline into
# noise and make it look worse than it is.
_STOPWORDS = {
    "that", "this", "with", "from", "they", "them", "then", "than", "when",
    "what", "which", "into", "onto", "over", "under", "same", "some", "more",
    "most", "much", "many", "also", "just", "only", "very", "well", "make",
    "makes", "made", "want", "wants", "need", "needs", "have", "have", "does",
    "doing", "been", "being", "there", "their", "these", "those", "about",
    "would", "could", "should", "will", "shall", "each", "every", "already",
    "because", "before", "after", "while", "still", "little", "worth", "sell",
    "sells", "sold", "selling", "buys", "buyer", "buyers", "buying", "resell",
    "trade", "business", "customers", "small", "large", "single", "mixed",
    "generally", "usually", "almost", "always", "seldom", "rarely", "clear",
    "actually", "really", "myself", "cannot", "thing", "things", "something",
    "anything", "whatever", "whoever", "individual", "separate", "separately",
}


def profile_terms(bidder) -> list[str]:
    """
    The query terms a lexical retriever can pull out of the visible profile.

    A real search system gets a customer's description of what they want, not a
    tidy list of categories. That is what this reproduces. The bidder's
    `interests` list is hidden ground truth and must never be read here.
    """
    words = re.findall(r"[a-z0-9]+", bidder["profile"].lower())
    return sorted({w for w in words if len(w) >= LEXICAL_MIN_TERM_LENGTH and w not in _STOPWORDS})


def relevance_lexical(item, bidder) -> int:
    """
    How many profile terms appear in this item's listing.

    This is the lexical retrieval baseline. Visible text on both sides, no
    access to interests or to spec.
    """
    text = item_display_text(item)
    return sum(1 for term in profile_terms(bidder) if term in text)
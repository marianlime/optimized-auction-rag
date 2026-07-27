"""
Hidden valuation model.

This is the ground truth of the experiment. No agent ever sees it. A bidder's
value for a bundle has two parts:

  1. a per-item part, driven by how relevant the item is to that bidder
  2. a synergy bonus, when the bundle contains a complementary combination

The synergy part is the reason a combinatorial auction is the right testbed
here. If value were additive, picking good items one at a time would be enough
and there would be no bundle reasoning to measure.
"""

from auction.matching import item_text, score_item_for_bidder


def _has(text, *words) -> bool:
    return any(word in text for word in words)


# Synergy rules, keyed by bidder archetype.
#
# Each archetype maps to a list of rule groups:
#   - inside a group, the first matching rule wins (mutually exclusive tiers)
#   - separate groups stack, so more than one bonus can fire
#
# The refurbisher has one group of two tiers. The network and infra buyers have
# two groups each, because their two bonuses are independent.
#
# Bonuses are stored as fractions, and the multiplier applied is:
#     1 + bonus * synergy_scale
#
# synergy_scale is what makes the numbers defensible. These magnitudes are
# stipulated, which is normal for synthetic combinatorial-auction valuations -
# there is no true value of 1.30 to go and measure. Instead the scale is swept:
#   scale = 1.0  -> the stated magnitudes
#   scale = 0.0  -> purely additive, no complementarity (control condition)
# If a conclusion survives the sweep, it does not rest on the chosen numbers.
# See scripts/run_robustness.py.
SYNERGY_RULES = {
    "refurbisher": [
        [
            # complete resaleable unit: host + memory + connectivity
            (lambda t: _has(t, "server") and _has(t, "ram", "ddr4") and _has(t, "nic", "gbe"), 0.30),
            # partial build: host + memory
            (lambda t: _has(t, "server") and _has(t, "ram", "ddr4"), 0.18),
        ],
    ],
    "network": [
        [(lambda t: _has(t, "switch") and _has(t, "nic", "gbe", "sfp"), 0.25)],
        [(lambda t: _has(t, "pdu") and _has(t, "switch", "router"), 0.10)],
    ],
    "infra": [
        [(lambda t: _has(t, "rack") and _has(t, "ups") and _has(t, "pdu"), 0.35)],
        [(lambda t: _has(t, "rack") and _has(t, "server"), 0.15)],
    ],
    "storage": [
        [(
            lambda t: _has(t, "shelf", "nas", "netapp", "synology")
            and _has(t, "drive", "disk", "ssd", "sas", "sata"),
            0.35,
        )],
    ],
    "recycler": [
        [(
            lambda t: sum(1 for k in ("psu", "fan", "motherboard", "raid") if k in t) >= 3,
            0.25,
        )],
    ],
}

# Older bidders were matched on their display name. Keeping that as a fallback
# means generated bidders can carry an explicit archetype without breaking the
# five hand-written ones.
_NAME_TO_ARCHETYPE = (
    ("server refurbisher", "refurbisher"),
    ("network reseller", "network"),
    ("infra", "infra"),
    ("infrastructure", "infra"),
    ("storage", "storage"),
    ("part", "recycler"),
    ("recycler", "recycler"),
)


def archetype_of(bidder) -> str | None:
    if bidder.get("archetype"):
        return bidder["archetype"]
    name = bidder["name"].lower()
    for needle, archetype in _NAME_TO_ARCHETYPE:
        if needle in name:
            return archetype
    return None


def value_bundle(bidder, bundle, synergy_scale: float = 1.0):
    """
    What this bundle is worth to this bidder, in cents.

    Important:
    bidders do not value every expensive item equally. An item is worth close to
    its reserve only if it matches the bidder's profile. Anything else is scrap.
    That is what stops a proxy from winning by simply grabbing the most
    expensive items in the catalogue.

    synergy_scale:
      1.0 -> the stated synergy magnitudes (default)
      0.0 -> no complementarity at all, purely additive

    The result is capped at the bidder's budget, so a bidder can never be
    allocated a bundle it could not pay for.
    """
    value = 0

    for item in bundle:
        reserve = item["reserve_cents"] or 0
        relevance = score_item_for_bidder(item, bidder)

        if relevance > 0:
            # More relevant items are worth more than their reserve, and the
            # premium grows with how many of the bidder's interests they hit.
            value += int(reserve * (1.05 + 0.10 * relevance))
        else:
            # Irrelevant goods still have scrap value, but only just.
            value += int(reserve * 0.05)

    # Synergies are checked against the whole bundle at once, not item by item.
    text = " ".join(item_text(item) for item in bundle)

    for group in SYNERGY_RULES.get(archetype_of(bidder), []):
        for predicate, bonus in group:
            if predicate(text):
                value = int(value * (1.0 + bonus * synergy_scale))
                break

    return min(value, bidder["budget_cents"])

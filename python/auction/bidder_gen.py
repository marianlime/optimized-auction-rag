"""
Procedural bidder generation, for varying market thickness.

The five hand-written bidders in auction/bidders.py have carefully worded
profiles and are what the LLM experiments use. They are also only five, which
is too few to say anything about how results change with the number of bidders.

This samples larger populations from the same five archetypes. It works because
the deterministic analyses - oracle welfare, bid expressiveness, format loss -
read only interests, archetype and budget_cents. They never read profile. So no
LLM calls and no hand-written prose are needed to vary the market.

Generation is seeded, so a given seed always produces the same market.
"""

import random

from auction import config

# archetype -> (display name, interest set, profile template)
ARCHETYPES = {
    "refurbisher": (
        "Server Refurbisher",
        ["server", "ram", "cpu", "nic"],
        "I refurbish rack servers and resell them as complete working machines; "
        "a bare chassis barely sells without the memory and processors that go inside.",
    ),
    "network": (
        "Network Reseller",
        ["switch", "router", "nic", "pdu"],
        "I trade used switches and routers, and they move faster when paired with "
        "the network cards customers need, plus the rack PDU that feeds them.",
    ),
    "infra": (
        "Infra Buyer",
        ["rack", "ups", "pdu", "server"],
        "I fit out server rooms: a rack with its UPS and PDU together is worth far "
        "more to me than any one bought alone.",
    ),
    "storage": (
        "Storage Buyer",
        ["storage", "nas", "disk", "drive", "ssd"],
        "I resell bulk storage; an empty disk shelf or NAS chassis is a slow sell "
        "unless I can ship it already populated with drives.",
    ),
    "recycler": (
        "Part recycler",
        ["psu", "fan", "motherboard", "raid"],
        "I sell spares to repair shops; a mixed lot covering three or more of PSUs, "
        "fans, motherboards and RAID cards fetches a clear premium.",
    ),
}

BUDGET_RANGE = config.BIDDER_BUDGET_RANGE


def generate_bidders(n, seed=0, budget_range=BUDGET_RANGE):
    """
    Sample n bidders, cycling archetypes so every type appears before any
    repeats. Budgets are drawn uniformly, rounded to £50, so repeated
    archetypes are still distinct market participants.
    """
    rng = random.Random(seed)
    keys = list(ARCHETYPES)
    bidders = []

    for i in range(n):
        archetype = keys[i % len(keys)]
        name, interests, profile = ARCHETYPES[archetype]
        budget = rng.randint(*budget_range) // 5000 * 5000

        # Suffix repeated archetypes so names stay unique and readable.
        copy_index = i // len(keys)
        display = name if copy_index == 0 else f"{name} {copy_index + 1}"

        bidders.append({
            "bidder_id": i + 1,
            "name": display,
            "profile": profile,
            "interests": list(interests),
            "archetype": archetype,
            "budget_cents": budget,
        })

    return bidders

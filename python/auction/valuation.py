from auction.matching import item_text, score_item_for_bidder


def item_text(item) -> str:
    return f"{item.get('sku', '')} {item.get('name', '')} {item.get('description', '')}".lower()


def value_bundle(bidder, bundle):
    """
    Hidden synthetic valuation function.

    Important:
    bidders should not value every expensive item equally.
    They mostly value items relevant to their profile, plus synergy bonuses.
    """
    value = 0

    for item in bundle:
        reserve = item["reserve_cents"] or 0
        relevance = score_item_for_bidder(item, bidder)

        if relevance > 0:
            value += int(reserve * (1.05 + 0.10 * relevance))
        else:
            # small salvage value for irrelevant goods
            value += int(reserve * 0.05)

    text = " ".join(item_text(item) for item in bundle)
    name = bidder["name"].lower()

    if "server refurbisher" in name:
        if "server" in text and ("ram" in text or "ddr4" in text) and ("nic" in text or "gbe" in text):
            value = int(value * 1.30)
        elif "server" in text and ("ram" in text or "ddr4" in text):
            value = int(value * 1.18)

    elif "network reseller" in name:
        if "switch" in text and ("nic" in text or "gbe" in text or "sfp" in text):
            value = int(value * 1.25)
        if "pdu" in text and ("switch" in text or "router" in text):
            value = int(value * 1.10)

    elif "infra" in name or "infrastructure" in name:
        if "rack" in text and "ups" in text and "pdu" in text:
            value = int(value * 1.35)
        if "rack" in text and "server" in text:
            value = int(value * 1.15)

    elif "storage" in name:
        has_storage_chassis = "shelf" in text or "nas" in text or "netapp" in text or "synology" in text
        has_drives = "drive" in text or "disk" in text or "ssd" in text or "sas" in text or "sata" in text

        if has_storage_chassis and has_drives:
            value = int(value * 1.35)

    elif "part" in name or "recycler" in name:
        matched = 0
        for keyword in ["psu", "fan", "motherboard", "raid"]:
            if keyword in text:
                matched += 1

        if matched >= 3:
            value = int(value * 1.25)

    return min(value, bidder["budget_cents"])
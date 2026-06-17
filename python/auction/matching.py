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
    return f"{item.get('sku', '')} {item.get('name', '')} {item.get('description', '')}".lower()


def aliases_for_interest(interest: str):
    key = interest.lower().replace("'", "").strip()
    return KEYWORD_ALIASES.get(key, [key])


def score_item_for_bidder(item, bidder) -> int:
    text = item_text(item)
    score = 0

    for interest in bidder["interests"]:
        for alias in aliases_for_interest(interest):
            if alias in text:
                score += 1

    return score
"""
Seed the 200-item catalogue.

The 28-item catalogue cannot test a claim about 20+ items, because at that size
a top-8 window is already most of the catalogue. This one gives the sweep room.

Each item carries two texts, and keeping them apart is the point:

  spec             -> hidden. Keyword-rich and canonical. Drives the valuation
                      and the synergy rules through matching.item_text. Never
                      retrieved, never shown to an agent.
  name/description -> the listing. Written in trade synonyms and use-cases
                      rather than the keyword vocabulary. This is all a
                      retriever or an agent ever sees.

That split is what creates vocabulary mismatch honestly. A lexical retriever
struggles because the listing does not contain the alias words, while a
semantic retriever can still connect "dual-socket compute node" to a buyer who
wants rack servers. Without it the comparison would be rigged in favour of
keywords, since the ground truth is itself keyword-defined.

Idempotent: clears and repopulates this auction's items on each run.

Usage from repo root:
    set -a; source .env; set +a
    PYTHONPATH=python python python/scripts/seed_large_catalogue.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction.db import get_conn

AUCTION_TITLE = "Large Salvage Catalogue"

# prefix, category, spec (hidden keyword-rich), display-name templates,
# display-description, reserve range. Display text avoids the alias words in
# auction/matching.py so keyword retrieval cannot trivially match.
CATEGORIES = [
    ("SVR", "server", "rack server poweredge xeon compute node",
     ["Dell R{n} Compute Node", "HPE DL{n} Application Host",
      "Lenovo SR{n} Virtualization Host", "Inspur {n} Datacenter Node"],
     "Dual-socket datacenter compute unit for virtualization workloads, {cond}",
     (28000, 52000)),
    ("NET", "switch", "switch cisco juniper managed layer3",
     ["Arista {n}-Port Aggregation Fabric", "Aruba {n}-Port Managed Unit",
      "Edgecore {n}-Port Fabric Device"],
     "Layer-3 packet-forwarding aggregation appliance, {cond}",
     (14000, 30000)),
    ("RTR", "router", "router edge gateway",
     ["MikroTik CCR{n} Edge Gateway", "Ubiquiti EdgeMax {n} Gateway"],
     "WAN edge gateway for inter-network traffic, {cond}", (12000, 26000)),
    ("NIC", "nic", "nic sfp gbe ethernet network card adapter",
     ["{n}-Gigabit Dual-Port Adapter", "Mellanox ConnectX Add-in Adapter",
      "Intel {n} Dual-Port Add-in Card"],
     "PCIe add-in interface card for host connectivity, {cond}", (4000, 14000)),
    ("MEM", "ram", "ddr4 ecc ram memory dimm registered",
     ["{n}GB Registered Module Bank", "{n}GB High-Density Module Kit"],
     "High-density registered volatile module set for hosts, {cond}",
     (8000, 26000)),
    ("CPU", "cpu", "xeon cpu processor multicore",
     ["Matched Pair {n}-Core Chips", "{n}-Core Enterprise Chip Pair"],
     "Enterprise-grade multi-core silicon, matched pair, {cond}", (12000, 34000)),
    ("PSU", "psu", "psu power supply redundant hot-swap",
     ["{n}W Hot-Swap Power Module Pair", "{n}W Dual Power Delivery Set"],
     "Dual hot-swap power delivery modules, {cond}", (5000, 12000)),
    ("DRV", "drive", "sas sata disk drive mechanical",
     ["{n}TB Spinning Media Pack", "{n}TB Hot-Plug Media Bundle"],
     "Bundle of enterprise mechanical mass-capacity media, {cond}",
     (16000, 34000)),
    ("SSD", "ssd", "ssd solid state flash nvme",
     ["{n}TB Solid-State Flash Bundle", "{n}TB NVMe Flash Pack"],
     "Low-latency solid-state flash modules, {cond}", (18000, 40000)),
    ("STR", "storage", "nas storage shelf netapp synology disk array",
     ["{n}-Bay Capacity Chassis", "{n}-Bay Expansion Enclosure"],
     "Multi-bay external capacity enclosure for hosts, {cond}", (20000, 46000)),
    ("RCK", "rack", "rack 42u 24u rail cabinet enclosure",
     ["{n}U Equipment Enclosure", "{n}U Data Cabinet Frame"],
     "Full-height equipment mounting cabinet, {cond}", (18000, 42000)),
    ("UPS", "ups", "ups battery backup uninterruptible",
     ["{n}kVA Battery Backup Unit", "{n}VA Line-Interactive Backup"],
     "Line-interactive battery backup power source, {cond}", (16000, 38000)),
    ("PDU", "pdu", "pdu power distribution outlet metered",
     ["{n}-Outlet Metered Power Bar", "{n}A Metered Outlet Bar"],
     "Metered multi-outlet power bar for cabinets, {cond}", (6000, 14000)),
    ("MBD", "motherboard", "motherboard board mainboard planar",
     ["Dual-Socket System Planar {n}", "Dual-Socket Logic Planar {n}"],
     "Enterprise dual-socket system planar, {cond}", (10000, 22000)),
    ("RAID", "raid", "raid controller array",
     ["{n}-Port Array Manager Card", "Hardware Array Manager {n}"],
     "Hardware array-management add-in card, {cond}", (4000, 11000)),
    ("FAN", "fan", "fan cooling airflow thermal",
     ["Hot-Swap Cooling Module Set ({n}x)", "{n}mm Airflow Module Kit"],
     "Chassis thermal airflow modules, {cond}", (2500, 6000)),
    ("GPU", "gpu", "gpu accelerator compute",
     ["Nvidia A{n} Compute Accelerator", "Tesla {n} Accelerator Card"],
     "Datacenter compute accelerator card, {cond}", (22000, 60000)),
    ("SFP", "sfp", "sfp transceiver optic fibre",
     ["{n}G Optical Transceiver Lot", "Optical Transceiver Module Pack {n}"],
     "Fibre-optic pluggable transceiver modules, {cond}", (3000, 9000)),
]

CONDITIONS = [
    "datacenter pull, untested", "salvage condition", "decommissioned",
    "cosmetic wear", "used, working", "refurbished", "no accessories",
]

NUMBERS = [10, 20, 24, 28, 32, 40, 48, 64, 128, 256, 512, 730, 740, 750, 6248, 9200]


def build_items(target=200):
    items = []
    bit_index = 0
    seq = 0

    while len(items) < target:
        progressed = False
        for prefix, category, spec, name_tpls, desc_tpl, (lo, hi) in CATEGORIES:
            if len(items) >= target:
                break

            name_tpl = name_tpls[seq % len(name_tpls)]
            n = NUMBERS[(seq * 7 + bit_index) % len(NUMBERS)]
            cond = CONDITIONS[(seq + bit_index) % len(CONDITIONS)]
            reserve = lo + ((seq * 3137 + bit_index * 17) % (hi - lo))

            items.append((
                bit_index,
                f"{prefix}-{100 + seq:04d}",
                name_tpl.format(n=n),
                desc_tpl.format(cond=cond),
                reserve,
                category,
                spec,
            ))
            bit_index += 1
            progressed = True

        seq += 1
        if not progressed:
            break

    return items


def upsert_auction(conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT auction_id FROM auctions WHERE title = %s", (AUCTION_TITLE,))
        row = cur.fetchone()
        if row:
            return row[0]
        cur.execute(
            "INSERT INTO auctions (title, status) VALUES (%s, 'open') RETURNING auction_id",
            (AUCTION_TITLE,),
        )
        return cur.fetchone()[0]


def seed_items(conn, auction_id: int, items) -> None:
    with conn.cursor() as cur:
        # Repopulate cleanly - auction 2 is disposable experiment scaffolding.
        cur.execute("DELETE FROM auction_items WHERE auction_id = %s", (auction_id,))
        for bit_index, sku, name, description, reserve_cents, category, spec in items:
            cur.execute(
                """
                INSERT INTO auction_items
                    (auction_id, bit_index, sku, name, description,
                     reserve_cents, category, spec, active)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, true)
                """,
                (auction_id, bit_index, sku, name, description,
                 reserve_cents, category, spec),
            )


def main():
    items = build_items(200)
    with get_conn() as conn:
        auction_id = upsert_auction(conn)
        seed_items(conn, auction_id, items)
        conn.commit()
    print(f"Seeded auction_id={auction_id} '{AUCTION_TITLE}' with {len(items)} items")


if __name__ == "__main__":
    main()

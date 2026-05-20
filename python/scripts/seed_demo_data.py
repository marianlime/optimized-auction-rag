from auction.db import get_conn

AUCTION_TITLE = "Salvage Sale"

ITEMS = [
    (0,  "SVR-001", "Dell PowerEdge R730",         "2U rack server, no drives",                  45000),
    (1,  "SVR-002", "HP ProLiant DL380 Gen9",      "2U rack server, salvage condition",          42000),
    (2,  "SVR-003", "Supermicro 1U Server",        "1U server chassis with board",               30000),
    (3,  "SVR-004", "Cisco UCS C220 M4",           "Rack server, missing one PSU",               32000),
    (4,  "NET-001", "Cisco 48-Port Gigabit Switch","Datacenter pull, untested",                  18000),
    (5,  "NET-002", "Juniper EX Switch",           "Managed switch from decommissioned rack",    16000),
    (6,  "STR-001", "NetApp Disk Shelf",           "Expansion shelf, no disks included",         22000),
    (7,  "STR-002", "Synology RackStation",        "Rack NAS chassis, used",                     25000),
    (8,  "DRV-001", "10TB SAS Drive Lot",          "Lot of 4 enterprise SAS drives",             28000),
    (9,  "DRV-002", "1.92TB SATA SSD Lot",         "Lot of 4 used datacenter SSDs",              30000),
    (10, "MEM-001", "128GB DDR4 ECC RAM Kit",      "8x16GB ECC DIMMs",                           12000),
    (11, "MEM-002", "256GB DDR4 ECC RAM Kit",      "8x32GB ECC DIMMs",                           22000),
    (12, "CPU-001", "Xeon E5 CPU Pair",            "Matched pair of server CPUs",                15000),
    (13, "CPU-002", "Xeon Silver CPU Pair",        "Matched pair pulled from 2U server",         21000),
    (14, "PSU-001", "750W Redundant PSU Pair",     "Hot-swap PSUs",                               7000),
    (15, "PSU-002", "1100W Redundant PSU Pair",    "Enterprise hot-swap PSUs",                    9500),
    (16, "NIC-001", "10GbE Dual-Port NIC",         "PCIe server NIC",                             6000),
    (17, "NIC-002", "25GbE SFP28 NIC",             "High-speed datacenter NIC",                  11000),
    (18, "RCK-001", "42U Server Rack",             "Full-height rack, cosmetic wear",            35000),
    (19, "RCK-002", "24U Network Rack",            "Mid-height rack enclosure",                  22000),
    (20, "ACC-001", "Rack Rail Kit",               "Universal sliding rails",                     3000),
    (21, "ACC-002", "Cable Management Arm",        "Rack cable arm assembly",                     2500),
    (22, "MBD-001", "Server Motherboard",          "Pulled from decommissioned node",            14000),
    (23, "CTL-001", "RAID Controller Card",        "Enterprise RAID card with cache",             5000),
    (24, "FAN-001", "Hot-Swap Fan Module Set",     "Set of 6 server fan modules",                 3500),
    (25, "GPU-001", "Tesla Accelerator Card",      "Older compute GPU, salvage tested",          26000),
    (26, "UPS-001", "Rackmount UPS",               "Datacenter UPS, battery health unknown",     20000),
    (27, "PDU-001", "APC Rack PDU",                "Metered rack PDU",                            8000),
]

def upsert_auction(conn) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT auction_id FROM auctions WHERE title = %s",
            (AUCTION_TITLE,)
        )
        row = cur.fetchone()

        if row:
            return row[0]

        cur.execute(
            """
            INSERT INTO auctions (title, status)
            VALUES (%s, 'open')
            RETURNING auction_id
            """,
            (AUCTION_TITLE,)
        )
        row = cur.fetchone()
        return row[0]

def seed_items(conn, auction_id: int) -> None:
    with conn.cursor() as cur:
        for bit_index, sku, name, description, reserve_cents in ITEMS:
            cur.execute(
                """
                INSERT INTO auction_items (
                    auction_id,
                    bit_index,
                    sku,
                    name,
                    description,
                    reserve_cents,
                    active
                )
                VALUES (%s, %s, %s, %s, %s, %s, true)
                ON CONFLICT (auction_id, bit_index)
                DO UPDATE SET
                    sku = EXCLUDED.sku,
                    name = EXCLUDED.name,
                    description = EXCLUDED.description,
                    reserve_cents = EXCLUDED.reserve_cents,
                    active = true
                """,
                (auction_id, bit_index, sku, name, description, reserve_cents),
            )

def main():
    with get_conn() as conn:
        auction_id = upsert_auction(conn)
        seed_items(conn, auction_id)
        conn.commit()
        print(f"Seeded auction_id={auction_id} with {len(ITEMS)} items")

if __name__ == "__main__":
    main()
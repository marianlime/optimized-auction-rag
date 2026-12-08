from pathlib import Path

from auction.db import get_conn

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"

FILES = [
    "001_extensions.sql",
    "002_schema.sql",
    "003_indexes.sql",
    "005_bid_status.sql",
    "006_item_vec.sql",
    "007_item_category.sql",
    "008_xor_group.sql",
]


def run_file(conn, filename: str):
    path = SQL_DIR / filename
    sql = path.read_text()

    with conn.cursor() as cur:
        cur.execute(sql)

    print(f"Ran {filename}")


def main():
    with get_conn() as conn:
        for filename in FILES:
            run_file(conn, filename)
        conn.commit()

    print("Database bootstrapped")


if __name__ == "__main__":
    main()
from pathlib import Path
from auction.db import get_conn

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"

def run_file(conn, filename: str):
  sql = (SQL_DIR / filename).read_text()
  with conn.cursor() as cur:
    cur.execute(sql)


def main():
  with get_conn() as conn:
      run_file(conn, "001_extensions.sql")
      run_file(conn, "002_schema.sql")
      run_file(conn, "003_indexes.sql")
      conn.commit()
  print("Database bootstrapped")

if __name__ == "__main__":
    main()
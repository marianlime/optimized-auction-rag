import os
import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

def get_conn():
  conn = psycopg.connect(os.environ["DATABASE_URL"])
  register_vector(conn)
  return conn


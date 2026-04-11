from database import engine, Base
from models import Document
from sqlalchemy import text

def init_pgvector():
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

    Base.metadata.create_all(bind=engine)

if __name__ == "__main__":
    init_pgvector()
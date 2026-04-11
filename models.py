from sqlalchemy import Column, Integer, Text, JSON,String
from pgvector.sqlalchemy import Vector
from database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text)
    embedding = Column(Vector(384))  # for all-MiniLM-L6-v2
    meta = Column(JSON)  # store page, chunk info, etc
    source = Column(String, index=True)
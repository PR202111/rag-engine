from sqlalchemy import Column, Integer, Text, ForeignKey, JSON, String
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector
from database import Base
from config import settings

class PDF(Base):
    __tablename__ = "pdfs"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    backend = Column(String, nullable=False)
    meta = Column(JSON)
    documents = relationship("Document", back_populates="pdf", cascade="all, delete")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    pdf_id = Column(Integer, ForeignKey("pdfs.id"), index=True)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(settings.model_dim))  # adjust dim if needed
    meta = Column(JSON)
    pdf = relationship("PDF", back_populates="documents")
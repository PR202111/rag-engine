from store import VectorStore
store_pg = VectorStore(backend="memory")
result = store_pg.delete_pdf(pdf_id=12)
print("DELETE:", result)


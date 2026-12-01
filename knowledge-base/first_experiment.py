import chromadb

# 1. Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="./knowledge_base/chroma_db")

# 2. Create a collection
collection = client.get_or_create_collection(
    name="sales_knowledge"
)

# 3. Add documents
collection.add(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "Discounts can increase product demand, but their effect on profitability should be evaluated.",
        "Inventory planning should consider historical sales, seasonal demand, and expected promotions.",
        "Sales forecasting helps businesses estimate future demand and plan inventory."
    ]
)

# 4. Search for relevant documents
results = collection.query(
    query_texts=["How can I plan inventory before a promotion?"],
    n_results=2
)

# 5. Display results
print(results)
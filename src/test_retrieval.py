import chromadb
from sentence_transformers import SentenceTransformer
import os

def test_retrieval(query_text, db_path="chroma_db", collection_name="mcp_rag_documents"):
    """
    Simulates a retrieval step: embeds a query and searches the vector database.
    """
    print(f"Query: '{query_text}'")
    
    # 1. Initialize Client and Model
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(name=collection_name)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # 2. Embed the query (The query must be in the same vector space as the chunks)
    query_embedding = model.encode(query_text).tolist()
    
    # 3. Perform Similarity Search
    # n_results=3 retrieves the top 3 most similar chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["metadatas", "documents", "distances"]
    )
    
    # 4. Display Results
    print("\n--- Top 3 Retrieval Results ---")
    for i in range(len(results['ids'][0])):
        chunk_id = results['ids'][0][i]
        metadata = results['metadatas'][0][i]
        document = results['documents'][0][i]
        distance = results['distances'][0][i] # Smaller distance = Higher similarity
        
        print(f"Rank: {i+1}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Source: {metadata['source']}")
        print(f"Distance Score: {distance:.4f}")
        print(f"Text Preview: {document[:150].replace(os.linesep, ' ')}...")
        print("-" * 20)

if __name__ == "__main__":
    query = "How many casual leave days do employees get?"
    test_retrieval(query)

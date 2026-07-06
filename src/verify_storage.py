import chromadb
import os

def verify_persistence(db_path="chroma_db", collection_name="mcp_rag_documents"):
    """
    Connects to an existing ChromaDB instance and retrieves data to verify persistence.
    """
    if not os.path.exists(db_path):
        print(f"Error: Database directory '{db_path}' not found. Run store_embeddings.py first.")
        return

    # Connect to the persistent database
    client = chromadb.PersistentClient(path=db_path)
    
    try:
        # Retrieve the existing collection
        collection = client.get_collection(name=collection_name)
        
        print(f"Successfully connected to collection: {collection.name}")
        print(f"Number of documents in collection: {collection.count()}")
        
        # Retrieve document ID company_policy_1
        # Note: Chroma IDs are stored as strings
        result = collection.get(ids=["company_policy_1"], include=["metadatas", "documents"])
        
        if result['ids']:
            print("\n--- Verification: Document ID company_policy_1 ---")
            print(f"Metadata: {result['metadatas'][0]}")
            print(f"Text Preview: {result['documents'][0][:150]}...")
            print("----------------------------------\n")
            print("Status: Data persistence verified.")
        else:
            print("\nError: Document ID company_policy_1 not found in the collection.")
            
    except Exception as e:
        print(f"An error occurred while accessing ChromaDB: {e}")

if __name__ == "__main__":
    verify_persistence()

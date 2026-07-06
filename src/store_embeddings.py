import os
import chromadb
from src.chunk_document import ingest_directory
from src.embed_document import generate_embeddings

def store_in_chroma(chunks, db_path="chroma_db", collection_name="mcp_rag_documents"):
    """
    Initializes ChromaDB, recreates the collection to avoid duplicates, and stores chunks with embeddings.
    """
    # Initialize Persistent Client
    client = chromadb.PersistentClient(path=db_path)
    
    # Recreate the collection to ensure a clean rebuild and avoid duplicates
    try:
        client.delete_collection(name=collection_name)
        print(f"Deleted existing collection '{collection_name}' for rebuilding.")
    except Exception:
        pass
        
    collection = client.create_collection(name=collection_name)
    
    # Prepare data for ChromaDB
    # Chroma expects: ids (strings), embeddings (lists of floats), metadatas (dicts), and documents (strings)
    ids = [str(chunk['chunk_id']) for chunk in chunks]
    embeddings = [chunk['embedding'].tolist() for chunk in chunks]
    
    metadatas = []
    for chunk in chunks:
        meta = {
            "source": chunk['source'],
            "document_id": chunk['document_id'],
            "chunk_id": str(chunk['chunk_id']),
            "page_number": int(chunk.get('page_number', 1))
        }
        if chunk.get('section_title'):
            meta["section_title"] = chunk['section_title']
        metadatas.append(meta)
        
    documents = [chunk['text'] for chunk in chunks]
    
    print(f"Adding {len(chunks)} documents to collection '{collection_name}'...")
    
    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=documents
    )
    
    return collection

if __name__ == "__main__":
    # 1. Pipeline: Load -> Chunk -> Embed (Multi-document directory ingestion)
    data_directory = "data"
    chunks = ingest_directory(data_directory)
    
    if not chunks:
        print("No chunks found to store.")
    else:
        chunks_with_embeddings, _, _ = generate_embeddings(chunks)
        
        # 2. Store in ChromaDB
        db_directory = "chroma_db"
        collection = store_in_chroma(chunks_with_embeddings, db_path=db_directory)
        
        # 3. Print required information
        print("\n--- ChromaDB Statistics ---")
        print(f"Collection Name: {collection.name}")
        print(f"Number of stored documents: {collection.count()}")
        
        # Get a sample entry to verify metadata (using the first chunk's ID)
        first_id = str(chunks_with_embeddings[0]['chunk_id'])
        sample = collection.get(ids=[first_id], include=["metadatas", "documents"])
        print(f"Sample Metadata Entry ({first_id}): {sample['metadatas'][0]}")
        
        # 4. List files in chroma_db directory
        print("\n--- Files created in chroma_db/ ---")
        for root, dirs, files in os.walk(db_directory):
            for file in files:
                print(os.path.join(root, file))

import os
from sentence_transformers import SentenceTransformer
from src.chunk_document import chunk_document_by_sections

def generate_embeddings(chunks, model_name='all-MiniLM-L6-v2'):
    """
    Generates vector embeddings for a list of document chunks.
    Updates each chunk dictionary with an 'embedding' key.
    """
    print(f"Loading model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    # Extract just the text from each chunk to pass to the model
    texts = [chunk['text'] for chunk in chunks]
    
    print(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = model.encode(texts)
    
    # Add the embeddings back to our chunk objects
    for i, chunk in enumerate(chunks):
        chunk['embedding'] = embeddings[i]
    
    return chunks, embeddings, model.get_sentence_embedding_dimension()

from src.chunk_document import ingest_directory

if __name__ == "__main__":
    # 1. Load data and create chunks (Multi-document directory ingestion)
    data_dir = "data"
    initial_chunks = ingest_directory(data_dir)
    
    if not initial_chunks:
        print("No chunks found to embed.")
    else:
        # 2. Generate Embeddings
        chunks_with_embeddings, embedding_matrix, dimension = generate_embeddings(initial_chunks)
        
        # 3. Print required statistics
        print("\n--- Embedding Statistics ---")
        print(f"Total chunks embedded: {len(chunks_with_embeddings)}")
        print(f"Embedding dimension: {dimension}")
        print(f"Shape of embedding matrix: {embedding_matrix.shape}")
        
        # 4. Inspect the first embedding
        first_chunk = chunks_with_embeddings[0]
        print(f"\n--- First 10 values of Chunk ID {first_chunk['chunk_id']} embedding ---")
        print(first_chunk['embedding'][:10])
        print("----------------------------\n")

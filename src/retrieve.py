import chromadb
from sentence_transformers import SentenceTransformer
import os

class Retriever:
    def __init__(self, db_path="chroma_db", collection_name="mcp_rag_documents", model_name='all-MiniLM-L6-v2'):
        """
        Initializes the Retriever with ChromaDB and the Embedding Model.
        """
        import time
        import sys
        from pathlib import Path
        
        project_root = Path(__file__).resolve().parent.parent
        p_db_path = Path(db_path)
        if not p_db_path.is_absolute():
            abs_db_path = project_root / db_path
        else:
            abs_db_path = p_db_path
        abs_db_path_str = str(abs_db_path.resolve().as_posix())
        
        print("[MCP Background] Initializing Retriever...", file=sys.stderr, flush=True)
        
        t0 = time.perf_counter()
        print("[MCP Background] Opening ChromaDB...", file=sys.stderr, flush=True)
        self.client = chromadb.PersistentClient(path=abs_db_path_str)
        self.collection = self.client.get_collection(name=collection_name)
        self.db_path = abs_db_path_str
        self.collection_name = collection_name
        self.last_retrieved_ids = []
        self.last_retrieved_distances = []
        t1 = time.perf_counter()
        print(f"[MCP Background] Done ({(t1 - t0) * 1000:.1f} ms)", file=sys.stderr, flush=True)
        
        # Printing retrieval stats to stderr
        print(f"[Retriever Init] ChromaDB persistent directory: {abs_db_path_str}", file=sys.stderr, flush=True)
        print(f"[Retriever Init] Collection name: {collection_name}", file=sys.stderr, flush=True)
        coll_count = self.collection.count()
        print(f"[Retriever Init] Collection count(): {coll_count}", file=sys.stderr, flush=True)
        print(f"[Retriever Init] Number of chunks loaded: {coll_count}", file=sys.stderr, flush=True)
        
        t2 = time.perf_counter()
        print("[MCP Background] Loading SentenceTransformer...", file=sys.stderr, flush=True)
        self.model = SentenceTransformer(model_name)
        t3 = time.perf_counter()
        print(f"[MCP Background] Done ({(t3 - t2) * 1000:.1f} ms)", file=sys.stderr, flush=True)

    def retrieve(self, query, top_k=3):
        """
        Embeds the query and retrieves the top_k most similar chunks.
        """
        import sys
        # 1. Embed the query
        query_embedding = self.model.encode(query).tolist()
        
        # 2. Search ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["metadatas", "documents", "distances"]
        )
        
        # 3. Format the results for easy use
        formatted_results = []
        ids = results.get('ids', [[]])[0]
        distances = results.get('distances', [[]])[0]
        
        self.last_retrieved_ids = ids
        self.last_retrieved_distances = distances
        
        for i in range(len(ids)):
            formatted_results.append({
                "chunk_id": ids[i],
                "source": results['metadatas'][0][i]['source'],
                "text": results['documents'][0][i],
                "distance": distances[i],
                "metadata": results['metadatas'][0][i]
            })
            
        # Printing retrieval info for every query
        print("[Retriever Run] Retriever returned:", file=sys.stderr, flush=True)
        print(f"[Retriever Run] Top-k count: {len(formatted_results)}", file=sys.stderr, flush=True)
        print(f"[Retriever Run] Distances: {distances}", file=sys.stderr, flush=True)
        print(f"[Retriever Run] Chunk IDs: {ids}", file=sys.stderr, flush=True)
        
        if len(formatted_results) == 0:
            coll_count = self.collection.count()
            print(f"[Retriever Run] EXACTLY WHY ZERO CHUNKS RETRIEVED: The query returned 0 matches. Collection has {coll_count} chunks total.", file=sys.stderr, flush=True)
            
        return formatted_results

    def get_collection_hash(self) -> str:
        """
        Computes a stable hash representing all documents currently in the collection.
        Caches the result by collection count to avoid redundant database reads.
        """
        import hashlib
        try:
            count = self.collection.count()
            if hasattr(self, "_cached_hash_and_count"):
                cached_count, cached_hash = self._cached_hash_and_count
                if cached_count == count:
                    return cached_hash
            
            results = self.collection.get(include=["metadatas"])
            metadatas = results.get("metadatas", [])
            sources = sorted(list(set(m.get("source", "") for m in metadatas if m)))
            unique_str = f"{','.join(sources)}||{count}"
            new_hash = hashlib.sha256(unique_str.encode("utf-8")).hexdigest()
            self._cached_hash_and_count = (count, new_hash)
            return new_hash
        except Exception as e:
            print(f"[Retriever] [Warning] Failed to generate collection hash: {e}")
            return "default_collection_hash"

def print_retrieval_results(query, results):
    """
    Helper function to print formatted results.
    """
    print(f"\nQUERY: '{query}'")
    print("=" * 50)
    for i, res in enumerate(results):
        print(f"Rank {i+1} | Chunk ID: {res['chunk_id']} | Distance: {res['distance']:.4f}")
        print(f"Source: {res['source']}")
        # Replace newlines with spaces for cleaner printing
        clean_text = res['text'][:150].replace('\n', ' ')
        print(f"Preview: {clean_text}...")
        print("-" * 30)

if __name__ == "__main__":
    retriever = Retriever()
    
    test_queries = [
        "How many casual leave days do employees get?",
        "What health benefits are provided?",
        "What are the password requirements?",
        "Can employees work remotely?"
    ]
    
    for query in test_queries:
        retrieved_chunks = retriever.retrieve(query, top_k=3)
        print_retrieval_results(query, retrieved_chunks)

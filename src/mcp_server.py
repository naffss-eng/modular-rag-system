import sys
import builtins

# Redirect built-in print to stderr to protect the MCP stdout JSON-RPC channel
_original_print = print
def stderr_print(*args, **kwargs):
    kwargs['file'] = sys.stderr
    _original_print(*args, **kwargs)
builtins.print = stderr_print

# Redirect stdout to stderr temporarily during imports to prevent stdout pollution
original_stdout = sys.stdout
sys.stdout = sys.stderr

import os
import json
import time
import logging
import threading

# Ensure all logging defaults to stderr
logging.basicConfig(level=logging.INFO, stream=sys.stderr)

# Suppress warnings and parallel warnings from third-party models
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Prevent OpenMP / PyTorch background thread deadlocks on Windows
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Ensure root directory is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
project_root = Path(__file__).resolve().parent.parent

from dotenv import load_dotenv
load_dotenv(project_root / ".env")

from mcp.server.fastmcp import FastMCP

# Import sentence_transformers on the main thread to avoid Windows background thread deadlock
import sentence_transformers

# Restore stdout for MCP stdio communication
sys.stdout = original_stdout

from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
cwd = os.getcwd()
__file__val = __file__
abs_chroma_db = (project_root / "chroma_db").resolve()
abs_data = (project_root / "data").resolve()
abs_config = (project_root / "src" / "config.py").resolve()

print("[MCP Startup Details]", file=sys.stderr, flush=True)
print(f"Project root: {project_root.as_posix()}", file=sys.stderr, flush=True)
print(f"Current working directory: {cwd}", file=sys.stderr, flush=True)
print(f"__file__: {__file__val}", file=sys.stderr, flush=True)
print(f"Absolute path to chroma_db: {abs_chroma_db.as_posix()}", file=sys.stderr, flush=True)
print(f"Absolute path to data: {abs_data.as_posix()}", file=sys.stderr, flush=True)
print(f"Absolute path to config.py: {abs_config.as_posix()}", file=sys.stderr, flush=True)

# Initialize MCP server
mcp = FastMCP("MCP-RAG-Project")

# Lazy initialization placeholder
rag = None

def background_init():
    """
    Asynchronously imports and instantiates the RAG system in the background 
    to prevent blocking the cold-start MCP handshake process.
    """
    global rag
    import time
    import sys
    print("[MCP Background]", file=sys.stderr, flush=True)
    t_start = time.perf_counter()
    try:
        t0 = time.perf_counter()
        print("Importing RAGSystem...", file=sys.stderr, flush=True)
        from src.answer_question import RAGSystem
        t1 = time.perf_counter()
        print(f"Done ({(t1 - t0) * 1000:.1f} ms)", file=sys.stderr, flush=True)
        
        t2 = time.perf_counter()
        print("Initializing Retriever...", file=sys.stderr, flush=True)
        new_rag = RAGSystem()
        t3 = time.perf_counter()
        # Initializing Retriever, loading SentenceTransformer, opening ChromaDB, and Initializing Gemini print inside the constructor
        
        t4 = time.perf_counter()
        print("Initializing Ollama...", file=sys.stderr, flush=True)
        # No Ollama client instantiation needed, REST API used
        t5 = time.perf_counter()
        print(f"Done ({(t5 - t4) * 1000:.1f} ms)", file=sys.stderr, flush=True)
        
        # Assign only after success
        rag = new_rag
        print("RAG READY", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[MCP Background] [ERROR] Background initialization failed: {e}", file=sys.stderr, flush=True)

# Start the background loader thread immediately
init_thread = threading.Thread(target=background_init, daemon=True)
init_thread.start()
@mcp.tool()
def query_documents(query: str) -> str:
    """
    Queries the RAG system with a natural language query about company policies 
    (such as work hours, leave policies, remote work, health insurance, data security, password complexity, etc.).
    Returns a structured JSON response containing answer, grounding_status, constraint_result, citations, and execution_time_ms.
    """
    global rag
    import sys
    
    print("[MCP]\nquery_documents() entered", file=sys.stderr, flush=True)
    print(f"rag is None? {rag is None}", file=sys.stderr, flush=True)
    print(f"background thread alive? {init_thread.is_alive()}", file=sys.stderr, flush=True)
    
    # Handle empty or invalid query, including JSON-wrapped transport metadata
    import json
    
    unpacked_query = query
    is_empty = False
    
    if unpacked_query is None:
        is_empty = True
    else:
        if isinstance(unpacked_query, str):
            unpacked_query_stripped = unpacked_query.strip()
            # Handle empty string
            if not unpacked_query_stripped:
                is_empty = True
            # Handle JSON wrapper
            elif (unpacked_query_stripped.startswith('{') and unpacked_query_stripped.endswith('}')) or (unpacked_query_stripped.startswith('[') and unpacked_query_stripped.endswith(']')):
                try:
                    data = json.loads(unpacked_query_stripped)
                    if isinstance(data, dict):
                        found_key = False
                        for key in ["query", "question", "prompt", "input", "text"]:
                            if key in data:
                                unpacked_query = data[key]
                                found_key = True
                                break
                        if not found_key:
                            is_empty = True
                    else:
                        unpacked_query = str(data)
                except Exception:
                    pass
        elif isinstance(unpacked_query, dict):
            found_key = False
            for key in ["query", "question", "prompt", "input", "text"]:
                if key in unpacked_query:
                    unpacked_query = unpacked_query[key]
                    found_key = True
                    break
            if not found_key:
                is_empty = True
        else:
            unpacked_query = str(unpacked_query)
            
    # Check again if unpacked_query is empty or whitespace
    if not is_empty and isinstance(unpacked_query, str):
        if not unpacked_query.strip():
            is_empty = True
            
    if is_empty or unpacked_query == {}:
        result = {
            "answer": "Query cannot be empty.",
            "grounding_status": "ERROR",
            "constraint_result": "NOT_APPLICABLE",
            "citations": []
        }
        return json.dumps(result, indent=2)
        
    query = str(unpacked_query).strip()
        
    try:
        # Check if RAGSystem is ready
        init_start = time.perf_counter()
        if rag is None:
            print("waiting...", file=sys.stderr, flush=True)
            # Non-blocking check for thread completion
            init_thread.join(timeout=0.1)
            
            if rag is None:
                if init_thread.is_alive():
                    # Return immediate structured "INITIALIZING" warm-up response
                    print("RAGSystem is still loading in background thread. Returning status='INITIALIZING'.", file=sys.stderr, flush=True)
                    result = {
                        "answer": "The RAG system is still warming up. Please retry in a few seconds.",
                        "grounding_status": "INITIALIZING",
                        "constraint_result": "NOT_APPLICABLE",
                        "citations": [],
                        "execution_time_ms": 0.0,
                        "initialization_time_ms": round((time.perf_counter() - init_start) * 1000, 2)
                    }
                    return json.dumps(result, indent=2)
                else:
                    # Loader failed or terminated, fall back to synchronous load
                    print("Background loader is inactive. Initializing synchronously...", file=sys.stderr, flush=True)
                    from src.answer_question import RAGSystem
                    rag = RAGSystem()
                    
        print("continuing...", file=sys.stderr, flush=True)
        init_elapsed_ms = (time.perf_counter() - init_start) * 1000

        # Measure pure query execution time separately
        query_start = time.perf_counter()
        print("calling rag.answer()", file=sys.stderr, flush=True)
        answer, cited_chunks = rag.answer(query)
        
        # Clean answer text if it contains "Answer: " prefix
        ans_text = answer
        if answer.startswith("Answer:"):
            ans_text = answer.replace("Answer:", "", 1).strip()
            
        # Standardize formatting to remove trailing "Sources:" part if present
        if "Sources:" in ans_text:
            ans_text = ans_text.split("Sources:")[0].strip()
            
        citations = []
        for c in cited_chunks:
            meta = c.get("metadata", {})
            citations.append(meta.get("chunk_id") or c.get("id") or "N/A")
            
        grounding_status = getattr(rag, "last_grounding_status", "REJECTED")
        
        # Map validation state to a clean, human-readable string
        constraint_map = {
            1: "SUPPORTED",
            2: "CONTRADICTED",
            3: "AMBIGUOUS",
            4: "NOT_FOUND",
            "SUPPORTED": "SUPPORTED",
            "CONTRADICTED": "CONTRADICTED",
            "AMBIGUOUS": "AMBIGUOUS",
            "NOT_FOUND": "NOT_FOUND"
        }
        raw_result = getattr(rag, "last_constraint_result", "NOT_APPLICABLE")
        if hasattr(raw_result, "name"):
            constraint_result = raw_result.name
        else:
            constraint_result = constraint_map.get(raw_result, "NOT_APPLICABLE")
            
        query_elapsed_ms = (time.perf_counter() - query_start) * 1000
        
        result = {
            "answer": ans_text,
            "grounding_status": grounding_status,
            "constraint_result": constraint_result,
            "citations": citations,
            "execution_time_ms": round(query_elapsed_ms, 2),
            "initialization_time_ms": round(init_elapsed_ms, 2)
        }
    except Exception as e:
        print(f"[MCP] [ERROR] Exception caught in RAG system tool run: {e}", file=sys.stderr, flush=True)
        result = {
            "answer": "I could not find this information in the documents.",
            "grounding_status": "ERROR",
            "constraint_result": "NOT_APPLICABLE",
            "citations": [],
            "execution_time_ms": 0.0,
            "initialization_time_ms": 0.0
        }
        
    print("returning JSON", file=sys.stderr, flush=True)
    return json.dumps(result, indent=2)

if __name__ == "__main__":
    mcp.run()

import sys
import os
import json
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mcp_server import query_documents

categories = {
    "Summary Queries": [
        "Summarize the Information Technology Security Policy in 8 concise bullet points.",
        "Provide a summary of the Company Policy document rules."
    ],
    "Comparison Queries": [
        "Compare the Company Policy and the Remote Work Agreement.",
        "What is the difference between IT policy and company policy password rules?"
    ],
    "Multi-Document Queries": [
        "Does the company policy or remote work agreement govern the working hours of remote workers?",
        "Which policy outlines travel reimbursement and which outlines remote work?"
    ],
    "Out-of-Scope Queries": [
        "What is the company's policy on smoking?",
        "How do I request a parking pass?"
    ],
    "Paraphrase Stress Tests (Meal Allowance / Reimbursement)": [
        "How much is the daily meal allowance during business travel?",
        "meal allowance",
        "food reimbursement",
        "travel meal cap",
        "daily meal limit",
        "meal expense limit"
    ]
}

def main():
    print("Waiting for background thread to load RAGSystem...")
    for i in range(120):
        res_str = query_documents("Can employees work remotely 2 days?")
        res = json.loads(res_str)
        if res.get("grounding_status") != "INITIALIZING":
            print(f"RAGSystem ready after {i} seconds!\n")
            break
        time.sleep(1)
    else:
        print("Error: RAGSystem failed to initialize within 120 seconds.")
        sys.exit(1)
        
    print("======================================================================")
    print("               FINAL PRODUCTION ACCEPTANCE TEST RUN                   ")
    print("======================================================================")
    
    results = {}
    for cat, queries in categories.items():
        print(f"\nCategory: {cat}")
        print("-" * 50)
        results[cat] = []
        for q in queries:
            t0 = time.perf_counter()
            res_str = query_documents(q)
            t1 = time.perf_counter()
            res = json.loads(res_str)
            elapsed = (t1 - t0) * 1000
            
            print(f"Query: {repr(q)}")
            print(f"Grounding Status: {res.get('grounding_status')}")
            print(f"Citations: {res.get('citations')}")
            print(f"Answer Preview: {repr(res.get('answer', '')[:120])}...")
            print(f"Time: {elapsed:.1f}ms")
            print()
            
            results[cat].append({
                "query": q,
                "status": res.get("grounding_status"),
                "answer": res.get("answer"),
                "citations": res.get("citations"),
                "elapsed_ms": elapsed
            })
            
    print("======================================================================")
    print("Writing results file...")
    with open("acceptance_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Done!")

if __name__ == "__main__":
    main()

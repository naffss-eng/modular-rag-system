import sys
import os
import json
from pathlib import Path

# Ensure root directory is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mcp_server import query_documents

import time

def test_final_verification():
    print("Waiting 12 seconds for background thread to load RAGSystem...")
    time.sleep(12)
    queries = [
        "Can employees work remotely 2 days?",
        "Can employees work remotely 4 days?",
        "Is a 16-character password allowed?",
        "Is a 12-character password allowed?",
        "Can I claim \u20b92,000 per day for travel meals?",
        "Can I claim \u20b93,000 per day for travel meals?",
        "What health benefits are provided?",
        "What is the company's policy on smoking?",
        "Compare remote work limits in company policy and remote work agreement.",
        "What is the difference between IT policy and company policy password rules?",
        ""  # Empty query
    ]
    
    print("=== FINAL MANUAL VERIFICATION RUN ===")
    for q in queries:
        print(f"\nQUERY: {repr(q)}")
        print("-" * 50)
        res_str = query_documents(q)
        print(res_str)
        print("-" * 50)

if __name__ == "__main__":
    test_final_verification()

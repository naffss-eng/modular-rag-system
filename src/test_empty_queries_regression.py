import sys
import os
import json
from pathlib import Path

# Ensure root directory is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mcp_server import query_documents

def test_empty_queries():
    empty_inputs = [
        "",
        "   ",
        "\n",
        None,
        {},
        '{"query": ""}',
        '{"query": "   "}'
    ]
    
    expected = {
        "answer": "Query cannot be empty.",
        "grounding_status": "ERROR",
        "constraint_result": "NOT_APPLICABLE",
        "citations": []
    }
    
    for inp in empty_inputs:
        print(f"Testing input: {repr(inp)}")
        res_str = query_documents(inp)
        res = json.loads(res_str)
        
        # Verify structure matches expectations exactly
        assert res["answer"] == expected["answer"], f"Expected answer '{expected['answer']}', got '{res['answer']}'"
        assert res["grounding_status"] == expected["grounding_status"], f"Expected status '{expected['grounding_status']}', got '{res['grounding_status']}'"
        assert res["constraint_result"] == expected["constraint_result"], f"Expected constraint '{expected['constraint_result']}', got '{res['constraint_result']}'"
        assert res["citations"] == expected["citations"], f"Expected citations {expected['citations']}, got {res['citations']}"
        assert "execution_time_ms" not in res, "Error: execution_time_ms should not be returned in empty query error"
        assert "initialization_time_ms" not in res, "Error: initialization_time_ms should not be returned in empty query error"

    print("\nAll empty query regression tests passed successfully!")

if __name__ == "__main__":
    test_empty_queries()

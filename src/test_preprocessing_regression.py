import sys
import os
from pathlib import Path

# Ensure root directory is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.layer2_validator import preprocess_question

def test_preprocessing():
    # Test case 1: Raw question
    q1 = "Can employees work remotely 2 days?"
    res1 = preprocess_question(q1)
    print(f"Input: {q1}")
    print(f"Subjects: {res1.subjects}")
    print(f"Qualifiers: {res1.qualifiers}")
    
    assert "query" not in res1.subjects, "Error: 'query' should not be in subjects"
    assert "query" not in res1.qualifiers, "Error: 'query' should not be in qualifiers"
    assert "employe" not in res1.subjects, "Error: 'employe' should not be in subjects (filtered out as generic)"
    assert "work" in res1.subjects, "Error: 'work' should be in subjects"
    
    # Test case 2: JSON-wrapped question (transport metadata)
    q2 = '{"query": "Can employees work remotely 2 days?"}'
    res2 = preprocess_question(q2)
    print(f"\nInput: {q2}")
    print(f"Subjects: {res2.subjects}")
    
    assert "query" not in res2.subjects, "Error: 'query' should not be in subjects"
    assert "employe" not in res2.subjects, "Error: 'employe' should not be in subjects (filtered out as generic)"
    
    # Test case 3: Prefix-wrapped question
    q3 = "query: Can employees work remotely 2 days?"
    res3 = preprocess_question(q3)
    print(f"\nInput: {q3}")
    print(f"Subjects: {res3.subjects}")
    
    assert "query" not in res3.subjects, "Error: 'query' should not be in subjects"
    assert "employe" not in res3.subjects, "Error: 'employe' should not be in subjects (filtered out as generic)"
    
    print("\nAll regression tests passed successfully!")

if __name__ == "__main__":
    test_preprocessing()

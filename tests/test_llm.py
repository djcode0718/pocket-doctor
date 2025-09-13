# tests/test_llm.py


import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from backend.llm import generate_answer

def test_llm_basic():
    """
    Simple test to check if LLM responds.
    Prints raw response in terminal for debugging.
    """
    query = "What are the side effects of paracetamol?"

    # retrievals must be dict -> list of (record, distance)
    retrievals = {
        "drugs": [("Paracetamol is used for fever and pain relief.", 0.1)],
        "symptoms": [],
        "interactions": []
    }

    response = generate_answer(query, retrievals)

    print("\n[DEBUG] Raw LLM response:")
    print(response)

    # Assert it returns something non-empty
    assert response is not None
    assert isinstance(response, dict) or isinstance(response, str)


import os
import pytest
from backend.core import process_user_query

# Load .env automatically
from dotenv import load_dotenv
load_dotenv()

def test_text_query():
    """Check if backend responds to a plain text query"""
    res = process_user_query("I have fever and body ache for 2 days")
    assert "llm_answer" in res
    assert "summary_card" in res
    print("\nLLM Answer:", res["llm_answer"])
    print("Summary Card:", res["summary_card"])

def test_query_with_image():
    """Check if backend handles OCR + text"""
    sample_img = '/Users/sj/Documents/Pocket_doctor/tests/pill_straps/pic2.jpeg'  # place this file in project root
    if not os.path.exists(sample_img):
        pytest.skip("sample_pill.jpg not found, skipping OCR test")
    
    with open(sample_img, "rb") as f:
        img_bytes = f.read()
    
    res = process_user_query("i have headache, can i use this medicine?", image_bytes=img_bytes)
    assert "llm_answer" in res
    print("\nOCR + LLM Answer:", res["llm_answer"])

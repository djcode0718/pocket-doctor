import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from backend.ocr import extract_text_from_image_bytes
from backend.retriever import Retriever


# ---------- Helper to load retriever ----------
def load_retriever(index_path, jsonl_path, top_k=3):
    r = Retriever(index_path, jsonl_path)
    def _search(query: str):
        return r.search(query, top_k=top_k)
    return _search


# ---------- Tests ----------
def test_pipeline_symptoms_and_drugs():
    """
    1. Extract pill text from image.
    2. Retrieve docs for user query (symptoms).
    3. Retrieve docs for pill OCR (drugs).
    """

    # ===== STEP 1: Load image & OCR =====
    img_path = "tests/pill_straps/pic1.jpeg"  # put any pill strap image here
    with open(img_path, "rb") as f:
        img_bytes = f.read()

    pill_text = extract_text_from_image_bytes(img_bytes)
    print("\n✅ OCR extracted text:")
    print(pill_text)

    # ===== STEP 2: Symptom retrieval =====
    symptoms_index = "indexes/diseases_faiss.index"
    symptoms_jsonl = "data/diseases_faiss_data.jsonl"

    symptom_retriever = load_retriever(symptoms_index, symptoms_jsonl, top_k=3)

    user_query = "I have fever and body ache for 2 days"
    symptom_docs = symptom_retriever(user_query)

    print("\n✅ Retrieved Symptom Docs:")
    for d in symptom_docs:
        print(f"- ID={d.get('id', d.get('doc_id', '?'))} :: "
              f"{d.get('disease','')} "
              f"(Symptoms: {d.get('text','')}) "
              f"(score={d.get('_score')})")

    assert isinstance(symptom_docs, list)

    # ===== STEP 3: Drug retrieval =====
    drugs_index = "indexes/drugs_faiss.index"
    drugs_jsonl = "data/drugs_faiss_data.jsonl"

    drug_retriever = load_retriever(drugs_index, drugs_jsonl, top_k=3)

    drug_docs = drug_retriever(pill_text)

    print("\n✅ Retrieved Drug Docs:")
    for d in drug_docs:
        print(f"- ID={d.get('id', d.get('doc_id', '?'))} :: "
              f"{d.get('drug_name','')} "
              f"(Details: {d.get('text','')}) "
              f"(score={d.get('_score')})")

    assert isinstance(drug_docs, list)


if __name__ == "__main__":
    pytest.main(["-s", __file__])

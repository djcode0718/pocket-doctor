# tests/test_ocr.py

import os
from backend import ocr  # import your backend/ocr.py functions


def test_extract_text_from_image_bytes():
    # Path to a test image (replace with an actual pill image in your repo)
    img_path = "tests/pill_straps/pic1.jpeg"
    assert os.path.exists(img_path), f"❌ Test image not found at {img_path}"

    with open(img_path, "rb") as f:
        img_bytes = f.read()

    text = ocr.extract_text_from_image_bytes(img_bytes)

    print("\n✅ OCR Extracted Text:")
    print(text)

    # Basic sanity check: should return a non-empty string for real pill images
    assert isinstance(text, str)
    assert len(text) > 0


def test_parse_drug_from_text():
    sample_text = "Paracetamol 500mg tablet"
    metadata_files = ["data/drugs_faiss_data.jsonl"]  # adjust path if needed

    result = ocr.parse_drug_from_text(sample_text, metadata_paths=metadata_files)

    print("\n✅ Drug Parsing Result:")
    print(result)

    assert "raw_text" in result
    assert result["raw_text"] == sample_text
    # matched may be None if the drug is not in metadata
    assert "matched" in result

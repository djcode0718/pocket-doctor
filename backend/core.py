# # backend/core.py
# from .ocr import extract_text_from_image
# from .embeddings import get_embedding
# from .retriever import Retriever
# from .llm import generate_answer
# from .formatter import format_for_frontend
# from .utils import join_texts, normalize_text
# import logging
# from typing import Optional, Dict, Any

# logger = logging.getLogger("mediscan.core")

# # Initialize a single retriever instance (loads indexes and data once)
# _retriever = None

# def _get_retriever():
#     global _retriever
#     if _retriever is None:
#         _retriever = Retriever(k=5)
#     return _retriever

# def process_query(user_text: str, image_bytes: Optional[bytes] = None) -> Dict[str, Any]:
#     """
#     Main pipeline:
#       - OCR (if image provided)
#       - Combine texts
#       - Retrieve from FAISS (all indexes)
#       - LLM reasoning (mistral)
#       - format + return
#     Returns dict suitable for frontend display.
#     """
#     user_text = normalize_text(user_text or "")
#     ocr_text = ""
#     if image_bytes:
#         ocr_text = extract_text_from_image(image_bytes)

#     combined_text = join_texts([user_text, ocr_text])
#     logger.info("Combined query text: %s", combined_text)

#     retriever = _get_retriever()
#     retrievals = retriever.search_all(combined_text, k=5)

#     # Send to LLM for final reasoning
#     llm_out = generate_answer(combined_text, retrievals)
#     formatted = format_for_frontend(llm_out, retrievals)
#     return formatted


# # backend/core.py
# import logging
# import tempfile
# from typing import Optional, Dict, Any

# from .ocr import extract_text_from_image_bytes, save_ocr_preview, parse_drug_from_text, ocr_model
# from .embeddings import get_embedding
# from .retriever import Retriever
# from .llm import generate_answer
# from .formatter import format_for_frontend
# from .utils import join_texts, normalize_text

# # Configure logger for debug output
# logger = logging.getLogger("mediscan.core")
# logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(message)s")

# # Initialize a single retriever instance (loads indexes and data once)
# _retriever = None


# def _get_retriever():
#     global _retriever
#     if _retriever is None:
#         logger.debug("Initializing Retriever...")
#         _retriever = Retriever(k=5)
#     return _retriever


# def process_query(user_text: str, image_bytes: Optional[bytes] = None) -> Dict[str, Any]:
#     """
#     Main pipeline:
#       - OCR (if image provided)
#       - Save preview (if image provided)
#       - Combine texts
#       - Retrieve from FAISS (all indexes)
#       - LLM reasoning (mistral)
#       - format + return
#     Returns dict suitable for frontend display.
#     """
#     logger.debug("=== Starting process_query ===")
#     logger.debug("User text input (raw): %s", user_text)

#     user_text = normalize_text(user_text or "")
#     logger.debug("Normalized user text: %s", user_text)

#     ocr_text = ""
#     preview_path = None

#     if image_bytes:
#         logger.debug("Image bytes received, length: %d", len(image_bytes))
#         # OCR → get texts and image
#         try:
#             texts, img = extract_text_from_image_bytes(image_bytes)
#             logger.debug("OCR extracted texts: %s", texts)
#             ocr_text = parse_drug_from_text(texts)
#             logger.debug("Parsed OCR drug text: %s", ocr_text)

#             # Save preview with bounding boxes
#             try:
#                 with tempfile.NamedTemporaryFile(delete=False, suffix="_preview.jpg") as tmp_out:
#                     logger.debug("Running OCR model for preview...")
#                     ocr_result = ocr_model.ocr(img)
#                     logger.debug("OCR result (first item if available): %s", ocr_result[0] if ocr_result else None)
#                     preview_path = save_ocr_preview(img, ocr_result, tmp_out.name)
#                     logger.info("OCR preview saved at: %s", preview_path)
#             except Exception as e:
#                 logger.error("Failed to save OCR preview: %s", e)
#         except Exception as e:
#             logger.error("Error during OCR processing: %s", e)

#     # Combine OCR + user text
#     combined_text = join_texts([user_text, ocr_text])
#     logger.debug("Combined query text: %s", combined_text)

#     # Retrieval
#     retriever = _get_retriever()
#     try:
#         retrievals = retriever.search_all(combined_text, k=5)
#         logger.debug("Retrievals: %s", retrievals)
#     except Exception as e:
#         logger.error("Retriever failed: %s", e)
#         retrievals = {}

#     # LLM reasoning
#     try:
#         llm_out = generate_answer(combined_text, retrievals)
#         logger.debug("LLM raw output: %s", llm_out)
#     except Exception as e:
#         logger.error("LLM generation failed: %s", e)
#         llm_out = {}

#     try:
#         formatted = format_for_frontend(llm_out, retrievals)
#         logger.debug("Formatted output keys: %s", list(formatted.keys()))
#     except Exception as e:
#         logger.error("Formatting failed: %s", e)
#         formatted = {}

#     # Attach OCR preview if available
#     if preview_path:
#         formatted["ocr_preview"] = preview_path
#         logger.debug("Attached OCR preview path to output.")

#     logger.debug("=== Finished process_query ===")
#     return formatted



# backend/core.py
import logging
import tempfile
from typing import Optional, Dict, Any

from .ocr import extract_text_from_image_bytes, save_ocr_preview, parse_drug_from_text
from .embeddings import get_embedding
from .retriever import Retriever
from .llm import generate_answer
from .formatter import format_for_frontend
from .utils import join_texts, normalize_text

# Configure logger for debug output
logger = logging.getLogger("mediscan.core")
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(message)s")

# Initialize a single retriever instance (loads indexes and data once)
_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        logger.debug("Initializing Retriever...")
        _retriever = Retriever(k=5)
    return _retriever


def process_query(user_text: str, image_bytes: Optional[bytes] = None) -> Dict[str, Any]:
    """
    Main pipeline:
      - OCR (if image provided)
      - Save preview (if image provided)
      - Combine texts
      - Retrieve from FAISS (all indexes)
      - LLM reasoning (mistral)
      - format + return
    Returns dict suitable for frontend display.
    """
    logger.debug("=== Starting process_query ===")
    logger.debug("User text input (raw): %s", user_text)

    user_text = normalize_text(user_text or "")
    logger.debug("Normalized user text: %s", user_text)

    ocr_text = ""
    preview_path = None

    if image_bytes:
        logger.debug("Image bytes received, length: %d", len(image_bytes))
        # OCR → get texts and image
        try:
            texts, img, ocr_result = extract_text_from_image_bytes(image_bytes)
            logger.debug("OCR extracted texts: %s", texts)
            ocr_text = parse_drug_from_text(texts)
            logger.debug("Parsed OCR drug text: %s", ocr_text)

            # Save preview with bounding boxes
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix="_preview.jpg", dir="previews") as tmp_out:
                    preview_path = save_ocr_preview(img, ocr_result, tmp_out.name)
                    logger.info("OCR preview saved at: %s", preview_path)
            except Exception as e:
                logger.error("Failed to save OCR preview: %s", e)
        except Exception as e:
            logger.error("Error during OCR processing: %s", e)

    # Combine OCR + user text
    combined_text = join_texts([user_text, ocr_text])
    logger.debug("Combined query text: %s", combined_text)

    # Retrieval
    retriever = _get_retriever()
    try:
        retrievals = retriever.search_all(combined_text, k=5)
        logger.debug("Retrievals: %s", retrievals)
    except Exception as e:
        logger.error("Retriever failed: %s", e)
        retrievals = {}

    # LLM reasoning
    try:
        llm_out = generate_answer(combined_text, retrievals)
        logger.debug("LLM raw output: %s", llm_out)
    except Exception as e:
        logger.error("LLM generation failed: %s", e)
        llm_out = {}

    try:
        formatted = format_for_frontend(llm_out, retrievals)
        logger.debug("Formatted output keys: %s", list(formatted.keys()))
    except Exception as e:
        logger.error("Formatting failed: %s", e)
        formatted = {}

    # Attach OCR preview path only in debug, not for frontend
    if preview_path:
        logger.debug("OCR preview stored locally at: %s", preview_path)

    logger.debug("=== Finished process_query ===")
    return formatted

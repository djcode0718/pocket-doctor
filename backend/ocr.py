# # backend/ocr.py
# from paddleocr import PaddleOCR
# import cv2
# import numpy as np
# from PIL import Image
# import io
# from typing import Union, List
# from .utils import normalize_text
# import logging

# logger = logging.getLogger("mediscan.ocr")

# # Initialize PaddleOCR once (reuse across calls)
# # Note: adjust model paths or args if you used special config
# ocr_client = PaddleOCR(use_textline_orientation=True, lang='en')

# def _read_image_from_bytes(bytes_data: bytes) -> np.ndarray:
#     """Return RGB numpy image from bytes."""
#     image = Image.open(io.BytesIO(bytes_data)).convert("RGB")
#     arr = np.array(image)
#     return arr

# def extract_text_from_image(path_or_bytes: Union[str, bytes]) -> str:
#     """
#     Extract text lines from an image (path or bytes).
#     Returns concatenated text (one-line) separated by ' | '.
#     """
#     try:
#         if isinstance(path_or_bytes, (bytes, bytearray)):
#             img_arr = _read_image_from_bytes(path_or_bytes)
#         else:
#             # assume path
#             img = Image.open(path_or_bytes).convert("RGB")
#             img_arr = np.array(img)
#     except Exception as e:
#         logger.exception("Failed to load image for OCR: %s", e)
#         return ""

#     # PaddleOCR expects a file path or numpy array depending on version; we use predict on numpy
#     try:
#         results = ocr_client.ocr(img_arr, cls=True, det=True, rec=True)
#         # results is list of (box, (text, confidence)) or structure like [{'dt_polys':..., 'rec_texts':...}]
#         # Normalize different return shapes: convert to a plain list of strings
#         lines = []
#         # If Paddle returns nested structure
#         if isinstance(results, list) and results and isinstance(results[0], list):
#             for row in results:
#                 # row: [[box], (text, prob)]
#                 for item in row:
#                     if isinstance(item, tuple) and len(item) >= 1:
#                         lines.append(item[0])
#         else:
#             # Try to fall back to common mapping style
#             try:
#                 # e.g., results = [{'dt_polys':..., 'rec_texts': [...]}]
#                 for r in results:
#                     if isinstance(r, dict) and 'rec_texts' in r:
#                         lines.extend(r.get('rec_texts') or [])
#             except Exception:
#                 pass

#         # Clean lines and join
#         lines = [normalize_text(l) for l in lines if l and l.strip()]
#         return " | ".join(lines)
#     except Exception as e:
#         logger.exception("OCR failure: %s", e)
#         return ""


# from paddleocr import PaddleOCR
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# from pathlib import Path
# from typing import List, Tuple

# # Initialize OCR once (global, expensive)
# ocr_model = PaddleOCR(use_textline_orientation=True, lang='en')


# def extract_text_from_image_bytes(image_bytes: bytes) -> Tuple[List[str], np.ndarray]:
#     """
#     Run OCR on uploaded image bytes.
#     Returns:
#         - extracted text (list of strings)
#         - original image (as np.ndarray, RGB)
#     """
#     # Convert bytes → np array → OpenCV image
#     np_arr = np.frombuffer(image_bytes, np.uint8)
#     image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#     image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#     # Run OCR
#     result = ocr_model.ocr(image_rgb)

#     extracted_texts = []
#     if result and len(result[0]) > 0:
#         for res in result[0]:
#             text, confidence = res[1][0], res[1][1]
#             if confidence > 0.5:  # filter low confidence
#                 extracted_texts.append(text)

#     return extracted_texts, image_rgb


# def save_ocr_preview(image: np.ndarray, ocr_result, save_path: str) -> str:
#     """
#     Draw bounding boxes + text on image and save preview.
#     Args:
#         image: np.ndarray (RGB)
#         ocr_result: result from ocr_model.ocr()
#         save_path: where to save output image
#     Returns:
#         path to saved preview image
#     """
#     draw_img = image.copy()

#     if ocr_result and len(ocr_result[0]) > 0:
#         for res in ocr_result[0]:
#             try:
#                 box, (text, confidence) = res[0], res[1]
#                 pts = np.array(box).astype(np.int32).reshape((-1, 1, 2))

#                 # Draw polygon
#                 cv2.polylines(draw_img, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

#                 # Safely place text
#                 if pts.shape[0] > 0:
#                     x, y = pts[0, 0]
#                     cv2.putText(
#                         draw_img,
#                         text,
#                         (int(x), int(y)),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.5,
#                         (0, 255, 0),
#                         1,
#                         cv2.LINE_AA,
#                     )
#             except Exception as e:
#                 # Skip bad OCR results instead of crashing
#                 print(f"[WARN] Skipping invalid OCR result: {e}")

#     # Ensure save directory exists
#     Path(save_path).parent.mkdir(parents=True, exist_ok=True)

#     # Save
#     cv2.imwrite(save_path, cv2.cvtColor(draw_img, cv2.COLOR_RGB2BGR))
#     return save_path


# def parse_drug_from_text(texts: List[str]) -> str:
#     """
#     Heuristic: extract probable drug names from OCR text.
#     For now just concatenate, later we can match with drug dict.
#     """
#     return " ".join(texts)


# # Optional: quick standalone test
# # if __name__ == "__main__":
# #     img_path = "/Users/sj/Downloads/WhatsApp Image 2025-09-07 at 14.18.15 (1).jpeg"
# #     save_path = "ocr_preview.jpg"

# #     # Load file
# #     with open(img_path, "rb") as f:
# #         img_bytes = f.read()

# #     texts, img = extract_text_from_image_bytes(img_bytes)
# #     print("===== Extracted Text =====")
# #     for t in texts:
# #         print(t)

# #     result = ocr_model.ocr(img)
# #     out_path = save_ocr_preview(img, result, save_path)
# #     print(f"Preview saved at {out_path}")

# #     # Show inline preview if desired
# #     plt.imshow(cv2.cvtColor(cv2.imread(out_path), cv2.COLOR_BGR2RGB))
# #     plt.axis("off")
# #     plt.show()


from paddleocr import PaddleOCR
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

# Initialize OCR once (global, expensive)
ocr_model = PaddleOCR(use_textline_orientation=True, lang='en')


def extract_text_from_image_bytes(image_bytes: bytes) -> Tuple[List[str], np.ndarray, list]:
    """
    Run OCR on uploaded image bytes.
    Returns:
        - extracted text (list of strings)
        - original image (as np.ndarray, RGB)
        - raw OCR result (for bounding boxes)
    """
    # Convert bytes → np array → OpenCV image
    np_arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Run OCR
    result = ocr_model.ocr(image_rgb)

    extracted_texts = []
    if result and len(result[0]) > 0:
        for res in result[0]:
            text, confidence = res[1][0], res[1][1]
            if confidence > 0.5:  # filter low confidence
                extracted_texts.append(text)

    return extracted_texts, image_rgb, result


def save_ocr_preview(image: np.ndarray, ocr_result, save_path: str) -> str:
    """
    Draw bounding boxes + text on image and save preview.
    Args:
        image: np.ndarray (RGB)
        ocr_result: result from ocr_model.ocr()
        save_path: where to save output image
    Returns:
        path to saved preview image
    """
    draw_img = image.copy()

    if ocr_result and len(ocr_result[0]) > 0:
        for res in ocr_result[0]:
            try:
                box, (text, confidence) = res[0], res[1]
                pts = np.array(box).astype(np.int32).reshape((-1, 1, 2))

                # Draw polygon
                cv2.polylines(draw_img, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

                # Safely place text
                if pts.shape[0] > 0:
                    x, y = pts[0, 0]
                    cv2.putText(
                        draw_img,
                        text,
                        (int(x), int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
            except Exception as e:
                print(f"[WARN] Skipping invalid OCR result: {e}")

    # Ensure save directory exists
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # Save
    cv2.imwrite(save_path, cv2.cvtColor(draw_img, cv2.COLOR_RGB2BGR))
    return save_path


def parse_drug_from_text(texts: List[str]) -> str:
    """
    Heuristic: extract probable drug names from OCR text.
    For now just concatenate, later we can match with drug dict.
    """
    return " ".join(texts)

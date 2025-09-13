# backend/formatter.py
from typing import Dict, Any
import json

def format_for_frontend(llm_result: Dict[str, Any], retrievals: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare final response payload for the frontend.
    Contains: readable_text, structured_json, raw_model_text, retrieved_context (some items).
    """
    out = {
        "readable": llm_result.get("human", ""),
        "structured": llm_result.get("structured", {}),
        "raw_model": llm_result.get("raw_model_text", ""),
        "retrieved": {
            k: [r for r, d in retrievals.get(k, [])][:5] for k in retrievals.keys()
        }
    }
    return out

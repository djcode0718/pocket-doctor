# backend/llm.py
from ollama import Client
import logging
import json
from typing import Dict, Any, List

logger = logging.getLogger("mediscan.llm")

MODEL_NAME = "mistral"  # change if your Ollama model has a different name

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = Client()
    return _client

SYSTEM_PROMPT = """
You are MediScanAI — a medically-oriented assistant. Use the provided retrieval context strictly as factual grounding.
Respond in two parts separated by a line '---JSON-RESPONSE---':
1) A compact human-readable explanation (3-6 sentences).
2) A JSON object (valid JSON only) that contains keys:
   - diagnosis_candidates: [{disease: str, score: float, supporting_symptoms: [str]}]
   - normalized_drugs: [{name: str, matched_from: str}]
   - detailed_drugs: [{brand_name, generic_name, dosage_hint, adverse_reactions_summary}]
   - safety_alerts: [str]
   - reasoning: str

Do not hallucinate facts not present in the retrieval context; if information is missing, state so clearly in the JSON.
Keep JSON parseable (no trailing commas).
"""

def generate_answer(
    query: str,
    retrievals: Dict[str, List[Any]],
    max_tokens: int = 512,
    temperature: float = 0.0
) -> Dict[str, Any]:
    """
    Ask Mistral (via Ollama) to produce a structured result given query and retrievals.
    retrievals: dict with keys 'drug_dict','drugs','diseases' and their lists of (record, distance)
    """
    client = _get_client()

    # Build a compact context string for the LLM
    ctx_lines = []
    for k, items in retrievals.items():
        ctx_lines.append(f"--- {k.upper()} TOP {len(items)} ---")
        for rec, dist in items:
            ctx_lines.append(
                f"id_or_key: {getattr(rec, 'get', lambda key, default=None: default)('id','unknown') if isinstance(rec, dict) else 'unknown'} | dist: {dist}"
            )
            ctx_lines.append(json.dumps(rec, ensure_ascii=False) if rec is not None else "null")
    context = "\n".join(ctx_lines)

    prompt = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nUSER QUERY:\n{query}\n\nAnswer now."

    try:
        resp = client.generate(
            model=MODEL_NAME,
            prompt=prompt,
            options={
                "temperature": temperature,
                "num_predict": max_tokens,  # replaces max_tokens
            }
        )
        # resp should be a dict with "response"
        text = resp.get("response") if isinstance(resp, dict) else str(resp)
        if not text:
            text = str(resp)
    except Exception as e:
        logger.exception("LLM generation failed: %s", e)
        raise

    # Split on the sentinel
    parts = text.split("---JSON-RESPONSE---")
    human = parts[0].strip() if parts else ""
    json_part = parts[1].strip() if len(parts) > 1 else ""

    # Try to parse JSON
    structured = {}
    try:
        structured = json.loads(json_part) if json_part else {}
    except Exception:
        # If parsing fails, put the raw json_part into reasoning field
        structured = {"parse_error": True, "raw": json_part, "reasoning_text": text}

    return {
        "human": human,
        "structured": structured,
        "raw_model_text": text
    }

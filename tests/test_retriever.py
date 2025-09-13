# tests/test_retriever.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import logging
from backend.retriever import Retriever

# Setup logging to see warnings and debug output on console
logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)s: %(message)s"
)

def format_entry(index_name, rec):
    """
    Pick a human-readable field depending on which index the record came from.
    """
    if index_name == "drug_dict":
        return rec.get("drug_name", "???")

    elif index_name == "drugs":
        # Prefer brand name, else generic, else substance list
        return rec.get("brand_name") or rec.get("generic_name") or ", ".join(rec.get("substance_name", [])) or "???"

    elif index_name == "diseases":
        chunk = rec.get("chunk", {})
        return chunk.get("disease", "???")

    return "???"

def main():
    retriever = Retriever(k=5)

    # Try a few sample queries
    test_queries = [
        "diabetes",
        "paracetamol",
        "covid",
        "unknown medicine xyz"
    ]

    for q in test_queries:
        print("\n============================")
        print(f"🔍 Query: {q}")
        results = retriever.search_all(q)
        for index_name, matches in results.items():
            print(f"\nIndex: {index_name}")
            if not matches:
                print("  ⚠️ No matches found")
            else:
                for rec, dist in matches:
                    pretty = format_entry(index_name, rec)
                    print(f"  • {pretty}  (score={dist:.4f})")

if __name__ == "__main__":
    main()

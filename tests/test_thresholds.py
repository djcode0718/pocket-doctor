# tests/test_thresholds.py

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import logging
from backend.retriever import Retriever

logging.basicConfig(level=logging.INFO)

def test_thresholds():
    retriever = Retriever(k=5)
    queries = [
        "diabetes",
        "paracetamol",
        "covid",
        "unknown medicine xyz"
    ]
    
    thresholds = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0]

    for query in queries:
        print(f"\n=== Query: {query} ===")
        best_threshold = None
        max_matches = -1

        # 🔹 Add this debug snippet here
        results = retriever.search_all(query_text=query, k=5)
        for idx_name, hits in results.items():
            print(f"Index: {idx_name} | Hits: {hits}")

        for th in thresholds:
            results = retriever.search_all(query_text=query, k=5)
            total_matches = 0

            print(f"\nThreshold: {th:<5}")
            for idx_name, hits in results.items():
                filtered_hits = []
                if hits:
                    for item in hits:
                        if isinstance(item, tuple) and len(item) == 2:
                            rec, dist = item
                            if dist <= th:
                                filtered_hits.append((rec, dist))
                total_matches += len(filtered_hits)

                if filtered_hits:
                    print(f"  Index: {idx_name}")
                    for rec, dist in filtered_hits:
                        if rec is None:
                            name = None
                        elif 'drug_name' in rec:
                            name = rec['drug_name']
                        elif 'disease_name' in rec:
                            name = rec['disease_name']
                        else:
                            name = str(rec)
                        print(f"    {name} (dist={dist:.4f})")

            print(f"  Total Matches: {total_matches}")

            if total_matches > max_matches:
                max_matches = total_matches
                best_threshold = th

        print(f"💡 Best threshold for query '{query}': {best_threshold} (matches: {max_matches})")
        print("-" * 40)

if __name__ == "__main__":
    test_thresholds()

# backend/retriever.py
import faiss
import json
import os
import numpy as np
from typing import List, Dict, Any, Tuple
from .embeddings import get_embedding
import logging

logger = logging.getLogger("mediscan.retriever")

# Paths (adjust root if needed)
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE, "data")
INDEX_DIR = os.path.join(BASE, "indexes")

INDEX_FILES = {
    "diseases": os.path.join(INDEX_DIR, "diseases_faiss.index"),
    "drugs": os.path.join(INDEX_DIR, "drugs_faiss.index"),
    "drug_dict": os.path.join(INDEX_DIR, "drug_dict_faiss.index"),
}

JSONL_FILES = {
    "diseases": os.path.join(DATA_DIR, "diseases_faiss_data.jsonl"),
    "drugs": os.path.join(DATA_DIR, "drugs_faiss_data.jsonl"),
    "drug_dict": os.path.join(DATA_DIR, "drug_dict_faiss_data.jsonl"),
}

class Retriever:
    def __init__(self, k: int = 5):
        self.k = k
        self.indexes = {}   # name -> faiss index
        self.data = {}      # name -> list of json entries
        self._load_all()

    def _load_index(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index missing: {path}")
        idx = faiss.read_index(path)
        return idx

    def _load_jsonl(self, path: str) -> List[dict]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"JSONL data missing: {path}")
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    # try to repair small issues
                    try:
                        # naive fallback
                        items.append(eval(line))
                    except Exception:
                        logger.exception("Bad jsonl line in %s: %s", path, line[:200])
        return items

    def _load_all(self):
        for name, idx_path in INDEX_FILES.items():
            try:
                self.indexes[name] = self._load_index(idx_path)
            except Exception as e:
                logger.warning("Could not load index %s: %s", idx_path, e)
                self.indexes[name] = None
        for name, data_path in JSONL_FILES.items():
            try:
                self.data[name] = self._load_jsonl(data_path)
            except Exception as e:
                logger.warning("Could not load jsonl %s: %s", data_path, e)
                self.data[name] = []

    def search_index(self, index_name: str, query_text: str, k: int = None) -> List[Tuple[dict, float]]:
        """
        Search one named index and return list of (record, distance).
        """
        if k is None:
            k = self.k
        idx = self.indexes.get(index_name)
        if idx is None:
            return []
        emb = get_embedding(query_text).astype("float32").reshape(1, -1)
        try:
            distances, indices = idx.search(emb, k)
        except Exception as e:
            # sometimes embedding dimension mismatches index dim
            logger.exception("FAISS search failed: %s", e)
            raise

        out = []
        for dist, rowid in zip(distances[0], indices[0]):
            # If FAISS returns -1 for no result, skip
            if rowid < 0:
                continue
            try:
                rec = self.data.get(index_name, [])[rowid]
            except Exception:
                rec = None
            out.append((rec, float(dist)))
        return out

    def search_all(self, query_text: str, k: int = None) -> Dict[str, List[Tuple[dict, float]]]:
        """
        Search across all indexes with the same embedding and return dict of results.
        """
        if k is None:
            k = self.k
        results = {}
        for name in ["drug_dict", "drugs", "diseases"]:
            results[name] = self.search_index(name, query_text, k)
        return results


# # backend/retriever.py
# import faiss
# import json
# import os
# import numpy as np
# from typing import List, Dict, Any, Tuple
# from .embeddings import get_embedding
# import logging

# logger = logging.getLogger("mediscan.retriever")

# # Paths (adjust root if needed)
# BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# DATA_DIR = os.path.join(BASE, "data")
# INDEX_DIR = os.path.join(BASE, "indexes")

# INDEX_FILES = {
#     "diseases": os.path.join(INDEX_DIR, "diseases_faiss.index"),
#     "drugs": os.path.join(INDEX_DIR, "drugs_faiss.index"),
#     "drug_dict": os.path.join(INDEX_DIR, "drug_dict_faiss.index"),
# }

# JSONL_FILES = {
#     "diseases": os.path.join(DATA_DIR, "diseases_faiss_data.jsonl"),
#     "drugs": os.path.join(DATA_DIR, "drugs_faiss_data.jsonl"),
#     "drug_dict": os.path.join(DATA_DIR, "drug_dict_faiss_data.jsonl"),
# }

# class Retriever:
#     def __init__(self, k: int = 5):
#         self.k = k
#         self.indexes = {}   # name -> faiss index
#         self.data = {}      # name -> list of json entries
#         self._load_all()

#     def _load_index(self, path: str):
#         if not os.path.exists(path):
#             raise FileNotFoundError(f"FAISS index missing: {path}")
#         idx = faiss.read_index(path)
#         return idx

#     def _load_jsonl(self, path: str) -> List[dict]:
#         if not os.path.exists(path):
#             raise FileNotFoundError(f"JSONL data missing: {path}")
#         items = []
#         with open(path, "r", encoding="utf-8") as f:
#             for line in f:
#                 line = line.strip()
#                 if not line:
#                     continue
#                 try:
#                     items.append(json.loads(line))
#                 except json.JSONDecodeError:
#                     # try to repair small issues
#                     try:
#                         # naive fallback
#                         items.append(eval(line))
#                     except Exception:
#                         logger.exception("Bad jsonl line in %s: %s", path, line[:200])
#         return items

#     def _load_all(self):
#         for name, idx_path in INDEX_FILES.items():
#             try:
#                 self.indexes[name] = self._load_index(idx_path)
#                 logger.info(f"✅ Loaded index '{name}' from {idx_path}")
#             except Exception as e:
#                 logger.warning("Could not load index %s: %s", idx_path, e)
#                 self.indexes[name] = None
#         for name, data_path in JSONL_FILES.items():
#             try:
#                 self.data[name] = self._load_jsonl(data_path)
#                 logger.info(f"✅ Loaded JSONL for '{name}' with {len(self.data[name])} entries")
#             except Exception as e:
#                 logger.warning("Could not load jsonl %s: %s", data_path, e)
#                 self.data[name] = []

#     # def search_index(self, index_name: str, query_text: str, k: int = None) -> List[Tuple[dict, float]]:
#     #     """
#     #     Search one named index and return list of (record, distance).
#     #     Logs when no valid matches are found.
#     #     """
#     #     if k is None:
#     #         k = self.k
#     #     idx = self.indexes.get(index_name)
#     #     if idx is None:
#     #         logger.warning(f"Index '{index_name}' not loaded.")
#     #         return []

#     #     emb = get_embedding(query_text).astype("float32").reshape(1, -1)
#     #     try:
#     #         distances, indices = idx.search(emb, k)
#     #     except Exception as e:
#     #         # sometimes embedding dimension mismatches index dim
#     #         logger.exception("FAISS search failed: %s", e)
#     #         raise

#     #     out = []
#     #     valid_count = 0
#     #     for dist, rowid in zip(distances[0], indices[0]):
#     #         # If FAISS returns -1 for no result, skip
#     #         if rowid < 0:
#     #             continue
#     #         valid_count += 1
#     #         try:
#     #             rec = self.data.get(index_name, [])[rowid]
#     #         except Exception:
#     #             rec = None
#     #         out.append((rec, float(dist)))

#     #     if valid_count == 0:
#     #         logger.warning(f"⚠️ No matches found in index '{index_name}' for query: '{query_text}'")
#     #     else:
#     #         logger.debug(
#     #             f"Found {valid_count} matches in index '{index_name}' for query '{query_text}'"
#     #         )

#     #     return out

#     def search_index(self, index_name: str, query_text: str, k: int = None, threshold: float = 0.7) -> List[Tuple[dict, float]]:
#         """
#         Search one named index and return list of (record, distance).
#         Only returns results where distance < threshold.
#         Logs when no valid matches are found.
#         """
#         if k is None:
#             k = self.k
#         idx = self.indexes.get(index_name)
#         if idx is None:
#             logger.warning(f"Index '{index_name}' not loaded.")
#             return []

#         emb = get_embedding(query_text).astype("float32").reshape(1, -1)
#         try:
#             distances, indices = idx.search(emb, k)
#         except Exception as e:
#             logger.exception("FAISS search failed: %s", e)
#             raise

#         out = []
#         valid_count = 0
#         for dist, rowid in zip(distances[0], indices[0]):
#             if rowid < 0 or dist > threshold:  # ✅ filter by threshold
#                 continue
#             valid_count += 1
#             try:
#                 rec = self.data.get(index_name, [])[rowid]
#             except Exception:
#                 rec = None
#             out.append((rec, float(dist)))

#         if valid_count == 0:
#             logger.warning(f"⚠️ No matches found in index '{index_name}' for query: '{query_text}'")
#         else:
#             logger.debug(
#                 f"Found {valid_count} matches in index '{index_name}' for query '{query_text}'"
#             )

#         return out


#     def search_all(self, query_text: str, k: int = None) -> Dict[str, List[Tuple[dict, float]]]:
#         """
#         Search across all indexes with the same embedding and return dict of results.
#         """
#         if k is None:
#             k = self.k
#         results = {}
#         for name in ["drug_dict", "drugs", "diseases"]:
#             results[name] = self.search_index(name, query_text, k)
#         return results


# # backend/retriever.py
# import faiss
# import json
# import os
# import numpy as np
# from typing import List, Dict, Tuple
# from .embeddings import get_embedding
# import logging

# logger = logging.getLogger("mediscan.retriever")

# # Paths (adjust root if needed)
# BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# DATA_DIR = os.path.join(BASE, "data")
# INDEX_DIR = os.path.join(BASE, "indexes")

# INDEX_FILES = {
#     "diseases": os.path.join(INDEX_DIR, "diseases_faiss.index"),
#     "drugs": os.path.join(INDEX_DIR, "drugs_faiss.index"),
#     "drug_dict": os.path.join(INDEX_DIR, "drug_dict_faiss.index"),
# }

# JSONL_FILES = {
#     "diseases": os.path.join(DATA_DIR, "diseases_faiss_data.jsonl"),
#     "drugs": os.path.join(DATA_DIR, "drugs_faiss_data.jsonl"),
#     "drug_dict": os.path.join(DATA_DIR, "drug_dict_faiss_data.jsonl"),
# }

# class Retriever:
#     def __init__(self, k: int = 5):
#         self.k = k
#         self.indexes = {}   # name -> faiss index
#         self.data = {}      # name -> list of json entries
#         self._load_all()

#     def _load_index(self, path: str):
#         if not os.path.exists(path):
#             raise FileNotFoundError(f"FAISS index missing: {path}")
#         idx = faiss.read_index(path)
#         return idx

#     def _load_jsonl(self, path: str) -> List[dict]:
#         if not os.path.exists(path):
#             raise FileNotFoundError(f"JSONL data missing: {path}")
#         items = []
#         with open(path, "r", encoding="utf-8") as f:
#             for line in f:
#                 line = line.strip()
#                 if not line:
#                     continue
#                 try:
#                     items.append(json.loads(line))
#                 except json.JSONDecodeError:
#                     try:
#                         items.append(eval(line))
#                     except Exception:
#                         logger.exception("Bad jsonl line in %s: %s", path, line[:200])
#         return items

#     def _load_all(self):
#         for name, idx_path in INDEX_FILES.items():
#             try:
#                 self.indexes[name] = self._load_index(idx_path)
#                 logger.info(f"✅ Loaded index '{name}' from {idx_path}")
#             except Exception as e:
#                 logger.warning("Could not load index %s: %s", idx_path, e)
#                 self.indexes[name] = None
#         for name, data_path in JSONL_FILES.items():
#             try:
#                 self.data[name] = self._load_jsonl(data_path)
#                 logger.info(f"✅ Loaded JSONL for '{name}' with {len(self.data[name])} entries")
#             except Exception as e:
#                 logger.warning("Could not load jsonl %s: %s", data_path, e)
#                 self.data[name] = []

#     def search_index(
#         self,
#         index_name: str,
#         query_text: str,
#         k: int = None,
#         threshold: float = 15.0,   # default for dim 384
#         soft_threshold: float = None  # optional, mark low-confidence
#     ) -> List[Tuple[dict, float, bool]]:
#         """
#         Search one index and return list of (record, distance, low_confidence_flag).
#         Only returns results with distance <= threshold.
#         If soft_threshold is given, flags results with distance > soft_threshold.
#         """
#         if k is None:
#             k = self.k
#         idx = self.indexes.get(index_name)
#         if idx is None:
#             logger.warning(f"Index '{index_name}' not loaded.")
#             return []

#         emb = get_embedding(query_text).astype("float32").reshape(1, -1)
#         try:
#             distances, indices = idx.search(emb, k)
#         except Exception as e:
#             logger.exception("FAISS search failed: %s", e)
#             raise

#         out = []
#         valid_count = 0
#         for dist, rowid in zip(distances[0], indices[0]):
#             if rowid < 0 or dist > threshold:
#                 continue
#             valid_count += 1
#             try:
#                 rec = self.data.get(index_name, [])[rowid]
#             except Exception:
#                 rec = None
#             low_conf = soft_threshold is not None and dist > soft_threshold
#             out.append((rec, float(dist), low_conf))

#         if valid_count == 0:
#             logger.warning(f"⚠️ No matches found in index '{index_name}' for query: '{query_text}'")
#         else:
#             logger.debug(
#                 f"Found {valid_count} matches in index '{index_name}' for query '{query_text}'"
#             )

#         return out

#     def search_all(
#         self,
#         query_text: str,
#         k: int = None,
#         threshold: float = 15.0,
#         soft_threshold: float = None
#     ) -> Dict[str, List[Tuple[dict, float, bool]]]:
#         """
#         Search across all indexes and return dict of results.
#         """
#         if k is None:
#             k = self.k
#         results = {}
#         for name in ["drug_dict", "drugs", "diseases"]:
#             results[name] = self.search_index(query_text=query_text, index_name=name,
#                                               k=k, threshold=threshold,
#                                               soft_threshold=soft_threshold)
#         return results



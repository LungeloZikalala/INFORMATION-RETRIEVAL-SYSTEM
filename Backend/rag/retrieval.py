import json
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


class Retriever:
    def __init__(self,
                 index_path=None,
                 documents_path=None,
                 model_path="C:\\Users\\Asande Zikalala\\Downloads\\Models\\Transformers\\sentence-transformers\\distiluse-base-multilingual-cased-v2-Third"):

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        self.index_path = index_path or os.path.join(base_dir, 'data', 'index.faiss')
        self.documents_path = documents_path or os.path.join(base_dir, 'data', 'documents_txt')

        # ✅ Load your fine-tuned SentenceTransformer from local path
        self.model = SentenceTransformer(model_path)
        print(f"Loaded SentenceTransformer model from {model_path}")

        try:
            self.index = faiss.read_index(self.index_path)
            print(f"FAISS index loaded from {self.index_path}")
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
            self.index = None

        self.documents = self._load_documents()

    def _load_documents(self):
        docs = []
        try:
            if os.path.isdir(self.documents_path):
                for filename in os.listdir(self.documents_path):
                    if filename.endswith(".txt"):
                        file_path = os.path.join(self.documents_path, filename)
                        with open(file_path, 'r', encoding='utf-8') as f:
                            docs.append(f.read())
                print(f"Loaded {len(docs)} documents from directory {self.documents_path}")
            else:
                with open(self.documents_path, "r", encoding="utf-8") as f:
                    docs = json.load(f)
                print(f"Loaded {len(docs)} documents from {self.documents_path}")
        except Exception as e:
            print(f"Error loading documents: {e}")
        return docs

    def retrieve(self, query, top_k=3):
        if self.index is None:
            print("FAISS index not loaded, cannot retrieve documents.")
            return []

        # Optional: truncate query if too long
        query = query[:512]

        # Encode and normalize
        query_vec = self.model.encode([query])
        query_vec = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)

        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for idx in indices[0]:
            if idx == -1 or idx >= len(self.documents):
                continue
            results.append(self.documents[idx])
        return results

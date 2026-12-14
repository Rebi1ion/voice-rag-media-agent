import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DB_DIR = "data/processed/chroma_db"
COLLECTION_NAME = "university_discipline"


class LectureRetriever:
    def __init__(self):
        self.embedder = SentenceTransformer("intfloat/multilingual-e5-small")
        self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def search(self, query: str, top_k: int = 3) -> dict:
        if self.collection.count() == 0:
            return {
                "lecture": "База знаний пуста (загрузите PDF)",
                "page": 1,
                "quote": "Конспекты ещё не проиндексированы, используется общий контекст.",
                "full_context": query,
            }

        query_embedding = self.embedder.encode([f"query: {query}"], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k, include=["documents", "metadatas"])

        if not results["documents"] or not results["documents"][0]:
            return {
                "lecture": "База знаний дисциплины",
                "page": 1,
                "quote": "Точное совпадение в конспектах не найдено.",
                "full_context": query,
            }

        best_doc = results["documents"][0][0]
        best_meta = results["metadatas"][0][0]
        combined_context = "\n---\n".join(results["documents"][0])

        return {
            "lecture": best_meta.get("lecture", "Лекция"),
            "page": best_meta.get("page", 1),
            "quote": best_doc[:280] + ("..." if len(best_doc) > 280 else ""),
            "full_context": combined_context,
        }

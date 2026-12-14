import os
import glob
import fitz
import chromadb
from sentence_transformers import SentenceTransformer

RAW_LECTURES_DIR = "data/raw_lectures"
CHROMA_DB_DIR = "data/processed/chroma_db"
COLLECTION_NAME = "university_discipline"


def chunk_text(text: str, chunk_size: int = 600) -> list[str]:
    words = text.split()
    chunks = []
    current_chunk = []
    current_len = 0

    for word in words:
        current_chunk.append(word)
        current_len += len(word) + 1
        if current_len >= chunk_size:
            chunks.append(" ".join(current_chunk))
            overlap_words = current_chunk[-15:] if len(current_chunk) > 15 else []
            current_chunk = list(overlap_words)
            current_len = sum(len(w) + 1 for w in current_chunk)

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def ingest_lectures():
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    pdf_files = glob.glob(os.path.join(RAW_LECTURES_DIR, "*.pdf"))

    if not pdf_files:
        print(f"Положите PDF-лекции в папку {RAW_LECTURES_DIR} и запустите скрипт снова.")
        return

    embedder = SentenceTransformer("intfloat/multilingual-e5-small")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    documents, metadatas, ids = [], [], []
    doc_counter = 0

    for pdf_path in pdf_files:
        lecture_name = os.path.splitext(os.path.basename(pdf_path))[0]
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text").strip()
            if len(raw_text) < 50:
                continue
            for chunk in chunk_text(raw_text):
                documents.append(chunk)
                metadatas.append({"lecture": lecture_name, "page": page_num})
                ids.append(f"doc_{doc_counter}")
                doc_counter += 1

    if not documents:
        print("Текст не найден в PDF.")
        return

    embeddings = embedder.encode([f"passage: {d}" for d in documents], normalize_embeddings=True).tolist()
    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    print(f"Готово! Сохранено {len(documents)} фрагментов из {len(pdf_files)} лекций.")


if __name__ == "__main__":
    ingest_lectures()

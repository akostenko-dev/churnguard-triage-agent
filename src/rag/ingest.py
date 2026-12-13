from pathlib import Path
import chromadb
import yaml
from sentence_transformers import SentenceTransformer


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Split text into smaller child chunks using a sliding window
def chunking(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    clean_text = text.strip()
    if not clean_text:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(clean_text), step):
        piece = clean_text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
    return chunks


def create_embedding(texts: list[str], model_name: str) -> list[list[float]]:
    embedder = SentenceTransformer(model_name)
    return embedder.encode(texts, normalize_embeddings=True).tolist()


def build_index(config_path: str = "configs/config.yaml") -> None:
    cfg = load_config(config_path)
    kb_dir = Path(cfg["paths"]["knowledge_base_dir"])
    chroma_dir = Path(cfg["paths"]["chroma_dir"])
    rag_cfg = cfg["rag"]

    md_files = sorted(kb_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {kb_dir}")

    ids: list[str] = []
    child_documents: list[str] = []
    metadatas: list[dict] = []

    for md_file in md_files:
        parent_text = md_file.read_text(encoding="utf-8").strip()
        file_chunks = chunking(
            text=parent_text,
            chunk_size=rag_cfg["chunk_size"],
            overlap=rag_cfg["chunk_overlap"],
        )
        for idx, child_chunk in enumerate(file_chunks):
            ids.append(f"{md_file.stem}_child_{idx}")
            child_documents.append(child_chunk)
            metadatas.append(
                {
                    "source": md_file.name,
                    "chunk_index": idx,
                    "parent_text": parent_text,
                }
            )

    embeddings = create_embedding(child_documents, rag_cfg["embedding_model"])

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    collection_name = rag_cfg["collection_name"]
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=child_documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(
        f"Indexed {collection.count()} child chunks across "
        f"{len(md_files)} parent documents into {chroma_dir}"
    )


if __name__ == "__main__":
    build_index()

from pathlib import Path
import chromadb
import yaml
from sentence_transformers import SentenceTransformer


# Parent-Child retriever: searches over child chunks and returns full parent documents
class KnowledgeRetriever:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        chroma_dir = Path(cfg["paths"]["chroma_dir"])
        rag_cfg = cfg["rag"]

        self.top_k: int = rag_cfg["top_k"]
        self.embedder = SentenceTransformer(rag_cfg["embedding_model"])

        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(name=rag_cfg["collection_name"])

    # Return deduplicated parent documents ranked by best similarity score
    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.top_k
        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        # Fetch extra child candidates so that k unique parent documents remain after deduplication
        n_candidates = min(k * 2, self.collection.count())
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_candidates,
            include=["documents", "metadatas", "distances"],
        )

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        parent_hits: dict[str, dict] = {}
        for child_doc, meta, dist in zip(docs, metas, distances):
            source = meta.get("source", "unknown")
            similarity = round(float(1.0 - dist), 4)

            if source not in parent_hits:
                parent_hits[source] = {
                    "source": source,
                    "similarity": similarity,
                    "matched_chunks": [child_doc],
                    "text": meta.get("parent_text", child_doc),
                }
            else:
                parent_hits[source]["matched_chunks"].append(child_doc)
                if similarity > parent_hits[source]["similarity"]:
                    parent_hits[source]["similarity"] = similarity

        ranked = sorted(
            parent_hits.values(), key=lambda x: x["similarity"], reverse=True
        )
        return ranked[:k]


if __name__ == "__main__":
    retriever = KnowledgeRetriever()
    sample_query = "My fiber internet was down for 8 hours yesterday, I want a refund and might cancel."
    print(f"Query: {sample_query}\n")
    for idx, item in enumerate(retriever.search(sample_query), start=1):
        print(
            f"[{idx}] {item['source']} (best_sim={item['similarity']}, "
            f"matched_children={len(item['matched_chunks'])})\n"
            f"{item['text']}\n" + "-" * 60
        )
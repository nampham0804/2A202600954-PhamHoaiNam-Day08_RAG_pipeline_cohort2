"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score
            'metadata': dict     # source, doc_type, chunk_index
        }
        Sorted by score descending.
    """
    from sentence_transformers import SentenceTransformer, util
    import json
    from pathlib import Path

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query_embedding = model.encode(query, convert_to_tensor=True)

    store_path = Path(__file__).parent.parent / "data" / "vectorstore.json"
    
    # Load chunks (nếu file chưa có thì init data tạm)
    if store_path.exists():
        chunks = json.loads(store_path.read_text(encoding="utf-8"))
    else:
        try:
            from .task4_chunking_indexing import load_documents, chunk_documents, embed_chunks
        except ImportError:
            from task4_chunking_indexing import load_documents, chunk_documents, embed_chunks
        chunks = embed_chunks(chunk_documents(load_documents()))

    if not chunks:
        return []

    # Calculate cosine similarity
    corpus_embeddings = [c["embedding"] for c in chunks]
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    
    # Get top_k
    import torch
    top_results = torch.topk(cos_scores, k=min(top_k, len(chunks)))

    results = []
    for score, idx in zip(top_results[0], top_results[1]):
        chunk = chunks[idx.item()]
        results.append({
            "content": chunk["content"],
            "score": score.item(),
            "metadata": chunk.get("metadata", {})
        })
        
    return results


if __name__ == "__main__":
    # Test
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")

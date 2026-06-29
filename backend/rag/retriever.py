import os
import pickle
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever

from .indexer import FAISS_INDEX_PATH

_embeddings_cache = None

def get_embeddings():
    global _embeddings_cache
    if _embeddings_cache is None:
        print("[RAG] Đang tải HuggingFace Embeddings model (lần đầu)...")
        _embeddings_cache = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        print("[RAG]Embed dings model đã sẵn sàng.")
    return _embeddings_cache


# Cache FAISS index theo account_id
_faiss_cache: dict = {}

def get_vector_store(account_id: int, index_path: str):
    if account_id not in _faiss_cache:
        print(f"[RAG] Đang tải FAISS index cho account {account_id} (lần đầu)...")
        _faiss_cache[account_id] = FAISS.load_local(
            index_path, get_embeddings(), allow_dangerous_deserialization=True
        )
        print(f"[RAG] ✅ FAISS index account {account_id} đã sẵn sàng.")
    return _faiss_cache[account_id]


def invalidate_cache(account_id: int):
    """Gọi sau khi sync email mới để xóa cache cũ."""
    if account_id in _faiss_cache:
        del _faiss_cache[account_id]
        print(f"[RAG] Cache FAISS account {account_id} đã được xóa.")


def retrieve_email(account_id: int, query: str, top_k: int = 5):
    index_path = f"{FAISS_INDEX_PATH}_{account_id}"
    doc_pickle_path = f"{index_path}_docs.pkl"

    if not os.path.exists(index_path) or not os.path.exists(doc_pickle_path):
        print(f"[RAG] Chưa có Vector DB cho account {account_id}. Bỏ qua RAG.")
        return []

    embeddings = get_embeddings()
    vector_store = get_vector_store(account_id, index_path)
    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": top_k * 2})

    with open(doc_pickle_path, "rb") as f:
        all_docs = pickle.load(f)
    if not all_docs:
        return []

    bm25_retriever = BM25Retriever.from_documents(all_docs, k=top_k * 2)

    hybrid_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.6, 0.4]
    )

    compressor = FlashrankRerank(top_n=top_k)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=hybrid_retriever
    )

    print(f"[RAG] Hybrid Search + Reranking: '{query}'...")
    return compression_retriever.invoke(query)
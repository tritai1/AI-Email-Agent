import sys
from pathlib import Path
backend_dir = Path(__file__).resolve().parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
from backend.rag.indexer import build_all_accounts_vector_db

if __name__ == "__main__":
    build_all_accounts_vector_db()
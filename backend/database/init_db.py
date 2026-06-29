import sys
from pathlib import Path

base_dir = Path(__file__).resolve().parent
backend_dir = base_dir.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from database.models import Base
from database.mysql import engine

Base.metadata.create_all(
    bind=engine
)

print("Tables created")
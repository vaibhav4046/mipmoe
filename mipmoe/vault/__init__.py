"""100% on-device personal vault: ingest, hybrid search, citable facts."""
from .embedder import Embedder, HashingEmbedder
from .store import Vault, default_dir
from .text import fact_id

__all__ = ["Embedder", "HashingEmbedder", "Vault", "default_dir", "fact_id"]

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    embedding_model: str
    dandi_api_base: str = "https://api.dandiarchive.org/api"
    openneuro_graphql_url: str = "https://openneuro.org/crn/graphql"
    europepmc_search_url: str = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    request_timeout_sec: float = 30.0
    max_retries: int = 4
    dandi_concurrency: int = 8
    europepmc_concurrency: int = 4

    @classmethod
    def load(cls, db_override: Path | None = None) -> Settings:
        default_dir = Path(os.environ.get("NEUROFIND_HOME", Path.home() / ".neurofind"))
        default_dir.mkdir(parents=True, exist_ok=True)
        db_path = db_override if db_override is not None else default_dir / "neurofind.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        model = os.environ.get("NEUROFIND_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        return cls(
            data_dir=default_dir,
            db_path=db_path,
            embedding_model=model,
        )
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from neurofind.embeddings import TextEncoder
from neurofind.errors import NeurofindError
from neurofind.models import DatasetRecord, SearchHit

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    uid TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    version TEXT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    dataset_doi TEXT,
    url TEXT NOT NULL,
    fetch_command TEXT NOT NULL,
    num_subjects INTEGER,
    num_files INTEGER,
    size_bytes INTEGER,
    license TEXT,
    has_paper INTEGER NOT NULL DEFAULT 0,
    record_json TEXT NOT NULL,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS dataset_terms (
    uid TEXT NOT NULL,
    system TEXT NOT NULL,
    curie TEXT NOT NULL,
    label TEXT NOT NULL,
    PRIMARY KEY (uid, system, curie),
    FOREIGN KEY (uid) REFERENCES datasets(uid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_terms_lookup ON dataset_terms(system, curie);
CREATE INDEX IF NOT EXISTS idx_terms_label ON dataset_terms(system, lower(label));

CREATE VIRTUAL TABLE IF NOT EXISTS datasets_fts USING fts5(
    uid UNINDEXED,
    title,
    description,
    keywords,
    ontology_labels,
    paper_text
);
"""


def sanitize_fts_query(query: str) -> str:
    tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(query)))
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


class NeurofindStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        try:
            self.conn = sqlite3.connect(str(db_path))
            self.conn.row_factory = sqlite3.Row
            self.conn.executescript(_SCHEMA_SQL)
        except sqlite3.Error as exc:
            raise NeurofindError(
                f"Failed to open SQLite index at '{db_path}': {exc}",
                hint="Check directory permissions or pass --db to use a different database path.",
            ) from exc

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> NeurofindStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def count_datasets(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM datasets").fetchone()
        return int(row["cnt"]) if row else 0

    def get_existing_versions(self) -> dict[str, str | None]:
        rows = self.conn.execute("SELECT uid, version FROM datasets").fetchall()
        return {str(r["uid"]): r["version"] for r in rows}

    def upsert_datasets(
        self,
        records: Iterable[DatasetRecord],
        encoder: TextEncoder | None = None,
    ) -> int:
        deduped_by_uid: dict[str, DatasetRecord] = {}
        for rec in records:
            deduped_by_uid[rec.uid] = rec
        record_list = list(deduped_by_uid.values())
        if not record_list:
            return 0

        embeddings: np.ndarray | None = None
        if encoder is not None:
            texts = [r.searchable_text() for r in record_list]
            embeddings = encoder.encode(texts)

        try:
            with self.conn:
                for idx, rec in enumerate(record_list):
                    emb_blob: bytes | None = None
                    if embeddings is not None and len(embeddings) == len(record_list):
                        emb_blob = embeddings[idx].astype(np.float32).tobytes()

                    has_paper = 1 if (rec.papers or rec.candidate_paper_refs) else 0
                    self.conn.execute(
                        """
                        INSERT INTO datasets (
                            uid, source, source_id, version, title, description,
                            dataset_doi, url, fetch_command, num_subjects, num_files,
                            size_bytes, license, has_paper, record_json, embedding
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(uid) DO UPDATE SET
                            source=excluded.source,
                            source_id=excluded.source_id,
                            version=excluded.version,
                            title=excluded.title,
                            description=excluded.description,
                            dataset_doi=excluded.dataset_doi,
                            url=excluded.url,
                            fetch_command=excluded.fetch_command,
                            num_subjects=excluded.num_subjects,
                            num_files=excluded.num_files,
                            size_bytes=excluded.size_bytes,
                            license=excluded.license,
                            has_paper=excluded.has_paper,
                            record_json=excluded.record_json,
                            embedding=COALESCE(excluded.embedding, datasets.embedding)
                        """,
                        (
                            rec.uid,
                            rec.source,
                            rec.source_id,
                            rec.version,
                            rec.title,
                            rec.description,
                            rec.dataset_doi,
                            rec.url,
                            rec.fetch_command,
                            rec.num_subjects,
                            rec.num_files,
                            rec.size_bytes,
                            rec.license,
                            has_paper,
                            rec.model_dump_json(),
                            emb_blob,
                        ),
                    )

                    self.conn.execute("DELETE FROM dataset_terms WHERE uid = ?", (rec.uid,))
                    all_terms = rec.species_terms + rec.anatomy_terms + rec.modality_terms
                    self.conn.executemany(
                        "INSERT OR IGNORE INTO dataset_terms (uid, system, curie, label) VALUES (?, ?, ?, ?)",
                        [(rec.uid, t.system, t.curie, t.label) for t in all_terms],
                    )

                    ontology_labels = " ".join(f"{t.curie} {t.label}" for t in all_terms)
                    paper_text = " ".join(f"{p.title or ''} {p.abstract or ''}" for p in rec.papers)
                    self.conn.execute("DELETE FROM datasets_fts WHERE uid = ?", (rec.uid,))
                    self.conn.execute(
                        """
                        INSERT INTO datasets_fts (uid, title, description, keywords, ontology_labels, paper_text)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.uid,
                            rec.title,
                            rec.description,
                            " ".join(rec.keywords),
                            ontology_labels,
                            paper_text,
                        ),
                    )
        except sqlite3.Error as exc:
            raise NeurofindError(f"Failed writing to SQLite index '{self.db_path}': {exc}") from exc
        return len(record_list)

    def get_by_uid(self, identifier: str) -> DatasetRecord | None:
        row = self.conn.execute(
            "SELECT record_json FROM datasets WHERE lower(uid) = lower(?) OR lower(source_id) = lower(?)",
            (identifier, identifier),
        ).fetchone()
        if not row:
            return None
        return DatasetRecord.model_validate_json(row["record_json"])

    def list_all(self) -> list[DatasetRecord]:
        rows = self.conn.execute("SELECT record_json FROM datasets ORDER BY uid").fetchall()
        return [DatasetRecord.model_validate_json(r["record_json"]) for r in rows]

    def _filtered_uids(
        self,
        source: str | None = None,
        species: str | None = None,
        region: str | None = None,
        modality: str | None = None,
        min_subjects: int | None = None,
        has_paper: bool = False,
    ) -> list[str]:
        clauses: list[str] = []
        params: list[object] = []

        if source:
            clauses.append("d.source = ?")
            params.append(source.lower())
        if min_subjects is not None:
            clauses.append("COALESCE(d.num_subjects, 0) >= ?")
            params.append(min_subjects)
        if has_paper:
            clauses.append("d.has_paper = 1")

        for system, value in (("NCBITaxon", species), ("UBERON", region), ("MODALITY", modality)):
            if value:
                like_val = f"%{value.lower()}%"
                clauses.append(
                    """
                    EXISTS (
                        SELECT 1 FROM dataset_terms t
                        WHERE t.uid = d.uid
                          AND t.system = ?
                          AND (lower(t.curie) = lower(?) OR lower(t.label) LIKE ?)
                    )
                    """
                )
                params.extend([system, value, like_val])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(
            f"SELECT d.uid FROM datasets d {where_sql}",
            params,
        ).fetchall()
        return [r["uid"] for r in rows]

    def search(
        self,
        query: str = "",
        *,
        source: str | None = None,
        species: str | None = None,
        region: str | None = None,
        modality: str | None = None,
        min_subjects: int | None = None,
        has_paper: bool = False,
        limit: int = 10,
        encoder: TextEncoder | None = None,
    ) -> list[SearchHit]:
        candidate_uids = self._filtered_uids(
            source=source,
            species=species,
            region=region,
            modality=modality,
            min_subjects=min_subjects,
            has_paper=has_paper,
        )
        if not candidate_uids:
            return []

        placeholders = ",".join("?" for _ in candidate_uids)
        rows = self.conn.execute(
            f"SELECT uid, record_json, embedding FROM datasets WHERE uid IN ({placeholders})",
            candidate_uids,
        ).fetchall()

        records_by_uid = {r["uid"]: DatasetRecord.model_validate_json(r["record_json"]) for r in rows}

        fts_query = sanitize_fts_query(query)
        if not fts_query:
            ordered = list(records_by_uid.values())[:limit]
            return [SearchHit(dataset=rec, score=1.0, bm25_score=0.0, semantic_score=0.0) for rec in ordered]

        bm25_raw: dict[str, float] = {}
        fts_rows = self.conn.execute(
            f"""
            SELECT uid, bm25(datasets_fts, 0.0, 2.0, 1.0, 1.5, 1.5, 1.0) AS rank
            FROM datasets_fts
            WHERE datasets_fts MATCH ? AND uid IN ({placeholders})
            """,
            [fts_query, *candidate_uids],
        ).fetchall()
        for r in fts_rows:
            bm25_raw[r["uid"]] = max(0.0, -float(r["rank"]))

        max_bm25 = max(bm25_raw.values(), default=0.0)
        bm25_norm = {
            uid: (bm25_raw.get(uid, 0.0) / max_bm25 if max_bm25 > 0 else 0.0)
            for uid in candidate_uids
        }

        semantic_scores: dict[str, float] = {uid: 0.0 for uid in candidate_uids}
        embedded_uids: list[str] = []
        vectors: list[np.ndarray] = []
        for r in rows:
            if r["embedding"] is not None:
                embedded_uids.append(r["uid"])
                vectors.append(np.frombuffer(r["embedding"], dtype=np.float32))

        has_vectors = encoder is not None and len(vectors) > 0
        if has_vectors and encoder is not None:
            q_vec = encoder.encode([query], is_query=True)[0]
            compatible_uids: list[str] = []
            compatible_vecs: list[np.ndarray] = []
            for uid, vec in zip(embedded_uids, vectors):
                if vec.shape == q_vec.shape:
                    compatible_uids.append(uid)
                    compatible_vecs.append(vec)
            if compatible_vecs:
                mat = np.vstack(compatible_vecs)
                sims = mat @ q_vec
                for uid, sim in zip(compatible_uids, sims):
                    semantic_scores[uid] = float(max(0.0, min(1.0, sim)))

        hits: list[SearchHit] = []
        for uid in candidate_uids:
            b = bm25_norm[uid]
            s = semantic_scores[uid]
            final_score = ((0.35 * b) + (0.65 * s)) if has_vectors else b
            if final_score > 0.0 or b > 0.0:
                hits.append(
                    SearchHit(
                        dataset=records_by_uid[uid],
                        score=round(final_score, 4),
                        bm25_score=round(b, 4),
                        semantic_score=round(s, 4),
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]
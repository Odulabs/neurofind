from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class OntologyTerm(BaseModel):
    curie: str
    label: str
    system: Literal["NCBITaxon", "UBERON", "MODALITY", "MESH"]


class PaperRecord(BaseModel):
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    title: str | None = None
    abstract: str | None = None
    journal: str | None = None
    pub_year: int | None = None
    url: str | None = None


class DatasetRecord(BaseModel):
    uid: str  # e.g. "DANDI:000409" or "OpenNeuro:ds002778"
    source: Literal["dandi", "openneuro"]
    source_id: str
    version: str | None = None
    title: str
    description: str = ""
    dataset_doi: str | None = None
    url: str
    fetch_command: str
    num_subjects: int | None = None
    num_files: int | None = None
    size_bytes: int | None = None
    license: str | None = None
    keywords: list[str] = Field(default_factory=list)
    raw_species: list[str] = Field(default_factory=list)
    raw_modalities: list[str] = Field(default_factory=list)
    raw_anatomy: list[str] = Field(default_factory=list)
    candidate_paper_refs: list[str] = Field(default_factory=list)

    # LIS-normalized ontology fields
    species_terms: list[OntologyTerm] = Field(default_factory=list)
    anatomy_terms: list[OntologyTerm] = Field(default_factory=list)
    modality_terms: list[OntologyTerm] = Field(default_factory=list)
    papers: list[PaperRecord] = Field(default_factory=list)

    def searchable_text(self) -> str:
        parts = [
            self.title,
            self.description,
            " ".join(self.keywords),
            " ".join(t.label for t in self.species_terms),
            " ".join(t.label for t in self.anatomy_terms),
            " ".join(t.label for t in self.modality_terms),
        ]
        for paper in self.papers:
            if paper.title:
                parts.append(paper.title)
            if paper.abstract:
                parts.append(paper.abstract)
        return "\n".join(p.strip() for p in parts if p and p.strip())


class AssetRecord(BaseModel):
    uid: str
    path: str
    size_bytes: int = 0
    download_url: str
    fallback_urls: list[str] = Field(default_factory=list)
    version: str | None = None


class SearchHit(BaseModel):
    dataset: DatasetRecord
    score: float
    bm25_score: float
    semantic_score: float


class ArchiveAuditStats(BaseModel):
    total_datasets: int
    with_species: int
    with_normalized_species: int
    with_anatomy_terms: int
    with_modalities: int
    with_paper_ref: int
    with_resolved_abstract: int
    with_license: int
    with_subject_count: int


class CrossArchiveSiblingGroup(BaseModel):
    match_reasons: list[str]
    uids: list[str]


class AuditReport(BaseModel):
    overall: ArchiveAuditStats
    by_source: dict[str, ArchiveAuditStats]
    top_species: list[tuple[str, int]]
    top_anatomy: list[tuple[str, int]]
    top_modalities: list[tuple[str, int]]
    cross_archive_siblings: list[CrossArchiveSiblingGroup] = Field(default_factory=list)
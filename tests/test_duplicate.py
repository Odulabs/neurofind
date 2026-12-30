from pathlib import Path
import numpy as np

from neurofind.audit import find_cross_archive_siblings
from neurofind.harvesters.papers import deduplicate_papers
from neurofind.models import DatasetRecord, PaperRecord
from neurofind.ontologies import enrich_dataset_ontologies
from neurofind.store import NeurofindStore, sanitize_fts_query


class CountingEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        self.calls.append(texts)
        return np.ones((len(texts), 4), dtype=np.float32) / 2.0


def test_deduplicate_papers_merges_preprint_and_journal_with_same_title() -> None:
    p1 = PaperRecord(
        doi="10.1101/2023.01.01.123456",
        title="Hippocampal Ripples in Spatial Memory.",
        abstract=None,
    )
    p2 = PaperRecord(
        doi="10.1038/s41593-023-0001-x",
        pmid="37000001",
        title="Hippocampal ripples in spatial memory",
        abstract="Full published abstract.",
    )
    p3 = PaperRecord(
        pmid="37000001",
        pmcid="PMC9999999",
    )

    merged = deduplicate_papers([p1, p2, p3])
    assert len(merged) == 1
    assert merged[0].doi == "10.1101/2023.01.01.123456"
    assert merged[0].pmid == "37000001"
    assert merged[0].pmcid == "PMC9999999"
    assert merged[0].abstract == "Full published abstract."


def test_enrich_deduplicates_raw_lists_and_case() -> None:
    rec = DatasetRecord(
        uid="OpenNeuro:ds000123",
        source="openneuro",
        source_id="ds000123",
        title="Test EEG",
        url="https://openneuro.org/datasets/ds000123",
        fetch_command="datalad clone ...",
        keywords=["rest", "Rest", " resting ", "rest"],
        raw_modalities=["eeg", "EEG", "eeg"],
        candidate_paper_refs=["10.1000/xyz", "10.1000/xyz"],
    )
    enriched = enrich_dataset_ontologies(rec)
    assert enriched.keywords == ["rest", "resting"]
    assert enriched.raw_modalities == ["eeg"]
    assert enriched.candidate_paper_refs == ["10.1000/xyz"]


def test_store_deduplicates_batch_before_embedding_and_fts_tokens(tmp_path: Path) -> None:
    assert sanitize_fts_query("hippocampus CA1 hippocampus") == '"hippocampus" OR "CA1"'

    db = tmp_path / "dedup.db"
    rec_v1 = DatasetRecord(
        uid="DANDI:000003",
        source="dandi",
        source_id="000003",
        version="1.0",
        title="First title",
        url="https://dandiarchive.org/dandiset/000003",
        fetch_command="dandi download DANDI:000003",
    )
    rec_v2 = DatasetRecord(
        uid="DANDI:000003",
        source="dandi",
        source_id="000003",
        version="2.0",
        title="Updated title",
        url="https://dandiarchive.org/dandiset/000003",
        fetch_command="dandi download DANDI:000003",
    )

    enc = CountingEncoder()
    with NeurofindStore(db) as store:
        saved = store.upsert_datasets([rec_v1, rec_v2], encoder=enc)
        assert saved == 1
        assert len(enc.calls) == 1
        assert len(enc.calls[0]) == 1  # Embedded only once!
        assert store.get_by_uid("DANDI:000003").title == "Updated title"


def test_find_cross_archive_siblings_detects_dandi_openneuro_pair() -> None:
    dandi_rec = DatasetRecord(
        uid="DANDI:000500",
        source="dandi",
        source_id="000500",
        title="Intracranial Human Memory Study (NWB)",
        url="https://dandiarchive.org/dandiset/000500",
        fetch_command="dandi download DANDI:000500",
        papers=[PaperRecord(doi="10.1038/s41597-020-0415-9")],
    )
    on_rec = DatasetRecord(
        uid="OpenNeuro:ds002500",
        source="openneuro",
        source_id="ds002500",
        title="Intracranial Human Memory Study (BIDS)",
        url="https://openneuro.org/datasets/ds002500",
        fetch_command="datalad clone ...",
        papers=[PaperRecord(doi="10.1038/s41597-020-0415-9")],
    )
    # Two datasets in the SAME archive should NOT trigger a cross-archive sibling group
    dandi_other = DatasetRecord(
        uid="DANDI:000501",
        source="dandi",
        source_id="000501",
        title="Unrelated Mouse Study",
        url="https://dandiarchive.org/dandiset/000501",
        fetch_command="dandi download DANDI:000501",
    )

    siblings = find_cross_archive_siblings([dandi_rec, on_rec, dandi_other])
    assert len(siblings) == 1
    assert siblings[0].uids == ["DANDI:000500", "OpenNeuro:ds002500"]
    assert "paper_doi:10.1038/s41597-020-0415-9" in siblings[0].match_reasons
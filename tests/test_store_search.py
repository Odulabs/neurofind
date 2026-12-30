from pathlib import Path
import numpy as np

from neurofind.models import DatasetRecord
from neurofind.ontologies import enrich_dataset_ontologies
from neurofind.store import NeurofindStore, sanitize_fts_query


class FakeEncoder:
    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array(
                [
                    1.0 if ("hippocampus" in tl or "ripple" in tl or "navigation" in tl) else 0.1,
                    1.0 if ("visual" in tl or "v1" in tl or "two-photon" in tl) else 0.1,
                    1.0 if ("eeg" in tl or "sleep" in tl) else 0.1,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_sanitize_fts_query_handles_punctuation() -> None:
    assert sanitize_fts_query("sharp-wave ripples (CA1)!") == '"sharp" OR "wave" OR "ripples" OR "CA1"'


def test_hybrid_search_and_facets(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    d1 = enrich_dataset_ontologies(
        DatasetRecord(
            uid="DANDI:000001",
            source="dandi",
            source_id="000001",
            title="Hippocampal CA1 oscillations during spatial navigation",
            description="Mouse Neuropixels recordings.",
            url="https://dandiarchive.org/dandiset/000001",
            fetch_command="dandi download DANDI:000001",
            num_subjects=12,
            raw_species=["Mus musculus"],
            raw_modalities=["ecephys"],
        )
    )
    d2 = enrich_dataset_ontologies(
        DatasetRecord(
            uid="OpenNeuro:ds000002",
            source="openneuro",
            source_id="ds000002",
            title="Resting-state scalp EEG in human sleep",
            description="Human EEG recordings.",
            url="https://openneuro.org/datasets/ds000002",
            fetch_command="datalad clone https://github.com/OpenNeuroDatasets/ds000002.git",
            num_subjects=30,
            raw_species=["Homo sapiens"],
            raw_modalities=["eeg"],
        )
    )

    encoder = FakeEncoder()
    with NeurofindStore(db_path) as store:
        store.upsert_datasets([d1, d2], encoder=encoder)

        # Semantic query without exact word "ripples" in d1 should still rank d1 #1
        hits = store.search(
            "sharp-wave ripples",
            species="Mus musculus",
            region="hippocampus",
            modality="ecephys",
            encoder=encoder,
        )
        assert len(hits) == 1
        assert hits[0].dataset.uid == "DANDI:000001"

        # Facet filter only
        eeg_hits = store.search("", modality="eeg", min_subjects=20)
        assert [h.dataset.uid for h in eeg_hits] == ["OpenNeuro:ds000002"]
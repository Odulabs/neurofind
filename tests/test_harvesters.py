from neurofind.harvesters.openneuro import _parse_openneuro_node
from neurofind.harvesters.papers import clean_abstract, extract_paper_identifiers


def test_extract_paper_identifiers_ignores_repository_dois() -> None:
    refs = [
        "doi:10.18112/openneuro.ds002778.v1.0.0",
        "https://doi.org/10.1038/s41593-023-01234-5",
        "https://pubmed.ncbi.nlm.nih.gov/37123456/",
        "https://europepmc.org/article/PMC/PMC9876543",
    ]
    dois, pmids, pmcids = extract_paper_identifiers(refs)
    assert dois == ["10.1038/s41593-023-01234-5"]
    assert pmids == ["37123456"]
    assert pmcids == ["PMC9876543"]


def test_clean_abstract_strips_html_tags() -> None:
    raw = "<h4>Background</h4><p>Recordings in <i>Mus musculus</i> CA1.</p>"
    assert clean_abstract(raw) == "Background Recordings in Mus musculus CA1."


def test_parse_openneuro_node_handles_subject_id_list() -> None:
    node = {
        "id": "ds002778",
        "name": "UC San Diego Resting State EEG",
        "metadata": {"species": "Homo sapiens", "associatedPaperDOI": "10.1101/123456"},
        "latestSnapshot": {
            "tag": "1.0.2",
            "size": 1024000,
            "readme": "Resting EEG study.",
            "description": {
                "Name": "UC San Diego Resting State EEG",
                "DatasetDOI": "doi:10.18112/openneuro.ds002778.v1.0.2",
                "License": "CC0",
                "ReferencesAndLinks": ["https://doi.org/10.1016/j.neuroimage.2020.01.001"],
            },
            "summary": {
                "subjects": ["01", "02", "03", "04"],
                "modalities": ["eeg"],
                "secondaryModalities": [],
                "tasks": ["rest"],
                "totalFiles": 188,
            },
        },
    }
    rec = _parse_openneuro_node(node)
    assert rec is not None
    assert rec.uid == "OpenNeuro:ds002778"
    assert rec.num_subjects == 4
    assert rec.num_files == 188
    assert rec.raw_modalities == ["eeg"]
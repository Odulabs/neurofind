from neurofind.models import DatasetRecord, PaperRecord
from neurofind.ontologies import enrich_dataset_ontologies


def test_enrich_dataset_ontologies_maps_taxon_uberon_and_modality() -> None:
    rec = DatasetRecord(
        uid="DANDI:000999",
        source="dandi",
        source_id="000999",
        title="Neuropixels recordings in mouse dorsal CA1 during navigation",
        description="Extracellular electrophysiology in Mus musculus hippocampus.",
        url="https://dandiarchive.org/dandiset/000999",
        fetch_command="dandi download DANDI:000999",
        raw_species=["http://purl.obolibrary.org/obo/NCBITaxon_10090"],
        raw_modalities=["extracellular electrophysiology"],
        papers=[
            PaperRecord(
                title="Sharp-wave ripples in prefrontal cortex",
                abstract="Simultaneous recordings in mPFC and dentate gyrus.",
            )
        ],
    )
    enriched = enrich_dataset_ontologies(rec)

    species_curies = {t.curie for t in enriched.species_terms}
    anatomy_curies = {t.curie for t in enriched.anatomy_terms}
    modality_curies = {t.curie for t in enriched.modality_terms}

    assert "NCBITaxon:10090" in species_curies
    assert {"UBERON:0002421", "UBERON:0003881", "UBERON:0000451", "UBERON:0001885"} <= anatomy_curies
    assert "ecephys" in modality_curies
from __future__ import annotations

import re
from neurofind.harvesters.papers import deduplicate_papers
from neurofind.models import DatasetRecord, OntologyTerm

# Curated NCBITaxon species vocabulary + common aliases
SPECIES_MAP: dict[str, tuple[str, str]] = {
    "NCBITaxon:9606": ("Homo sapiens", r"\b(homo\s+sapiens|human|humans|patient|patients|participant)\b"),
    "NCBITaxon:10090": ("Mus musculus", r"\b(mus\s+musculus|mouse|mice|c57bl/?6)\b"),
    "NCBITaxon:10116": ("Rattus norvegicus", r"\b(rattus\s+norvegicus|rat|rats|long-?evans|sprague-?dawley|wistar)\b"),
    "NCBITaxon:9544": ("Macaca mulatta", r"\b(macaca\s+mulatta|rhesus|macaque|nhp|non-human primate)\b"),
    "NCBITaxon:7955": ("Danio rerio", r"\b(danio\s+rerio|zebrafish|zebra\s+fish)\b"),
    "NCBITaxon:7227": ("Drosophila melanogaster", r"\b(drosophila(\s+melanogaster)?|fruit\s+fly)\b"),
    "NCBITaxon:6239": ("Caenorhabditis elegans", r"\b(caenorhabditis\s+elegans|c\.?\s*elegans)\b"),
    "NCBITaxon:9483": ("Callithrix jacchus", r"\b(callithrix\s+jacchus|marmoset)\b"),
    "NCBITaxon:9685": ("Felis catus", r"\b(felis\s+catus|cat)\b"),
}

# Curated Uberon brain anatomy vocabulary
ANATOMY_MAP: dict[str, tuple[str, str]] = {
    "UBERON:0002421": ("hippocampus", r"\b(hippocamp(us|al)|hpc)\b"),
    "UBERON:0003881": ("CA1 field of hippocampus", r"\b(ca1|dorsal\s+ca1|ventral\s+ca1)\b"),
    "UBERON:0003883": ("CA3 field of hippocampus", r"\b(ca3)\b"),
    "UBERON:0001885": ("dentate gyrus", r"\b(dentate\s+gyrus|\bdg\b)\b"),
    "UBERON:0000451": ("prefrontal cortex", r"\b(prefrontal(\s+cortex)?|pfc|mpfc|dlpfc|ofc|orbitofrontal)\b"),
    "UBERON:0002436": ("primary visual cortex", r"\b(visual\s+cortex|primary\s+visual|\bv1\b|\bv2\b|occipital\s+cortex)\b"),
    "UBERON:0001384": ("primary motor cortex", r"\b(motor\s+cortex|premotor(\s+cortex)?|\bm1\b|precentral\s+gyrus)\b"),
    "UBERON:0008930": ("somatosensory cortex", r"\b(somatosensory(\s+cortex)?|\bs1\b|barrel\s+cortex)\b"),
    "UBERON:0001393": ("auditory cortex", r"\b(auditory\s+cortex|\ba1\b|superior\s+temporal)\b"),
    "UBERON:0002435": ("striatum", r"\b(striat(um|al)|caudate|putamen|nucleus\s+accumbens)\b"),
    "UBERON:0001897": ("thalamus", r"\b(thalam(us|ic)|lgn|lateral\s+geniculate)\b"),
    "UBERON:0001876": ("amygdala", r"\b(amygdal(a|oid)|bla)\b"),
    "UBERON:0002037": ("cerebellum", r"\b(cerebell(um|ar))\b"),
    "UBERON:0002728": ("entorhinal cortex", r"\b(entorhinal(\s+cortex)?|\bmec\b|\blec\b)\b"),
    "UBERON:0002264": ("olfactory bulb", r"\b(olfactory\s+bulb|piriform\s+cortex)\b"),
    "UBERON:0000956": ("cerebral cortex", r"\b(neocortex|cerebral\s+cortex|cortical)\b"),
    "UBERON:0002240": ("spinal cord", r"\b(spinal\s+cord)\b"),
    "UBERON:0001898": ("hypothalamus", r"\b(hypothalam(us|ic))\b"),
    "UBERON:0001893": ("telencephalon / basal ganglia", r"\b(basal\s+ganglia|substantia\s+nigra|globus\s+pallidus)\b"),
}

# Controlled modality crosswalk across BIDS (OpenNeuro) and NWB (DANDI)
MODALITY_MAP: dict[str, tuple[str, str]] = {
    "ecephys": ("Extracellular Electrophysiology (ecephys)", r"\b(ecephys|neuropixels|extracellular|spike|tetrode|silicon\s+probe|multi-?unit|lfp)\b"),
    "icephys": ("Intracellular Electrophysiology (icephys)", r"\b(icephys|patch-?clamp|whole-?cell|intracellular)\b"),
    "ieeg": ("Intracranial EEG (ieeg)", r"\b(ieeg|ecog|seeg|stereoelectroencephalography|intracranial\s+eeg)\b"),
    "eeg": ("Scalp EEG (eeg)", r"\b(eeg|electroencephalograph(y|ic))\b"),
    "meg": ("Magnetoencephalography (meg)", r"\b(meg|magnetoencephalograph(y|ic))\b"),
    "ophys": ("Optical Physiology / Microscopy (ophys)", r"\b(ophys|two-?photon|2-?photon|calcium\s+imaging|miniscope|gcamp|fluorescence\s+imaging|microscopy)\b"),
    "mri": ("Magnetic Resonance Imaging (mri)", r"\b(mri|fmri|bold|anat|func|dwi|t1w|t2w|rsfmri|diffusion\s+mri|mrs)\b"),
    "pet": ("Positron Emission Tomography (pet)", r"\b(\bpet\b|positron\s+emission)\b"),
    "nirs": ("Functional NIRS (fnirs)", r"\b(nirs|fnirs|near-?infrared\s+spectroscopy)\b"),
    "ogen": ("Optogenetics (ogen)", r"\b(ogen|optogenetic(s)?|channelrhodopsin|chr2)\b"),
    "behavior": ("Behavioral Tracking (behavior)", r"\b(behav(ior|ioral)|eyetrack|eye-?tracking|pose\s+estimation)\b"),
}

_COMPILED_SPECIES = {k: (lbl, re.compile(pat, re.IGNORECASE)) for k, (lbl, pat) in SPECIES_MAP.items()}
_COMPILED_ANATOMY = {k: (lbl, re.compile(pat, re.IGNORECASE)) for k, (lbl, pat) in ANATOMY_MAP.items()}
_COMPILED_MODALITY = {k: (lbl, re.compile(pat, re.IGNORECASE)) for k, (lbl, pat) in MODALITY_MAP.items()}

_OBO_TAXON_RE = re.compile(r"NCBITaxon[_:](\d+)", re.IGNORECASE)
_OBO_UBERON_RE = re.compile(r"UBERON[_:](\d+)", re.IGNORECASE)


def _dedupe_strings(values: list[str], *, case_insensitive: bool = True) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower() if case_insensitive else cleaned
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def normalize_species(raw_values: list[str], fallback_text: str = "") -> list[OntologyTerm]:
    found: dict[str, OntologyTerm] = {}
    for val in raw_values:
        m = _OBO_TAXON_RE.search(val)
        if m:
            curie = f"NCBITaxon:{m.group(1)}"
            label = SPECIES_MAP[curie][0] if curie in SPECIES_MAP else val
            found[curie] = OntologyTerm(curie=curie, label=label, system="NCBITaxon")

    combined = " ".join(raw_values) + " " + fallback_text
    for curie, (label, pattern) in _COMPILED_SPECIES.items():
        if curie not in found and pattern.search(combined):
            found[curie] = OntologyTerm(curie=curie, label=label, system="NCBITaxon")
    return list(found.values())


def normalize_anatomy(raw_values: list[str], fallback_text: str = "") -> list[OntologyTerm]:
    found: dict[str, OntologyTerm] = {}
    for val in raw_values:
        m = _OBO_UBERON_RE.search(val)
        if m:
            curie = f"UBERON:{m.group(1)}"
            label = ANATOMY_MAP[curie][0] if curie in ANATOMY_MAP else val
            found[curie] = OntologyTerm(curie=curie, label=label, system="UBERON")

    combined = " ".join(raw_values) + " " + fallback_text
    for curie, (label, pattern) in _COMPILED_ANATOMY.items():
        if curie not in found and pattern.search(combined):
            found[curie] = OntologyTerm(curie=curie, label=label, system="UBERON")
    return list(found.values())


def normalize_modalities(raw_values: list[str], fallback_text: str = "") -> list[OntologyTerm]:
    found: dict[str, OntologyTerm] = {}
    raw_joined = " ".join(raw_values)
    for source_text in (raw_joined, fallback_text):
        for code, (label, pattern) in _COMPILED_MODALITY.items():
            if code not in found and pattern.search(source_text):
                found[code] = OntologyTerm(curie=code, label=label, system="MODALITY")
    return list(found.values())


def enrich_dataset_ontologies(record: DatasetRecord) -> DatasetRecord:
    record.keywords = _dedupe_strings(record.keywords, case_insensitive=True)
    record.raw_species = _dedupe_strings(record.raw_species, case_insensitive=True)
    record.raw_modalities = _dedupe_strings(record.raw_modalities, case_insensitive=True)
    record.raw_anatomy = _dedupe_strings(record.raw_anatomy, case_insensitive=True)
    record.candidate_paper_refs = _dedupe_strings(record.candidate_paper_refs, case_insensitive=False)
    record.papers = deduplicate_papers(record.papers)

    paper_text = " ".join(
        f"{p.title or ''} {p.abstract or ''}" for p in record.papers
    )
    text_blob = f"{record.title} {record.description} {' '.join(record.keywords)} {paper_text}"

    species_fallback = text_blob if not record.raw_species else f"{record.title} {record.description}"
    record.species_terms = normalize_species(record.raw_species, species_fallback)
    record.anatomy_terms = normalize_anatomy(record.raw_anatomy, text_blob)
    record.modality_terms = normalize_modalities(record.raw_modalities, f"{record.title} {record.description}")
    return record
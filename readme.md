<p align="center">
  <img src="https://raw.githubusercontent.com/odulabs/neurofind/main/assets/logo.svg" alt="neurofind hero banner" width="760" />
</p>

<p align="center">
  <strong>Cross-archive semantic search, ontology normalization, FAIR auditing, and selective data pulling for open neuroscience.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python" alt="Python" />
  <img src="https://img.shields.io/badge/Embeddings-FastEmbed%20ONNX-00ADD8?style=flat-square" alt="FastEmbed ONNX" />
  <img src="https://img.shields.io/badge/Archives-DANDI%20%7C%20OpenNeuro-8B5CF6?style=flat-square" alt="DANDI and OpenNeuro" />
  <img src="https://img.shields.io/badge/FAIR-Metadata-10B981?style=flat-square" alt="FAIR Metadata" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License" />
</p>

**`neurofind`** applies Library and Information Science (LIS) principles — controlled vocabularies, metadata crosswalks, faceted classification, and hybrid retrieval to open neuroscience. Without downloading terabytes of raw recordings, it harvests metadata across **DANDI** (NWB) and **OpenNeuro** (BIDS), resolves linked publications from **Europe PMC**, normalizes species, anatomy, and modalities to biomedical ontologies, audits FAIR completeness, and lets you inspect and selectively pull individual subjects or files safely.

## Key Features

- **Incremental, Checkpointed Metadata Sync:** Streams metadata via the **DANDI REST API**, **OpenNeuro GraphQL API**, and **Europe PMC REST API** into a portable local **SQLite + FTS5** database, checkpointing every 25 datasets and skipping unchanged versions.
- **LIS Ontology & Crosswalk Engine:** Harmonizes heterogeneous BIDS and NWB metadata into one unified schema and maps species (**NCBITaxon**), brain regions (**Uberon**), and recording techniques (**controlled modality crosswalk**), with strict deduplication across preprint and journal papers.
- **Lightweight Hybrid Search (BM25 + ONNX Vectors):** Combines SQLite FTS5 keyword ranking with dense embeddings via **`fastembed`** (`BAAI/bge-small-en-v1.5` quantized ONNX—no PyTorch required), plus `--live` remote query pushdown when searching beyond your local cache.
- **On-Demand Single-Dataset Lookup (`show`):** Resolves any `DANDI:<id>` or `OpenNeuro:<ds_id>` locally or fetches and caches it live if missing.
- **Zero-Download File Preview & Selective Pull (`assets` / `pull`):** Inspect remote `.nwb` and BIDS file trees and byte sizes before downloading a single byte, then selectively pull subjects or glob slices with `--dry-run`, `--max-mb` size guardrails, `.part` atomic writes, resume/skip-existing checks, and path-traversal protection.
- **FAIR Completeness & Cross-Archive Sibling Audit (`audit`):** Measures metadata coverage across DANDI and OpenNeuro and detects potential cross-archive sibling datasets sharing papers or titles.

## Architecture

```text
+-----------------------------------+       +----------------------------------------+
|  Open Neuroscience APIs           |       |  LIS Harmonization & Ontology Engine   |
|  • DANDI Archive (REST + Assets)  | ----> |  • BIDS <-> NWB Metadata Crosswalk     |
|  • OpenNeuro (GraphQL + Files)    |       |  • NCBITaxon / Uberon / Modality Map   |
|  • Europe PMC (DOIs & Abstracts)  |       |  • Multi-Key Paper Deduplication       |
+-----------------------------------+       +-------------------+--------------------+
                                                                |
                                                                v
+-----------------------------------+       +----------------------------------------+
|  Unified CLI (`neurofind`)        |       |  Local Hybrid Index (SQLite)           |
|  • sync / search (--live) / show  | <---- |  • FTS5 BM25 + Faceted Term Tables     |
|  • assets / pull / audit          |       |  • FastEmbed ONNX Vector Embeddings    |
+-----------------------------------+       +----------------------------------------+
```

## Installation

> **Note:** `fastembed` (`onnxruntime`) currently provides prebuilt wheels for **Python 3.10–3.14**. If your system defaults to Python 3.15+, install with Python 3.12 or 3.13 (`py -3.12` on Windows).

### Direct Install (PyPI)

```bash
pip install neurofind
```

Or run/install isolated without managing a virtual environment:

```bash
# Using pipx
pipx install neurofind

# Using uv
uv tool install neurofind
```

### Install from Source (Development)

#### 1. Clone the Repository

```bash
git clone https://github.com/odulabs/neurofind.git
cd neurofind
```

#### 2. Create & Activate Virtual Environment

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### 3. Install & Verify Tests

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest -v
```

## Quick Start

### 1. Harvest & Index Archive Metadata (`sync`)

Run a quick smoke test (15 datasets per archive) or omit `--max-*` to sync all public datasets incrementally:

```bash
neurofind sync --max-dandi 15 --max-openneuro 15
```

### 2. Run Hybrid Semantic + Faceted Search (`search`)

Query locally or add `--live` to push your search to remote DANDI and OpenNeuro APIs and cache results automatically:

```bash
neurofind search "hippocampal oscillations during spatial navigation" --modality ecephys
neurofind search "neuropixels" --live --limit 5
```

### 3. Inspect a Specific Dataset (`show`)

Fetches from the local cache first, or pulls live and caches if not yet indexed:

```bash
neurofind show DANDI:000409
neurofind show ds002778
```

### 4. Preview Remote Files & Selectively Pull (`assets` / `pull`)

Inspect file paths and sizes before downloading anything (for example, the 45+ TB IBL Brain-Wide Map or an OpenNeuro EEG dataset):

```bash
# Preview remote files without downloading
neurofind assets DANDI:000409 --limit 10
neurofind assets ds002778 --glob "*.json" --limit 10

# Dry-run a single subject or single NWB file first
neurofind pull ds002778 --subject pd9 --dry-run
neurofind pull DANDI:000028 --glob "*094534.nwb" --dry-run

# Selectively download only what you need
neurofind pull ds002778 --subject pd9 --out ./downloads/ds002778
neurofind pull DANDI:000028 --glob "*094534.nwb" --out ./downloads/000028
```

### 5. Run FAIR Completeness Audit (`audit`)

```bash
neurofind audit --output audit_report.json
```

Sample output across 422 live datasets (222 DANDI, 200 OpenNeuro):

```text
                            FAIR Metadata Completeness Audit
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Metric                         ┃         Overall ┃           DANDI ┃       OPENNEURO ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ Total Datasets                 │             422 │             222 │             200 │
│ Normalized Species (NCBITaxon) │ 242/422 (57.3%) │ 164/222 (73.9%) │  78/200 (39.0%) │
│ Normalized Anatomy (Uberon)    │ 187/422 (44.3%) │ 123/222 (55.4%) │  64/200 (32.0%) │
│ Controlled Modalities          │ 352/422 (83.4%) │ 153/222 (68.9%) │ 199/200 (99.5%) │
│ Linked Paper / DOI Ref         │ 129/422 (30.6%) │  83/222 (37.4%) │  46/200 (23.0%) │
│ Resolved Abstract (Europe PMC) │ 117/422 (27.7%) │  74/222 (33.3%) │  43/200 (21.5%) │
│ Subject Count Present          │ 349/422 (82.7%) │ 150/222 (67.6%) │ 199/200 (99.5%) │
│ License Present                │ 335/422 (79.4%) │  173/222 (77.9%)│ 162/200 (81.0%) │
└────────────────────────────────┴─────────────────┴─────────────────┴─────────────────┘
```

## CLI Command Reference

| Command            | Purpose                                                      | Key Flags                                                   |
| :----------------- | :----------------------------------------------------------- | :---------------------------------------------------------- |
| `neurofind sync`   | Incrementally harvest and index archive metadata             | `--sources`, `--incremental/--full`, `--max-dandi`, `--max-openneuro`, `--skip-embeddings` |
| `neurofind search` | Hybrid BM25 + semantic + ontology search                     | `--live`, `--species`, `--region`, `--modality`, `--source`, `--min-subjects`, `--has-paper`, `--json` |
| `neurofind show`   | Inspect normalized metadata for a single UID                 | `--refresh`, `--offline`, `--skip-embeddings`               |
| `neurofind assets` | List remote files and sizes without downloading              | `--glob`, `--subject`, `--version`, `--limit`, `--json`     |
| `neurofind pull`   | Selectively download files with size guardrails              | `--out`, `--glob`, `--subject`, `--max-files`, `--max-mb`, `--dry-run`, `--yes` |
| `neurofind audit`  | Compute FAIR completeness metrics & cross-archive siblings   | `--output`, `--db`                                          |

## LIS Metadata Crosswalk

| Unified Field   | OpenNeuro (BIDS)                          | DANDI Archive (NWB)                     | Normalization Standard       |
| :-------------- | :---------------------------------------- | :-------------------------------------- | :--------------------------- |
| `uid`           | `OpenNeuro:<ds_id>`                       | `DANDI:<6_digit_id>`                    | Canonical Archive URI        |
| `species`       | `metadata.species`                        | `assetsSummary.species`                 | `NCBITaxon`                  |
| `anatomy`       | Title / README / linked abstract text     | `about` / description / abstract text   | `UBERON`                     |
| `modality`      | `summary.modalities` + secondary          | `approach` + `measurementTechnique`     | Controlled Modality List     |
| `related_paper` | `associatedPaperDOI` + `ReferencesAndLinks` | `relatedResource` (non-archive DOIs)    | Europe PMC DOI / PMID / PMCID |

## Companion Ecosystem

`neurofind` is part of a three-part open neurotech engineering workflow:

1. **Discover & Pull** datasets selectively across archives with **`neurofind`**.
2. **Validate & Index** downloaded BIDS folders at HPC speed with [`gobids`](https://github.com/<your-username>/gobids).
3. **Stream & Decode** live neural signals with [`lsl-relay`](https://github.com/<your-username>/lsl-relay).


## Roadmap

- [x] Incremental, checkpointed DANDI & OpenNeuro metadata harvesters
- [x] Europe PMC paper & abstract resolver with multi-key deduplication
- [x] NCBITaxon, Uberon & controlled modality normalizer
- [x] Hybrid SQLite FTS5 + FastEmbed ONNX semantic search (`--live` pushdown)
- [x] Zero-download `assets` preview & selective `pull` with size guardrails
- [x] FAIR completeness & cross-archive sibling auditor
- [ ] Optional `remfile` + `pynwb` S3 slice-streaming mode for `.nwb` files
- [ ] Additional archive harvesters for **Allen Brain Map** and **EBRAINS**


## Contributing

Contributions from neuroinformaticians, librarians, ontologists, and Python developers are welcome! Please open an issue or submit a Pull Request.

## License

[MIT License](LICENSE)

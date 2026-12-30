# `neurofind` Official Documentation

Welcome to the complete technical manual for **`neurofind`**—a cross-archive discovery, ontology harmonization, FAIR metadata auditing, and selective data-pulling CLI for open neuroscience.

---

## Table of Contents

1. [Design Philosophy](#1-design-philosophy)
2. [Installation & Environment Setup](#2-installation--environment-setup)
3. [Configuration & Environment Variables](#3-configuration--environment-variables)
4. [Complete CLI Reference](#4-complete-cli-reference)
   - [`neurofind sync`](#neurofind-sync)
   - [`neurofind search`](#neurofind-search)
   - [`neurofind show`](#neurofind-show)
   - [`neurofind assets`](#neurofind-assets)
   - [`neurofind pull`](#neurofind-pull)
   - [`neurofind audit`](#neurofind-audit)
5. [How Hybrid Search Works](#5-how-hybrid-search-works)
6. [LIS Ontologies, Crosswalks & Deduplication](#6-lis-ontologies-crosswalks--deduplication)
7. [Error Reference & Exit Codes](#7-error-reference--exit-codes)
8. [Comparison with Official Archive CLIs](#8-comparison-with-official-archive-clis)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Design Philosophy

Open neuroscience datasets are massive and fragmented across incompatible archives:
- **DANDI Archive** stores neurophysiology in **NWB** format (often multi-terabyte collections like the 49.7 TB IBL Brain-Wide Map).
- **OpenNeuro** stores neuroimaging in **BIDS** format (MRI, EEG, MEG, iEEG, PET).
- **Europe PMC / PubMed / bioRxiv** hold the scientific abstracts explaining what those recordings actually tested.

`neurofind` separates **discovery** from **big-data transfer**:
1. **Discovery (`sync`, `search`, `show`, `audit`)** is 100% metadata-only and stored in a lightweight local **SQLite** database (`neurofind.db`).
2. **Access (`assets`, `pull`)** inspects remote file sizes first and lets you pull either a single subject/file slice or an entire dataset explicitly with `--yes`.

---

## 2. Installation & Environment Setup

### Python Version Requirement
`neurofind` supports **Python 3.10 through 3.14**.  
*(Because `fastembed` depends on `onnxruntime`, Python 3.15+ is not yet supported until `onnxruntime` publishes `cp315` wheels.)*

### Windows (PowerShell)

```powershell
git clone https://github.com/<your-username>/neurofind.git
cd neurofind

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest -v
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once and re-run `.venv\Scripts\Activate.ps1`.)*

### macOS / Linux

```bash
git clone https://github.com/<your-username>/neurofind.git
cd neurofind

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest -v
```

---

## 3. Configuration & Environment Variables

| Variable                           | Default                        | Description                                              |
| :--------------------------------- | :----------------------------- | :------------------------------------------------------- |
| `NEUROFIND_HOME`                   | `~/.neurofind`                 | Directory where `neurofind.db` is stored                 |
| `NEUROFIND_EMBED_MODEL`            | `BAAI/bge-small-en-v1.5`       | FastEmbed ONNX model used for passage & query embeddings |
| `HF_TOKEN`                         | *(unset)*                      | Optional Hugging Face token for faster model downloads   |
| `HF_HUB_DISABLE_SYMLINKS_WARNING`  | *(unset)*                      | Set to `1` on Windows to silence HF Hub symlink warnings |

You can always override the database location per command using `--db path/to/custom.db`.

---

## 4. Complete CLI Reference

### `neurofind sync`

Harvests metadata from DANDI and OpenNeuro, resolves linked publications via Europe PMC, normalizes ontologies, computes ONNX embeddings, and stores everything in SQLite.

**Key Behavior:**
- **Checkpointed every 25 datasets:** Progress is written continuously so interrupted runs never lose completed batches.
- **Incremental by default:** Already-indexed `(uid, version)` records are skipped automatically unless `--full` is passed.
- **Fault-tolerant per archive:** If one archive fails mid-sync, progress from the healthy archive is preserved.

| Flag                                     | Default           | Description                                                    |
| :--------------------------------------- | :---------------- | :------------------------------------------------------------- |
| `--sources TEXT`                         | `dandi,openneuro` | Comma-separated archives to sync (`dandi`, `openneuro`)        |
| `--resolve-papers / --no-resolve-papers`| `--resolve-papers`| Fetch linked paper DOIs/PMIDs/PMCIDs from Europe PMC           |
| `--incremental / --full`                 | `--incremental`   | Skip unchanged `(uid, version)` entries or re-index everything |
| `--skip-embeddings`                      | `False`           | Index metadata for BM25/facets without computing vectors       |
| `--max-dandi INTEGER`                    | `None`            | Cap number of DANDI datasets inspected                         |
| `--max-openneuro INTEGER`                | `None`            | Cap number of OpenNeuro datasets inspected                     |
| `--db PATH`                              | `None`            | Custom SQLite database path                                    |

```bash
# Fast smoke test (15 per archive)
neurofind sync --max-dandi 15 --max-openneuro 15

# Full incremental archive sync (no embeddings, fastest metadata audit)
neurofind sync --skip-embeddings

# Full re-index of all datasets and embeddings
neurofind sync --full
```

---

### `neurofind search`

Runs hybrid **SQLite FTS5 BM25 + FastEmbed ONNX semantic search** with exact ontology facets—or pushes your query live to remote APIs using `--live`.

| Flag                 | Default | Description                                                                                                              |
| :------------------- | :------ | :----------------------------------------------------------------------------------------------------------------------- |
| `QUERY`              | `""`    | Natural-language or keyword query (leave `""` for pure facet filtering)                                                  |
| `--source TEXT`      | `None`  | Filter by `dandi` or `openneuro`                                                                                         |
| `--species TEXT`     | `None`  | Species name or `NCBITaxon` CURIE (e.g. `"Mus musculus"`, `NCBITaxon:9606`)                                              |
| `--region TEXT`      | `None`  | Brain region or `UBERON` CURIE (e.g. `"hippocampus"`, `UBERON:0002421`)                                                  |
| `--modality TEXT`    | `None`  | Controlled modality code (`ecephys`, `icephys`, `ieeg`, `eeg`, `meg`, `ophys`, `mri`, `pet`, `nirs`, `ogen`, `behavior`) |
| `--min-subjects INT` | `None`  | Minimum number of subjects (`>= 0`)                                                                                      |
| `--has-paper`        | `False` | Only return datasets with linked paper references                                                                        |
| `--live`             | `False` | Query DANDI & OpenNeuro APIs live, cache hits locally, then rank                                                         |
| `--live-limit INT`   | `30`    | Max live candidates pulled per archive when `--live` is set                                                              |
| `--limit INT`        | `10`    | Maximum search results returned                                                                                          |
| `--skip-embeddings`  | `False` | Use FTS5 BM25 + facets only                                                                                              |
| `--json`             | `False` | Output machine-readable JSON                                                                                             |
| `--db PATH`          | `None`  | Custom SQLite database path                                                                                              |

```bash
# Hybrid semantic + ontology search on local index
neurofind search "sharp-wave ripples during navigation" --species "Mus musculus" --region hippocampus

# Pure faceted search (no text query)
neurofind search "" --modality eeg --min-subjects 20

# Live remote search when your local index is partial or empty
neurofind search "neuropixels" --live --limit 5
```

---

### `neurofind show`

Displays full normalized JSON metadata (including resolved Europe PMC abstracts and ontology CURIEs) for a single dataset. Checks local SQLite first; if missing, fetches live from DANDI or OpenNeuro and caches it locally.

**Accepted Identifier Formats:**
- DANDI: `DANDI:000409`, `dandi:000409`, or `000409`
- OpenNeuro: `OpenNeuro:ds002778`, `openneuro:ds002778`, or `ds002778`

| Flag                | Default | Description                                              |
| :------------------ | :------ | :------------------------------------------------------- |
| `--refresh`         | `False` | Bypass local cache and re-fetch latest metadata remotely |
| `--offline`         | `False` | Only check local database; never make network calls      |
| `--skip-embeddings` | `False` | Cache fetched metadata without generating embeddings     |
| `--db PATH`         | `None`  | Custom SQLite database path                              |

```bash
neurofind show DANDI:000409
neurofind show ds002778 --refresh
neurofind show 000003 --offline
```

---

### `neurofind assets`

Lists remote files and sizes inside a DANDI or OpenNeuro dataset without downloading any binary data.

| Flag              | Default | Description                                                  |
| :---------------- | :------ | :----------------------------------------------------------- |
| `--glob`, `-g`    | `None`  | Glob filter (e.g. `"*.json"`, `"*.bdf"`, `"sub-pd9/**"`)     |
| `--subject`, `-s` | `None`  | Subject shortcut (`pd9` or `sub-pd9` -> matches `*sub-pd9*`) |
| `--version TEXT`  | `None`  | Specific Dandiset version or OpenNeuro snapshot tag          |
| `--limit INT`     | `40`    | Maximum file rows displayed                                  |
| `--json`          | `False` | Output machine-readable JSON                                 |

```bash
neurofind assets DANDI:000409 --limit 10
neurofind assets ds002778 --glob "*.json"
neurofind assets ds002778 --subject pd9
```

---

### `neurofind pull`

Selectively downloads files from **both DANDI and OpenNeuro** over plain HTTPS—no `git-annex`, `DataLad`, Deno, or API key required for public datasets.

**Built-In Safety & Reliability:**
- **Size Guardrail (`--max-mb 500`):** Prompts before downloading more than 500 MB unless `--yes` (`-y`) is passed.
- **Full Unlimited Download:** Omit `--glob`/`--subject`/`--max-files` and pass `--yes` to pull every file and directory in a dataset.
- **Atomic `.part` Writes & Resume:** Streams into `<file>.part` and renames on completion; already-complete files matching exact byte size are automatically skipped on re-runs.
- **Path-Traversal Protection:** Rejects `../` or absolute paths escaping `--out`.
- **Windows Glob Safe:** Disables Click's `windows_expand_args` so `--glob "*.json"` is never hijacked by files in your current directory.

| Flag                | Default            | Description                                                  |
| :------------------ | :----------------- | :----------------------------------------------------------- |
| `--out`, `-o`       | `./downloads/<id>` | Destination directory                                        |
| `--glob`, `-g`      | `None`             | Only pull paths matching glob pattern                        |
| `--subject`, `-s`   | `None`             | Only pull files matching a single subject                    |
| `--version TEXT`    | `None`             | Specific Dandiset version or OpenNeuro snapshot tag          |
| `--max-files INT`   | `None`             | Cap number of files downloaded                               |
| `--max-mb FLOAT`    | `500.0`            | Confirmation prompt threshold in MB                          |
| `--concurrency INT` | `4`                | Concurrent file download streams                             |
| `--dry-run`         | `False`            | Preview matched paths and total size without downloading     |
| `--yes`, `-y`       | `False`            | Skip size confirmation prompt (allows full unrestricted pull)|

```bash
# Preview before downloading
neurofind pull ds002778 --subject pd9 --dry-run

# Pull one subject (22.7 MB)
neurofind pull ds002778 --subject pd9 --out ./data/ds002778

# Pull a single 8 MB NWB file from a 40 GB Dandiset
neurofind pull DANDI:000028 --glob "*094534.nwb" --out ./downloads/000028

# Full dataset download without size prompts
neurofind pull ds002778 --yes --out ./downloads/ds002778
```

---

### `neurofind audit`

Evaluates FAIR metadata completeness across all indexed datasets (overall and split by DANDI vs. OpenNeuro) and detects potential **Cross-Archive Sibling Groups** (datasets hosted on both DANDI and OpenNeuro sharing paper DOIs/PMIDs/PMCIDs or long exact titles).

| Flag             | Default | Description                         |
| :--------------- | :------ | :---------------------------------- |
| `--output`, `-o` | `None`  | Export complete JSON report to file |
| `--db PATH`      | `None`  | Custom SQLite database path         |

```bash
neurofind audit --output audit_report.json
```

---

## 5. How Hybrid Search Works

When you run `neurofind search "<query>"`, `neurofind` executes a 3-stage pipeline inside SQLite + NumPy:

1. **SQL Facet Filtering:** Filters `datasets` and `dataset_terms` (`NCBITaxon`, `UBERON`, `MODALITY`, `min_subjects`, `has_paper`, `source`) first.
2. **Sparse Lexical Scoring (FTS5 BM25):** Runs sanitized `OR`-tokenized queries across weighted columns (`title` `2.0`, `keywords` `1.5`, `ontology_labels` `1.5`, `description` `1.0`, `paper_text` `1.0`) and normalizes BM25 scores to `[0, 1]`.
3. **Dense Semantic Scoring (FastEmbed ONNX):** Encodes the query with `query_embed()` (`BAAI/bge-small-en-v1.5`, 384-dim float32), computes vectorized cosine similarity against stored `passage_embed()` vectors of matching shape, and fuses scores:
   $$\text{Score} = 0.35 \times \text{BM25}_{\text{norm}} + 0.65 \times \max(0, \text{CosineSim})$$
   *(If `--skip-embeddings` is active or no vectors are stored, `neurofind` falls back seamlessly to `BM25`.)*

---

## 6. LIS Ontologies, Crosswalks & Deduplication

- **Species (`NCBITaxon`):** Extracts formal OBO IRIs (`http://purl.obolibrary.org/obo/NCBITaxon_10090`) and normalizes common aliases (e.g., `mouse`, `C57BL/6`, `human`, `macaque`, `zebrafish`, `C. elegans`).
- **Brain Anatomy (`UBERON`):** Maps free-text brain region mentions across titles, descriptions, keywords, and Europe PMC abstracts to 19+ core Uberon terms (`hippocampus`, `CA1`, `CA3`, `dentate gyrus`, `prefrontal cortex`, `V1`, `M1`, `striatum`, `thalamus`, `amygdala`, `cerebellum`, `entorhinal cortex`, etc.).
- **Controlled Modalities:** Harmonizes BIDS suffixes/modalities (`eeg`, `ieeg`, `meg`, `mri`, `pet`) and NWB/DANDI approaches (`ecephys`, `icephys`, `ophys`, `ogen`, `behavior`).
- **Archive DOI Filtering:** Ignores repository self-DOIs (`10.18112/openneuro.`, `10.48324/dandi.`, `10.80507/dandi.`) so `audit` and `papers` only count genuine research publications.
- **Multi-Key Paper Deduplication:** Links bioRxiv preprints, PubMed PMIDs, PMC IDs, and journal DOIs referring to the same paper (matching across DOI, PMCID, PMID, and normalized title) and merges missing fields without duplicating entries.

---

## 7. Error Reference & Exit Codes

| Exit Code | Error Class               | Cause                                                                                                             |
| :-------- | :------------------------ | :---------------------------------------------------------------------------------------------------------------- |
| `0`       | *(none)*                  | Command succeeded (or interactive download prompt declined)                                                       |
| `1`       | `EmptyIndexError`         | `search` or `audit` run on an empty DB without `--live`                                                           |
| `1`       | `DatasetNotFoundError`    | `404` / missing remote dataset, or missing locally with `--offline`                                               |
| `1`       | `DatasetAccessError`      | `401` / `403` private or embargoed dataset                                                                        |
| `1`       | `RemoteSearchSyntaxError` | `400` invalid DANDI search operator or unbalanced quotes                                                          |
| `1`       | `ArchiveConnectionError`  | Network offline, timeout, 5xx after retries, or failed downloads                                                  |
| `2`       | `InvalidIdentifierError`  | Unrecognized ID passed to `show` / `assets` / `pull`                                                              |
| `2`       | `InvalidFilterError`      | Invalid `--source`, negative `--min-subjects`, `--glob` + `--subject`, or `--live` with empty query & no filters  |

---

## 8. Comparison with Official Archive CLIs

| Feature                    | `dandi` CLI                    | `openneuro` CLI                          | `neurofind`                                |
| :------------------------- | :----------------------------- | :--------------------------------------- | :----------------------------------------- |
| Archives Covered           | DANDI only                     | OpenNeuro only                           | **DANDI + OpenNeuro + Europe PMC**         |
| Semantic + Ontology Search | No                             | No                                       | **Yes (BM25 + ONNX + NCBITaxon/Uberon)**   |
| FAIR Completeness Auditing | No                             | No                                       | **Yes (`audit` + cross-archive siblings)** |
| Windows Download Setup     | Python (`pip`)                 | Deno + `git-annex` + `DataLad` + API key | **Pure Python + HTTPS (no API key)**       |
| Pre-Flight Size Guardrails | No                             | Two-step clone + `git-annex get`         | **`assets`, `--dry-run`, `--max-mb`**      |
| Upload / Publish / Validate| **Yes (`upload`, `organize`)** | **Yes (`upload`, `--draft`)**            | No (read-only discovery & pull)            |

---

## 9. Troubleshooting

- **`onnxruntime` wheel not found during `pip install`:** You are likely on Python 3.15+. Create your `.venv` with Python 3.12 or 3.13 (`py -3.12 -m venv .venv`).
- **Windows Hugging Face symlink `UserWarning`:** Harmless—model caching works normally. To silence it, set `$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"` or enable Windows Developer Mode.
- **Partial `403` error on an OpenNeuro file during `pull`:** A few older OpenNeuro snapshots have restricted/corrupted S3 object links. `neurofind` logs the specific file, preserves all other downloaded files, and lets you re-run safely (completed files are skipped).
- **Offline usage:** Once you run `neurofind sync`, `search`, `show --offline`, and `audit` all work completely offline against `neurofind.db`.
from __future__ import annotations

import asyncio
import fnmatch
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from neurofind.config import Settings
from neurofind.errors import (
    ArchiveConnectionError,
    DatasetAccessError,
    DatasetNotFoundError,
)
from neurofind.models import AssetRecord, DatasetRecord

logger = logging.getLogger(__name__)

_DATASET_FIELDS = """
id
name
publishDate
metadata {
  species
  studyDomain
  studyDesign
  associatedPaperDOI
  openneuroPaperDOI
}
latestSnapshot {
  tag
  size
  readme
  description {
    Name
    DatasetDOI
    License
    ReferencesAndLinks
  }
  summary {
    subjects
    modalities
    secondaryModalities
    tasks
    totalFiles
  }
}
"""

_OPENNEURO_LIST_QUERY = f"""
query Datasets($count: Int, $after: String, $modality: String) {{
  datasets(
    first: $count
    after: $after
    modality: $modality
    orderBy: {{ created: ascending }}
    filterBy: {{ public: true }}
  ) {{
    edges {{
      node {{
        {_DATASET_FIELDS}
      }}
    }}
    pageInfo {{
      hasNextPage
      endCursor
    }}
  }}
}}
"""

_OPENNEURO_SEARCH_QUERY = f"""
query SearchDatasets($q: String!, $count: Int, $after: String) {{
  search(q: $q, first: $count, after: $after) {{
    edges {{
      node {{
        {_DATASET_FIELDS}
      }}
    }}
    pageInfo {{
      hasNextPage
      endCursor
    }}
  }}
}}
"""

_OPENNEURO_SINGLE_QUERY = f"""
query DatasetById($id: ID!) {{
  dataset(id: $id) {{
    {_DATASET_FIELDS}
  }}
}}
"""

_OPENNEURO_LATEST_FILES_QUERY = """
query LatestSnapshotFiles($id: ID!) {
  dataset(id: $id) {
    latestSnapshot {
      tag
      files(recursive: true) {
        filename
        size
        directory
        urls
      }
    }
  }
}
"""

_OPENNEURO_TAG_FILES_QUERY = """
query SnapshotFiles($id: ID!, $tag: String!) {
  snapshot(datasetId: $id, tag: $tag) {
    tag
    files(recursive: true) {
      filename
      size
      directory
      urls
    }
  }
}
"""

_OPENNEURO_MODALITY_MAP = {
    "eeg": "EEG",
    "ieeg": "iEEG",
    "meg": "MEG",
    "mri": "MRI",
    "pet": "PET",
}


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, list):
        return len(value) if value else None
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _safe_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        joined = ", ".join(str(x).strip() for x in value if x)
        return joined or None
    text = str(value).strip()
    return text or None


def _parse_openneuro_node(node: dict[str, Any]) -> DatasetRecord | None:
    ds_id = node.get("id")
    if not ds_id:
        return None
    snapshot = node.get("latestSnapshot") or {}
    desc = snapshot.get("description") or {}
    summary = snapshot.get("summary") or {}
    meta = node.get("metadata") or {}

    title = _safe_str(desc.get("Name")) or _safe_str(node.get("name")) or str(ds_id)
    readme = _safe_str(snapshot.get("readme")) or ""
    description = readme[:4000] if readme else ""

    raw_modalities: list[str] = []
    for mod_list in (summary.get("modalities"), summary.get("secondaryModalities")):
        if isinstance(mod_list, list):
            raw_modalities.extend(str(m) for m in mod_list if m)

    raw_species: list[str] = []
    if meta.get("species"):
        raw_species.append(str(meta["species"]))

    keywords: list[str] = []
    if isinstance(summary.get("tasks"), list):
        keywords.extend(str(t) for t in summary["tasks"] if t)
    for k in (meta.get("studyDomain"), meta.get("studyDesign")):
        if k:
            keywords.append(str(k))

    refs: list[str] = []
    for field in ("associatedPaperDOI", "openneuroPaperDOI"):
        if meta.get(field):
            refs.append(str(meta[field]))
    if isinstance(desc.get("ReferencesAndLinks"), list):
        refs.extend(str(r) for r in desc["ReferencesAndLinks"] if r)

    return DatasetRecord(
        uid=f"OpenNeuro:{ds_id}",
        source="openneuro",
        source_id=str(ds_id),
        version=_safe_str(snapshot.get("tag")),
        title=title,
        description=description,
        dataset_doi=_safe_str(desc.get("DatasetDOI")),
        url=f"https://openneuro.org/datasets/{ds_id}",
        fetch_command=f"datalad clone https://github.com/OpenNeuroDatasets/{ds_id}.git",
        num_subjects=_safe_int(summary.get("subjects")),
        num_files=_safe_int(summary.get("totalFiles")),
        size_bytes=_safe_int(snapshot.get("size")),
        license=_safe_str(desc.get("License")),
        keywords=keywords,
        raw_species=raw_species,
        raw_modalities=raw_modalities,
        raw_anatomy=[],
        candidate_paper_refs=refs,
    )


async def _post_graphql_with_retry(
    client: httpx.AsyncClient,
    settings: Settings,
    query: str,
    variables: dict[str, Any],
    *,
    context: str = "OpenNeuro GraphQL",
) -> dict[str, Any]:
    payload = {"query": query, "variables": variables}
    delay = 1.5
    for attempt in range(settings.max_retries):
        try:
            resp = await client.post(settings.openneuro_graphql_url, json=payload)
            if resp.status_code in (401, 403):
                raise DatasetAccessError(
                    f"Access denied on OpenNeuro for {context}.",
                    hint="This dataset may be private or require OpenNeuro authentication.",
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            body = resp.json()
            if "errors" in body and not body.get("data"):
                err_msg = "; ".join(str(e.get("message", e)) for e in body["errors"])
                if "not found" in err_msg.lower() or "does not exist" in err_msg.lower():
                    raise DatasetNotFoundError(f"{context} not found on OpenNeuro: {err_msg}")
                if "permission" in err_msg.lower() or "access" in err_msg.lower():
                    raise DatasetAccessError(f"Access denied on OpenNeuro for {context}: {err_msg}")
                raise ArchiveConnectionError(f"OpenNeuro GraphQL error: {err_msg}")
            return body.get("data") or {}
        except (DatasetNotFoundError, DatasetAccessError):
            raise
        except (ArchiveConnectionError, httpx.HTTPError, httpx.TimeoutException) as exc:
            if attempt == settings.max_retries - 1:
                raise ArchiveConnectionError(
                    f"Failed reaching {context}: {exc}",
                    hint="OpenNeuro may be temporarily slow or you are offline. Omit --live to search local cache.",
                ) from exc
            await asyncio.sleep(delay)
            delay *= 2
    raise ArchiveConnectionError(f"Failed reaching {context} after retries.")


async def fetch_openneuro_by_id(settings: Settings, accession: str) -> DatasetRecord:
    ds_id = accession.strip().lower()
    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        data = await _post_graphql_with_retry(
            client,
            settings,
            _OPENNEURO_SINGLE_QUERY,
            {"id": ds_id},
            context=f"OpenNeuro:{ds_id}",
        )
        node = data.get("dataset")
        if not isinstance(node, dict):
            raise DatasetNotFoundError(
                f"OpenNeuro:{ds_id} was not found (or is private).",
                hint="Verify the accession ID (e.g. ds002778).",
            )
        parsed = _parse_openneuro_node(node)
        if parsed is None:
            raise DatasetNotFoundError(f"OpenNeuro:{ds_id} returned empty metadata.")
        return parsed


async def list_openneuro_assets(
    settings: Settings,
    accession: str,
    *,
    version: str | None = None,
    glob_pattern: str | None = None,
    max_assets: int | None = None,
) -> tuple[str, list[AssetRecord]]:
    ds_id = accession.strip().lower()
    uid = f"OpenNeuro:{ds_id}"

    async with httpx.AsyncClient(timeout=max(settings.request_timeout_sec, 60.0)) as client:
        if version:
            data = await _post_graphql_with_retry(
                client,
                settings,
                _OPENNEURO_TAG_FILES_QUERY,
                {"id": ds_id, "tag": version},
                context=f"{uid} snapshot {version}",
            )
            snapshot = data.get("snapshot")
        else:
            data = await _post_graphql_with_retry(
                client,
                settings,
                _OPENNEURO_LATEST_FILES_QUERY,
                {"id": ds_id},
                context=f"{uid} files",
            )
            snapshot = (data.get("dataset") or {}).get("latestSnapshot")

        if not isinstance(snapshot, dict):
            raise DatasetNotFoundError(
                f"Snapshot files for {uid} were not found.",
                hint="Verify the accession ID or snapshot tag.",
            )

        tag = str(snapshot.get("tag") or version or "latest")
        raw_files = snapshot.get("files") or []
        norm_glob = glob_pattern.replace("**", "*").lower() if glob_pattern else None

        assets: list[AssetRecord] = []
        for f in raw_files:
            if not isinstance(f, dict) or f.get("directory"):
                continue
            path = str(f.get("filename") or "").lstrip("/")
            urls = [str(u) for u in (f.get("urls") or []) if u]
            if not path or not urls:
                continue
            if norm_glob and not fnmatch.fnmatchcase(path.lower(), norm_glob):
                continue
            assets.append(
                AssetRecord(
                    uid=uid,
                    path=path,
                    size_bytes=int(f.get("size") or 0),
                    download_url=urls[0],
                    fallback_urls=urls[1:],
                    version=tag,
                )
            )
            if max_assets is not None and len(assets) >= max_assets:
                break

        return tag, assets


async def fetch_openneuro_datasets(
    settings: Settings,
    max_records: int | None = None,
    page_size: int = 25,
    *,
    skip_versions: dict[str, str | None] | None = None,
    on_batch: Callable[[list[DatasetRecord]], Awaitable[None] | None] | None = None,
) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    seen_count = 0
    cursor: str | None = None

    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        while True:
            batch_size = page_size
            if max_records is not None:
                remaining = max_records - seen_count
                if remaining <= 0:
                    break
                batch_size = min(page_size, remaining)

            data = await _post_graphql_with_retry(
                client,
                settings,
                _OPENNEURO_LIST_QUERY,
                {"count": batch_size, "after": cursor, "modality": None},
                context="OpenNeuro dataset listing",
            )
            conn = data.get("datasets") or {}
            edges = conn.get("edges") or []
            if not edges:
                break

            page_batch: list[DatasetRecord] = []
            for edge in edges:
                seen_count += 1
                node = edge.get("node")
                if not isinstance(node, dict):
                    continue
                try:
                    parsed = _parse_openneuro_node(node)
                    if parsed is None:
                        continue
                    if skip_versions and skip_versions.get(parsed.uid) == parsed.version:
                        continue
                    page_batch.append(parsed)
                except Exception as exc:
                    logger.warning("Skipping malformed OpenNeuro node %s: %s", node.get("id"), exc)

            if page_batch:
                if on_batch is not None:
                    res = on_batch(page_batch)
                    if asyncio.iscoroutine(res):
                        await res
                records.extend(page_batch)

            page_info = conn.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
            if not cursor:
                break

    return records[:max_records] if max_records is not None else records


async def search_openneuro_datasets(
    settings: Settings,
    query: str = "",
    *,
    modality: str | None = None,
    max_records: int = 30,
) -> list[DatasetRecord]:
    q_clean = query.strip()
    mapped_mod = _OPENNEURO_MODALITY_MAP.get(modality.strip().lower()) if modality else None

    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        if q_clean:
            data = await _post_graphql_with_retry(
                client,
                settings,
                _OPENNEURO_SEARCH_QUERY,
                {"q": q_clean, "count": max_records, "after": None},
                context="OpenNeuro search",
            )
            conn = data.get("search") or {}
        else:
            data = await _post_graphql_with_retry(
                client,
                settings,
                _OPENNEURO_LIST_QUERY,
                {"count": max_records, "after": None, "modality": mapped_mod},
                context="OpenNeuro modality listing",
            )
            conn = data.get("datasets") or {}

        records: list[DatasetRecord] = []
        for edge in conn.get("edges") or []:
            node = edge.get("node")
            if isinstance(node, dict):
                try:
                    parsed = _parse_openneuro_node(node)
                    if parsed is not None:
                        records.append(parsed)
                except Exception as exc:
                    logger.warning("Skipping malformed OpenNeuro hit %s: %s", node.get("id"), exc)
        return records
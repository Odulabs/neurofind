from __future__ import annotations

import asyncio
import fnmatch
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from neurofind.config import Settings
from neurofind.errors import (
    ArchiveConnectionError,
    DatasetAccessError,
    DatasetNotFoundError,
    RemoteSearchSyntaxError,
)
from neurofind.models import AssetRecord, DatasetRecord

logger = logging.getLogger(__name__)

_DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)

_DANDI_MODALITY_MAP = {
    "ecephys": "approach:electrophysiological",
    "icephys": "approach:electrophysiological",
    "ophys": "approach:microscopy",
    "mri": "mri",
    "behavior": "approach:behavioral",
    "ogen": "approach:optogenetic",
}


def _extract_candidate_refs(meta: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    for item in meta.get("relatedResource") or []:
        if not isinstance(item, dict):
            continue
        for key in ("identifier", "url", "name"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                refs.append(val.strip())
    citation = meta.get("citation")
    if isinstance(citation, str) and citation.strip():
        refs.append(citation.strip())
    return refs


def _extract_dandi_doi(meta: dict[str, Any]) -> str | None:
    doi = meta.get("doi")
    if isinstance(doi, str) and doi.strip():
        return doi.strip()
    url = meta.get("url")
    if isinstance(url, str):
        m = _DOI_RE.search(url)
        if m:
            return m.group(1)
    return None


def _parse_dandiset(summary: dict[str, Any], detail: dict[str, Any]) -> DatasetRecord:
    identifier = str(summary["identifier"])
    version_info = summary.get("most_recent_published_version") or summary.get("draft_version") or {}
    version = str(version_info.get("version") or detail.get("version") or "draft")

    assets_summary = detail.get("assetsSummary") or {}
    raw_species: list[str] = []
    for sp in assets_summary.get("species") or []:
        if isinstance(sp, dict):
            for field in ("identifier", "name"):
                if sp.get(field):
                    raw_species.append(str(sp[field]))

    raw_modalities: list[str] = []
    for section in ("approach", "measurementTechnique", "variableMeasured"):
        for item in assets_summary.get(section) or []:
            if isinstance(item, dict) and item.get("name"):
                raw_modalities.append(str(item["name"]))
            elif isinstance(item, str):
                raw_modalities.append(item)

    raw_anatomy: list[str] = []
    for about in detail.get("about") or []:
        if isinstance(about, dict):
            for field in ("identifier", "name"):
                if about.get(field):
                    raw_anatomy.append(str(about[field]))

    licenses = detail.get("license") or []
    license_str = ", ".join(str(x) for x in licenses if x) if isinstance(licenses, list) else str(licenses or "")
    keywords = [str(k) for k in (detail.get("keywords") or []) if k]

    return DatasetRecord(
        uid=f"DANDI:{identifier}",
        source="dandi",
        source_id=identifier,
        version=version,
        title=str(detail.get("name") or version_info.get("name") or f"DANDI:{identifier}"),
        description=str(detail.get("description") or ""),
        dataset_doi=_extract_dandi_doi(detail),
        url=f"https://dandiarchive.org/dandiset/{identifier}/{version}",
        fetch_command=f"dandi download DANDI:{identifier}",
        num_subjects=assets_summary.get("numberOfSubjects"),
        num_files=assets_summary.get("numberOfFiles") or version_info.get("asset_count"),
        size_bytes=assets_summary.get("numberOfBytes") or version_info.get("size"),
        license=license_str or None,
        keywords=keywords,
        raw_species=raw_species,
        raw_modalities=raw_modalities,
        raw_anatomy=raw_anatomy,
        candidate_paper_refs=_extract_candidate_refs(detail),
    )


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            for key in ("detail", "message", "error"):
                if payload.get(key):
                    return str(payload[key])
        if isinstance(payload, list) and payload:
            return str(payload[0])
    except Exception:
        pass
    return resp.text.strip()[:300] or f"HTTP {resp.status_code}"


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    max_retries: int,
    params: dict[str, Any] | None = None,
    *,
    context: str = "DANDI API",
) -> dict[str, Any]:
    delay = 1.0
    for attempt in range(max_retries):
        try:
            resp = await client.get(url, params=params)
            if resp.status_code == 400:
                raise RemoteSearchSyntaxError(
                    f"DANDI rejected search query: {_extract_error_detail(resp)}",
                    hint="Check quotes or DANDI search operators (e.g. species:mouse, approach:electrophysiological).",
                )
            if resp.status_code in (401, 403):
                raise DatasetAccessError(
                    f"Access denied for {context} ({resp.status_code}): {_extract_error_detail(resp)}",
                    hint="This Dandiset may be embargoed or restricted.",
                )
            if resp.status_code == 404:
                raise DatasetNotFoundError(
                    f"{context} was not found on DANDI Archive.",
                    hint="Verify the 6-digit Dandiset ID (e.g. DANDI:000409).",
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            return resp.json()
        except (RemoteSearchSyntaxError, DatasetAccessError, DatasetNotFoundError):
            raise
        except (httpx.HTTPError, httpx.TimeoutException) as exc:
            if attempt == max_retries - 1:
                raise ArchiveConnectionError(
                    f"Failed reaching {context}: {exc}",
                    hint="Check your internet connection or omit --live to query your local cache.",
                ) from exc
            await asyncio.sleep(delay)
            delay *= 2
    raise ArchiveConnectionError(f"Failed reaching {context} after retries.")


def build_dandi_search_string(
    query: str = "",
    *,
    species: str | None = None,
    region: str | None = None,
    modality: str | None = None,
) -> str:
    parts: list[str] = []
    if query.strip():
        parts.append(query.strip())
    if species:
        sp = species.strip()
        if not sp.upper().startswith("NCBITAXON:"):
            parts.append(f'species:"{sp}"' if " " in sp else f"species:{sp}")
    if region:
        reg = region.strip()
        if not reg.upper().startswith("UBERON:"):
            parts.append(f'"{reg}"' if " " in reg else reg)
    if modality:
        mod_key = modality.strip().lower()
        parts.append(_DANDI_MODALITY_MAP.get(mod_key, mod_key))
    return " ".join(parts).strip()


async def fetch_dandi_by_id(settings: Settings, identifier: str) -> DatasetRecord:
    dandi_id = identifier.strip().zfill(6)
    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        summary = await _get_json_with_retry(
            client,
            f"{settings.dandi_api_base}/dandisets/{dandi_id}/",
            settings.max_retries,
            context=f"DANDI:{dandi_id}",
        )
        version_info = summary.get("most_recent_published_version") or summary.get("draft_version")
        if not version_info:
            raise DatasetNotFoundError(f"DANDI:{dandi_id} has no published or draft version.")
        version = version_info["version"]
        detail = await _get_json_with_retry(
            client,
            f"{settings.dandi_api_base}/dandisets/{dandi_id}/versions/{version}/",
            settings.max_retries,
            context=f"DANDI:{dandi_id} (v{version})",
        )
        return _parse_dandiset(summary, detail)


async def list_dandi_assets(
    settings: Settings,
    identifier: str,
    *,
    version: str | None = None,
    glob_pattern: str | None = None,
    max_assets: int | None = None,
) -> tuple[str, list[AssetRecord]]:
    dandi_id = identifier.strip().zfill(6)
    uid = f"DANDI:{dandi_id}"

    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        resolved_ver = version
        if not resolved_ver:
            summary = await _get_json_with_retry(
                client,
                f"{settings.dandi_api_base}/dandisets/{dandi_id}/",
                settings.max_retries,
                context=uid,
            )
            version_info = summary.get("most_recent_published_version") or summary.get("draft_version")
            if not version_info:
                raise DatasetNotFoundError(f"{uid} has no published or draft version.")
            resolved_ver = str(version_info["version"])

        next_url: str | None = f"{settings.dandi_api_base}/dandisets/{dandi_id}/versions/{resolved_ver}/assets/"
        params: dict[str, Any] | None = {"page_size": 200}
        if glob_pattern:
            # DANDI `glob` performs simple substring/fnmatch; normalize `**` -> `*` for server-side filtering
            params["glob"] = glob_pattern.replace("**", "*")

        assets: list[AssetRecord] = []
        while next_url:
            page = await _get_json_with_retry(
                client,
                next_url,
                settings.max_retries,
                params=params,
                context=f"{uid} assets",
            )
            params = None
            for item in page.get("results") or []:
                asset_id = item.get("asset_id")
                path = str(item.get("path") or "").lstrip("/")
                if not asset_id or not path:
                    continue
                if glob_pattern and not fnmatch.fnmatchcase(path.lower(), glob_pattern.replace("**", "*").lower()):
                    continue
                assets.append(
                    AssetRecord(
                        uid=uid,
                        path=path,
                        size_bytes=int(item.get("size") or 0),
                        download_url=f"{settings.dandi_api_base}/assets/{asset_id}/download/",
                        version=resolved_ver,
                    )
                )
                if max_assets is not None and len(assets) >= max_assets:
                    return resolved_ver, assets
            next_url = page.get("next")
        return resolved_ver, assets


async def _hydrate_dandi_summaries(
    client: httpx.AsyncClient,
    settings: Settings,
    summaries: list[dict[str, Any]],
    *,
    skip_versions: dict[str, str | None] | None = None,
    on_batch: Callable[[list[DatasetRecord]], Awaitable[None] | None] | None = None,
    batch_size: int = 25,
) -> list[DatasetRecord]:
    semaphore = asyncio.Semaphore(settings.dandi_concurrency)
    collected: list[DatasetRecord] = []

    async def fetch_one(summary: dict[str, Any]) -> DatasetRecord | None:
        identifier = str(summary["identifier"])
        uid = f"DANDI:{identifier}"
        version_info = summary.get("most_recent_published_version") or summary.get("draft_version")
        if not version_info:
            return None
        version = str(version_info["version"])
        if skip_versions and skip_versions.get(uid) == version:
            return None

        url = f"{settings.dandi_api_base}/dandisets/{identifier}/versions/{version}/"
        async with semaphore:
            try:
                detail = await _get_json_with_retry(
                    client, url, settings.max_retries, context=uid
                )
                return _parse_dandiset(summary, detail)
            except (DatasetAccessError, DatasetNotFoundError) as exc:
                logger.warning("Skipping %s: %s", uid, exc.message)
                return None
            except ArchiveConnectionError as exc:
                logger.warning("Transient failure for %s: %s", uid, exc.message)
                return None

    for start in range(0, len(summaries), batch_size):
        chunk = summaries[start : start + batch_size]
        batch_results = await asyncio.gather(*(fetch_one(s) for s in chunk))
        valid_batch = [r for r in batch_results if r is not None]
        if valid_batch:
            if on_batch is not None:
                res = on_batch(valid_batch)
                if asyncio.iscoroutine(res):
                    await res
            collected.extend(valid_batch)
    return collected


async def fetch_dandi_datasets(
    settings: Settings,
    max_records: int | None = None,
    *,
    skip_versions: dict[str, str | None] | None = None,
    on_batch: Callable[[list[DatasetRecord]], Awaitable[None] | None] | None = None,
) -> list[DatasetRecord]:
    summaries: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        next_url: str | None = f"{settings.dandi_api_base}/dandisets/"
        params: dict[str, Any] | None = {"page_size": 100}

        while next_url:
            page = await _get_json_with_retry(
                client, next_url, settings.max_retries, params=params, context="DANDI listing"
            )
            params = None
            results = page.get("results") or []
            summaries.extend(results)
            if max_records is not None and len(summaries) >= max_records:
                summaries = summaries[:max_records]
                break
            next_url = page.get("next")

        return await _hydrate_dandi_summaries(
            client,
            settings,
            summaries,
            skip_versions=skip_versions,
            on_batch=on_batch,
        )


async def search_dandi_datasets(
    settings: Settings,
    query: str = "",
    *,
    species: str | None = None,
    region: str | None = None,
    modality: str | None = None,
    max_records: int = 40,
) -> list[DatasetRecord]:
    search_str = build_dandi_search_string(
        query, species=species, region=region, modality=modality
    )
    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        params: dict[str, Any] = {"page_size": min(100, max_records)}
        if search_str:
            params["search"] = search_str
        page = await _get_json_with_retry(
            client,
            f"{settings.dandi_api_base}/dandisets/",
            settings.max_retries,
            params=params,
            context="DANDI search",
        )
        summaries = (page.get("results") or [])[:max_records]
        return await _hydrate_dandi_summaries(client, settings, summaries)
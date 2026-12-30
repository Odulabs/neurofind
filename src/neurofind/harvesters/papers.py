from __future__ import annotations

import asyncio
import html
import logging
import re
from typing import Any

import httpx

from neurofind.config import Settings
from neurofind.models import DatasetRecord, PaperRecord

logger = logging.getLogger(__name__)

_DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
_PMID_RE = re.compile(r"(?:pubmed\.ncbi\.nlm\.nih\.gov/|PMID[:\s]+)(\d{6,9})", re.IGNORECASE)
_PMCID_RE = re.compile(r"(PMC\d{5,9})", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")

# Repository DOIs identify the dataset itself, not an associated research paper
_IGNORED_DOI_PREFIXES = ("10.18112/openneuro.", "10.48324/dandi.", "10.80507/dandi.")


def clean_abstract(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _TAG_RE.sub(" ", html.unescape(raw))
    return " ".join(cleaned.split()) or None


def extract_paper_identifiers(refs: list[str]) -> tuple[list[str], list[str], list[str]]:
    dois: list[str] = []
    pmids: list[str] = []
    pmcids: list[str] = []

    seen_dois: set[str] = set()
    for ref in refs:
        for m in _DOI_RE.finditer(ref):
            doi = m.group(1).rstrip(".,;)")
            doi_low = doi.lower()
            if not doi_low.startswith(_IGNORED_DOI_PREFIXES) and doi_low not in seen_dois:
                seen_dois.add(doi_low)
                dois.append(doi)
        for m in _PMID_RE.finditer(ref):
            if m.group(1) not in pmids:
                pmids.append(m.group(1))
        for m in _PMCID_RE.finditer(ref):
            pmcid = m.group(1).upper()
            if pmcid not in pmcids:
                pmcids.append(pmcid)

    return dois, pmids, pmcids


def _paper_keys(paper: PaperRecord) -> set[str]:
    keys: set[str] = set()
    if paper.doi:
        keys.add(f"doi:{paper.doi.strip().lower()}")
    if paper.pmcid:
        keys.add(f"pmcid:{paper.pmcid.strip().upper()}")
    if paper.pmid:
        keys.add(f"pmid:{paper.pmid.strip()}")
    if paper.title:
        norm_title = " ".join(re.sub(r"[^\w\s]", " ", paper.title.lower()).split())
        if len(norm_title) >= 12:
            keys.add(f"title:{norm_title}")
    return keys


def _merge_paper(existing: PaperRecord, incoming: PaperRecord) -> PaperRecord:
    return PaperRecord(
        doi=existing.doi or incoming.doi,
        pmid=existing.pmid or incoming.pmid,
        pmcid=existing.pmcid or incoming.pmcid,
        title=existing.title or incoming.title,
        abstract=existing.abstract or incoming.abstract,
        journal=existing.journal or incoming.journal,
        pub_year=existing.pub_year or incoming.pub_year,
        url=existing.url or incoming.url,
    )


def deduplicate_papers(papers: list[PaperRecord]) -> list[PaperRecord]:
    deduped: list[PaperRecord] = []
    key_to_idx: dict[str, int] = {}

    for paper in papers:
        keys = _paper_keys(paper)
        matched_idx: int | None = None
        for k in keys:
            if k in key_to_idx:
                matched_idx = key_to_idx[k]
                break

        if matched_idx is not None:
            merged = _merge_paper(deduped[matched_idx], paper)
            deduped[matched_idx] = merged
            for k in _paper_keys(merged):
                key_to_idx[k] = matched_idx
        else:
            idx = len(deduped)
            deduped.append(paper)
            for k in keys:
                key_to_idx[k] = idx
    return deduped


def _parse_europepmc_hit(item: dict[str, Any]) -> PaperRecord:
    pmid = item.get("pmid")
    pmcid = item.get("pmcid")
    doi = item.get("doi")
    url = None
    if doi:
        url = f"https://doi.org/{doi}"
    elif pmcid:
        url = f"https://europepmc.org/article/PMC/{pmcid}"
    elif pmid:
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

    journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title")
    pub_year_raw = item.get("pubYear")
    pub_year = int(pub_year_raw) if pub_year_raw and str(pub_year_raw).isdigit() else None

    return PaperRecord(
        doi=doi,
        pmid=str(pmid) if pmid else None,
        pmcid=str(pmcid) if pmcid else None,
        title=clean_abstract(item.get("title")),
        abstract=clean_abstract(item.get("abstractText")),
        journal=journal,
        pub_year=pub_year,
        url=url,
    )


async def _lookup_europepmc(
    client: httpx.AsyncClient,
    settings: Settings,
    query: str,
) -> PaperRecord | None:
    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": 1,
    }
    delay = 1.0
    for attempt in range(settings.max_retries):
        try:
            resp = await client.get(settings.europepmc_search_url, params=params)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError("Transient error", request=resp.request, response=resp)
            resp.raise_for_status()
            results = (resp.json().get("resultList") or {}).get("result") or []
            return _parse_europepmc_hit(results[0]) if results else None
        except Exception as exc:
            if attempt == settings.max_retries - 1:
                logger.debug("Europe PMC lookup failed for %s: %s", query, exc)
                return None
            await asyncio.sleep(delay)
            delay *= 2
    return None


async def resolve_papers_for_datasets(
    datasets: list[DatasetRecord],
    settings: Settings,
) -> list[DatasetRecord]:
    cache: dict[str, PaperRecord | None] = {}
    semaphore = asyncio.Semaphore(settings.europepmc_concurrency)

    async with httpx.AsyncClient(timeout=settings.request_timeout_sec) as client:
        async def resolve_query(q: str) -> PaperRecord | None:
            if q in cache:
                return cache[q]
            async with semaphore:
                hit = await _lookup_europepmc(client, settings, q)
                cache[q] = hit
                return hit

        async def enrich_one(ds: DatasetRecord) -> DatasetRecord:
            dois, pmids, pmcids = extract_paper_identifiers(ds.candidate_paper_refs)
            queries: list[str] = []
            for doi in dois[:3]:
                queries.append(f'DOI:"{doi}"')
            for pmcid in pmcids[:2]:
                queries.append(f"PMCID:{pmcid}")
            for pmid in pmids[:2]:
                queries.append(f"EXT_ID:{pmid} AND SRC:MED")

            raw_papers: list[PaperRecord] = []
            for q in queries:
                paper = await resolve_query(q)
                if paper is not None:
                    raw_papers.append(paper)

            if not raw_papers and dois:
                raw_papers.append(PaperRecord(doi=dois[0], url=f"https://doi.org/{dois[0]}"))

            ds.papers = deduplicate_papers(raw_papers)
            return ds

        return await asyncio.gather(*(enrich_one(d) for d in datasets))
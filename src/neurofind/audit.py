from __future__ import annotations

import re
from collections import Counter, defaultdict

from neurofind.models import (
    ArchiveAuditStats,
    AuditReport,
    CrossArchiveSiblingGroup,
    DatasetRecord,
)


def _compute_stats(records: list[DatasetRecord]) -> ArchiveAuditStats:
    return ArchiveAuditStats(
        total_datasets=len(records),
        with_species=sum(1 for r in records if r.raw_species or r.species_terms),
        with_normalized_species=sum(1 for r in records if r.species_terms),
        with_anatomy_terms=sum(1 for r in records if r.anatomy_terms),
        with_modalities=sum(1 for r in records if r.modality_terms),
        with_paper_ref=sum(1 for r in records if r.papers),
        with_resolved_abstract=sum(1 for r in records if any(p.abstract for p in r.papers)),
        with_license=sum(1 for r in records if r.license),
        with_subject_count=sum(1 for r in records if r.num_subjects is not None),
    )


def _sibling_keys(rec: DatasetRecord) -> list[str]:
    keys: list[str] = []
    for p in rec.papers:
        if p.doi:
            keys.append(f"paper_doi:{p.doi.strip().lower()}")
        if p.pmcid:
            keys.append(f"paper_pmcid:{p.pmcid.strip().upper()}")
        if p.pmid:
            keys.append(f"paper_pmid:{p.pmid.strip()}")
    norm_title = " ".join(re.sub(r"[^\w\s]", " ", rec.title.lower()).split())
    if len(norm_title) >= 25:
        keys.append(f"title:{norm_title}")
    return keys


def find_cross_archive_siblings(records: list[DatasetRecord]) -> list[CrossArchiveSiblingGroup]:
    n = len(records)
    if n < 2:
        return []

    key_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        for k in _sibling_keys(rec):
            key_buckets[k].append(idx)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    active_reasons: dict[int, set[str]] = defaultdict(set)
    for key, idxs in key_buckets.items():
        sources = {records[i].source for i in idxs}
        # Only link when multiple archives share a key and it's not an overly broad generic citation
        if len(sources) > 1 and len(idxs) <= 6:
            first = idxs[0]
            for other in idxs[1:]:
                union(first, other)
            active_reasons[first].add(key)

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        components[find(idx)].append(idx)

    merged_reasons: dict[int, set[str]] = defaultdict(set)
    for rep_idx, reasons in active_reasons.items():
        merged_reasons[find(rep_idx)].update(reasons)

    groups: list[CrossArchiveSiblingGroup] = []
    for root, member_idxs in components.items():
        if len({records[i].source for i in member_idxs}) > 1:
            uids = sorted(records[i].uid for i in member_idxs)
            reasons = sorted(merged_reasons.get(root, set()))
            groups.append(CrossArchiveSiblingGroup(match_reasons=reasons, uids=uids))

    groups.sort(key=lambda g: g.uids[0])
    return groups


def generate_audit_report(records: list[DatasetRecord]) -> AuditReport:
    by_source_grouped: dict[str, list[DatasetRecord]] = {}
    species_counter: Counter[str] = Counter()
    anatomy_counter: Counter[str] = Counter()
    modality_counter: Counter[str] = Counter()

    for rec in records:
        by_source_grouped.setdefault(rec.source, []).append(rec)
        for sp in rec.species_terms:
            species_counter[f"{sp.label} ({sp.curie})"] += 1
        for an in rec.anatomy_terms:
            anatomy_counter[f"{an.label} ({an.curie})"] += 1
        for mod in rec.modality_terms:
            modality_counter[mod.curie] += 1

    return AuditReport(
        overall=_compute_stats(records),
        by_source={src: _compute_stats(recs) for src, recs in sorted(by_source_grouped.items())},
        top_species=species_counter.most_common(10),
        top_anatomy=anatomy_counter.most_common(10),
        top_modalities=modality_counter.most_common(10),
        cross_archive_siblings=find_cross_archive_siblings(records),
    )
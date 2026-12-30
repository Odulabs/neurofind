from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from neurofind.audit import generate_audit_report
from neurofind.config import Settings
from neurofind.downloader import download_assets, format_bytes
from neurofind.embeddings import FastEmbedEncoder, TextEncoder
from neurofind.errors import (
    ArchiveConnectionError,
    EmptyIndexError,
    InvalidFilterError,
    NeurofindError,
    parse_dataset_identifier,
)
from neurofind.harvesters import (
    fetch_dandi_by_id,
    fetch_dandi_datasets,
    fetch_openneuro_by_id,
    fetch_openneuro_datasets,
    list_dandi_assets,
    list_openneuro_assets,
    resolve_papers_for_datasets,
    search_dandi_datasets,
    search_openneuro_datasets,
)
from neurofind.models import AssetRecord, DatasetRecord
from neurofind.ontologies import enrich_dataset_ontologies
from neurofind.store import NeurofindStore

import webbrowser
from neurofind.errors import DatasetNotFoundError
from neurofind.viewer import build_viewer_url, is_viewable_path

app = typer.Typer(
    name="neurofind",
    help="Cross-archive semantic search engine, FAIR auditor, and selective neurodata hub.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)

_VALID_SOURCES = {"dandi", "openneuro"}


def _fail(exc: NeurofindError) -> typer.Exit:
    body = f"[bold red]{exc.message}[/bold red]"
    if exc.hint:
        body += f"\n[dim]Hint: {exc.hint}[/dim]"
    err_console.print(Panel(body, title="neurofind error", border_style="red", expand=False))
    return typer.Exit(code=exc.exit_code)


def _load_encoder(skip_embeddings: bool, model_name: str) -> TextEncoder | None:
    if skip_embeddings:
        return None
    try:
        return FastEmbedEncoder(model_name)
    except Exception as exc:
        err_console.print(f"[yellow]Embedding model unavailable ({exc}); falling back to BM25.[/yellow]")
        return None


def _validate_sources(raw_sources: str) -> set[str]:
    wanted = {s.strip().lower() for s in raw_sources.split(",") if s.strip()}
    invalid = wanted - _VALID_SOURCES
    if not wanted or invalid:
        raise InvalidFilterError(
            f"Invalid source(s): {', '.join(sorted(invalid)) or '(empty)'}.",
            hint="Allowed sources are 'dandi' and 'openneuro' (e.g. --sources dandi,openneuro).",
            exit_code=2,
        )
    return wanted


def _validate_search_filters(
    source: str | None,
    min_subjects: int | None,
    limit: int,
) -> str | None:
    normalized_src: str | None = None
    if source is not None:
        normalized_src = source.strip().lower()
        if normalized_src not in _VALID_SOURCES:
            raise InvalidFilterError(
                f"Invalid --source '{source}'.",
                hint="Choose 'dandi' or 'openneuro'.",
                exit_code=2,
            )
    if min_subjects is not None and min_subjects < 0:
        raise InvalidFilterError("--min-subjects cannot be negative.", exit_code=2)
    if limit <= 0:
        raise InvalidFilterError("--limit must be at least 1.", exit_code=2)
    return normalized_src


def _resolve_glob_filter(glob_pattern: str | None, subject: str | None) -> str | None:
    if glob_pattern and subject:
        raise InvalidFilterError(
            "Pass either --glob or --subject, not both.",
            hint='Example: --subject hc4  OR  --glob "sub-hc4/*.bdf"',
            exit_code=2,
        )
    if subject:
        clean_sub = subject.strip()
        if not clean_sub.lower().startswith("sub-"):
            clean_sub = f"sub-{clean_sub}"
        return f"*{clean_sub}*"
    return glob_pattern


@app.command()
def sync(
    sources: str = typer.Option("dandi,openneuro", help="Comma-separated sources: dandi,openneuro"),
    resolve_papers: bool = typer.Option(True, "--resolve-papers/--no-resolve-papers", help="Resolve linked papers via Europe PMC"),
    incremental: bool = typer.Option(True, "--incremental/--full", help="Skip datasets already indexed at the same version"),
    skip_embeddings: bool = typer.Option(False, "--skip-embeddings", help="Index metadata without computing dense vector embeddings"),
    max_dandi: Optional[int] = typer.Option(None, help="Limit number of DANDI datasets to inspect"),
    max_openneuro: Optional[int] = typer.Option(None, help="Limit number of OpenNeuro datasets to inspect"),
    db: Optional[Path] = typer.Option(None, help="Custom SQLite database path"),
) -> None:
    """Harvest metadata from DANDI & OpenNeuro with incremental checkpointing."""
    try:
        wanted = _validate_sources(sources)
        if (max_dandi is not None and max_dandi <= 0) or (max_openneuro is not None and max_openneuro <= 0):
            raise InvalidFilterError("--max-dandi and --max-openneuro must be positive integers.", exit_code=2)

        settings = Settings.load(db_override=db)
        encoder = _load_encoder(skip_embeddings, settings.embedding_model)

        with NeurofindStore(settings.db_path) as store:
            skip_versions = store.get_existing_versions() if incremental else {}
            saved_total = 0
            source_errors: list[str] = []

            async def _checkpoint_batch(batch: list[DatasetRecord]) -> None:
                nonlocal saved_total
                deduped = list({r.uid: r for r in batch}.values())
                if resolve_papers:
                    deduped = await resolve_papers_for_datasets(deduped, settings)
                enriched = [enrich_dataset_ontologies(r) for r in deduped]
                saved_total += store.upsert_datasets(enriched, encoder=encoder)

            async def _run() -> None:
                with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
                    if "dandi" in wanted:
                        t = progress.add_task("Syncing DANDI Archive metadata (checkpointed)...", total=None)
                        try:
                            dandi_recs = await fetch_dandi_datasets(
                                settings,
                                max_records=max_dandi,
                                skip_versions=skip_versions,
                                on_batch=_checkpoint_batch,
                            )
                            progress.update(t, description=f"DANDI synced ({len(dandi_recs)} new/updated)")
                        except NeurofindError as exc:
                            source_errors.append(f"DANDI: {exc.message}")
                            progress.update(t, description=f"[red]DANDI stopped early: {exc.message}[/red]")

                    if "openneuro" in wanted:
                        t = progress.add_task("Syncing OpenNeuro GraphQL metadata (checkpointed)...", total=None)
                        try:
                            on_recs = await fetch_openneuro_datasets(
                                settings,
                                max_records=max_openneuro,
                                skip_versions=skip_versions,
                                on_batch=_checkpoint_batch,
                            )
                            progress.update(t, description=f"OpenNeuro synced ({len(on_recs)} new/updated)")
                        except NeurofindError as exc:
                            source_errors.append(f"OpenNeuro: {exc.message}")
                            progress.update(t, description=f"[red]OpenNeuro stopped early: {exc.message}[/red]")

            asyncio.run(_run())
            total_in_db = store.count_datasets()

        if source_errors and saved_total == 0:
            raise ArchiveConnectionError(
                " | ".join(source_errors),
                hint="Check your internet connection and re-run `neurofind sync` (already cached datasets remain safe).",
            )
        if source_errors:
            err_console.print(f"[yellow]Partial sync warning: {' | '.join(source_errors)}[/yellow]")

        console.print(
            f"[bold green]Saved {saved_total} new/updated datasets into {settings.db_path} "
            f"(total indexed: {total_in_db})[/bold green]"
        )
    except NeurofindError as exc:
        raise _fail(exc)


@app.command()
def search(
    query: str = typer.Argument("", help="Natural-language or keyword query"),
    source: Optional[str] = typer.Option(None, help="Filter by archive: dandi or openneuro"),
    species: Optional[str] = typer.Option(None, help="Filter by species name or NCBITaxon CURIE"),
    region: Optional[str] = typer.Option(None, help="Filter by brain region or UBERON CURIE"),
    modality: Optional[str] = typer.Option(None, help="Filter by modality code (eeg, ecephys, mri, ophys, ieeg...)"),
    min_subjects: Optional[int] = typer.Option(None, help="Minimum number of subjects"),
    has_paper: bool = typer.Option(False, "--has-paper", help="Only return datasets linked to a paper"),
    live: bool = typer.Option(False, "--live", help="Query remote DANDI/OpenNeuro APIs live and cache hits locally"),
    live_limit: int = typer.Option(30, help="Max live candidates to fetch per archive when --live is set"),
    limit: int = typer.Option(10, help="Maximum results to return"),
    skip_embeddings: bool = typer.Option(False, "--skip-embeddings", help="Use BM25 keyword search only"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON output"),
    db: Optional[Path] = typer.Option(None, help="Custom SQLite database path"),
) -> None:
    """Run hybrid semantic + ontology search locally, or push down to live APIs with --live."""
    try:
        norm_source = _validate_search_filters(source, min_subjects, limit)
        if live and not (query.strip() or modality or species or region):
            raise InvalidFilterError(
                "--live search requires a query string or at least one filter (--modality, --species, --region).",
                hint='Example: neurofind search "hippocampus" --live  OR  neurofind search "" --modality eeg --live',
                exit_code=2,
            )

        settings = Settings.load(db_override=db)
        encoder = _load_encoder(skip_embeddings or (not query.strip() and not live), settings.embedding_model)

        with NeurofindStore(settings.db_path) as store:
            if live:
                wanted_sources = {norm_source} if norm_source else _VALID_SOURCES

                async def _live_pull() -> tuple[list[DatasetRecord], list[str]]:
                    pulled_by_uid: dict[str, DatasetRecord] = {}
                    warnings: list[str] = []
                    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
                        if "dandi" in wanted_sources:
                            t = progress.add_task("Querying live DANDI Archive...", total=None)
                            try:
                                dandi_hits = await search_dandi_datasets(
                                    settings,
                                    query=query,
                                    species=species,
                                    region=region,
                                    modality=modality,
                                    max_records=live_limit,
                                )
                                for rec in dandi_hits:
                                    pulled_by_uid[rec.uid] = rec
                                progress.update(t, description=f"DANDI returned {len(dandi_hits)} live candidates")
                            except NeurofindError as exc:
                                if exc.__class__.__name__ == "RemoteSearchSyntaxError":
                                    raise
                                warnings.append(f"DANDI: {exc.message}")
                                progress.update(t, description=f"[yellow]DANDI failed: {exc.message}[/yellow]")

                        if "openneuro" in wanted_sources:
                            t = progress.add_task("Querying live OpenNeuro GraphQL...", total=None)
                            try:
                                on_query = " ".join(x for x in (query.strip(), region or "", species or "") if x).strip()
                                on_hits = await search_openneuro_datasets(
                                    settings,
                                    query=on_query,
                                    modality=modality,
                                    max_records=live_limit,
                                )
                                for rec in on_hits:
                                    pulled_by_uid[rec.uid] = rec
                                progress.update(t, description=f"OpenNeuro returned {len(on_hits)} live candidates")
                            except NeurofindError as exc:
                                warnings.append(f"OpenNeuro: {exc.message}")
                                progress.update(t, description=f"[yellow]OpenNeuro failed: {exc.message}[/yellow]")

                        pulled = list(pulled_by_uid.values())
                        if pulled:
                            t = progress.add_task("Resolving papers & normalizing ontologies...", total=None)
                            pulled = await resolve_papers_for_datasets(pulled, settings)
                            pulled = [enrich_dataset_ontologies(r) for r in pulled]
                            progress.update(t, description=f"Cached {len(pulled)} live datasets")
                    return pulled, warnings

                live_records, live_warnings = asyncio.run(_live_pull())
                if live_warnings and not live_records and store.count_datasets() == 0:
                    raise ArchiveConnectionError(
                        " | ".join(live_warnings),
                        hint="Check your internet connection or verify query syntax.",
                    )
                for w in live_warnings:
                    err_console.print(f"[yellow]Live query warning ({w}) — falling back to available/cached data.[/yellow]")
                if live_records:
                    store.upsert_datasets(live_records, encoder=encoder)

            if store.count_datasets() == 0:
                raise EmptyIndexError(
                    f"Local index '{settings.db_path}' is empty.",
                    hint="Run `neurofind sync` to build the local index, or add `--live` to search remote APIs directly.",
                )

            hits = store.search(
                query,
                source=norm_source,
                species=species,
                region=region,
                modality=modality,
                min_subjects=min_subjects,
                has_paper=has_paper,
                limit=limit,
                encoder=encoder,
            )

        if json_output:
            console.print_json(json.dumps([h.model_dump() for h in hits]))
            return

        if not hits:
            tip = "Try broadening filters or adding `--live` to search remote archives." if not live else "Try simpler keywords or fewer ontology filters."
            console.print(f"[yellow]No matching datasets found. {tip}[/yellow]")
            return

        for idx, hit in enumerate(hits, start=1):
            ds = hit.dataset
            sp = ", ".join(f"{t.label} ({t.curie})" for t in ds.species_terms) or "Unspecified"
            reg = ", ".join(f"{t.label} ({t.curie})" for t in ds.anatomy_terms) or "Unspecified"
            mods = ", ".join(t.curie for t in ds.modality_terms) or "Unspecified"
            paper_str = ", ".join(p.doi or p.pmcid or p.pmid or p.url or "" for p in ds.papers if p.doi or p.pmcid or p.pmid or p.url) or "None"

            body = (
                f"[bold]{ds.title}[/bold]\n"
                f"[cyan]Species:[/cyan] {sp}\n"
                f"[cyan]Regions:[/cyan] {reg}\n"
                f"[cyan]Modalities:[/cyan] {mods}  |  [cyan]Subjects:[/cyan] {ds.num_subjects if ds.num_subjects is not None else '?'}\n"
                f"[cyan]Papers:[/cyan] {paper_str}\n"
                f"[cyan]Inspect:[/cyan] [green]neurofind assets {ds.uid}[/green]"
            )
            console.print(
                Panel(
                    body,
                    title=f"[{idx}] {ds.uid}  (score={hit.score:.2f} | bm25={hit.bm25_score:.2f} | sem={hit.semantic_score:.2f})",
                    subtitle=ds.url,
                    expand=False,
                )
            )
    except NeurofindError as exc:
        raise _fail(exc)


@app.command()
def show(
    identifier: str = typer.Argument(..., help="Dataset UID or accession (e.g. DANDI:000409, 000409, ds002778)"),
    refresh: bool = typer.Option(False, "--refresh", help="Force re-fetch from remote DANDI/OpenNeuro API"),
    offline: bool = typer.Option(False, "--offline", help="Only check local index; never call remote APIs"),
    skip_embeddings: bool = typer.Option(False, "--skip-embeddings", help="Skip computing embedding if fetched remotely"),
    db: Optional[Path] = typer.Option(None, help="Custom SQLite database path"),
) -> None:
    """Display full normalized metadata for a dataset (fetches live & caches if missing locally)."""
    try:
        source, source_id = parse_dataset_identifier(identifier)
        canonical_uid = f"{'DANDI' if source == 'dandi' else 'OpenNeuro'}:{source_id}"
        settings = Settings.load(db_override=db)

        with NeurofindStore(settings.db_path) as store:
            rec = None if refresh else (store.get_by_uid(canonical_uid) or store.get_by_uid(source_id))
            if rec is None:
                if offline:
                    from neurofind.errors import DatasetNotFoundError

                    raise DatasetNotFoundError(
                        f"Dataset '{canonical_uid}' is not in your local index.",
                        hint="Remove `--offline` to fetch it directly from the remote archive.",
                    )

                async def _fetch_single() -> DatasetRecord:
                    if source == "dandi":
                        fetched = await fetch_dandi_by_id(settings, source_id)
                    else:
                        fetched = await fetch_openneuro_by_id(settings, source_id)
                    resolved = await resolve_papers_for_datasets([fetched], settings)
                    return enrich_dataset_ontologies(resolved[0])

                with console.status(f"Fetching {canonical_uid} from {source} API..."):
                    rec = asyncio.run(_fetch_single())
                encoder = _load_encoder(skip_embeddings, settings.embedding_model)
                store.upsert_datasets([rec], encoder=encoder)
                err_console.print(f"[dim]Cached {rec.uid} into {settings.db_path}[/dim]")

        console.print_json(rec.model_dump_json())
    except NeurofindError as exc:
        raise _fail(exc)


@app.command()
def assets(
    identifier: str = typer.Argument(..., help="Dataset UID or accession (e.g. DANDI:000409, ds002778)"),
    glob: Optional[str] = typer.Option(None, "--glob", "-g", help='Filter paths by glob pattern (e.g. "*.bdf" or "sub-hc4/*")'),
    subject: Optional[str] = typer.Option(None, "--subject", "-s", help="Filter by subject label (e.g. hc4 or sub-hc4)"),
    version: Optional[str] = typer.Option(None, help="Specific Dandiset version or OpenNeuro snapshot tag"),
    limit: int = typer.Option(40, help="Maximum file rows to display"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON output"),
) -> None:
    """List remote files and sizes inside a DANDI or OpenNeuro dataset without downloading."""
    try:
        if limit <= 0:
            raise InvalidFilterError("--limit must be at least 1.", exit_code=2)
        source, source_id = parse_dataset_identifier(identifier)
        pattern = _resolve_glob_filter(glob, subject)
        settings = Settings.load()

        async def _list() -> tuple[str, list[AssetRecord]]:
            if source == "dandi":
                return await list_dandi_assets(settings, source_id, version=version, glob_pattern=pattern)
            return await list_openneuro_assets(settings, source_id, version=version, glob_pattern=pattern)

        with console.status(f"Listing assets for {source}:{source_id}..."):
            resolved_ver, items = asyncio.run(_list())

        if json_output:
            console.print_json(json.dumps([a.model_dump() for a in items[:limit]]))
            return

        if not items:
            console.print("[yellow]No matching files found for the given filter.[/yellow]")
            return

        total_size = sum(a.size_bytes for a in items)
        table = Table(title=f"{'DANDI' if source == 'dandi' else 'OpenNeuro'}:{source_id} (v{resolved_ver})")
        table.add_column("Path", style="cyan")
        table.add_column("Size", justify="right", style="green")

        for item in items[:limit]:
            table.add_row(item.path, format_bytes(item.size_bytes))

        console.print(table)
        shown = min(len(items), limit)
        console.print(f"Showing {shown} of {len(items)} matching file(s) | Total size: [bold]{format_bytes(total_size)}[/bold]")
    except NeurofindError as exc:
        raise _fail(exc)


@app.command()
def pull(
    identifier: str = typer.Argument(..., help="Dataset UID or accession (e.g. DANDI:000409, ds002778)"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Target directory (default: ./downloads/<id>)"),
    glob: Optional[str] = typer.Option(None, "--glob", "-g", help='Only download paths matching glob (e.g. "sub-01/**")'),
    subject: Optional[str] = typer.Option(None, "--subject", "-s", help="Only download a single subject (e.g. hc4 or sub-hc4)"),
    version: Optional[str] = typer.Option(None, help="Specific Dandiset version or OpenNeuro snapshot tag"),
    max_files: Optional[int] = typer.Option(None, help="Maximum number of files to download"),
    max_mb: float = typer.Option(500.0, help="Safety threshold in MB requiring confirmation unless --yes is passed"),
    concurrency: int = typer.Option(4, help="Concurrent file downloads"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview files and total download size without downloading"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt even if size exceeds --max-mb"),
) -> None:
    """Selectively download files from DANDI or OpenNeuro with size guardrails & resume support."""
    try:
        if max_files is not None and max_files <= 0:
            raise InvalidFilterError("--max-files must be at least 1.", exit_code=2)
        if max_mb <= 0:
            raise InvalidFilterError("--max-mb must be positive.", exit_code=2)

        source, source_id = parse_dataset_identifier(identifier)
        pattern = _resolve_glob_filter(glob, subject)
        settings = Settings.load()
        dest_dir = out if out is not None else Path("downloads") / source_id

        async def _list() -> tuple[str, list[AssetRecord]]:
            if source == "dandi":
                return await list_dandi_assets(
                    settings, source_id, version=version, glob_pattern=pattern, max_assets=max_files
                )
            return await list_openneuro_assets(
                settings, source_id, version=version, glob_pattern=pattern, max_assets=max_files
            )

        with console.status(f"Inspecting remote files for {source}:{source_id}..."):
            resolved_ver, selected = asyncio.run(_list())

        if not selected:
            console.print("[yellow]No matching remote files found. Adjust --glob or --subject.[/yellow]")
            return

        total_bytes = sum(a.size_bytes for a in selected)
        total_mb = total_bytes / (1024 * 1024)
        console.print(
            f"[cyan]Matched {len(selected)} file(s)[/cyan] in [bold]{source}:{source_id} (v{resolved_ver})[/bold] "
            f"| Total size: [bold green]{format_bytes(total_bytes)}[/bold green] -> {dest_dir}"
        )

        if dry_run:
            for item in selected[:25]:
                console.print(f"  [dim]{item.path}[/dim] ({format_bytes(item.size_bytes)})")
            if len(selected) > 25:
                console.print(f"  ... and {len(selected) - 25} more file(s)")
            console.print("[green]Dry run complete. No files downloaded.[/green]")
            return

        if total_mb > max_mb and not yes:
            confirmed = typer.confirm(
                f"Download size ({format_bytes(total_bytes)}) exceeds {max_mb:.0f} MB guardrail. Continue?",
                default=False,
            )
            if not confirmed:
                console.print("[yellow]Download cancelled. Use --glob, --subject, or --max-files to pull a smaller slice.[/yellow]")
                raise typer.Exit(code=0)

        summary = asyncio.run(download_assets(selected, dest_dir, concurrency=concurrency))

        console.print(
            f"[bold green]Pull complete:[/bold green] {summary.downloaded} downloaded "
            f"({format_bytes(summary.bytes_downloaded)}), {summary.skipped} skipped (already complete)."
        )
        if summary.failed:
            for path, err in summary.failed[:10]:
                err_console.print(f"[red]Failed:[/red] {path} ({err})")
            raise ArchiveConnectionError(
                f"{len(summary.failed)} file(s) failed to download.",
                hint="Re-run the same `neurofind pull` command—completed files will be skipped automatically.",
            )
    except NeurofindError as exc:
        raise _fail(exc)


@app.command()
def view(
    identifier: str = typer.Argument(..., help="Dataset UID or accession (e.g. DANDI:000028, ds000107)"),
    glob: Optional[str] = typer.Option(None, "--glob", "-g", help='Filter asset path by glob (e.g. "*.nii.gz" or "*094534.nwb")'),
    subject: Optional[str] = typer.Option(None, "--subject", "-s", help="Filter by subject label"),
    index: int = typer.Option(0, help="0-based index among matching viewable assets"),
    version: Optional[str] = typer.Option(None, help="Specific Dandiset version or OpenNeuro snapshot tag"),
    open_browser: bool = typer.Option(False, "--open", help="Open the generated viewer link in your default browser"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON output"),
) -> None:
    """Generate a direct Neurosift (.nwb) or Neuroglancer (.zarr/.nii) browser viewer link."""
    try:
        if index < 0:
            raise InvalidFilterError("--index cannot be negative.", exit_code=2)
        source, source_id = parse_dataset_identifier(identifier)
        pattern = _resolve_glob_filter(glob, subject)
        settings = Settings.load()

        async def _list() -> tuple[str, list[AssetRecord]]:
            if source == "dandi":
                return await list_dandi_assets(settings, source_id, version=version, glob_pattern=pattern)
            return await list_openneuro_assets(settings, source_id, version=version, glob_pattern=pattern)

        with console.status(f"Locating viewable assets for {source}:{source_id}..."):
            resolved_ver, all_assets = asyncio.run(_list())

        candidates = all_assets if glob else [a for a in all_assets if is_viewable_path(a.path)]
        if not candidates:
            raise DatasetNotFoundError(
                f"No browser-viewable (.nwb, .zarr, .nii, .nii.gz) assets found in {source}:{source_id}.",
                hint=f"Inspect all files with `neurofind assets {source_id}` or download locally with `neurofind pull {source_id}`.",
            )
        if index >= len(candidates):
            raise InvalidFilterError(
                f"--index {index} is out of range (found {len(candidates)} matching asset(s)).",
                exit_code=2,
            )

        chosen = candidates[index]
        viewer_name, viewer_url = build_viewer_url(chosen, source=source, source_id=source_id)

        if open_browser:
            webbrowser.open(viewer_url)

        if json_output:
            console.print_json(
                json.dumps(
                    {
                        "uid": chosen.uid,
                        "version": resolved_ver,
                        "path": chosen.path,
                        "size_bytes": chosen.size_bytes,
                        "viewer": viewer_name,
                        "url": viewer_url,
                    }
                )
            )
            return

        console.print(
            f"[bold cyan]{chosen.uid}[/bold cyan] (v{resolved_ver}) | "
            f"[bold]{chosen.path}[/bold] | {viewer_name} ({format_bytes(chosen.size_bytes)})"
        )
        print(viewer_url)
        if viewer_name == "Neuroglancer":
            console.print(
                "[dim]Note: Browser loading depends on the archive host allowing CORS and HTTP byte-range requests.[/dim]"
            )
    except NeurofindError as exc:
        raise _fail(exc)
    

@app.command()
def audit(
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write full audit report to JSON file"),
    db: Optional[Path] = typer.Option(None, help="Custom SQLite database path"),
) -> None:
    """Audit FAIR metadata completeness & cross-archive siblings across DANDI and OpenNeuro."""
    try:
        settings = Settings.load(db_override=db)
        with NeurofindStore(settings.db_path) as store:
            records = store.list_all()

        if not records:
            raise EmptyIndexError(
                f"Database '{settings.db_path}' is empty.",
                hint="Run `neurofind sync` first before running an audit.",
            )

        report = generate_audit_report(records)

        table = Table(title="FAIR Metadata Completeness Audit")
        table.add_column("Metric", style="cyan")
        table.add_column("Overall", justify="right")
        for src in report.by_source:
            table.add_column(src.upper(), justify="right")

        def pct(n: int, total: int) -> str:
            return f"{n}/{total} ({(100 * n / total):.1f}%)" if total else "0/0 (0.0%)"

        fields = [
            ("Total Datasets", lambda s: str(s.total_datasets)),
            ("Normalized Species (NCBITaxon)", lambda s: pct(s.with_normalized_species, s.total_datasets)),
            ("Normalized Anatomy (Uberon)", lambda s: pct(s.with_anatomy_terms, s.total_datasets)),
            ("Controlled Modalities", lambda s: pct(s.with_modalities, s.total_datasets)),
            ("Linked Paper / DOI Ref", lambda s: pct(s.with_paper_ref, s.total_datasets)),
            ("Resolved Abstract (Europe PMC)", lambda s: pct(s.with_resolved_abstract, s.total_datasets)),
            ("Subject Count Present", lambda s: pct(s.with_subject_count, s.total_datasets)),
            ("License Present", lambda s: pct(s.with_license, s.total_datasets)),
        ]
        for label, fn in fields:
            row = [label, fn(report.overall), *(fn(report.by_source[src]) for src in report.by_source)]
            table.add_row(*row)

        console.print(table)

        sibling_count = len(report.cross_archive_siblings)
        console.print(f"\n[cyan]Cross-Archive Sibling Groups (DANDI <-> OpenNeuro):[/cyan] {sibling_count}")
        for grp in report.cross_archive_siblings[:5]:
            console.print(f"  • {', '.join(grp.uids)}  [dim]({', '.join(grp.match_reasons)})[/dim]")

        if output is not None:
            try:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            except OSError as exc:
                raise NeurofindError(f"Could not write audit report to '{output}': {exc}") from exc
            console.print(f"[green]Saved audit report to {output}[/green]")
    except NeurofindError as exc:
        raise _fail(exc)


def main() -> None:
    app(windows_expand_args=False)
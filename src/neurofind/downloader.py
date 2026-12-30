from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import httpx
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from neurofind.errors import NeurofindError
from neurofind.models import AssetRecord


@dataclass
class DownloadSummary:
    downloaded: int = 0
    skipped: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    bytes_downloaded: int = 0


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if value < 1024.0 or unit == "PB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size} B"


def safe_asset_destination(dest_root: Path, relative_path: str) -> Path:
    posix = PurePosixPath(relative_path.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise NeurofindError(f"Refusing unsafe asset path outside target directory: '{relative_path}'")
    root_resolved = dest_root.resolve()
    target = (root_resolved / Path(*posix.parts)).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise NeurofindError(f"Refusing asset path escaping target directory: '{relative_path}'") from exc
    return target


async def download_assets(
    assets: list[AssetRecord],
    dest_root: Path,
    *,
    concurrency: int = 4,
    timeout_sec: float = 120.0,
    max_retries: int = 3,
    transport: httpx.AsyncBaseTransport | None = None,
) -> DownloadSummary:
    dest_root.mkdir(parents=True, exist_ok=True)
    summary = DownloadSummary()
    semaphore = asyncio.Semaphore(max(1, concurrency))

    total_expected = sum(max(0, a.size_bytes) for a in assets)

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
    ) as progress:
        overall_task = progress.add_task(
            f"Downloading {len(assets)} file(s)",
            total=total_expected if total_expected > 0 else None,
        )

        client_kwargs: dict[str, object] = {
            "timeout": timeout_sec,
            "follow_redirects": True,
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        async with httpx.AsyncClient(**client_kwargs) as client:  # type: ignore[arg-type]
            async def fetch_one(asset: AssetRecord) -> None:
                target = safe_asset_destination(dest_root, asset.path)
                target.parent.mkdir(parents=True, exist_ok=True)

                if target.exists() and asset.size_bytes > 0 and target.stat().st_size == asset.size_bytes:
                    summary.skipped += 1
                    progress.advance(overall_task, asset.size_bytes)
                    return

                part_path = Path(f"{target}.part")
                urls_to_try = [asset.download_url, *asset.fallback_urls]
                last_error = "Download failed"

                async with semaphore:
                    for url in urls_to_try:
                        delay = 1.0
                        for attempt in range(max_retries):
                            written_this_attempt = 0
                            try:
                                async with client.stream("GET", url) as resp:
                                    if resp.status_code in (401, 403):
                                        last_error = f"HTTP {resp.status_code} access denied"
                                        break
                                    if resp.status_code == 404:
                                        last_error = "HTTP 404 not found"
                                        break
                                    if resp.status_code in (429, 500, 502, 503, 504):
                                        raise httpx.HTTPStatusError(
                                            f"Transient HTTP {resp.status_code}",
                                            request=resp.request,
                                            response=resp,
                                        )
                                    resp.raise_for_status()

                                    with part_path.open("wb") as fh:
                                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                                            fh.write(chunk)
                                            written_this_attempt += len(chunk)
                                            progress.advance(overall_task, len(chunk))

                                os.replace(part_path, target)
                                summary.downloaded += 1
                                summary.bytes_downloaded += written_this_attempt
                                return
                            except (httpx.HTTPError, httpx.TimeoutException, OSError) as exc:
                                if written_this_attempt > 0:
                                    progress.advance(overall_task, -written_this_attempt)
                                last_error = str(exc)
                                if attempt < max_retries - 1:
                                    await asyncio.sleep(delay)
                                    delay *= 2

                    if part_path.exists():
                        part_path.unlink(missing_ok=True)
                    summary.failed.append((asset.path, last_error))

            await asyncio.gather(*(fetch_one(a) for a in assets))

    return summary
from pathlib import Path
import httpx
import pytest

from neurofind.downloader import download_assets, format_bytes, safe_asset_destination
from neurofind.errors import NeurofindError
from neurofind.models import AssetRecord


def test_format_bytes() -> None:
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(5 * 1024 * 1024) == "5.0 MB"


def test_safe_asset_destination_blocks_path_traversal(tmp_path: Path) -> None:
    safe = safe_asset_destination(tmp_path, "sub-01/eeg/sub-01_eeg.edf")
    assert safe == (tmp_path / "sub-01" / "eeg" / "sub-01_eeg.edf").resolve()

    with pytest.raises(NeurofindError):
        safe_asset_destination(tmp_path, "../../etc/passwd")

    with pytest.raises(NeurofindError):
        safe_asset_destination(tmp_path, "/absolute/path.nwb")


@pytest.mark.asyncio
async def test_download_assets_streams_skips_existing_and_handles_403(tmp_path: Path) -> None:
    existing = tmp_path / "sub-01" / "already.txt"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"hello")

    def handler(request: httpx.Request) -> httpx.Response:
        if "file1" in str(request.url):
            return httpx.Response(200, content=b"new-nwb-bytes")
        return httpx.Response(403, content=b"Forbidden")

    assets = [
        AssetRecord(
            uid="OpenNeuro:ds002778",
            path="sub-01/already.txt",
            size_bytes=5,
            download_url="https://example.org/already",
        ),
        AssetRecord(
            uid="OpenNeuro:ds002778",
            path="sub-01/file1.json",
            size_bytes=13,
            download_url="https://example.org/file1",
        ),
        AssetRecord(
            uid="OpenNeuro:ds002778",
            path="sub-01/restricted.edf",
            size_bytes=10,
            download_url="https://example.org/restricted",
        ),
    ]

    summary = await download_assets(
        assets,
        tmp_path,
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )

    assert summary.skipped == 1
    assert summary.downloaded == 1
    assert summary.bytes_downloaded == 13
    assert len(summary.failed) == 1
    assert summary.failed[0][0] == "sub-01/restricted.edf"
    assert (tmp_path / "sub-01" / "file1.json").read_bytes() == b"new-nwb-bytes"
    assert not (tmp_path / "sub-01" / "file1.json.part").exists()
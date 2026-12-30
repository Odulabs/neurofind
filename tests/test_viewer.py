import json
from urllib.parse import unquote

import pytest

from neurofind.errors import InvalidFilterError
from neurofind.models import AssetRecord
from neurofind.viewer import build_viewer_url, is_viewable_path


def test_is_viewable_path() -> None:
    assert is_viewable_path("sub-01/ses-01/anat/sub-01_T1w.nii.gz") is True
    assert is_viewable_path("sub-m01/session.nwb") is True
    assert is_viewable_path("micr/sample.ome.zarr") is True
    assert is_viewable_path("dataset_description.json") is False
    assert is_viewable_path("sub-pd9/eeg/sub-pd9_eeg.bdf") is False


def test_build_viewer_url_routes_nwb_to_neurosift() -> None:
    asset = AssetRecord(
        uid="DANDI:000003",
        path="sub-01/sample.nwb",
        size_bytes=8_000_000,
        download_url="https://api.dandiarchive.org/api/assets/abc-123/download/",
        version="0.261122.2143",
    )
    viewer, url = build_viewer_url(asset, source="dandi", source_id="000003")
    assert viewer == "Neurosift"
    assert url.startswith("https://neurosift.app/nwb?url=")
    assert "dandisetId=000003" in url
    assert "dandisetVersion=0.261122.2143" in url


def test_build_viewer_url_routes_openneuro_nifti_to_openneuro_viewer() -> None:
    nii_asset = AssetRecord(
        uid="OpenNeuro:ds000107",
        path="sub-49/anat/sub-49_T1w.nii.gz",
        size_bytes=6_000_000,
        download_url="https://s3.amazonaws.com/openneuro.org/ds000107/sub-49/anat/sub-49_T1w.nii.gz",
        version="00001",
    )
    viewer, url = build_viewer_url(nii_asset, source="openneuro", source_id="ds000107")
    assert viewer == "OpenNeuro Viewer"
    assert url == "https://openneuro.org/datasets/ds000107/versions/00001/file-display/sub-49:anat:sub-49_T1w.nii.gz"


def test_build_viewer_url_routes_zarr_to_neuroglancer() -> None:
    zarr_asset = AssetRecord(
        uid="DANDI:000108",
        path="micr/sample.ome.zarr",
        size_bytes=100_000_000,
        download_url="https://dandiarchive.s3.amazonaws.com/zarr/abc/",
        version="draft",
    )
    viewer, url = build_viewer_url(zarr_asset, source="dandi", source_id="000108")
    assert viewer == "Neuroglancer"
    state = json.loads(unquote(url.split("#!", 1)[1]))
    assert state["layers"][0]["source"] == "https://dandiarchive.s3.amazonaws.com/zarr/abc/|zarr:"


def test_build_viewer_url_rejects_eeg_bdf() -> None:
    eeg_asset = AssetRecord(
        uid="OpenNeuro:ds002778",
        path="sub-pd9/ses-on/eeg/sub-pd9_ses-on_task-rest_eeg.bdf",
        size_bytes=11_200_000,
        download_url="https://example.org/file.bdf",
        version="1.0.5",
    )
    with pytest.raises(InvalidFilterError):
        build_viewer_url(eeg_asset, source="openneuro", source_id="ds002778")
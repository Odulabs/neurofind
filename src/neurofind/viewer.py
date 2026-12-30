from __future__ import annotations

import json
import posixpath
from urllib.parse import quote

from neurofind.errors import InvalidFilterError
from neurofind.models import AssetRecord

NEUROSIFT_BASE = "https://neurosift.app/nwb"
NEUROGLANCER_BASE = "https://neuroglancer-demo.appspot.com/#!"
OPENNEURO_BASE = "https://openneuro.org/datasets"

_ZARR_SUFFIXES = (".ome.zarr", ".zarr")
_NIFTI_SUFFIXES = (".nii.gz", ".nii")


def is_viewable_path(path: str) -> bool:
    """Return True if an asset path can be routed to Neurosift, OpenNeuro Viewer, or Neuroglancer."""
    low = path.lower().rstrip("/")
    return (
        low.endswith(".nwb")
        or low.endswith(_ZARR_SUFFIXES)
        or low.endswith(_NIFTI_SUFFIXES)
    )


def build_neuroglancer_url(data_url: str, *, scheme: str, layer_name: str) -> str:
    """Build a shareable Neuroglancer URL using modern `|`-delimited pipeline syntax."""
    state = {
        "layers": [
            {
                "name": layer_name,
                "source": f"{data_url}|{scheme}:",
                "type": "image",
            }
        ]
    }
    return NEUROGLANCER_BASE + quote(json.dumps(state, separators=(",", ":")))


def build_neurosift_url(
    download_url: str,
    *,
    dandiset_id: str,
    version: str,
) -> str:
    """Build a direct Neurosift browser link for a public DANDI NWB asset."""
    return (
        f"{NEUROSIFT_BASE}?url={quote(download_url, safe='')}"
        f"&dandisetId={quote(dandiset_id, safe='')}"
        f"&dandisetVersion={quote(version, safe='')}"
    )


def build_openneuro_file_url(
    dataset_id: str,
    rel_path: str,
    *,
    version: str | None = None,
) -> str:
    """Build a direct OpenNeuro built-in file-display (NiiVue) URL for a NIfTI asset."""
    colon_path = rel_path.lstrip("/").replace("/", ":")
    encoded_path = quote(colon_path, safe=":")
    if version:
        return f"{OPENNEURO_BASE}/{dataset_id}/versions/{quote(version, safe='')}/file-display/{encoded_path}"
    return f"{OPENNEURO_BASE}/{dataset_id}/file-display/{encoded_path}"


def build_viewer_url(
    asset: AssetRecord,
    *,
    source: str,
    source_id: str,
) -> tuple[str, str]:
    """Return (viewer_name, browser_url) for a remote asset."""
    low = asset.path.lower().rstrip("/")
    layer_name = posixpath.basename(asset.path.rstrip("/")) or source_id

    if low.endswith(".nwb"):
        if source != "dandi":
            raise InvalidFilterError(
                f"Direct Neurosift links currently support DANDI NWB assets only (got {source}).",
                hint=f"Download locally with `neurofind pull {source_id}`.",
                exit_code=2,
            )
        ver = asset.version or "draft"
        return (
            "Neurosift",
            build_neurosift_url(
                asset.download_url,
                dandiset_id=source_id,
                version=ver,
            ),
        )

    if low.endswith(_ZARR_SUFFIXES):
        return (
            "Neuroglancer",
            build_neuroglancer_url(asset.download_url, scheme="zarr", layer_name=layer_name),
        )

    if low.endswith(_NIFTI_SUFFIXES):
        if source == "openneuro":
            return (
                "OpenNeuro Viewer",
                build_openneuro_file_url(source_id, asset.path, version=asset.version),
            )
        return (
            "Neuroglancer",
            build_neuroglancer_url(asset.download_url, scheme="nifti", layer_name=layer_name),
        )

    raise InvalidFilterError(
        f"'{asset.path}' cannot be opened directly in Neurosift, OpenNeuro Viewer, or Neuroglancer.",
        hint=f"Supported browser formats: .nwb (DANDI), .zarr/.ome.zarr, .nii/.nii.gz. Pull locally with: neurofind pull {source_id} --glob \"*{layer_name}\"",
        exit_code=2,
    )
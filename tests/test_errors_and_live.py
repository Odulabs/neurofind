from pathlib import Path
import httpx
import pytest
from typer.testing import CliRunner

from neurofind.cli import app
from neurofind.config import Settings
from neurofind.errors import (
    DatasetAccessError,
    DatasetNotFoundError,
    InvalidIdentifierError,
    RemoteSearchSyntaxError,
    parse_dataset_identifier,
)
from neurofind.harvesters.dandi import _get_json_with_retry, build_dandi_search_string
from neurofind.models import DatasetRecord
from neurofind.store import NeurofindStore

runner = CliRunner()


def test_parse_dataset_identifier_valid_and_invalid() -> None:
    assert parse_dataset_identifier("DANDI:000409") == ("dandi", "000409")
    assert parse_dataset_identifier("000409") == ("dandi", "000409")
    assert parse_dataset_identifier("OpenNeuro:DS002778") == ("openneuro", "ds002778")
    assert parse_dataset_identifier("ds002778") == ("openneuro", "ds002778")

    with pytest.raises(InvalidIdentifierError):
        parse_dataset_identifier("not-an-id")


def test_build_dandi_search_string_quotes_multiword_terms() -> None:
    q = build_dandi_search_string("hippocampus", species="Mus musculus", modality="ecephys")
    assert 'species:"Mus musculus"' in q
    assert "approach:electrophysiological" in q
    assert "hippocampus" in q


@pytest.mark.asyncio
async def test_dandi_http_error_mapping() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "bad-query" in str(request.url):
            return httpx.Response(400, json={"detail": 'Unknown search operator "specie".'})
        if "embargo" in str(request.url):
            return httpx.Response(403, json={"detail": "Embargoed dandiset"})
        return httpx.Response(404, json={"detail": "Not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(RemoteSearchSyntaxError):
            await _get_json_with_retry(client, "https://api.dandiarchive.org/api/dandisets/?search=bad-query", 2)
        with pytest.raises(DatasetAccessError):
            await _get_json_with_retry(client, "https://api.dandiarchive.org/api/dandisets/embargo/", 2)
        with pytest.raises(DatasetNotFoundError):
            await _get_json_with_retry(client, "https://api.dandiarchive.org/api/dandisets/999999/", 2)


def test_cli_error_cases_return_clean_exit_codes(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"

    res_bad_id = runner.invoke(app, ["show", "invalid-id", "--db", str(db)])
    assert res_bad_id.exit_code == 2

    res_empty_search = runner.invoke(app, ["search", "hippocampus", "--db", str(db)])
    assert res_empty_search.exit_code == 1

    res_bad_live = runner.invoke(app, ["search", "", "--live", "--db", str(db)])
    assert res_bad_live.exit_code == 2

    res_bad_source = runner.invoke(app, ["search", "eeg", "--source", "zenodo", "--db", str(db)])
    assert res_bad_source.exit_code == 2


def test_store_existing_versions_for_incremental_sync(tmp_path: Path) -> None:
    db = tmp_path / "inc.db"
    rec = DatasetRecord(
        uid="DANDI:000003",
        source="dandi",
        source_id="000003",
        version="0.261122.2143",
        title="Hippocampus test",
        url="https://dandiarchive.org/dandiset/000003",
        fetch_command="dandi download DANDI:000003",
    )
    with NeurofindStore(db) as store:
        store.upsert_datasets([rec])
        assert store.get_existing_versions() == {"DANDI:000003": "0.261122.2143"}
        assert store.count_datasets() == 1
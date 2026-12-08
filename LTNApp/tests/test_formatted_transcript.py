from pathlib import Path
from typing import TypedDict
from unittest.mock import MagicMock

import pytest

from ltnapp.formatted_transcript import FormattedTranscript
from ltnapp.model_client import LocalModel, ModelClient
from ltnapp.model_resource import ModelResult
from ltnapp.settings import PrjPaths


class TranscriptFile(TypedDict):
    path: Path
    text: str


@pytest.fixture
def gemma4_local_model() -> LocalModel:
    return LocalModel(verbose=True)


@pytest.fixture
def mock_model_client() -> ModelClient:
    mock_client = MagicMock(spec=ModelClient)
    mock_client.query.return_value = ModelResult(
        text="this is the result text",
        raw={"text": "this is the result text"},
    )
    return mock_client


@pytest.fixture
def test_transcript_file(sources_dir: Path) -> TranscriptFile:
    path = sources_dir / "test_audio_split_script.txt"
    text = path.read_text()

    return TranscriptFile(
        path=path,
        text=text,
    )


def test_transcript_from_file_default(
    test_transcript_file: TranscriptFile,
    mock_model_client: ModelClient,
):
    obj_transcript = FormattedTranscript.from_file(
        test_transcript_file["path"], mock_model_client
    )

    assert isinstance(obj_transcript, FormattedTranscript)
    assert obj_transcript.path == test_transcript_file["path"]
    assert obj_transcript.text == test_transcript_file["text"]
    assert len(obj_transcript.formats) == 0


def test_transcript_from_file_file_not_found(mock_model_client: ModelClient):
    mock_path: Path = MagicMock(spec=Path)
    mock_path.exists.return_value = False
    mock_path.is_file.return_value = False

    with pytest.raises(FileNotFoundError):
        FormattedTranscript.from_file(mock_path, mock_model_client)


def test_transcript_file_save(
    test_transcript_file: TranscriptFile,
    mock_model_client: ModelClient,
    tmp_path: Path,
):
    tmp_output_path = tmp_path / "saved_transcript.txt"

    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"], mock_model_client
    )
    assert isinstance(transcript, FormattedTranscript)

    saved_path = transcript.save(tmp_output_path)
    assert saved_path == tmp_output_path
    assert tmp_output_path.read_text(encoding="utf-8") == test_transcript_file["text"]


@pytest.mark.heavy
def test_transcript_format_readable(
    test_transcript_file: TranscriptFile,
    gemma4_local_model: ModelClient,
):
    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        gemma4_local_model,
        keep_results=True,
    )

    assert isinstance(gemma4_local_model, LocalModel)

    output_path = PrjPaths.TMP / "test_results"
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / test_transcript_file["path"].name

    transcript.readable_format()
    transcript.save(output_file)

    assert output_path.exists()
    assert output_file.read_text() == transcript.text
    assert transcript.text != test_transcript_file["text"]

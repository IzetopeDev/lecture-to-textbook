from pathlib import Path
from typing import TypedDict, cast
from unittest.mock import MagicMock

import pytest

from ltnapp.formatted_transcript import FormattedTranscript, TranscriptFormat
from ltnapp.model_client import LocalModel, ModelClient
from ltnapp.model_resource import ModelResult
from ltnapp.settings import PrjPaths


class TranscriptFile(TypedDict):
    path: Path
    text: str


TEST_RESULTS_DIR = PrjPaths.TMP / "test_results"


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
    path = sources_dir / "1 of 20 Marketing Basics Myles Bassell API Transcript first 10 min.txt"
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


def test_transcript_save_all_formats(
    test_transcript_file: TranscriptFile,
    mock_model_client: ModelClient,
    tmp_path: Path,
):
    save_dir = tmp_path / "formats"
    mock = cast(MagicMock, mock_model_client)
    mock.query.return_value = ModelResult(text="", raw={"text": ""})

    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        mock_model_client,
        save_all_formats=True,
        save_dir=save_dir,
    )

    obsidian = transcript.obsidian_format(stream=True)

    assert obsidian.save_all_formats is True
    assert obsidian.save_dir == save_dir

    folders = list(save_dir.iterdir())
    assert len(folders) == 1
    assert folders[0].is_dir()

    files = list(folders[0].iterdir())
    assert len(files) == 2
    assert all(file.is_file() for file in files)
    assert all(file.read_text(encoding="utf-8") == "" for file in files)
    assert {file.name for file in files} == {
        "readable_format-1.txt",
        "obsidian_format-2.txt",
    }


@pytest.mark.heavy
def test_transcript_format_readable(
    test_transcript_file: TranscriptFile,
    gemma4_local_model: ModelClient,
):
    assert isinstance(gemma4_local_model, LocalModel)

    save_dir = TEST_RESULTS_DIR / TranscriptFormat.READABLE.value
    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        gemma4_local_model,
        save_all_formats=True,
        save_dir=save_dir,
    )

    readable = transcript.readable_format(stream=True)

    assert readable.formats == (TranscriptFormat.READABLE,)
    assert readable.text != test_transcript_file["text"]

    saved_files = list((save_dir / test_transcript_file["path"].stem).iterdir())
    assert len(saved_files) == 1
    assert saved_files[0].read_text(encoding="utf-8") == readable.text


@pytest.mark.heavy
def test_transcript_format_obsidian(
    test_transcript_file: TranscriptFile,
    gemma4_local_model: ModelClient,
):
    assert isinstance(gemma4_local_model, LocalModel)

    save_dir = TEST_RESULTS_DIR / TranscriptFormat.OBSIDIAN.value
    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        gemma4_local_model,
        save_all_formats=True,
        save_dir=save_dir,
    )

    obsidian = transcript.obsidian_format(stream=True)
    assert obsidian.formats == (
        TranscriptFormat.READABLE,
        TranscriptFormat.OBSIDIAN,
    )
    assert obsidian.text != test_transcript_file["text"]
    
    saved_files = list((save_dir / test_transcript_file["path"].stem).iterdir())
    assert len(saved_files) == 2
    
    contents = [file.read_text(encoding="utf-8") for file in saved_files]
    assert len(set(contents)) == len(contents)


@pytest.mark.heavy
def test_transcript_format_reference(
    test_transcript_file: TranscriptFile,
    gemma4_local_model: ModelClient,
):
    assert isinstance(gemma4_local_model, LocalModel)

    save_dir = TEST_RESULTS_DIR / TranscriptFormat.REFERENCE.value
    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        gemma4_local_model,
        save_all_formats=True,
        save_dir=save_dir,
    )

    reference = transcript.reference_format(stream=True)

    assert reference.formats == (
        TranscriptFormat.READABLE,
        TranscriptFormat.REFERENCE,
    )
    assert reference.text != test_transcript_file["text"]

    saved_files = list((save_dir / test_transcript_file["path"].stem).iterdir())
    assert len(saved_files) == 2
    contents = [file.read_text(encoding="utf-8") for file in saved_files]
    assert len(set(contents)) == len(contents)


@pytest.mark.heavy
def test_transcript_format_headers(
    test_transcript_file: TranscriptFile,
    gemma4_local_model: ModelClient,
):
    assert isinstance(gemma4_local_model, LocalModel)

    save_dir = TEST_RESULTS_DIR / TranscriptFormat.HEADERS.value
    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        gemma4_local_model,
        save_all_formats=True,
        save_dir=save_dir,
    )

    headers = transcript.headers_format(stream=True)

    assert headers.formats == (
        TranscriptFormat.READABLE,
        TranscriptFormat.HEADERS,
    )
    assert headers.text != test_transcript_file["text"]

    saved_files = list((save_dir / test_transcript_file["path"].stem).iterdir())
    assert len(saved_files) == 2
    contents = [file.read_text(encoding="utf-8") for file in saved_files]
    assert len(set(contents)) == len(contents)


@pytest.mark.heavy
def test_transcript_format_lecture_notes(
    test_transcript_file: TranscriptFile,
    gemma4_local_model: ModelClient,
):
    assert isinstance(gemma4_local_model, LocalModel)

    save_dir = TEST_RESULTS_DIR / TranscriptFormat.LECTURE_NOTES.value
    transcript = FormattedTranscript.from_file(
        test_transcript_file["path"],
        gemma4_local_model,
        save_all_formats=True,
        save_dir=save_dir,
    )

    lecture_notes = transcript.lecture_notes_format(stream=True)

    assert lecture_notes.formats == (
        TranscriptFormat.READABLE,
        TranscriptFormat.HEADERS,
        TranscriptFormat.OBSIDIAN,
        TranscriptFormat.LECTURE_NOTES,
    )
    assert lecture_notes.text != test_transcript_file["text"]

    saved_files = list((save_dir / test_transcript_file["path"].stem).iterdir())
    assert len(saved_files) == 4
    contents = [file.read_text(encoding="utf-8") for file in saved_files]
    assert len(set(contents)) == len(contents)

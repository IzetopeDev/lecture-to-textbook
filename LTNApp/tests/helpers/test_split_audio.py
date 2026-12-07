from pathlib import Path

import ffmpeg
import pytest

from ltnapp.helpers import split_audio


def test_split_audio_default(sources_dir: Path):
    audio_chunks: list[Path] | Exception = split_audio(sources_dir / "test_audio_split.mp3")

    assert isinstance(audio_chunks, list)
    assert all(chunk.exists() for chunk in audio_chunks)
    assert len(audio_chunks) == 2

    total_duration = 0.0
    for chunk in audio_chunks:
        probe = ffmpeg.probe(chunk)
        total_duration += float(probe["format"]["duration"])

    assert total_duration >= 1580


def test_split_audio_5_min_chunks(sources_dir: Path):
    audio_chunks: list[Path] | Exception = split_audio(sources_dir / "test_audio_split.mp3", 5)

    assert isinstance(audio_chunks, list)
    assert all(chunk.exists() for chunk in audio_chunks)
    assert len(audio_chunks) == 6

    total_duration = 0.0
    for chunk in audio_chunks:
        probe = ffmpeg.probe(chunk)
        total_duration += float(probe["format"]["duration"])

    assert total_duration >= 1580


def test_split_audio_file_not_found():
    with pytest.raises(FileNotFoundError):
        split_audio(Path("./invalid_file.mp3"))

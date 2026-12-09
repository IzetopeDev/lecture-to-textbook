"""Logging setup and filesystem/audio utility helpers for LTNApp."""

from __future__ import annotations

import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import ffmpeg

from .settings import PrjPaths

__all__ = [
    "DLOG",
    "clear_tmp",
    "find_sentence_pos",
    "split_audio",
    "split_bullet_items",
    "write_to_file",
]

# SUGGEST:
# implement multiple loggers for granularity with DLOG as parent
# so that everything sends to DLOG and there will not be duplicate
# handlers watching and recording the same thing.

# REMINDER:
# only create new loggers in the same file as DLOG for easy traceability.

DLOG = logging.getLogger("LTNApp") # DLOG: Debug Logger, LTNApp: lecture to notes app.

_formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
_log_level = logging.DEBUG

class _ConsoleStreamHandler(logging.StreamHandler):
    """StreamHandler that dynamically resolves sys.stderr to support redirections and test capture."""

    def __init__(self) -> None:
        super().__init__(None)

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass


PrjPaths.LOGS.mkdir(parents=True, exist_ok=True)

if not DLOG.handlers:
    # TODO(once stable): change "a" to "w" to prevent over-accumulation of logs.
    _file_handler = logging.FileHandler(
        PrjPaths.LOGS / Path("debug.log"),
        "a",
        "utf-8",
        errors="backslashreplace",
    )
    _file_handler.setFormatter(_formatter)
    _file_handler.setLevel(_log_level)

    _stream_handler = _ConsoleStreamHandler()
    _stream_handler.setFormatter(_formatter)
    _stream_handler.setLevel(logging.INFO)  # NOTE: Decided that console logs should be more minimal, and should not like clog up the logs...

    DLOG.addHandler(_file_handler)
    DLOG.addHandler(_stream_handler)

DLOG.setLevel(_log_level)


def clear_tmp(
    target_dir: Path = PrjPaths.TMP,
) -> None:
    """Delete top-level files and symlinks inside a directory under ``PrjPaths.TMP``.

    Subdirectories and nested files are preserved. If ``target_dir`` is not
    relative to ``PrjPaths.TMP``, a warning is logged and no files are removed.

    Args:
        target_dir: Directory inside ``PrjPaths.TMP`` whose top-level files should be removed.
    """
    if not target_dir.is_relative_to(PrjPaths.TMP):
        DLOG.warning(f"Unable to clear tmp folder. Invalid path passed: {target_dir!s}. Operation Skipped")
        return

    DLOG.info(f"clearing {target_dir}")

    count = 0
    for child in target_dir.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()
            DLOG.debug(f"Cleared {child}")
            count += 1

    DLOG.info(f"Total files cleared: {count}")


def split_audio(
    path_audio_file: Path,
    chunk_length: int = 20,
    path_output: Path = PrjPaths.TMP_AUDIO_CHUNKS,
) -> list[Path]:
    """Split an audio file into chunks of a specified length.

    Args:
        path_audio_file: Path to the source audio file.
        chunk_length: Chunk length in minutes.
        path_output: Destination directory for generated audio chunks.

    Returns:
        List of paths to the created audio chunks.

    Raises:
        FileNotFoundError: If the source audio file does not exist.
        Exception: If FFmpeg probing or splitting fails.
    """

    DLOG.info(f"Splitting audio file: {path_audio_file} (chunk length: {chunk_length} min)")
    path_output.mkdir(parents=True, exist_ok=True)

    if not path_audio_file.exists():
        DLOG.error(f"Audio file not found: {path_audio_file}")
        raise FileNotFoundError()

    try:
        probe = ffmpeg.probe(path_audio_file)
    except ffmpeg.Error:
        DLOG.exception(f"FFmpeg probe passed an error for {path_audio_file}")
        raise
    except Exception:
        DLOG.exception(f"Uncaught exception during FFmpeg probe for {path_audio_file}")
        raise

    duration = float(probe["format"]["duration"])
    ext = str(probe["streams"][0]["codec_name"])

    DLOG.info(f"Audio file probed: duration={duration:.2f}s, format/codec={ext}")

    try:
        chunks: list[Path] = []
        ranges = list(range(0, math.ceil(duration), int(chunk_length * 60)))  # NOTE: hardcoded conversion to minutes!
        total_chunks = len(ranges)
        DLOG.info(f"Splitting into {total_chunks} chunk(s)...")

        clear_tmp(PrjPaths.TMP_AUDIO_CHUNKS)

        for i, start in enumerate(ranges):
            output_file = path_output / f"chunk{i}.{ext}"
            (
                ffmpeg
                .input(str(path_audio_file), ss=start, t=chunk_length * 60)  # NOTE: hardcoded conversion to minutes!
                .output(str(output_file))
                .overwrite_output()
                .run(quiet=True)
            )
            DLOG.info(f"Created audio chunk [{i + 1}/{total_chunks}]: {output_file}")
            chunks.append(output_file)

        DLOG.info(f"Successfully split audio file '{path_audio_file.name}' into {len(chunks)} chunk(s)")
    except Exception:
        DLOG.exception("Exception raised while splitting audio")
        raise

    return chunks


def write_to_file(
    text: str,
    destination: Path,
    qualifier: Any | None = None,
    filetype: str = ".txt",
    overwrite: bool = False,
) -> Path:
    """Write a string to a file inside destination.

    Args:
        text: The text to write.
        destination: The directory where the file will be saved.
        qualifier: Optional qualifier appended to the output filename.
        filetype: File extension for the output file.
        overwrite: Whether to overwrite an existing file instead of appending.

    Returns:
        Path to the written file.

    Raises:
        OSError: If an error occurs while writing the file.
    """

    start_time: float = time.perf_counter()

    try:
        destination.mkdir(parents=True, exist_ok=True)

        suffix = f"-{qualifier}" if qualifier is not None else ""
        final_file_path = destination / f"output{suffix}{filetype}"

        DLOG.info(f"Writing file: {final_file_path}")

        with open(
            final_file_path,
            "w" if overwrite else "a",
            encoding="utf-8",
        ) as file:
            file.write(text)

        elapsed = time.perf_counter() - start_time
        DLOG.info(f"Done in {elapsed:.2f}s: {final_file_path}")
        return final_file_path

    except OSError:
        DLOG.exception(f"Failed writing output file for qualifier={qualifier}")
        raise


def split_bullet_items(section: str, split_pattern: str) -> list[str]:
    """Split a bulleted model output section into a list of non-empty stripped items.

    Args:
        section: Raw text section containing bulleted items.
        split_pattern: Regex pattern separating individual bullet items.

    Returns:
        List of cleaned item strings with empty entries removed.
    """
    return [
        item.strip()
        for item in re.split(split_pattern, section.strip())
        if item.strip()
    ]


def find_sentence_pos(text: str, sentence: str, start: int = 0) -> int:
    """Locate a sentence in text, falling back to whitespace-normalized matching.

    Args:
        text: Full transcript text to search.
        sentence: Anchor sentence to locate.
        start: Character offset to begin searching from.

    Returns:
        Starting character index of the match, or -1 if not found.
    """
    pos = text.find(sentence, start)
    if pos != -1:
        return pos

    pos = text.find(sentence)
    if pos != -1:
        return pos

    tokens = sentence.strip().split()
    if not tokens:
        return -1

    pattern = re.compile(r"\s+".join(re.escape(tok) for tok in tokens))
    match = pattern.search(text, start) or pattern.search(text)
    return match.start() if match else -1


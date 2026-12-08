"""Whisper-based single-file and batch audio transcription workflow."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import torch
import whisper

from .helpers import DLOG
from .settings import PrjModels, PrjPaths, PrjPrompts

__all__ = ["batch_transcribe", "transcribe"]

T = TypeVar("T")


def _fallback_to_cpu(
    action: Callable[[], T],
    context: str,
    model: whisper.model.Whisper | None = None,
) -> T:
    DLOG.warning(f"CUDA failed while {context}. Falling back to CPU...", exc_info=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if model is not None:
        model.to("cpu")
    return action()


def _load_whisper(
    model_name: str = PrjModels.TRANSCRIPTION,
    device: str = "cuda",
) -> whisper.model.Whisper:
    start_time = time.perf_counter()

    if not torch.cuda.is_available():
        device = "cpu"
        DLOG.warning("GPU not found! Loading on CPU!")

    DLOG.info(
        f"Loading Whisper model '{model_name}' on device '{device}'..."
    )

    try:
        model = whisper.load_model(model_name, device=device)
    except (RuntimeError, torch.cuda.OutOfMemoryError):
        if device != "cuda":
            raise
        device = "cpu"
        model = _fallback_to_cpu(
            lambda: whisper.load_model(model_name, device="cpu"),
            context=f"loading model '{model_name}'",
        )

    elapsed = time.perf_counter() - start_time
    DLOG.info(f"Model loaded in {elapsed:.2f}s on {device}")

    return model


def transcribe(
    model: whisper.model.Whisper | str,
    path_audio_file: Path,
    path_output: Path | None = PrjPaths.TMP_TRANSCRIPT_CHUNKS,
) -> dict[str, dict[str, Any] | Path]:
    """Transcribe a single audio file with Whisper and save the raw transcript.

    Automatically falls back from CUDA to CPU if GPU memory is exhausted during
    inference.

    Args:
        model: Loaded ``Whisper`` model instance or model name string (e.g.,
            ``"medium.en"``) to load automatically.
        path_audio_file: Path to the source audio file.
        path_output: Optional output directory flag; when ``None``, prints the
            raw Whisper result dictionary to stdout. The saved transcript file is
            written to ``PrjPaths.TRANSCRIPTS_RAW / f"{path_audio_file.stem}.txt"``.

    Returns:
        Dictionary with ``"result"`` (raw Whisper transcription dict) and
        ``"output_file"`` (``Path`` to the saved ``.txt`` transcript).

    Raises:
        FileNotFoundError: If ``path_audio_file`` does not exist or is not a file.
    """
    start_time = time.perf_counter()

    if not path_audio_file.is_file():
        raise FileNotFoundError(f"Audio file not found: {path_audio_file}")

    _model = model if not isinstance(model, str) else _load_whisper(model)

    DLOG.info(f"Transcribing {path_audio_file}...")

    try:
        result = _model.transcribe(
            str(path_audio_file),
            verbose=False,
            initial_prompt=PrjPrompts.WHISPER_INITIAL_PROMPT,
        )
    except torch.cuda.OutOfMemoryError:
        result = _fallback_to_cpu(
            lambda: _model.transcribe(
                str(path_audio_file),
                verbose=False,
                initial_prompt=PrjPrompts.WHISPER_INITIAL_PROMPT,
            ),
            context=f"transcribing {path_audio_file.name}",
            model=_model,
        )

    elapsed = time.perf_counter() - start_time
    DLOG.info(f"Transcription done in {elapsed:.2f}s for {path_audio_file.name}")

    if path_output is None:
        try:
            print(result)
        except BrokenPipeError:
            DLOG.warning("Output pipe closed while printing transcript.")

    PrjPaths.TRANSCRIPTS_RAW.mkdir(parents=True, exist_ok=True)
    output_file = PrjPaths.TRANSCRIPTS_RAW / f"{path_audio_file.stem}.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(str(result["text"]))
    DLOG.info(f"Transcript successfully saved to {output_file}")

    # TODO: change this into a typed dict
    return {
        "result": result,
        "output_file": output_file,
    }




def batch_transcribe(
    input_folder: Path = PrjPaths.AUDIO_FILES,
    output_folder: Path | None = None,
) -> None:
    """Transcribe all audio files in ``input_folder`` sequentially using Whisper.

    Loads the default Whisper model (``PrjModels.TRANSCRIPTION``) once and
    processes every non-hidden file in ``input_folder``. Individual file errors
    are logged and skipped, while a missing ``ffmpeg`` binary aborts the batch.

    Args:
        input_folder: Directory containing audio recordings to transcribe.
        output_folder: Optional ``path_output`` argument forwarded to ``transcribe``.

    Raises:
        FileNotFoundError: If ``input_folder`` does not exist, contains no files,
            or ``ffmpeg`` is missing from ``PATH``.
    """
    DLOG.info("Starting audio transcription workflow...")

    if not input_folder.exists():
        raise FileNotFoundError(f"Audio files directory does not exist: {input_folder}")

    recordings: list[Path] = [
        item for item in input_folder.iterdir()
        if item.is_file() and not item.name.startswith(".")
    ]

    if not recordings:
        raise FileNotFoundError(f"No audio files found in directory: {input_folder}")

    DLOG.info(
        f"Found {len(recordings)} recording(s) to transcribe in {input_folder}:"
    )
    for r in recordings:
        DLOG.info(f"  - {r.name}")

    # Load model once
    model = _load_whisper()

    failed_recordings: list[Path] = []

    # Process each recording sequentially
    for idx, recording in enumerate(recordings, 1):
        DLOG.info(f"Processing recording [{idx}/{len(recordings)}]: {recording.name}")
        try:
            transcribe(model, recording, output_folder)

        except FileNotFoundError as e:
            if "ffmpeg" in str(e).lower():
                DLOG.critical(f"FFmpeg not found in system PATH. Aborting batch: {e}")
                raise
            DLOG.error(f"Skipping {recording.name} (file not found): {e}")
            failed_recordings.append(recording)

        except (RuntimeError, OSError, MemoryError, ValueError) as e:
            DLOG.error(f"Skipping {recording.name} due to error: {e}")
            failed_recordings.append(recording)

    if failed_recordings:
        DLOG.warning(
            f"Batch completed with {len(failed_recordings)}/{len(recordings)} failure(s): "
            f"{[r.name for r in failed_recordings]}"
        )
    else:
        DLOG.info("All transcriptions completed successfully!")
    DLOG.info("=" * 60)


if __name__ == "__main__":
    batch_transcribe()

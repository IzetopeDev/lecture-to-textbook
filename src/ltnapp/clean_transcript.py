"""Asynchronous Gemini workflow for cleaning chunked lecture transcripts."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai._gaos.types.interactions import Interaction
from google.genai._gaos.utils.eventstreaming import AsyncStream

from .helpers import DLOG, write_to_file
from .settings import PrjEnv, PrjModels, PrjPaths, PrjPrompts

__all__ = [
    "cli",
    "get_chunk_files",
    "main",
    "prompt_model",
    "read_chunk_file",
    "setup_client",
]

_client: genai.Client | None = None


def setup_client() -> genai.Client:
    """Create and return an authenticated asynchronous/sync Gemini API client.

    Returns:
        Configured ``genai.Client`` initialized with ``PrjEnv.GEMINI_API_KEY``.

    Raises:
        ValueError: If ``PrjEnv.GEMINI_API_KEY`` is missing or empty.
    """
    DLOG.info("Setting up Gemini API client...")
    if not PrjEnv.GEMINI_API_KEY:
        DLOG.error("Missing API_KEY in environment variables.")
        raise ValueError("Missing API_KEY in environment.")

    return genai.Client(api_key=PrjEnv.GEMINI_API_KEY)


def get_chunk_files(path_chunks: Path) -> list[Path]:
    """Return a sorted list of transcript chunk files inside ``path_chunks``.

    Args:
        path_chunks: Directory containing split transcript chunk files.

    Returns:
        Sorted list of file ``Path`` objects in ``path_chunks``.

    Raises:
        FileNotFoundError: If ``path_chunks`` does not exist or contains no files.
        NotADirectoryError: If ``path_chunks`` exists but is not a directory.
    """
    DLOG.info(f"Retrieving chunk files from: {path_chunks}")

    if not path_chunks.exists():
        DLOG.error(f"Chunks directory does not exist: {path_chunks}")
        raise FileNotFoundError(f"Chunks directory does not exist: {path_chunks}")

    if not path_chunks.is_dir():
        DLOG.error(f"Chunks path is not a directory: {path_chunks}")
        raise NotADirectoryError(f"Chunks path is not a directory: {path_chunks}")

    chunk_files = sorted(
        file_path for file_path in path_chunks.iterdir() if file_path.is_file()
    )

    if not chunk_files:
        DLOG.error(f"No chunk files found in directory: {path_chunks}")
        raise FileNotFoundError(f"No chunk files found in directory: {path_chunks}")

    DLOG.info(f"Found {len(chunk_files)} chunk file(s)")
    for file_path in chunk_files:
        DLOG.debug(f"  - {file_path.name}")

    return chunk_files


def read_chunk_file(file_path: Path) -> str:
    """Read and return the UTF-8 text content of a single transcript chunk file.

    Args:
        file_path: Path to the chunk file.

    Returns:
        Full UTF-8 text content of the chunk.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        OSError: If reading ``file_path`` fails.
    """
    DLOG.info(f"Reading chunk file: {file_path}")
    try:
        content = file_path.read_text(encoding="utf-8")
        DLOG.info(f"Successfully read {file_path.name} ({len(content)} characters)")
        return content
    except FileNotFoundError:
        DLOG.exception(f"Chunk file not found: {file_path}")
        raise
    except OSError:
        DLOG.exception(f"Failed to read chunk file: {file_path}")
        raise


async def prompt_model(
    prompt_input: list[dict[str, str]] | str,
    model: str,
    count: int,
) -> dict[str, Any]:
    """Send a single transcript chunk to the Gemini Interactions API asynchronously.

    Args:
        prompt_input: Combined prompt and chunk text, or structured conversation items.
        model: Gemini model identifier to invoke.
        count: Zero-based chunk index used for logging and output ordering.

    Returns:
        Dictionary containing ``"interaction"``, ``"output_text"``,
        ``"time_elapsed"``, ``"index"``, and ``"counts"`` (characters and words).

    Raises:
        RuntimeError: If the module-level Gemini client has not been initialized.
        Exception: Re-raises any SDK or network error from the Interactions API.
    """
    if _client is None:
        DLOG.error("Client has not been initialized.")
        raise RuntimeError("Client has not been initialized.")

    DLOG.info(f"Processing chunk {count} with model '{model}'...")
    start_time: float = time.perf_counter()

    try:
        interaction_result: AsyncStream[Any] | Interaction = (
            await _client.aio.interactions.create(
                model=model,
                input=prompt_input,
            )
        )
    except Exception as e:
        DLOG.exception(f"Model request failed for chunk {count}: {e}")
        raise

    time_elapsed: float = round(time.perf_counter() - start_time, 2)
    output_text: str = getattr(interaction_result, "output_text", "") or ""

    if not output_text:
        DLOG.warning(f"Chunk {count} returned empty output_text.")

    char_count = len(output_text)
    word_count = len(output_text.split())

    DLOG.info(
        f"Returned chunk {count} in {time_elapsed}s ({char_count} chars, {word_count} words)"
    )

    return {
        "interaction": interaction_result,
        "output_text": output_text,
        "time_elapsed": time_elapsed,
        "index": count,
        "counts": {
            "characters": char_count,
            "words": word_count,
        },
    }


async def main() -> None:
    """Run the end-to-end async chunk-cleaning pipeline and write outputs to disk."""
    global _client

    DLOG.info("=" * 60)
    DLOG.info("Starting Transcript Cleaning Workflow (Gemini AI)")

    try:
        _client = setup_client()
        chunk_files = get_chunk_files(PrjPaths.CHUNKS)

        chunk_names = [file_path.name for file_path in chunk_files]
        DLOG.info(
            f"Client initialized successfully. "
            f"Chunks to process ({len(chunk_files)}): {chunk_names}\n"
            f"PROMPT:\n===start===\n{PrjPrompts.CLEAN_TRANSCRIPT}\n===end===\n"
        )
    except Exception as e:
        DLOG.exception(f"Startup validation failed: {e}")
        return

    DLOG.info(
        f"Prompting model '{PrjModels.CLEAN_TRANSCRIPT_API}' for {len(chunk_files)} chunk(s)..."
    )

    tasks = []
    for count, chunk_path in enumerate(chunk_files):
        try:
            chunk_text = read_chunk_file(chunk_path)
            tasks.append(
                prompt_model(
                    PrjPrompts.CLEAN_TRANSCRIPT + chunk_text,
                    PrjModels.CLEAN_TRANSCRIPT_API,
                    count,
                )
            )
        except Exception as e:
            DLOG.exception(
                f"Skipping chunk {count} ({chunk_path.name}) due to read failure: {e}"
            )

    if not tasks:
        DLOG.warning("No valid chunk tasks to process.")
        return

    DLOG.info(f"Executing {len(tasks)} model prompt task(s) concurrently...")
    results = await asyncio.gather(*tasks, return_exceptions=True)

    files_to_write = []
    for result in results:
        if isinstance(result, Exception):
            chunk_idx = getattr(result, "index", "unknown")
            DLOG.error(f"Chunk {chunk_idx} failed: {result}", exc_info=True)
            continue

        if isinstance(result, dict):
            idx = result["index"]
            output_text = result["output_text"]
            DLOG.info(f"Scheduling write for cleaned transcript chunk {idx}...")
            files_to_write.append(
                asyncio.to_thread(
                    write_to_file,
                    output_text,
                    PrjPaths.TRANSCRIPTS_CLEANED,
                    idx,
                )
            )

    if not files_to_write:
        DLOG.warning("No successful model outputs to write.")
        return

    DLOG.info(f"Writing {len(files_to_write)} output file(s)...")
    write_results = await asyncio.gather(*files_to_write, return_exceptions=True)

    success_count = 0
    for count, result in enumerate(write_results):
        if isinstance(result, Exception):
            DLOG.error(
                f"Write task {count} failed: {result}",
                exc_info=(type(result), result, result.__traceback__),
            )
        else:
            success_count += 1

    DLOG.info(
        f"Transcript cleaning complete. Successfully wrote {success_count}/{len(write_results)} file(s)."
    )
    DLOG.info("=" * 60)


def cli() -> None:
    """CLI entry point for the async transcript cleaning workflow."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        DLOG.info("Program interrupted by user.")
    except Exception as e:
        DLOG.exception(f"Unhandled fatal error: {e}")


if __name__ == "__main__":
    cli()

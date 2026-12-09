"""Format raw lecture transcripts into structured Markdown documents using an LLM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

from .helpers import DLOG, find_sentence_pos, split_bullet_items
from .model_client import ModelClient, load_model
from .model_resource import ModelResult
from .settings import PrjPaths, PrjPrompts

__all__ = ["FormattedTranscript", "TranscriptFormat", "main"]


class TranscriptFormat(StrEnum):
    """Identifiers for formatting stages applied to a Transcript."""

    READABLE = "readable_format"
    OBSIDIAN = "obsidian_format"
    REFERENCE = "reference_format"
    HEADERS = "headers_format"
    LECTURE_NOTES = "lecture_notes_format"

@dataclass(frozen=True)
class FormattedTranscript:
    """Immutable representation of a transcript and its applied formatting stages.

    NOTE: Currently assumes no chunking; chunking support can be added later.

    Attributes:
        path: Source file path of the transcript.
        text: Current transcript text content.
        model: LLM backend used to run formatting transformations.
        formats: Ordered tuple of formatting stages already applied.
        model_results: Optional history of raw ModelResult objects when keep_results is True.
        keep_results: Whether to retain raw model results in memory across transforms.
        save_all_formats: Whether to write each newly formatted stage to disk automatically.
        save_dir: Directory for automatic stage saves; defaults to ``PrjPaths.LOGS / "Format"``.
    """

    path: Path
    text: str
    model: ModelClient
    formats: tuple[TranscriptFormat, ...] = ()
    model_results: tuple[ModelResult, ...] = ()
    keep_results: bool = False
    save_all_formats: bool = False
    save_dir: Path = PrjPaths.LOGS / "Format"

    @classmethod
    def from_file(
        cls,
        path: Path,
        model: ModelClient,
        **kwargs: Any,
    ) -> FormattedTranscript:
        """Load a raw Transcript from path.

        Args:
            path: Path to the UTF-8 transcript file.
            model: LLM backend to attach to the transcript.
            **kwargs: Optional ``FormattedTranscript`` fields (e.g. ``formats``,
                ``model_results``, ``keep_results``, ``save_all_formats``, ``save_dir``).

        Returns:
            New Transcript instance initialized with the file contents.

        Raises:
            FileNotFoundError: If the transcript file does not exist.
        """
        DLOG.info(f"Reading transcript from {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Transcript file not found: {path}")

        text = path.read_text(encoding="utf-8")

        return cls(path=path, text=text, model=model, **kwargs)

    def save(self, output_path: Path) -> Path:
        """Write the current transcript text to a UTF-8 file.

        Args:
            output_path: Destination file path; parent directories are created if needed.

        Returns:
            The path where the file was written.
        """

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.text, encoding="utf-8")

        DLOG.info(f"Saved formatted transcript ({', '.join(self.formats) or 'raw'}) to {output_path}")
        return output_path

    def _with_result(
        self,
        text: str,
        result: ModelResult,
        fmt: TranscriptFormat,
    ) -> FormattedTranscript:
        """Return a new Transcript updated with transformed text and format metadata.

        Args:
            text: Newly formatted transcript text.
            result: ModelResult produced by the transformation.
            fmt: Formatting stage identifier to append to formats.

        Returns:
            New Transcript instance with updated text and metadata.
        """
        next_results = (*self.model_results, result) if self.keep_results else self.model_results
        next_transcript = FormattedTranscript(
            path=self.path,
            text=text,
            model=self.model,
            formats=(*self.formats, fmt),
            model_results=next_results,
            keep_results=self.keep_results,
            save_all_formats=self.save_all_formats,
            save_dir=self.save_dir,
        )

        if next_transcript.save_all_formats:
            next_transcript.save(next_transcript._format_output_path(fmt))

        return next_transcript

    def _format_output_path(self, fmt: TranscriptFormat) -> Path:
        """Build the automatic save path for a completed formatting stage.

        Args:
            fmt: Formatting stage that was just applied.

        Returns:
            Path under ``save_dir/<source stem>`` encoding the format name and its
            position in the formatting chain.
        """
        output_dir = self.save_dir / self.path.stem
        step = len(self.formats)
        return output_dir / f"{fmt.value}-{step}.txt"

    def _query_transform(
        self,
        job_prompt: str,
        fmt: TranscriptFormat,
        **query_kwargs: Any,
    ) -> FormattedTranscript:
        """Run a single-shot prompt transformation on the current transcript text.

        Args:
            job_prompt: Task-specific prompt prepended to the transcript text.
            fmt: Formatting stage identifier for this transformation.
            **query_kwargs: Optional keyword overrides forwarded to ``model.query``.

        Returns:
            New Transcript containing the model's transformed output.
        """
        DLOG.info(f"Applying '{fmt}' to {self.path.name}...")
        result = self.model.query(
            job_prompt + self.text,
            sysprompt=PrjPrompts.SYSTEM,
            **query_kwargs,
        )
        return self._with_result(result["text"], result, fmt)

    def _ensure_formats(
        self,
        *required: TranscriptFormat,
        **query_kwargs: Any,
    ) -> FormattedTranscript:
        """Apply any missing prerequisite formats in the specified order.

        Args:
            *required: Ordered formatting stages that must be present before continuing.
            **query_kwargs: Optional keyword overrides forwarded to each prerequisite
                stage's ``model.query`` call.

        Returns:
            Current or newly transformed Transcript with all required formats applied.
        """
        current = self
        dispatch = {
            TranscriptFormat.READABLE: lambda t: t.readable_format(**query_kwargs),
            TranscriptFormat.HEADERS: lambda t: t.headers_format(**query_kwargs),
            TranscriptFormat.OBSIDIAN: lambda t: t.obsidian_format(**query_kwargs),
            TranscriptFormat.REFERENCE: lambda t: t.reference_format(**query_kwargs),
            TranscriptFormat.LECTURE_NOTES: lambda t: t.lecture_notes_format(**query_kwargs),
        }
        required_names = [fmt.value for fmt in required]
        applied_names = [fmt.value for fmt in self.formats]
        DLOG.info(
            f"Ensuring required formats for {self.path.name}: required={required_names}, "
            f"already applied={applied_names or 'none'}"
        )
        for fmt in required:
            if fmt not in current.formats:
                DLOG.info(f"Applying required format '{fmt}' (required dependencies: {required_names})")
                current = dispatch[fmt](current)
            else:
                DLOG.debug(f"Required format '{fmt}' already applied; skipping")
        return current

    def readable_format(self, **query_kwargs: Any) -> FormattedTranscript:
        """Clean the transcript into readable English prose without dropping content.

        Args:
            **query_kwargs: Optional keyword overrides forwarded to ``model.query``.

        Returns:
            New Transcript with TranscriptFormat.READABLE applied.
        """
        return self._query_transform(
            PrjPrompts.READABLE.prompt,
            TranscriptFormat.READABLE,
            **query_kwargs,
        )

    def obsidian_format(self, **query_kwargs: Any) -> FormattedTranscript:
        """Format the transcript with Obsidian-compatible Markdown, LaTeX, and tables.

        Ensures readable_format has been applied first.

        Args:
            **query_kwargs: Optional keyword overrides forwarded to ``model.query``.

        Returns:
            New Transcript with TranscriptFormat.OBSIDIAN applied.
        """
        current = self._ensure_formats(TranscriptFormat.READABLE, **query_kwargs)
        return current._query_transform(
            PrjPrompts.OBSIDIAN.prompt,
            TranscriptFormat.OBSIDIAN,
            **query_kwargs,
        )

    def reference_format(self, **query_kwargs: Any) -> FormattedTranscript:
        """Insert bold thought-bubble headings before topic-shift anchor sentences.

        Ensures readable_format has been applied first, queries the model for paired
        thought bubbles and anchor sentences, and prepends each bubble to its match.

        Args:
            **query_kwargs: Optional keyword overrides forwarded to ``model.query``.

        Returns:
            New Transcript with TranscriptFormat.REFERENCE applied.

        Raises:
            ValueError: If the model output does not contain the expected section separator.
        """
        current = self._ensure_formats(TranscriptFormat.READABLE, **query_kwargs)
        spec = PrjPrompts.REFERENCE

        DLOG.info(f"Applying '{TranscriptFormat.REFERENCE}' to {current.path.name}...")
        result = current.model.query(
            spec.prompt + current.text,
            sysprompt=PrjPrompts.SYSTEM,
            **query_kwargs,
        )

        sections = result["text"].split(spec.section_separator)
        if len(sections) < 2:
            raise ValueError(
                f"Expected '{spec.section_separator}' to split reference output into 2 sections, "
                f"got {len(sections)}."
            )

        bubbles = split_bullet_items(sections[0], spec.item_split_pattern)
        sentences = split_bullet_items("\n".join(sections[1:]), spec.item_split_pattern)

        if len(bubbles) != len(sentences):
            DLOG.warning(
                f"Reference format count mismatch: {len(bubbles)} thought bubble(s) vs "
                f"{len(sentences)} anchor sentence(s). Pairing up to the shorter list."
            )

        new_text = current.text
        search_start = 0
        inserted = 0
        for bubble, sentence in zip(bubbles, sentences):
            pos = find_sentence_pos(new_text, sentence, start=search_start)
            if pos == -1:
                DLOG.warning(f"Anchor sentence not found; skipping thought bubble '{bubble}': {sentence!r}")
                continue

            prefix = f"\n\n**{bubble}**\n"
            new_text = f"{new_text[:pos]}{prefix}{new_text[pos:]}"
            search_start = pos + len(prefix) + len(sentence)
            inserted += 1

        if inserted == 0:
            DLOG.warning(
                "Reference format inserted no thought bubbles; the model output did not "
                "contain anchors that match the transcript."
            )

        return current._with_result(new_text, result, TranscriptFormat.REFERENCE)

    def headers_format(self, **query_kwargs: Any) -> FormattedTranscript:
        """Add H1/H2 Markdown headers and lightly reorganize into textbook-like flow.

        Ensures readable_format has been applied first.

        Args:
            **query_kwargs: Optional keyword overrides forwarded to ``model.query``.

        Returns:
            New Transcript with TranscriptFormat.HEADERS applied.
        """
        current = self._ensure_formats(TranscriptFormat.READABLE, **query_kwargs)
        return current._query_transform(
            PrjPrompts.HEADERS.prompt,
            TranscriptFormat.HEADERS,
            **query_kwargs,
        )

    def lecture_notes_format(self, **query_kwargs: Any) -> FormattedTranscript:
        """Wrap formatted notes with TL;DR, Must Knows, Actionables, and Footnotes.

        Ensures readable, headers, and obsidian formats have been applied in order
        before generating the front matter and footnotes sections.

        Args:
            **query_kwargs: Optional keyword overrides forwarded to ``model.query``.

        Returns:
            New Transcript with TranscriptFormat.LECTURE_NOTES applied.
        """
        current = self._ensure_formats(
            TranscriptFormat.READABLE,
            TranscriptFormat.HEADERS,
            TranscriptFormat.OBSIDIAN,
            **query_kwargs,
        )
        spec = PrjPrompts.LECTURE_NOTES

        DLOG.info(f"Applying '{TranscriptFormat.LECTURE_NOTES}' to {current.path.name}...")
        result = current.model.query(
            spec.prompt + current.text,
            sysprompt=PrjPrompts.SYSTEM,
            **query_kwargs,
        )

        sections = result["text"].split(spec.section_separator)
        front_matter = sections[0].strip() if sections else ""
        footnotes = "\n".join(sections[1:]).strip() if len(sections) > 1 else ""

        if len(sections) < 2:
            DLOG.warning(
                f"Expected '{spec.section_separator}' in lecture notes output; "
                "proceeding without footnotes section."
            )

        parts = [part for part in (front_matter, current.text, footnotes) if part]
        new_text = "\n\n".join(parts)

        return current._with_result(new_text, result, TranscriptFormat.LECTURE_NOTES)


def _resolve_transcript_path(filename: str) -> Path:
    """Resolve a transcript filename or direct path to a Path object.

    Args:
        filename: Direct path or filename relative to PrjPaths.TRANSCRIPTS_RAW.

    Returns:
        Resolved Path to the transcript file.
    """
    candidate = Path(filename)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return PrjPaths.TRANSCRIPTS_RAW / candidate


def main() -> None:
    """CLI entry point to generate reference transcript and lecture notes Markdown files."""
    parser = argparse.ArgumentParser(description="Format a raw lecture transcript into Markdown notes.")
    parser.add_argument(
        "filename",
        nargs="?",
        default="filename.txt",
        help="Transcript filename inside PrjPaths.TRANSCRIPTS_RAW (or a direct path).",
    )
    args = parser.parse_args()

    model = load_model()
    path_transcript = _resolve_transcript_path(args.filename)
    transcript = FormattedTranscript.from_file(path_transcript, model)

    # Run readable_format once and reuse it for both outputs to avoid a duplicate model call.
    readable_transcript = transcript.readable_format()
    reference_transcript = readable_transcript.reference_format()
    lecture_notes = readable_transcript.lecture_notes_format()

    today = date.today().isoformat()
    reference_transcript.save(PrjPaths.TRANSCRIPTS_CLEANED / f"{today} reference transcript.md")
    lecture_notes.save(PrjPaths.TRANSCRIPTS_CLEANED / f"{today} lecture notes.md")


if __name__ == "__main__":
    main()

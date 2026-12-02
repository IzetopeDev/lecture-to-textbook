import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class PrjEnv:
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")

@dataclass(frozen=True)
class PrjPaths:
    CHUNKS: Path = Path("./input-output/chunks")
    TRANSCRIPTS_RAW: Path = Path("./input-output/transcripts")
    TRANSCRIPTS_CLEANED: Path = Path("./input-output/outputs")
    AUDIO_FILES: Path = Path("./input-output/audio files")
    LOGS: Path = Path('./logs')
    TMP: Path = Path('./tmp')
    TMP_AUDIO_CHUNKS = Path('./tmp/audio_chunks')
    TMP_TRANSCRIPT_CHUNKS = Path('./tmp/transcript_chunks')
    LOCAL_MODELS: Path = Path('./.venv/models/')
    LOCAL_MODEL_DIR: Path = LOCAL_MODELS / "Gemma 4 E4B"

class PrjModels:
    TRANSCRIPTION: str = "medium.en"
    CLEAN_TRANSCRIPT: str = "gemini-3.1-flash-lite"
    FORMAT_TRANSCRIPT: str = "gemini-3.1-flash-lite"


@dataclass(frozen=True)
class ModelDefaults:
    LOCALHOST_URL: str = "http://localhost:11434"
    MODEL: str = "hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M"
    LOCAL_GGUF_MODEL: str = "gemma-4-E4B-it-UD-Q4_K_XL.gguf"
    NUM_CTX: int = 32768
    MAX_OUTPUT_TOKENS: int = 4096
    TEMPERATURE: float = 1.0
    TOP_P: float = 0.95
    TOP_K: int = 64
    REPEAT_PENALTY: float = 1.0
    ENABLE_THINKING: bool = False
    PRESERVE_THINKING: bool = False
    SYSTEM_ROLE: Literal["system", "developer"] = "system"
    TOOLS: list[dict[str, Any]] | None = None
    STOP_SEQUENCES: list[str] | None = None
    SEED: int | None = None
    TIMEOUT: float = 300.0


@dataclass(frozen=True)
class SimplePromptSpec:
    prompt: str


@dataclass(frozen=True)
class ReferencePromptSpec:
    prompt: str
    section_separator: str = "&--new-section--&"
    item_split_pattern: str = r"(?:^|\n)-\s*"


@dataclass(frozen=True)
class LectureNotesPromptSpec:
    prompt: str
    section_separator: str = "&--new-section--&"


@dataclass(frozen=True)
class FormatPrompts:
    SYSTEM: str = (
        "You are an expert academic editor and note-taker. "
        "Follow formatting and structural instructions strictly without adding meta-commentary."
    )

    READABLE: SimplePromptSpec = SimplePromptSpec(
        prompt="""
## Goal
Make the transcript more readable in English while preserving ALL meaningful content.

## Rules
- Summary is forbidden.
- Use only vocabulary and information found in the source.
- Remove filler words only when doing so does not remove meaning.
- Do not introduce new concepts, facts, explanations, examples, opinions, or conclusions.
- Preserve the original flow, order, and every meaningful detail, qualification, and distinction.
- Separate distinct sub-ideas into readable paragraphs.
- Output plaintext only, with no preamble or commentary.

Source Transcript:

"""
    )

    OBSIDIAN: SimplePromptSpec = SimplePromptSpec(
        prompt="""
## Goal
Format the transcript for Obsidian Markdown.

## Rules
- Preserve all content and meaning from the transcript.
- Use valid Obsidian-compatible Markdown (LaTeX math with $...$ and $$...$$, Markdown tables, bullet lists, and callouts where appropriate).
- Do not add commentary or wrap the entire output in a markdown code fence.

Transcript:

"""
    )

    REFERENCE: ReferencePromptSpec = ReferencePromptSpec(
        prompt="""
## Goal
Identify the key topic shifts / thought bubbles in the transcript and the exact sentence where each thought bubble begins.

## Output Format
Return EXACTLY two sections separated by `&--new-section--&`:
1. First section: a bulleted list (each item on a new line starting with `- `) of concise thought-bubble titles.
2. Second section: a bulleted list (each item on a new line starting with `- `) of the exact verbatim sentence from the transcript that each corresponding thought bubble should be prepended to.

Both lists must have the exact same number of items in matching order. Output nothing else.

Transcript:

""",
        section_separator="&--new-section--&",
        item_split_pattern=r"(?:^|\n)-\s*",
    )

    HEADERS: SimplePromptSpec = SimplePromptSpec(
        prompt="""
## Goal
Organize the transcript into a clear, textbook-like structure using H1 (`#`) and H2 (`##`) Markdown headers.

## Rules
- Add descriptive H1 and H2 headers to group related ideas cleanly.
- You may lightly reorder closely related paragraphs when it clearly improves logical flow, without dropping any meaningful content.
- Output the reorganized Markdown directly with no preamble or commentary.

Transcript:

"""
    )

    LECTURE_NOTES: LectureNotesPromptSpec = LectureNotesPromptSpec(
        prompt="""
## Goal
Generate structured study wrappers for the following formatted lecture transcript.

## Output Format
Return EXACTLY two sections separated by `&--new-section--&`:
1. First section (prepended to the notes): concise Markdown sections for `## TL;DR`, `## Must Knows`, and `## Actionables`.
2. Second section (appended to the notes): a concise `## Footnotes` Markdown section with clarifications, definitions, or key references mentioned in the lecture.

Do not repeat the main transcript body. Output nothing else.

Transcript:

""",
        section_separator="&--new-section--&",
    )

@dataclass(frozen=True)
class Prompts:
    WHISPER_INITIAL_PROMPT: str = "Please transcribe the audio accurately, omitting filler words such as um, uh, like, you know, and ah."
    CLEAN_TRANSCRIPT: str = """
You are editing ONE CHUNK of the transcript.

## Goal

Make the transcript more readable in english while preserving ALL meaningful content.

## Rules
- Summary is forbidden
- Use only vocabulary and information found in the source.
- Every substantive word in the edited transcript must come from the source transcript.
- Words may be removed, reordered, or grammatically adjusted only when supported by words already in the source.
- Remove filler only when it does not remove meaning.
- Do not introduce synonyms, replacement vocabulary, new concepts, facts, explanations, examples, opinions, or conclusions.
- Preserve the original flow and order.
- Preserve every meaningful idea, qualification, example, explanation, distinction, and detail. Omission is forbidden
- Preserve repetitions when they carry meaning.
- Separate distinct sub-ideas into readable paragraphs.
- Do not cite or mention the source file.

## Formatting
- in plaintext

Source Chunk:

"""

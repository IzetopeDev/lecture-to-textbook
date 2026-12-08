# Lecture to Textbook

**Lecture to Textbook** is a tool built to solve a simple problem: making sure information from lectures doesn't get lost, and turning raw spoken recordings into reliable notes formatted for easy reading and quick reference.

Most AI note-taking tools try to summarize lectures into bullet points, which strips out the nuance, examples, and exact explanations that actually matter when you're studying. This project does the opposite. Summarization and omission are strictly forbidden—it cleans up spoken filler and rough grammar while keeping every substantive word, concept, and detail intact.

## Why It Exists

- **Less Rewatching, Faster Lookups:** Scrubbing through a 1- or 2-hour lecture recording just to find one explanation is a massive time sink. Having a clean, readable text version cuts that down to a **10-minute lookup and 10 minutes of actual understanding**.
- **Better Retention & Fewer Repeat Questions:** When you can easily read through everything that was said in class, you retain more of the material and avoid asking questions that were already answered during the lecture.
- **Automating the Tedious Parts:** Doing this workflow manually—splitting files, transferring transcript chunks, and prompting an LLM to clean them up—easily takes about 30 minutes per round. This app is built to collapse that manual back-and-forth into a single run.
- **Built for Local AI, Privacy, and Quality:** Lecture materials often contain sensitive or proprietary coursework. The goal of this project is to run on local AI (currently using local Whisper models for transcription, with a focus on local processing and strict prompt rules for cleaning) so your materials stay private without sacrificing the quality of the final notes.

## Documentation

### Project & Package Structure

LTNApp (`ltnapp`) is organized as a standard `src`-layout Python package configured via `pyproject.toml`. Keeping source code under `LTNApp/src/ltnapp/` separates importable package code from the repository root, prevents test directories (such as `LTNApp/tests/helpers/`) from shadowing package modules, and ensures tests always run against the installed package.

```text
root
├── pyproject.toml                       # Build backend, dependencies, CLI scripts, pytest & ruff config
├── pyrightconfig.json                   # Type-checker configuration (extraPaths -> LTNApp/src)
├── requirements.txt                     # Frozen environment snapshot
├── .env                                 # Local secrets (e.g. GEMINI_API_KEY)
├── input-output/                        # Runtime I/O directories (git-ignored)
│   ├── audio files/                     # Input recordings for batch transcription
│   ├── chunks/                          # Transcript chunks for async cleaning
│   ├── transcripts/                     # Raw Whisper transcripts
│   └── outputs/                         # Cleaned transcripts & formatted Markdown notes
├── logs/                                # Application logs (debug.log, git-ignored)
├── tmp/                                 # Scratch files & audio/transcript chunks (git-ignored)
└── LTNApp/
    ├── src/
    │   └── ltnapp/                      # Installable Python package (PEP 561 typed)
    │       ├── __init__.py              # Public API re-exports & __version__
    │       ├── py.typed                 # Marker indicating inline type annotations
    │       ├── settings.py              # Paths, environment vars, model defaults, and prompts
    │       ├── helpers.py               # Shared logger (DLOG) and file/FFmpeg utilities
    │       ├── model_client.py          # ModelClient protocol + GeminiModel & LocalModel backends
    │       ├── formatted_transcript.py  # Immutable multi-stage Markdown formatting pipeline
    │       ├── transcribe.py            # Whisper single-file & batch transcription workflow
    │       └── clean_transcript.py      # Async Gemini chunk-cleaning workflow
    └── tests/
        ├── conftest.py                  # Shared fixtures (session-scoped `sources_dir`)
        ├── test_formatted_transcript.py # FormattedTranscript unit & local-model tests
        ├── test_local_model.py          # Ollama LocalModel initialization, query, and unload tests
        ├── test_transcribe.py           # Whisper transcription, fallback, and batch tests
        ├── helpers/                     # Unit tests for ltnapp.helpers
        │   ├── test_clear_tmp.py
        │   ├── test_logger.py
        │   ├── test_split_audio.py
        │   └── test_write_to_file.py
        └── sources/                     # Sample audio and transcript fixtures
```

### Architecture & Module Dependencies

`ltnapp` is layered from leaf configuration (`settings`) up to independent workflow entry points (`transcribe`, `clean_transcript`, `formatted_transcript`):

```mermaid
graph TD
    S[ltnapp.settings] --> H[ltnapp.helpers]
    S --> MC[ltnapp.model_client]
    H --> MC
    S --> FT[ltnapp.formatted_transcript]
    H --> FT
    MC --> FT
    S --> T[ltnapp.transcribe]
    H --> T
    S --> CT[ltnapp.clean_transcript]
    H --> CT
```

- **`ltnapp.settings`:** Leaf configuration module (no internal dependencies). Defines immutable frozen dataclasses for environment variables (`PrjEnv`), relative runtime directories (`PrjPaths`), default model identifiers (`PrjModels`), Ollama runtime defaults (`ModelDefaults`), and prompt specifications (`Prompts`).
- **`ltnapp.helpers`:** Initializes the shared `"LTNApp"` logger (`DLOG`) and provides safe temp cleanup, FFmpeg audio chunking, and file writing utilities.
- **`ltnapp.model_client`:** Abstracts LLM inference behind the `ModelClient` protocol and `ModelResult` dictionary so formatting workflows are backend-agnostic. Provides `GeminiModel` (cloud via `google-genai`) and `LocalModel` (local via `ollama`, with auto-pulling on `404`, context-manager cleanup, and VRAM eviction via `unload()`).
- **`ltnapp.formatted_transcript`:** Implements `FormattedTranscript`, an immutable `@dataclass(frozen=True)` pipeline. Each stage (`readable_format`, `headers_format`, `obsidian_format`, `reference_format`, `lecture_notes_format`) returns a new `FormattedTranscript` instance, tracks applied stages in `formats: tuple[TranscriptFormat, ...]`, and automatically resolves missing prerequisite stages via `_ensure_formats()`.
- **`ltnapp.transcribe`:** Wraps OpenAI Whisper for single-file and batch transcription with automatic CUDA-to-CPU fallback on initialization errors or GPU OOM. Intentionally excluded from `ltnapp/__init__.py` top-level imports so importing `ltnapp` does not eagerly load `torch` and `whisper`.
- **`ltnapp.clean_transcript`:** Runs an `asyncio` pipeline over chunked text files in `PrjPaths.CHUNKS` using the Gemini Interactions API (`client.aio.interactions.create`) and writes outputs concurrently with `asyncio.to_thread`.

### End-to-End Workflows

1. **Audio Splitting (optional helper):** `split_audio()` probes audio duration/codec via `ffmpeg.probe`, clears the destination directory (`path_output`, default `PrjPaths.TMP_AUDIO_CHUNKS`), and writes fixed-length segments (`chunk0.<codec>`, `chunk1.<codec>`, ...).
2. **Speech-to-Text (`ltn-transcribe`):** `batch_transcribe()` loads the Whisper model (`PrjModels.TRANSCRIPTION`, default `medium.en`) once and transcribes every file in `input-output/audio files/` to `input-output/transcripts/<stem>.txt`.
3. **Chunk Cleaning (`ltn-clean`):** `clean_transcript` reads sorted chunk files from `input-output/chunks/`, prompts Gemini concurrently (`PrjModels.CLEAN_TRANSCRIPT_API`), and writes cleaned files to `input-output/outputs/`.
4. **Structured Note Formatting (`ltn-format`):** `formatted_transcript.main()` loads a raw transcript, runs `readable_format()` once, and branches it into two saved Markdown artifacts in `input-output/outputs/`:
   - `<YYYY-MM-DD> reference transcript.md` (`readable` → `reference`, inserting bold thought-bubble headings before topic-shift anchor sentences).
   - `<YYYY-MM-DD> lecture notes.md` (`readable` → `headers` → `obsidian` → `lecture_notes`, wrapping textbook-structured notes with `TL;DR`, `Must Knows`, `Actionables`, and `Footnotes`).

### Logging & Runtime Conventions

- **Logger (`DLOG`):** Configured once on first import of `ltnapp.helpers` under logger name `"LTNApp"`.
  - **File handler:** Writes `DEBUG` and above to `logs/debug.log` (UTF-8, append mode).
  - **Console handler:** Streams `INFO` and above to `sys.stderr` dynamically (via `_ConsoleStreamHandler`) so test harnesses like `pytest`'s `capsys` and shell redirections work seamlessly.
- **Working Directory Assumption:** Paths in `PrjPaths` are relative to the current working directory (`./input-output/...`, `./logs`, `./tmp`), so CLI commands and scripts should be run from the repository root (`AI testing ground/`).

### Setup & Installation

#### Prerequisites
- **Python:** `>=3.11` (configured/tested on `3.15.2` per `.python-version`).
- **FFmpeg:** Installed and available on `PATH` (required by both `whisper` and `ffmpeg-python`).
- **Ollama (for `LocalModel`):** Running locally at `http://localhost:11434` (default model `hf.co/unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL` is auto-pulled on first use if missing).
- **Gemini API Key (for `GeminiModel` / `clean_transcript`):** Set `GEMINI_API_KEY` in `.env` at the project root.

#### Editable Package Install
From the project root (`AI testing ground/`):

```bash
python -m pip install --no-build-isolation --no-deps -e .
```

To install full dependencies in a fresh environment:

```bash
python -m pip install -e ".[dev]"
```

### Usage & Entry Points

#### CLI Commands (available inside `.venv`)

| Command | Target | Description |
|---|---|---|
| `ltn-transcribe` | `ltnapp.transcribe:batch_transcribe` | Transcribe all audio files in `input-output/audio files/` |
| `ltn-format [filename]` | `ltnapp.formatted_transcript:main` | Format a raw transcript into reference transcript & lecture notes `.md` files |
| `ltn-clean` | `ltnapp.clean_transcript:cli` | Clean all chunk files in `input-output/chunks/` asynchronously via Gemini |

#### Module Execution

```bash
python -m ltnapp.transcribe
python -m ltnapp.formatted_transcript my_lecture.txt
python -m ltnapp.clean_transcript
```

#### Python API

Top-level symbols exported from `ltnapp` (`__all__`):
- **Formatting:** `FormattedTranscript`, `TranscriptFormat`
- **Model Clients:** `ModelClient`, `ModelResult`, `GeminiModel`, `LocalModel`, `load_model`
- **Helpers & Logging:** `DLOG`, `clear_tmp`, `split_audio`, `write_to_file`
- **Settings:** `PrjEnv`, `PrjPaths`, `PrjModels`, `ModelDefaults`, `Prompts`

Submodule-only workflows:
- `ltnapp.transcribe`: `transcribe`, `batch_transcribe`
- `ltnapp.clean_transcript`: `setup_client`, `get_chunk_files`, `read_chunk_file`, `prompt_model`, `main`, `cli`

*(See inline module, class, and function docstrings for full parameter, return, and exception specifications.)*

### Testing & Verification

Pytest is configured in `pyproject.toml` (`testpaths = ["LTNApp/tests"]`, `pythonpath = ["LTNApp/src"]`).

```bash
# Run the full test suite (includes heavy AI tests)
pytest -v

# Skip tests that load AI models or require Ollama/Whisper
pytest -v -m "not heavy"

# Run only the heavy AI tests
pytest -v -m heavy

# Syntax / bytecode compilation check
python -m compileall -f LTNApp
```

- `LTNApp/tests/conftest.py` provides the `sources_dir` fixture pointing to `LTNApp/tests/sources/`.
- Tests marked `heavy` load AI models or require external AI services: `test_local_model.py`, `test_transcript_format_readable`, and `test_load_whisper_invalid_model`.
- `test_local_model.py` and `test_transcript_format_readable` require a running Ollama server, and `test_split_audio.py` requires `ffmpeg` on `PATH`.

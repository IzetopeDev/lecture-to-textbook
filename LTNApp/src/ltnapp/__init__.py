"""LTNApp (Lecture to Notes App) package."""

from .formatted_transcript import FormattedTranscript, TranscriptFormat
from .helpers import DLOG, clear_tmp, split_audio, write_to_file
from .model_client import GeminiModel, LocalModel, ModelClient, ModelResult
from .settings import (
    ModelDefaults,
    PrjEnv,
    PrjModels,
    PrjPaths,
    Prompts,
)

__version__ = "0.1.0"

__all__ = [
    "DLOG",
    "FormattedTranscript",
    "GeminiModel",
    "LocalModel",
    "ModelClient",
    "ModelDefaults",
    "ModelResult",
    "PrjEnv",
    "PrjModels",
    "PrjPaths",
    "Prompts",
    "TranscriptFormat",
    "__version__",
    "clear_tmp",
    "split_audio",
    "write_to_file",
]

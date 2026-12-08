"""LTNApp (Lecture to Notes App) package."""

from .formatted_transcript import FormattedTranscript, TranscriptFormat
from .helpers import DLOG, clear_tmp, split_audio, write_to_file
from .model_client import GeminiModel, LocalModel, ModelClient, load_model
from .model_resource import ModelPrompt, ModelResult
from .settings import (
    ModelDefaults,
    PrjEnv,
    PrjModels,
    PrjPaths,
    PrjPrompts,
)

__version__ = "0.1.0"

__all__ = [
    "DLOG",
    "FormattedTranscript",
    "GeminiModel",
    "LocalModel",
    "ModelClient",
    "ModelDefaults",
    "ModelPrompt",
    "ModelResult",
    "PrjEnv",
    "PrjModels",
    "PrjPaths",
    "PrjPrompts",
    "TranscriptFormat",
    "__version__",
    "clear_tmp",
    "load_model",
    "split_audio",
    "write_to_file",
]

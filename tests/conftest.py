"""Shared pytest configuration and fixtures for the LTNApp test suite."""

from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SOURCES_DIR = TESTS_DIR / "sources"


@pytest.fixture(scope="session")
def sources_dir() -> Path:
    """Return the absolute path to the test fixture sources directory."""
    return SOURCES_DIR

import logging
import sys
import time
from pathlib import Path

import pytest

from ltnapp.helpers import DLOG
from ltnapp.settings import PrjPaths


def test_dlog_init_on_import_helpers():
    log_level = logging.DEBUG
    console_level = logging.INFO

    assert DLOG.name == "LTNApp"
    assert DLOG.level == log_level
    assert DLOG.hasHandlers()

    file_handlers = [h for h in DLOG.handlers if isinstance(h, logging.FileHandler)]
    stream_handlers = [
        h
        for h in DLOG.handlers
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    ]

    assert len(file_handlers) >= 1
    assert len(stream_handlers) >= 1

    file_handler = file_handlers[0]
    assert Path(file_handler.baseFilename).resolve() == (PrjPaths.LOGS / Path("debug.log")).resolve()
    assert file_handler.formatter is not None
    assert file_handler.formatter._fmt == "%(asctime)s | %(levelname)s | %(message)s"
    assert file_handler.encoding == "utf-8"
    assert file_handler.level == log_level

    stream_handler = stream_handlers[0]
    assert stream_handler.stream is sys.stderr
    assert stream_handler.formatter is not None
    assert stream_handler.formatter._fmt == "%(asctime)s | %(levelname)s | %(message)s"
    assert stream_handler.level == console_level


def test_dlog_levels(capsys: pytest.CaptureFixture[str]):
    capsys.readouterr()  # Clear any initial output before test loop

    log_levels = [
        ("debug", logging.DEBUG, "DEBUG"),
        ("info", logging.INFO, "INFO"),
        ("warning", logging.WARNING, "WARNING"),
        ("error", logging.ERROR, "ERROR"),
    ]

    for method, _level_int, level_str in log_levels:
        log_message = f"pytest: test DLOG {method} log"

        log_func = getattr(DLOG, method)
        log_func(log_message)

        # Allow time for writing to file
        time.sleep(0.05)
        debug_log_path = PrjPaths.LOGS / Path("debug.log")
        assert debug_log_path.exists()
        with open(debug_log_path, "r", encoding="utf-8") as f:
            log_content = f.read()
            assert f"{level_str} | {log_message}" in log_content

        captured = capsys.readouterr()
        if _level_int >= logging.INFO:
            assert log_message in captured.err
        else:
            assert log_message not in captured.err

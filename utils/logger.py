"""
utils/logger.py
---------------
Centralised structured logger for the Trendex Paper Universe system.

All modules import `get_logger(__name__)` so every log line carries its
module name, timestamp, and severity.  Log records are written to:
  - stdout  (human-readable)
  - logs/trendex.log  (persistent file, rotated at 10 MB, 5 backups)
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

# Directory that receives the log file
_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
_LOG_FILE = os.path.join(_LOG_DIR, "trendex.log")

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Map string level names (from config.yaml) to logging constants
_LEVEL_MAP: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

_configured = False  # Guard so we only configure the root logger once


def configure_root_logger(level: str = "INFO") -> None:
    """
    Configure the root logger.

    Call this once at application startup (engine.py / app.py).
    Subsequent calls are idempotent.
    """
    global _configured
    if _configured:
        return

    numeric_level = _LEVEL_MAP.get(level.upper(), logging.INFO)

    # Create log directory if needed
    os.makedirs(_LOG_DIR, exist_ok=True)

    formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)

    # --- stdout handler ---
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    # --- rotating file handler ---
    file_handler = RotatingFileHandler(
        _LOG_FILE,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.addHandler(stream_handler)
    root.addHandler(file_handler)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger.  Typically called as ``get_logger(__name__)``."""
    return logging.getLogger(name)

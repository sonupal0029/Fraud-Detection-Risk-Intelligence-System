"""Project-wide logging: console + rotating file, configured once."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_ROOT_NAME = "fraud"
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def _configure(logs_dir: Path, level: int) -> None:
    global _configured
    if _configured:
        return
    root = logging.getLogger(_ROOT_NAME)
    root.setLevel(level)
    root.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)

    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logs_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    except OSError:  # a read-only disk must not crash the program
        root.warning("Could not create log file; logging to console only.")
    _configured = True


def get_logger(name: str, logs_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a child logger such as 'fraud.src.data.build_dataset'."""
    default_dir = Path(__file__).resolve().parents[2] / "logs"
    _configure(logs_dir or default_dir, level)
    return logging.getLogger(f"{_ROOT_NAME}.{name}")

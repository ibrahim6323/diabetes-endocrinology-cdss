"""Structured logging shared by every layer.

Emits one JSON object per line to a rotating file, and human-readable lines to
the console. Retrieval scores, refusals and generation calls are logged as
structured events so the Day 4 evaluation can replay a run from the log alone.
"""

from __future__ import annotations

import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_CONFIGURED = False
EVENT_LOGGER = "cdss.events"


class JsonFormatter(logging.Formatter):
    """One JSON object per record, with any structured payload merged in."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "event", None)
        if isinstance(extra, dict):
            payload["event"] = extra
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_console() -> None:
    """Make stdout/stderr accept the report characters on any platform.

    Windows consoles default to cp1252, which cannot encode the arrows, bullets
    and dashes the reports use; piping output then raises UnicodeEncodeError
    part-way through a table. Reconfiguring here means no caller has to
    remember to set PYTHONIOENCODING.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def configure_logging(log_dir: Path, level: str = "INFO") -> None:
    """Idempotently attach console and JSON file handlers to the root logger."""
    global _CONFIGURED
    configure_console()
    if _CONFIGURED:
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level.upper())

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter("%(levelname)-7s %(name)-22s %(message)s"))
    console.setLevel(level.upper())
    root.addHandler(console)

    json_file = RotatingFileHandler(
        log_dir / "cdss.jsonl", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    json_file.setFormatter(JsonFormatter())
    json_file.setLevel(logging.DEBUG)
    root.addHandler(json_file)

    # Third-party chatter drowns the signal at DEBUG.
    for noisy in ("httpx", "urllib3", "chromadb", "sentence_transformers", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Log a human message plus a machine-readable payload."""
    logger.info(message, extra={"event": fields})

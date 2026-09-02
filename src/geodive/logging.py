"""Configure one structured logger and metric event format."""

from __future__ import annotations

import json
import logging as _logging
from typing import Any


class _JsonFormatter(_logging.Formatter):
    """Format log records as stable JSON objects."""

    def format(self, record: _logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload["fields"] = fields
        event = getattr(record, "event", None)
        if event:
            payload["event"] = event
        return json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)


def get_logger(name: str = "geodive", level: int = _logging.INFO) -> _logging.Logger:
    """Return a stream logger configured with the shared JSON formatter."""
    logger = _logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not any(getattr(handler, "_geodive", False) for handler in logger.handlers):
        handler = _logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        handler._geodive = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger


def metric_event(logger: _logging.Logger, name: str, **values: float | int | str) -> None:
    """Emit one machine-readable metric event."""
    logger.info(name, extra={"event": "metric", "fields": dict(values)})

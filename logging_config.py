import json
import logging
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SECRET_PATTERNS = (
    re.compile(
        r"(?i)(api[_-]?key|access[_-]?token|password|authorization)\s*[:=]\s*([^\s,;]+)"
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
)
_SAFE_FIELDS = {
    "event_name",
    "request_id",
    "outcome",
    "duration_ms",
    "error_type",
    "agent_names",
    "resume_chars",
    "file_size_bytes",
    "content_type",
    "version",
    "model_provider",
    "message_role",
    "item_count",
}


def _redact(value):
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    text = str(value)
    for pattern in _SECRET_PATTERNS:
        if pattern.pattern.startswith("(?i)(api"):
            text = pattern.sub(r"\1=[REDACTED]", text)
        else:
            text = pattern.sub("[REDACTED]", text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record):
        record.msg = _redact(record.msg)
        if isinstance(record.args, dict):
            record.args = {key: _redact(value) for key, value in record.args.items()}
        elif isinstance(record.args, tuple):
            record.args = tuple(_redact(value) for value in record.args)
        return True


class JsonLineFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": _redact(record.getMessage()),
        }
        for field in _SAFE_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = _redact(value)
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def configure_logging(config, include_console=True):
    log_path = Path(config.log_file_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("resumemate")
    logger.setLevel(config.log_level)
    logger.propagate = False
    signature = (
        str(log_path.resolve()),
        config.log_level,
        config.log_file_max_bytes,
        config.log_file_backup_count,
        include_console,
    )
    if getattr(logger, "_resumemate_signature", None) == signature and logger.handlers:
        return logger
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()

    handlers = [
        RotatingFileHandler(
            log_path,
            maxBytes=config.log_file_max_bytes,
            backupCount=config.log_file_backup_count,
            encoding="utf-8",
        )
    ]
    if include_console:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(JsonLineFormatter())
        handler.addFilter(RedactingFilter())
        logger.addHandler(handler)
    logger._resumemate_signature = signature
    return logger


def log_event(logger, level, event_name, **fields):
    safe_fields = {
        key: value for key, value in fields.items() if key in _SAFE_FIELDS
    }
    logger.log(
        level,
        event_name,
        extra={"event_name": event_name, **safe_fields},
    )


def close_logging():
    logger = logging.getLogger("resumemate")
    for handler in logger.handlers:
        handler.flush()
        handler.close()
    logger.handlers.clear()
    logger._resumemate_signature = None

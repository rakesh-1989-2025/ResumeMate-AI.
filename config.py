import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    google_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.5-flash"
    tavily_api_key: SecretStr = SecretStr("")
    firebase_service_account_path: str = ""
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_resume_chars: int = Field(default=100_000, gt=0)
    resume_db_path: str = "data/resume_optimizer.db"
    tavily_timeout_seconds: int = Field(default=15, gt=0)
    log_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] = "INFO"
    log_file_path: str = "logs/resumemate.jsonl"
    log_file_max_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    log_file_backup_count: int = Field(default=5, ge=0)

    @classmethod
    def from_env(cls):
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
            or "gemini-2.5-flash",
            tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
            firebase_service_account_path=os.getenv(
                "FIREBASE_SERVICE_ACCOUNT_PATH", ""
            ).strip(),
            max_upload_bytes=os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)),
            max_resume_chars=os.getenv("MAX_RESUME_CHARS", "100000"),
            resume_db_path=os.getenv("RESUME_DB_PATH", "data/resume_optimizer.db").strip()
            or "data/resume_optimizer.db",
            tavily_timeout_seconds=os.getenv("TAVILY_TIMEOUT_SECONDS", "15"),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
            log_file_path=os.getenv("LOG_FILE_PATH", "logs/resumemate.jsonl").strip()
            or "logs/resumemate.jsonl",
            log_file_max_bytes=os.getenv("LOG_FILE_MAX_BYTES", str(5 * 1024 * 1024)),
            log_file_backup_count=os.getenv("LOG_FILE_BACKUP_COUNT", "5"),
        )

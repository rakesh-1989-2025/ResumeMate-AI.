import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from config import AppConfig
from logging_config import log_event

logger = logging.getLogger("resumemate.storage")


class ResumeStore:
    def __init__(self):
        self.firebase = None
        config = AppConfig.from_env()
        service_account_path = config.firebase_service_account_path
        if service_account_path:
            self._initialize_firebase(service_account_path)
        else:
            self.db_path = Path(config.resume_db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize_sqlite()

    def _initialize_firebase(self, service_account_path):
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore

            if not Path(service_account_path).is_file():
                raise FileNotFoundError(
                    "FIREBASE_SERVICE_ACCOUNT_PATH does not point to a readable service-account file."
                )
            if not firebase_admin._apps:
                credential = credentials.Certificate(service_account_path)
                firebase_admin.initialize_app(credential)
            self.firebase = firestore.client()
        except (ImportError, ValueError, OSError) as exc:
            raise RuntimeError("Firebase configuration failed: {}".format(exc)) from exc

    def _initialize_sqlite(self):
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=10000")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS resume_versions (
                    session_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    resume_text TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, version)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_created "
                "ON messages (session_id, created_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_versions_session "
                "ON resume_versions (session_id, version)"
            )

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def add_message(self, session_id, role, content):
        if role not in {"user", "assistant", "system"}:
            raise ValueError("Unsupported conversation role.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")
        created_at = self._now()
        if self.firebase:
            self.firebase.collection("conversations").document(session_id).collection(
                "messages"
            ).document(str(uuid.uuid4())).set(
                {"role": role, "content": content, "created_at": created_at}
            )
            log_event(
                logger, logging.INFO, "storage.message.created", message_role=role
            )
            return
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO messages (id, session_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), session_id, role, content, created_at),
            )
        log_event(logger, logging.INFO, "storage.message.created", message_role=role)

    def add_version(self, session_id, resume_text, note):
        if not isinstance(resume_text, str) or not resume_text.strip():
            raise ValueError("Resume content cannot be empty.")
        if not isinstance(note, str):
            raise ValueError("Resume version note must be a string.")
        created_at = self._now()
        if self.firebase:
            versions = self.list_versions(session_id)
            version = max((item["version"] for item in versions), default=0) + 1
            self.firebase.collection("conversations").document(session_id).collection(
                "versions"
            ).document(str(version)).set(
                {
                    "version": version,
                    "resume_text": resume_text,
                    "note": note,
                    "created_at": created_at,
                }
            )
            log_event(
                logger,
                logging.INFO,
                "storage.resume_version.created",
                version=version,
                resume_chars=len(resume_text),
            )
            return version
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version "
                "FROM resume_versions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            version = row["version"] + 1
            connection.execute(
                "INSERT INTO resume_versions (session_id, version, resume_text, note, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, version, resume_text, note, created_at),
            )
        log_event(
            logger,
            logging.INFO,
            "storage.resume_version.created",
            version=version,
            resume_chars=len(resume_text),
        )
        return version

    def list_versions(self, session_id):
        if self.firebase:
            documents = (
                self.firebase.collection("conversations")
                .document(session_id)
                .collection("versions")
                .stream()
            )
            versions = [document.to_dict() for document in documents]
            versions = sorted(versions, key=lambda item: item["version"])
            log_event(
                logger,
                logging.INFO,
                "storage.resume_versions.read",
                item_count=len(versions),
            )
            return versions
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT version, resume_text, note, created_at FROM resume_versions WHERE session_id = ? ORDER BY version",
                (session_id,),
            ).fetchall()
        versions = [dict(row) for row in rows]
        log_event(
            logger,
            logging.INFO,
            "storage.resume_versions.read",
            item_count=len(versions),
        )
        return versions

    def get_messages(self, session_id):
        if self.firebase:
            documents = (
                self.firebase.collection("conversations")
                .document(session_id)
                .collection("messages")
                .order_by("created_at")
                .stream()
            )
            messages = [document.to_dict() for document in documents]
            log_event(
                logger,
                logging.INFO,
                "storage.messages.read",
                item_count=len(messages),
            )
            return messages
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()
        messages = [dict(row) for row in rows]
        log_event(
            logger,
            logging.INFO,
            "storage.messages.read",
            item_count=len(messages),
        )
        return messages

    def delete_session(self, session_id):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("A valid session ID is required.")
        if self.firebase:
            conversation = self.firebase.collection("conversations").document(session_id)
            for collection_name in ("messages", "versions"):
                for document in conversation.collection(collection_name).stream():
                    document.reference.delete()
            conversation.delete()
            log_event(
                logger, logging.INFO, "storage.session.deleted", outcome="success"
            )
            return
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            connection.execute(
                "DELETE FROM resume_versions WHERE session_id = ?", (session_id,)
            )
        log_event(logger, logging.INFO, "storage.session.deleted", outcome="success")

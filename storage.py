import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class ResumeStore:
    def __init__(self):
        self.firebase = None
        service_account_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH")
        if service_account_path:
            self._initialize_firebase(service_account_path)
        else:
            configured_path = os.getenv("RESUME_DB_PATH", "data/resume_optimizer.db")
            self.db_path = Path(configured_path)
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
        created_at = self._now()
        if self.firebase:
            self.firebase.collection("conversations").document(session_id).collection(
                "messages"
            ).document(str(uuid.uuid4())).set(
                {"role": role, "content": content, "created_at": created_at}
            )
            return
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO messages (id, session_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), session_id, role, content, created_at),
            )

    def add_version(self, session_id, resume_text, note):
        versions = self.list_versions(session_id)
        version = max((item["version"] for item in versions), default=0) + 1
        created_at = self._now()
        if self.firebase:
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
            return version
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO resume_versions (session_id, version, resume_text, note, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, version, resume_text, note, created_at),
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
            return sorted(versions, key=lambda item: item["version"])
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT version, resume_text, note, created_at FROM resume_versions WHERE session_id = ? ORDER BY version",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_messages(self, session_id):
        if self.firebase:
            documents = (
                self.firebase.collection("conversations")
                .document(session_id)
                .collection("messages")
                .order_by("created_at")
                .stream()
            )
            return [document.to_dict() for document in documents]
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

import os
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from logging import INFO
from unittest.mock import patch

from agents import build_chat_model, optimize_resume
from company_agent import CompanyResearchAgent
from job_agent import JobDescriptionMatchingAgent
from section_agent import SectionEnhancementAgent
from translation_agent import TranslationLocalizationAgent
from config import AppConfig
from logging_config import close_logging, configure_logging, log_event
from docx import Document
from resume_parser import extract_resume_text
from storage import ResumeStore


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return FakeResponse(next(self.responses))


class AgentTests(unittest.TestCase):
    def test_defines_four_named_specialist_agents(self):
        specialists = [
            CompanyResearchAgent,
            JobDescriptionMatchingAgent,
            TranslationLocalizationAgent,
            SectionEnhancementAgent,
        ]
        self.assertEqual(
            [specialist.key for specialist in specialists],
            ["company", "job", "translation", "section"],
        )
        self.assertTrue(all(specialist.label for specialist in specialists))
        self.assertTrue(all(specialist.instructions for specialist in specialists))

    def test_builds_gemini_chat_model(self):
        model = build_chat_model("test-api-key", "gemini-2.5-flash")
        self.assertEqual(model.model.rsplit("/", 1)[-1], "gemini-2.5-flash")

    def test_routes_and_applies_specialist_result(self):
        model = FakeModel(
            [
                '{"agents": ["section"]}',
                '{"updated_resume": "Improved resume", "summary": "Strengthened the summary.", '
                '"rationale": "Clarified impact without adding facts."}',
            ]
        )
        result = optimize_resume(
            model=model,
            request="Improve my professional summary",
            resume_text="Original resume",
        )

        self.assertEqual(result["agents"], ["section"])
        self.assertEqual(result["updated_resume"], "Improved resume")
        self.assertIn("Strengthened the summary.", result["summary"])

    def test_graph_hands_resume_between_multiple_specialists(self):
        model = FakeModel(
            [
                '{"agents": ["company", "job"]}',
                '{"updated_resume": "Company-tailored resume", "summary": "Aligned wording.", '
                '"rationale": "Used the supplied company context."}',
                '{"updated_resume": "Job-matched resume", "summary": "Highlighted relevant work.", '
                '"rationale": "Matched supported experience to the job."}',
            ]
        )

        result = optimize_resume(
            model=model,
            request="Tailor this resume to the company and job",
            resume_text="Original resume",
            company="Example Co",
            job_description="Relevant experience required",
        )

        self.assertEqual(result["agents"], ["company", "job"])
        self.assertEqual(result["updated_resume"], "Job-matched resume")
        next_agent_prompt = "\n".join(message.content for message in model.prompts[2])
        self.assertIn("Company-tailored resume", next_agent_prompt)
        self.assertIn("Job description matching", result["summary"])

    def test_job_agent_returns_heuristic_score_and_skill_gaps(self):
        model = FakeModel(
            [
                '{"agents": ["job"]}',
                '{"updated_resume": "Matched resume", "summary": "Highlighted Python experience.", '
                '"rationale": "Used evidence supported by the resume.", '
                '"match_score": 72, "skill_gaps": ["Kubernetes", "AWS"]}',
            ]
        )

        result = optimize_resume(
            model=model,
            request="Match this resume to the job and list gaps",
            resume_text="Python engineer",
            job_description="Requires Python, Kubernetes, and AWS",
        )

        self.assertEqual(result["agents"], ["job"])
        self.assertEqual(result["match_score"], 72)
        self.assertEqual(result["skill_gaps"], ["Kubernetes", "AWS"])


class ResumeParserTests(unittest.TestCase):
    def test_extracts_utf8_text_file(self):
        result = extract_resume_text("resume.txt", b"\xef\xbb\xbfJane Doe\nEngineer")
        self.assertEqual(result, "Jane Doe\nEngineer")

    def test_rejects_empty_text_file(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            extract_resume_text("resume.txt", b"")

    def test_rejects_oversized_text_file(self):
        with patch.dict(os.environ, {"MAX_RESUME_CHARS": "5"}, clear=True):
            with self.assertRaisesRegex(ValueError, "character limit"):
                extract_resume_text("resume.txt", b"Jane Doe Engineer")

    def test_rejects_mismatched_mime_type(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            extract_resume_text("resume.txt", b"Jane Doe", "application/pdf")

    def test_rejects_file_over_upload_limit(self):
        with patch.dict(os.environ, {"MAX_UPLOAD_BYTES": "4"}, clear=True):
            with self.assertRaisesRegex(ValueError, "size limit"):
                extract_resume_text("resume.txt", b"Jane Doe")

    def test_extracts_docx_and_checks_archive_signature(self):
        document = Document()
        document.add_paragraph("Jane Doe - Engineer")
        content = BytesIO()
        document.save(content)

        result = extract_resume_text(
            "resume.docx",
            content.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        self.assertIn("Jane Doe - Engineer", result)

        with self.assertRaisesRegex(RuntimeError, "Could not read"):
            extract_resume_text(
                "resume.docx",
                b"not a zip archive",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )


class ConfigurationAndLoggingTests(unittest.TestCase):
    def test_rejects_invalid_size_configuration(self):
        with patch.dict(os.environ, {"MAX_UPLOAD_BYTES": "0"}, clear=True):
            with self.assertRaises(ValueError):
                AppConfig.from_env()

    def test_writes_redacted_json_events_to_rotating_log_file(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "app.jsonl")
            logger = configure_logging(
                AppConfig(log_file_path=log_path, log_level="DEBUG"),
                include_console=False,
            )
            try:
                log_event(
                    logger,
                    INFO,
                    "resume.optimization.completed",
                    outcome="success",
                    resume_chars=120,
                    item_count=2,
                    agent_names=["job", "section"],
                    secret_text="must not be logged",
                )
                logger.info("api_key=example-secret")
            finally:
                close_logging()

            with open(log_path, encoding="utf-8") as log_file:
                entries = [json.loads(line) for line in log_file]
            self.assertEqual(entries[0]["event"], "resume.optimization.completed")
            self.assertEqual(entries[0]["item_count"], 2)
            self.assertEqual(entries[0]["agent_names"], ["job", "section"])
            self.assertNotIn("must not be logged", json.dumps(entries))
            self.assertNotIn("example-secret", json.dumps(entries))

    def test_rotates_log_file_at_configured_size(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "app.jsonl")
            logger = configure_logging(
                AppConfig(
                    log_file_path=log_path,
                    log_file_max_bytes=200,
                    log_file_backup_count=2,
                ),
                include_console=False,
            )
            try:
                for index in range(6):
                    log_event(
                        logger,
                        INFO,
                        "storage.operation.completed",
                        request_id="request-{}".format(index),
                        outcome="success",
                    )
            finally:
                close_logging()

            self.assertTrue(os.path.isfile(log_path + ".1"))


class ResumeStoreTests(unittest.TestCase):
    def test_persists_messages_and_resume_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = os.path.join(directory, "resume.db")
            with patch.dict(
                os.environ,
                {"RESUME_DB_PATH": database_path},
                clear=True,
            ):
                store = ResumeStore()
                first = store.add_version("session-1", "Original resume", "Original")
                store.add_message("session-1", "user", "Improve my summary")
                second = store.add_version("session-1", "Updated resume", "Summary improved")

                self.assertEqual((first, second), (1, 2))
                versions = store.list_versions("session-1")
                self.assertEqual(
                    [item["resume_text"] for item in versions],
                    ["Original resume", "Updated resume"],
                )
                self.assertEqual(
                    store.get_messages("session-1")[0]["content"],
                    "Improve my summary",
                )

    def test_deletes_a_session_and_validates_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = os.path.join(directory, "resume.db")
            with patch.dict(
                os.environ,
                {"RESUME_DB_PATH": database_path},
                clear=True,
            ):
                store = ResumeStore()
                store.add_version("session-1", "Original resume", "Original")
                store.add_message("session-1", "user", "Improve my summary")
                with self.assertRaisesRegex(ValueError, "role"):
                    store.add_message("session-1", "tool", "Not allowed")
                store.delete_session("session-1")
                self.assertEqual(store.list_versions("session-1"), [])
                self.assertEqual(store.get_messages("session-1"), [])

    def test_allocates_versions_without_collisions_under_concurrent_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = os.path.join(directory, "resume.db")
            with patch.dict(
                os.environ,
                {"RESUME_DB_PATH": database_path},
                clear=True,
            ):
                store = ResumeStore()
                with ThreadPoolExecutor(max_workers=8) as executor:
                    versions = list(
                        executor.map(
                            lambda index: store.add_version(
                                "session-concurrent", "Resume {}".format(index), "Update"
                            ),
                            range(16),
                        )
                    )

                self.assertEqual(sorted(versions), list(range(1, 17)))


if __name__ == "__main__":
    unittest.main()

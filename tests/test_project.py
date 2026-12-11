import os
import tempfile
import unittest
from unittest.mock import patch

from agents import build_chat_model, optimize_resume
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


class ResumeParserTests(unittest.TestCase):
    def test_extracts_utf8_text_file(self):
        result = extract_resume_text("resume.txt", b"\xef\xbb\xbfJane Doe\nEngineer")
        self.assertEqual(result, "Jane Doe\nEngineer")

    def test_rejects_empty_text_file(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            extract_resume_text("resume.txt", b"")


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


if __name__ == "__main__":
    unittest.main()

# Careerflow Resume Studio

A Streamlit conversational resume editor built with LangGraph, LangChain, and Gemini. Upload a PDF, DOCX, or TXT resume, then request company tailoring, job-description matching, translation/localization, or section improvements. A routing agent coordinates specialist agents and hands each result to the next before saving the new resume version.

## Run locally

1. Use Python 3.10+ and create/activate a virtual environment.
2. Install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
4. Set `GOOGLE_API_KEY` in `.env` or the server environment. Credentials are never requested in the UI.
5. Start the app:

   ```powershell
   streamlit run app.py
   ```

The default model is `gemini-2.5-flash`. Change it in the sidebar or set `GEMINI_MODEL` to another Gemini model enabled for your API key.

## Features

- **Multi-agent orchestration:** A LangGraph state graph routes the request to company, job, translation, and section specialist nodes in separate modules: `company_agent.py`, `job_agent.py`, `translation_agent.py`, and `section_agent.py`. Specialists run in sequence when a request spans multiple tasks, each receiving the previous agent's updated resume and handoff.
- **Conversation router:** Uses Gemini to choose one or more specialists. A deterministic keyword fallback is used if the router response is malformed.
- **Company research & optimization:** Can fetch search results through Tavily when `TAVILY_API_KEY` is configured. Sources are linked in the chat. Without Tavily, the system is instructed not to claim current, verified company research.
- **Job-description matching:** Incorporates the job description supplied in the sidebar, identifies fit and gaps, and emphasizes relevant existing experience.
- **Translation & localization:** Translates the resume and adapts conventions for the requested locale without inventing fluency or qualifications.
- **Section enhancement:** Improves requested sections and the overall resume. All agents are instructed to preserve facts and use placeholders instead of invented metrics.
- **Conversation context:** Recent chat messages are passed to specialists, and the current resume is the starting point for each new request.
- **Version history:** Every uploaded resume and successful optimization is persisted as a version. The sidebar can switch between versions and undo/redo edits.
- **Parsing:** Extracts text from text-based PDFs, DOCX paragraphs/tables, and TXT files. Scanned PDFs require OCR before upload.
- **Storage:** SQLite is the default (`data/resume_optimizer.db`). Set `FIREBASE_SERVICE_ACCOUNT_PATH` to a Firebase service-account JSON file to use Firestore instead. Firebase credentials are never bundled in this project.

## Architecture

`app.py` provides the Streamlit chat, upload, target details, version controls, and resume display. `resume_parser.py` extracts text from supported file formats. `agents.py` defines the LangChain Gemini model, LangGraph state graph, intent router, four specialist nodes, and optional Tavily search. `storage.py` persists messages and resume versions using SQLite or Firestore.

The router chooses one or more agent IDs (`company`, `job`, `translation`, `section`). Each selected specialist receives the current full resume, the user request, recent conversation context, optional job/company context, and a brief handoff from the previous specialist. The agent must return structured JSON with the complete revised resume, a user-facing change summary, and a concise rationale. Results failing the expected shape are surfaced as errors instead of being silently applied.

## Configuration and data handling

- The resume and conversation are sent to the Gemini API when a chat request is submitted. The app stores user conversations and resume versions in SQLite by default; configure Firestore to store them there instead.
- Company search sends the company query to Tavily only when an API key is configured. Search results are included as linked sources.
- Keep `.env`, Firebase credentials, and database files out of source control. The supplied `.gitignore` excludes the usual local secret and database paths.
- Do not use this prototype as an automated hiring decision system. Review every edit for accuracy, voice, and fit before using it.

## Production safeguards

- API keys and service credentials are loaded from environment variables or Streamlit session state; they are not persisted to the SQLite database.
- Uploads are capped by `MAX_UPLOAD_BYTES` (10 MB by default), while extracted resume text is capped by `MAX_RESUME_CHARS` (100,000 characters by default).
- SQLite uses WAL mode, busy timeouts, indexes, and parameterized queries for concurrent, reliable local use.
- LLM requests enforce timeouts and structured JSON responses. Specialist agents may only return complete resume text, a change summary, and a rationale.
- Gemini credentials are read from `GOOGLE_API_KEY` in the environment or `.env`; there is no API-key input in the UI.
- Application events are written as rotating JSON Lines to `logs/resumemate.jsonl` by default. Logs include event names, outcomes, timings, and error types, but deliberately exclude resume text, prompts, model output, and credentials.
- `FIREBASE_SERVICE_ACCOUNT_PATH` can provide Firestore-backed storage for deployments that require managed persistence.
- Set `LOG_LEVEL` and the `LOG_FILE_*` variables to control local application logging. For multi-process production deployments, send JSON logs to stdout and use the platform log collector rather than sharing a rotating file between containers. Keep provider credentials outside source control and rotate them regularly.

| Variable | Default | Purpose |
|---|---:|---|
| `GOOGLE_API_KEY` | unset | Gemini provider credential |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model used for routing and editing |
| `TAVILY_API_KEY` | unset | Enables verified company web research |
| `TAVILY_TIMEOUT_SECONDS` | `15` | Tavily request timeout |
| `MAX_UPLOAD_BYTES` | `10485760` | Maximum uploaded file size |
| `MAX_RESUME_CHARS` | `100000` | Maximum extracted resume size |
| `RESUME_DB_PATH` | `data/resume_optimizer.db` | Local SQLite database path |
| `FIREBASE_SERVICE_ACCOUNT_PATH` | unset | Enables Firestore persistence |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `LOG_FILE_PATH` | `logs/resumemate.jsonl` | Local rotating JSON log file |
| `LOG_FILE_MAX_BYTES` | `5242880` | Maximum size of each log file |
| `LOG_FILE_BACKUP_COUNT` | `5` | Rotated log files to retain |

## Responsible Use of AI

This project was created with AI coding assistance (Copilot SDK in VS Code). AI assistance was used to interpret the assignment, design the application structure, draft implementation code and documentation, and reason about validation. The app uses Gemini for request routing and resume edits, and optionally Tavily for company web research. Generated resume content can be inaccurate: agents are instructed not to fabricate credentials or accomplishments, but users must review all output before sharing it. Resume data can contain sensitive personal information; company searches are sent to Tavily only when configured. The source conversation for this work is available in the Copilot session that created the project.

## Demo walkthrough

1. Start the app and upload a text-based resume.
2. Add a company and/or paste a job description in the sidebar.
3. Ask for a targeted edit in chat; review the routed agents, change summary, and updated resume.
4. Use the version selector or Undo/Redo to compare earlier resume states.
5. To demonstrate company citations, set `TAVILY_API_KEY` before starting the app.

# ResumeMate AI Architecture and Implementation Plan

## Assessment of the current repository

The application is a working Streamlit resume editor. `app.py` owns the UI,
session state, file uploads, provider setup, orchestration calls, and persistence
coordination. `agents.py` defines a Gemini-backed LangGraph router and four
sequential specialists. `resume_parser.py` extracts PDF, DOCX, and TXT content.
`storage.py` writes messages and full resume versions to SQLite or Firestore.
The current tests exercise the graph, parsing basics, and local persistence.

Existing safeguards include parameterized SQLite statements, environment-based
configuration, upload/extracted-text size checks, model timeouts, and a
responsible-use notice. `.env` and the local database are ignored by Git. The
working tree also contains a large tracked `venv/` directory; it should be
removed from version control in a separate, reviewed repository-hygiene change,
not deleted as part of this application refactor.

### Material gaps and risks

- The UI asks for a Gemini API key despite the desired `.env`-only workflow.
- Streamlit sessions are anonymous. A random session ID is not authentication,
  tenant isolation, or an authorization boundary.
- Resume text and conversation content are stored in full, without configurable
  retention, ownership records, or user-facing deletion controls.
- There is no API/backend boundary. The UI calls agents and storage directly.
- The model factory is Gemini-specific. The current workflow has no durable
  LangGraph checkpointing, human approval gate, usage/cost accounting, or
  independent output QA stage.
- Upload checks rely primarily on filename extension and size; declared MIME
  type and file signatures are not checked together.
- SQLite and Firestore are the only persistence implementations. Version
  allocation is not safe against concurrent writers in every backend.
- No SQLAlchemy/Alembic migrations, PostgreSQL deployment, RAG/vector index,
  CI pipeline, container build, or operational health/readiness endpoints exist.
- Tests use `unittest`; there are no API, authorization, workflow failure,
  retrieval, or end-to-end tests, and no measured coverage baseline.
- Firebase and external model/search calls require credentials and services;
  no live integration can be claimed from the local test suite.

## Proposed architecture

Keep Streamlit as the presentation layer and introduce a FastAPI application
for HTTP use cases. Keep business workflows framework-independent where
practical. Inject repository, LLM, embedding, retrieval, and telemetry
interfaces into application services. Use PostgreSQL/SQLAlchemy/Alembic for
managed deployments and a local SQLite profile for development. Use FAISS for
local retrieval and a PostgreSQL pgvector adapter for a managed production
profile. An external OIDC identity provider should supply authenticated
identities; the application must enforce owner/tenant filters and roles in the
service/repository layer, not trust a client-supplied session ID.

```mermaid
flowchart LR
    Browser[User browser] --> UI[Streamlit UI]
    UI --> API[FastAPI transport]
    API --> Auth[OIDC authentication and RBAC]
    API --> Services[Application services]
    Services --> Repos[Repository interfaces]
    Repos --> DB[(PostgreSQL / local SQLite)]
    Services --> Workflow[LangGraph workflow]
    Workflow --> Providers[LLM provider adapters]
    Workflow --> Retrieval[RAG retrieval interface]
    Retrieval --> Vectors[(FAISS local / pgvector production)]
    Services --> Telemetry[Structured logs and optional OpenTelemetry]
```

### Layer and ownership boundaries

| Layer | Responsibility |
|---|---|
| `domain/` | Typed business entities, policy, and validation; no UI or provider SDK imports |
| `application/` | Use cases for upload, analysis, optimization, versioning, and deletion |
| `repositories/` | Persistence interfaces and SQLite/PostgreSQL implementations |
| `providers/` | Provider-neutral chat/embedding contracts and configured adapters |
| `workflows/` | Bounded LangGraph state machine, checkpointing, QA, retries, and approval |
| `api/` | FastAPI routes, request/response schemas, auth dependencies, health checks |
| Streamlit | Presentation only; API credentials are server-side and never user-entered |
| `observability/` | Request IDs, redacted structured logs, traces, and usage metrics |

### Agent workflow

```mermaid
flowchart TD
    Start[Validated request and owned resume] --> Route[Deterministic intent selection]
    Route --> Resume[Resume analysis]
    Route --> Job[Job description analysis]
    Resume --> Optimize[Resume optimization]
    Job --> Gaps[Skills gap and heuristic ATS analysis]
    Gaps --> Optimize
    Optimize --> QA[Quality and factuality checks]
    QA -->|Invalid or unsupported| Retry[Bounded repair attempt]
    Retry --> QA
    QA -->|Needs user confirmation| Approval[Human approval]
    Approval -->|Approved| Save[Save version and audit event]
    QA -->|Pass| Save
    Save --> Prep[Optional interview/career recommendations]
    Prep --> End[Return validated result and sources]
```

The workflow should remain a bounded state machine, not a collection of
unrestricted autonomous agents. ATS results must be labeled as heuristic
estimates, never as scores from a real ATS vendor. Generated claims must be
supported by the resume or explicitly supplied facts.

## Incremental implementation plan and gates

Each phase is a separate change set. At each gate, run the focused automated
tests, a startup/import smoke test, and the affected user workflow before
marking the phase complete. Do not expose a production deployment until its
required identity, database, secret, and observability settings have been
configured and tested.

| Phase | Deliverables and acceptance gate |
|---|---|
| 1. Assessment | Inventory current behavior, dependencies, security boundaries, tests, and repository hygiene. This assessment is complete in this document. |
| 2. Architecture and plan | Agree on boundaries, ownership model, provider strategy, persistence and retrieval adapters, and phase gates. This proposal is documented; identity-provider choice remains an explicit deployment decision. |
| 3. Critical security fixes | Remove the API-key UI; validate upload size, media type/signature, and content; redact secrets; add secure errors and focused regression tests. |
| 4. Modular backend | Introduce typed domain/application services, repositories, Pydantic API contracts, FastAPI routes, dependency injection, request IDs, and health/readiness endpoints while retaining Streamlit. |
| 5. Agents and RAG | Add provider-neutral model interfaces, bounded deterministic LangGraph workflows, durable checkpoints, validated specialist outputs, QA/approval, chunking, metadata, FAISS local retrieval, and configurable pgvector retrieval. |
| 6. Database and persistence | Add SQLAlchemy models and Alembic migrations for owner-scoped sessions, metadata, messages, versions, jobs, audit events, and usage; retain local SQLite configuration and test PostgreSQL migrations. Minimize retained resume content. |
| 7. Authentication and authorization | Integrate the selected OIDC provider, verify JWT issuer/audience/signatures, map roles, enforce owner/tenant access, rate-limit authenticated routes, and test cross-user isolation. No custom password store or trusted client identity headers. |
| 8. Frontend | Keep Streamlit; move data operations behind the API and provide accessible upload, analysis, workflow status, comparison, editing, export, and failure states. |
| 9. Testing and observability | Migrate/add pytest unit, integration, API, workflow, parser, retrieval, security, and regression tests; measure coverage; add structured redacted logs, traces, and LLM usage/cost accounting. |
| 10. Deployment and DevOps | Add Docker/Compose, readiness checks, CI lint/test/security scans, migrations, Render configuration, and AWS ECS deployment guidance. Keep paid/hosted services optional. |
| 11. Documentation and verification | Complete API, local setup, security, operations, troubleshooting, and deployment documentation; run final test/build/container checks and report verified scope and limitations. |

## Decisions and limits

- **Authentication:** production authentication requires a configured OIDC
  issuer/client and role mapping. A provider-neutral integration is preferable;
  the concrete IdP must be selected before production auth is enabled.
- **Database:** local SQLite is appropriate for development only; PostgreSQL is
  the managed deployment target. Firebase support should remain only while a
  tested repository adapter and migration strategy are maintained.
- **Retrieval:** FAISS is a local adapter; pgvector is the proposed managed
  adapter to reuse PostgreSQL operations. Embeddings require a configured
  provider and must not be generated from resume content without clear user
  consent.
- **LLMs and observability:** Gemini remains the initial provider. Other
  providers, LangSmith, and hosted tracing are opt-in adapters, not assumed
  capabilities. Never log prompts, raw resumes, credentials, or provider
  response bodies by default.
- **Compliance:** no regulatory or security certification is claimed. Such a
  claim requires controls, operational evidence, and an independent assessment.
- **Deployment readiness:** a Docker image or health route alone does not make
  a system highly available or production-secure. Deployment readiness depends
  on the configured IdP, secret manager, database, backups, retention policy,
  network controls, monitoring, and operational procedures.

## Current implementation status

Phase 1 assessment and Phase 2 architecture proposal are documented above.
The first Phase 3 increment removes API-key entry from the UI, validates
configured environment settings and uploaded MIME/signatures, adds rotating
redacted JSON application logs, and makes SQLite resume version numbering
transactional. This is not a substitute for authentication, tenant isolation,
or a privacy/retention policy. Later phases remain planned until their code
and acceptance checks are present in the repository.

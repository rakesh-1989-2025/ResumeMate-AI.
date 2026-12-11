import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from google.api_core.exceptions import GoogleAPIError
from requests import RequestException

from agents import (
    AGENT_LABELS,
    build_chat_model,
    optimize_resume,
    research_company,
)
from resume_parser import extract_resume_text
from storage import ResumeStore

load_dotenv()

st.set_page_config(
    page_title="Resume Copilot",
    page_icon="✨",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(108, 92, 231, .10), transparent 34%),
            #f7f8fc;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1480px;
        padding-top: 1.5rem;
        padding-bottom: 5rem;
    }
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, .88);
        border-right: 1px solid rgba(89, 92, 130, .12);
    }
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, .88);
        border: 1px solid rgba(89, 92, 130, .12);
        border-radius: 18px;
        padding: .8rem 1rem;
        margin-bottom: .8rem;
        box-shadow: 0 6px 22px rgba(37, 39, 68, .035);
    }
    [data-testid="stChatInput"] {
        border-radius: 18px;
        box-shadow: 0 8px 26px rgba(37, 39, 68, .10);
    }
    .resume-hero {
        padding: 1.2rem 1.4rem;
        margin: .2rem 0 1.2rem;
        border: 1px solid rgba(89, 92, 130, .12);
        border-radius: 20px;
        background: rgba(255, 255, 255, .82);
        box-shadow: 0 8px 28px rgba(37, 39, 68, .045);
    }
    .resume-hero h1 { margin: 0; font-size: 1.85rem; letter-spacing: -.04em; }
    .resume-hero p { margin: .35rem 0 0; color: #656a7b; }
    .model-pill {
        display: inline-block;
        padding: .4rem .7rem;
        border-radius: 999px;
        background: #efedff;
        color: #5144b8;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .04em;
    }
    .welcome-card {
        padding: 1.3rem;
        border: 1px solid rgba(89, 92, 130, .12);
        border-radius: 18px;
        background: rgba(255, 255, 255, .75);
        margin: .5rem 0 1rem;
    }
    .welcome-card h3 { margin: 0 0 .35rem; }
    .welcome-card p { color: #656a7b; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_store():
    return ResumeStore()


def initialize_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.versions = []
        st.session_state.current_version = None
        st.session_state.resume_text = ""
        st.session_state.resume_name = ""
        st.session_state.last_result = None
        st.session_state.queued_prompt = None
    if "resume_name" not in st.session_state:
        st.session_state.resume_name = ""
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None


def refresh_versions(store):
    st.session_state.versions = store.list_versions(st.session_state.session_id)


def start_new_chat(store):
    resume_text = st.session_state.resume_text
    resume_name = st.session_state.resume_name
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.versions = []
    st.session_state.current_version = None
    st.session_state.last_result = None
    st.session_state.queued_prompt = None
    st.session_state.resume_name = resume_name if resume_text else ""
    if resume_text:
        version = store.add_version(
            st.session_state.session_id,
            resume_text,
            "Resume carried into a new conversation",
        )
        st.session_state.current_version = version
    refresh_versions(store)
    st.rerun()


def render_version_controls():
    versions = st.session_state.versions
    if not versions:
        return

    version_ids = [item["version"] for item in versions]
    current_version = st.session_state.current_version or version_ids[-1]
    if current_version not in version_ids:
        current_version = version_ids[-1]

    selected_version = st.selectbox(
        "Resume version",
        options=version_ids,
        index=version_ids.index(current_version),
        format_func=lambda value: "Original" if value == 1 else "Version {}".format(value),
    )
    selected = next(item for item in versions if item["version"] == selected_version)
    if selected_version != st.session_state.current_version:
        st.session_state.current_version = selected_version
        st.session_state.resume_text = selected["resume_text"]
        st.rerun()

    col1, col2 = st.columns(2)
    current_index = version_ids.index(selected_version)
    with col1:
        if st.button("← Undo", disabled=current_index == 0, use_container_width=True):
            previous = versions[current_index - 1]
            st.session_state.current_version = previous["version"]
            st.session_state.resume_text = previous["resume_text"]
            st.rerun()
    with col2:
        if st.button("Redo →", disabled=current_index == len(version_ids) - 1, use_container_width=True):
            following = versions[current_index + 1]
            st.session_state.current_version = following["version"]
            st.session_state.resume_text = following["resume_text"]
            st.rerun()


initialize_state()
store = get_store()
refresh_versions(store)

hero_title, hero_badge = st.columns([1, 0.25], vertical_alignment="center")
with hero_title:
    st.markdown(
        """
        <div class="resume-hero">
            <h1>Resume Copilot</h1>
            <p>Your AI workspace to tailor, improve, and localize your resume.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_badge:
    st.markdown('<span class="model-pill">GEMINI · MULTI-AGENT</span>', unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Workspace")
    if st.button("＋  New chat", use_container_width=True):
        start_new_chat(store)

    st.divider()
    st.markdown("**Gemini connection**")
    environment_api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    entered_api_key = st.text_input(
        "Gemini API key",
        type="password",
        help="Get a key from Google AI Studio. Sidebar keys are used only for this session.",
    ).strip()
    gemini_api_key = entered_api_key or environment_api_key
    if gemini_api_key:
        st.caption(
            "Using the key entered in this sidebar."
            if entered_api_key
            else "Using GOOGLE_API_KEY from the environment or .env file."
        )
    else:
        st.caption("Add a Gemini API key to send messages.")
    gemini_model = st.text_input(
        "Gemini model",
        value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        help="Change this to another Gemini model available to your API key.",
    ).strip()

    uploaded_file = st.file_uploader(
        "Upload a resume",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, DOCX, and plain text.",
    )
    if st.button("Load resume", disabled=uploaded_file is None, use_container_width=True):
        try:
            extracted = extract_resume_text(uploaded_file.name, uploaded_file.getvalue())
            version = store.add_version(
                st.session_state.session_id,
                extracted,
                "Original uploaded resume",
            )
            st.session_state.resume_text = extracted
            st.session_state.resume_name = uploaded_file.name
            st.session_state.current_version = version
            st.session_state.last_result = None
            refresh_versions(store)
            st.success("Resume loaded.")
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))

    st.divider()
    st.markdown("**Tailoring context**")
    company = st.text_input("Company", placeholder="e.g. Google")
    job_description = st.text_area(
        "Job description",
        height=150,
        placeholder="Paste a job description to enable precise matching.",
    )
    st.caption(
        "Company web research uses Tavily when TAVILY_API_KEY is configured. "
        "Otherwise, the model will not claim to have verified current company facts."
    )
    if st.session_state.versions:
        st.divider()
        st.markdown("**Resume history**")
        render_version_controls()

left, right = st.columns([1.2, 0.8], gap="large")
with left:
    conversation_header, conversation_status = st.columns([1, 0.35], vertical_alignment="center")
    with conversation_header:
        st.subheader("Chat")
    with conversation_status:
        if st.session_state.resume_text:
            st.caption("Resume ready")

    if not st.session_state.resume_text:
        st.markdown(
            """
            <div class="welcome-card">
                <h3>Let’s make your resume work harder.</h3>
                <p>Upload a resume in the sidebar to start a conversation. Your original stays saved as a version.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not st.session_state.messages:
        st.markdown(
            """
            <div class="welcome-card">
                <h3>What would you like to improve?</h3>
                <p>Choose a starter or type your own request below.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        quick_prompts = [
            ("🎯  Match a job", "Tailor my resume to the job description in the sidebar."),
            ("🏢  Target a company", "Optimize my resume for the company in the sidebar."),
            ("✨  Improve a section", "Improve my professional summary and make it more impactful."),
            ("🌎  Translate", "Translate my resume to Spanish for the Mexican market."),
        ]
        prompt_columns = st.columns(2)
        for index, (label, prompt) in enumerate(quick_prompts):
            if prompt_columns[index % 2].button(
                label,
                key="quick_prompt_{}".format(index),
                use_container_width=True,
            ):
                st.session_state.queued_prompt = prompt
                st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("agents"):
                st.caption("Agents: " + " · ".join(message["agents"]))
            if message.get("rationale"):
                with st.expander("How the resume was updated"):
                    st.markdown(message["rationale"])

    typed_message = st.chat_input(
        "Message Resume Copilot...",
        disabled=not st.session_state.resume_text,
    )
    queued_prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None
    user_message = queued_prompt or typed_message
    if user_message:
        if not gemini_api_key:
            st.error("Enter a Gemini API key in the sidebar or set GOOGLE_API_KEY in your environment.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_message})
            store.add_message(st.session_state.session_id, "user", user_message)
            with st.chat_message("user"):
                st.markdown(user_message)

            try:
                model = build_chat_model(gemini_api_key, gemini_model)
                company_context = ""
                sources = []
                if company:
                    company_context, sources = research_company(company)

                with st.chat_message("assistant"):
                    with st.spinner("Routing your request and updating the resume..."):
                        result = optimize_resume(
                            model=model,
                            request=user_message,
                            resume_text=st.session_state.resume_text,
                            company=company,
                            job_description=job_description,
                            company_context=company_context,
                            history=st.session_state.messages[:-1],
                        )

                    agent_names = [AGENT_LABELS[key] for key in result["agents"]]
                    summary = result["summary"]
                    if sources:
                        summary += "\n\n**Company research sources:** " + " · ".join(
                            "[{}]({})".format(source["title"], source["url"])
                            for source in sources
                        )
                    st.markdown(summary)
                    st.caption("Agents: " + " · ".join(agent_names))

                next_version = store.add_version(
                    st.session_state.session_id,
                    result["updated_resume"],
                    result["summary"],
                )
                st.session_state.resume_text = result["updated_resume"]
                st.session_state.current_version = next_version
                st.session_state.last_result = result
                assistant_message = {
                    "role": "assistant",
                    "content": summary,
                    "agents": agent_names,
                    "rationale": result["rationale"],
                }
                st.session_state.messages.append(assistant_message)
                store.add_message(st.session_state.session_id, "assistant", summary)
                refresh_versions(store)
                st.rerun()
            except GoogleAPIError as exc:
                st.error(
                    "Gemini API request failed. Check your Google AI API key, API access, and model name: "
                    "{}".format(exc)
                )
            except (RequestException, ValueError, RuntimeError, OSError) as exc:
                st.error("The request could not be completed: {}".format(exc))

with right:
    preview_header, download_col = st.columns([1, 0.35], vertical_alignment="center")
    with preview_header:
        st.subheader("Resume preview")
    with download_col:
        if st.session_state.resume_text:
            st.download_button(
                "Download",
                data=st.session_state.resume_text,
                file_name="optimized_resume.txt",
                mime="text/plain",
                use_container_width=True,
            )

    if st.session_state.resume_text:
        version_number = st.session_state.current_version
        st.caption(
            "{} · Version {}".format(
                st.session_state.resume_name or "Resume loaded",
                version_number or 1,
            )
        )
        with st.container(border=True):
            st.text_area(
                "Resume content",
                value=st.session_state.resume_text,
                height=490,
                disabled=True,
                label_visibility="collapsed",
            )
    else:
        st.info(
            """
            Your live resume preview will appear here after you upload a file.
            """
        )

    if st.session_state.last_result:
        with st.expander("Latest update details", expanded=True):
            st.markdown(st.session_state.last_result["summary"])
            st.markdown(st.session_state.last_result["rationale"])
            st.caption("Agent notes summarize edits; they are not hidden chain-of-thought.")

st.divider()
st.caption(
    "Privacy: resume text and prompts are sent to Gemini when you submit a request. "
    "By default, conversation data is stored locally in SQLite. Configure Firebase to use Firestore."
)

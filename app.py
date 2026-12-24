"""
AI Content Assistant — Streamlit UI (v2)
Premium dashboard-style frontend around the existing pipeline modules.

Input modes:
  1. Video / Audio  -> YouTube URL or local audio/video file
  2. Document       -> Uploaded PDF / TXT / MD or pasted text

Features:
  - Live, step-by-step processing status (not just a spinner)
  - Results dashboard with quick stats
  - Summary / Action Items / Decisions / Open Questions / Transcript tabs
  - "Ask AI" chat with suggested question chips (RAG over the content)
  - "Translate" tab — full summary + transcript in English & Hindi
  - Download buttons for transcript, summary, and translated text
"""

import os
import tempfile
import textwrap

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

try:
    from core.document_loader import extract_text_from_file
except ImportError:
    extract_text_from_file = None

try:
    from deep_translator import GoogleTranslator
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="AI Content Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg-primary: #0a0714;
    --bg-secondary: #120e22;
    --bg-card: #17132a;
    --bg-card-hover: #1e1938;
    --accent-purple: #9333ea;
    --accent-purple-light: #a855f7;
    --accent-cyan: #06b6d4;
    --accent-pink: #ec4899;
    --text-primary: #f4f2fb;
    --text-muted: #8f8aa8;
    --border-color: #292344;
    --success: #34d399;
}

html, body, .stApp {
    background: radial-gradient(circle at 15% 0%, #1b1338 0%, var(--bg-primary) 45%) fixed;
    color: var(--text-primary);
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: var(--text-primary) !important; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #100c1f 0%, #0a0714 100%);
    border-right: 1px solid var(--border-color);
}
section[data-testid="stSidebar"] * { color: var(--text-primary); }

/* ---- Hero ---- */
.hero-wrap {
    padding: 1.6rem 2rem;
    border-radius: 20px;
    background: linear-gradient(120deg, rgba(147,51,234,0.18), rgba(6,182,212,0.10));
    border: 1px solid var(--border-color);
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, var(--accent-purple-light), var(--accent-cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-sub { color: var(--text-muted); font-size: 0.95rem; margin-top: 0.3rem; }

/* ---- Cards ---- */
.av-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 1rem;
}
.av-card:hover { border-color: rgba(147,51,234,0.4); }

.av-badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    background: rgba(147, 51, 234, 0.18);
    color: var(--accent-purple-light);
    border: 1px solid rgba(147, 51, 234, 0.35);
}

/* ---- Metric cards ---- */
.metric-box {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: left;
}
.metric-label { color: var(--text-muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }
.metric-value { font-size: 1.6rem; font-weight: 700; font-family: 'Space Grotesk', sans-serif; color: var(--accent-cyan); }

/* ---- Buttons ---- */
.stButton > button {
    background: linear-gradient(90deg, var(--accent-purple), var(--accent-cyan));
    color: #0a0714;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    transition: transform 0.15s ease, filter 0.15s ease;
}
.stButton > button:hover { filter: brightness(1.12); transform: translateY(-1px); color: #0a0714; }

.stDownloadButton > button {
    background: transparent;
    border: 1px solid var(--accent-cyan);
    color: var(--accent-cyan);
    border-radius: 10px;
    font-weight: 600;
}
.stDownloadButton > button:hover { background: rgba(6,182,212,0.12); color: var(--accent-cyan); }

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border-color); }
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--text-muted);
    border-radius: 8px 8px 0 0;
    padding: 0.5rem 1rem;
}
.stTabs [aria-selected="true"] {
    color: var(--accent-cyan) !important;
    border-bottom: 2px solid var(--accent-cyan) !important;
    font-weight: 600;
}

/* ---- Chat ---- */
div[data-testid="stChatMessage"] {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
}
div[data-testid="stChatInput"] textarea { color: var(--text-primary); }

/* ---- Text areas / inputs ---- */
.stTextInput input, .stTextArea textarea {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
}

/* ---- File uploader ---- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-card);
    border: 1.5px dashed var(--border-color);
    border-radius: 14px;
}

/* misc */
hr { border-color: var(--border-color); }
.chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.8rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
defaults = {
    "result": None,
    "chat_history": [],
    "source_label": None,
    "translations": {},  # cache: {"summary_hi": "...", "transcript_en": "...", ...}
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --------------------------------------------------------------------------- #
# Pipeline helpers (each step reported live via st.status)
# --------------------------------------------------------------------------- #
def build_result_dict(transcript: str, status) -> dict:
    status.update(label="Generating title...")
    title = generate_title(transcript)

    status.update(label="Writing summary...")
    summary = summarize(transcript)

    status.update(label="Extracting action items...")
    action_items = extract_action_items(transcript)

    status.update(label="Extracting key decisions...")
    decisions = extract_key_decisions(transcript)

    status.update(label="Extracting open questions...")
    questions = extract_questions(transcript)

    status.update(label="Building knowledge base for chat...")
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


def run_video_audio_pipeline(source: str, language: str, status) -> dict:
    status.update(label="Downloading & chunking audio...")
    chunks = process_input(source)

    status.update(label="Transcribing audio (this can take a while on CPU)...")
    transcript = transcribe_all(chunks, language)

    return build_result_dict(transcript, status)


def run_document_pipeline(text: str, status) -> dict:
    return build_result_dict(text, status)


def load_pdf_text(uploaded_file) -> str:
    if extract_text_from_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        try:
            return extract_text_from_file(tmp_path)
        finally:
            os.unlink(tmp_path)

    from pypdf import PdfReader
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        reader = PdfReader(tmp_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    finally:
        os.unlink(tmp_path)


    def translate_text(text: str, target_lang: str) -> str:
       if target_lang == "en":
        return text  # content पहले से English है

    from langchain_groq import ChatGroq
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=5)
    chunks = textwrap.wrap(text, 3000, break_long_words=False, replace_whitespace=False)
    out = []
    for c in chunks:
        prompt = f"Translate into Hindi. Return only the translation.\n\n{c}"
        out.append(llm.invoke(prompt).content)
    return "\n".join(out)


def get_translation(key: str, text: str, lang_code: str) -> str:
    cache_key = f"{key}_{lang_code}"
    if cache_key not in st.session_state.translations:
        with st.spinner(f"Translating {key}..."):
            try:
                st.session_state.translations[cache_key] = translate_text(text, lang_code)
            except Exception as e:
                return f"Translation failed: {e}"
    return st.session_state.translations[cache_key]    

def translate_text(text: str, target_lang: str) -> str:
    if target_lang == "en":
        return text  # content पहले से English है

    from langchain_groq import ChatGroq
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=5)
    chunks = textwrap.wrap(text, 3000, break_long_words=False, replace_whitespace=False)
    out = []
    for c in chunks:
        prompt = f"Translate into Hindi. Return only the translation.\n\n{c}"
        out.append(llm.invoke(prompt).content)
    return "\n".join(out)

 

# def translate_text(text: str, target_lang: str) -> str:
#     """Translate long text in ~4500-char chunks (Google Translate request limit)."""
#     if not TRANSLATION_AVAILABLE:
#         return "⚠️ Translation needs the `deep-translator` package. Run: pip install deep-translator"
#     translator = GoogleTranslator(source="auto", target=target_lang)
#     chunks = textwrap.wrap(text, 4500, break_long_words=False, replace_whitespace=False)
#     out = []
#     for c in chunks:
#         try:
#             out.append(translator.translate(c))
#         except Exception as e:
#             out.append(f"[translation error: {e}]")
#     return " ".join(out)


# def get_translation(key: str, text: str, lang_code: str) -> str:
#     cache_key = f"{key}_{lang_code}"
#     if cache_key not in st.session_state.translations:
#         with st.spinner(f"Translating {key}..."):
#             st.session_state.translations[cache_key] = translate_text(text, lang_code)
#     return st.session_state.translations[cache_key]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:0.3rem;'>"
        "<span style='font-size:1.8rem;'>🧠</span>"
        "<span style='font-size:1.25rem;font-weight:700;font-family:Space Grotesk;'>AI Content Assistant</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Turn any video, audio, or document into insights & conversation.")
    st.markdown("---")

    st.markdown("##### ⚙️ Settings")
    language = st.selectbox("Transcription language", ["english", "hinglish"], index=0)

    st.markdown("---")
    st.markdown("##### 🧭 Pipeline")
    st.markdown(
        "<div style='color:var(--text-muted); font-size:0.85rem; line-height:1.9;'>"
        "1&#41; Ingest source<br>"
        "2&#41; Transcribe / extract text<br>"
        "3&#41; Summarize & analyse<br>"
        "4&#41; Build searchable knowledge base<br>"
        "5&#41; Chat + translate"
        "</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.result:
        st.markdown("---")
        if st.button("🔄 New analysis", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.source_label = None
            st.session_state.translations = {}
            st.rerun()

    st.markdown("---")
    st.caption("Built with Streamlit · College Project")


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero-wrap">
        <span class="av-badge">Video · Audio · Document Intelligence</span>
        <h1 class="hero-title">AI Content Assistant</h1>
        <div class="hero-sub">Upload a meeting recording, YouTube link, or document — get a summary,
        action items, decisions, an AI chat, and a bilingual translation, all in one place.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Input section (only shown before a result exists, to keep the dashboard clean)
# --------------------------------------------------------------------------- #
if not st.session_state.result:
    st.markdown("### 📥 Add Content")
    input_tab, doc_tab = st.tabs(["🎥  Video / Audio / Meeting URL", "📄  Text / Paragraph / Document"])

    with input_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        source = st.text_input(
            "YouTube / meeting URL or local file path",
            placeholder="https://youtube.com/watch?v=... or C:\\path\\to\\file.mp4",
        )
        run_va = st.button("⚡ Analyse", disabled=not source, use_container_width=True, key="va_btn")
        st.markdown("</div>", unsafe_allow_html=True)

        if run_va and source:
            status_box = st.status("Starting pipeline...", expanded=True)
            try:
                st.session_state.result = run_video_audio_pipeline(source, language, status_box)
                st.session_state.chat_history = []
                st.session_state.translations = {}
                st.session_state.source_label = source
                status_box.update(label="Done ✅", state="complete", expanded=False)
                st.rerun()
            except Exception as e:
                status_box.update(label="Failed", state="error", expanded=True)
                st.error(f"Pipeline failed: {e}")

    with doc_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        doc_mode = st.radio("Input type", ["Upload PDF / TXT / MD", "Paste text"], horizontal=True)

        doc_text, uploaded = None, None
        if doc_mode == "Upload PDF / TXT / MD":
            uploaded = st.file_uploader("Upload a file", type=["pdf", "txt", "md"])
            if uploaded is not None:
                if uploaded.name.lower().endswith(".pdf"):
                    doc_text = load_pdf_text(uploaded)
                else:
                    doc_text = uploaded.getvalue().decode("utf-8", errors="ignore")
        else:
            doc_text = st.text_area("Paste your text here", height=200, placeholder="Paste notes, an article, etc.")

        run_doc = st.button("⚡ Analyse document", disabled=not doc_text, use_container_width=True, key="doc_btn")
        st.markdown("</div>", unsafe_allow_html=True)

        if run_doc and doc_text:
            status_box = st.status("Starting pipeline...", expanded=True)
            try:
                st.session_state.result = run_document_pipeline(doc_text, status_box)
                st.session_state.chat_history = []
                st.session_state.translations = {}
                st.session_state.source_label = uploaded.name if uploaded else "Pasted text"
                status_box.update(label="Done ✅", state="complete", expanded=False)
                st.rerun()
            except Exception as e:
                status_box.update(label="Failed", state="error", expanded=True)
                st.error(f"Pipeline failed: {e}")


# --------------------------------------------------------------------------- #
# Results dashboard
# --------------------------------------------------------------------------- #
result = st.session_state.result

if result:
    word_count = len(result["transcript"].split())
    read_minutes = max(1, round(word_count / 200))

    st.markdown(f"## 📌 {result['title']}")
    st.caption(f"Source: {st.session_state.source_label}")

    m1, m2, m3, m4 = st.columns(4)
    for col, label, value in [
        (m1, "Words", f"{word_count:,}"),
        (m2, "Est. read time", f"{read_minutes} min"),
        (m3, "Language", language.capitalize()),
        (m4, "Chat ready", "Yes ✅"),
    ]:
        col.markdown(
            f"<div class='metric-box'><div class='metric-label'>{label}</div>"
            f"<div class='metric-value'>{value}</div></div>",
            unsafe_allow_html=True,
        )

    st.write("")
    (summary_tab, actions_tab, decisions_tab, questions_tab,
     transcript_tab, translate_tab, chat_tab) = st.tabs(
        ["📋 Summary", "✅ Actions", "🔑 Decisions", "❓ Questions",
         "📝 Transcript", "🌐 Translate", "💬 Ask AI"]
    )

    with summary_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        st.write(result["summary"])
        st.markdown("</div>", unsafe_allow_html=True)
        st.download_button("⬇️ Download summary", result["summary"], file_name="summary.txt", use_container_width=False)

    with actions_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        st.write(result["action_items"])
        st.markdown("</div>", unsafe_allow_html=True)

    with decisions_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        st.write(result["key_decisions"])
        st.markdown("</div>", unsafe_allow_html=True)

    with questions_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        st.write(result["open_questions"])
        st.markdown("</div>", unsafe_allow_html=True)

    with transcript_tab:
        st.markdown("<div class='av-card'>", unsafe_allow_html=True)
        st.text_area("Full transcript / extracted text", result["transcript"], height=320)
        st.markdown("</div>", unsafe_allow_html=True)
        st.download_button("⬇️ Download transcript", result["transcript"], file_name="transcript.txt")

    # --- Translate tab: summary + transcript in English & Hindi -------------
    with translate_tab:
        if not TRANSLATION_AVAILABLE:
            st.warning("Install the translation package to enable this tab: `pip install deep-translator`")
        else:
            st.markdown(
                "<span class='av-badge'>Bilingual View</span> "
                "<span style='color:var(--text-muted); font-size:0.85rem;'> "
                "Side-by-side English ↔ Hindi translation of the summary and transcript.</span>",
                unsafe_allow_html=True,
            )
            st.write("")
            content_choice = st.radio("Translate", ["Summary", "Full transcript"], horizontal=True)
            source_text = result["summary"] if content_choice == "Summary" else result["transcript"]
            key_name = "summary" if content_choice == "Summary" else "transcript"

            col_en, col_hi = st.columns(2)
            with col_en:
                st.markdown("**🇬🇧 English**")
                english_version = get_translation(key_name, source_text, "en")
                st.markdown("<div class='av-card'>", unsafe_allow_html=True)
                st.write(english_version)
                st.markdown("</div>", unsafe_allow_html=True)

            with col_hi:
                st.markdown("**🇮🇳 हिंदी (Hindi)**")
                hindi_version = get_translation(key_name, source_text, "hi")
                st.markdown("<div class='av-card'>", unsafe_allow_html=True)
                st.write(hindi_version)
                st.markdown("</div>", unsafe_allow_html=True)

            st.download_button(
                "⬇️ Download bilingual text",
                f"--- ENGLISH ---\n{english_version}\n\n--- हिंदी ---\n{hindi_version}",
                file_name=f"{key_name}_bilingual.txt",
            )

    # --- Ask AI chat ----------------------------------------------------------
    with chat_tab:
        st.markdown(
            "<span class='av-badge'>RAG Chat</span> "
            "<span style='color:var(--text-muted); font-size:0.85rem;'> "
            "Ask anything about the processed content.</span>",
            unsafe_allow_html=True,
        )
        st.write("")

        suggested = [
            "Summarize this in one line",
            "What are the key takeaways?",
            "List any risks or blockers mentioned",
            "Who is responsible for what?",
        ]
        st.markdown("<div class='chip-row'>", unsafe_allow_html=True)
        chip_cols = st.columns(len(suggested))
        chip_clicked = None
        for c, text in zip(chip_cols, suggested):
            if c.button(text, key=f"chip_{text}", use_container_width=True):
                chip_clicked = text
        st.markdown("</div>", unsafe_allow_html=True)

        for role, msg in st.session_state.chat_history:
            with st.chat_message(role):
                st.write(msg)

        question = st.chat_input("Ask a question about this content...") or chip_clicked
        if question:
            st.session_state.chat_history.append(("user", question))
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = ask_question(result["rag_chain"], question)
                    except Exception as e:
                        answer = f"⚠️ Couldn't get an answer: {e}"
                    st.write(answer)
            st.session_state.chat_history.append(("assistant", answer))

else:
    st.markdown(
        "<div class='av-card' style='text-align:center; padding:2.5rem;'>"
        "<div style='font-size:2rem;'>👆</div>"
        "<div style='color:var(--text-muted); margin-top:0.4rem;'>"
        "Add a video, audio link, or document above to get started.</div>"
        "</div>",
        unsafe_allow_html=True,
    ) 
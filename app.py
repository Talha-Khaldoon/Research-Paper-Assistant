"""Streamlit UI for the AI-Powered Research Paper Assistant."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.settings import get_settings
from database.library import PaperLibrary
from modules.chatbot import ask_question_stream
from modules.embeddings import get_embedder
from modules.llm_provider import create_chat_model, create_fallback_chat_model, should_fallback_on_provider_error
from modules.paper_comparator import compare_papers
from modules.rag_pipeline import RAGPipeline, is_research_gap_question
from modules.summarizer import summarize_paper
from modules.vector_store import ChromaVectorStore
from utils.helpers import make_document_id, safe_filename


st.set_page_config(page_title="Research Paper Assistant", page_icon="📚", layout="wide", initial_sidebar_state="expanded")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink: #e6f0f3; --muted: #a4b7c0; --teal: #35b8ad; --pale: #172a33; --gold: #f0cb7a; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -0.03em; color: var(--ink); }
.stApp { background: radial-gradient(ellipse at top, #172b35 0%, #0b141a 55%, #091116 100%); }
[data-testid="stHeader"] { background: rgba(9, 17, 22, .85); }
[data-testid="stSidebar"] { background: #101e28; border-right: 1px solid #22343e; }
[data-testid="stSidebar"] * { color: #e6f0f3 !important; }
[data-testid="stMetric"] { background: #14232d; border: 1px solid #293d47; border-radius: 14px; padding: 16px 18px; box-shadow: 0 4px 18px rgba(0,0,0,.14); }
[data-testid="stMetricLabel"] { color: #a4b7c0 !important; }
[data-testid="stMetricValue"] { color: #f1f7f8 !important; }
div.stButton > button { border-radius: 10px; border: 1px solid #38515c; font-weight: 600; }
div.stButton > button:not([kind="primary"]) { background: #172a33; color: #e6f0f3; }
div.stButton > button[kind="primary"] { background: var(--teal); border-color: var(--teal); color: #071719; }
div.stButton > button:hover { border-color: #53d0c4; color: #ffffff; }
[data-testid="stExpander"], [data-testid="stDataFrame"], [data-testid="stFileUploader"] { background: #14232d; border-color: #293d47; }
[data-testid="stCaptionContainer"] { color: #a4b7c0; }
.hero { background: linear-gradient(120deg,#132b3a,#075c5a); border: 1px solid #24545a; border-radius: 20px; padding: 28px 32px; color: white; margin-bottom: 20px; box-shadow: 0 14px 32px rgba(0,0,0,.22); }
.hero h1 { color: white; margin: 0 0 8px 0; font-size: 2rem; }
.hero p { color: #d9ece9; margin: 0; font-size: 1rem; }
.eyebrow { color: #f0cb7a; font-size: .75rem; font-weight: 700; text-transform: uppercase; letter-spacing: .12em; }
.citation { color: #53d0c4; font-weight: 700; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparing the local research index…")
def get_backend():
    settings = get_settings()
    store = ChromaVectorStore(settings.chroma_dir)
    library = PaperLibrary(settings.sqlite_path)

    class LazyEmbedder:
        def embed_documents(self, texts):
            return get_embedder(settings.embedding_model).embed_documents(texts)

        def embed_query(self, text):
            return get_embedder(settings.embedding_model).embed_query(text)

    pipeline = RAGPipeline(store, LazyEmbedder(), settings.chunk_size, settings.chunk_overlap, settings.top_k)
    return settings, store, library, pipeline


def paper_label(paper: dict) -> str:
    metadata = paper.get("metadata") or {}
    title = metadata.get("title") or paper["filename"]
    year = metadata.get("year", "")
    return f"{title} ({year})" if year and year != "Not identified" else title


def show_sources(sources: list[dict], key_prefix: str) -> None:
    if not sources:
        return
    with st.expander(f"📎 Sources and retrieved passages ({len(sources)})", expanded=False):
        for index, source in enumerate(sources):
            page = source.get("page", "unknown")
            st.markdown(f"**[{source.get('label', f'S{index + 1}')}] {source.get('filename', 'Unknown paper')} · page {page}**")
            st.caption(source.get("text", ""))
            if index < len(sources) - 1:
                st.divider()


@st.cache_resource(show_spinner=False)
def get_cached_chat_model(settings):
    return create_chat_model(settings)


@st.cache_resource(show_spinner=False)
def get_cached_fallback_chat_model(settings):
    return create_fallback_chat_model(settings)


def llm_or_error():
    settings, _, _, _ = get_backend()
    try:
        return get_cached_chat_model(settings)
    except Exception as exc:
        st.error(str(exc))
        st.info("Add the selected provider's API key to a local `.env` file. Uploading and indexing papers does not require an LLM key.")
        return None


def run_with_model_fallback(model, generate):
    try:
        return generate(model)
    except Exception as exc:
        settings, _, _, _ = get_backend()
        if settings.provider != "gemini" or not should_fallback_on_provider_error(exc):
            raise
        st.warning("Gemini is temporarily unavailable. Retrying with Gemini 3.5 Flash-Lite.")
        return generate(get_cached_fallback_chat_model(settings))


def render_dashboard(settings, store, library, papers):
    st.markdown('<div class="hero"><div class="eyebrow">Academic research workspace</div><h1>Research, with evidence.</h1><p>Search across papers, ask grounded questions, and keep every answer traceable to its source page.</p></div>', unsafe_allow_html=True)
    indexed = [paper for paper in papers if paper["status"] == "indexed"]
    columns = st.columns(3)
    columns[0].metric("Research papers", len(papers))
    columns[1].metric("Indexed documents", len(indexed))
    columns[2].metric("Questions asked", library.question_count())
    st.subheader("Recent papers")
    if not papers:
        st.info("Your library is empty. Open **Upload Research Papers** to add your first PDFs.")
    else:
        table = [{
            "Paper": paper_label(paper), "File": paper["filename"], "Status": paper["status"].title(),
            "Chunks": paper["chunk_count"], "Uploaded": paper["uploaded_at"][:16].replace("T", " "),
        } for paper in papers[:8]]
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
    st.caption(f"Local index: `{settings.chroma_dir}` · {store.count_chunks()} indexed text chunks")


def render_upload(settings, pipeline, library):
    st.markdown('<div class="eyebrow">Build your evidence library</div>', unsafe_allow_html=True)
    st.title("Upload research papers")
    st.write("Add one or more text-based PDFs. The app extracts page-aware passages, embeds them locally, and indexes them for retrieval.")
    files = st.file_uploader("Select PDF papers", type=["pdf"], accept_multiple_files=True, max_upload_size=settings.max_upload_mb, key="paper_upload")
    if st.button("Process selected PDFs", type="primary", disabled=not files):
        for uploaded in files or []:
            filename = safe_filename(uploaded.name)
            content = uploaded.getvalue()
            doc_id = make_document_id(filename, content)
            existing = library.get_paper(doc_id)
            if existing and existing["status"] == "indexed":
                st.info(f"{filename} is already indexed.")
                continue
            if len(content) > settings.max_upload_mb * 1024 * 1024:
                st.error(f"{filename} exceeds the {settings.max_upload_mb} MB upload limit.")
                continue
            try:
                with st.status(f"Processing {filename}…", expanded=False) as status:
                    metadata, chunks = pipeline.index_pdf(content, filename, doc_id)
                    library.upsert_paper(doc_id, filename, "indexed", chunks, metadata)
                    status.update(label=f"Indexed {filename}: {chunks} chunks", state="complete")
                st.success(f"Added **{metadata.get('title', filename)}** · {chunks} searchable chunks")
            except Exception as exc:
                library.upsert_paper(doc_id, filename, "failed", 0, {}, str(exc))
                st.error(f"Could not process {filename}: {exc}")
    st.markdown("#### How indexing works")
    st.markdown("1. Text and PDF metadata are extracted with PyMuPDF.  2. Text is split into overlapping chunks that retain page numbers.  3. Sentence Transformer embeddings are stored in local ChromaDB.")


def render_library(store, library):
    st.markdown('<div class="eyebrow">Manage indexed sources</div>', unsafe_allow_html=True)
    st.title("Document library")
    papers = library.list_papers()
    if not papers:
        st.info("No papers have been uploaded yet.")
        return
    for paper in papers:
        metadata = paper.get("metadata") or {}
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                st.markdown(f"### {paper_label(paper)}")
                st.caption(f"{paper['filename']} · Uploaded {paper['uploaded_at'][:16].replace('T', ' ')} · {paper['status'].title()} · {paper['chunk_count']} chunks")
                if metadata:
                    st.write(f"**Authors:** {metadata.get('authors', 'Not identified')}  ·  **Domain:** {metadata.get('domain', 'Not identified')}  ·  **Keywords:** {', '.join(metadata.get('keywords', [])) or 'Not detected'}")
                if paper.get("error"):
                    st.error(paper["error"])
            with right:
                if st.button("Remove", key=f"delete_{paper['document_id']}"):
                    store.delete_document(paper["document_id"])
                    library.delete_paper(paper["document_id"])
                    st.rerun()


def render_chat(settings, library, pipeline):
    st.markdown('<div class="eyebrow">Ask across your sources</div>', unsafe_allow_html=True)
    st.title("Research chat")
    papers = [paper for paper in library.list_papers() if paper["status"] == "indexed"]
    if not papers:
        st.info("Index at least one paper before starting a chat.")
        return
    try:
        with st.spinner("Loading the local search model…"):
            get_embedder(settings.embedding_model)
    except RuntimeError as exc:
        st.error(str(exc))
        return
    labels = {paper["document_id"]: paper_label(paper) for paper in papers}
    selected = st.multiselect("Search in", list(labels), default=list(labels), format_func=lambda doc_id: labels[doc_id], key="chat_paper_filter")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    head_a, head_b = st.columns([5, 1])
    with head_b:
        if st.button("Clear chat"):
            st.session_state.chat_messages = []
            st.rerun()
    for index, message in enumerate(st.session_state.chat_messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"], f"chat_{index}")
    st.caption("Try: What is the research objective? · Which datasets were used? · What limitations do the authors mention?")
    suggestion_col, button_col = st.columns([4, 1])
    with suggestion_col:
        suggested = st.selectbox("Suggested question", ["Choose a question…", "What is the main objective of the research?", "What methodology was used?", "What are the key findings?", "What limitations are stated?"], label_visibility="collapsed")
    with button_col:
        ask_suggested = st.button("Ask suggested", disabled=suggested == "Choose a question…" or not selected)
    question = st.chat_input("Ask a question about the selected papers…", disabled=not selected)
    question = question or (suggested if ask_suggested else None)
    if question:
        model = llm_or_error()
        if model is None:
            return
        history = st.session_state.chat_messages.copy()
        pipeline_question = question
        if is_research_gap_question(question, history):
            selected_titles = [labels[document_id] for document_id in selected]
            pipeline_question = (
                f"{question}\nSelected paper titles (retrieval hints): {'; '.join(selected_titles)}"
                "\nFor retrieval, focus on the problem statement, call for research, prior-study limitations, and study rationale."
            )
        try:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Finding evidence in the selected papers…"):
                    result = ask_question_stream(pipeline, pipeline_question, model, history, selected)
                if "answer_stream" in result:
                    answer_placeholder = st.empty()
                    try:
                        with st.spinner("Generating a grounded answer…"):
                            answer = answer_placeholder.write_stream(result["answer_stream"])
                    except Exception as exc:
                        if settings.provider != "gemini" or not should_fallback_on_provider_error(exc):
                            raise
                        answer_placeholder.empty()
                        st.warning("Gemini 4 Hydrogen is temporarily unavailable. Retrying with Gemini 3.5 Flash-Lite.")
                        fallback_model = get_cached_fallback_chat_model(settings)
                        result = ask_question_stream(pipeline, pipeline_question, fallback_model, history, selected)
                        with st.spinner("Generating with Gemini 3.5 Flash-Lite…"):
                            answer = answer_placeholder.write_stream(result["answer_stream"])
                else:
                    answer = result["answer"]
                    st.markdown(answer)
                if result["sources"]:
                    show_sources(result["sources"], f"chat_{len(history) // 2}")
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": str(answer).strip(), "sources": result["sources"]})
            st.session_state.chat_messages = history
            library.record_question()
        except Exception as exc:
            error_text = str(exc)
            if "504" in error_text or "deadline_exceeded" in error_text.lower():
                st.error("The model provider reached its generation deadline (HTTP 504). The streamed answer may be incomplete; try a shorter question or retry later.")
                st.caption(error_text)
            elif "timed out" in error_text.lower() or "read timeout" in error_text.lower():
                st.error("The model read timed out. Please retry the question; it may help to use a shorter question.")
                st.caption(error_text)
            elif "503" in error_text and ("unavailable" in error_text.lower() or "high demand" in error_text.lower()):
                st.error("The model provider is temporarily overloaded (HTTP 503). Please wait a moment and retry.")
                st.caption(error_text)
            else:
                st.error(f"The answer could not be generated: {exc}")


def render_summary(library, pipeline):
    st.markdown('<div class="eyebrow">Structured evidence review</div>', unsafe_allow_html=True)
    st.title("Paper summarization")
    papers = [paper for paper in library.list_papers() if paper["status"] == "indexed"]
    if not papers:
        st.info("Upload and index a paper to generate a research brief.")
        return
    by_id = {paper["document_id"]: paper for paper in papers}
    selected = st.selectbox("Choose a paper", list(by_id), format_func=lambda doc_id: paper_label(by_id[doc_id]))
    if st.button("Generate structured summary", type="primary"):
        model = llm_or_error()
        if model:
            with st.spinner("Retrieving evidence and creating the summary…"):
                try:
                    st.session_state[f"summary_{selected}"] = run_with_model_fallback(
                        model,
                        lambda current_model: summarize_paper(pipeline, selected, current_model),
                    )
                except Exception as exc:
                    st.error(f"Summary could not be generated: {exc}")
    result = st.session_state.get(f"summary_{selected}")
    if result:
        st.markdown(result["summary"])
        show_sources(result.get("sources", []), f"summary_{selected}")
        st.caption("The summary is generated from retrieved passages. Check the source passages for context.")
    st.markdown("The brief covers the abstract, objective, methodology, datasets, results, conclusion, contributions, limitations, and future work.")


def render_compare(library, pipeline):
    st.markdown('<div class="eyebrow">Cross-paper synthesis</div>', unsafe_allow_html=True)
    st.title("Compare papers")
    papers = [paper for paper in library.list_papers() if paper["status"] == "indexed"]
    if len(papers) < 2:
        st.info("Index at least two papers to compare them.")
        return
    by_id = {paper["document_id"]: paper for paper in papers}
    selected = st.multiselect("Select two or more papers", list(by_id), format_func=lambda doc_id: paper_label(by_id[doc_id]), max_selections=5)
    if st.button("Compare selected papers", type="primary", disabled=len(selected) < 2):
        model = llm_or_error()
        if model:
            with st.spinner("Retrieving evidence from each selected paper…"):
                try:
                    names = {doc_id: paper_label(by_id[doc_id]) for doc_id in selected}
                    st.session_state.paper_comparison = run_with_model_fallback(
                        model,
                        lambda current_model: compare_papers(pipeline, selected, names, current_model),
                    )
                except Exception as exc:
                    st.error(f"Comparison could not be generated: {exc}")
    result = st.session_state.get("paper_comparison")
    if result:
        st.markdown(result["comparison"])
        show_sources(result.get("sources", []), "comparison")
        st.caption("Each cited passage is linked to the paper and page returned by retrieval.")


def main():
    settings, store, library, pipeline = get_backend()
    pages = ["Dashboard", "Upload Research Papers", "Research Chat", "Paper Summarization", "Compare Papers", "Document Library"]
    with st.sidebar:
        st.markdown("## 📚 Paperwise")
        st.caption("AI-powered research assistant")
        page = st.radio("Workspace", pages, label_visibility="collapsed")
        st.divider()
        provider_label = settings.provider.title()
        has_key = bool(settings.gemini_api_key if settings.provider == "gemini" else settings.openai_api_key)
        st.caption(f"LLM provider: **{provider_label}** · {'API key set' if has_key else 'API key needed for generation'}")
        st.caption("Embeddings run locally after the model's first download.")
    papers = library.list_papers()
    if page == "Dashboard":
        render_dashboard(settings, store, library, papers)
    elif page == "Upload Research Papers":
        render_upload(settings, pipeline, library)
    elif page == "Research Chat":
        render_chat(settings, library, pipeline)
    elif page == "Paper Summarization":
        render_summary(library, pipeline)
    elif page == "Compare Papers":
        render_compare(library, pipeline)
    else:
        render_library(store, library)
    with st.sidebar:
        st.divider()
        st.caption(f"{sum(1 for paper in papers if paper['status'] == 'indexed')} paper(s) indexed · {store.count_chunks()} chunks")


if __name__ == "__main__":
    main()
